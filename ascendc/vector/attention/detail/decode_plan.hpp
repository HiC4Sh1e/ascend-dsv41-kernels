// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "decode_io.hpp"

namespace dsv41::vector::schedule {
struct Qli {
    uint64_t output, index, plans, cu, lengths, residual, full;
};

struct Mla {
    uint64_t positions, lengths, used, cu;
    int ratio;
    bool packed, wide;
};

constexpr int kLimit = 32768;
constexpr int kFaWords = 9;
constexpr int kFdWords = 16;  // two adjacent 8-word merge descriptors
constexpr int kFdStart = 36 * kFaWords;
constexpr int kFdEnd = kFdStart + kRows * kFdWords;
constexpr int kCount = 900;
constexpr int kFaWorkers = kRows * kParts;
constexpr int kMlaWorkers = kFaWorkers + kRows + 2;
// Fusing three plans and two lookups must fit even the 28/56 stream quota.
constexpr int kRowWorkers = kRows + 2;
constexpr int kRowMerge = (kFaWords * kParts + 7) / 8 * 8;
static_assert(kRowMerge >= kFaWords * kParts && kRowMerge % 8 == 0);
constexpr int kFiveWorkers = 3 * kRowWorkers + 2;
static_assert(kFiveWorkers <= 2 * 28);

constexpr int kDraftPlans = 6;  // zero through five live queries

__aicore__ __forceinline__ void copyPlan(Global out, Global src, Global full, bool covered) {
    load(local(), src, kPlanWords);
    if (full && covered) AscendC::Duplicate(buffer(kPlanWords, kPlanWords), Word(0), kPlanWords);
    fence<PIPE_MTE2, PIPE_MTE3>();
    store(out, local(), kPlanWords);
    if (full) {
        if (covered) fence<PIPE_V, PIPE_MTE3>();
        store(full, local(covered ? kPlanWords : 0), kPlanWords);
    }
}

__aicore__ __forceinline__ void lookup(const Qli& q) {
    const int live = words(q.cu)[1];
    const int length = words(q.lengths)[0];
    const int n = q.residual ? 2 * length + words(q.residual)[0] : length;
    const bool valid = live >= 0 && live <= kRows && n >= 0 && n <= kLimit;
    const int key = words(q.index)[valid ? live * (kLimit + 1) + n : 0];
    // C1 partial graphs retain the producer's private scratch.
    const bool covered = length <= kTopK && (q.residual || (valid && live == kRows));
    copyPlan(words(q.output), words(q.plans) + key * kPlanWords, words(q.full), covered);
}

__aicore__ __forceinline__ int visible(const Mla& m, int ratio, int row) {
    if (row >= words(m.cu)[1]) return 0;
    const int end = position(m.positions, m.wide, row) + 1;
    const int used = words(m.used)[0];
    const int n = clamp(end < used ? end : used, 0, kTopK * ratio);
    if (ratio == 1) return n;
    return ratio == 2 ? n >> 1 : n / ratio;
}

__aicore__ __forceinline__ int parts(const Mla& m, int ratio, int row) {
    if (ratio <= 0) return 1;
    const int tiles = (words(m.lengths)[row] + 127) / 128 + (visible(m, ratio, row) + 127) / 128;
    return tiles >= 3 ? tiles : 1;
}

__aicore__ __forceinline__ void interval(Local p, int row, int part, int count, bool join) {
    const bool tail = part + 1 >= count;
    const bool active = part < count;
    p[0] = active;
    p[1] = 0;
    p[2] = active ? row - join : 0;
    p[3] = active ? (join ? kParts - 1 : part) : 0;
    p[4] = 0;
    p[5] = active ? row + tail : 0;
    p[6] = tail ? 0 : part + 1;
    p[7] = active ? row * kParts + part - join : 0;
    p[8] = 0;
}

__aicore__ __forceinline__ void merge(Local p, int row, int count) {
    const bool split = count > 1;
    for (int i = 0; i < kFdWords; i += 8) {
        p[i] = split;
        p[i + 1] = 0;
        p[i + 2] = split ? row : 0;
        p[i + 3] = split ? row * kParts : 0;
        p[i + 4] = split ? count : 0;
        p[i + 5] = split ? i : 0;
        p[i + 6] = split ? 8 : 0;
        p[i + 7] = 0;
    }
}

template<bool WholeRow>
__aicore__ __forceinline__ void attention(Global out, const Mla& m, int ratio, int worker) {
    const int logical = WholeRow ? worker * kParts : worker + (m.packed && worker >= 4) + (m.packed && worker >= 13);
    const int row = logical / kParts;
    const int part = logical % kParts;
    const int core = WholeRow ? logical - (m.packed && row >= 1) - (m.packed && row >= 3) : worker;
    const int count = parts(m, ratio, row);
    // Physical cores 4 and 13 also cover the preceding row's last tile.
    const bool join = m.packed && ratio > 0 && (core == 4 || core == 13)
                   && words(m.lengths)[row - 1] > 0 && visible(m, ratio, row - 1) > 384;
    interval(local(), row, part, count, join);
    int records = 1;
    if constexpr (WholeRow) {
        // The fifth interval of rows zero and two is owned by the next row in packed mode.
        merge(local(kRowMerge), row, count);
        records = kParts - (m.packed && (row == 0 || row == 2));
        for (int i = 1; i < kParts; ++i) interval(local(i * kFaWords), row, i, count, false);
    }
    fence<PIPE_S, PIPE_MTE3>();
    store(out + core * kFaWords, local(), records * kFaWords);
    if constexpr (WholeRow) store(out + kFdStart + row * kFdWords, local(kRowMerge), kFdWords);
}

template<bool WholeRow>
__aicore__ __forceinline__ void scheduleMla(Global out, const Mla& m, int ratio, int worker) {
    const int cores = m.packed ? 28 : 30;
    const int fa = WholeRow ? kRows : cores;
    if (worker < fa) {
        attention<WholeRow>(out, m, ratio, worker);
    } else if (worker == fa) {
        zeros(out + cores * kFaWords, kFdStart - cores * kFaWords);
    } else if (!WholeRow && worker <= fa + kRows) {
        const int row = worker - fa - 1;
        merge(local(), row, parts(m, ratio, row));
        fence<PIPE_S, PIPE_MTE3>();
        store(out + kFdStart + row * kFdWords, local(), kFdWords);
    } else if (WholeRow || worker == fa + kRows + 1) {
        AscendC::Duplicate(buffer(0, kPlanWords), Word(0), kPlanWords);
        int count = 0;
        for (int r = 0; r < kRows; ++r) count += 2 * (parts(m, ratio, r) > 1);
        fence<PIPE_V, PIPE_S>();
        local()[kCount - kFdEnd] = count;
        fence<PIPE_S, PIPE_MTE3>();
        store(out + kFdEnd, local(), kPlanWords - kFdEnd);
    }
}
}  // namespace dsv41::vector::schedule
