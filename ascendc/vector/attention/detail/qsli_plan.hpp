// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "decode_io.hpp"
#include "c_api/asc_simd.h"

namespace dsv41::vector::schedule {
struct Query {
    uint64_t selected, positions, cu, used, output, lengths;
    int ratio;
    bool wide;
};
struct Candidates {
    uint64_t blocks, counts, liveBlocks, liveCounts;
    int rows;
    bool synthesize;
};

constexpr int kRecord = 8;
constexpr int kLi = kRows * kParts;
constexpr int kLd = 36;
constexpr int kScheduleWorkers = kLi + 3;
constexpr int kStandaloneWorkers = kRows + 2;
constexpr int kZeroWords = kPlanWords / kStandaloneWorkers;
static_assert(kZeroWords * kStandaloneWorkers == kPlanWords && kZeroWords % 8 == 0);
constexpr int kCandidates = 2048;
constexpr int kBlockSize = 8;
constexpr int kTileBlocks = 64;

__aicore__ inline int tiles(Global counts, int row, int live, int used) {
    if (row >= live || used - live + row < 0) return 0;
    return (counts[row] + kTileBlocks - 1) / kTileBlocks;
}

template<bool Publish>
__aicore__ __forceinline__ void scheduleQsli(Global plan, Global counts, int live, int used, int worker) {
    // The combined publisher uses one LI per live row through 2048 tokens.
    // It may run concurrently with short-sequence count synthesis.
    const bool simple = Publish && used <= 2048;
    constexpr int liWorkers = Publish ? kLi : kRows;
    constexpr int records = Publish ? 1 : kParts;
    Local p = local();
    if (worker < liWorkers) {
        int first = worker * records;
        int row = first / kParts;
        int n = simple ? 0 : tiles(counts, row, live, used);
        int active = clamp(n, 1, kParts);
        for (int i = 0; i < records; ++i) {
            Local item = p + i * kRecord;
            int part = first % kParts + i;
            bool enabled = used > kTopK && row < live && part < active;
            bool tail = part + 1 == active;
            item[0] = enabled;
            item[1] = 0;
            item[2] = enabled ? row : 0;
            item[3] = enabled ? part * n / active : 0;
            item[4] = 0;
            item[5] = enabled ? row + tail : 0;
            item[6] = enabled && !tail ? (part + 1) * n / active : 0;
            item[7] = enabled ? first + i : 0;
        }
        fence<PIPE_S, PIPE_MTE3>();
        store(plan + first * kRecord, p, records * kRecord);
    } else if (worker == liWorkers) {
        zeros(plan + kLi * kRecord, (kLd - kLi) * kRecord);
        if constexpr (!Publish) {
            constexpr int start = (kLd + kRows) * kRecord;
            store(plan + start, p, kPlanWords - start);
        }
    } else if (worker == liWorkers + 1) {
        // Slot zero must carry the merge flag. Swap it with the last split row.
        int first = 0;
        for (int row = 0; row < kRows; ++row) {
            int n = simple ? 0 : tiles(counts, row, live, used);
            if (n > 1) first = row;
            Local item = p + row * kRecord;
            item[0] = item[6] = n > 1;
            item[1] = item[5] = item[7] = 0;
            item[2] = n > 1 ? row : 0;
            item[3] = n > 1 ? row * kParts : 0;
            item[4] = n > 1 ? clamp(n, 1, kParts) : 0;
        }
        if (first) {
            for (int i = 0; i < kRecord; ++i) {
                int tmp = p[i];
                p[i] = p[first * kRecord + i];
                p[first * kRecord + i] = tmp;
            }
        }
        fence<PIPE_S, PIPE_MTE3>();
        store(plan + kLd * kRecord, p, kRows * kRecord);
    } else {
        constexpr int start = (kLd + kRows) * kRecord;
        zeros(plan + start, kPlanWords - start);
    }
}

constexpr int kLanes = 64;
__simd_vf__ inline void prefix(Local dst, int count, int width) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t padding;
    asc_duplicate_scalar(padding, -1);
    for (int i = 0; i < width; i += kLanes) {
        vector_int32_t id, output;
        vector_bool valid;
        asc_arange(id, i);
        asc_lt_scalar(valid, id, count, all);
        asc_select(output, id, padding, valid);
        asc_storealign(dst + i, output, all);
    }
}

// Descending sort of negative normal FP32 bit patterns gives ascending token IDs.
// Invalid lanes sort last and carry -1 as the index payload.
__simd_vf__ inline void sortKeys(Local selected, Local keys, Local count, uint32_t limit) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t padding, zero, one, total, last;
    asc_duplicate_scalar(padding, -1);
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(one, 1);
    asc_duplicate_scalar(total, 0);
    asc_duplicate_scalar(last, -8388609);  // -FLT_MAX
    for (int i = 0; i < kTopK; i += kLanes) {
        vector_int32_t id, payload, key, value, active;
        vector_bool valid;
        asc_loadalign(id, selected + i);
        asc_lt_scalar(valid, (vector_uint32_t&)id, limit, all);
        asc_select(payload, id, padding, valid);
        asc_storealign(selected + i, payload, all);
        asc_add_scalar(key, id, int32_t(0x80800000u), all);
        asc_select(value, key, last, valid);
        asc_storealign(keys + i, value, all);
        asc_select(active, one, zero, valid);
        asc_add(total, total, active, all);
    }
    vector_int32_t sum;
    asc_reduce_sum(sum, total, all);
    asc_storealign_1st(count, sum);
}

struct SortBuffer {
    static constexpr int ids = 0;
    static constexpr int keys = ids + kTopK;
    static constexpr int sorted = keys + kTopK;
    static constexpr int tmp = sorted + 2 * kTopK;
    static constexpr int count = tmp + 4 * kTopK;
    static constexpr int repeats = kTopK / 32;
};

__aicore__ inline void finish(Query q, int row, int live, int used) {
    using B = SortBuffer;
    int limit = position(q.positions, q.wide, row) + 1;
    if (q.ratio == 2) limit /= 2;
    if (row >= live || limit < 0) limit = 0;
    if (used <= kTopK) {
        int available = q.ratio == 2 ? used : used - live + row + 1;
        int count = clamp(available, 0, limit);
        prefix(local(), count, kTopK);
        local(B::count)[0] = count;
        fence<PIPE_S, PIPE_MTE3>();
    } else {
        load(local(), words(q.selected) + row * kTopK, kTopK);
        fence<PIPE_MTE2, PIPE_V>();
        sortKeys(local(), local(B::keys), local(B::count), limit);
        AscendC::PipeBarrier<PIPE_V>();
        auto ids = buffer(B::ids, kTopK).ReinterpretCast<uint32_t>();
        auto keys = buffer(B::keys, kTopK).ReinterpretCast<float>();
        auto sorted = buffer(B::sorted, 2 * kTopK).ReinterpretCast<float>();
        auto tmp = buffer(B::tmp, 4 * kTopK).ReinterpretCast<float>();
        AscendC::Sort<float, true>(sorted, keys, ids, tmp, B::repeats);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Extract<float>(keys, ids, sorted, B::repeats);
    }
    fence<PIPE_V, PIPE_MTE3>();
    store(words(q.output) + row * kTopK, local(), kTopK);
    store(words(q.lengths) + row, local(B::count), 1);
}

__aicore__ inline void candidates(Candidates c, int live, int used, int row) {
    bool synthesize = c.synthesize && used <= kTopK && live == c.rows;
    const bool counts = row == c.rows;
    const int size = counts ? c.rows : kCandidates;
    Global src = counts ? words(c.counts) : words(c.blocks) + row * kCandidates;
    Global dst = counts ? words(c.liveCounts) : words(c.liveBlocks) + row * kCandidates;
    if (synthesize) {
        if (counts) {
            for (int i = 0; i < c.rows; ++i) {
                int visible = clamp(used - live + i + 1, 0, kTopK);
                local()[i] = (visible + kBlockSize - 1) / kBlockSize;
            }
            fence<PIPE_S, PIPE_MTE3>();
        } else {
            int visible = clamp(used - live + row + 1, 0, kTopK);
            prefix(local(), (visible + kBlockSize - 1) / kBlockSize, kCandidates);
            fence<PIPE_V, PIPE_MTE3>();
        }
        store(src, local(), size);
    } else {
        load(local(), src, size);
        fence<PIPE_MTE2, PIPE_MTE3>();
    }
    store(dst, local(), size);
}
}  // namespace dsv41::vector::schedule
