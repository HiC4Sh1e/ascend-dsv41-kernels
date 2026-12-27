// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"

namespace dsv41::aot::resolve {
// Wire constants match comm/config.py. A peer table occupies the first line
// of both windows. Greedy uses the tagged inbox, resolve uses the epoch ring.
constexpr int Peers = 8, Rows = 6, Line = 64, Vector = 64;
constexpr int GreedyBase = 2621440, Packet = 1024, DataBank = GreedyBase + 4096;
constexpr int Slots = 8, FlagBytes = Peers * Line, Arrival = 512, Done = Arrival + Slots * FlagBytes;
constexpr int Payload = Done + Slots * FlagBytes, SlotBytes = 524288;
constexpr int Shard = 16160, Stripe = 1024, Workers = 16, Vocabulary = Peers * Shard;
constexpr int NegativeInfinity = -8388608; // IEEE-754 0xff800000

template <class T>
__aicore__ inline void readTile(__ubuf__ T *dst, __gm__ T *src, uint32_t bytes, uint8_t policy = 0) {
    copy_gm2ub_align(dst, src, 1, bytes, 0, 0, false, policy, 0, 0);
}

// A single packet carries 256 BF16 values, each paired with the same tag.
// Reject torn reads if any tag is stale, including in the padding lanes.
__simd_vf__ inline void encode(int16_t tag, __ubuf__ uint16_t *rows, __ubuf__ uint16_t *wire) {
    auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t tags;
    asc_duplicate_scalar(tags, tag);
#pragma unroll 2
    for (int part = 0; part < 2; ++part) {
        vector_uint16_t data, lo, hi;
        asc_loadalign(data, rows + part * 128);
        asc_intlv(lo, hi, data, tags);
        asc_storealign(wire + part * 256, lo, all);
        asc_storealign(wire + part * 256 + 128, hi, all);
    }
}
__simd_vf__ inline void decode(int16_t tag, __ubuf__ uint16_t *wire, __ubuf__ uint16_t *rows,
                               __ubuf__ uint16_t *stale) {
    auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t tags, errors;
    asc_duplicate_scalar(tags, tag);
    asc_duplicate_scalar(errors, 0);
#pragma unroll 2
    for (int part = 0; part < 2; ++part) {
        vector_uint16_t lo, hi, data, observed, mismatch;
        asc_loadalign(lo, wire + part * 256);
        asc_loadalign(hi, wire + part * 256 + 128);
        asc_deintlv(data, observed, lo, hi);
        asc_xor(mismatch, observed, tags, all);
        asc_or(errors, errors, mismatch, all);
        asc_storealign(rows + part * 128, data, all);
    }
    vector_uint16_t worst;
    asc_reduce_max(worst, errors, all);
    asc_storealign_1st(stale, worst);
}

__vector__ __global__ __aicore__ __schedmode__(1) void gatherGreedy(__gm__ uint16_t *source,
                                                                    __gm__ uint16_t *output, __gm__ uint8_t *inbox,
                                                                    int64_t rank) {
    reset_pipes();
    constexpr int Padded = Packet / 2;
    auto rows = (__ubuf__ uint16_t *)0;
    auto tx = (__ubuf__ uint16_t *)Padded;
    auto rx = (__ubuf__ uint16_t *)(Padded + Packet);
    auto received = (__ubuf__ uint16_t *)(Padded + 2 * Packet);
    auto stale = (__ubuf__ uint16_t *)(2 * Padded + 2 * Packet);
    const auto peer = (block_idx + rank) & (Peers - 1);
    auto column = output + peer * (Line / 2);
    asc_lock(PIPE_MTE2, 0);
    readTile(rows, source, Rows * Line);
    asc_unlock(PIPE_MTE2, 0);
    if (peer == rank) {
        asc_lock(PIPE_MTE3, 0);
        copy_ub2gm_align(column, rows, Rows, Line, 0, Peers * Line, Line);
        asc_unlock(PIPE_MTE3, 0);
    } else {
        asc_lock(PIPE_MTE2, 0);
        readTile(rows + Rows * Line / 2, source, Padded - Rows * Line);
        asc_unlock(PIPE_MTE2, 0);
        auto counter = (__gm__ uint64_t *)(inbox + GreedyBase + peer * Line);
        uint64_t epoch = asc_load_dev(counter);
        uint64_t remote = asc_load_dev((__gm__ uint64_t *)inbox + peer);
        auto bank = DataBank + (epoch & 1) * Peers * Packet;
        auto tag = static_cast<int16_t>((epoch >> 1) + 1);
        asc_lock(PIPE_V, 0);
        asc_lock(PIPE_V, 1);
        encode(tag, rows, tx);
        asc_unlock(PIPE_V, 1);
        asc_unlock(PIPE_V, 0);
        asc_lock(PIPE_MTE3, 1);
        copy_ub2gm_align((__gm__ uint32_t *)(remote + bank + rank * Packet), (__ubuf__ uint32_t *)tx, 1, Packet, 4,
                         0, 0);
        asc_unlock(PIPE_MTE3, 1);
        uint16_t pending;
        do {
            asc_lock(PIPE_MTE2, 2);
            readTile((__ubuf__ uint32_t *)rx, (__gm__ uint32_t *)(inbox + bank + peer * Packet), Packet, 4);
            asc_unlock(PIPE_MTE2, 2);
            asc_lock(PIPE_V, 2);
            asc_lock(PIPE_V, 3);
            asc_lock(PIPE_V, 4);
            decode(tag, rx, received, stale);
            asc_unlock(PIPE_V, 4);
            asc_unlock(PIPE_V, 3);
            asc_unlock(PIPE_V, 2);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID3);
            asc_sync_data_barrier(mem_dsb_t::DSB_UB);
            asc_lock(PIPE_S, 4);
            pending = stale[0];
            asc_unlock(PIPE_S, 4);
        } while (pending);
        asc_lock(PIPE_MTE3, 3);
        copy_ub2gm_align(column, received, Rows, Line, 0, Peers * Line, Line);
        asc_unlock(PIPE_MTE3, 3);
        asc_store_dev(counter, epoch + 1);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }
    asc_sync_pipe(PIPE_MTE3);
}

using Float = vector_float;
using Bits = vector_uint32_t;
using Int = vector_int32_t;
template <int Offset>
__simd_callee__ inline void gatherField(Float &dst, __ubuf__ float *src, Bits base, vector_bool all) {
    Bits addresses;
    asc_add_scalar(addresses, base, Offset, all);
    asc_gather(dst, src, addresses, all);
}

// Eight vocabulary tiles per peer, one lane per tile. Rebase the softmax
// partials to a shared maximum before summing target and draft separately.
template <int Offset>
__simd_callee__ inline void logProbability(__ubuf__ float *stats, Bits base, Float &lse, Float &logProb, Float zero,
                                           Float negInf, vector_bool all) {
    Float peaks, sums, selected, peak, maximum, anchor, weight, weighted, total, normalizer, logTotal, chosen,
        broadcast;
    gatherField<Offset>(peaks, stats, base, all);
    gatherField<Offset + 8>(sums, stats, base, all);
    gatherField<Offset + 16>(selected, stats, base, all);
    asc_reduce_max(peak, peaks, all);
    asc_duplicate(maximum, peak, all);
    vector_bool finite;
    asc_gt(finite, maximum, negInf, all);
    asc_select(anchor, maximum, zero, finite);
    asc_exp_sub(weight, peaks, anchor, all);
    asc_mul(weighted, sums, weight, all);
    asc_reduce_sum(total, weighted, all);
    asc_duplicate(normalizer, total, all);
    asc_ln(logTotal, normalizer, all);
    asc_add(lse, anchor, logTotal, all);
    asc_reduce_sum(chosen, selected, all);
    asc_duplicate(broadcast, chosen, all);
    asc_sub(logProb, broadcast, lse, all);
}

__simd_vf__ inline void decide(__ubuf__ float *stats, __ubuf__ int32_t *summary) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Int lane, peer, jump, base, negBits, nil, valid, accepted, prefix, draft;
    asc_arange(lane, 0);
    asc_shiftright_scalar(peer, lane, 3, all);
    asc_mul_scalar(jump, peer, Vector - 8, all);
    asc_add(base, lane, jump, all);
    Float zero, pLse, qLse, p, q, logUniform, threshold;
    asc_duplicate_scalar(zero, 0.f);
    asc_duplicate_scalar(nil, 0);
    asc_duplicate_scalar(negBits, NegativeInfinity);
    logProbability<0>(stats, (Bits &)base, pLse, p, zero, (Float &)negBits, all);
    logProbability<24>(stats, (Bits &)base, qLse, q, zero, (Float &)negBits, all);
    auto words = (__ubuf__ int32_t *)stats;
    asc_loadalign_brc(valid, words + 50);
    asc_loadalign_brc(logUniform, stats + 48);
    asc_add(threshold, logUniform, q, all);
    vector_bool take;
    asc_gt(take, p, threshold, all);
    asc_select(accepted, valid, nil, take);
    asc_storealign_1st(summary, accepted);
    asc_storealign_1st((__ubuf__ float *)summary + 1, pLse);
    asc_storealign_1st((__ubuf__ float *)summary + 2, qLse);
    asc_storealign_1st(summary + 3, valid);
    asc_loadalign_brc(prefix, words + 49);
    asc_storealign_1st(summary + 4, prefix);
    asc_loadalign_brc(draft, words + 51);
    asc_storealign_1st(summary + 5, draft);
}

// Finish Murmur3 with the global vocabulary ID. Splitting the uint32 into
// halves preserves low bits near zero when converting to the open interval.
__simd_callee__ inline void uniform32(Float &u, Bits id, Bits seed, vector_bool all) {
    Bits word, lo, hi, key, mixed, rotated, hash, length, fold, lowMask;
    asc_mul_scalar(word, id, -862048943, all);
    asc_shiftleft_scalar(lo, word, 15, all);
    asc_shiftright_scalar(hi, word, 17, all);
    asc_or(rotated, lo, hi, all);
    asc_mul_scalar(key, rotated, 461845907, all);
    asc_xor(mixed, seed, key, all);
    asc_shiftleft_scalar(lo, mixed, 13, all);
    asc_shiftright_scalar(hi, mixed, 19, all);
    asc_or(rotated, lo, hi, all);
    asc_mul_scalar(hash, rotated, 5, all);
    asc_add_scalar(hash, hash, -430675100, all);
    asc_duplicate_scalar(length, 16);
    asc_xor(hash, hash, length, all);
    asc_shiftright_scalar(fold, hash, 16, all);
    asc_xor(hash, hash, fold, all);
    asc_mul_scalar(hash, hash, -2048144789, all);
    asc_shiftright_scalar(fold, hash, 13, all);
    asc_xor(hash, hash, fold, all);
    asc_mul_scalar(hash, hash, -1028477387, all);
    asc_shiftright_scalar(fold, hash, 16, all);
    asc_xor(hash, hash, fold, all);
    asc_shiftright_scalar(hi, hash, 16, all);
    asc_duplicate_scalar(lowMask, 65535);
    asc_and(lo, hash, lowMask, all);
    Float upper, lower;
    asc_int322float_rn(upper, (Int &)hi, all);
    asc_mul_scalar(upper, upper, 0x1p-16f, all);
    asc_int322float_rn(lower, (Int &)lo, all);
    asc_add_scalar(lower, lower, 0.5f, all);
    asc_mul_scalar(lower, lower, 0x1p-32f, all);
    asc_add(u, upper, lower, all);
}

template <int Degree> __simd_callee__ inline void horner(Float &value, Float u, vector_bool all) {
    asc_mul(value, value, u, all);
    asc_add_scalar(value, value, 1.0f / Degree, all);
}

__simd_callee__ inline void sampleScore(Float &result, Float logit, Float u, Float zero, vector_bool all) {
    // -log1p(-u) via the eighth-order series below 1/4, preserving the
    // rounding points of the reference instead of fusing multiply-add.
    Float series, one, tail, logTail, exponential, noise;
    asc_duplicate_scalar(series, 0.125f);
    horner<7>(series, u, all);
    horner<6>(series, u, all);
    horner<5>(series, u, all);
    horner<4>(series, u, all);
    horner<3>(series, u, all);
    horner<2>(series, u, all);
    horner<1>(series, u, all);
    asc_duplicate_scalar(one, 1.f);
    asc_sub(tail, one, u, all);
    asc_max_scalar(tail, tail, 0x1p-24f, all);
    asc_ln(logTail, tail, all);
    asc_sub(tail, zero, logTail, all);
    asc_mul(series, u, series, all);
    vector_bool small;
    asc_lt_scalar(small, u, 0.25f, all);
    asc_select(exponential, series, tail, small);
    asc_ln(noise, exponential, all);
    asc_sub(result, logit, noise, all);
}

__simd_callee__ inline void readBf(Float &dst, __ubuf__ bfloat16_t *src, vector_bool all) {
    vector_bfloat16_t packed;
    asc_loadalign_unpack(packed, src);
    asc_bfloat162float(dst, packed, all
#if __NPU_ARCH__ == 9201
                       ,
                       ASC_POSITION_EVEN
#endif
    );
}
__simd_callee__ inline void update(__ubuf__ float *best, Float score, Float id, vector_bool all) {
    Float oldScore, oldId, nextScore, nextId;
    vector_bool improve;
    asc_loadalign(oldScore, best);
    asc_gt(improve, score, oldScore, all);
    asc_select(nextScore, score, oldScore, improve);
    asc_storealign(best, nextScore, all);
    asc_loadalign(oldId, best + Vector);
    asc_select(nextId, id, oldId, improve);
    asc_storealign(best + Vector, nextId, all);
}

__simd_vf__ inline void sampleStripe(int32_t prefix, int32_t start, __ubuf__ float *best, int32_t count,
                                     __ubuf__ bfloat16_t *target, __ubuf__ bfloat16_t *draft, float pLse,
                                     float qLse, bool residual, __ubuf__ float *pairs) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Int negBits, seed, first;
    Float missing, zero, firstId;
    asc_duplicate_scalar(negBits, NegativeInfinity);
    auto &negInf = (Float &)negBits;
    asc_duplicate_scalar(missing, float(Vocabulary));
    asc_duplicate_scalar(zero, 0.f);
    asc_duplicate_scalar(seed, prefix);
    asc_arange(first, start);
    asc_int322float_rn(firstId, first, all);
    asc_storealign(best, negInf, all);
    asc_storealign(best + Vector, firstId, all);
    asc_storealign(best + 2 * Vector, negInf, all);
    asc_storealign(best + 3 * Vector, firstId, all);
    asc_mem_bar(VST_VLD);
    for (int offset = 0; offset < Stripe; offset += Vector) {
        Int index, column;
        vector_bool valid;
        asc_arange(index, offset);
        asc_lt_scalar(valid, index, count, all);
        asc_add_scalar(column, index, start, all);
        Float raw, p, logit;
        readBf(raw, target + offset, all);
        asc_select(p, raw, negInf, valid);
        if (residual) {
            Float q, lp, lq, px, qx, mass, clamped, logMass;
            readBf(q, draft + offset, all);
            asc_duplicate_scalar(lp, pLse);
            asc_exp_sub(px, p, lp, all);
            asc_duplicate_scalar(lq, qLse);
            asc_exp_sub(qx, q, lq, all);
            asc_sub(mass, px, qx, all);
            asc_max(clamped, mass, zero, all);
            asc_ln(logMass, clamped, all);
            vector_bool positive;
            asc_gt(positive, mass, zero, all);
            asc_select(logit, logMass, negInf, positive);
        } else
            logit = p;
        Float u, score, masked, id;
        uniform32(u, (Bits &)column, (Bits &)seed, all);
        sampleScore(score, logit, u, zero, all);
        asc_select(masked, score, negInf, valid);
        asc_int322float_rn(id, column, all);
        update(best, masked, id, all);
        update(best + 2 * Vector, p, id, all);
        asc_mem_bar(VST_VLD);
    }
// Keep a greedy backup for zero residual mass. Resolve ties by token ID.
#pragma unroll 2
    for (int mode = 0; mode < 2; ++mode) {
        Float scores, peak, maximum, ids, eligible, winner;
        vector_bool equal;
        asc_loadalign(scores, best + mode * 2 * Vector);
        asc_reduce_max(peak, scores, all);
        asc_duplicate(maximum, peak, all);
        asc_loadalign(ids, best + (mode * 2 + 1) * Vector);
        asc_eq(equal, scores, maximum, all);
        asc_select(eligible, ids, missing, equal);
        asc_storealign_1st(pairs + 2 * mode, maximum);
        asc_reduce_min(winner, eligible, all);
        asc_storealign_1st(pairs + 2 * mode + 1, winner);
    }
}

template <int Offset>
__simd_callee__ inline void mergeHalves(__ubuf__ float *stats, Bits base, Float missing, __ubuf__ float *out,
                                        vector_bool all) {
    constexpr int Half = Peers / 2 * Vector;
    Float left, right, leftIds, rightIds, both, peak, maximum, first, second, ids, winner;
    gatherField<Offset>(left, stats, base, all);
    gatherField<Offset + Half>(right, stats, base, all);
    gatherField<Offset + Workers>(leftIds, stats, base, all);
    gatherField<Offset + Half + Workers>(rightIds, stats, base, all);
    asc_max(both, left, right, all);
    asc_reduce_max(peak, both, all);
    asc_duplicate(maximum, peak, all);
    vector_bool match;
    asc_eq(match, maximum, left, all);
    asc_select(first, leftIds, missing, match);
    asc_eq(match, maximum, right, all);
    asc_select(second, rightIds, missing, match);
    asc_min(ids, first, second, all);
    asc_reduce_min(winner, ids, all);
    asc_storealign_1st(out, maximum);
    asc_storealign_1st(out + 1, winner);
}

__simd_vf__ inline void mergeRanks(__ubuf__ float *stats, __ubuf__ float *out) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Int lane, peer, jump, base;
    asc_arange(lane, 0);
    asc_shiftright_scalar(peer, lane, 4, all);
    asc_mul_scalar(jump, peer, Vector - Workers, all);
    asc_add(base, lane, jump, all);
    Float missing;
    asc_duplicate_scalar(missing, float(Vocabulary));
    mergeHalves<0>(stats, (Bits &)base, missing, out, all);
    mergeHalves<2 * Workers>(stats, (Bits &)base, missing, out + 2, all);
}

__aicore__ inline void scalarToDma() {
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID5);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID5);
}
__aicore__ inline void rendezvous() {
    asc_sync();
    ffts_cross_core_sync(PIPE_MTE3, get_ffts_config(1, 0));
    asc_sync_block_wait(PIPE_S, 1);
}

__aicore__ inline void publish(__ubuf__ uint64_t *peers, int64_t rank, int row, uint64_t epoch) {
#pragma unroll 8
    for (int peer = 0; peer < Peers; ++peer) {
        if (rank != peer)
            asc_store_dev((__gm__ uint64_t *)(peers[peer] + row + rank * Line), epoch);
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

// Wait for this epoch and for permission to reuse the *next* slot. Each poll
// bypasses L2 so stale lines cannot hide another rank's scalar store.
__aicore__ inline void acquire(__gm__ uint8_t *window, __ubuf__ uint64_t *peers, __ubuf__ uint64_t *flags,
                               int64_t rank, uint64_t epoch) {
    const int row = Arrival + (epoch & (Slots - 1)) * FlagBytes;
    const int next = Done + ((epoch + 1) & (Slots - 1)) * FlagBytes;
    publish(peers, rank, row, epoch);
    uint64_t previous = epoch >= Slots ? epoch - (Slots - 1) : 0;
    auto released = flags + FlagBytes / sizeof(uint64_t);
    bool ready;
    do {
        scalarToDma();
        readTile((__ubuf__ uint32_t *)flags, (__gm__ uint32_t *)(window + row), FlagBytes, 4);
        readTile((__ubuf__ uint32_t *)released, (__gm__ uint32_t *)(window + next), FlagBytes, 4);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID5);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID5);
        asc_sync_data_barrier(mem_dsb_t::DSB_UB);
        ready = true;
#pragma unroll 8
        for (int peer = 0; peer < Peers; ++peer) {
            constexpr int stride = Line / sizeof(uint64_t);
            if (rank != peer && (flags[peer * stride] < epoch || released[peer * stride] < previous))
                ready = false;
        }
        if (!ready) {
            auto until = asc_get_system_cycle() + 8;
            while (asc_get_system_cycle() < until) {
            }
        }
    } while (!ready);
    scalarToDma();
}

__aicore__ inline void readRanks(__ubuf__ float *stats, __ubuf__ uint64_t *peers, int offset) {
    scalarToDma();
#pragma unroll 8
    for (int peer = 0; peer < Peers; ++peer) {
        readTile(stats + peer * Vector, (__gm__ float *)(peers[peer] + offset), Vector * sizeof(float), 4);
    }
    asc_sync();
}

__vector__ __global__ __aicore__ __schedmode__(1) void verify(__gm__ bfloat16_t *x, int64_t cache,
                                                              int64_t requestStride, int64_t rowStride,
                                                              __gm__ int32_t *scratch, __gm__ int64_t *out,
                                                              __gm__ int32_t *sizes, __gm__ uint8_t *window,
                                                              int64_t rank) {
    reset_pipes();
    auto peers = (__ubuf__ uint64_t *)0;
    auto stats = (__ubuf__ float *)(Peers * sizeof(uint64_t));
    auto summary = (__ubuf__ int32_t *)(stats + Peers * Vector);
    auto flags = (__ubuf__ uint64_t *)(summary + Vector);
    auto target = (__ubuf__ bfloat16_t *)(flags + 2 * FlagBytes / sizeof(uint64_t));
    auto draft = target + Stripe;
    auto best = (__ubuf__ float *)(draft + Stripe);
    auto block = static_cast<int>(block_idx);
    auto counter = (__gm__ uint64_t *)(window + Line);
    uint64_t epoch = asc_load_dev(counter);
    const int firstSlot = epoch & (Slots - 1), secondSlot = (epoch + 1) & (Slots - 1);
    const int firstArea = Payload + firstSlot * SlotBytes;
    const int secondArea = Payload + secondSlot * SlotBytes;
    readTile((__ubuf__ uint32_t *)peers, (__gm__ uint32_t *)window, Line);
    int request = asc_load_dev(scratch + Vector);
    int partial = asc_load_dev(scratch + Vector + 1);
    asc_sync();
    if (block == 0)
        acquire(window, peers, flags, rank, epoch);
    rendezvous();
    constexpr int Record = 8;
    if (block < Rows) {
        readRanks(stats, peers, firstArea + block * Vector * sizeof(float));
        decide(stats, summary);
        asc_sync();
        copy_ub2gm_align(scratch + block * Record, summary, 1, Record * sizeof(int32_t), 1, 0, 0);
        asc_sync();
    }
    rendezvous();
    if (block == 0)
        publish(peers, rank, Done + firstSlot * FlagBytes, epoch);
    scalarToDma();
    readTile(summary, scratch, Vector * sizeof(int32_t), 2);
    asc_sync();
    int first = Rows - 1;
#pragma unroll 5
    for (int row = Rows - 2; row >= 0; --row) {
        if (summary[row * Record] == 0)
            first = row;
    }
    auto record = summary + first * Record;
    auto scores = (__ubuf__ float *)record;
    float pLse = scores[1], qLse = scores[2];
    bool residual = record[3] != 0;
    int prefix = record[4];
    int start = block * Stripe;
    int column = rank * Shard + start;
    int count = block < Workers - 1 ? Stripe : Shard - start;
    scalarToDma();
    readTile(target, x + first * Shard + start, count * sizeof(bfloat16_t));
    if (residual) {
        auto addr = cache + request * requestStride + first * rowStride + column * sizeof(bfloat16_t);
        readTile(draft, (__gm__ bfloat16_t *)addr, count * sizeof(bfloat16_t));
    }
    asc_sync();
    sampleStripe(prefix, column, best, count, target, draft, pLse, qLse, residual, stats);
    asc_sync();
    auto pairs = (__gm__ int32_t *)(window + secondArea);
#pragma unroll 4
    for (int i = 0; i < 4; ++i)
        asc_store_dev(pairs + i * Workers + block, ((__ubuf__ int32_t *)stats)[i]);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    rendezvous();
    if (block == 0) {
        acquire(window, peers, flags, rank, epoch + 1);
        readRanks(stats, peers, secondArea);
        mergeRanks(stats, best);
        asc_sync();
        int64_t token = ((__ubuf__ int32_t *)best)[0] == NegativeInfinity ? best[3] : best[1];
#pragma unroll 5
        for (int i = 0; i < Rows - 1; ++i) {
            if (i < first)
                asc_store_dev(out + i, static_cast<int64_t>(summary[i * Record + 5]));
        }
        asc_store_dev(out + first, token);
        asc_store_dev(sizes, partial ? 0 : first + 1);
        asc_store_dev(sizes + 1, partial ? 0 : Rows - 1 - first);
        publish(peers, rank, Done + secondSlot * FlagBytes, epoch + 1);
        asc_store_dev(counter, epoch + 2);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }
}
} // namespace dsv41::aot::resolve

extern "C" __attribute__((visibility("default"))) const char *dsv41_opt65_ag_v1_abi() noexcept {
    return R"([["bf16",[192],[1]],["bf16",[1536],[1]],["ui8",[4203008],[1]],"int64_t"])";
}
extern "C" __attribute__((visibility("default"))) void dsv41_opt65_ag_v1(void *source, void *output, void *inbox,
                                                                         int64_t rank_id, void *stream) noexcept {
    dsv41::aot::resolve::gatherGreedy<<<8, 0, static_cast<aclrtStream>(stream)>>>(
        (uint16_t *)source, (uint16_t *)output, (uint8_t *)inbox, rank_id);
}
extern "C" __attribute__((visibility("default"))) const char *dsv41_verify_resolve_t6_v1_abi() noexcept {
    return R"([["bf16",[6,16160],[16160,1]],"int64_t","int64_t","int64_t",["i32",[72],[1]],["i64",[6],[1]],["i32",[2],[1]],["ui8",[4203008],[1]],"int64_t"])";
}
extern "C" __attribute__((visibility("default"))) void
dsv41_verify_resolve_t6_v1(void *x, int64_t cache, int64_t s0, int64_t s1, void *scratch, void *out, void *sizes,
                           void *window, int64_t rank_id, void *stream) noexcept {
    dsv41::aot::resolve::verify<<<16, 0, static_cast<aclrtStream>(stream)>>>(
        (bfloat16_t *)x, cache, s0, s1, (int32_t *)scratch, (int64_t *)out, (int32_t *)sizes, (uint8_t *)window,
        rank_id);
}
