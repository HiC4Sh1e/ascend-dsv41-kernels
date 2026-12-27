// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_routed.hpp"
#include "moe_fp4.hpp"

namespace dsv41::aot::layer::experts {
// Number of keys preceding each lane. Three accumulators shorten the integer chain.
__simd_callee__ inline void countBefore(Int &count, Int key, __ubuf__ int32_t *entry, Int one, Int zero) {
    auto all = full();
    Int other; vector_bool before;
    asc_loadalign_brc(other, entry); asc_gt(before, key, other, all);
    asc_select(other, one, zero, before); asc_add(count, count, other, all);
}

// Sort by expert, descending probability and original lane. Each active
// expert publishes one descriptor plus the two inverse routing maps.
__simd_vf__ inline void deduplicate(__ubuf__ int32_t *ids, __ubuf__ float *prob, __ubuf__ int32_t *keys,
                                    __ubuf__ int32_t *meta, __ubuf__ int32_t *ordered) {
    auto all = full();
    Int lane, zero, one, wrap, maxScore;
    asc_arange(lane, 0);
    asc_duplicate_scalar(zero, 0); asc_duplicate_scalar(one, 1);
    asc_duplicate_scalar(wrap, LaneMask); asc_duplicate_scalar(maxScore, 65535);
    vector_bool valid; asc_lt_scalar(valid, lane, Routes, all);
    Int expert, unused, key, score;
    // Pack the 10-bit expert ID, 16-bit inverted score and 6-bit route ID.
    asc_loadalign_deintlv(expert, unused, ids);
    Float weight; asc_max_scalar(weight, load(prob), 0.f, all);
    Bits high;
    asc_shiftright_scalar(high, (Bits &)weight, 15, all); asc_min(score, (Int &)high, maxScore, all);
    asc_sub(score, maxScore, score, all);
    asc_shiftleft_scalar(key, expert, 22, all);
    asc_shiftleft_scalar(score, score, 6, all); asc_or(key, key, score, all);
    asc_or(key, key, lane, all); asc_storealign(keys, key, all);
    asc_storealign(meta, zero, all); asc_storealign(meta + 64, zero, all);
    asc_mem_bar(VST_VLD);
    Int left = zero, middle = zero, right = zero, rank;
#pragma unroll 2
    for (int i = 0; i < Routes; i += 3) {
        countBefore(left, key, keys + i, one, zero);
        countBefore(middle, key, keys + i + 1, one, zero);
        countBefore(right, key, keys + i + 2, one, zero);
    }
    asc_add(rank, left, middle, all); asc_add(rank, rank, right, all);
    asc_scatter(ordered, key, (Bits &)rank, valid);
    asc_mem_bar(VST_VLD);
    Int sorted, sentinel, route, prev, previousExpert, prefix;
    asc_loadalign(sorted, ordered); asc_duplicate_scalar(sentinel, 0x7fffffff);
    asc_select(sorted, sorted, sentinel, valid); asc_shiftright_scalar(expert, sorted, 22, all);
    asc_and(route, sorted, wrap, all);
    asc_add_scalar(prev, lane, 63, all); asc_and(prev, prev, wrap, all);
    asc_gather(previousExpert, expert, (Bits &)prev);
    vector_bool first;
    asc_ne(first, expert, previousExpert, valid); asc_select(prefix, one, zero, first);
#pragma unroll 6
    for (int level = 0; level < 6; ++level) {
        int step = 1 << level;
        vector_bool active; Int back, add;
        asc_ge_scalar(active, lane, step, all);
        asc_add_scalar(back, lane, 64 - step, all); asc_and(back, back, wrap, all);
        asc_gather(add, prefix, (Bits &)back); asc_select(add, add, zero, active);
        asc_add(prefix, prefix, add, all);
    }
    Int unique, total, factor, token, tokenMask, count;
    asc_sub(unique, prefix, one, all);
    asc_reduce_max(total, prefix, valid); asc_storealign_1st(meta, total);
    // floor(route * 43 / 256) = route / 6 for route in [0, 36).
    asc_duplicate_scalar(factor, 43);
    asc_mul(token, route, factor, all); asc_shiftright_scalar(token, token, 8, all);
    tokenMask = zero;
#pragma unroll
    for (int index = 0; index < Tokens; ++index) {
        Int id, bit; vector_bool match;
        asc_duplicate_scalar(id, index); asc_duplicate_scalar(bit, 1 << index);
        asc_eq(match, token, id, all); asc_select(tokenMask, bit, tokenMask, match);
    }
    asc_select(tokenMask, tokenMask, zero, valid);
    asc_select(count, one, zero, valid);
#pragma unroll 3
    for (int level = 0; level < 3; ++level) {
        Int next, peer, mask, increment; vector_bool same;
        asc_add_scalar(next, lane, 1 << level, all); asc_and(next, next, wrap, all);
        asc_gather(peer, expert, (Bits &)next); asc_eq(same, expert, peer, valid);
        asc_gather(mask, tokenMask, (Bits &)next); asc_select(mask, mask, zero, same);
        asc_or(tokenMask, tokenMask, mask, all);
        asc_gather(increment, count, (Bits &)next); asc_select(increment, increment, zero, same);
        asc_add(count, count, increment, all);
    }
    Int desc, begin, index, packed;
    // Descriptor fields from low to high: expert, token bitmap, first route, count.
    asc_shiftleft_scalar(tokenMask, tokenMask, 10, all); asc_or(desc, expert, tokenMask, all);
    asc_shiftleft_scalar(begin, lane, 16, all);
    asc_shiftleft_scalar(count, count, 22, all); asc_or(begin, begin, count, all);
    asc_or(desc, desc, begin, all); asc_scatter(meta, desc, (Bits &)prefix, first);
    asc_add_scalar(index, lane, OrderedRoute, all); asc_scatter(meta, route, (Bits &)index, valid);
    asc_shiftleft_scalar(packed, unique, 3, all); asc_or(packed, packed, token, all);
    asc_add_scalar(index, lane, ExpertToken, all); asc_scatter(meta, packed, (Bits &)index, valid);
    asc_mem_bar(VST_VLD);
}

// W2 accumulates each expert in FP32; only the complete tile is rounded.
template<bool Clear> __simd_vf__ inline void finishTile(__ubuf__ float *src, __ubuf__ bfloat16_t *dst) {
#pragma unroll 5
    for (int col = 0; col < Tokens * DownTile; col += 64) {
        if constexpr (Clear) asc_storealign(src + col, scalar(0), full());
        else pack(dst + col, load(src + col), full());
    }
    asc_mem_bar(VST_VLD);
}

template<int Count> __simd_vf__ inline void addTile(__ubuf__ float *src, __ubuf__ float *dst) {
#pragma unroll 3
    for (int base = 0; base < Packed; base += 64) {
        auto mask = full();
        if (base == 128) mask = asc_create_mask_b32(PAT_VL32);
        auto p = src + base;
        Float sum, acc;
        asc_add(sum, load(p), load(p + Packed), mask);
        if constexpr (Count >= 3) {
            Float tail = load(p + 2 * Packed);
            if constexpr (Count == 4) asc_add(tail, tail, load(p + 3 * Packed), mask);
            asc_add(sum, sum, tail, mask);
        }
        asc_add(acc, load(dst + base), sum, mask);
        asc_storealign(dst + base, acc, mask);
    }
    asc_mem_bar(VST_VLD);
}
template<class Args> __aicore__ inline void activate(const Args &a, int lane) {
    auto table = (__ubuf__ int32_t *)0;
    auto src = (__ubuf__ bfloat16_t *)(table + 128);
    auto weight = (__ubuf__ float *)(src + 5 * GateWidth);
    auto bf = (__ubuf__ bfloat16_t *)(weight + 8);
    auto packed = (__ubuf__ uint8_t *)(bf + 128);
    auto scales = packed + 4 * 192;
    asc_sync_block_wait(PIPE_S, 1);
    if (lane == 1) { read(table, a.n1_meta, 512); asc_sync(); }
    int unique = lane == 1 ? table[0] : 0, split = splitWave(unique);
    for (int wave = 0; wave < 2; ++wave) {
        if (wave) asc_sync_block_wait(PIPE_S, 5);
        for (int route = block_idx; lane == 1 && route < Routes; route += Cores) {
            int entry = table[ExpertToken + route], expert = entry >> 3, token = entry & 7;
            if (wave == 0 ? expert >= split : expert < split || expert >= unique) continue;
            int desc = table[Descriptor + expert], count = (desc >> 22) & LaneMask;
            int rank = route - ((desc >> 16) & LaneMask);
            int slices = planes(count, rank);
            int row = expert * 16 + rowOffset(count, rank);
            read(src, a.gu4 + (expert * Tokens + token) * 4 * GateWidth, 4608);
            read(weight, a.n1_prob + table[OrderedRoute + route], 4);
            asc_sync();
            if (slices == 4) quantizeGate<4>(weight, a.n1_mult, src, bf, packed, scales);
            else if (slices == 3) quantizeGate<3>(weight, a.n1_mult, src, bf, packed, scales);
            else quantizeGate<2>(weight, a.n1_mult, src, bf, packed, scales);
            asc_sync();
            write(a.q4 + row * Packed, packed, Packed, 0, slices, Packed, 192);
            write(a.sf4 + row * 32, scales, slices * 32);
            asc_sync_pipe(PIPE_MTE3);
        }
        if (wave == 0) publish<PIPE_MTE3, 3>();
        else publish<PIPE_MTE3, 4>();
    }
}

__aicore__ inline void consume(__gm__ int32_t *meta, __gm__ bfloat16_t *partial) {
    auto ring = (__ubuf__ float *)0;
    auto accum = ring + 2 * OutputPlane;
    auto bf = (__ubuf__ bfloat16_t *)(accum + Tokens * DownTile);
    auto table = (__ubuf__ int32_t *)(bf + Tokens * DownTile);
    read(table, meta, 512); asc_sync();
    int unique = table[0];
    for (int job = block_idx; job < 64; job += Cores) {
        finishTile<true>(accum, bf);
        for (int expert = job % 4; expert < unique; expert += 4) {
            int desc = table[Descriptor + expert];
            int begin = (desc >> 16) & LaneMask, count = (desc >> 22) & LaneMask;
            for (int side = 0; side < 2; ++side) {
                if (count > 0) asc_sync_intra_wait(PIPE_V, 13 + side);
                int row = 0;
                for (int rank = 0; rank < count; ++rank) {
                    int token = table[ExpertToken + begin + rank] & 7;
                    int slices = planes(count, rank);
                    auto src = ring + side * OutputPlane + row * Packed;
                    auto dst = accum + token * DownTile + side * Packed;
                    if (slices == 4) addTile<4>(src, dst);
                    else if (slices == 3) addTile<3>(src, dst);
                    else addTile<2>(src, dst);
                    row += slices;
                }
                if (count > 0) asc_sync_intra_arrive(PIPE_V, 13 + side);
            }
        }
        asc_lock(PIPE_V, 11); finishTile<false>(accum, bf); asc_unlock(PIPE_V, 11);
        asc_sync();
        asc_lock(PIPE_MTE3, 11);
        write(partial + job % 4 * Tokens * Hidden + job / 4 * DownTile, bf, 640, 0, Tokens, Hidden * 2, 640);
        asc_unlock(PIPE_MTE3, 11);
        // Push40 consumes the first 2560 columns while the second half is still in flight.
        if (job < 32) ffts_cross_core_sync(PIPE_MTE3, ffts(12));
    }
    asc_sync_block_wait(PIPE_S, 12);
}
} // namespace dsv41::aot::layer::experts
