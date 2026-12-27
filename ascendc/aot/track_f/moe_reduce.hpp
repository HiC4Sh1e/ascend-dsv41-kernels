// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_routed.hpp"
#include "moe_fp4.hpp"

namespace dsv41::aot::track_f::experts {
// Sort by expert, descending probability and original lane. Each active
// expert publishes one descriptor plus the two inverse routing maps.
template<int Tokens, int Routes>
__simd_vf__ inline void deduplicate(__ubuf__ int32_t *ids, __ubuf__ float *prob, __ubuf__ int32_t *keys,
                                    __ubuf__ int32_t *meta, __ubuf__ int32_t *ordered) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Int lane, zero, one, wrap, maxScore;
    asc_arange(lane, 0);
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(one, 1);
    asc_duplicate_scalar(wrap, LaneMask);
    asc_duplicate_scalar(maxScore, 65535);
    vector_bool valid;
    asc_lt_scalar(valid, lane, Routes, all);
    Int expert, unused, key, score;
    Float weight;
    asc_loadalign_deintlv(expert, unused, ids);
    asc_loadalign(weight, prob);
    asc_max_scalar(weight, weight, 0.f, all);
    Bits high;
    asc_shiftright_scalar(high, (Bits &)weight, 15, all);
    asc_min(score, (Int &)high, maxScore, all);
    asc_sub(score, maxScore, score, all);
    asc_shiftleft_scalar(key, expert, 22, all);
    asc_shiftleft_scalar(score, score, 6, all);
    asc_or(key, key, score, all);
    asc_or(key, key, lane, all);
    asc_storealign(keys, key, all);
    asc_storealign(meta, zero, all);
    asc_storealign(meta + 64, zero, all);
    asc_mem_bar(VST_VLD);
    // Separate accumulators shorten the serial integer chain without changing the stable rank.
    Int left = zero, middle = zero, right = zero, rank;
#pragma unroll 2
    for (int i = 0; i < Routes; i += 3) {
        Int lo, mid, hi;
        vector_bool beforeLo, beforeMid, beforeHi;
        asc_loadalign_brc(lo, keys + i);
        asc_loadalign_brc(mid, keys + i + 1);
        asc_loadalign_brc(hi, keys + i + 2);
        asc_gt(beforeLo, key, lo, all);
        asc_gt(beforeMid, key, mid, all);
        asc_gt(beforeHi, key, hi, all);
        asc_select(lo, one, zero, beforeLo);
        asc_select(mid, one, zero, beforeMid);
        asc_select(hi, one, zero, beforeHi);
        asc_add(left, left, lo, all);
        asc_add(middle, middle, mid, all);
        asc_add(right, right, hi, all);
    }
    asc_add(rank, left, middle, all);
    asc_add(rank, rank, right, all);
    asc_scatter(ordered, key, (Bits &)rank, valid);
    asc_mem_bar(VST_VLD);
    Int sorted, sentinel, route, prev, previousExpert, prefix;
    asc_loadalign(sorted, ordered);
    asc_duplicate_scalar(sentinel, 0x7fffffff);
    asc_select(sorted, sorted, sentinel, valid);
    asc_shiftright_scalar(expert, sorted, 22, all);
    asc_and(route, sorted, wrap, all);
    asc_add_scalar(prev, lane, 63, all);
    asc_and(prev, prev, wrap, all);
    asc_gather(previousExpert, expert, (Bits &)prev);
    vector_bool first;
    asc_ne(first, expert, previousExpert, valid);
    asc_select(prefix, one, zero, first);
#pragma unroll 6
    for (int level = 0; level < 6; ++level) {
        int step = 1 << level;
        vector_bool active;
        Int back, add;
        asc_ge_scalar(active, lane, step, all);
        asc_add_scalar(back, lane, 64 - step, all);
        asc_and(back, back, wrap, all);
        asc_gather(add, prefix, (Bits &)back);
        asc_select(add, add, zero, active);
        asc_add(prefix, prefix, add, all);
    }
    Int unique, total, factor, token, tokenMask, count;
    asc_sub(unique, prefix, one, all);
    asc_reduce_max(total, prefix, valid);
    asc_storealign_1st(meta, total);
    asc_duplicate_scalar(factor, Tokens == 5 ? 86 : 43);
    asc_mul(token, route, factor, all);
    asc_shiftright_scalar(token, token, 8, all);
    tokenMask = zero;
#pragma unroll
    for (int index = 0; index < Tokens; ++index) {
        Int id, bit;
        vector_bool match;
        asc_duplicate_scalar(id, index);
        asc_duplicate_scalar(bit, 1 << index);
        asc_eq(match, token, id, all);
        asc_select(tokenMask, bit, tokenMask, match);
    }
    asc_select(tokenMask, tokenMask, zero, valid);
    asc_select(count, one, zero, valid);
#pragma unroll 3
    for (int level = 0; level < 3; ++level) {
        Int next, peer, mask, increment;
        vector_bool same;
        asc_add_scalar(next, lane, 1 << level, all);
        asc_and(next, next, wrap, all);
        asc_gather(peer, expert, (Bits &)next);
        asc_eq(same, expert, peer, valid);
        asc_gather(mask, tokenMask, (Bits &)next);
        asc_select(mask, mask, zero, same);
        asc_or(tokenMask, tokenMask, mask, all);
        asc_gather(increment, count, (Bits &)next);
        asc_select(increment, increment, zero, same);
        asc_add(count, count, increment, all);
    }
    Int desc, begin, index, packed;
    asc_shiftleft_scalar(tokenMask, tokenMask, 10, all);
    asc_or(desc, expert, tokenMask, all);
    asc_shiftleft_scalar(begin, lane, 16, all);
    asc_shiftleft_scalar(count, count, 22, all);
    asc_or(begin, begin, count, all);
    asc_or(desc, desc, begin, all);
    asc_scatter(meta, desc, (Bits &)prefix, first);
    asc_add_scalar(index, lane, OrderedRoute, all);
    asc_scatter(meta, route, (Bits &)index, valid);
    asc_shiftleft_scalar(packed, unique, 3, all);
    asc_or(packed, packed, token, all);
    asc_add_scalar(index, lane, ExpertToken, all);
    asc_scatter(meta, packed, (Bits &)index, valid);
    asc_mem_bar(VST_VLD);
}

template<int Tokens> __simd_vf__ inline void clearTile(__ubuf__ float *accum) {
    Float zero;
    asc_duplicate_scalar(zero, 0.f);
#pragma unroll 5
    for (int row = 0; row < Tokens * 5; ++row)
        asc_storealign(accum + row * 64, zero, asc_create_mask_b32(PAT_ALL));
    asc_mem_bar(VST_VLD);
}

template <int Count> __simd_vf__ inline void addTile(__ubuf__ float *src, __ubuf__ float *dst) {
#pragma unroll 3
    for (int base = 0; base < Packed; base += 64) {
        auto mask = asc_create_mask_b32(PAT_ALL);
        if (base == 128)
            mask = asc_create_mask_b32(PAT_VL32);
        Float first, second, third, fourth, sum, acc;
        asc_loadalign(first, src + base);
        asc_loadalign(second, src + base + Packed);
        asc_add(sum, first, second, mask);
        if constexpr (Count >= 3) {
            asc_loadalign(third, src + base + Packed * 2);
            if constexpr (Count == 4) {
                asc_loadalign(fourth, src + base + Packed * 3);
                asc_add(third, third, fourth, mask);
            }
            asc_add(sum, sum, third, mask);
        }
        asc_loadalign(acc, dst + base);
        asc_add(acc, acc, sum, mask);
        asc_storealign(dst + base, acc, mask);
    }
    asc_mem_bar(VST_VLD);
}
template<int Tokens> __simd_vf__ inline void roundTile(__ubuf__ float *src, __ubuf__ bfloat16_t *dst) {
#pragma unroll 5
    for (int row = 0; row < Tokens * 5; ++row) {
        Float value;
        asc_loadalign(value, src + row * 64);
        storeBf(dst + row * 64, value);
    }
    asc_mem_bar(VST_VLD);
}
template<int Tokens, int Routes, int Cores>
__aicore__ inline void activate(__gm__ int32_t *meta, __gm__ bfloat16_t *gate, __gm__ float *prob, float multiplier,
                                __gm__ uint8_t *q, __gm__ uint8_t *sf) {
    auto table = (__ubuf__ int32_t *)0;
    auto src = (__ubuf__ bfloat16_t *)(table + 128);
    auto weight = (__ubuf__ float *)(src + 5 * GateWidth);
    auto bf = (__ubuf__ bfloat16_t *)(weight + 8);
    auto packed = (__ubuf__ uint8_t *)(bf + 128);
    auto scales = packed + 4 * 192;
    asc_sync_block_wait(PIPE_S, 1);
    read(table, meta, 512);
    asc_sync();
    int unique = table[0], split = splitWave<Tokens>(unique);
    for (int wave = 0; wave < 2; ++wave) {
        if (wave) asc_sync_block_wait(PIPE_S, 5);
        for (int route = block_idx; route < Routes; route += Cores) {
            int entry = table[ExpertToken + route], expert = entry >> 3, token = entry & 7;
            if (wave == 0 ? expert >= split : expert < split || expert >= unique)
                continue;
            int desc = table[Descriptor + expert];
            int count = (desc >> 22) & LaneMask;
            int rank = route - ((desc >> 16) & LaneMask);
            int slices = planes(count, rank);
            int row = expert * 16 + rowOffset(count, rank);
            read(src, gate + (expert * Tokens + token) * 4 * GateWidth, 4608);
            read(weight, prob + table[OrderedRoute + route], 4);
            asc_sync();
            if (slices == 4) quantizeGate<4>(weight, multiplier, src, bf, packed, scales);
            else if (slices == 3)
                quantizeGate<3>(weight, multiplier, src, bf, packed, scales);
            else quantizeGate<2>(weight, multiplier, src, bf, packed, scales);
            asc_sync();
            write(q + row * Packed, packed, Packed, 0, slices, Packed, 192);
            write(sf + row * 32, scales, slices * 32);
            asc_sync_pipe(PIPE_MTE3);
        }
        if (wave == 0) releaseVector<3>();
        else releaseVector<4>();
    }
}

template<int Tokens, int Cores>
__aicore__ inline void consume(__gm__ int32_t *meta, __gm__ bfloat16_t *partial) {
    auto ring = (__ubuf__ float *)0;
    auto accum = ring + 2 * OutputPlane;
    auto bf = (__ubuf__ bfloat16_t *)(accum + Tokens * DownTile);
    auto table = (__ubuf__ int32_t *)(bf + Tokens * DownTile);
    read(table, meta, 512);
    asc_sync();
    int unique = table[0];
    for (int job = block_idx; job < 64; job += Cores) {
        clearTile<Tokens>(accum);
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
                    else if (slices == 3)
                        addTile<3>(src, dst);
                    else addTile<2>(src, dst);
                    row += slices;
                }
                if (count > 0) asc_sync_intra_arrive(PIPE_V, 13 + side);
            }
        }
        asc_lock(PIPE_V, 11);
        roundTile<Tokens>(accum, bf);
        asc_unlock(PIPE_V, 11);
        asc_sync();
        asc_lock(PIPE_MTE3, 11);
        write(partial + job % 4 * Tokens * Hidden + job / 4 * DownTile, bf, 640, 0, Tokens, Hidden * 2, 640);
        asc_unlock(PIPE_MTE3, 11);
    }
}
} // namespace dsv41::aot::track_f::experts
