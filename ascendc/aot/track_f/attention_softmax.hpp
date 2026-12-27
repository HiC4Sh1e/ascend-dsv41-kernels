// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_cache.hpp"

namespace dsv41::aot::track_f::attn {
// Each plane starts at a 32-byte boundary; the first two are also the
// normalized partial's split-row statistics (peak followed by denominator).
enum Plane : int { Peak = 0, Sum = 16, Factor = 32, Unscaled = 48 };

__simd_vf__ inline void startRow(__ubuf__ float* state, __ubuf__ float* sink, float inverse, int continuation) {
    auto all = asc_create_mask_b32(PAT_ALL);
    vector_float prior, total;
    vector_bool absent, positive;
    vector_int32_t split;
    asc_loadalign(prior, sink);
    asc_duplicate_scalar(split, continuation);
    asc_eq_scalar(absent, (vector_int32_t&)prior, -8388608, all);
    asc_eq_scalar(positive, (vector_int32_t&)prior, 2139095040, all);
    asc_mul_scalar(prior, prior, inverse, all);
    asc_duplicate_scalar_merge(prior, -3.4028234663852886e38f, absent);
    asc_duplicate_scalar_merge(prior, 3.4028234663852886e38f, positive);
    asc_duplicate_scalar(total, 1.f);
    asc_duplicate_scalar_merge(total, 0.f, absent);
    asc_eq_scalar(absent, split, 1, all);
    asc_duplicate_scalar_merge(prior, -3.4028234663852886e38f, absent);
    asc_duplicate_scalar_merge(total, 0.f, absent);
    uint32_t heads = 8;
    auto active = asc_update_mask_b32(heads);
    asc_storealign(state + Unscaled, prior, active);
    asc_storealign(state + Sum, total, active);
}

// Reduce alternating columns separately, then combine. The cube sees the
// rounded BF16 probabilities, while the denominator retains full precision.
__simd_vf__ inline void softmax(__ubuf__ float* scores, __ubuf__ Bf* probabilities,
                                __ubuf__ float* state, int valid, float scale) {
    auto all = asc_create_mask_b32(PAT_ALL);
    auto halves = asc_create_mask_b16(PAT_ALL);
    vector_bool dropEven, dropOdd;
    vector_int32_t col, minusInf;
    asc_duplicate_scalar(minusInf, -8388608);
    asc_arange(col, 0);
    asc_mul_scalar(col, col, 2, all);
    asc_ge_scalar(dropEven, col, valid, all);
    asc_add_scalar(col, col, 1, all);
    asc_ge_scalar(dropOdd, col, valid, all);
    for (int head = 0; head < 8; ++head) {
        vector_float even, odd, peak, prior, factor, total, a, b;
        asc_loadalign_deintlv(even, odd, scores + head * 128);
        asc_select(even, (vector_float&)minusInf, even, dropEven);
        asc_select(odd, (vector_float&)minusInf, odd, dropOdd);
        asc_loadalign_brc(prior, state + Unscaled + head);
        asc_loadalign_brc(total, state + Sum + head);
        asc_reduce_max(a, even, all);
        asc_reduce_max(b, odd, all);
        asc_max(peak, a, b, all);
        asc_duplicate(peak, peak, all);
        asc_max(peak, peak, prior, all);
        asc_storealign_1st(state + Unscaled + head, peak);
        asc_mul_scalar(peak, peak, scale, all);
        asc_mul_scalar(prior, prior, scale, all);
        asc_exp_sub(factor, prior, peak, all);
        asc_storealign_1st(state + Factor + head, factor);
        asc_storealign_1st(state + Peak + head, peak);
        asc_mul_scalar(even, even, scale, all);
        asc_mul_scalar(odd, odd, scale, all);
        asc_exp_sub(even, even, peak, all);
        asc_exp_sub(odd, odd, peak, all);
        asc_reduce_sum(a, even, all);
        asc_reduce_sum(b, odd, all);
        asc_add(a, a, b, all);
        asc_madd(total, factor, a, all);
        asc_storealign_1st(state + Sum + head, total);
        Vec lo, hi;
        asc_float2bfloat16_rn(lo, even, all, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(hi, odd, all, ASC_POSITION_ODD);
        asc_add(lo, lo, hi, halves);
        asc_storealign(probabilities + head * 16, lo, (uint16_t)9, (uint16_t)0, halves);
    }
}

__simd_callee__ inline void rounded(__ubuf__ Bf* out, vector_float x, vector_bool mask) {
    Vec packed;
    asc_float2bfloat16_rn(packed, x, mask, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)out, (vector_uint32_t&)packed, mask);
}

template<bool First, bool Last, bool Partial>
__simd_vf__ inline void update(__ubuf__ float* state, __ubuf__ float* acc, __ubuf__ Bf* out) {
    auto all = asc_create_mask_b32(PAT_ALL);
    for (int head = 0; head < 8; ++head) {
        vector_float factor, norm, divisor;
        if constexpr (!First) asc_loadalign_brc(factor, state + Factor + head);
        if constexpr (Last) {
            asc_duplicate_scalar(norm, 1.f);
            asc_loadalign_brc(divisor, state + Sum + head);
            asc_div(norm, norm, divisor, all);
        }
        #pragma unroll
        for (int col = 0; col < 512; col += 64) {
            int offset = head * 512 + col;
            vector_float x, partial;
            asc_loadalign(x, acc + offset);
            if constexpr (!First) {
                asc_loadalign(partial, acc + 4096 + offset);
                asc_mul(x, x, factor, all);
                asc_add(x, x, partial, all);
            }
            if constexpr (Last) asc_mul(x, x, norm, all);
            if constexpr (Last && !Partial) rounded(out + offset, x, all);
            else asc_storealign(acc + offset, x, all);
        }
    }
}

// One AIV owns a head. Accumulate split parts in increasing slot order.
__simd_vf__ inline void mergeHead(__ubuf__ float* stats, __ubuf__ float* values,
                                  __ubuf__ Bf* dst, int head, int parts) {
    auto all = asc_create_mask_b32(PAT_ALL);
    vector_float peak, total, x, weight;
    asc_duplicate_scalar(peak, -1.e38f);
    asc_duplicate_scalar(total, 0.f);
    for (int p = 0; p < parts; ++p) {
        asc_loadalign_brc(x, stats + p * 32 + head);
        asc_max(peak, peak, x, all);
    }
    for (int p = 0; p < parts; ++p) {
        asc_loadalign_brc(x, stats + p * 32 + head);
        asc_loadalign_brc(weight, stats + p * 32 + head + 16);
        asc_exp_sub(x, x, peak, all);
        asc_mul(weight, weight, x, all);
        asc_add(total, total, weight, all);
        asc_storealign_1st(stats + 256 + p, weight);
    }
    asc_mem_bar(VST_VLD);
    asc_loadalign(weight, stats + 256);
    asc_div(weight, weight, total, all);
    asc_storealign(stats + 320, weight, all);
    asc_mem_bar(VST_VLD);
    for (int col = 0; col < 512; col += 64) {
        asc_loadalign_brc(weight, stats + 320);
        asc_loadalign(x, values + col);
        asc_mul(x, x, weight, all);
        for (int p = 1; p < parts; ++p) {
            vector_float y;
            asc_loadalign_brc(weight, stats + 320 + p);
            asc_loadalign(y, values + p * 512 + col);
            asc_madd(y, weight, x, all);
            x = y;
        }
        rounded(dst + col, x, all);
    }
}

__simd_vf__ inline void zeroRow(__ubuf__ Bf* out) {
    Vec zero;
    auto mask = asc_create_mask_b16(PAT_ALL);
    asc_duplicate_scalar(zero, __builtin_bit_cast(Bf, (uint16_t)0), mask);
    for (int offset = 0; offset < 4096; offset += 128) asc_storealign(out + offset, zero, mask);
}
}  // namespace dsv41::aot::track_f::attn
