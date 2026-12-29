// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"

namespace dsv41::aot::fp4 {
using Float = vector_float;
using Bits = vector_uint32_t;
using Pair = vector_fp4x2_e2m1_t;

__simd_callee__ inline void loadBf(Float &value, __ubuf__ bfloat16_t *src) {
    vector_bfloat16_t raw;
    asc_loadalign_unpack(raw, src);
    asc_bfloat162float(value, raw, asc_create_mask_b32(PAT_ALL));
}
__simd_callee__ inline void storeBf(__ubuf__ bfloat16_t *dst, Float value) {
    vector_bfloat16_t rounded;
    auto all = asc_create_mask_b32(PAT_ALL);
    asc_float2bfloat16_rn(rounded, value, all, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t *)dst, (Bits &)rounded, all);
}

__simd_callee__ inline void upperLanes(Bits &upper) {
    Bits lanes, lowMask, low;
    auto all = asc_create_mask_b32(PAT_ALL);
    asc_arange((vector_int32_t &)lanes, 0);
    asc_duplicate_scalar(lowMask, 31);
    asc_and(low, lanes, lowMask, all);
    asc_add_scalar(upper, low, 32, all);
}

// One E8M0 scale per 32 lanes. Round the mantissa before extracting the
// exponent, then use 254 - e to build its reciprocal as an FP32 bit pattern.
template <bool Tail = false> __simd_callee__ inline void normalize(Float &value, Bits &exponent, Bits upper) {
    auto all = asc_create_mask_b32(PAT_ALL);
    auto first = asc_create_mask_b32(PAT_VL32);
    Bits origin, rounding, bias, ceiling, reciprocal;
    asc_duplicate_scalar(origin, 0);
    asc_duplicate_scalar(rounding, 0x003fffff);
    asc_duplicate_scalar(bias, 2);
    asc_duplicate_scalar(ceiling, 253);
    asc_duplicate_scalar(reciprocal, 254);
    Float magnitude, peak, lo, maxima, tiny, clamped;
    asc_duplicate_scalar(tiny, 1.e-30f);
    asc_abs(magnitude, value, all);
    asc_reduce_max(peak, magnitude, first);
    asc_gather(lo, peak, origin);
    if constexpr (Tail) {
        maxima = lo;
    } else {
        Float highLanes, highPeak, hi;
        asc_gather(highLanes, magnitude, upper);
        asc_reduce_max(highPeak, highLanes, first);
        asc_gather(hi, highPeak, origin);
        asc_select(maxima, lo, hi, first);
    }
    asc_max(clamped, maxima, tiny, all);
    Bits rounded, field, shifted, inverseExponent, inverse;
    asc_add(rounded, (Bits &)clamped, rounding, all);
    asc_shiftright_scalar(field, rounded, 23, all);
    asc_sub(shifted, field, bias, all);
    asc_min(exponent, shifted, ceiling, all);
    asc_sub(inverseExponent, reciprocal, exponent, all);
    asc_shiftleft_scalar(inverse, inverseExponent, 23, all);
    asc_mul(value, value, (Float &)inverse, all);
}

__simd_callee__ inline void writeScale(__ubuf__ uint8_t *dst, Bits exponent, Bits upper) {
    Bits high;
    asc_gather(high, exponent, upper);
    asc_storealign_1st(dst, (vector_uint8_t &)exponent);
    asc_storealign_1st(dst + 1, (vector_uint8_t &)high);
}

__simd_callee__ inline void pack128(Pair &packed, __ubuf__ bfloat16_t *bf, __ubuf__ fp4x2_e2m1_t *tmp,
                                    __ubuf__ uint32_t *words, __ubuf__ uint8_t *dst) {
    vector_bfloat16_t block;
    asc_loadalign(block, bf);
    asc_bfloat162e2m1x2_rn(packed, block, asc_create_mask_b16(PAT_ALL));
    // Collapse the quarter-register FP4 layout into contiguous bytes.
    asc_storealign(tmp, packed, asc_create_mask_b8(PAT_ALL));
    asc_mem_bar(VST_VLD);
    Bits lanes;
    asc_loadalign(lanes, words);
    asc_storealign_pack_quarter((__ubuf__ float *)dst, (Float &)lanes, asc_create_mask_b32(PAT_ALL));
}

__simd_callee__ inline void unpack128(__ubuf__ bfloat16_t *bf, Pair packed) {
    vector_bfloat16_t reconstructed;
    asc_e2m1x22bfloat16(reconstructed, packed, asc_create_mask_b8(PAT_ALL), ASC_DISPERSE_FIRST_QUARTER);
    asc_storealign(bf, reconstructed, asc_create_mask_b16(PAT_ALL));
}

__simd_callee__ inline void residual(Float &value, Bits &exponent, __ubuf__ bfloat16_t *bf, int shift) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Float reconstructed, difference;
    loadBf(reconstructed, bf);
    asc_sub(difference, value, reconstructed, all);
    asc_mul_scalar(value, difference, shift == 2 ? 4.0f : 8.0f, all);
    Bits decrement;
    asc_duplicate_scalar(decrement, shift);
    asc_sub(exponent, exponent, decrement, all);
}

// Each stripe holds up to eight groups of 128 values. Preserve the
// 512-byte scratch pitch even when only part of each plane is active.
template <int Groups = 8>
__simd_vf__ inline void quantizeStripe(__ubuf__ bfloat16_t *src, __ubuf__ bfloat16_t *bf,
                                       __ubuf__ fp4x2_e2m1_t *tmp, __ubuf__ uint32_t *words, __ubuf__ uint8_t *q,
                                       __ubuf__ uint8_t *scales) {
    Bits upper;
    upperLanes(upper);
    for (int group = 0; group < Groups; ++group) {
        Float left, right;
        Bits leftExp, rightExp;
        loadBf(left, src + group * 128);
        loadBf(right, src + group * 128 + 64);
        normalize(left, leftExp, upper);
        normalize(right, rightExp, upper);
#pragma unroll 4
        for (int plane = 0; plane < 4; ++plane) {
            storeBf(bf, left);
            storeBf(bf + 64, right);
            asc_mem_bar(VST_VLD);
            Pair packed;
            auto dst = q + plane * 512 + group * 64;
            if constexpr (Groups == 8) {
                pack128(packed, bf, tmp, words, dst);
            } else {
                // Each FP4 pair already occupies the low byte of a word.
                // Compact directly, keeping the FP4 register for the residual.
                vector_bfloat16_t rounded;
                asc_loadalign(rounded, bf);
                asc_bfloat162e2m1x2_rn(packed, rounded, asc_create_mask_b16(PAT_ALL));
                asc_storealign_pack_quarter((__ubuf__ float *)dst, (Float &)packed, asc_create_mask_b32(PAT_ALL));
            }
            writeScale(scales + plane * 32 + group * 4, leftExp, upper);
            writeScale(scales + plane * 32 + group * 4 + 2, rightExp, upper);
            if (plane < 3) {
                unpack128(bf, packed);
                asc_mem_bar(VST_VLD);
                residual(left, leftExp, bf, plane == 0 ? 2 : 3);
                residual(right, rightExp, bf + 64, plane == 0 ? 2 : 3);
            }
        }
    }
    asc_mem_bar(VST_VLD);
}

// Accumulate four BF16 slices in their original left-to-right order.
template <int Layout>
__simd_callee__ inline void swiglu(Float &result, __ubuf__ bfloat16_t *src, Float weight, Float zero) {
    auto all = asc_create_mask_b32(PAT_ALL);
    constexpr int Up = Layout ? 64 : 288;
    constexpr int Width = Layout ? 640 : 576;
    Float gate, up;
    loadBf(gate, src);
    loadBf(up, src + Up);
#pragma unroll 3
    for (int slice = 1; slice < 4; ++slice) {
        Float gateSlice, upSlice;
        loadBf(gateSlice, src + slice * Width);
        loadBf(upSlice, src + slice * Width + Up);
        asc_add(gate, gate, gateSlice, all);
        asc_add(up, up, upSlice, all);
    }
    asc_min_scalar(gate, gate, 10.f, all);
    asc_min_scalar(up, up, 10.f, all);
    asc_max_scalar(up, up, -10.f, all);
    Float negExp, denominator, activation, product;
    asc_exp_sub(negExp, zero, gate, all);
    asc_add_scalar(denominator, negExp, 1.f, all);
    asc_div(activation, gate, denominator, all);
    asc_mul(product, activation, up, all);
    asc_mul(result, product, weight, all);
}

template <int Planes, int Layout = 0>
__simd_vf__ inline void quantizeGate(__ubuf__ float *probability, float multiplier, __ubuf__ bfloat16_t *src,
                                     __ubuf__ bfloat16_t *bf, __ubuf__ fp4x2_e2m1_t *tmp, __ubuf__ uint32_t *words,
                                     __ubuf__ uint8_t *q, __ubuf__ uint8_t *scales) {
    auto first = asc_create_mask_b32(PAT_VL32);
    Float zero, prob, weight, a, b, c, d, tail;
    asc_duplicate_scalar(zero, 0.f);
    asc_loadalign_brc(prob, probability);
    asc_mul_scalar(weight, prob, multiplier, asc_create_mask_b32(PAT_ALL));
    swiglu<Layout>(a, src, weight, zero);
    swiglu<Layout>(b, src + (Layout ? 128 : 64), weight, zero);
    swiglu<Layout>(c, src + (Layout ? 256 : 128), weight, zero);
    swiglu<Layout>(d, src + (Layout ? 384 : 192), weight, zero);
    swiglu<Layout>(tail, src + (Layout ? 512 : 256), weight, zero);
    if constexpr (Layout == 2) asc_select(a, zero, a, first);
    else asc_select(tail, tail, zero, first);
    Bits upper, ea, eb, ec, ed, et, unit;
    upperLanes(upper);
    asc_duplicate_scalar(unit, 127);
    normalize(a, ea, upper);
    normalize(b, eb, upper);
    normalize(c, ec, upper);
    normalize(d, ed, upper);
    normalize<Layout != 2>(tail, et, upper);
    // The peer owns one 32-channel group. Keep its exponent neutral on every plane.
    if constexpr (Layout == 2) asc_select(ea, unit, ea, first);
    if constexpr (Layout == 2) asc_select(a, zero, a, first);
    else asc_select(tail, tail, zero, first);

// Nine live groups, one zero group with unit scale. DMA keeps 160 bytes
// from the 192-byte scratch row after packing three 128-element blocks.
#pragma unroll
    for (int plane = 0; plane < Planes; ++plane) {
        storeBf(bf, a);
        storeBf(bf + 64, b);
        storeBf(bf + 128, c);
        storeBf(bf + 192, d);
        storeBf(bf + 256, tail);
        storeBf(bf + 320, zero);
        asc_mem_bar(VST_VLD);
        Pair ab, cd, padded;
        pack128(ab, bf, tmp, words, q + plane * 192);
        pack128(cd, bf + 128, tmp, words, q + plane * 192 + 64);
        pack128(padded, bf + 256, tmp, words, q + plane * 192 + 128);
        writeScale(scales + 32 * plane, ea, upper);
        writeScale(scales + 32 * plane + 2, eb, upper);
        writeScale(scales + 32 * plane + 4, ec, upper);
        writeScale(scales + 32 * plane + 6, ed, upper);
        if constexpr (Layout == 2) {
            writeScale(scales + 32 * plane + 8, et, upper);
        } else {
            asc_storealign_1st(scales + 32 * plane + 8, (vector_uint8_t &)et);
            asc_storealign_1st(scales + 32 * plane + 9, (vector_uint8_t &)unit);
        }
        if (plane + 1 < Planes) {
            unpack128(bf, ab);
            unpack128(bf + 128, cd);
            unpack128(bf + 256, padded);
            asc_mem_bar(VST_VLD);
            int shift = (Planes == 2 || plane > 0) ? 3 : 2;
            residual(a, ea, bf, shift);
            residual(b, eb, bf + 64, shift);
            residual(c, ec, bf + 128, shift);
            residual(d, ed, bf + 192, shift);
            residual(tail, et, bf + 256, shift);
            if constexpr (Layout == 2) asc_select(a, zero, a, first);
            else asc_select(tail, tail, zero, first);
        }
    }
    asc_mem_bar(VST_VLD);
}
} // namespace dsv41::aot::fp4
