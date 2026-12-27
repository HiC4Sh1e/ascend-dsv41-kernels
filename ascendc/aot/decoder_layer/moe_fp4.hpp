// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hc.hpp"

namespace dsv41::aot::layer::experts {
using Float = vector_float;
using Bits = vector_uint32_t;
using Pair = vector_fp4x2_e2m1_t;

using hc::add, hc::load, hc::scalar, hc::full, hc::pack;

__simd_callee__ inline void upperLanes(Bits &upper) {
    Bits lanes, lowMask, low;
    auto all = full();
    asc_arange((vector_int32_t &)lanes, 0);
    asc_duplicate_scalar(lowMask, 31);
    asc_and(low, lanes, lowMask, all); asc_add_scalar(upper, low, 32, all);
}

// One E8M0 scale per 32 lanes. Round the mantissa before extracting the
// exponent, then use 254 - e to build its reciprocal as an FP32 bit pattern.
template <bool Tail = false> __simd_callee__ inline void normalize(Float &value, Bits &exponent, Bits upper) {
    auto all = full(), first = asc_create_mask_b32(PAT_VL32);
    Bits bias, ceiling, reciprocal;
    asc_duplicate_scalar(bias, 2); asc_duplicate_scalar(ceiling, 253);
    asc_duplicate_scalar(reciprocal, 254);
    Float magnitude, peak, lo, maxima, clamped;
    asc_abs(magnitude, value, all); asc_reduce_max(peak, magnitude, first);
    asc_duplicate(lo, peak, all);
    maxima = lo;
    if constexpr (!Tail) {
        Float highLanes, highPeak, hi;
        asc_gather(highLanes, magnitude, upper); asc_reduce_max(highPeak, highLanes, first);
        asc_duplicate(hi, highPeak, all);
        asc_select(maxima, lo, hi, first);
    }
    asc_max(clamped, maxima, scalar(1.e-30f), all);
    Bits rounded, field, shifted, inverseExponent, inverse;
    asc_add_scalar(rounded, (Bits &)clamped, 0x003fffff, all); asc_shiftright_scalar(field, rounded, 23, all);
    asc_sub(shifted, field, bias, all); asc_min(exponent, shifted, ceiling, all);
    asc_sub(inverseExponent, reciprocal, exponent, all); asc_shiftleft_scalar(inverse, inverseExponent, 23, all);
    asc_mul(value, value, (Float &)inverse, all);
}

__simd_callee__ inline void writeScale(__ubuf__ uint8_t *dst, Bits exponent, Bits upper) {
    Bits high; asc_gather(high, exponent, upper);
    asc_storealign_1st(dst, (vector_uint8_t &)exponent);
    asc_storealign_1st(dst + 1, (vector_uint8_t &)high);
}

__simd_callee__ inline void residual(Float &value, Bits &exponent, __ubuf__ bfloat16_t *bf, int shift) {
    auto all = full();
    Float reconstructed = load(bf), difference;
    asc_sub(difference, value, reconstructed, all);
    asc_mul_scalar(value, difference, shift == 2 ? 4.0f : 8.0f, all);
    Bits decrement; asc_duplicate_scalar(decrement, shift);
    asc_sub(exponent, exponent, decrement, all);
}

// One pair of vector registers becomes 64 FP4 bytes per residual plane.
// W13 uses four 512-byte planes. W2 packs 2 to 4 planes at pitch 192,
// truncating the final group to 32 valid lanes and 32 zeros on the DMA.
template<int Planes, int Pitch, bool Tail = false>
__simd_callee__ inline void decompose(Float left, Float right, Bits upper, __ubuf__ bfloat16_t *bf,
                                      __ubuf__ uint8_t *q, __ubuf__ uint8_t *scales) {
    Bits leftExp, rightExp;
    normalize<Tail>(left, leftExp, upper);
    if constexpr (!Tail) normalize(right, rightExp, upper);
    auto halfMask = asc_create_mask_b32(PAT_VL32);
#pragma unroll
    for (int plane = 0; plane < Planes; ++plane) {
        if constexpr (Tail) asc_select(left, left, right, halfMask);
        pack(bf, left, full()); pack(bf + 64, right, full());
        asc_mem_bar(VST_VLD);
        vector_bfloat16_t block;
        Pair packed;
        asc_loadalign(block, bf); asc_bfloat162e2m1x2_rn(packed, block, asc_create_mask_b16(PAT_ALL));
        asc_storealign_pack_quarter((__ubuf__ float *)(q + plane * Pitch), (Float &)packed, full());
        auto scale = scales + plane * 32;
        if constexpr (Tail) {
            Bits unit; asc_duplicate_scalar(unit, 127);
            asc_storealign_1st(scale, (vector_uint8_t &)leftExp);
            asc_storealign_1st(scale + 1, (vector_uint8_t &)unit);
        } else {
            writeScale(scale, leftExp, upper); writeScale(scale + 2, rightExp, upper);
        }
        if (plane + 1 < Planes) {
            asc_e2m1x22bfloat16(block, packed, asc_create_mask_b8(PAT_ALL), ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign(bf, block, asc_create_mask_b16(PAT_ALL));
            asc_mem_bar(VST_VLD);
            int shift = Planes == 2 || plane > 0 ? 3 : 2;
            residual(left, leftExp, bf, shift);
            if constexpr (!Tail) residual(right, rightExp, bf + 64, shift);
        }
    }
}

__simd_vf__ inline void quantizeStripe(__ubuf__ bfloat16_t *src, __ubuf__ bfloat16_t *bf,
                                       __ubuf__ uint8_t *q, __ubuf__ uint8_t *scales) {
    Bits upper; upperLanes(upper);
    for (int group = 0; group < 8; ++group) {
        Float left = load(src + group * 128), right = load(src + group * 128 + 64);
        decompose<4, 512>(left, right, upper, bf, q + group * 64, scales + group * 4);
    }
    asc_mem_bar(VST_VLD);
}

// Routed paths sum four BF16 planes left-to-right. Shared paths have
// already reduced their split-K partials with pairwise FP32 addition.
template<bool Routed> __simd_callee__ inline Float swiglu(__ubuf__ bfloat16_t *src) {
    auto all = full();
    Float gate = load(src), up = load(src + 288), denominator, value;
    if constexpr (Routed) {
#pragma unroll 3
        for (int slice = 1; slice < 4; ++slice) {
            gate = add(gate, load(src + slice * 576));
            up = add(up, load(src + slice * 576 + 288));
        }
    }
    asc_min_scalar(gate, gate, 10.f, all); asc_min_scalar(up, up, 10.f, all); asc_max_scalar(up, up, -10.f, all);
    asc_exp_sub(denominator, scalar(0), gate, all); asc_add_scalar(denominator, denominator, 1.f, all);
    asc_div(value, gate, denominator, all);
    return hc::mul(value, up);
}

template <int Planes>
__simd_vf__ inline void quantizeGate(__ubuf__ float *probability, float multiplier, __ubuf__ bfloat16_t *src,
                                     __ubuf__ bfloat16_t *bf, __ubuf__ uint8_t *q, __ubuf__ uint8_t *scales) {
    Bits upper; upperLanes(upper);
    Float weight; asc_mul_scalar(weight, hc::splat(probability), multiplier, full());
#pragma unroll 2
    for (int group = 0; group < 2; ++group) {
        Float left = hc::mul(swiglu<true>(src + group * 128), weight);
        Float right = hc::mul(swiglu<true>(src + group * 128 + 64), weight);
        decompose<Planes, 192>(left, right, upper, bf, q + group * 64, scales + group * 4);
    }
    Float tail = hc::mul(swiglu<true>(src + 256), weight);
    decompose<Planes, 192, true>(tail, scalar(0), upper, bf, q + 128, scales + 8);
    asc_mem_bar(VST_VLD);
}
} // namespace dsv41::aot::layer::experts
