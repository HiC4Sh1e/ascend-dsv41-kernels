#pragma once
#include "device.hpp"
namespace dsv41::aot::decode {
using BF = bfloat16_t;
using F = vector_float;
using B = vector_bfloat16_t;
using U = vector_uint16_t;

// Round the split-K sum to BF16 before accumulating the RMS. Retain
// both residual terms of the reciprocal-square-root refinement.
template <int Width>
__simd_callee__ inline void normalize(__ubuf__ float *left, __ubuf__ float *right, float eps, __ubuf__ BF *gamma,
                                      __ubuf__ BF *result) {
    auto lanes = asc_create_mask_b32(PAT_ALL);
    F sum;
    asc_duplicate_scalar(sum, 0.0f);
#pragma unroll
    for (int offset = 0; offset < Width; offset += 64) {
        F a, b, combined, rounded, square;
        B packed;
        asc_loadalign(a, left + offset);
        asc_loadalign(b, right + offset);
        asc_add(combined, a, b, lanes);
        asc_float2bfloat16_rn(packed, combined, lanes, ASC_POSITION_EVEN);
        asc_bfloat162float(rounded, packed, lanes);
        asc_storealign(left + offset, rounded, lanes);
        asc_mul(square, rounded, rounded, lanes);
        asc_add(sum, sum, square, lanes);
    }
    F total, mean, variance, one, root, inv, squared, low, negative, halfInv, factor;
    asc_reduce_sum(total, sum, lanes);
    asc_mul_scalar(mean, total, 1.0f / Width, lanes);
    asc_add_scalar(variance, mean, eps, lanes);
    asc_duplicate_scalar(one, 1.0f);
    asc_sqrt(root, variance, lanes);
    asc_div(inv, one, root, lanes);
    asc_mul(squared, inv, inv, lanes);
    asc_mul_scalar(low, squared, -1.0f, lanes);
    asc_mula(low, inv, inv, lanes);
    asc_mul_scalar(negative, variance, -1.0f, lanes);
    asc_mula(one, negative, squared, lanes);
    asc_mula(one, negative, low, lanes);
    asc_mul_scalar(halfInv, inv, 0.5f, lanes);
    asc_mula(inv, halfInv, one, lanes);
    asc_duplicate(factor, inv, lanes);
    asc_mem_bar(VST_VLD);
#pragma unroll
    for (int offset = 0; offset < Width; offset += 64) {
        F x, g, scaled, weighted;
        B packed, rounded;
        asc_loadalign(x, left + offset);
        asc_loadalign_unpack(packed, gamma + offset);
        asc_bfloat162float(g, packed, lanes);
        asc_mul(scaled, x, factor, lanes);
        asc_mul(weighted, scaled, g, lanes);
        asc_float2bfloat16_rn(rounded, weighted, lanes, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(result + offset), (vector_uint32_t &)rounded, lanes);
    }
    asc_mem_bar(VST_VLD);
}

// Cache records consist of 512 E4M3 bytes and 16 BF16 scales.
// SWA rounds both trig lanes to BF16. QKV uses the even FP32 coefficient twice.
template <bool Swa>
__simd_callee__ inline void finishKv(__ubuf__ BF *values, __ubuf__ float *scratch, __ubuf__ float *cosine,
                                     __ubuf__ float *sine, __ubuf__ uint16_t *scales, __ubuf__ uint16_t *inverse,
                                     __ubuf__ uint8_t *payload, __ubuf__ uint16_t *trailer) {
    auto lanes = asc_create_mask_b32(PAT_ALL);
    auto words = asc_create_mask_b16(PAT_ALL);
    auto firstBlock = asc_create_mask_b16(PAT_VL16);
    BF floorScale = __builtin_bit_cast(BF, (uint16_t)14546);
    B raw, packed;
    F tail, even, odd, cosEven, cosOdd, sinEven, sinOdd;
    asc_loadalign_unpack(raw, values + 448);
    asc_bfloat162float(tail, raw, lanes);
    asc_storealign(scratch + 448, tail, lanes);
    asc_mem_bar(VST_VLD);
    asc_loadalign_deintlv(even, odd, scratch + 448);
    asc_loadalign_deintlv(cosEven, cosOdd, cosine);
    asc_loadalign_deintlv(sinEven, sinOdd, sine);
    if constexpr (Swa) {
        asc_float2bfloat16_rn(packed, cosEven, lanes, ASC_POSITION_EVEN);
        asc_bfloat162float(cosEven, packed, lanes);
        asc_float2bfloat16_rn(packed, cosOdd, lanes, ASC_POSITION_EVEN);
        asc_bfloat162float(cosOdd, packed, lanes);
        asc_float2bfloat16_rn(packed, sinEven, lanes, ASC_POSITION_EVEN);
        asc_bfloat162float(sinEven, packed, lanes);
        asc_float2bfloat16_rn(packed, sinOdd, lanes, ASC_POSITION_EVEN);
        asc_bfloat162float(sinOdd, packed, lanes);

    } else {
        cosOdd = cosEven;
        sinOdd = sinEven;
    }
    F ec, os, real, oc, es, imag, rotated, unused;
    asc_mul(ec, even, cosEven, lanes);
    asc_mul(os, odd, sinEven, lanes);
    asc_sub(real, ec, os, lanes);
    asc_mul(oc, odd, cosOdd, lanes);
    asc_mul(es, even, sinOdd, lanes);
    asc_add(imag, oc, es, lanes);
    asc_intlv(rotated, unused, real, imag);
    asc_float2bfloat16_rn(packed, rotated, lanes, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t *)(values + 448), (vector_uint32_t &)packed, lanes);
    asc_mem_bar(VST_VLD);
    vector_uint16_t absMask;
    asc_duplicate_scalar(absMask, 32767, words);
    vector_uint16_t rounding;
    asc_duplicate_scalar(rounding, 31, words);
    vector_uint16_t bias;
    asc_duplicate_scalar(bias, 8, words);
    vector_uint16_t twiceBias;
    asc_duplicate_scalar(twiceBias, 254, words);
    vector_bfloat16_t minimum;
    asc_duplicate_scalar(minimum, floorScale, words);
    for (int tile = 0; tile < 2; tile += 1) {
        int32_t start = tile * 256;
        int32_t offset = start;
        vector_bfloat16_t evenInput;
        vector_bfloat16_t oddInput;
        asc_loadalign_deintlv(evenInput, oddInput, (__ubuf__ bfloat16_t *)(values + offset));
        vector_uint16_t &evenBits = (vector_uint16_t &)evenInput;
        vector_uint16_t evenAbs;
        asc_and(evenAbs, evenBits, absMask, words);
        vector_uint16_t &oddBits = (vector_uint16_t &)oddInput;
        vector_uint16_t oddAbs;
        asc_and(oddAbs, oddBits, absMask, words);
        vector_uint16_t peak;
        asc_max(peak, evenAbs, oddAbs, words);
        vector_uint16_t groupMax;
        asc_reduce_max_datablock(groupMax, peak, words);
        vector_uint16_t &floorBits = (vector_uint16_t &)minimum;
        vector_uint16_t bounded;
        asc_max(bounded, groupMax, floorBits, words);
        vector_uint16_t biased;
        asc_add(biased, bounded, rounding, words);
        vector_uint16_t exponent;
        asc_shiftright_scalar(exponent, biased, 7, words);
        vector_uint16_t scale;
        asc_sub(scale, exponent, bias, words);
        vector_uint16_t scaleBits;
        asc_shiftleft_scalar(scaleBits, scale, 7, words);
        vector_uint16_t doubled;
        vector_uint16_t ignored;
        asc_intlv(doubled, ignored, scaleBits, scaleBits);
        int32_t scaleStart = tile * 16;
        int32_t scaleOffset = scaleStart;
        asc_storealign(scales + scaleOffset, doubled, firstBlock);
        vector_uint16_t inverted;
        asc_sub(inverted, twiceBias, scale, words);
        vector_uint16_t inverseBits;
        asc_shiftleft_scalar(inverseBits, inverted, 7, words);
        asc_storealign(inverse + scaleOffset, inverseBits, firstBlock);
    }
    asc_mem_bar(VST_VLD);
    vector_bool bytes = asc_create_mask_b8(PAT_ALL);
    for (int chunk = 0; chunk < 2; chunk += 1) {
        int32_t base = chunk * 256;
        int32_t index = base;
        vector_bfloat16_t xEven;
        vector_bfloat16_t xOdd;
        asc_loadalign_deintlv(xEven, xOdd, (__ubuf__ bfloat16_t *)(values + index));
        int32_t groupStart = chunk * 16;
        int32_t groupOffset = groupStart;
        vector_uint16_t broadcast;
        vlds(broadcast, (__ubuf__ uint16_t *)(inverse + groupOffset), 0, E2B_B16);
        vector_bfloat16_t &inv = (vector_bfloat16_t &)broadcast;
        vector_bfloat16_t evenScaled;
        asc_mul(evenScaled, xEven, inv, words);
        vector_bfloat16_t oddScaled;
        asc_mul(oddScaled, xOdd, inv, words);
        vector_float lowEven;
        asc_bfloat162float(lowEven, (vector_bfloat16_t &)evenScaled, words);
        vector_float lowOdd;
        asc_bfloat162float(lowOdd, (vector_bfloat16_t &)oddScaled, words);
        vector_float highEven;
        asc_bfloat162float_v2(highEven, evenScaled, words);
        vector_float highOdd;
        asc_bfloat162float_v2(highOdd, oddScaled, words);
        vector_fp8_e4m3fn_t first;
        asc_float2e4m3_rn_sat(first, lowEven, lanes);
        vector_fp8_e4m3fn_t second;
        asc_float2e4m3_rn_sat_v2(second, lowOdd, lanes);
        vector_fp8_e4m3fn_t third;
        asc_float2e4m3_rn_sat_v3(third, highEven, lanes);
        vector_fp8_e4m3fn_t fourth;
        asc_float2e4m3_rn_sat_v4(fourth, highOdd, lanes);
        vector_uint8_t &firstBits = (vector_uint8_t &)first;
        vector_uint8_t &secondBits = (vector_uint8_t &)second;
        vector_uint8_t lower;
        asc_or(lower, firstBits, secondBits, bytes);
        vector_uint8_t &thirdBits = (vector_uint8_t &)third;
        vector_uint8_t &fourthBits = (vector_uint8_t &)fourth;
        vector_uint8_t upper;
        asc_or(upper, thirdBits, fourthBits, bytes);
        vector_uint8_t joined;
        asc_or(joined, lower, upper, bytes);
        asc_storealign(payload + index, joined, bytes);
    }
    {
        vector_uint16_t compact;
        vector_uint16_t padding;
        asc_loadalign_deintlv(compact, padding, (__ubuf__ uint16_t *)(scales + 0));
        asc_storealign(trailer + 256, compact, firstBlock);
    }
}

__simd_vf__ inline void swaRow(__ubuf__ bfloat16_t *values, __ubuf__ float *partials, float eps,
                               __ubuf__ bfloat16_t *gamma, __ubuf__ float *scratch, __ubuf__ float *cosine,
                               __ubuf__ float *sine, __ubuf__ uint16_t *scales, __ubuf__ uint16_t *inverse,
                               __ubuf__ uint8_t *payload, __ubuf__ uint16_t *trailer) {

    float largest = 3.40282347E+38f;
    float zero = 0.0f;
    float halfStep = 0.5f;
    float minusOne = -1.0f;
    float threeHalves = 1.5f;
    float minusHalf = -0.5f;
    float one = 1.0f;
    float reciprocalWidth = 0.001953125f;
    vector_bool lanes = asc_create_mask_b32(PAT_ALL);

    for (int group = 0; group < 4; group += 1) {
        int32_t start = group * 64;
        int32_t lowOffset = start;
        vector_float rawLow;
        asc_loadalign_unpack((vector_bfloat16_t &)rawLow, (__ubuf__ bfloat16_t *)(values + lowOffset));
        vector_float low;
        asc_bfloat162float(low, (vector_bfloat16_t &)rawLow, lanes);
        vector_float lowSquare;
        asc_mul(lowSquare, low, low, lanes);
        int32_t highStart = start + 256;
        int32_t highOffset = highStart;
        vector_float rawHigh;
        asc_loadalign_unpack((vector_bfloat16_t &)rawHigh, (__ubuf__ bfloat16_t *)(values + highOffset));
        vector_float high;
        asc_bfloat162float(high, (vector_bfloat16_t &)rawHigh, lanes);
        vector_float highSquare;
        asc_mul(highSquare, high, high, lanes);
        vector_float squareSum;
        asc_add(squareSum, lowSquare, highSquare, lanes);
        vector_float subtotal;
        asc_reduce_sum(subtotal, squareSum, lanes);
        int32_t dst = group;
        asc_storealign_1st(partials + dst, subtotal);
    }
    asc_mem_bar(VST_VLD);
    uint32_t count = 4;
    vector_bool firstFour = asc_update_mask_b32(count);
    vector_float sums;
    asc_loadalign(sums, partials + 0);
    vector_float total;
    asc_reduce_sum(total, sums, firstFour);
    vector_float broadcast;
    asc_duplicate(broadcast, total, lanes);
    vector_float mean;
    asc_mul_scalar(mean, broadcast, reciprocalWidth, lanes);
    vector_float variance;
    asc_add_scalar(variance, mean, eps, lanes);
    vector_float residual;
    asc_duplicate_scalar(residual, one);
    vector_float reciprocal;
    asc_div(reciprocal, residual, variance, lanes);
    vector_float estimate;
    asc_sqrt(estimate, reciprocal, lanes);
    vector_float halfVariance;
    asc_mul_scalar(halfVariance, variance, minusHalf, lanes);
    vector_float product;
    asc_mul(product, halfVariance, estimate, lanes);
    vector_float refinement;
    asc_duplicate_scalar(refinement, threeHalves);
    asc_mula(refinement, product, estimate, lanes);
    vector_float refined;
    asc_mul(refined, estimate, refinement, lanes);
    vector_float negativeVariance;
    asc_mul_scalar(negativeVariance, variance, minusOne, lanes);
    asc_mula(residual, negativeVariance, reciprocal, lanes);
    vector_float negRefined;
    asc_mul_scalar(negRefined, refined, minusOne, lanes);
    asc_mula(reciprocal, negRefined, refined, lanes);
    asc_mula(residual, variance, reciprocal, lanes);
    vector_float error;
    asc_mul(error, residual, refined, lanes);
    vector_float halfUnit;
    asc_duplicate_scalar(halfUnit, halfStep);
    asc_mula(refined, error, halfUnit, lanes);
    vector_float zeros;
    asc_duplicate_scalar(zeros, zero);
    vector_bool overflow;
    asc_gt_scalar(overflow, variance, largest, lanes);
    vector_float invRms;
    asc_select(invRms, zeros, refined, overflow);
    for (int col = 0; col < 512; col += 64) {
        int32_t offset = col;
        vector_float rawInput;
        asc_loadalign_unpack((vector_bfloat16_t &)rawInput, (__ubuf__ bfloat16_t *)(values + offset));
        vector_float input;
        asc_bfloat162float(input, (vector_bfloat16_t &)rawInput, lanes);
        vector_float rawGamma;
        asc_loadalign_unpack((vector_bfloat16_t &)rawGamma, (__ubuf__ bfloat16_t *)(gamma + offset));
        vector_float weight;
        asc_bfloat162float(weight, (vector_bfloat16_t &)rawGamma, lanes);
        vector_float scaled;
        asc_mul(scaled, input, invRms, lanes);
        vector_float normalized;
        asc_mul(normalized, scaled, weight, lanes);
        vector_bfloat16_t packed;
        asc_float2bfloat16_rn(packed, normalized, lanes, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(values + offset), (vector_uint32_t &)packed, lanes);
    }
    asc_mem_bar(VST_VLD);

    finishKv<true>(values, scratch, cosine, sine, scales, inverse, payload, trailer);
}

__simd_vf__ inline void kvRow(__ubuf__ float *left, __ubuf__ float *right, float eps, __ubuf__ BF *gamma,
                              __ubuf__ BF *values, __ubuf__ float *cosine, __ubuf__ float *sine,
                              __ubuf__ uint16_t *scales, __ubuf__ uint16_t *inverse, __ubuf__ uint8_t *payload) {
    normalize<512>(left, right, eps, gamma, values);
    finishKv<false>(values, left, cosine, sine, scales, inverse, payload, (__ubuf__ uint16_t *)payload);
    asc_mem_bar(VST_VLD);
}
__simd_vf__ inline void queryRow(__ubuf__ float *left, __ubuf__ float *right, float eps, __ubuf__ BF *gamma,
                                 __ubuf__ BF *values, __ubuf__ uint8_t *scratch, __ubuf__ uint8_t *payload,
                                 __ubuf__ uint8_t *scales) {
    normalize<1280>(left, right, eps, gamma, values);
    auto lanes = asc_create_mask_b32(PAT_ALL);
    auto words = asc_create_mask_b16(PAT_ALL);
    auto bytes = asc_create_mask_b8(PAT_ALL);
    auto firstEight = asc_create_mask_b16(PAT_VL8);
    BF floorScale = __builtin_bit_cast(BF, (uint16_t)14546);
    vector_uint16_t absMask;
    asc_duplicate_scalar(absMask, 32767, words);
    vector_uint16_t rounding;
    asc_duplicate_scalar(rounding, 31, words);
    vector_uint16_t bias;
    asc_duplicate_scalar(bias, 8, words);
    vector_uint16_t twiceBias;
    asc_duplicate_scalar(twiceBias, 254, words);
    vector_bfloat16_t minimum;
    asc_duplicate_scalar(minimum, floorScale, words);
#pragma unroll 5
    for (int group = 0; group < 5; group += 1) {
        int32_t start = group * 256;
        int32_t offset = start;
        vector_bfloat16_t even;
        vector_bfloat16_t odd;
        asc_loadalign_deintlv(even, odd, (__ubuf__ bfloat16_t *)(values + offset));
        vector_uint16_t &evenBits = (vector_uint16_t &)even;
        vector_uint16_t evenAbs;
        asc_and(evenAbs, evenBits, absMask, words);
        vector_uint16_t &oddBits = (vector_uint16_t &)odd;
        vector_uint16_t oddAbs;
        asc_and(oddAbs, oddBits, absMask, words);
        vector_uint16_t peak;
        asc_max(peak, evenAbs, oddAbs, words);
        vector_uint16_t groupMax;
        asc_reduce_max_datablock(groupMax, peak, words);
        vector_uint16_t &floorBits = (vector_uint16_t &)minimum;
        vector_uint16_t bounded;
        asc_max(bounded, groupMax, floorBits, words);
        vector_uint16_t biased;
        asc_add(biased, bounded, rounding, words);
        vector_uint16_t exponent;
        asc_shiftright_scalar(exponent, biased, 7, words);
        vector_uint16_t scale;
        asc_sub(scale, exponent, bias, words);
        vector_uint16_t inverse;
        asc_sub(inverse, twiceBias, scale, words);
        vector_uint16_t inverseBits;
        asc_shiftleft_scalar(inverseBits, inverse, 7, words);
        int32_t scaleStart = group * 32;
        int32_t scaleOffset = scaleStart;
        asc_storealign_pack((__ubuf__ uint16_t *)(scratch + scaleOffset), (vector_uint16_t &)scale, firstEight);
        vector_uint16_t indices;
        asc_arange((vector_int16_t &)indices, static_cast<int16_t>(0));
        vector_uint16_t groupIndex;
        asc_shiftright_scalar(groupIndex, indices, 4, words);
        vector_uint16_t broadcast;
        asc_gather(broadcast, inverseBits, groupIndex);
        vector_bfloat16_t &inv = (vector_bfloat16_t &)broadcast;
        vector_bfloat16_t scaledEven;
        asc_mul(scaledEven, even, inv, words);
        vector_bfloat16_t scaledOdd;
        asc_mul(scaledOdd, odd, inv, words);
        vector_float lowEven;
        asc_bfloat162float(lowEven, (vector_bfloat16_t &)scaledEven, words);
        vector_fp8_e4m3fn_t first;
        asc_float2e4m3_rn_sat(first, lowEven, lanes);
        vector_float lowOdd;
        asc_bfloat162float(lowOdd, (vector_bfloat16_t &)scaledOdd, words);
        vector_fp8_e4m3fn_t second;
        asc_float2e4m3_rn_sat_v2(second, lowOdd, lanes);
        vector_float highEven;
        asc_bfloat162float_v2(highEven, scaledEven, words);
        vector_fp8_e4m3fn_t third;
        asc_float2e4m3_rn_sat_v3(third, highEven, lanes);
        vector_float highOdd;
        asc_bfloat162float_v2(highOdd, scaledOdd, words);
        vector_fp8_e4m3fn_t fourth;
        asc_float2e4m3_rn_sat_v4(fourth, highOdd, lanes);
        vector_uint8_t &firstBits = (vector_uint8_t &)first;
        vector_uint8_t &secondBits = (vector_uint8_t &)second;
        vector_uint8_t lower;
        asc_or(lower, firstBits, secondBits, bytes);
        vector_uint8_t &thirdBits = (vector_uint8_t &)third;
        vector_uint8_t &fourthBits = (vector_uint8_t &)fourth;
        vector_uint8_t upper;
        asc_or(upper, thirdBits, fourthBits, bytes);
        vector_uint8_t joined;
        asc_or(joined, lower, upper, bytes);
        asc_storealign(payload + offset, joined, bytes);
    }
    asc_mem_bar(VST_VLD);
    {
        vector_uint8_t padded;
        asc_loadalign(padded, scratch + 0);
        vector_uint8_t index;
        asc_arange((vector_int8_t &)index, static_cast<int8_t>(0));
        vector_uint8_t groupMask;
        asc_duplicate_scalar(groupMask, 56, bytes);
        vector_uint8_t high;
        asc_and(high, index, groupMask, bytes);
        vector_uint8_t stride;
        asc_shiftleft_scalar(stride, high, 2, bytes);
        vector_uint8_t laneMask;
        asc_duplicate_scalar(laneMask, 7, bytes);
        vector_uint8_t low;
        asc_and(low, index, laneMask, bytes);
        vector_uint8_t permutation;
        asc_or(permutation, stride, low, bytes);
        vector_uint8_t compact;
        asc_gather(compact, padded, permutation);
        asc_storealign(scales + 0, compact, bytes);
    }
}

__simd_vf__ inline void sumHeads(__ubuf__ float *partial, __ubuf__ float *out) {
    auto lanes = asc_create_mask_b32(PAT_ALL);
    F sum, next, rounded, scaled;
    asc_loadalign(sum, partial);
#pragma unroll 15
    for (int head = 1; head < 16; ++head) {
        asc_loadalign(next, partial + head * 64);
        asc_add(sum, sum, next, lanes);
    }
    B packed;
    asc_float2bfloat16_rn(packed, sum, lanes, ASC_POSITION_EVEN);
    asc_bfloat162float(rounded, packed, lanes);
    asc_mul_scalar(scaled, rounded, 0.015625f, lanes);
    asc_storealign(out, scaled, lanes);
}
template<int Tokens>
__simd_vf__ inline void indexKeys(__ubuf__ bfloat16_t *values, __ubuf__ float *sine, __ubuf__ float *cosine,
                                  __ubuf__ uint8_t *payload, __ubuf__ uint8_t *scratch, __ubuf__ uint8_t *scales) {
    float minusOne = -1.0f;
    float one = 1.0f;
    vector_bool lanes = asc_create_mask_b32(PAT_ALL);
    vector_bool words = asc_create_mask_b16(PAT_ALL);
    vector_bool bytes = asc_create_mask_b8(PAT_ALL);
    vector_bool firstEight = asc_create_mask_b16(PAT_VL8);
    vector_int32_t index;
    asc_arange(index, 0);
    vector_int32_t unit;
    asc_duplicate_scalar(unit, 1, lanes);
    vector_int32_t partner;
    asc_xor(partner, index, unit, lanes);
    vector_uint32_t &partnerIndices = (vector_uint32_t &)partner;
    vector_int32_t parity;
    asc_and(parity, index, unit, lanes);
    vector_float positive;
    asc_duplicate_scalar(positive, one, lanes);
    vector_float negative;
    asc_duplicate_scalar(negative, minusOne, lanes);
    vector_int32_t zero;
    asc_duplicate_scalar(zero, 0, lanes);
    vector_bool odd;
    asc_ne(odd, parity, zero, lanes);
    vector_float signs;
    asc_select(signs, positive, negative, odd);
#pragma unroll
    for (int row = 0; row < Tokens; row += 1) {
        int32_t base = row * 128;
        int32_t start = base + 64;
        int32_t offset = start;
        vector_float raw;
        asc_loadalign_unpack((vector_bfloat16_t &)raw, (__ubuf__ bfloat16_t *)(values + offset));
        vector_float input;
        asc_bfloat162float(input, (vector_bfloat16_t &)raw, lanes);
        vector_int32_t &bits = (vector_int32_t &)input;
        vector_int32_t swapped;
        asc_gather(swapped, bits, partnerIndices);
        vector_float &swappedFloat = (vector_float &)swapped;
        vector_float signedSwap;
        asc_mul(signedSwap, swappedFloat, signs, lanes);
        int32_t trigStart = row * 64;
        int32_t trigOffset = trigStart;
        vector_float sinTable;
        asc_loadalign(sinTable, sine + trigOffset);
        vector_float cosTable;
        asc_loadalign(cosTable, cosine + trigOffset);
        vector_float product;
        asc_mul(product, input, cosTable, lanes);
        asc_madd(signedSwap, sinTable, product, lanes);
        vector_bfloat16_t rotated;
        asc_float2bfloat16_rn(rotated, signedSwap, lanes, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(values + offset), (vector_uint32_t &)rotated, lanes);
    }
    asc_mem_bar(VST_VLD);
    // Pack two E2M1 values per byte. Each group of 32 shares one exponent.
#pragma unroll 3
    for (int tile = 0; tile < 3; ++tile) {
        vector_uint16_t absMask;
        asc_duplicate_scalar(absMask, 32767, words);
        vector_bfloat16_t evenInput;
        vector_bfloat16_t oddInput;
        asc_loadalign_deintlv(evenInput, oddInput, (__ubuf__ bfloat16_t *)(values + tile * 256));
        vector_uint16_t &evenBits = (vector_uint16_t &)evenInput;
        vector_uint16_t evenAbs;
        asc_and(evenAbs, evenBits, absMask, words);
        vector_uint16_t &oddBits = (vector_uint16_t &)oddInput;
        vector_uint16_t oddAbs;
        asc_and(oddAbs, oddBits, absMask, words);
        vector_uint16_t peak;
        asc_max(peak, evenAbs, oddAbs, words);
        vector_uint16_t groupMax;
        asc_reduce_max_datablock(groupMax, peak, words);
        vector_uint16_t rounding;
        asc_duplicate_scalar(rounding, 63, words);
        vector_uint16_t biased;
        asc_add(biased, groupMax, rounding, words);
        vector_uint16_t exponent;
        asc_shiftright_scalar(exponent, biased, 7, words);
        vector_uint16_t minimum;
        asc_duplicate_scalar(minimum, 3, words);
        vector_uint16_t bounded;
        asc_max(bounded, exponent, minimum, words);
        vector_uint16_t bias;
        asc_duplicate_scalar(bias, 2, words);
        vector_uint16_t scale;
        asc_sub(scale, bounded, bias, words);
        vector_uint16_t twiceBias;
        asc_duplicate_scalar(twiceBias, 254, words);
        vector_uint16_t inverse;
        asc_sub(inverse, twiceBias, scale, words);
        vector_uint16_t inverseBits;
        asc_shiftleft_scalar(inverseBits, inverse, 7, words);
        vector_uint16_t lane;
        asc_arange((vector_int16_t &)lane, static_cast<int16_t>(0));
        vector_uint16_t group;
        asc_shiftright_scalar(group, lane, 4, words);
        vector_uint16_t broadcast;
        asc_gather(broadcast, inverseBits, group);
        vector_bfloat16_t &inv = (vector_bfloat16_t &)broadcast;
        vector_bfloat16_t scaledEven;
        asc_mul(scaledEven, evenInput, inv, words);
        vector_uint16_t &scaledEvenBits = (vector_uint16_t &)scaledEven;
        vector_uint16_t evenMagnitude;
        asc_and(evenMagnitude, scaledEvenBits, absMask, words);
        vector_uint16_t codeOne;
        asc_duplicate_scalar(codeOne, 1, words);
        vector_uint16_t codeZero;
        asc_duplicate_scalar(codeZero, 0, words);
        vector_bool aboveQuarter;
        asc_gt_scalar(aboveQuarter, evenMagnitude, 16000, words);
        vector_uint16_t smallEven;
        asc_select(smallEven, codeOne, codeZero, aboveQuarter);
        vector_bool aboveThreeQuarters;
        asc_gt_scalar(aboveThreeQuarters, evenMagnitude, 16192, words);
        vector_uint16_t tinyEven;
        asc_select(tinyEven, bias, smallEven, aboveThreeQuarters);
        vector_uint16_t roundBias;
        asc_duplicate_scalar(roundBias, 31, words);
        vector_uint16_t evenBiased;
        asc_add(evenBiased, evenMagnitude, roundBias, words);
        vector_uint16_t evenHalf;
        asc_shiftright_scalar(evenHalf, evenBiased, 6, words);
        vector_uint16_t adjustment;
        asc_duplicate_scalar(adjustment, 252, words);
        vector_uint16_t normalEven;
        asc_sub(normalEven, evenHalf, adjustment, words);
        vector_bool belowOne;
        asc_lt_scalar(belowOne, evenMagnitude, 16256, words);
        vector_uint16_t evenCode;
        asc_select(evenCode, tinyEven, normalEven, belowOne);
        vector_bool signEven;
        asc_gt_scalar(signEven, evenBits, -32768, words);
        vector_uint16_t signBit;
        asc_duplicate_scalar(signBit, 8, words);
        vector_uint16_t negativeEven;
        asc_or(negativeEven, evenCode, signBit, words);
        vector_uint16_t lowNibble;
        asc_select(lowNibble, negativeEven, evenCode, signEven);
        vector_bfloat16_t scaledOdd;
        asc_mul(scaledOdd, oddInput, inv, words);
        vector_uint16_t &scaledOddBits = (vector_uint16_t &)scaledOdd;
        vector_uint16_t oddMagnitude;
        asc_and(oddMagnitude, scaledOddBits, absMask, words);
        vector_bool oddAboveQuarter;
        asc_gt_scalar(oddAboveQuarter, oddMagnitude, 16000, words);
        vector_uint16_t smallOdd;
        asc_select(smallOdd, codeOne, codeZero, oddAboveQuarter);
        vector_bool oddAboveThreeQuarters;
        asc_gt_scalar(oddAboveThreeQuarters, oddMagnitude, 16192, words);
        vector_uint16_t tinyOdd;
        asc_select(tinyOdd, bias, smallOdd, oddAboveThreeQuarters);
        vector_uint16_t oddBiased;
        asc_add(oddBiased, oddMagnitude, roundBias, words);
        vector_uint16_t oddHalf;
        asc_shiftright_scalar(oddHalf, oddBiased, 6, words);
        vector_uint16_t normalOdd;
        asc_sub(normalOdd, oddHalf, adjustment, words);
        vector_bool oddBelowOne;
        asc_lt_scalar(oddBelowOne, oddMagnitude, 16256, words);
        vector_uint16_t oddCode;
        asc_select(oddCode, tinyOdd, normalOdd, oddBelowOne);
        vector_bool signOdd;
        asc_gt_scalar(signOdd, oddBits, -32768, words);
        vector_uint16_t negativeOdd;
        asc_or(negativeOdd, oddCode, signBit, words);
        vector_uint16_t highNibble;
        asc_select(highNibble, negativeOdd, oddCode, signOdd);
        vector_uint16_t shifted;
        asc_shiftleft_scalar(shifted, highNibble, 4, words);
        vector_uint16_t joined;
        asc_or(joined, lowNibble, shifted, words);
        asc_storealign_pack((__ubuf__ uint16_t *)(payload + tile * 128), (vector_uint16_t &)joined, words);
        asc_storealign_pack((__ubuf__ uint16_t *)(scratch + tile * 32), (vector_uint16_t &)scale, firstEight);
    }
    asc_mem_bar(VST_VLD);
    {
        vector_uint8_t indexBytes;
        asc_arange((vector_int8_t &)indexBytes, static_cast<int8_t>(0));
        vector_uint8_t groupMask;
        asc_duplicate_scalar(groupMask, 56, bytes);
        vector_uint8_t groups;
        asc_and(groups, indexBytes, groupMask, bytes);
        vector_uint8_t stride;
        asc_shiftleft_scalar(stride, groups, 2, bytes);
        vector_uint8_t laneMask;
        asc_duplicate_scalar(laneMask, 7, bytes);
        vector_uint8_t low;
        asc_and(low, indexBytes, laneMask, bytes);
        vector_uint8_t permutation;
        asc_or(permutation, stride, low, bytes);
        vector_uint8_t padded;
        asc_loadalign(padded, scratch + 0);
        vector_uint8_t compact;
        asc_gather(compact, padded, permutation);
        asc_storealign(scales + 0, compact, bytes);
    }
}

template<int Tokens>
__simd_vf__ inline void rotateQuery(__ubuf__ bfloat16_t *values, __ubuf__ float *cosine, __ubuf__ float *sine) {
    vector_bool lanes = asc_create_mask_b32(PAT_ALL);
    vector_bool words = asc_create_mask_b16(PAT_ALL);
#pragma unroll
    for (int row = 0; row < Tokens; row += 1) {
        int32_t base = row * 128;
        int32_t start = base + 64;
        int32_t offset = start;
        vector_bfloat16_t raw;
        asc_loadalign(raw, values + offset);
        vector_float even;
        asc_bfloat162float(even, (vector_bfloat16_t &)raw, words);
        vector_float odd;
        asc_bfloat162float_v2(odd, raw, words);
        int32_t trigStart = row * 64;
        int32_t trigOffset = trigStart;
        vector_float cosTable;
        asc_loadalign(cosTable, cosine + trigOffset);
        vector_float sinTable;
        asc_loadalign(sinTable, sine + trigOffset);
        vector_float cosEven;
        vector_float cosOdd;
        asc_deintlv(cosEven, cosOdd, cosTable, cosTable);
        vector_float sinEven;
        vector_float sinOdd;
        asc_deintlv(sinEven, sinOdd, sinTable, sinTable);
        vector_float ec;
        asc_mul(ec, even, cosEven, lanes);
        vector_float os;
        asc_mul(os, odd, sinEven, lanes);
        vector_float real;
        asc_sub(real, ec, os, lanes);
        vector_float oc;
        asc_mul(oc, odd, cosEven, lanes);
        vector_float es;
        asc_mul(es, even, sinEven, lanes);
        vector_float imag;
        asc_add(imag, oc, es, lanes);
        vector_float rotated;
        vector_float unused;
        asc_intlv(rotated, unused, real, imag);
        vector_bfloat16_t rounded;
        asc_float2bfloat16_rn(rounded, rotated, lanes, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(values + offset), (vector_uint32_t &)rounded, lanes);
    }
    asc_mem_bar(VST_VLD);
}
} // namespace dsv41::aot::decode
