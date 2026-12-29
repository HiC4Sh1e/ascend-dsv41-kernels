// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qkv_cube.hpp"

namespace dsv41::aot::track_f::qkv {
constexpr int Lanes = 64;
constexpr int Chunk = 256;
constexpr int Rotary = 64;
constexpr int Group = 32;
using Words = vector_uint16_t;
using Bytes = vector_uint8_t;
using BfVec = vector_bfloat16_t;

__simd_callee__ inline void storeBf(__ubuf__ Bf* dst, vector_float values, vector_bool all) {
    BfVec packed;
    asc_float2bfloat16_rn(packed, values, all, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)dst, (vector_uint32_t&)packed, all);
}

// The split sum rounds to BF16 before squaring. Preserve the ordered FP32
// lane accumulations and the compensated reciprocal-square-root refinement.
template<int Width>
__simd_callee__ inline void normalize(__ubuf__ float* first, __ubuf__ float* second,
                                      __ubuf__ Bf* gamma, __ubuf__ Bf* output, float epsilon) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float sum;
    asc_duplicate_scalar(sum, 0.f);
    #pragma unroll
    for (int col = 0; col < Width; col += Lanes) {
        vector_float a, b;
        BfVec rounded;
        asc_loadalign(a, first + col);
        asc_loadalign(b, second + col);
        asc_add(a, a, b, all);
        asc_float2bfloat16_rn(rounded, a, all, ASC_POSITION_EVEN);
        asc_bfloat162float(a, rounded, all);
        asc_storealign(first + col, a, all);
        asc_mul(a, a, a, all);
        asc_add(sum, sum, a, all);
    }
    vector_float mean, error, root, inv, square, residual, negative, halfInv, factor;
    asc_reduce_sum(mean, sum, all);
    asc_mul_scalar(mean, mean, 1.f / Width, all);
    asc_add_scalar(mean, mean, epsilon, all);
    asc_duplicate_scalar(error, 1.f);
    asc_sqrt(root, mean, all);
    asc_div(inv, error, root, all);
    asc_mul(square, inv, inv, all);
    asc_mul_scalar(residual, square, -1.f, all);
    asc_mula(residual, inv, inv, all);
    asc_mul_scalar(negative, mean, -1.f, all);
    asc_mula(error, negative, square, all);
    asc_mula(error, negative, residual, all);
    asc_mul_scalar(halfInv, inv, 0.5f, all);
    asc_mula(inv, halfInv, error, all);
    asc_duplicate(factor, inv, all);
    asc_mem_bar(VST_VLD);
    #pragma unroll
    for (int col = 0; col < Width; col += Lanes) {
        vector_float value, weight;
        BfVec packed;
        asc_loadalign(value, first + col);
        asc_loadalign_unpack(packed, gamma + col);
        asc_bfloat162float(weight, packed, all);
        asc_mul(value, value, factor, all);
        asc_mul(value, value, weight, all);
        storeBf(output + col, value, all);
    }
    asc_mem_bar(VST_VLD);
}

// One vector holds eight scale groups. A BF16 group is split into 16 pairs.
template<bool FourBit, bool DraftQuery = false>
__simd_callee__ inline void exponents(BfVec even, BfVec odd, Words& exponent, BfVec& inverse) {
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    Words absMask, first, second, peak, carry, bias, floorBits, complement, lane, multiplier;
    asc_duplicate_scalar(absMask, 0x7fff, all);
    asc_and(first, (Words&)even, absMask, all);
    asc_and(second, (Words&)odd, absMask, all);
    asc_max(first, first, second, all);
    asc_reduce_max_datablock(peak, first, all);
    // Round exponent boundaries downward on ties. FP8 has a BF16 1e-4 floor.
    if constexpr (!FourBit) {
        asc_duplicate_scalar(floorBits, 0x38d2, all);
        asc_max(peak, peak, floorBits, all);
    }
    if constexpr (!DraftQuery) {
        asc_duplicate_scalar(carry, FourBit ? 63 : 31, all);
        asc_add(peak, peak, carry, all);
    }
    asc_shiftright_scalar(peak, peak, 7, all);
    if constexpr (FourBit) {
        asc_duplicate_scalar(floorBits, 3, all);
        asc_max(peak, peak, floorBits, all);
    }
    asc_duplicate_scalar(bias, FourBit ? 2 : 8, all);
    asc_sub(exponent, peak, bias, all);
    asc_duplicate_scalar(complement, 254, all);
    asc_sub(complement, complement, exponent, all);
    asc_shiftleft_scalar(complement, complement, 7, all);
    asc_arange((vector_int16_t&)lane, static_cast<int16_t>(0));
    asc_shiftright_scalar(lane, lane, 4, all);
    asc_gather(multiplier, complement, lane);
    inverse = (BfVec&)multiplier;
}

__simd_callee__ inline void collectScales(__ubuf__ uint8_t* groups, __ubuf__ uint8_t* scales) {
    vector_bool all = asc_create_mask_b8(PAT_ALL);
    Bytes lane, groupMask, indexMask, group, index, raw, packed;
    asc_arange((vector_int8_t&)lane, static_cast<int8_t>(0));
    asc_duplicate_scalar(groupMask, 0x38, all);
    asc_duplicate_scalar(indexMask, 7, all);
    asc_and(group, lane, groupMask, all);
    asc_shiftleft_scalar(group, group, 2, all);
    asc_and(index, lane, indexMask, all);
    asc_or(index, group, index, all);
    asc_mem_bar(VST_VLD);
    asc_loadalign(raw, groups);
    asc_gather(packed, raw, index);
    asc_storealign(scales, packed, all);
}

template<int Width, bool DraftQuery = false>
__simd_callee__ inline void encodeFp8(__ubuf__ Bf* values, __ubuf__ uint8_t* output,
                                     __ubuf__ uint8_t* groups, __ubuf__ uint8_t* scales) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool pairs = asc_create_mask_b16(PAT_ALL);
    vector_bool bytes = asc_create_mask_b8(PAT_ALL);
    vector_bool eight = asc_create_mask_b16(PAT_VL8);
    if constexpr (Width == Query) {
        // Only 40 scale bytes are meaningful. Do not expose earlier UB
        // contents in the remaining 24 bytes of the aligned transfer.
        Bytes zero;
        asc_duplicate_scalar(zero, 0, bytes);
        asc_storealign(groups, zero, bytes);
        asc_mem_bar(VST_VST);
    }
    #pragma unroll
    for (int offset = 0; offset < Width; offset += Chunk) {
        BfVec even, odd, inverse;
        Words exponent;
        asc_loadalign_deintlv(even, odd, values + offset);
        exponents<false, DraftQuery>(even, odd, exponent, inverse);
        if constexpr (Width == Query) {
            asc_storealign_pack((__ubuf__ uint16_t*)(groups + offset / Chunk * Group), exponent, eight);
        } else {
            asc_shiftleft_scalar(exponent, exponent, 7, pairs);
            Words packed, upper;
            asc_intlv(packed, upper, exponent, exponent);
            asc_storealign((__ubuf__ uint16_t*)groups + 2 * offset / Group, packed, asc_create_mask_b16(PAT_VL16));
        }
        asc_mul(even, even, inverse, pairs);
        asc_mul(odd, odd, inverse, pairs);
        vector_float value;
        vector_fp8_e4m3fn_t lowEven, lowOdd, highEven, highOdd;
        asc_bfloat162float(value, even, pairs);
        asc_float2e4m3_rn_sat(lowEven, value, all);
        asc_bfloat162float(value, odd, pairs);
        asc_float2e4m3_rn_sat_v2(lowOdd, value, all);
        asc_bfloat162float_v2(value, even, pairs);
        asc_float2e4m3_rn_sat_v3(highEven, value, all);
        asc_bfloat162float_v2(value, odd, pairs);
        asc_float2e4m3_rn_sat_v4(highOdd, value, all);
        Bytes lo, hi;
        asc_or(lo, (Bytes&)lowEven, (Bytes&)lowOdd, bytes);
        asc_or(hi, (Bytes&)highEven, (Bytes&)highOdd, bytes);
        asc_or(lo, lo, hi, bytes);
        asc_storealign(output + offset, lo, bytes);
    }
    if constexpr (Width == Query) {
        collectScales(groups, scales);
    } else {
        Words exp, duplicate;
        asc_mem_bar(VST_VLD);
        asc_loadalign_deintlv(exp, duplicate, (__ubuf__ uint16_t*)groups);
        asc_storealign((__ubuf__ uint16_t*)(output + Width), exp, asc_create_mask_b16(PAT_VL16));
    }
}

template<int Tokens>
__simd_vf__ inline void queryRow(__ubuf__ float* first, __ubuf__ float* second, __ubuf__ Bf* gamma,
                                  __ubuf__ Bf* values, float epsilon, __ubuf__ uint8_t* output,
                                  __ubuf__ uint8_t* groups, __ubuf__ uint8_t* scales) {
    normalize<Query>(first, second, gamma, values, epsilon);
    encodeFp8<Query, Tokens == 5 || Tokens == 7>(values, output, groups, scales);
}

// The key and main head rotate pairs with a shared even-lane coefficient.
// Their multiply/add roundings differ from the fused index-head rotation.
__simd_callee__ inline void rotate(__ubuf__ Bf* dst, __ubuf__ float* cosine, __ubuf__ float* sine) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool pairs = asc_create_mask_b16(PAT_ALL);
    BfVec row;
    vector_float even, odd, c, s, ignored, real, imag, tmp;
    asc_loadalign(row, dst);
    asc_bfloat162float(even, row, pairs);
    asc_bfloat162float_v2(odd, row, pairs);
    asc_loadalign(c, cosine);
    asc_loadalign(s, sine);
    asc_deintlv(c, ignored, c, c);
    asc_deintlv(s, ignored, s, s);
    asc_mul(real, even, c, all);
    asc_mul(tmp, odd, s, all);
    asc_sub(real, real, tmp, all);
    asc_mul(imag, odd, c, all);
    asc_mul(tmp, even, s, all);
    asc_add(imag, imag, tmp, all);
    asc_intlv(tmp, ignored, real, imag);
    storeBf(dst, tmp, all);
}

__simd_vf__ inline void keyRow(__ubuf__ float* first, __ubuf__ float* second, __ubuf__ Bf* gamma,
                                __ubuf__ Bf* values, float epsilon, __ubuf__ uint8_t* output,
                                __ubuf__ float* cosine, __ubuf__ float* sine) {
    normalize<Key>(first, second, gamma, values, epsilon);
    rotate(values + Key - Rotary, cosine, sine);
    asc_mem_bar(VST_VLD);
    encodeFp8<Key>(values, output, (__ubuf__ uint8_t*)first, nullptr);
}

template<int Tokens>
__simd_vf__ inline void mainHead(__ubuf__ Bf* tile, __ubuf__ float* cosine, __ubuf__ float* sine) {
    for (int row = 0; row < Tokens; ++row)
        rotate(tile + row * Head + Head - Rotary, cosine + row * Rotary, sine + row * Rotary);
}

__simd_vf__ inline void indexSum(__ubuf__ float* panel, __ubuf__ float* dst) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float sum;
    asc_loadalign(sum, panel);
    #pragma unroll
    for (int part = 1; part < Cores / 2; ++part) {
        vector_float value;
        asc_loadalign(value, panel + part * Lanes);
        asc_add(sum, sum, value, all);
    }
    BfVec rounded;
    asc_float2bfloat16_rn(rounded, sum, all, ASC_POSITION_EVEN);
    asc_bfloat162float(sum, rounded, all);
    asc_mul_scalar(sum, sum, 1.f / Lanes, all);
    asc_storealign(dst, sum, all);
}

// Exact E2M1 tie convention of the indexer. Below one use explicit
// thresholds, above one round the BF16 exponent and high mantissa bit.
__simd_callee__ inline void nibble(BfVec input, BfVec inverse, Words& result) {
    auto all = asc_create_mask_b16(PAT_ALL);
    Words mask, bits, one, two, zero, carry, bias, sign, signedValue;
    BfVec scaled;
    vector_bool pred;
    asc_mul(scaled, input, inverse, all);
    asc_duplicate_scalar(mask, 0x7fff, all);
    asc_and(bits, (Words&)scaled, mask, all);
    asc_duplicate_scalar(zero, 0, all);
    asc_duplicate_scalar(one, 1, all);
    asc_duplicate_scalar(two, 2, all);
    asc_gt_scalar(pred, bits, 0x3e80, all);  // 0.25
    asc_select(result, one, zero, pred);
    asc_gt_scalar(pred, bits, 0x3f40, all);  // 0.75
    asc_select(result, two, result, pred);
    asc_duplicate_scalar(carry, 31, all);
    asc_duplicate_scalar(bias, 252, all);
    asc_add(carry, bits, carry, all);
    asc_shiftright_scalar(carry, carry, 6, all);
    asc_sub(carry, carry, bias, all);
    asc_lt_scalar(pred, bits, 0x3f80, all);
    asc_select(result, result, carry, pred);
    asc_duplicate_scalar(sign, 8, all);
    asc_or(signedValue, result, sign, all);
    asc_gt_scalar(pred, (Words&)input, static_cast<uint16_t>(0x8000), all);
    asc_select(result, signedValue, result, pred);
}

__simd_vf__ inline void indexHead(__ubuf__ Bf* tile, __ubuf__ float* cosine, __ubuf__ float* sine,
                                   __ubuf__ uint8_t* output, __ubuf__ uint8_t* groups, __ubuf__ uint8_t* scales) {
    auto all = asc_create_mask_b32(PAT_ALL);
    auto pairs = asc_create_mask_b16(PAT_ALL);
    auto eight = asc_create_mask_b16(PAT_VL8);
    vector_int32_t lane, bit, neighbor, parity, zero;
    vector_float plus, minus, sign;
    vector_bool oddLane;
    asc_arange(lane, 0);
    asc_duplicate_scalar(bit, 1, all);
    asc_duplicate_scalar(zero, 0, all);
    asc_xor(neighbor, lane, bit, all);
    asc_and(parity, lane, bit, all);
    asc_ne(oddLane, parity, zero, all);
    asc_duplicate_scalar(plus, 1.f, all);
    asc_duplicate_scalar(minus, -1.f, all);
    asc_select(sign, plus, minus, oddLane);
    for (int row = 0; row < Rows; ++row) {
        auto dst = tile + row * Head + Head - Rotary;
        BfVec bf;
        vector_float value, c, s, rotated;
        vector_int32_t swapped;
        asc_loadalign_unpack(bf, dst);
        asc_bfloat162float(value, bf, all);
        asc_gather(swapped, (vector_int32_t&)value, (vector_uint32_t&)neighbor);
        asc_mul(rotated, (vector_float&)swapped, sign, all);
        asc_loadalign(c, cosine + row * Rotary);
        asc_loadalign(s, sine + row * Rotary);
        asc_mul(value, value, c, all);
        asc_madd(rotated, s, value, all);
        storeBf(dst, rotated, all);
    }
    asc_mem_bar(VST_VLD);
    #pragma unroll
    for (int col = 0; col < Rows * Head; col += Chunk) {
        BfVec even, odd, inverse;
        Words exp, lo, hi;
        asc_loadalign_deintlv(even, odd, tile + col);
        exponents<true>(even, odd, exp, inverse);
        nibble(even, inverse, lo);
        nibble(odd, inverse, hi);
        asc_shiftleft_scalar(hi, hi, 4, pairs);
        asc_or(lo, lo, hi, pairs);
        asc_storealign_pack((__ubuf__ uint16_t*)(output + col / 2), lo, pairs);
        asc_storealign_pack((__ubuf__ uint16_t*)(groups + col / Chunk * Group), exp, eight);
    }
    collectScales(groups, scales);
}
}  // namespace dsv41::aot::track_f::qkv
