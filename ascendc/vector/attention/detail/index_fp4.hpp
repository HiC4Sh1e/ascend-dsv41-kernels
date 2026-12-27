// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace dsv41::vector::indexer {
constexpr int kPairCount = kWidth / 2;
constexpr int kGroups = 4;
constexpr int kGroupPairs = kPairCount / kGroups;
constexpr int kFold = 8;
constexpr int kRotary = 64;
constexpr int kCmpPairs = kLatent / 2;
constexpr int kCmpGroupPairs = 8;
constexpr int kCmpBytes = kCmpPairs + (kCmpPairs / kCmpGroupPairs) * sizeof(uint16_t);
constexpr int kHeads = 32;
static_assert(kCmpBytes == 320);

enum InputType { BFloat16, Float32, Float16 };

__simt_callee__ inline uint32_t bits(float v) {
    return __builtin_bit_cast(uint32_t, v);
}
__simt_callee__ inline float as_float(uint32_t v) {
    return __builtin_bit_cast(float, v);
}
__simt_callee__ inline uint16_t round_bf16(float v) {
    const uint32_t raw = bits(v);
    return (raw + 0x7fff + ((raw >> 16) & 1)) >> 16;
}
__simt_callee__ inline float widen(uint16_t v) {
    return as_float(uint32_t(v) << 16);
}
__simt_callee__ inline float load_value(__gm__ uint16_t* src, int i, int type) {
    if (type == Float32) return ((__gm__ float*)src)[i];
    if (type == Float16) return float(((__gm__ half*)src)[i]);
    return widen(src[i]);
}

// The query encoder resolves exact midpoints downward and maps -0 to +0.
// The compressed latent instead uses ties-to-even and keeps the sign bit.
template<bool Compressed>
__simt_callee__ inline uint8_t e2m1(float v) {
    const float a = fabsf(v);
    const int sign = Compressed ? int((bits(v) >> 28) & 8) : int(v < 0) << 3;
    const int odd = (a > 0.25f) + (a > 1.25f) + (a > 2.5f) + (a > 5.f);
    const int even = Compressed ? (a >= 0.75f) + (a >= 1.75f) + (a >= 3.5f)
                                : (a > 0.75f) + (a > 1.75f) + (a > 3.5f);
    return sign | (odd + even);
}

struct Pair {
    float x, y;
};

template<int Pairs>
__simt_callee__ inline float group_max(Pair p) {
    float peak = fmaxf(fabsf(p.x), fabsf(p.y));
    #pragma unroll
    for (int mask = Pairs / 2; mask; mask >>= 1) {
        peak = fmaxf(peak, asc_shfl_xor(peak, mask));
    }
    return peak;
}

__simt_callee__ inline void rotate(Pair& p, float c, float s) {
    const float x = p.x * c - p.y * s;
    const float y = p.y * c + p.x * s;
    p = {widen(round_bf16(x)), widen(round_bf16(y))};
}

__simt_callee__ inline void pack_key(Pair p, int lane, __gm__ uint8_t* data,
                                   __gm__ uint8_t* scales, __gm__ uint8_t* folded, int foldRow) {
    const float peak = group_max<kGroupPairs>(p);
    // 6 = 1.5 * 2^2. Increment only when the significand exceeds 1.5.
    // The strict comparison keeps exact multiples of six in their lower bin.
    const uint32_t raw = bits(peak);
    const int rounded = int(raw >> 23) - 2 + ((raw & 0x7fffff) > 0x400000);
    const uint32_t exponent = rounded < 1 ? 1 : (rounded > 254 ? 254 : rounded);
    const float inverse = as_float((254 - exponent) << 23);
    const uint8_t packed = e2m1<false>(p.x * inverse) | (e2m1<false>(p.y * inverse) << 4);
    data[lane] = packed;
    if (folded) folded[foldRow * kPairCount + lane] = packed;
    if (lane % kGroupPairs == 0) {
        const int group = lane / kGroupPairs;
        scales[group] = exponent;
        if (folded) folded[kFold * kPairCount + foldRow * kGroups + group] = exponent;
    }
}

// A warp owns both 64-channel halves. Seven-row projections pair channels
// 64 apart first and correct the reciprocal sqrt with the rounded-square error.
__simt_callee__ inline float inverse_rms(Pair lo, Pair hi, float epsilon, bool corrected) {
    float sum = corrected ? (lo.x * lo.x + hi.x * hi.x) + (lo.y * lo.y + hi.y * hi.y)
                          : (lo.x * lo.x + lo.y * lo.y) + (hi.x * hi.x + hi.y * hi.y);
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) sum += asc_shfl_xor(sum, mask);
    const float var = sum / kWidth + epsilon;
    if (!corrected) return rsqrtf(var);
    const float inv = 1.f / sqrtf(var);
    const float sq = inv * inv;
    const float error = fmaf(inv, inv, -sq);
    const float residual = fmaf(-var, error, fmaf(-var, sq, 1.f));
    return fmaf(0.5f * inv, residual, inv);
}

__simt_callee__ inline void normalize(Pair& p, Pair weight, float inv) {
    p.x = widen(round_bf16(p.x * inv * weight.x));
    p.y = widen(round_bf16(p.y * inv * weight.y));
}
}  // namespace dsv41::vector::indexer
