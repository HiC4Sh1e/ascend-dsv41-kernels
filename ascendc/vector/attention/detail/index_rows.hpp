// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace dsv41::vector::indexer {
constexpr int kRowsPerBlock = 4;

// Group several heads in a single VF call. Every 16-lane shuffle stays
// inside one scale group, including when the final block has fewer rows.
__simt_vf__ __launch_bounds__(256) inline void quantize_rows(
    __gm__ uint16_t* input, __gm__ uint8_t* data, __gm__ uint8_t* scales, int type, int first) {
    const int row = first + threadIdx.x / kPairCount;
    const int lane = threadIdx.x % kPairCount;
    const int i = row * kWidth + 2 * lane;
    Pair p{load_value(input, i, type), load_value(input, i + 1, type)};
    pack_key(p, lane, data + row * kPairCount, scales + row * kGroups, nullptr, 0);
}

template<bool Direct>
__simt_vf__ __launch_bounds__(64) inline void write_key(
    __gm__ uint16_t* input, __gm__ uint8_t* data, __gm__ uint8_t* scales, int type,
    __gm__ uint8_t* folded, int foldRow, __gm__ float* cosine, __gm__ float* sine,
    __gm__ uint16_t* gamma, float epsilon, int corrected) {
    const int lane = threadIdx.x;
    const int i = (2 * lane) % kRotary;
    const int channel = 2 * lane;
    // Fetch the epilogue operands before the warp reduction. Each warp
    // evaluates the same sum, then packs just its own half without a barrier.
    const float c = (Direct || cosine) ? cosine[i] : 0.f;
    const float s = (Direct || sine) ? sine[i] : 0.f;
    const Pair weight = (Direct || gamma) ? Pair{widen(gamma[channel]), widen(gamma[channel + 1])} : Pair{};
    const int format = Direct ? BFloat16 : type;
    Pair lo{load_value(input, i, format), load_value(input, i + 1, format)};
    Pair hi{load_value(input, i + kRotary, format), load_value(input, i + kRotary + 1, format)};
    Pair p = channel < kRotary ? lo : hi;
    if (Direct || gamma) normalize(p, weight, inverse_rms(lo, hi, epsilon, !Direct && corrected));
    if ((Direct || cosine) && channel >= kRotary) rotate(p, c, s);
    pack_key(p, lane, data, scales, folded, foldRow);
}

__simt_vf__ __launch_bounds__(32) inline void format_dense(
    __gm__ uint32_t* query, __gm__ float* weight, __gm__ uint16_t* scale,
    __gm__ uint16_t* bfWeight, int stride) {
    const int head = threadIdx.x;
    const uint32_t word = query[head];
    scale[head] = word;
    scale[head + stride] = word >> 16;
    bfWeight[head] = round_bf16(weight[head]);
}

__simt_vf__ __launch_bounds__(256) inline void compress_latent(
    __gm__ uint16_t* latent, __gm__ float* cosine, __gm__ float* sine,
    __gm__ uint8_t* cache, int inplace) {
    const int lane = threadIdx.x;
    const int i = 2 * lane;
    Pair p{widen(latent[i]), widen(latent[i + 1])};
    if (i >= kLatent - kRotary) {
        rotate(p, cosine[i % kRotary], sine[i % kRotary]);
        if (inplace) {
            latent[i] = bits(p.x) >> 16;
            latent[i + 1] = bits(p.y) >> 16;
        }
    }
    if (!cache) return;
    const uint32_t biased = bits(group_max<kCmpGroupPairs>(p)) >> 23;
    const uint32_t exponent = biased > 2 ? biased - 2 : 0;
    const float inv = biased ? as_float((254 - exponent) << 23) : 0.f;
    cache[lane] = e2m1<true>(p.x * inv) | (e2m1<true>(p.y * inv) << 4);
    if (lane % kCmpGroupPairs == 0) {
        ((__gm__ uint16_t*)(cache + kCmpPairs))[lane / kCmpGroupPairs] = exponent << 7;
    }
}
}  // namespace dsv41::vector::indexer
