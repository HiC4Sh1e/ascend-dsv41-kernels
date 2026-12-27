// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"

namespace dsv41::vector::spec::rng {
__simt_callee__ inline uint64_t stepSeed(uint64_t seed, uint32_t step) {
    return seed ^ (uint64_t(step) << 32);
}

__simt_callee__ inline uint32_t rotate(uint32_t word, int shift) {
    return (word << shift) | (word >> (32 - shift));
}

__simt_callee__ inline uint32_t mix(uint32_t h, uint32_t word) {
    h ^= rotate(word * 0xcc9e2d51u, 15) * 0x1b873593u;
    return rotate(h, 13) * 5u + 0xe6546b64u;
}

__simt_callee__ inline uint32_t prefix(uint64_t seed, uint32_t position, uint32_t domain = 0) {
    return mix(mix(mix(domain, uint32_t(seed)), seed >> 32), position);
}

__simt_callee__ inline uint32_t hash(uint32_t prefixHash, uint32_t token) {
    uint32_t h = mix(prefixHash, token) ^ 16u;
    h = (h ^ (h >> 16)) * 0x85ebca6bu;
    h = (h ^ (h >> 13)) * 0xc2b2ae35u;
    return h ^ (h >> 16);
}

__simt_callee__ inline float uniform(uint32_t bits) {
    return float(int(bits >> 16)) * 0x1p-16f + (float(int(bits & 65535)) + 0.5f) * 0x1p-32f;
}

__simt_callee__ inline float logOneMinus(float u) {
    if (u >= 0.25f) return __logf(u == 1.f ? 0x1p-24f : 1.f - u);
    float p = 1.f / 8;
    #pragma unroll
    for (int i = 7; i > 0; --i) p = 1.f / i + Simt::Abs(u * p);
    return -u * p;
}

// Philox4x32-10. The first random word becomes the next key, zero extended.
__simt_callee__ inline uint32_t philox(uint64_t seed, uint32_t position) {
    uint32_t x = position, y = 0, z = 0, w = 0;
    uint32_t a = seed, b = seed >> 32;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint32_t left = x * 0xd2511f53u;
        uint32_t right = z * 0xcd9e8d57u;
        auto high = Simt::MulHi(x, 0xd2511f53u);
        x = Simt::MulHi(z, 0xcd9e8d57u) ^ y ^ a;
        z = high ^ w ^ b;
        y = right;
        w = left;
        a += 0x9e3779b9u;
        b += 0xbb67ae85u;
    }
    return x;
}

__simt_callee__ inline float acceptance(uint64_t seed, uint32_t position) {
    uint32_t bits = philox(philox(seed, position), 0);
    int magnitude = bits >> 31 ? ~bits : bits;
    return float(magnitude ? magnitude : 1) * 4.6566127342e-10f;
}
} // namespace dsv41::vector::spec::rng
