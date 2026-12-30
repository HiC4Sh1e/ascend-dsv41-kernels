#pragma once
#include "../../w4a8_lut.hpp"

// Slots 42/43 are free between the stage-3 square reduction and stage 6.
constexpr uint64_t kDigitX = 42ull * 65536;
constexpr uint64_t kDigitSf = kDigitX + 3 * 16 * 2560;
static_assert(kDigitSf + 3 * 80 * 32 <= 44ull * 65536);
constexpr unsigned kDigitTiles = 27 * kResM;
constexpr unsigned kDigitTable = 81920;

__simd_callee__ __forceinline__ void digit_pack(vector_uint8_t x, __ubuf__ uint8_t* dst,
        unsigned stride, unsigned width) {
    auto all = asc_create_mask_b8(PAT_ALL);
    auto valid = width == 64 ? asc_create_mask_b8(PAT_VL32) : asc_create_mask_b8(PAT_VL64);
    #pragma unroll
    for (unsigned p = 0; p < 6; ++p) {
        vector_uint8_t lut, digit, lo, hi, packed;
        asc_loadalign(lut, reinterpret_cast<__ubuf__ uint8_t*>(kDigitTable + 256*p));
        asc_gather(digit, lut, x);
        asc_deintlv(lo, hi, digit, digit);
        hi = asc_shiftleft_scalar(hi, static_cast<uint8_t>(4), all);
        asc_or(packed, lo, hi, all);
        asc_storealign(dst + (p/2)*stride + (p%2)*(width/2), packed, valid);
    }
}

// Each uint16 contains two E8M0 scales. Interleave the two plane rows.
__simd_callee__ __forceinline__ void digit_scales(vector_uint16_t sf, __ubuf__ uint16_t* dst, unsigned pitch) {
    auto all = asc_create_mask_b16(PAT_ALL);
    #pragma unroll
    for (unsigned i = 0; i < 3; ++i) {
        vector_uint16_t even, odd, pair, tmp;
        asc_add_scalar(even, sf, static_cast<uint16_t>(0x101 * 6 * i), all);
        asc_add_scalar(odd, even, static_cast<uint16_t>(0x303), all);
        asc_intlv(pair, tmp, even, odd);
        asc_storealign(dst + i*pitch, pair, asc_create_mask_b16(PAT_VL16));
    }
}

__simd_vf__ __forceinline__ void vf_w4a8_encode_x_digits_128() {
    for (int m = 0; m < kResM; ++m) {
        vector_uint8_t x;
        asc_loadalign(x, reinterpret_cast<__ubuf__ uint8_t*>(kUbQ8Off) + 128*m);
        digit_pack(x, reinterpret_cast<__ubuf__ uint8_t*>(32768) + 128*m, 1024, 128);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        vector_uint16_t sf;
        asc_loadalign(sf, reinterpret_cast<__ubuf__ uint16_t*>(kUbSf8Off) + 16*i);
        digit_scales(sf, reinterpret_cast<__ubuf__ uint16_t*>(40448) + 16*i, 32);
    }
}
