// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"

namespace dsv41::aot::layer::attn {
using Bf = bfloat16_t;
using Vec = vector_bfloat16_t;
template<class T> __aicore__ inline __ubuf__ T* ub(int bytes) { return (__ubuf__ T*)(uintptr_t)bytes; }
__aicore__ inline __cbuf__ Bf* l1(int bytes) { return (__cbuf__ Bf*)(uintptr_t)bytes; }
__aicore__ inline int smaller(int x, int y) { return x < y ? x : y; }

// Address preprocessing borrows the low 86 KiB before this becomes raw KV staging.
// L1 bytes [0,69632) stay live for the following output projection.
enum Scratch : int {
    Addresses = 86080, Query = 98304, QueryNz = 102400, Score = 112640, Prob = 116736,
    Sinks = 119296, State = 119552, Result = 122880, Output = 155648, Faces = 163840
};
enum Panels : int { Keys = 69632, QueryPanel = Keys + 65536, P = 315392, Values = P + 4096 };

__simd_vf__ inline void sequence(__ubuf__ int* ids, int length) {
    auto full = asc_create_mask_b32(PAT_ALL);
    vector_int32_t invalid, count;
    asc_duplicate_scalar(invalid, -1, full); asc_duplicate_scalar(count, length, full);
    for (int start = 0; start < 512; start += 64) {
        vector_int32_t col;
        vector_bool live;
        asc_arange(col, start); asc_lt_scalar(live, col, length, full);
        asc_select(col, col, invalid, live); asc_storealign(ids + start, col, full);
    }
    asc_storealign_1st(ids + 512, count);
}

template<class Args>
__aicore__ inline void shortIndex(const Args& a, int worker) {
    if ASCEND_IS_AIV {
        if (worker < 6) {
            int live = a.short_cu[1];
            int length = worker < live ? smaller(int(a.short_positions[worker]) + 1,
                                                 a.short_used[0] - live + worker + 1) : 0;
            auto ids = ub<int>(0);
            sequence(ids, length > 0 ? length : 0);
            fence<PIPE_V, PIPE_MTE3>();
            write(a.short_indices + worker * 512, ids, 2048);
            write(a.short_lengths + worker, ids + 512, 4);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ffts(0, 2));
        ffts_cross_core_sync(PIPE_MTE3, ffts(1));
        asc_sync_block_wait(PIPE_S, 1); asc_sync_block_wait(PIPE_S, 2);
    }
    if ASCEND_IS_AIC {
        asc_sync_block_wait(PIPE_S, 0);
        ffts_cross_core_sync(PIPE_FIX, ffts(1));
        asc_sync_block_wait(PIPE_S, 1);
        ffts_cross_core_sync(PIPE_FIX, ffts(2, 2));
    }
}

// Two 32-token spans per AIV. Addresses are in units of 32 bytes, including page gaps.
// For a partially live 16-row group repeat the last key; for wholly dead groups
// recycle valid pairs. The distinction controls paired DMA and hence reduction order.
template<int Width, int Units>
__simd_vf__ inline void mapPages(__ubuf__ int* table, __ubuf__ int* indices, __ubuf__ int* lengths,
                                 __ubuf__ int* out, int rows, int lane, int pageSize, int stride) {
    auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t col, span, mask, pos, shortPos, pageMask, groupMask;
    asc_arange(col, 0); asc_shiftright_scalar(span, col, 5, all);
    asc_mul_scalar(span, span, 32, all);
    asc_add(pos, col, span, all);
    asc_add_scalar(pos, pos, lane * 32, all);
    asc_duplicate_scalar(mask, 7); asc_and(shortPos, pos, mask, all);
    asc_duplicate_scalar(pageMask, pageSize - 1);
    asc_duplicate_scalar(groupMask, -16);
    vector_bool smallPage, largePage;
    asc_eq_scalar(smallPage, pageMask, 63, all);
    asc_eq_scalar(largePage, pageMask, 255, all);
    for (int row = 0; row < rows; ++row) {
        vector_int32_t last, pad;
        vector_bool live, wide;
        asc_loadalign_brc(last, lengths + row);
        asc_min_scalar(last, last, Width, all); asc_gt_scalar(live, last, 0, all);
        asc_max_scalar(last, last, 1, all); asc_add_scalar(last, last, -1, all);
        asc_gt_scalar(wide, last, 126, all);
        asc_select(pad, pos, shortPos, wide);
        asc_min(pad, pad, last, all);
        for (int tile = 0; tile < Width / 128; ++tile) {
            vector_int32_t logical, group, index, token, page, alt, physical, within;
            vector_bool dead;
            asc_add_scalar(logical, pos, tile * 128, all);
            asc_and(group, logical, groupMask, all);
            asc_sub(group, group, last, all); asc_gt_scalar(dead, group, 0, all);
            asc_min(index, logical, last, all); asc_select(index, pad, index, dead);
            asc_add_scalar(index, index, row * Width, all);
            asc_gather(token, indices, (vector_uint32_t&)index, live);
            asc_shiftright_scalar(page, token, 7, live);
            asc_shiftright_scalar(alt, token, 6, live); asc_select(page, alt, page, smallPage);
            asc_shiftright_scalar(alt, token, 8, live); asc_select(page, alt, page, largePage);
            asc_gather(physical, table, (vector_uint32_t&)page, live);
            asc_and(within, token, pageMask, live);
            asc_mul_scalar(physical, physical, stride, live);
            asc_mul_scalar(within, within, Units, live);
            asc_add(physical, physical, within, live);
            asc_storealign(out + row * 320 + tile * 64, physical, all);
        }
    }
}

template<class Args>
__aicore__ inline void resolve(const Args& a, int core, int lane, int first, int rows) {
    auto pages = ub<int>(0), original = ub<int>(65536), compressed = ub<int>(69632);
    auto lengths = ub<int>(86016), addresses = ub<int>(Addresses);
    if (rows > 0) {
        read(pages, a.ori_table, a.ori_table_shape1 * 4);
        read(original, a.ori_idx + first * 128, rows * 512);
        read(lengths, a.ori_lengths + first, rows * 4);
        if constexpr (Args::mla || Args::c1) {
            read(pages + 8192, a.cmp_table, a.cmp_table_shape1 * 4);
            auto ids = Args::c1 ? a.short_indices : a.cmp_idx;
            auto counts = Args::c1 ? a.short_lengths : a.cmp_lengths;
            read(compressed, ids + first * 512, rows * 2048);
            read(lengths + 8, counts + first, rows * 4);
        }
        fence<PIPE_MTE2, PIPE_V>();
        mapPages<128, 17>(pages, original, lengths, addresses, rows, lane, a.ori_shape1, a.ori_stride0 / 32);
        if constexpr (Args::mla || Args::c1) {
            mapPages<512, 10>(pages + 8192, compressed, lengths + 8, addresses + 64,
                               rows, lane, a.cmp_shape1, a.cmp_stride0 / 32);
        } else {
            fence<PIPE_V, PIPE_MTE3>();
            for (int row = 0; row < rows; ++row)
                write((__gm__ int*)a.address + (core + first + row) * 128 + lane * 32,
                      addresses + row * 320, 128, 0, 2, 256, 128);
        }
        asc_sync();
    }
}

template<int Bytes>
__aicore__ inline void gather(__ubuf__ uint8_t* dst, __gm__ uint8_t* pool, __ubuf__ int* offsets) {
    int minimum = Bytes / 32;
    #pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        int gap = offsets[pair * 2] - offsets[pair * 2 + 1];
        minimum = smaller(minimum, gap < 0 ? -gap : gap);
    }
    if (minimum == Bytes / 32) {
        #pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            int x = offsets[2 * pair], y = offsets[2 * pair + 1];
            int lo = smaller(x, y);
            int64_t delta = int64_t(x > y ? x : y) - lo;
            copy_gm_to_ubuf_align_v2(dst + pair * 1088, pool + int64_t(lo) * 32, 0, 2, Bytes,
                                      0, 0, false, 0, delta * 32, 544);
        }
    } else {
        #pragma unroll
        for (int row = 0; row < 16; ++row) read(dst + row * 544, pool + int64_t(offsets[row]) * 32, Bytes);
    }
}

__simd_vf__ inline void packQuery(__ubuf__ Bf* x, __ubuf__ Bf* nz) {
    auto mask = asc_create_mask_b16(PAT_ALL);
    Vec zero;
    asc_duplicate_scalar(zero, __builtin_bit_cast(Bf, (uint16_t)0), mask);
    for (int row = 0; row < 8; ++row) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            Vec values;
            asc_loadalign(values, x + row * 256 + part * 128);
            asc_storealign(nz + part * 2176 + row * 16, values, (uint16_t)17, (uint16_t)0, mask);
            asc_storealign(nz + part * 2176 + row * 16 + 128, zero, (uint16_t)17, (uint16_t)0, mask);
        }
    }
}

// Every finite FP8 value has zero low mantissa bits in FP32. Assemble two
// exact BF16 values per word before applying the inline group scales.
__simd_callee__ inline void unpack128(__ubuf__ uint8_t* bytes, __ubuf__ Bf* dst, Vec scale,
                                      vector_bool full, vector_bool words, vector_bool halves) {
    vector_uint16_t packed;
    vector_float even, odd;
    vector_uint32_t top, bits;
    asc_loadalign_unpack((vector_uint8_t&)packed, bytes);
    asc_e4m32float(even, (vector_fp8_e4m3fn_t&)packed, full);
    asc_e4m32float_v3(odd, (vector_fp8_e4m3fn_t&)packed, full);
    asc_shiftright_scalar(top, (vector_uint32_t&)even, 16, words);
    asc_or(bits, top, (vector_uint32_t&)odd, words);
    Vec values;
    asc_mul(values, (Vec&)bits, scale, halves);
    asc_storealign(dst, values, (uint16_t)17, (uint16_t)0, halves);
}

// NZ17 padding eliminates bank conflicts. MTE3 removes the extra row when
// joining the four 16-row faces of each 64-token panel in L1.
template<bool Compressed>
__simd_vf__ inline void unpack(__ubuf__ uint8_t* bytes, __ubuf__ Bf* nz) {
    uint32_t lanes = 64, elements = 128, count = 256;
    auto words = asc_update_mask_b32(lanes);
    auto halves = asc_update_mask_b16(elements);
    auto full = asc_update_mask_b8(count);
    for (int row = 0; row < 16; ++row) {
        auto data = bytes + row * 544;
        if constexpr (Compressed) {
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                Vec values;
                vector_uint16_t groups;
                vector_uint8_t packed;
                asc_loadalign_unpack4(packed, data + part * 64);
                asc_e2m1x22bfloat16(values, (vector_fp4x2_e2m1_t&)packed, words, ASC_DISPERSE_FIRST_QUARTER);
                vlds(groups, (__ubuf__ uint16_t*)(data + 256 + part * 16), 0, E2B_B16);
                asc_mul(values, values, (Vec&)groups, halves);
                asc_storealign(nz + part * 2176 + row * 16, values, (uint16_t)17, (uint16_t)0, halves);
            }
        } else {
            vector_uint16_t left, right;
            Vec first, second, third, fourth;
            vlds(left, (__ubuf__ uint16_t*)(data + 512), 0, E2B_B16);
            vlds(right, (__ubuf__ uint16_t*)(data + 528), 0, E2B_B16);
            asc_intlv(first, second, (Vec&)left, (Vec&)left);
            asc_intlv(third, fourth, (Vec&)right, (Vec&)right);
            auto dst = nz + row * 16;
            unpack128(data, dst, first, full, words, halves);
            unpack128(data + 128, dst + 2176, second, full, words, halves);
            unpack128(data + 256, dst + 4352, third, full, words, halves);
            unpack128(data + 384, dst + 6528, fourth, full, words, halves);
        }
    }
}
}  // namespace dsv41::aot::layer::attn
