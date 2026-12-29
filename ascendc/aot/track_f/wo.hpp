// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"

namespace dsv41::aot::track_f::output {
using Bf = bfloat16_t;
using Fp = fp8_e4m3fn_t;
using Scale = fp8_e8m0_t;
constexpr int Tile = 16, Group = 32;
constexpr int FirstReady = 0, SecondReady = 2, ScaleReady = 8;
constexpr int FirstBridge = 11, SecondBridge = 12;

// Reverse the rotary transform only on the last 64 channels of each head.
__simd_vf__ inline void unrotate(__ubuf__ Bf* heads, __ubuf__ float* cosine, __ubuf__ float* sine) {
    auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t idx, even, odd, parity, one, clear;
    asc_arange((vector_int32_t&)idx, 0);
    asc_duplicate_scalar(clear, -2);
    asc_duplicate_scalar(one, 1);
    asc_and(even, idx, clear, all);
    asc_or(odd, idx, one, all);
    asc_and(parity, idx, one, all);
    vector_bool real;
    asc_eq_scalar(real, parity, 0, all);
    vector_float c, s, raw;
    asc_loadalign(raw, cosine);
    asc_gather(c, raw, even);
    asc_loadalign(raw, sine);
    asc_gather(s, raw, even);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        auto tail = heads + h * 512 + 448;
        vector_bfloat16_t packed;
        vector_float x, y, xc, xs, yc, ys;
        asc_loadalign_unpack(packed, tail);
        asc_bfloat162float(raw, packed, all);
        asc_gather(x, raw, even);
        asc_gather(y, raw, odd);
        asc_mul(xc, x, c, all);
        asc_mul(ys, y, s, all);
        asc_add(xc, xc, ys, all);
        asc_mul(yc, y, c, all);
        asc_mul(xs, x, s, all);
        asc_sub(yc, yc, xs, all);
        asc_select(raw, xc, yc, real);
        asc_float2bfloat16_rn(packed, raw, all, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)tail, (vector_uint32_t&)packed, all);
    }
    asc_mem_bar(VST_VLD);
}

// WO uses the ceiling of log2(absmax / 448) in each 32-element group.
// Before WO-B, each Cube owns a single group per row. Store those scales
// as words so the transpose below can gather all 32 owners in one register.
template<int Count, bool MaxExponent = false, class Exponent>
__simd_vf__ inline void quantize(__ubuf__ Bf* src, __ubuf__ uint8_t* data, __ubuf__ Exponent* sf) {
    auto all = asc_create_mask_b32(PAT_ALL);
    auto low = asc_create_mask_b32(PAT_VL32);
    vector_uint32_t lane, mask, upper, carry, ceiling;
    asc_arange((vector_int32_t&)lane, 0);
    asc_duplicate_scalar(mask, 31);
    asc_and(upper, lane, mask, all);
    asc_add_scalar(upper, upper, 32, all);
    asc_duplicate_scalar(carry, 0x7fffff);
    asc_duplicate_scalar(ceiling, 254);
    vector_float floorValue, inverse;
    asc_duplicate_scalar(floorValue, 9.99999935E-39f);
    asc_duplicate_scalar(inverse, 1.f / 448.f);
    #pragma unroll 4
    for (int i = 0; i < Count / 64; ++i) {
        vector_bfloat16_t packed;
        vector_float x, magnitudes, peak, left, right, high;
        asc_loadalign_unpack(packed, src + i * 64);
        asc_bfloat162float(x, packed, all);
        asc_abs(magnitudes, x, all);
        asc_reduce_max(peak, magnitudes, low);
        asc_duplicate(left, peak, all);
        asc_gather(high, magnitudes, upper);
        asc_reduce_max(peak, high, low);
        asc_duplicate(right, peak, all);
        asc_select(peak, left, right, low);
        vector_uint32_t exponent, reciprocal, second;
        if constexpr (MaxExponent) {
            vector_uint32_t bias;
            asc_duplicate_scalar(bias, 8);
            asc_shiftright_scalar(exponent, (vector_uint32_t&)peak, 23, all);
            asc_max(exponent, exponent, bias, all);
            asc_sub(exponent, exponent, bias, all);
        } else {
            asc_max(peak, peak, floorValue, all);
            asc_mul(peak, peak, inverse, all);
            asc_add(exponent, (vector_uint32_t&)peak, carry, all);
            asc_shiftright_scalar(exponent, exponent, 23, all);
        }
        asc_min(exponent, exponent, ceiling, all);
        asc_sub(reciprocal, ceiling, exponent, all);
        asc_shiftleft_scalar(reciprocal, reciprocal, 23, all);
        asc_mul(x, x, (vector_float&)reciprocal, all);
        vector_fp8_e4m3fn_t fp8;
        asc_float2e4m3_rn_sat(fp8, x, all);
        asc_storealign_pack_quarter((__ubuf__ float*)(data + i * 64), (vector_float&)fp8, all);
        asc_gather(second, exponent, upper);
        if constexpr (sizeof(Exponent) == 1) {
            asc_storealign_1st(sf + 2 * i, (vector_uint8_t&)exponent);
            asc_storealign_1st(sf + 2 * i + 1, (vector_uint8_t&)second);
        } else {
            asc_storealign_1st(sf + 2 * i, exponent);
            asc_storealign_1st(sf + 2 * i + 1, second);
        }
    }
    asc_mem_bar(VST_VLD);
}

template<int Rows> __simd_vf__ inline void transpose(__ubuf__ uint32_t* src, __ubuf__ uint8_t* dest) {
    auto active = asc_create_mask_b32(PAT_VL32);
    vector_uint32_t idx, starts, offsets, row;
    asc_arange((vector_int32_t&)idx, 0);
    asc_shiftleft_scalar(starts, idx, 3, active);
    for (int token = 0; token < Rows; ++token) {
        asc_add_scalar(offsets, starts, token, active);
        asc_gather(row, src, offsets, active);
        asc_storealign_pack_quarter((__ubuf__ float*)(dest + token * Group), (vector_float&)row, active);
    }
    asc_mem_bar(VST_VLD);
}

template<int Flag>
__aicore__ inline void publish() {
    ffts_cross_core_sync(PIPE_MTE3, ffts(Flag));
    asc_sync_block_wait(PIPE_MTE3, Flag);
    ffts_cross_core_sync(PIPE_MTE3, ffts(Flag, 2));
}

template<class Args>
__aicore__ inline void vector(const Args& a, int core, int lane) {
    constexpr int Rows = Args::rows;
    if (lane == 0 && core < 32) asc_sync_intra_arrive(PIPE_V, FirstBridge);
    int worker = 2 * core + lane;
    uint64_t ctrl = asc_get_ctrl();
    asc_set_ctrl(ctrl & ~((1ULL << 56) | (1ULL << 48)));
    if (worker < Rows * 4) {
        auto src = (__ubuf__ Bf*)1024;
        auto cos = (__ubuf__ float*)3072;
        auto sin = cos + 64;
        auto data = (__ubuf__ uint8_t*)3584;
        auto sf = data + 1024;
        read(src, a.o_gm + worker * 1024, 2048, 2);
        read(cos, a.cos_gm + (worker / 4) * 64, 256, 2);
        read(sin, a.sin_gm + (worker / 4) * 64, 256, 2);
        fence<PIPE_MTE2, PIPE_V>();
        unrotate(src, cos, sin);
        quantize<1024, Args::w4a8>(src, data, sf);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.xf + worker * 1024, data, 1024);
        write(a.xs + worker * Group, sf, Group);
    }
    publish<FirstReady>();
    if (lane == 0) for (int tile = core; tile < 32; tile += Args::cubes) {
        auto data = (__ubuf__ uint8_t*)5120;
        auto sf = (__ubuf__ uint32_t*)(data + 256);
        asc_sync_intra_wait(PIPE_V, FirstBridge);
        quantize<(Rows > 6 ? 8 : 6) * Group, Args::w4a8>((__ubuf__ Bf*)0, data, sf);
        asc_sync_intra_arrive(PIPE_V, FirstBridge);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.mf + tile * Group, data, Group, 0, Rows, 1024, Group);
        write((__gm__ uint8_t*)a.mid + tile * Group, sf, Group);
        if constexpr (Args::cubes < 32) asc_sync();
    }
    ffts_cross_core_sync(PIPE_MTE3, ffts(ScaleReady));
    asc_sync_block_wait(PIPE_MTE2, ScaleReady);
    if (worker == 0) {
        auto src = (__ubuf__ uint32_t*)5632;
        auto dst = (__ubuf__ uint8_t*)6656;
        read(src, a.mid, 1024, 2);
        fence<PIPE_MTE2, PIPE_V>();
        transpose<Rows>(src, dst);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.ms, dst, Rows * Group);
    }
    publish<SecondReady>();
    asc_set_ctrl(ctrl);
}

// The attention stage brings in the first 1024 K channels and all WO-A
// scales. Place the remaining channels and WO-B in disjoint L1 panels.
enum Panel : int {
    Prefix = 0, ScalesA = 65536, Tail = 69632, WeightB = Tail + 3072 * 32,
    ScalesB = WeightB + 1024 * 160, Input = ScalesB + 16 * 160 * 2,
    InputScales = Input + Tile * 4096
};
static_assert(InputScales + Tile * 128 <= 512 * 1024);
template<class T> __aicore__ inline __cbuf__ T* panel(int base) { return (__cbuf__ T*)(uintptr_t)base; }
__aicore__ inline void nz(int rows) { set_mte2_nz_para((uint64_t(rows) << 32) | (1ULL << 16) | 1); }

template<int K>
__aicore__ inline void activation(__gm__ void* data, __gm__ void* scales) {
    asc_sync_block_wait(PIPE_MTE2, K == 4096 ? FirstReady : SecondReady);
    nz(Tile);
    asc_copy_gm2l1_nd2nz(panel<int8_t>(Input), (__gm__ int8_t*)data, K, 2, Tile, K, 0, false);
    nz(K / 64);
    asc_copy_gm2l1_dn2nz(panel<int16_t>(InputScales), (__gm__ int16_t*)scales, K / Group, 2, K / 64, Tile, 0, false);
    fence<PIPE_MTE2, PIPE_MTE1>();
}

// Eight double-buffered K steps for either projection. A single bank holds
// 16 rows of activations and N columns of weights plus their MX scales.
template<int K, int N, int Flag, int Dst>
__aicore__ inline void project() {
    constexpr int step = K / 8, pairs = step / 64;
    constexpr bool first = K == 4096;
    auto acc = (__cc__ float*)0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bank = i % 2;
        int left = bank * Tile * step, right = bank * N * step;
        auto x = (__ca__ Fp*)(uintptr_t)left;
        auto w = (__cb__ Fp*)(uintptr_t)right;
        asc_lock(PIPE_MTE1, 5 + bank);
        asc_copy_l12l0a(x, panel<Fp>(Input), 0, i * step / Group, 1, step / Group, 1, 1);
        asc_copy_l12l0a_mx(left / 16, panel<Scale>(InputScales), 0, i * pairs, 1, pairs, K / 64, pairs);
        asc_unlock(PIPE_MTE1, 5 + bank);
        asc_lock(PIPE_MTE1, 7 + bank);
        if constexpr (first) {
            bool prefix = i < 2;
            asc_copy_l12l0b_transpose(w, panel<Fp>(prefix ? Prefix : Tail), (prefix ? i : i - 2) * 32,
                                        0, 32, 1, prefix ? 64 : 192, 2);
        } else {
            asc_copy_l12l0b_transpose(w, panel<Fp>(WeightB), i * 8, 0, 8, 5, 64, 10);
        }
        asc_copy_l12l0b_mx(right / 16, panel<Scale>(first ? ScalesA : ScalesB),
                            0, i * pairs, N / Tile, pairs, K / 64, pairs);
        asc_unlock(PIPE_MTE1, 7 + bank);
        asc_lock(PIPE_M, 5 + bank);
        asc_lock(PIPE_M, 7 + bank);
        asc_mmad_mx(acc, x, w, Tile, step, N, i == 7 ? 3 : 2, true, false, i == 0);
        asc_unlock(PIPE_M, 7 + bank);
        asc_unlock(PIPE_M, 5 + bank);
    }
    asc_sync_intra_wait(PIPE_FIX, Flag);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_ub((__ubuf__ Bf*)Dst, acc, 0, N, Tile, N, Tile, 0, false,
                         0, 3, QuantMode_t::F322BF16, 0, false, true, static_cast<QuantMode_post>(0),
                         0, false, false, 0, false, false, false, false, false, false);
    asc_sync_intra_arrive(PIPE_FIX, Flag);
}

template<class Args>
__aicore__ inline void cube(const Args& a, int core) {
    asc_set_mmad_direction_m();
    asc_set_fp32_mode();
    asc_enable_fp8();
    if (core >= 32) {
        asc_sync_block_wait(PIPE_MTE2, FirstReady);
        asc_sync_block_wait(PIPE_MTE2, SecondReady);
        asc_set_mmad_direction_n();
        return;
    }
    for (int tile = core; tile < 32; tile += Args::cubes) {
        if (tile != core) { asc_sync(); attn::preload(a, tile); }
        auto wa = (__gm__ uint8_t*)a.wa + tile * 4096 * 32;
        asc_copy_gm2l1_align(panel<uint8_t>(Tail), wa + 1024 * 32, 1, 3072 * 32, 0, 0, false, 4, 0, 3072 * 32);
        if (tile == core) activation<4096>(a.xf, a.xs);
        else fence<PIPE_MTE2, PIPE_MTE1>();
        project<4096, 32, FirstBridge, 0>();
    }
    asc_sync();
    for (int tile = core; tile < 32; tile += Args::cubes) {
        auto wb = (__gm__ uint8_t*)a.wb + tile * 1024 * 160;
        asc_copy_gm2l1_align(panel<uint8_t>(WeightB), wb, 1, 1024 * 160, 0, 0, false, 4, 0, 1024 * 160);
        nz(16);
        asc_copy_gm2l1_nd2nz(panel<int16_t>(ScalesB), (__gm__ int16_t*)a.sb + tile * 160, 10240, 4, 16, 160, 0, false);
        if (tile == core) {
            activation<1024>(a.mf, a.ms);
            project<1024, 160, SecondBridge, 7168>();
        } else {
            fence<PIPE_MTE2, PIPE_MTE1>();
            project<1024, 160, 10, 0>();
        }
        asc_sync();
    }
    asc_sync_intra_wait(PIPE_FIX, FirstBridge);
    asc_set_mmad_direction_n();
}
} // namespace dsv41::aot::track_f::output
