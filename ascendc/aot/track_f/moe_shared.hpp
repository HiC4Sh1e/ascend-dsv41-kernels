// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_gate.hpp"

namespace dsv41::aot::track_f::experts {
using Fp8 = fp8_e4m3fn_t;

// Gate matmul: four independent K splits per 48-expert tile.
// The FP32 partials retain their 3072-element physical row pitch.
template<class Args> __aicore__ inline void logits(const Args &a, int core) {
    constexpr int Tokens = Args::rows, Experts = Args::experts;
    constexpr int Splits = Experts == 128 ? 8 : 4, K = Hidden / Splits, Width = Experts * Splits / 32;
    asc_sync_block_wait(PIPE_MTE2, 0);
    for (int owner = core; owner < 32; owner += Args::cubes) {
        int k = owner % Splits * K, col = owner / Splits * Width;
        auto x = (__cbuf__ bfloat16_t *)0;
        auto w = x + 16 * K;
        auto acc = (__cc__ float *)0;
        asc_set_mmad_direction_n();
        nzRows(Width);
        asc_copy_gm2l1_nd2nz(w, a.n1_gw + col * Hidden + k, 2 * Hidden, 4, Width, K, 0, false);
        nzRows(16);
        asc_copy_gm2l1_nd2nz(x, a.ybf + k, 2 * Hidden, 0, Tokens, K, 0, false);
        fence<PIPE_MTE2, PIPE_MTE1>();

        for (int step = 0; step < K / 160; ++step) {
            int slot = step % 2;
            auto left = (__ca__ bfloat16_t *)(uintptr_t)(slot * 16 * 160 * 2);
            auto right = (__cb__ bfloat16_t *)(uintptr_t)(slot * Width * 160 * 2);
            asc_lock(PIPE_MTE1, slot);
            asc_copy_l12l0a(left, x, 0, step * 10, 1, 10, 1, 1);
            asc_copy_l12l0b(right, w, 0, step * 10, Width / 16, 10, Width / 16, Width / 16);
            asc_unlock(PIPE_MTE1, slot);
            asc_lock(PIPE_M, slot);
            if (step == 0) asc_mmad(acc, left, right, 16, 160, Width, 2, true, false, true);
            else asc_mmad(acc, left, right, 16, 160, Width, step + 1 == K / 160 ? 3 : 2, true, false, false);
            asc_unlock(PIPE_M, slot);
        }
        storeTile(a.n1_logits + owner % Splits * Experts + col, acc, Width, Tokens, Experts * 8);
        asc_sync();
    }
    releaseCube<1>();
}

// The shared expert uses MXFP8. W13 partitions K four ways across 24 cores.
// W2 uses all 32 cores, issuing two independent 80-column products each.
template<bool Up, class Args> __aicore__ inline void sharedProjection(const Args &a, int physical) {
    constexpr int Tokens = Args::rows;
    if constexpr (!Up) asc_sync_block_wait(PIPE_S, 0);
    for (int core = physical; core < (Up ? Args::cubes : 32); core += Args::cubes) {
        constexpr int K = Up ? 1280 : 320, N = Up ? 96 : 160, Pairs = K / 64;
        constexpr int Slice = Up ? 128 : K, Width = Up ? N : N / 2;
        auto x = (__cbuf__ Fp8 *)0;
        auto sx = (__cbuf__ Scale *)(16 * K);
        auto w = (__cbuf__ Fp8 *)32768;
        auto sw = (__cbuf__ Scale *)(32768 + K * N);
        auto weights = Up ? a.n1_a : a.z;
        auto scales = Up ? a.n1_sa : a.sz;
        auto input = Up ? (__gm__ uint8_t *)a.yfp8 : a.q_s;
        auto exponent = Up ? a.ysf : a.sf_s;
        int k = Up ? core % 4 * K : 0;
        if (!Up || core < 24) {
            nzRows(Pairs);
            asc_copy_gm2l1_nd2nz((__cbuf__ int16_t *)sw, (__gm__ int16_t *)(scales + core * N * K / 32),
                                 2 * N, 4, Pairs, N, 0, false);
            constexpr int Lead = Up ? 96 * 1024 : N * K;
            auto src = weights + core * N * K;
            asc_copy_gm2l1_align((__cbuf__ uint8_t *)w, src, 1, Lead, 0, 0, false, 4, 0, Lead);
            if constexpr (Up)
                asc_copy_gm2l1_align((__cbuf__ uint8_t *)w + Lead, src + Lead, 1, N * K - Lead, 0, 0, false, 4, 0, N * K - Lead);
        }
        if constexpr (Up) asc_sync_block_wait(PIPE_MTE2, 2);
        if (!Up || core < 24) {
            nzRows(16);
            asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)x, (__gm__ int8_t *)(input + k), Up ? Hidden : K, 0, Tokens, K, 0, false);
            nzRows(Pairs);
            asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)sx, (__gm__ int16_t *)(exponent + k / 32),
                                 Up ? Hidden / 32 : K / 32, 0, Pairs, Tokens, 0, false);
            fence<PIPE_MTE2, PIPE_MTE1>();
            for (int step = 0; step < (Up ? 10 : 2); ++step) {
                int slot = step % 2, row = Up ? 0 : slot * 5, part = Up ? step : 0;
                auto left = (__ca__ Fp8 *)(uintptr_t)(slot * 16 * Slice);
                auto right = (__cb__ Fp8 *)(uintptr_t)(slot * Width * Slice);
                auto acc = (__cc__ float *)(uintptr_t)(row * 16 * 16 * sizeof(float));
                asc_lock(PIPE_MTE1, slot);
                asc_copy_l12l0a(left, x, 0, part * 4, 1, Slice / 32, 1, 1);
                asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(left) / 16, sx, 0, part * 2, 1, Slice / 64, Pairs, Slice / 64);
                asc_copy_l12l0b(right, w, row, part * 4, Width / 16, Slice / 32, N / 16, Width / 16);
                asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(right) / 16, sw, row, part * 2, Width / 16, Slice / 64, Pairs, Slice / 64);
                asc_unlock(PIPE_MTE1, slot);
                asc_lock(PIPE_M, slot);
                if (part == 0) asc_mmad_mx(acc, left, right, 16, Slice, Width, Up ? 2 : 3, true, false, true);
                else asc_mmad_mx(acc, left, right, 16, Slice, Width, step == 9 ? 3 : 2, true, false, false);
                asc_unlock(PIPE_M, slot);
                if constexpr (!Up) storeTile(a.shared + core * N + step * Width, acc, Width, Tokens, Hidden);
            }
            if constexpr (Up)
                storeTile(a.n1_gu_s + core % 4 * Tokens * GateWidth + core / 4 * N, (__cc__ float *)0, N, Tokens, GateWidth);
        }
        if constexpr (Up) releaseCube<5>();
        asc_sync();
    }
}

__simd_callee__ inline void roundBf(Float& value) {
    vector_bfloat16_t packed;
    auto all = asc_create_mask_b32(PAT_ALL);
    asc_float2bfloat16_rn(packed, value, all, ASC_POSITION_EVEN);
    asc_bfloat162float(value, packed, all);
}

template<bool Draft>
__simd_vf__ inline void sharedSwiGLU(__ubuf__ float *partials, __ubuf__ bfloat16_t *rounded,
                                     __ubuf__ uint8_t *q, __ubuf__ uint8_t *sf) {
    auto all = asc_create_mask_b32(PAT_ALL), halfMask = asc_create_mask_b32(PAT_VL32);
    Float zero;
    asc_duplicate_scalar(zero, 0.f);
    Bits upper, bias, reciprocal;
    upperLanes(upper); asc_duplicate_scalar(bias, 8); asc_duplicate_scalar(reciprocal, 254);
#pragma unroll 3
    for (int col = 0; col < GateWidth; col += 64) {
        Float sum;
        fold(sum, partials + col, GateWidth);
        storeBf(rounded + col, sum);
    }
    asc_mem_bar(VST_VLD);
#pragma unroll 5
    for (int col = 0; col < DownTile; col += 64) {
        Float gate, up, denominator, value;
        loadBf(gate, rounded + col); loadBf(up, rounded + col + 288);
        asc_min_scalar(gate, gate, 10.f, all); asc_min_scalar(up, up, 10.f, all); asc_max_scalar(up, up, -10.f, all);
        asc_exp_sub(denominator, zero, gate, all); asc_add_scalar(denominator, denominator, 1.f, all);
        if constexpr (Draft) {
            // Draft matches the three BF16 rounding points of the unfused shared expert.
            Float one;
            asc_duplicate_scalar(one, 1.f);
            asc_div(value, one, denominator, all);
            roundBf(value);
            asc_mul(value, gate, value, all);
            roundBf(value);
            asc_mul(value, value, up, all);
            roundBf(value);
        } else {
            asc_div(value, gate, denominator, all);
            asc_mul(value, value, up, all);
        }
        if (col == 256) asc_select(value, value, zero, halfMask);
        Float magnitude;
        Bits hi, loMax, hiMax, peak, exponent, inverse;
        asc_abs(magnitude, value, all);
        asc_reduce_max(loMax, (Bits &)magnitude, halfMask); asc_duplicate(loMax, loMax, all);
        asc_gather(hi, (Bits &)magnitude, upper);
        asc_reduce_max(hiMax, hi, halfMask); asc_duplicate(hiMax, hiMax, all);
        asc_select(peak, loMax, hiMax, halfMask);
        asc_max_scalar(peak, peak, 953267991, all);
        if constexpr (!Draft) asc_add_scalar(peak, peak, 0x1fffff, all);
        asc_shiftright_scalar(exponent, peak, 23, all); asc_sub(exponent, exponent, bias, all);
        asc_sub(inverse, reciprocal, exponent, all); asc_shiftleft_scalar(inverse, inverse, 23, all);
        asc_mul(value, value, (Float &)inverse, all);
        vector_fp8_e4m3fn_t payload;
        asc_float2e4m3_rn_sat(payload, value, all);
        asc_storealign_pack_quarter((__ubuf__ float *)(q + col), (Float &)payload, all);
        writeScale(sf + col / 32, exponent, upper);
    }
    asc_mem_bar(VST_VLD);
}

template<class Args> __aicore__ inline void sharedActivation(const Args &a, int token) {
    auto partials = (__ubuf__ float *)0;
    auto rounded = (__ubuf__ bfloat16_t *)9216;
    auto q = (__ubuf__ uint8_t *)10496;
    read(partials, a.n1_gu_s + token * GateWidth, 2304, 0, 4, Args::rows * 2304, 2304);
    asc_sync();
    sharedSwiGLU<Args::draft>(partials, rounded, q, q + 320);
    asc_sync();
    write(a.q_s + token * 320, q, 320); write(a.sf_s + token * 10, q + 320, 10);
    asc_sync_pipe(PIPE_MTE3);
}
} // namespace dsv41::aot::track_f::experts
