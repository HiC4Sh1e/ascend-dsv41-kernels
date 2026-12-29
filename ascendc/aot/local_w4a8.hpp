// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mx.hpp"

namespace dsv41::aot::local_w4a8 {
// The sign and magnitude bits of an E2M1 nibble map to E4M3 at 1/64
// of the original value. The packed UE8M0 weight exponents include +6.
__simd_vf__ inline void vf_w7_unpack_fp4_to_fp8(
    __ubuf__ uint8_t* ub_in, __ubuf__ uint8_t* ub_out, int32_t n_vec256) {
    vector_bool m8 = asc_create_mask_b8(PAT_ALL);
    vector_int8_t m_9c;
    asc_duplicate_scalar(m_9c, static_cast<int8_t>(0x9Cu), m8);
    __ubuf__ int8_t* in_s8  = reinterpret_cast<__ubuf__ int8_t*>(ub_in);
    __ubuf__ int8_t* out_s8 = reinterpret_cast<__ubuf__ int8_t*>(ub_out);
    #pragma unroll 1
    for (int32_t i = 0; i < n_vec256; ++i) {
        vector_int8_t w, ev, od, out0, out1;
        asc_loadalign(w, in_s8 + i * 256);
        ev = asc_shiftleft_scalar(w, 4, m8);
        ev = asc_shiftright_scalar(ev, 2, m8);
        asc_and(ev, ev, m_9c, m8);

        od = asc_shiftright_scalar(w, 2, m8);
        asc_and(od, od, m_9c, m8);

        asc_intlv(out0, out1, ev, od);
        asc_storealign(out_s8 + i * 512,       out0, m8);
        asc_storealign(out_s8 + i * 512 + 256, out1, m8);
    }
}


// A job is one output tile of one route. Both vector lanes feed the
// same cube. Slot ownership moves AIC -> both AIVs -> AIC for each slice.
template <int Cores, int K, int N, int Tile, int Step, class Id>
__aicore__ inline void projectTiles(
    __gm__ Id *ids, int routes, int topk, __gm__ mx::Data *x, __gm__ uint8_t *sx,
    __gm__ uint8_t *w, __gm__ uint8_t *sw, __gm__ bfloat16_t *y, int experts) {
    constexpr int Bytes = Tile * Step, Steps = K / Step, Tiles = N / Tile;
    static_assert(Bytes <= 65536 && Bytes % 1024 == 0 && K % Step == 0 && N % Tile == 0);
    constexpr int Base = 128 * 1024;
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();
        asc_enable_fp8();
        asc_set_fp32_mode();
    }
    for (int job = block_idx; job < routes * Tiles; job += Cores) {
        int row = job / Tiles;
        int expert = asc_load_dev(ids + row);
        if (expert < 0 || expert >= experts)
            continue;
        int panel = expert * Tiles + job % Tiles;
        if ASCEND_IS_AIV {
            int lane = asc_get_sub_block_id();
            auto packed = (__ubuf__ uint8_t *)0;
            auto unpacked = (__ubuf__ uint8_t *)32768;
            for (int step = 0; step < Steps; ++step) {
                int slot = step & 1;
                auto src = w + panel * (Tile * K / 2) + (step * 2 + lane) * (Bytes / 4);
                copy_gm2ub_align(packed, src, 1, Bytes / 4, 0, 0, false, 0, 0, 0);
                asc_sync();
                vf_w7_unpack_fp4_to_fp8(packed, unpacked, Bytes / 1024);
                asc_sync();
                asc_sync_intra_wait(PIPE_MTE3, slot);
                auto dst = (__cbuf__ uint8_t *)(uintptr_t)(Base + slot * Bytes + lane * (Bytes / 2));
                asc_copy_ub2l1(dst, unpacked, Bytes / 2);
                asc_sync_intra_arrive(PIPE_MTE3, lane * 16 + 2 + slot);
                asc_sync();
            }
        }
        if ASCEND_IS_AIC {
            auto a = (__cbuf__ mx::Data *)0;
            auto sa = (__cbuf__ mx::Scale *)81920;
            auto sb = (__cbuf__ mx::Scale *)86016;
            int token = row / topk;
            mx::loadInput<K, 1>(x + token * K, sx + token * (K / 32), a, sa, 0);
            mx::nz(K / 64);
            asc_copy_gm2l1_nd2nz((__cbuf__ int16_t *)sb, (__gm__ int16_t *)(sw + panel * (Tile * K / 32)),
                                 Tile * 2, 0, K / 64, Tile, 0, false);
            asc_sync();
            for (int step = 0; step < Steps; ++step) {
                int slot = step & 1;
                asc_sync_intra_arrive(PIPE_MTE1, slot);
                asc_sync_intra_arrive(PIPE_MTE1, 16 + slot);
                asc_sync_intra_wait(PIPE_MTE1, 2 + slot);
                asc_sync_intra_wait(PIPE_MTE1, 18 + slot);
                auto b = (__cbuf__ mx::Data *)(uintptr_t)(Base + slot * Bytes);
                mx::multiply<K, Step, Tile, 0>(a, sa, b, sb, step, 0, 0, 1, 2);
                asc_sync();
            }
            asc_set_l0c2gm_nz2nd(1, 0, 0);
            dsv41::aot::asc_copy_l0c2gm(y + job * Tile, (__cc__ float *)0, Tile, 1, N, 16, 0, 0, 3,
                                       QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
            asc_sync();
        }
    }
}
} // namespace dsv41::aot::local_w4a8
