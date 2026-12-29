// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ep8_fast_native.hpp"
#include "ep8_tp8_w2.hpp"

struct Prefill8 {
    uint64_t q, sx, w, sw, ends, probability, mid, scale, out, rank, down;
};

// Sorted routes are processed in groups of at most 16. Both ranks in a pair
// choose complementary widths for the same expert. No padded GEMM columns.
extern "C" __global__ __mix__(1,2) void prefill_w4a8(Prefill8 a) {
    using namespace deep_gemm;
    constexpr auto hint = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const unsigned tiles = a.down ? 32 : 5;
    if ASCEND_IS_AIC {
        res_init_nz_copy();
        asc_set_mmad_direction_n();
        asc_enable_fp8();
        asc_set_fp32_mode();
    }
    for (unsigned task = get_block_idx(); task < 384 * tiles; task += 32) {
        unsigned eid = task / tiles;
        unsigned col = task % tiles;
        unsigned lr = static_cast<unsigned>(a.rank) ^ ((eid & 1) << 1);
        unsigned n = tp8_n0_for_rank(lr);
        if (!a.down && col >= n) continue;
        unsigned skip = (lr & 1) && n == 4;
        unsigned tile = eid * 5 + col + skip;
        auto ends = reinterpret_cast<__gm__ int32_t*>(a.ends);
        int stop = asc_load_dev(ends + eid + 1);
        for (int row = asc_load_dev(ends + eid); row < stop; row += 16) {
            int m = stop - row < 16 ? stop - row : 16;
            uint64_t mid = a.mid + row * 320;
            uint64_t sf = a.scale + (row / 16 + eid) * 160;
            if ASCEND_IS_AIC {
                if (!a.down) {
                    w7_run_routed_w13_w4a8_aic<0, true, true>(0, m, 0, true, a.q + row * 5120, 0,
                        reinterpret_cast<__gm__ int16_t*>(a.sw) + tile * 10240, hint, a.sx + row * 160);
                } else {
                    uint16_t ids[1] = {static_cast<uint16_t>(eid)};
                    tp8_w2_fp8<true>(col, m, 1, lr, ids, reinterpret_cast<__gm__ int16_t*>(a.sw), mid, hint, sf);
                }
            }
            if ASCEND_IS_AIV {
                unsigned sub = asc_get_sub_block_id();
                auto w = reinterpret_cast<__gm__ uint8_t*>(a.w);
                if (!a.down) {
                    if (!sub) set_intra_block(PIPE_MTE3, 0, 0);
                    tp8_stream_b<128>(w + tile * 327680, sub, 8, hint);
                    if (!sub) {
                        auto prob = reinterpret_cast<__ubuf__ float*>(16384);
                        auto q = reinterpret_cast<__ubuf__ uint8_t*>(18432);
                        auto scales = reinterpret_cast<__ubuf__ int16_t*>(20480);
                        asc_copy_gm2ub_align(prob, reinterpret_cast<__gm__ float*>(a.probability) + row, m * 4);
                        pipe_barrier(PIPE_ALL);
                        wait_intra_block(PIPE_V, 0, 0);
                        asc_vf_call<vf_w7_routed_swiglu<16>>(reinterpret_cast<__ubuf__ float*>(0), prob, q, scales, m);
                        pipe_barrier(PIPE_ALL);
                        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(mid) + col * 64, q, m, 64,
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 320, 64);
                        asc_copy_ub2gm_align(reinterpret_cast<__gm__ int16_t*>(sf) + col * 16, scales, 32);
                    }
                } else {
                    if (!sub) set_intra_block(PIPE_S, 0, 14);
                    set_intra_block(PIPE_MTE3, sub, 4);
                    tp8_stream_b<160>(w + (eid * 32 + col) * 25600 + skip * 5120, sub, n, hint);
                    wait_intra_block(PIPE_MTE3, sub, 4);
                    auto out = reinterpret_cast<__gm__ float*>(a.out) + row * 5120 + col * 160 + sub * 80;
                    asc_copy_ub2gm_align(out, reinterpret_cast<__ubuf__ float*>(0), m, 320,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 20480, 320);
                }
                pipe_barrier(PIPE_ALL);
            }
        }
    }
    pipe_barrier(PIPE_ALL);
}
