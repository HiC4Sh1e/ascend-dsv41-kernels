// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../local_w4a8.hpp"

namespace dsv41::aot::track_f {
__simd_vf__ inline void draftActivation(__ubuf__ bfloat16_t *gu) {
    using namespace experts;
    auto all = asc_create_mask_b32(PAT_ALL);
    Float zero;
    asc_duplicate_scalar(zero, 0.f);
    for (int col = 0; col < 320; col += 64) {
        Float gate, up, denom, value;
        loadBf(gate, gu + col);
        loadBf(up, gu + col + 320);
        asc_min_scalar(gate, gate, 10.f, all);
        asc_min_scalar(up, up, 10.f, all);
        asc_max_scalar(up, up, -10.f, all);
        asc_exp_sub(denom, zero, gate, all);
        asc_add_scalar(denom, denom, 1.f, all);
        asc_div(value, gate, denom, all);
        asc_mul(value, value, up, all);
        storeBf(gu + col, value);
    }
    asc_mem_bar(VST_VLD);
}

// Before W2, part24 is free for 6 * (2560 + 160) bytes per token.
// HC leaves each 1024-channel MXFP8 stripe in its producer's UB.
template<class Args>
__aicore__ inline void draftW4A8(const Args &a, int core, int lane) {
    using namespace experts;
    constexpr int C = Args::cubes, R = Args::routes, T = Args::rows;
    static_assert(Args::draft && R == T * 3 && (T == 5 || T == 7));
    int worker = core * 2 + lane;
    auto x = (__gm__ uint8_t *)a.part24;
    auto ctrl = asc_get_ctrl();
    if ASCEND_IS_AIC {
        logits(a, core);
        sharedProjection<true>(a, core);
        asc_sync_block_wait(PIPE_S, 6);
    }
    if ASCEND_IS_AIV {
        asc_set_ctrl(ctrl & ~(VectorControl | (1ULL << 56)));
        if (worker < T * 5) {
            auto stripe = (__ubuf__ uint8_t *)75936;
            init_w4a8_lut((__ubuf__ uint8_t *)local_w4a8::Table);
            fence<PIPE_S, PIPE_V>();
            local_w4a8::publish<1024, T>(stripe, stripe + 1024, x, x + T * 6 * 2560, worker);
        }
        route<true>(a, worker);
        asc_sync_block_wait(PIPE_S, 5);
        asc_set_ctrl(ctrl & ~VectorControl);
        if (lane && core < T) sharedActivation(a, core);
        // Wait for route publication before MTE2 reads the shared descriptor.
        fence<PIPE_MTE3, PIPE_MTE2>();
        releaseVector<0>();
    }
    local_w4a8::grouped<C, T, 5120, 640, 128>(a.n1_meta, x, x + T * 6 * 2560, a.w13, a.s13, a.gu4, lane);
    if ASCEND_IS_AIC {
        sharedProjection<false>(a, core);
        asc_sync_block_wait(PIPE_S, 3);
    }
    if ASCEND_IS_AIV {
        ffts_cross_core_sync(PIPE_MTE3, ffts(9));
        asc_sync_block_wait(PIPE_S, 9);
        if (worker < R) {
            int routeIndex = asc_load_dev(a.n1_meta + OrderedRoute + worker);
            auto gu = (__ubuf__ bfloat16_t *)65536;
            auto q = (__ubuf__ mx::Data *)66816;
            auto sf = (__ubuf__ uint8_t *)67328;
            read(gu, a.gu4 + routeIndex * 640, 1280);
            fence<PIPE_MTE2, PIPE_V>();
            draftActivation(gu);
            mx::encode<320>(gu, q, sf);
            local_w4a8::publish<320, R>((__ubuf__ uint8_t *)q, sf, a.q4, a.sf4, worker);
        }
        releaseVector<3>();
    }
    local_w4a8::grouped<C, T, 320, 5120, 160>(a.n1_meta, a.q4, a.sf4, a.w2, a.s2, a.part24, lane);
    if ASCEND_IS_AIC { releaseCube<5>(); }
    if ASCEND_IS_AIV {
        asc_sync_block_wait(PIPE_S, 5);
        ffts_cross_core_sync(PIPE_MTE3, ffts(12));
        asc_sync_block_wait(PIPE_S, 12);
        asc_set_ctrl(ctrl);
    }
}
} // namespace dsv41::aot::track_f
