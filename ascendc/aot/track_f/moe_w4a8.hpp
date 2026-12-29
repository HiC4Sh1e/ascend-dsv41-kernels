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

// One row per (token, top-3 lane). Reuse the larger W4A4 scratch planes.
// HC has already published the quantized input used by the shared expert.
template<class Args>
__aicore__ inline void draftW4A8(const Args &a, int core, int lane) {
    using namespace experts;
    constexpr int C = Args::cubes, R = Args::routes;
    static_assert(Args::draft && R == Args::rows * 3 && (Args::rows == 5 || Args::rows == 7));
    int worker = core * 2 + lane;
    uint64_t ctrl = asc_get_ctrl();
    if ASCEND_IS_AIC {
        logits(a, core);
        sharedProjection<true>(a, core);
        asc_sync_block_wait(PIPE_S, 6);
    }
    if ASCEND_IS_AIV {
        asc_set_ctrl(ctrl & ~(VectorControl | (1ULL << 56)));
        route<true>(a, worker);
        asc_sync_block_wait(PIPE_S, 5);
        asc_set_ctrl(ctrl & ~VectorControl);
        if (worker < Args::rows) sharedActivation(a, worker);
        releaseVector<0>();
    }
    local_w4a8::projectTiles<C, 5120, 640, 128, 256>(
        a.n1_ids, R, 3, a.yfp8, a.ysf, a.w13, a.s13, a.gu4, Args::experts);
    if ASCEND_IS_AIC {
        releaseCube<1>();
        sharedProjection<false>(a, core);
        asc_sync_block_wait(PIPE_S, 3);
    }
    if ASCEND_IS_AIV {
        asc_sync_block_wait(PIPE_S, 1);
        if (worker < R) {
            // W2 prefetch can start on MTE2 before MTE3 retires q and sf.
            // Keep the activation above both unpack buffers (end at 58368 B).
            constexpr int Base = 64 * 1024;
            auto gu = (__ubuf__ bfloat16_t *)Base;
            auto q = (__ubuf__ mx::Data *)(Base + 1280);
            auto sf = (__ubuf__ uint8_t *)(Base + 1600);
            read(gu, a.gu4 + worker * 640, 1280);
            fence<PIPE_MTE2, PIPE_V>();
            draftActivation(gu);
            mx::encode<320>(gu, q, sf);
            fence<PIPE_V, PIPE_MTE3>();
            write(a.q4 + worker * 320, q, 320);
            write(a.sf4 + worker * 10, sf, 10);
            fence<PIPE_MTE3, PIPE_MTE2>();
        }
        releaseVector<3>();
    }
    local_w4a8::projectTiles<C, 320, 5120, 160, 320>(
        a.n1_ids, R, 1, (__gm__ mx::Data *)a.q4, a.sf4, a.w2, a.s2, a.part24, Args::experts);
    if ASCEND_IS_AIC { releaseCube<5>(); }
    if ASCEND_IS_AIV {
        asc_sync_block_wait(PIPE_S, 5);
        asc_set_ctrl(ctrl);
    }
}
} // namespace dsv41::aot::track_f
