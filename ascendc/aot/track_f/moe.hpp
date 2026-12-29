// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_shared.hpp"
#ifdef DSV41_TRACK_F_DRAFT_W4A8
#include "moe_w4a8.hpp"
#endif

namespace dsv41::aot::track_f {
template<bool W4A8, class Args>
__aicore__ inline void moe(const Args &a, int core, int lane) {
    if constexpr (W4A8) {
        draftW4A8(a, core, lane);
        return;
    }
    using namespace experts;
    constexpr int Tokens = Args::rows, Cores = Args::cubes;
    if ASCEND_IS_AIC {
        logits(a, core);
        sharedProjection<true>(a, core);
        upProjection<Tokens, Cores>(a.n1_xfp4, a.n1_sxfp4, a.w13, a.s13, a.gu4, a.n1_meta);
        sharedProjection<false>(a, core);
        downProjection<Tokens, Cores>(a.q4, a.sf4, a.w2, a.s2, a.n1_meta);

    }
    if ASCEND_IS_AIV {
        auto ctrl = asc_get_ctrl();
        asc_set_ctrl(ctrl & ~(VectorControl | (1ULL << 56)));
        route(a, core * 2 + lane);
        asc_sync_block_wait(PIPE_S, 5);
        // Lane 1 feeds W2. Lane 0 must acknowledge the same global barriers
        // before draining FIXPIPE through the two-slot ring on flags 13 and 14.
        asc_set_ctrl(ctrl & ~VectorControl);
        if (lane == 1 && core < Tokens) sharedActivation(a, core);
        releaseVector<0>();
        if (lane == 1) {
            activate<Tokens, Args::routes, Cores>(a.n1_meta, a.gu4, a.n1_prob, a.n1_mult, a.q4, a.sf4);
        } else {
            asc_sync_block_wait(PIPE_S, 1);
            releaseVector<3>();
            asc_sync_block_wait(PIPE_S, 5);
            releaseVector<4>();
            consume<Tokens, Cores>(a.n1_meta, a.part24);
        }
        ffts_cross_core_sync(PIPE_MTE3, ffts(12));
        asc_sync_block_wait(PIPE_S, 12);
        asc_set_ctrl(ctrl);
    }
}
} // namespace dsv41::aot::track_f
