// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_shared.hpp"

namespace dsv41::aot::layer {
template<class Args>
__aicore__ inline void moe(const Args &a, int core, int lane) {
    using namespace experts;
    if ASCEND_IS_AIC {
        logits(a, core);
        sharedProjection<true>(a, core);
        upProjection(a);
        sharedProjection<false>(a, core);
        downProjection(a);
        if constexpr (Args::boundary) publish<PIPE_FIX, 7>();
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
        publish<PIPE_MTE3, 0>();
        activate(a, lane);
        if (lane == 0) consume(a.n1_meta, a.part24);
        asc_set_ctrl(ctrl);
    }
}
} // namespace dsv41::aot::layer
