#pragma once

#include "verify_layer.hpp"

// Prefetch only on the last phase. Every phase must join before reusing credits.
__aicore__ __forceinline__ void prefetch_head(const VerifyRun &run) {
    if ASCEND_IS_AIC {
        if (run.stop_layer == Cfg::layers && run.bid < Cfg::cores)
            head_projection::start(run.bid, run.ext.head_q, run.ext.head_sf);
    }
    join_head_pipelines();
}

__aicore__ __forceinline__ void project_head(const VerifyRun &run) {
    if ASCEND_IS_AIC {
        project_logits<Cfg::rows>(run.x_q, reinterpret_cast<__gm__ int16_t *>(run.x_sf), run.ext.head_q,
                                  reinterpret_cast<__gm__ float *>(run.ext.head_pv) + 1024u);
    }
}
