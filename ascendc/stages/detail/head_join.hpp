#pragma once

#include "res_nz_fp8.hpp"

static constexpr auto kHeadLoadPolicy = asc_load_l2_cache_mode::NOTALLOC_KEEP;

// FIX has consumed both sets of resident UB credits. Fence their reuse
// explicitly before the head can seed credits 0/1. No AIC joins AIV bar 6.
// The subsequent MTE2 -> MTE1 event 7 covers both staged B and fresh A.
__aicore__ __forceinline__ void join_head_pipelines() {
    if ASCEND_IS_AIC {
        set_intra_block(PIPE_FIX, 0, 11);
        set_intra_block(PIPE_FIX, 1, 11);
        wait_intra_block(PIPE_MTE2, 0, 12);
    } else {
        wait_intra_block(PIPE_S, asc_get_sub_block_id(), 11);
        pipe_barrier(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, 6);
        asc_sync_inter_wait(PIPE_S, 6);
        if (asc_get_sub_block_id() == 0u) set_intra_block(PIPE_S, 0, 12);
    }
}
