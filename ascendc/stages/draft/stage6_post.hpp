#pragma once

#include "layer.hpp"
#include "detail/residual.hpp"
#include "detail/qkv.hpp"
#include "detail/hyperconnection.hpp"

namespace dsv41::draft {

// Overlap the next QKV prefetch with the residual update. The last layer drains the remaining credits.
__aicore__ __forceinline__ void Layer::post_cube() {
    if (li + 1 < n_layers && run.bid < 28u) {
        stage_qkv(run.bid, run.descs[li + 1], nz_weights, dense_l2);
    }
    if (li + 1 < n_layers) {
        run.prev_ffn_fn_pack = ffn_fn_pack;
        wait_intra_block(PIPE_MTE2, 0, 12);
    } else {
        for (uint32_t sub = 0; sub < 2; ++sub) {
            wait_intra_block(PIPE_FIX, sub, 0);
            wait_intra_block(PIPE_FIX, sub, 1);
            wait_intra_block(PIPE_FIX, sub, 4);
            wait_intra_block(PIPE_FIX, sub, 5);
        }
        wait_intra_block(PIPE_FIX, 0, 6);
    }
}

__aicore__ __forceinline__ void Layer::post_vector() {
    const uint32_t sub = asc_get_sub_block_id();
    ++run.reg_local_epoch;
    if (run.bid < 8u && sub == 0u && run.bid != static_cast<uint32_t>(run.my_rank))
        asc_store_dev(
            reinterpret_cast<__gm__ int32_t *>(run.peer_ptrs[run.bid] + Arena::local_flags.offset + run.my_rank * 64u),
            run.reg_local_epoch);
    if (run.bid >= 2u && run.bid < 12u)
        memory::draft::publish(run.peer_ptrs, run.local_base, run.my_rank, (run.bid - 2u) * 2u + sub, moe_slot,
                               run.reg_local_epoch);
    if (run.bid >= kFirstStripeBlock) {
        const int32_t c = static_cast<int32_t>(run.bid - kFirstStripeBlock);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        __ubuf__ float *ub_coeff = reinterpret_cast<__ubuf__ float *>(Ub::coeff.offset);
        __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
        asc_copy_gm2ub_align(ub_coeff, run.coeff_b, static_cast<uint32_t>(M * 32 * sizeof(float)));
        asc_copy_gm2ub_align(ub_nw, next_norm_w + col0, 256u);
    }
    if (run.bid >= kFirstStripeBlock) {
        const int32_t c = static_cast<int32_t>(run.bid - kFirstStripeBlock);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        const int32_t wid40 = c * 2 + static_cast<int32_t>(sub);
        const uint64_t stripe_off_bytes = static_cast<uint64_t>(wid40) * static_cast<uint64_t>(M) * 256u;
        const int32_t node_base = run.my_rank & ~7;
        __ubuf__ bfloat16_t *ub_peers = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::peers.offset);
        __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
        __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::yq.offset);
        __ubuf__ float *ub_sq_out = reinterpret_cast<__ubuf__ float *>(Ub::sq.offset);
        __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset);
        __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf.offset);
        memory::draft::collect(ub_peers, run.peer_ptrs, run.local_base, wid40, moe_slot, run.reg_local_epoch);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_vf_call<vf_mhc_128_post_inplace>(ub_peers, M);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_copy_ub2gm_align(run.scratch_sq_b + static_cast<int64_t>(wid40) * 32, ub_sq_out, 128u);
        asc_copy_ub2gm_align(run.scratch_sq_b + 1280 + static_cast<int64_t>(wid40) * 32, ub_sq_out + 32, 128u);
        asc_sync_inter_arrive(PIPE_MTE3, 11);
        asc_sync_inter_wait(PIPE_S, 11);
        asc_copy_gm2ub_align(ub_all_sq, run.scratch_sq_b, 40u * 32u * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        if (li + 1 < n_layers) publish_res_hc(false, run.bid, sub, M, run.r_packed);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
        asc_vf_call<vf_rmsnorm_fp8_only_128>(M);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align(run.x_q + col0, ub_y_q, static_cast<uint16_t>(M), 128u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, kHiddenSize, 128u);
        asc_copy_ub2gm_align(run.x_sf + static_cast<int64_t>(wid40 * 2) * Shape::bm, ub_sf_out, Shape::bm * 4u);
    } else {
        asc_sync_inter_arrive(PIPE_MTE3, 11);
        asc_sync_inter_wait(PIPE_S, 11);
    }
    if (li + 1 < n_layers) {
        run.prev_ffn_scale = ffn_hc_scale;
        run.prev_ffn_base = ffn_hc_base;
        asc_sync_inter_arrive(PIPE_MTE3, 6);
        asc_sync_inter_wait(PIPE_S, 6);
        if (sub == 0u) set_intra_block(PIPE_S, 0, 12);
    }
    if (li + 1 == n_layers) {
        if (run.bid == 0u && sub == 0u) {
            asc_store_dev(reinterpret_cast<__gm__ int32_t *>(run.local_base + Arena::local_epoch.offset),
                          run.reg_local_epoch);
        }
    }
}

} // namespace dsv41::draft
