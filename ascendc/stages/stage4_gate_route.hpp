#pragma once

#include "verify_layer.hpp"

__aicore__ __forceinline__ void VerifyLayer::gate_route_cube() {
    // Each of the first twelve cores consumes flag 10 inside the gate.
    // The remaining cores consume it after staging shared weights below.
    static_assert(n_gate_blocks == kStripeBegin && !Ca::fast_gate);
    if (run.bid < n_gate_blocks) {
        run_bf16_gate_local_aic_bs4(run.bid, M, E, run.local_base, w_gate_q, run.gate_logits, dense_l2);
    }
    // Publish logits before HC. Barrier 7 later joins W13 before Sinkhorn.
    asc_sync_inter_arrive(PIPE_FIX, 13);
    asc_sync_inter_wait(PIPE_FIX, 13);
    if (run.bid < Cfg::rows / 2u) {
        set_intra_block(PIPE_FIX, 0, 9);
        set_intra_block(PIPE_FIX, 1, 9);
    }
    res_run_hc_fn_aic(Ca::nz_bf16, ub2l1_hc, run.bid, 32u, false, attn_fn_pack, run.r_packed,
                      run.scratch_fn_a, M, dense_l2);
    if (run.bid >= kStripeBegin) {
        if (run.my_shared_tiles > 0u) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            constexpr l1_ptr<float8_e4m3_t, Major::K> sh_b0(128, 1024, L1Map::sh_b0.offset);
            constexpr l1_ptr<int16_t> sh_sfb(128, 80, L1Map::sh_sfb.offset);
            constexpr l0b_ptr<float8_e4m3_t> sh_l0b(128, 256);
            auto b0p = sh_l0b[0].as_mad_aligned(128u, 256u);
            auto b1p = sh_l0b[1].as_mad_aligned(128u, 256u);
            copy_l1_to_l0b(b0p, sh_b0[0], 0, 0u);
            copy_l1_to_l0b_mx(b0p, sh_sfb[0], 0, 0u, 256u);
            copy_l1_to_l0b(b1p, sh_b0[0], 0, 256u);
            copy_l1_to_l0b_mx(b1p, sh_sfb[0], 0, static_cast<uint16_t>(256u / MX_SF_DIVISOR), 256u);
        }
        wait_intra_block(PIPE_MTE2, 0, 10);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    }
}

__aicore__ __forceinline__ void VerifyLayer::gate_route_vector() {
    if (run.bid < Cfg::rows / 2u) {
        const int32_t row = static_cast<int32_t>(run.bid * 2u + sub);
        __ubuf__ float *ub_logits = reinterpret_cast<__ubuf__ float *>(Scratch::Gate::logits.offset);
        __ubuf__ float *ub_bias = reinterpret_cast<__ubuf__ float *>(Scratch::Gate::bias.offset);
        __ubuf__ int32_t *ub_ids = reinterpret_cast<__ubuf__ int32_t *>(Scratch::Gate::ids.offset);
        __ubuf__ float *ub_w = reinterpret_cast<__ubuf__ float *>(Scratch::Gate::weights.offset);
        if (row < M) asc_copy_gm2ub_align(ub_bias, gate_bias, static_cast<uint32_t>(E) * sizeof(float));
        wait_intra_block(PIPE_MTE2, sub, 9);
        if (row < M) {
            asc_copy_gm2ub_align(ub_logits, run.gate_logits + static_cast<int64_t>(row) * E,
                                 static_cast<uint32_t>(E) * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            static_assert(E == 6 * 64);
            asc_vf_call<vf_res_gate_score_and_topk>(ub_logits, ub_bias, ub_ids, ub_w, topk);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_copy_ub2gm_align(run.topk_ids + static_cast<int64_t>(row) * 8, ub_ids, 32u);
            asc_copy_ub2gm_align(run.topk_w + static_cast<int64_t>(row) * 8, ub_w, 32u);
            {
                constexpr uint64_t kTopkRep4Slot = Arena::topk.offset;
#pragma unroll
                for (uint64_t c = 0; c < 3ull; ++c) {
                    const uint64_t rep_base = run.local_base + kTopkRep4Slot + c * Arena::small_replica;
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ int32_t *>(rep_base) + static_cast<int64_t>(row) * 8,
                                         ub_ids, 32u);
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ float *>(rep_base + Arena::topk_weights) +
                                             static_cast<int64_t>(row) * 8,
                                         ub_w, 32u);
                }
            }
        }
    }
    asc_sync_inter_arrive(PIPE_MTE3, 11);
    asc_sync_inter_wait(PIPE_S, 11);
    if (sub == 0u) {
        set_intra_block(PIPE_S, 0, 11);
    }

    route_experts();
}

__aicore__ __forceinline__ void VerifyLayer::route_experts() {
    {
        static_assert(Cfg::rows <= 24u && topk == 6 && E == 384);
        auto *ub_all_ids = reinterpret_cast<__ubuf__ int32_t *>(Ub::route_ids.offset);
        auto *ub_all_w = reinterpret_cast<__ubuf__ float *>(Ub::route_probs.offset);
        auto *ids = reinterpret_cast<__ubuf__ uint16_t *>(Ub::experts.offset);
        auto *ub_w_shared = reinterpret_cast<__ubuf__ float *>(Scratch::W13::common.offset);
        static_assert(Scratch::W13::current.offset + Scratch::W13::current.bytes <= Ub::residual.offset);
        {
            const uint32_t pl = (run.bid * 2u + sub) & 3u;
            const uint32_t tk_bytes = static_cast<uint32_t>(M) * 32u;
            if (pl == 0u) {
                asc_copy_gm2ub_align(ub_all_ids, run.topk_ids, tk_bytes);
                asc_copy_gm2ub_align(ub_all_w, run.topk_w, tk_bytes);
            } else {
                const uint64_t rep_base =
                    run.local_base + Arena::topk.offset + static_cast<uint64_t>(pl - 1u) * Arena::small_replica;
                asc_copy_gm2ub_align(ub_all_ids, reinterpret_cast<__gm__ int32_t *>(rep_base), tk_bytes);
                asc_copy_gm2ub_align(ub_all_w, reinterpret_cast<__gm__ float *>(rep_base + Arena::topk_weights),
                                     tk_bytes);
            }
        }
        for (uint32_t m = 0u; m < Cfg::row_stride; ++m)
            ub_w_shared[m] = (m < static_cast<uint32_t>(M) && run.req_valid(Cfg::request_for_row(m))) ? 1.0f : 0.0f;
        uint64_t seen0 = 0ull, seen1 = 0ull, seen2 = 0ull, seen3 = 0ull, seen4 = 0ull, seen5 = 0ull;
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
        for (int32_t m = 0; m < M; ++m) {
            if (!run.req_valid(Cfg::request_for_row(m))) {
#pragma unroll
                for (int32_t k = 0; k < 6; ++k) ub_all_ids[m * 8 + k] = -1;
                continue;
            }
#pragma unroll
            for (int32_t k = 0; k < 6; ++k) {
                const uint32_t eid = static_cast<uint32_t>(ub_all_ids[m * 8 + k]);
                if (eid < 384u) {
                    const uint64_t bit = 1ull << (eid & 63u);
                    const uint32_t w = eid >> 6u;
                    if (w == 0u)
                        seen0 |= bit;
                    else if (w == 1u)
                        seen1 |= bit;
                    else if (w == 2u)
                        seen2 |= bit;
                    else if (w == 3u)
                        seen3 |= bit;
                    else if (w == 4u)
                        seen4 |= bit;
                    else
                        seen5 |= bit;
                }
            }
        }
        if (sub == 0u) {
            auto *mb64 = reinterpret_cast<__gm__ uint64_t *>(run.local_base + Arena::route.offset +
                                                             static_cast<uint64_t>(run.bid) * Arena::route_stride);
            asc_store_dev(mb64 + 0, seen0);
            asc_store_dev(mb64 + 1, seen1);
            asc_store_dev(mb64 + 2, seen2);
            asc_store_dev(mb64 + 3, seen3);
            asc_store_dev(mb64 + 4, seen4);
            asc_store_dev(mb64 + 5, seen5);
            set_intra_block(PIPE_S, 0, 2);
        }
        int32_t cnt = 0;
        const uint64_t seen_arr[6] = {seen0, seen1, seen2, seen3, seen4, seen5};
#pragma unroll
        for (uint32_t w = 0u; w < 6u; ++w) {
            uint64_t bm = seen_arr[w];
            while (bm != 0ull) {
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bm));
                bm &= (bm - 1ull);
                ids[cnt++] = static_cast<uint16_t>((w << 6u) + b);
            }
        }
        active_experts = cnt;
    }
}
