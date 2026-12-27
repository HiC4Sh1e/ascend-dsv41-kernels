#pragma once

#include "layer.hpp"
#include "detail/routing.hpp"
#include "detail/hyperconnection.hpp"

namespace dsv41::draft {

__aicore__ __forceinline__ void Layer::gate_route_cube() {
    if (run.bid < n_gate_blocks) {
        constexpr uint32_t BM = Shape::bm, BN = 32, BK = 1024;
        constexpr uint32_t MM = Shape::bm, MN = 32, MK = 1024;
        constexpr uint32_t kL1S = 5, kL0S = 2, kSFPairs = 80;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, L1Map::bank.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(1) <= L1Map::hc_a.offset);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(kHiddenSize, reinterpret_cast<uintptr_t>(run.x_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(run.x_sf));
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(kHiddenSize, reinterpret_cast<uintptr_t>(w_gate_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(static_cast<uint64_t>(E), reinterpret_cast<uintptr_t>(w_gate_sf));
        const uint32_t n0 = run.bid * BN;
        res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
        if (nz_weights)
            res_load_w_b(true, l1b[0], gm_b, n0, 0, BN, 5u * BK, dense_l2);
        else {
            for (uint32_t kb = 0; kb < 5u; ++kb) res_load_w_b(false, l1b[kb], gm_b, n0, kb * BK, BN, BK, dense_l2);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        {
            auto b0 = l0b[0].as_mad_aligned(MN, MK);
            auto b1 = l0b[1].as_mad_aligned(MN, MK);
            copy_l1_to_l0b(b0, l1b[0], 0, 0);
            copy_l1_to_l0b_mx(b0, l1_sfb[0], 0, 0u, MK);
            copy_l1_to_l0b(b1, l1b[1], 0, 0);
            copy_l1_to_l0b_mx(b1, l1_sfb[0], 0, 16u, MK);
        }
        wait_intra_block(PIPE_MTE2, 0, 10);
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
        }
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
            const bool is_first = (kb == 0u), is_last = (kb == 4u);
            const uint16_t sf_y = static_cast<uint16_t>(kb * 16u);
            auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(a_t, l1a[kb], 0, 0);
            copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
            if (kb >= 2u) {
                copy_l1_to_l0b(b_t, l1b[kb], 0, 0);
                copy_l1_to_l0b_mx(b_t, l1_sfb[0], 0, sf_y, MK);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
        copy_l0c_to_gm(run.gate_logits + static_cast<uint64_t>(n0), l0c_tile, static_cast<uint32_t>(M), BN,
                       static_cast<uint32_t>(E));
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_FIX);
    } else {
        if (run.bid < kFirstStripeBlock) wait_intra_block(PIPE_MTE2, 0, 10);
    }
    run_hc_fn_aic(nz_bf16, false, false, run.bid, 32u, false, attn_fn_pack, run.r_packed, run.scratch_fn_a, M,
                  dense_l2);
    if (run.bid >= kFirstStripeBlock) {
        // Only these bids use flag 15 and the resident residual, independent of run.x_q.
        wait_intra_block(PIPE_MTE2, 0, 10);
        pipe_barrier(PIPE_ALL);
    }
    asc_sync_inter_arrive(PIPE_FIX, 13);
    asc_sync_inter_wait(PIPE_FIX, 13);
    if (run.bid < static_cast<uint32_t>((M + 1) / 2)) {
        set_intra_block(PIPE_FIX, 0, 9);
        set_intra_block(PIPE_FIX, 1, 9);
    }
}

__aicore__ __forceinline__ void Layer::gate_route_vector(Route &route) {
    const uint32_t sub = asc_get_sub_block_id();
    if (run.bid < static_cast<uint32_t>((M + 1) / 2)) {
        const int32_t row = static_cast<int32_t>(run.bid * 2u + sub);
        __ubuf__ float *ub_logits = reinterpret_cast<__ubuf__ float *>(Gate::logits.offset);
        __ubuf__ float *ub_bias = reinterpret_cast<__ubuf__ float *>(Gate::bias.offset);
        __ubuf__ int32_t *ub_ids = reinterpret_cast<__ubuf__ int32_t *>(Gate::ids.offset);
        __ubuf__ float *ub_w = reinterpret_cast<__ubuf__ float *>(Gate::weights.offset);
        if (row < M) asc_copy_gm2ub_align(ub_bias, gate_bias, static_cast<uint32_t>(E) * sizeof(float));
        wait_intra_block(PIPE_MTE2, sub, 9);
        if (row < M) {
            asc_copy_gm2ub_align(ub_logits, run.gate_logits + static_cast<int64_t>(row) * E,
                                 static_cast<uint32_t>(E) * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_vf_call<vf_gate_score_and_topk_128>(ub_logits, ub_bias, ub_ids, ub_w, topk);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_copy_ub2gm_align(run.topk_ids + static_cast<int64_t>(row) * 8, ub_ids, 32u);
            asc_copy_ub2gm_align(run.topk_w + static_cast<int64_t>(row) * 8, ub_w, 32u);
        }
    }
    asc_sync_inter_arrive(PIPE_MTE3, 11);
    asc_sync_inter_wait(PIPE_S, 11);
    {
        __ubuf__ int32_t *ub_all_ids = reinterpret_cast<__ubuf__ int32_t *>(Ub::route_ids.offset);
        __ubuf__ float *ub_all_w = reinterpret_cast<__ubuf__ float *>(Ub::route_probs.offset);
        __ubuf__ float *ub_w_all = reinterpret_cast<__ubuf__ float *>(Ub::weights.offset);
        asc_copy_gm2ub_align(ub_all_ids, run.topk_ids, static_cast<uint32_t>(M * 8 * sizeof(int32_t)));
        asc_copy_gm2ub_align(ub_all_w, run.topk_w, static_cast<uint32_t>(M * 8 * sizeof(float)));
        // Each valid row contributes at most topk distinct experts. No truncation.
        static_assert(E == 128 && max_act >= M * topk);
        int32_t slot[E];
        for (int32_t e = 0; e < E; ++e) slot[e] = -1;
        for (int32_t e = 0; e < max_act; ++e)
            for (int32_t m = 0; m < M; ++m) ub_w_all[e * 64 + m] = 0.0f;
        for (int32_t m = 0; m < M; ++m) ub_w_all[max_act * 64 + m] = 1.0f;
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
        for (int32_t m = 0; m < M; ++m) {
            if (!run.bs_valid[m / 5]) continue;
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t e = ub_all_ids[m * 8 + k];
                if (static_cast<uint32_t>(e) < E) slot[e] = 0;
            }
        }
        // Publish in expert order. The mailbox and Stage 5 consume the same list.
        int32_t cnt = 0;
        for (int32_t e = 0; e < E; ++e) {
            if (slot[e] < 0) continue;
            route.ids[cnt] = e;
            slot[e] = cnt++;
        }
        for (int32_t m = 0; m < M; ++m) {
            if (!run.bs_valid[m / 5]) continue;
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t e = ub_all_ids[m * 8 + k];
                if (static_cast<uint32_t>(e) < E) ub_w_all[slot[e] * 64 + m] += ub_all_w[m * 8 + k];
            }
        }
        route.count = cnt;
        if (sub == 0u) {
            asc_store_dev(route_mail, cnt);
            const int32_t ng = (cnt + 3) >> 2;
            for (int32_t g = 0; g < ng; ++g) {
                asc_store_dev(route_mail + 1 + g, static_cast<int32_t>(route.packed_ids(g)));
            }
            if (run.bid == 0u) asc_store_dev(run.act_count + 9 + li, cnt);
            set_intra_block(PIPE_S, 0, 2);
        }
    }
}

} // namespace dsv41::draft
