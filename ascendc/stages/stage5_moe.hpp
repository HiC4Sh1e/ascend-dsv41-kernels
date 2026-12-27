#pragma once

#include "verify_layer.hpp"

__aicore__ __forceinline__ void VerifyLayer::moe_cube() {
    // Stage 5: W13 and W2
    int32_t tp8_U = 0;
    uint16_t tp8_eids[Cfg::max_active];
    if (run.my_shared_tiles > 0u) {
        run_shared_ws13_w8_aic_bs4(run.bid, M, run.shared_inter, Ca::nz_weights, run.local_base, ws13_q, ws13_sf, dense_l2,
                                   run.my_shared_tiles, run.eff_sh_b0);
    }
    if (run.has_shared && run.bid < 32u) {
        preload_shared_ws2_b_aic(run.bid, Ca::nz_weights, ws2_q, ws2_sf, dense_l2, run.shared_inter);
    }
    wait_intra_block(PIPE_S, 0, 11);
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID6);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID6);
    routed_w13(tp8_U, tp8_eids);

    tp8_bs4_run_moe_w2_aic(run.bid, M, tp8_U, static_cast<uint32_t>(run.my_rank & 7), tp8_eids, run.moe_mid_q,
                           run.moe_mid_sf, w2_q, w2_sf, routed_l2);
    if (run.has_shared) {
        preload_shared_ws2_a_aic_bs4(run.bid, M, run.local_base, run.shared_inter);
        run_shared_ws2_w8_aic_bs4(run.bid, M, (tp8_U > 0) ? 1u : 0u, Ca::nz_weights, run.local_base, ws2_q, ws2_sf, dense_l2,
                                  run.shared_inter);
    }
}

__aicore__ __forceinline__ void VerifyLayer::moe_vector() {
    {
        activate_experts();

        attention_sinkhorn();

        publish_w2();
    }
    asc_sync_inter_arrive(PIPE_MTE3, 8);
    asc_sync_inter_wait(PIPE_S, 8);
}

__aicore__ __forceinline__ void VerifyLayer::routed_w13(int32_t &tp8_U, uint16_t *tp8_eids) {
    {
        constexpr uint32_t BM = Cfg::bm, BN = 128, BK = 1024;
        constexpr uint32_t MM = Cfg::bm, MN = 128, MK = 512;
        constexpr uint32_t kL1S = 5, kL0S = 2, kL1SFS = 2, kSFPairs = 80;
        constexpr uint32_t kL1Ev = 0, kSFEv = 5;
        constexpr l1_ptr<float4_e2m1x2_t, Major::K> l1a(BM, BK, L1Map::w13_a.offset);
        constexpr l1_ptr<float4_e2m1x2_t, Major::K> l1b(BN, BK, l1a.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(kL1SFS) <= L1Map::shared_b.offset);
        constexpr l0a_ptr<float4_e2m1x2_t> l0a(MM, BK);
        constexpr l0b_ptr<float4_e2m1x2_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_w13(MM, MN, Scratch::W13::tile.offset);

        const gm_ptr<float4_e2m1x2_t, Major::K> gm_a(dsv41::kHiddenSize / 2u, reinterpret_cast<uintptr_t>(run.x_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, reinterpret_cast<uintptr_t>(run.x_sf));
        set_flags<PIPE_MTE1, PIPE_MTE2, kL1S, kL1Ev>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kL1SFS, kSFEv>();
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();

        uint32_t l1_sf_ev = 0, l0_s = 0;

        // Stage the activation panels while the vector cores finish routing.
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
        }

        // Routed W13, with unchanged GM weight layout.
        wait_intra_block(PIPE_S, 0, 2); // Dedicated scalar route token, independent of MTE2 flag 14.
        const uint32_t tp8_lr = static_cast<uint32_t>(run.my_rank & 7);
        const uint32_t tp8_side = tp8_lr & 1u;
        const uint32_t tp8_n0 = tp8_bs4_n0_for_rank(tp8_lr);
        {
            // Unpack ascending expert IDs from 6-word 384-bit bitmask (48 B instead of 176 B)
            auto *mb64 = reinterpret_cast<__gm__ uint64_t *>(run.local_base + Arena::route.offset +
                                                             static_cast<uint64_t>(run.bid) * Arena::route_stride);
            const uint64_t sa[6] = {
                asc_load_dev(mb64 + 0), asc_load_dev(mb64 + 1), asc_load_dev(mb64 + 2),
                asc_load_dev(mb64 + 3), asc_load_dev(mb64 + 4), asc_load_dev(mb64 + 5),
            };
            int32_t cnt = 0;
#pragma unroll
            for (uint32_t w = 0u; w < 6u; ++w) {
                uint64_t bm = sa[w];
                while (bm != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bm));
                    bm &= (bm - 1ull);
                    tp8_eids[cnt++] = static_cast<uint16_t>((w << 6u) + b);
                }
            }
            tp8_U = cnt;
        }
        uint32_t tp8_Ttot = 0u;
        for (int32_t si = 0; si < tp8_U; ++si) {
            tp8_Ttot += (tp8_eids[si] & 1u) ? (9u - tp8_n0) : tp8_n0;
        }
        const uint32_t tp8_waves = (tp8_Ttot > run.bid) ? ((tp8_Ttot - 1u - run.bid) / Cfg::cores + 1u) : 0u;
        bool w13_preloaded = false;
        uint32_t s_cur = 0u, T_cur = 0u;
        uint32_t ns_cur = (tp8_U > 0) ? ((tp8_eids[0] & 1u) ? (9u - tp8_n0) : tp8_n0) : 0u;
        for (uint32_t wave = 0; wave < tp8_waves; ++wave) {
            const uint32_t t = wave * Cfg::cores + run.bid;
            while (T_cur + ns_cur <= t) {
                T_cur += ns_cur;
                ++s_cur;
                ns_cur = (tp8_eids[s_cur] & 1u) ? (9u - tp8_n0) : tp8_n0;
            }
            const uint32_t s = s_cur;
            const uint32_t j = t - T_cur;
            const uint32_t n_s = ns_cur;
            const uint32_t d_off = (tp8_side && n_s == 4u) ? 1u : 0u;
            const uint64_t stored_tile = 5ull * static_cast<uint64_t>(tp8_eids[s]) + d_off + j;
            const uint32_t job_iter = run.my_shared_tiles + wave;
            const uint32_t aiv_id = job_iter & 1u;
            const uint32_t epi_stage = (job_iter >> 1u) & 1u;
            __gm__ uint8_t *tile_b_ptr = w13_q + stored_tile * 327680ull;
            __gm__ uint8_t *tile_sf_ptr = reinterpret_cast<__gm__ uint8_t *>(w13_sf) + stored_tile * 20480ull;
            if (!w13_preloaded) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + l1_sf_ev));
                res_nz_copy(l1_sfb[l1_sf_ev].ptr<uint8_t>(), tile_sf_ptr, 1u, 20480u, 20480u, routed_l2);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + l1_sf_ev));
                for (uint32_t kb = 0; kb < 5u; ++kb) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
                    res_nz_copy(l1b[kb].ptr<uint8_t>(), tile_b_ptr + kb * 65536ull, 1u, 65536u, 65536u, routed_l2);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
                }
            }
            const bool w13_pipe_next = (wave + 1u < tp8_waves);
            __gm__ uint8_t *next_b_ptr = nullptr;
            __gm__ uint8_t *next_sf_ptr = nullptr;
            if (w13_pipe_next) {
                const uint32_t nt = (wave + 1u) * Cfg::cores + run.bid;
                uint32_t ns = s_cur, nT = T_cur, nn_s = ns_cur;
                while (nT + nn_s <= nt) {
                    nT += nn_s;
                    ++ns;
                    nn_s = (tp8_eids[ns] & 1u) ? (9u - tp8_n0) : tp8_n0;
                }
                const uint32_t nj = nt - nT;
                const uint32_t nd_off = (tp8_side && nn_s == 4u) ? 1u : 0u;
                const uint64_t next_tile = 5ull * static_cast<uint64_t>(tp8_eids[ns]) + nd_off + nj;
                next_b_ptr = w13_q + next_tile * 327680ull;
                next_sf_ptr = reinterpret_cast<__gm__ uint8_t *>(w13_sf) + next_tile * 20480ull;
            }
            wait_intra_block(PIPE_FIX, aiv_id, epi_stage);
            auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
            for (uint32_t kb = 0; kb < 5u; ++kb) {
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
                if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + l1_sf_ev));
                for (uint32_t km = 0; km < BK; km += MK) {
                    const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 4u && km + MK >= BK);
                    const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                    auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, l1a[kb], 0, km);
                    copy_l1_to_l0b(b_t, l1b[kb], 0, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
                    copy_l1_to_l0b_mx(b_t, l1_sfb[l1_sf_ev], 0, sf_y, MK);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
                if (w13_pipe_next) {
                    if (kb == 0u) {
                        const uint32_t nsf = l1_sf_ev ^ 1u;
                        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + nsf));
                        res_nz_copy(l1_sfb[nsf].ptr<uint8_t>(), next_sf_ptr, 1u, 20480u, 20480u, routed_l2);
                        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + nsf));
                    }
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
                    res_nz_copy(l1b[kb].ptr<uint8_t>(), next_b_ptr + kb * 65536ull, 1u, 65536u, 65536u, routed_l2);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
                }
            }
            w13_preloaded = w13_pipe_next;
            copy_l0c_to_ub(ub_w13[epi_stage], l0c_tile, static_cast<uint32_t>(M), MN,
                           asc_dual_dst_mode::DUAL_DST_DISABLE, aiv_id);
            set_intra_block(PIPE_FIX, aiv_id, epi_stage);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + l1_sf_ev));
            l1_sf_ev ^= 1u;
        }
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1S, kL1Ev>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1SFS, kSFEv>();
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_FIX);
    }
}

__aicore__ __forceinline__ void VerifyLayer::activate_experts() {
    __ubuf__ float *ub_w13_base = reinterpret_cast<__ubuf__ float *>(Scratch::W13::tile.offset);
    __ubuf__ uint8_t *ub_q_base = reinterpret_cast<__ubuf__ uint8_t *>(Scratch::W13::quant.offset);
    __ubuf__ int16_t *ub_sf_base = reinterpret_cast<__ubuf__ int16_t *>(Scratch::W13::scales.offset);
    __ubuf__ float *ub_w_all = reinterpret_cast<__ubuf__ float *>(Scratch::W13::common.offset);

    {
        // ub_w_all already populated locally in Stage 4.
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID7);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID7);
    }
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID3);

    const uint32_t tp8_lr = static_cast<uint32_t>(run.my_rank & 7);
    const uint32_t tp8_n0 = tp8_bs4_n0_for_rank(tp8_lr);
    auto *aiv_ids = reinterpret_cast<__ubuf__ uint16_t *>(Ub::experts.offset);
    uint32_t tp8_Ttot = 0u;
    for (int32_t si = 0; si < active_experts; ++si) {
        tp8_Ttot += (aiv_ids[si] & 1u) ? (9u - tp8_n0) : tp8_n0;
    }
    const uint32_t tp8_waves = (tp8_Ttot > run.bid) ? ((tp8_Ttot - 1u - run.bid) / Cfg::cores + 1u) : 0u;
    const uint32_t tp8_total_jobs = run.my_shared_tiles + tp8_waves;
    uint32_t aiv_s_cur = 0u, aiv_T_cur = 0u;
    uint32_t aiv_ns_cur = (active_experts > 0) ? ((aiv_ids[0] & 1u) ? (9u - tp8_n0) : tp8_n0) : 0u;
    for (uint32_t job_iter = 0; job_iter < tp8_total_jobs; ++job_iter) {
        if ((job_iter & 1u) != sub) continue;
        const uint32_t epi_stage = (job_iter >> 1u) & 1u;
        const bool is_shared = (job_iter < run.my_shared_tiles);
        __ubuf__ uint8_t *ub_q = ub_q_base + epi_stage * 4096u;
        __ubuf__ int16_t *ub_sf_pack = ub_sf_base + epi_stage * 128u;
        uint32_t wave = 0u, t = 0u, T_s = 0u, j = 0u, n_s = 0u;
        __ubuf__ float *ub_w_cur = reinterpret_cast<__ubuf__ float *>(Scratch::W13::current.offset);
        if (!is_shared) {
            wave = job_iter - run.my_shared_tiles;
            t = wave * Cfg::cores + run.bid;
            while (aiv_T_cur + aiv_ns_cur <= t) {
                aiv_T_cur += aiv_ns_cur;
                ++aiv_s_cur;
                aiv_ns_cur = (aiv_ids[aiv_s_cur] & 1u) ? (9u - tp8_n0) : tp8_n0;
            }
            T_s = aiv_T_cur;
            j = t - T_s;
            n_s = aiv_ns_cur;
            // Overlap SIMD per-eid weight extraction on PIPE_V while AIC W13 Cube GEMM runs.
            asc_vf_call<vf_bs4_extract_w>(reinterpret_cast<__ubuf__ int32_t *>(Ub::route_ids.offset),
                                          reinterpret_cast<__ubuf__ float *>(Ub::route_probs.offset), ub_w_cur,
                                          static_cast<int32_t>(aiv_ids[aiv_s_cur]));
        }
        wait_intra_block(PIPE_V, sub, epi_stage);
        asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(EVENT_ID2 + epi_stage));
        if (is_shared) {
            asc_vf_call<vf_swiglu_quant_fp8_mx64_bs4>(ub_w13_base + epi_stage * (Cfg::bm * 128u), ub_w_all, ub_q,
                                                      ub_sf_pack, M);
            set_intra_block(PIPE_V, sub, epi_stage);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + epi_stage));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + epi_stage));
            const uint32_t tile_j = (run.bid - run.eff_sh_b0) + job_iter * 4u;
            const uint64_t q8_row_bytes = static_cast<uint64_t>(run.shared_inter);
            __gm__ uint8_t *dst_q8 = reinterpret_cast<__gm__ uint8_t *>(run.local_base + Arena::shared_q.offset);
            __gm__ int16_t *dst_sf8 = reinterpret_cast<__gm__ int16_t *>(run.local_base + Arena::shared_sf.offset);
            const uint16_t n_even = static_cast<uint16_t>((M + 1) >> 1);
            const uint16_t n_odd = static_cast<uint16_t>(M >> 1);
            asc_copy_ub2gm_align(dst_q8 + tile_j * 64u, ub_q, n_even, 64u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 static_cast<uint32_t>(2u * q8_row_bytes), 256u);
            if (n_odd > 0u) {
                asc_copy_ub2gm_align(dst_q8 + q8_row_bytes + tile_j * 64u, ub_q + 64u, n_odd, 64u,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     static_cast<uint32_t>(2u * q8_row_bytes), 256u);
            }
            asc_copy_ub2gm_align(dst_sf8 + static_cast<uint64_t>(tile_j) * kResMidSfStr, ub_sf_pack, Cfg::bm * 2u);
        } else {
            asc_vf_call<vf_res_swiglu_quant_fp4_mx64>(ub_w13_base + epi_stage * (Cfg::bm * 128u), ub_w_cur, ub_q,
                                                      ub_sf_pack, M);
            set_intra_block(PIPE_V, sub, epi_stage);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + epi_stage));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + epi_stage));
            const uint64_t q_row_bytes = static_cast<uint64_t>(n_s) * 32ull;
            const uint64_t q_base = static_cast<uint64_t>(M) * static_cast<uint64_t>(T_s) * 32ull;
            const uint16_t n_even = static_cast<uint16_t>((M + 1) >> 1);
            const uint16_t n_odd = static_cast<uint16_t>(M >> 1);
            asc_copy_ub2gm_align(run.moe_mid_q + q_base + static_cast<uint64_t>(j) * 32ull, ub_q, n_even, 32u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * q_row_bytes),
                                 256u);
            if (n_odd > 0u) {
                asc_copy_ub2gm_align(run.moe_mid_q + q_base + q_row_bytes + static_cast<uint64_t>(j) * 32ull,
                                     ub_q + 32u, n_odd, 32u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     static_cast<uint32_t>(2u * q_row_bytes), 256u);
            }
            asc_copy_ub2gm_align(run.moe_mid_sf + static_cast<uint64_t>(t) * kResMidSfStr, ub_sf_pack, Cfg::bm * 2u);
        }
        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(EVENT_ID2 + epi_stage));
    }
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID2);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID3);
    asc_sync_inter_arrive(PIPE_MTE3, 7);
    asc_sync_inter_wait(PIPE_S, 7);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 14); // Wake MoE W2 AICs.
}

__aicore__ __forceinline__ void VerifyLayer::attention_sinkhorn() {
    if (run.bid < 3u) {
        for (int32_t row = static_cast<int32_t>(run.bid * 2u + sub); row < M; row += 6) {
            res_run_sinkhorn_aiv<Scratch::Sinkhorn::alternate>(row, M, 20, run.scratch_fn_a, run.scratch_sq_a,
                                                               attn_hc_scale, attn_hc_base, run.coeff_b);
            if (row + 6 < M) pipe_barrier(PIPE_ALL);
        }
    }
}

__aicore__ __forceinline__ void VerifyLayer::publish_w2() {
    if (run.bid < 32u) {
        __ubuf__ float *ub_w2_base = reinterpret_cast<__ubuf__ float *>(Scratch::W2::tile.offset);
        __ubuf__ float *ub_acc = reinterpret_cast<__ubuf__ float *>(Scratch::W2::accumulator.offset);
        __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::W2::bf16.offset);
        const int32_t total_exps = (active_experts > 0 ? 1 : 0) + run.has_shared;
        if (total_exps == 2) {
            wait_intra_block(PIPE_V, sub, 4u);
            wait_intra_block(PIPE_V, sub, 5u);
            asc_vf_call<vf_res_acc2_6x80>(ub_w2_base, ub_w2_base + (Cfg::bm * 80u), M, ub_bf);
            set_intra_block(PIPE_V, sub, 4u);
            set_intra_block(PIPE_V, sub, 5u);
        } else
            for (int32_t e = 0; e < total_exps; ++e) {
                const uint32_t w2_stage = static_cast<uint32_t>(e) & 1u;
                wait_intra_block(PIPE_V, sub, 4u + w2_stage);
                auto *tile = ub_w2_base + w2_stage * (Cfg::bm * 80u);
                if (e + 1 == total_exps) {
                    asc_vf_call<vf_res_acc_6x80<true>>(tile, ub_acc, M, (e == 0) ? 1 : 0, ub_bf);
                } else {
                    asc_vf_call<vf_res_acc_6x80<false>>(tile, ub_acc, M, (e == 0) ? 1 : 0, ub_bf);
                }
                set_intra_block(PIPE_V, sub, 4u + w2_stage);
            }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
        // Stripe-contiguous moe_slot [40, M, 128] BF16: split 80-col writer at 128-col stripe boundary (all 32B
        // aligned)
        const uint32_t out_n0 = run.bid * 160u + sub * 80u;
        const uint32_t s0 = out_n0 >> 7u;
        const uint32_t off0 = out_n0 & 127u;
        const uint32_t len0 = (off0 + 80u <= 128u) ? 80u : (128u - off0);
        const uint32_t len1 = 80u - len0;
        asc_copy_ub2gm_align(moe_slot_ptr + static_cast<uint64_t>(s0) * static_cast<uint64_t>(M) * 128u + off0, ub_bf,
                             static_cast<uint16_t>(M), len0 * 2u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 256u,
                             256u);
        if (len1 > 0u) {
            asc_copy_ub2gm_align(moe_slot_ptr + static_cast<uint64_t>(s0 + 1u) * static_cast<uint64_t>(M) * 128u,
                                 ub_bf + len0, static_cast<uint16_t>(M), len1 * 2u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 256u, 256u);
        }
    }
}
