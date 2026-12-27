#pragma once

#include "verify_layer.hpp"

__aicore__ __forceinline__ void VerifyLayer::post_ca_cube() {
    if (li + 1 < run.n_layers && run.bid < 28u) {
        constexpr uint32_t BM = 16, BN = 64, BK = 1024, kL1S = 5, kSFPairs = 80;
        using QkvNextT = float8_e4m3_t;
        constexpr uint32_t kQkvNextStride = dsv41::kHiddenSize;
        constexpr l1_ptr<QkvNextT, Major::K> l1b_n(BN, BK, L1Map::qkv_b.offset);
        constexpr uint32_t kQkvNextSfbOff = L1Map::sfb.offset;
        constexpr l1_ptr<int16_t> l1_sfb_n(BN, kSFPairs, kQkvNextSfbOff);
        static_assert(l1b_n.offset(4) == L1Map::ffn_hc_b.offset && l1_sfb_n.offset(1) <= L1Map::hc_a.offset);
        const __gm__ dsv41::abi::LayerDesc &dn = run.descs[run.base_layer + li + 1];
        const gm_ptr<QkvNextT, Major::K> gm_bn(
            kQkvNextStride, static_cast<uintptr_t>(dn.words[static_cast<unsigned>(dsv41::abi::DescCol::WQKVA_Q)]));
        const gm_ptr<int16_t, Major::MN> gm_sfbn(
            kResQkvN, static_cast<uintptr_t>(dn.words[static_cast<unsigned>(dsv41::abi::DescCol::WQKVA_SF)]));
        const uint32_t n0 = run.bid * BN;
        res_load_sf_b(Ca::nz_weights, l1_sfb_n[0], gm_sfbn, n0, 0, BN, kSFPairs, 1u, dense_l2);
        if (Ca::nz_weights) {
            res_load_w_b(true, l1b_n[0], gm_bn, n0, 0, BN, 4u * BK, dense_l2);
        } else {
            for (uint32_t kb = 0; kb < 4u; ++kb) res_load_w_b(false, l1b_n[kb], gm_bn, n0, kb * BK, BN, BK, dense_l2);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        {
            constexpr l0b_ptr<QkvNextT> qkv_l0b(BN, 512u);
            auto b0 = qkv_l0b[0].as_mad_aligned(BN, 512u);
            auto b1 = qkv_l0b[1].as_mad_aligned(BN, 512u);
            copy_l1_to_l0b(b0, l1b_n[0], 0, 0u);
            copy_l1_to_l0b_mx(b0, l1_sfb_n[0], 0, 0u, 512u);
            copy_l1_to_l0b(b1, l1b_n[0], 0, 512u);
            copy_l1_to_l0b_mx(b1, l1_sfb_n[0], 0, static_cast<uint16_t>(512u / MX_SF_DIVISOR), 512u);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        res_load_w_b(Ca::nz_weights, l1b_n[0], gm_bn, n0, 4u * BK, BN, BK, dense_l2);
    }
    if (li + 1 < run.n_layers) {
        run.prev_ffn_fn_pack = ffn_fn_pack;
    } else {
        res_run_hc_fn_aic(Ca::nz_bf16, ub2l1_hc, run.bid, kSinkhornBegin, true, ffn_fn_pack, run.r_packed,
                          run.scratch_fn_b, M, dense_l2);
    }
    if (li + 1 < run.n_layers) {
        if (run.bid >= 28u && run.bid < 32u) {
            const __gm__ dsv41::abi::LayerDesc &dn = run.descs[run.base_layer + li + 1];
            const uint32_t qb_lt = 4u * ((run.bid - 8u) / 3u) + ((run.bid - 8u) % 3u);
            const gm_ptr<float8_e4m3_t, Major::K> b(
                kResQRank, static_cast<uintptr_t>(dn.words[static_cast<unsigned>(dsv41::abi::DescCol::WQB_Q)]));
            const gm_ptr<int16_t, Major::MN> sf(
                kResAttnDim, static_cast<uintptr_t>(dn.words[static_cast<unsigned>(dsv41::abi::DescCol::WQB_SF)]));
            res_load_w_b(true, qb_b[0], b, qb_lt * 128u, 0, 128u, 1280u, dense_l2);
            res_load_sf_b(true, qb_sf[0], sf, qb_lt * 128u, 0, 128u, 20u, 1u, dense_l2);
        }
        wait_intra_block(PIPE_MTE2, 0, 12); // run.x_q/run.x_sf ready for next layer QKV.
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

__aicore__ __forceinline__ void VerifyLayer::post_ca_vector() {
    publish_moe();

    constexpr uint32_t gather_blocks = 12u;
    // Spectators have no scratch_sq stores. Join bar 11 early on non-Engram lookahead layers
    // so 40 stripe AIVs start S6 RMSNorm+Quant without waiting for spectator kv_ca_packed gather.
    // Existing bar 6 still drains all MTE3 gather stores before li+1 begins.
    const bool early_sq =
        (run.bid < gather_blocks) && !(run.base_layer + li == 0 || run.base_layer + li == 13) && (!linear_attention) &&
        Ca::prev_s6_gather && (li + 1 < run.n_layers) &&
        ((run.descs[run.base_layer + li + 1].words[static_cast<unsigned>(dsv41::abi::DescCol::LAYER_FLAGS)] & 4ull) !=
         0ull) &&
        ((run.descs[run.base_layer + li + 1].words[static_cast<unsigned>(dsv41::abi::DescCol::LAYER_FLAGS)] & 3ull) !=
         2ull);
    if (early_sq) asc_sync_inter_arrive(PIPE_MTE3, 11);

    gather_next_ca();

    complete_post_ca(early_sq);

    if (li + 1 < run.n_layers) {
        run.prev_ffn_scale = ffn_hc_scale;
        run.prev_ffn_base = ffn_hc_base;
        asc_sync_inter_arrive(PIPE_MTE3, 6);
        asc_sync_inter_wait(PIPE_S, 6);
        if (sub == 0u) set_intra_block(PIPE_S, 0, 12);
    }
    flush_epochs();
}

__aicore__ __forceinline__ void VerifyLayer::publish_moe() {
    ++run.reg_local_epoch;
    if (run.bid < 8u && sub == 0u) {
        dsv41::memory::peer_pull::signal(run.peer_ptrs, run.my_rank, run.bid, kResLocalFlags, run.reg_local_epoch);
    }
    if (run.bid >= kStripeBegin) {
        const int32_t c = static_cast<int32_t>(run.bid - kStripeBegin);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        __ubuf__ float *ub_coeff = reinterpret_cast<__ubuf__ float *>(Ub::coeff.offset);
        __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
        // Preload packed run.coeff_b (just produced during W2) + next_norm_w DURING Intra8 barrier.
        asc_copy_gm2ub_align(ub_coeff, run.coeff_b, static_cast<uint32_t>(M * 32 * sizeof(float)));
        asc_copy_gm2ub_align(ub_nw, next_norm_w + col0, 256u);
        if constexpr (!Cfg::owner_reduce_scatter) {
            // W2 writers split at 80 columns. Bar 8 has joined the whole 128-column stripe.
            const int stripe = col0 / 128;
            const int own = ((run.my_rank & 7) + 40 - stripe) & 7;
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::peers.offset) +
                                     own * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)),
                                 moe_slot_ptr + stripe * M * 128, M * 256u);
        }
    }
    if constexpr (Cfg::owner_reduce_scatter) {
        Owner::publish(run.bid, sub, li, run.my_rank, run.peer_ptrs, run.local_base, moe_slot, run.reg_local_epoch,
                       run.reg_owner_epoch, dsv41::memory::OwnerStage::Moe);
    }
}

__aicore__ __forceinline__ void VerifyLayer::gather_next_ca() {
    // The current MLA has released the packed table. Drain both
    // MTE3 buffers before joining the existing bar 11 / bar 6.
    if (run.bid < 12u && Ca::prev_s6_gather && li + 1 < run.n_layers) {
        const __gm__ dsv41::abi::LayerDesc &dn = run.descs[run.base_layer + li + 1];
        const uint64_t flags = dn.words[static_cast<unsigned>(dsv41::abi::DescCol::LAYER_FLAGS)];
        if ((flags & 4ull) && (flags & 3ull) != 2ull) {
            const int32_t next_abs_l = run.base_layer + li + 1;
            for (uint32_t req = 0u; req < Cfg::batch; ++req) {
                if (!run.req_valid(req)) continue;
                if (run.linear_slots & (1u << req)) continue;
                res_gather_ca(bs4_req_ca_idx_ptr(run.bs4_req_desc,
                                                 reinterpret_cast<__gm__ int32_t *>(
                                                     dn.words[static_cast<unsigned>(dsv41::abi::DescCol::CA_IDX_PTR)]),
                                                 req, next_abs_l),
                              bs4_req_ca_kv_ptr(run.bs4_req_desc,
                                                reinterpret_cast<__gm__ bfloat16_t *>(
                                                    dn.words[static_cast<unsigned>(dsv41::abi::DescCol::KV_CA_SRC)]),
                                                req, next_abs_l),
                              reinterpret_cast<__gm__ bfloat16_t *>(
                                  dn.words[static_cast<unsigned>(dsv41::abi::DescCol::KV_CA_PACKED)]) +
                                  static_cast<uint64_t>(req) * 6u * 512u * 512u,
                              run.bid * 2u + sub, 128u, dense_l2);
            }
        }
    }
}

__aicore__ __forceinline__ void VerifyLayer::complete_post_ca(bool early_sq) {
    if (run.bid >= kStripeBegin) {
        const int32_t c = static_cast<int32_t>(run.bid - kStripeBegin);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        const int32_t wid40 = c * 2 + static_cast<int32_t>(sub);
        const uint64_t stripe_off_bytes = static_cast<uint64_t>(wid40) * static_cast<uint64_t>(M) * 256u;
        const int32_t node_base = run.my_rank & ~7;
        __ubuf__ bfloat16_t *ub_peers = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::peers.offset);
        __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
        __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::q8.offset);
        __ubuf__ float *ub_sq_out = reinterpret_cast<__ubuf__ float *>(Ub::sq.offset);
        __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset);
        __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf8.offset);

        {
            if constexpr (Cfg::owner_reduce_scatter) {
                Owner::gather(li, wid40, node_base, run.peer_ptrs, run.local_base, run.reg_owner_epoch,
                              dsv41::memory::OwnerStage::Moe);
            } else {
                dsv41::memory::peer_pull::pull_split44(ub_peers, run.peer_ptrs, run.local_base + kResLocalFlags,
                                                     run.my_rank, wid40, moe_slot + stripe_off_bytes,
                                                     run.reg_local_epoch, static_cast<uint32_t>(M) * 256u);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_vf_call<vf_res_sum4_part>(ub_peers, reinterpret_cast<__ubuf__ float *>(Ub::y.offset), M);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
                asc_vf_call<vf_res_mhc_128_post_inplace<ResidualInput::SplitPeers>>(
                    reinterpret_cast<__ubuf__ uint8_t *>(ub_peers), M);
            }
        }

        if (run.bs4_do_eng_gate && (run.base_layer + li == 0 || run.base_layer + li == 13)) {
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_copy_ub2gm_align(run.res_gm + col0, ub_res_live, static_cast<uint16_t>(M * 4), 256u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 10240u, 256u);
            pipe_barrier(PIPE_MTE3);
            asc_sync_inter_arrive(PIPE_MTE3, 11);
            asc_sync_inter_wait(PIPE_S, 11);
            asc_sync_inter_arrive(PIPE_MTE3, 12);
            asc_sync_inter_wait(PIPE_S, 12);
            res_live_eng_reload_recompute_aiv(run.res_gm, col0, M);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_copy_ub2gm_align(run.scratch_sq_b + static_cast<int64_t>(wid40) * 64, ub_sq_out, 256u);
        {
            constexpr uint64_t kSqRepS6 = Arena::sq_s6.offset;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS6 + 0ull * Arena::large_replica) +
                    static_cast<int64_t>(wid40) * 64,
                ub_sq_out, 256u);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS6 + 1ull * Arena::large_replica) +
                    static_cast<int64_t>(wid40) * 64,
                ub_sq_out, 256u);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS6 + 2ull * Arena::large_replica) +
                    static_cast<int64_t>(wid40) * 64,
                ub_sq_out, 256u);
        }

        // RMS-first publication: barrier 11 immediately after 64B run.scratch_sq_b, then overlap run.r_packed (MTE3)
        // with ub_all_sq (MTE2).
        asc_sync_inter_arrive(PIPE_MTE3, 11);
        asc_sync_inter_wait(PIPE_S, 11);

        {
            constexpr uint64_t kSqRepS6 = Arena::sq_s6.offset;
            const uint32_t pl = static_cast<uint32_t>(wid40) & 3u;
            __gm__ float *sq_src =
                (pl == 0u) ? run.scratch_sq_b
                           : reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS6 +
                                                              static_cast<uint64_t>(pl - 1u) * Arena::large_replica);
            asc_copy_gm2ub_align(ub_all_sq, sq_src, 40u * 64u * sizeof(float));
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        if (li + 1 < run.n_layers) res_publish_ffn(ub2l1_hc, run.bid, sub, M, run.r_packed);
        if (li + 1 == run.n_layers) res_publish_ffn(ub2l1_hc, run.bid, sub, M, run.r_packed);

        if (run.base_layer + li >= 36 && run.base_layer + li < 39) {
            const uint32_t layer = static_cast<uint32_t>(run.base_layer + li - 36);
            auto *taps = reinterpret_cast<__gm__ bfloat16_t *>(run.ext.taps);
            auto *mean = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::tap_mean.offset);
            asc_vf_call<rsi_tap_mean_128>(ub_res_live, mean, M);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
            asc_copy_ub2gm_align(taps + layer * 5120u + col0, mean, static_cast<uint16_t>(M), 256u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 30720u, 256u);
        }
        // On final Verify layer, flush UB-resident residual back to run.res_gm in parallel.
        if (li + 1 == run.n_layers && run.stop_layer == Cfg::layers) {
            asc_copy_ub2gm_align(run.res_gm + col0, ub_res_live, static_cast<uint16_t>(M * 4), 256u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 10240u, 256u);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
        if (li + 1 < run.n_layers || Ca::emit_final_fp8) {
            asc_vf_call<vf_res_rmsnorm_fp8_only_128>(M);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
            if (li + 1 == run.n_layers && run.stop_layer < Cfg::layers) {
                asc_copy_ub2gm_align(run.first_kv_ca + col0, reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::bf16.offset),
                                     static_cast<uint16_t>(M), 256u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     10240u, 256u);
            }
            asc_copy_ub2gm_align(run.x_q + col0, ub_y_q, static_cast<uint16_t>(M), 128u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 5120u, 128u);
        } else {
            asc_vf_call<vf_res_rmsnorm_fp4_only_128>(M);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_copy_ub2gm_align(run.x_q + (col0 >> 1), ub_y_q, static_cast<uint16_t>(M), 64u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 2560u, 64u);
        }
        asc_copy_ub2gm_align(run.x_sf + static_cast<int64_t>(wid40 * 2) * Cfg::bm, ub_sf_out, Cfg::bm * 4u);
    } else {
        if (run.bs4_do_eng_gate && (run.base_layer + li == 0 || run.base_layer + li == 13)) {
            asc_sync_inter_arrive(PIPE_MTE3, 11);
            asc_sync_inter_wait(PIPE_S, 11);
            if (run.bid < 12u) {
                const int32_t g_loc = static_cast<int32_t>(run.bid * 2u + sub);
                for (uint32_t req = 0u; req < Cfg::batch; ++req) {
                    if (!run.req_valid(req)) continue;
                    const auto *rtbl = bs4_req_ca_addr_ptr(run.bs4_req_desc, run.first_ca_idx, req);
                    if (!rtbl) continue;
                    const auto *gate = rtbl + 120 + (run.base_layer + li == 0 ? 0 : 2);
                    res_engram_gate_inplace_aiv(g_loc, reinterpret_cast<__gm__ bfloat16_t *>(gate[0]),
                                                run.res_gm + static_cast<int64_t>(req * 24u) * 5120,
                                                reinterpret_cast<__gm__ float *>(gate[1]));
                    pipe_barrier(PIPE_ALL);
                }
            }
            pipe_barrier(PIPE_MTE3);
            asc_sync_inter_arrive(PIPE_MTE3, 12);
            asc_sync_inter_wait(PIPE_S, 12);
        }
        if (!early_sq) asc_sync_inter_arrive(PIPE_MTE3, 11);
        asc_sync_inter_wait(PIPE_S, 11);
    }
}

__aicore__ __forceinline__ void VerifyLayer::flush_epochs() {
    if (li + 1 == run.n_layers) {
        // Flush hoisted Direct-UB epochs back to device memory ONCE at end of chunk.
        if (run.bid == 0u && sub == 0u) {
            asc_store_dev(reinterpret_cast<__gm__ int32_t *>(run.local_base + kResLocalEpoch), run.reg_local_epoch);
            asc_store_dev(reinterpret_cast<__gm__ int32_t *>(run.local_base + Arena::owner_epoch.offset),
                          run.reg_owner_epoch);
        }
        // Final layer of chunk: finish final FFN Sinkhorn -> run.coeff_a cleanly.
        if (run.bid >= kSinkhornBegin && run.bid < kSinkhornEnd) {
            wait_intra_block(PIPE_MTE2, sub, 13);
            for (int32_t row = static_cast<int32_t>((run.bid - kSinkhornBegin) * 2u + sub); row < M; row += 6) {
                res_run_sinkhorn_aiv(row, M, 20, run.scratch_fn_b, run.scratch_sq_b, ffn_hc_scale, ffn_hc_base,
                                     run.coeff_a);
                if (row + 6 < M) pipe_barrier(PIPE_ALL);
            }
        }
    }
}
