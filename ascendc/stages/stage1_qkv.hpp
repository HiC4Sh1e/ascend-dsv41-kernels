#pragma once

#include "verify_layer.hpp"

__aicore__ __forceinline__ void VerifyLayer::qkv_cube() {
    asc_set_mmad_direction_n();
    project_qkv();

    // QKV_a drained L0 on 16..27. The remaining blocks can start
    // immediately. Keep the high L1 bank independent of Q_b/idx.
    if (li > 0 && run.bid >= kStripeBegin) {
        res_run_hc_fn_aic(Ca::nz_bf16, ub2l1_hc, run.bid, 30u, false, run.prev_ffn_fn_pack, run.r_packed,
                          run.scratch_fn_b, M, dense_l2);
        pipe_barrier(PIPE_FIX);
    }
    // Q_b on run.bid 0..31 (32 x N128 = 4096, prefetched before the mid_q join)
    project_query();
}

__aicore__ __forceinline__ void VerifyLayer::qkv_vector() {
    sub = asc_get_sub_block_id();

    // One-time initialization of UB-free credits & UB-resident residual load on li == 0.
    if (li == 0) {
        set_intra_block(PIPE_V, sub, 0);
        set_intra_block(PIPE_V, sub, 1);
        set_intra_block(PIPE_V, sub, 4);
        set_intra_block(PIPE_V, sub, 5);
        if (sub == 0u) set_intra_block(PIPE_V, 0, 6);
        // engram_backend::gather completed per-req in run.phase prologue
        if (run.phase == 0 && run.bid >= kStripeBegin) {
            const uint32_t col0 = (run.bid - kStripeBegin) * 256u + sub * 128u;
            __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
            asc_copy_gm2ub_align(ub_res_live, run.res_gm + col0, static_cast<uint16_t>(M * 4), 256u, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 10240u, 256u);
        }
    }

    {
        normalize_qkv();

        gather_and_rotate();
    }
    pipe_barrier(PIPE_MTE3);
    if (sub == 0u) {
        wait_intra_block(PIPE_MTE3, 0, 13);
    }
    asc_sync_inter_arrive(PIPE_MTE3, 11);
    asc_sync_inter_wait(PIPE_S, 11);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 14); // Wake MLA AICs.
}

__aicore__ __forceinline__ void VerifyLayer::project_qkv() {
    if (run.bid < 28u) {
        constexpr uint32_t BM = Cfg::bm, BN = 64, BK = 1024;
        using QkvAT = float8_e4m3_t;
        constexpr uint32_t MM = Cfg::bm, MN = 64, MK = 512;
        constexpr uint32_t kQkvAStride = dsv41::kHiddenSize;
        // BM=16 holds all five activation panels. BM=32 rotates two behind the four B panels.
        constexpr uint32_t kL1AS = Cfg::qkv_a_panels, kL0S = 2, kSFPairs = 80;
        constexpr uint32_t kAEv = 0, kSFEv = 5, kB4Ev = 6;
        constexpr uint32_t kQkvSfbOff = L1Map::sfb.offset;
        constexpr l1_ptr<QkvAT, Major::K> l1b(BN, BK, L1Map::qkv_b.offset);
        constexpr l1_ptr<QkvAT, Major::K> l1a(BM, BK, l1b.offset(4));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, kQkvSfbOff);
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1_sfb.offset(1));
        static_assert(l1a.offset(kL1AS) <= kQkvSfbOff && l1_sfa.offset(1) <= L1Map::hc_a.offset);
        constexpr l0a_ptr<QkvAT> l0a(MM, MK);
        constexpr l0b_ptr<QkvAT> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_qa(MM, MN, Scratch::Qa::tile.offset);

        const gm_ptr<QkvAT, Major::K> gm_a(kQkvAStride, reinterpret_cast<uintptr_t>(run.x_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, reinterpret_cast<uintptr_t>(run.x_sf));
        const gm_ptr<QkvAT, Major::K> gm_b(kQkvAStride, reinterpret_cast<uintptr_t>(wqkva_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(kResQkvN, reinterpret_cast<uintptr_t>(wqkva_sf));
        const uint32_t n0 = run.bid * BN;
        const bool need_load_w = (li == 0);

        set_flags<PIPE_MTE1, PIPE_MTE2, kL1AS, kAEv>();
        set_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        if (need_load_w) res_load_sf_b(Ca::nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
        if (need_load_w) {
            for (uint32_t kb = 0; kb < 4u; ++kb) res_load_w_b(Ca::nz_weights, l1b[kb], gm_b, n0, kb * BK, BN, BK, dense_l2);
        }
        for (uint32_t kb = 0; kb < kL1AS; ++kb) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kAEv + kb));
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kAEv + kb));
        }
        wait_intra_block(PIPE_FIX, 0, 0);
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        uint32_t l0_s = 0;
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            const uint32_t bs = (kb < 4u) ? kb : 0u;
            const uint32_t as = kb % kL1AS;
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kAEv + as));
            if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
            if (kb == 4u && need_load_w) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kB4Ev));
            for (uint32_t km = 0; km < BK; km += MK) {
                const bool is_first = (kb == 0u && km == 0u);
                const bool is_last = (kb == 4u && km + MK >= BK);
                const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                auto l0a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                auto l0b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                copy_l1_to_l0a(l0a_t, l1a[as], 0, km);
                copy_l1_to_l0a_mx(l0a_t, l1_sfa[0], 0, sf_y, MK);
                if (need_load_w || kb > 0u) {
                    copy_l1_to_l0b(l0b_t, l1b[bs], 0, km);
                    copy_l1_to_l0b_mx(l0b_t, l1_sfb[0], 0, sf_y, MK);
                }
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                if (need_load_w && kb == 0u && km + MK >= BK) {
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kB4Ev));
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kB4Ev));
                    res_load_w_b(Ca::nz_weights, l1b[0], gm_b, n0, 4u * BK, BN, BK, dense_l2);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kB4Ev));
                }
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, l0a_t, l0b_t, static_cast<uint32_t>(M), MN, MK,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
            }
            if (kb >= 1u && kb <= 3u) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                const uint32_t k = (kb - 1u) * 512u;
                const uint32_t qb_lt =
                    (run.bid < 8u) ? (4u * run.bid + 3u) : (4u * ((run.bid - 8u) / 3u) + ((run.bid - 8u) % 3u));
                const gm_ptr<float8_e4m3_t, Major::K> b(kResQRank, reinterpret_cast<uintptr_t>(wqb_q));
                const l1_ptr<float8_e4m3_t, Major::K> part(128, 1280, qb_b.addr + k * 128u);
                res_load_w_b(true, part, b, qb_lt * 128u, k, 128u, kb == 3u ? 256u : 512u, dense_l2);
                if (kb == 3u) {
                    const gm_ptr<int16_t, Major::MN> sf(kResAttnDim, reinterpret_cast<uintptr_t>(wqb_sf));
                    res_load_sf_b(true, qb_sf[0], sf, qb_lt * 128u, 0, 128u, 20u, 1u, dense_l2);
                }
            }
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kAEv + as));
            if (kb + kL1AS < 5u) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kAEv + as));
                copy_gm_to_l1(l1a[as], gm_a.index(0, (kb + kL1AS) * BK), static_cast<uint32_t>(M), BK);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kAEv + as));
            }
        }
        copy_l0c_to_ub(ub_qa, l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
        set_intra_block(PIPE_FIX, 0, 0);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1AS, kAEv>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_FIX);
    }
}

__aicore__ __forceinline__ void VerifyLayer::project_query() {
    {
        if (run.bid < 32u) {
            constexpr uint32_t BM = Cfg::bm, BN = 128, BK = 1280;
            using QbT = float8_e4m3_t;
            constexpr uint32_t MM = Cfg::bm, MN = 128, MK = 256;
            constexpr uint32_t kQbKStride = kResQRank;
            constexpr uint32_t kL0S = 2, kSFPairs = 20;
            constexpr l1_ptr<QbT, Major::K> l1a(BM, BK, L1Map::qb_a.offset);
            constexpr auto l1b = qb_b;
            constexpr auto l1_sfb = qb_sf;
            constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1a.offset(1));
            constexpr l0a_ptr<QbT> l0a(MM, MK);
            constexpr l0b_ptr<QbT> l0b(MN, MK);
            constexpr l0c_ptr<float> l0c(MM, MN);
            constexpr ub_ptr<float> ub_qb(MM, MN, Scratch::Qb::tile.offset);

            const uint32_t qb_lt =
                (run.bid < 8u) ? (4u * run.bid + 3u) : (4u * ((run.bid - 8u) / 3u) + ((run.bid - 8u) % 3u));
            const uint32_t n0 = qb_lt * BN;
            const gm_ptr<QbT, Major::K> gm_a(kQbKStride, reinterpret_cast<uintptr_t>(run.qkv_mid_q));
            const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, reinterpret_cast<uintptr_t>(run.qkv_mid_sf));
            const gm_ptr<QbT, Major::K> gm_b(kQbKStride, reinterpret_cast<uintptr_t>(wqb_q));
            const gm_ptr<int16_t, Major::MN> gm_sfb(kResAttnDim, reinterpret_cast<uintptr_t>(wqb_sf));

            static_assert(l1_sfa.offset(1) <= qb_b.addr);
            if (li == 0 && run.bid >= 28u) {
                res_load_w_b(Ca::nz_weights, l1b[0], gm_b, n0, 0, BN, BK, dense_l2);
                res_load_sf_b(Ca::nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            {
                auto b0_pre = l0b[0].as_mad_aligned(MN, MK);
                auto b1_pre = l0b[1].as_mad_aligned(MN, MK);
                copy_l1_to_l0b(b0_pre, l1b[0], 0, 0);
                copy_l1_to_l0b_mx(b0_pre, l1_sfb[0], 0, 0, MK);
                copy_l1_to_l0b(b1_pre, l1b[0], 0, MK);
                copy_l1_to_l0b_mx(b1_pre, l1_sfb[0], 0, static_cast<uint16_t>(MK / MX_SF_DIVISOR), MK);
            }
            wait_intra_block(PIPE_MTE2, 0, 14);
            copy_gm_to_l1(l1a[0], gm_a.index(0, 0), static_cast<uint32_t>(M), BK);
            copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

            if (prefetch_ca) {
                const uint32_t lookahead_req = static_cast<uint32_t>(prefetch_token) / 6u;
                const __gm__ bfloat16_t *lookahead_kv_p =
                    req_linear(lookahead_req)
                        ? (bs4_req_ca_kv_ptr(run.bs4_req_desc, li_kv_ca_src, lookahead_req, run.base_layer + li) +
                           (prefetch_split - 1) * 128 * kResHeadDim)
                        : (kv_ca_packed + (prefetch_token * 512 + (prefetch_split - 1) * 128) * kResHeadDim);
                const l1_ptr<bfloat16_t, Major::K> lookahead_l1_kv(128, 512, kv_hi);
                const gm_ptr<bfloat16_t, Major::K> lookahead_gm_kv(kResHeadDim,
                                                                   reinterpret_cast<uintptr_t>(lookahead_kv_p));
                copy_gm_to_l1(lookahead_l1_kv[0], lookahead_gm_kv.index(0, 0), 128u, kResHeadDim, kv_l2);
            }
            const bool is_rope_tile = ((qb_lt & 3u) == 3u);
            if (is_rope_tile) wait_intra_block(PIPE_FIX, 1, 4);
            auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
            set_flags<PIPE_M, PIPE_MTE1, kL0S>();
            uint32_t l0_s = 0;
            for (uint32_t km = 0; km < BK; km += MK) {
                const bool is_first = (km == 0u);
                const bool is_last = (km + MK >= BK);
                const uint32_t emk = (km + MK <= BK) ? MK : (BK - km);
                const uint16_t sf_y = static_cast<uint16_t>(km / MX_SF_DIVISOR);
                auto l0a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), emk);
                auto l0b_t = l0b[l0_s].as_mad_aligned(MN, emk);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                copy_l1_to_l0a(l0a_t, l1a[0], 0, km);
                copy_l1_to_l0a_mx(l0a_t, l1_sfa[0], 0, sf_y, emk);
                if (km >= 2u * MK) {
                    copy_l1_to_l0b(l0b_t, l1b[0], 0, km);
                    copy_l1_to_l0b_mx(l0b_t, l1_sfb[0], 0, sf_y, emk);
                }
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, l0a_t, l0b_t, static_cast<uint32_t>(M), MN, emk,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
            }
            if (is_rope_tile) {
                copy_l0c_to_ub(ub_qb, l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                set_intra_block(PIPE_FIX, 1, 4);
            } else {
                // Direct FixPipe FP32 -> BF16 store to run.q_out (skips AIV completely for 24/32 non-RoPE tiles)
                copy_l0c_to_gm(run.q_out + qb_lt * 128u, l0c_tile, static_cast<uint32_t>(M), MN, kResAttnDim);
            }
            wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            pipe_barrier(PIPE_FIX);
        } else {
            wait_intra_block(PIPE_MTE2, 0, 14);
        }
        // Ensure all 24 direct FixPipe run.q_out stores (+ idx_iq_out) are globally visible.
        pipe_barrier(PIPE_FIX);
        set_intra_block(PIPE_FIX, 0, 13);
    }
}

__aicore__ __forceinline__ void VerifyLayer::normalize_qkv() {
    if (run.bid < 28u && sub == 0u) {
        __ubuf__ float *ub_qa = reinterpret_cast<__ubuf__ float *>(Scratch::Qa::tile.offset);
        __ubuf__ float *ub_sq = reinterpret_cast<__ubuf__ float *>(Scratch::Qa::squares.offset);
        __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Scratch::Qa::partials.offset);
        __ubuf__ float *ub_inv = reinterpret_cast<__ubuf__ float *>(Scratch::Qa::inverse.offset);
        __ubuf__ bfloat16_t *ub_w = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Qa::norm.offset);
        __ubuf__ uint8_t *ub_q = reinterpret_cast<__ubuf__ uint8_t *>(Scratch::Qa::quant.offset);
        __ubuf__ int16_t *ub_sf = reinterpret_cast<__ubuf__ int16_t *>(Scratch::Qa::scales.offset);
        __ubuf__ float *ub_cos = reinterpret_cast<__ubuf__ float *>(Scratch::Qa::cosine.offset);
        __ubuf__ float *ub_sin = reinterpret_cast<__ubuf__ float *>(Scratch::Qa::sine.offset);
        __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Qa::bf16.offset);

        if (run.bid < 20u)
            asc_copy_gm2ub_align(ub_w, q_norm_w + run.bid * 64u, 128u);
        else {
            asc_copy_gm2ub_align(ub_w, kv_norm_w + (run.bid - 20u) * 64u, 128u);
            if (run.bid == 27u) {
                asc_copy_gm2ub_align(ub_cos, cos_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
                asc_copy_gm2ub_align(ub_sin, sin_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
            }
        }
        wait_intra_block(PIPE_V, 0, 0);
        asc_vf_call<vf_res_qkv_sq64>(ub_qa, ub_sq, M);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(run.qkv_sq + run.bid * 32u, ub_sq, 128u);
        {
            constexpr uint64_t kQkvSqRepSlot = Arena::qkv_sq.offset;
#pragma unroll
            for (uint64_t c = 0; c < 3ull; ++c) {
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ float *>(run.local_base + kQkvSqRepSlot + c * Arena::small_replica) +
                        run.bid * 32u,
                    ub_sq, 128u);
            }
        }
        asc_sync_inter_arrive(PIPE_MTE3, 7);
        asc_sync_inter_wait(PIPE_S, 7);

        if (run.bid < 20u) {
            {
                constexpr uint64_t kQkvSqRepSlot = Arena::qkv_sq.offset;
                const uint32_t pl = run.bid & 3u;
                __gm__ float *qsq_src =
                    (pl == 0u)
                        ? run.qkv_sq
                        : reinterpret_cast<__gm__ float *>(run.local_base + kQkvSqRepSlot +
                                                           static_cast<uint64_t>(pl - 1u) * Arena::small_replica);
                asc_copy_gm2ub_align(ub_all_sq, qsq_src, 20u * 32u * sizeof(float));
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_vf_call<vf_res_rmsnorm_q_fp8_mx64>(ub_qa, ub_w, ub_all_sq, ub_q, ub_sf, M);
            set_intra_block(PIPE_V, 0, 0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            const uint16_t n_even = static_cast<uint16_t>((M + 1) >> 1);
            const uint16_t n_odd = static_cast<uint16_t>(M >> 1);
            asc_copy_ub2gm_align(run.qkv_mid_q + run.bid * 64u, ub_q, n_even, 64u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * kResQRank),
                                 256u);
            if (n_odd > 0u) {
                asc_copy_ub2gm_align(run.qkv_mid_q + kResQRank + run.bid * 64u, ub_q + 64u, n_odd, 64u,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     static_cast<uint32_t>(2u * kResQRank), 256u);
            }
            asc_copy_ub2gm_align(run.qkv_mid_sf + static_cast<uint64_t>(run.bid) * Cfg::bm, ub_sf, Cfg::bm * 2u);
        }
        asc_sync_inter_arrive(PIPE_MTE3, 8);
        asc_sync_inter_wait(PIPE_S, 8);
        set_intra_block(PIPE_S, 0, 14); // Wake Q_b AICs.

        // Overlapped KV RMSNorm + RoPE on run.bid 20..27 while Q_b AICs run.
        if (run.bid >= 20u) {
            {
                constexpr uint64_t kQkvSqRepSlot = Arena::qkv_sq.offset;
                const uint32_t pl = run.bid & 3u;
                __gm__ float *qsq_src =
                    (pl == 0u)
                        ? (run.qkv_sq + 20u * 32u)
                        : (reinterpret_cast<__gm__ float *>(run.local_base + kQkvSqRepSlot +
                                                            static_cast<uint64_t>(pl - 1u) * Arena::small_replica) +
                           20u * 32u);
                asc_copy_gm2ub_align(ub_all_sq, qsq_src, 8u * 32u * sizeof(float));
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_vf_call<vf_res_qkv_reduce_inv_rms>(ub_all_sq, ub_inv, 1e-6f, 8, 1.0f / 512.0f);
            asc_vf_call<vf_res_rmsnorm_kv_64>(ub_qa, ub_w, ub_inv, ub_cos, ub_sin, ub_bf, M, (run.bid == 27u) ? 1 : 0);
            set_intra_block(PIPE_V, 0, 0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            for (uint32_t req = 0u; req < Cfg::batch; ++req) {
                if (!run.req_valid(req)) continue;
                auto *dst_kv =
                    bs4_req_ring_ptr(run.bs4_req_desc, kv_swa, run.seq_ring_stride_b, req, run.base_layer + li) +
                    128u * 512u;
                asc_copy_ub2gm_align(dst_kv + (run.bid - 20u) * 64u, ub_bf + static_cast<int64_t>(req * 6u) * 128, 6u,
                                     128u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 1024u, 256u);
            }
        }
    } else {
        asc_sync_inter_arrive(PIPE_MTE3, 7);
        asc_sync_inter_wait(PIPE_S, 7);
        asc_sync_inter_arrive(PIPE_MTE3, 8);
        asc_sync_inter_wait(PIPE_S, 8);
        if (sub == 0u) {
            set_intra_block(PIPE_S, 0, 14);
        }
    }
}

__aicore__ __forceinline__ void VerifyLayer::gather_and_rotate() {
    // 28 sub-0 lanes excluding KV norm and all 28 non-RoPE sub-1 lanes.
    if (!linear_attention && li_gather_ca && li_ca_mode != 2 && (!Ca::prev_s6_gather || li == 0)) {
        const uint32_t workers = 64u;
        const uint32_t worker = run.bid * 2u + sub;
        if (worker < workers) {
            for (uint32_t req = 0u; req < Cfg::batch; ++req) {
                if (!run.req_valid(req) || req_linear(req)) continue;
                res_gather_ca(bs4_req_ca_idx_ptr(run.bs4_req_desc, li_ca_idx, req, run.base_layer + li),
                              bs4_req_ca_kv_ptr(run.bs4_req_desc, li_kv_ca_src, req, run.base_layer + li),
                              kv_ca_packed + static_cast<uint64_t>(req) * 6u * 512u * 512u, worker, 6u * 8u, dense_l2);
            }
        }
    }

    // Q_b epilogue on ONLY the 8 RoPE tiles (run.bid & 3 == 3, sub == 1): 24/32 non-RoPE tiles went direct FixPipe
    // -> GM.
    if (run.bid < 8u && sub == 1u) {
        const uint32_t qb_lt = 4u * run.bid + 3u;
        __ubuf__ float *ub_qb = reinterpret_cast<__ubuf__ float *>(Scratch::Qb::tile.offset);
        __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Qb::bf16.offset);
        __ubuf__ float *ub_cos = reinterpret_cast<__ubuf__ float *>(Scratch::Qb::cosine.offset);
        __ubuf__ float *ub_sin = reinterpret_cast<__ubuf__ float *>(Scratch::Qb::sine.offset);
        asc_copy_gm2ub_align(ub_cos, cos_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
        asc_copy_gm2ub_align(ub_sin, sin_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID5);
        wait_intra_block(PIPE_V, 1, 4);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID5);
        asc_vf_call<vf_res_cvt_qb_rope_bf16>(ub_qb, ub_cos, ub_sin, ub_bf, M);
        set_intra_block(PIPE_V, 1, 4);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align(run.q_out + qb_lt * 128u, ub_bf, static_cast<uint16_t>(M), 256u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 8192u, 256u);
    }
}
