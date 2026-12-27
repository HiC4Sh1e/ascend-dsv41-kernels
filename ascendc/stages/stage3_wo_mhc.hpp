#pragma once

#include "verify_layer.hpp"

__aicore__ __forceinline__ void VerifyLayer::wo_mhc_cube() {
    static_assert((kStripeBegin == 12u || kStripeBegin == 8u) && kResWoMid == 1024u);
    const bool early_wo = (Cfg::bm == 16u) && run.bid >= 12u && run.bid < 16u && Ca::nz_weights;
    // Complementary split: run.bid 0..15 WO_a (prefetched during MLA merge), run.bid 16..35 WO_b (prefetched during
    // WO_a)
    project_wo_a(early_wo);

    project_wo_b(early_wo);

    if (run.my_shared_tiles > 0u) {
        preload_shared_ws13_b3_aic_bs4(run.bid, run.shared_inter, Ca::nz_weights, ws13_q, ws13_sf, dense_l2, run.eff_sh_b0);
    }
}

__aicore__ __forceinline__ void VerifyLayer::wo_mhc_vector() {
    quantize_wo();

    publish_wo();

    reduce_wo();

    asc_sync_inter_arrive(PIPE_MTE3, 10);
    asc_sync_inter_wait(PIPE_S, 10);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 10);

    if (run.bid >= kStripeBegin) {
        const uint32_t wid40 = (run.bid - kStripeBegin) * 2u + sub;
        const int32_t col0 = static_cast<int32_t>(wid40) * 128;
        __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::yq.offset);
        __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf.offset);
        asc_vf_call<vf_ep8_quant_fp4_only_128_bs4>(M);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align(run.x_q + (col0 >> 1), ub_y_q, static_cast<uint16_t>(M), 64u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 2560u, 64u);
        asc_copy_ub2gm_align(run.x_sf + static_cast<int64_t>(wid40 * 2) * Cfg::bm, ub_sf_out, Cfg::bm * 4u);
    }
}

__aicore__ __forceinline__ void VerifyLayer::project_wo_a(bool early_wo) {
    if (run.bid < 16u) {
        {
            constexpr uint32_t BM = Cfg::bm, BN = 64, BK = 1024;
            using WoaT = float8_e4m3_t;
            constexpr uint32_t MM = Cfg::bm, MN = 64, MK = 512;
            constexpr uint32_t kWoaKStride = kResAttnDim;
            constexpr uint32_t kL1S = 4u, kL0S = 2, kSFPairs = 64;
            constexpr uint32_t kL1Ev = 0, kSFEv = 4;
            constexpr l1_ptr<WoaT, Major::K> l1a(BM, BK, L1Map::oa_a.offset);
            constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1a.offset(kL1S));
            constexpr auto l1_sfb = oa_sf;
            static_assert(l1_sfa.offset(1) <= L1Map::bank.bytes);
            constexpr l0a_ptr<WoaT> l0a(MM, MK);
            constexpr l0b_ptr<WoaT> l0b(MN, MK);
            constexpr l0c_ptr<float> l0c(MM, MN);
            constexpr ub_ptr<float> ub_oa(MM, MN, Scratch::Wo::tile.offset);

            const gm_ptr<WoaT, Major::K> gm_a(kWoaKStride, reinterpret_cast<uintptr_t>(run.mla_out_q));
            const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, reinterpret_cast<uintptr_t>(run.mla_out_sf));
            const gm_ptr<WoaT, Major::K> gm_b(kWoaKStride, reinterpret_cast<uintptr_t>(woa_q));
            const gm_ptr<int16_t, Major::MN> gm_sfb(kResWoMid, reinterpret_cast<uintptr_t>(woa_sf));
            const uint32_t n0 = run.bid * BN;

            // All 16 WO_a blocks already loaded oa_b_lo/oa_b_hi/oa_sf during Stage 2 MLA.
            {
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                auto b0 = l0b[0].as_mad_aligned(MN, MK);
                auto b1 = l0b[1].as_mad_aligned(MN, MK);
                copy_l1_to_l0b(b0, oa_b_lo[0], 0, 0u);
                copy_l1_to_l0b_mx(b0, l1_sfb[0], 0, 0u, MK);
                copy_l1_to_l0b(b1, oa_b_lo[0], 0, MK);
                copy_l1_to_l0b_mx(b1, l1_sfb[0], 0, static_cast<uint16_t>(MK / MX_SF_DIVISOR), MK);
            }
            wait_intra_block(PIPE_MTE2, 0, 14); // MLA run.mla_out_q/sf ready.

            // Pipeline l1a[0..3] load with kb=0..3 MAD (starts kb=0 MAD immediately once 3KB l1a[0] arrives)
            set_flags<PIPE_MTE1, PIPE_MTE2, kL1S>();
            copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            for (uint32_t kb = 0; kb < kL1S; ++kb) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kb));
                copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
            }

            wait_intra_block(PIPE_FIX, 0, 0);
            auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
            set_flags<PIPE_M, PIPE_MTE1, kL0S>();
            uint32_t l0_s = 0;
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            for (uint32_t kb = 0; kb < 4u; ++kb) {
                const uint32_t as = kb % kL1S;
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(as));
                const auto cur_b = (kb < 2u) ? oa_b_lo[kb] : oa_b_hi[kb - 2u];
                for (uint32_t km = 0; km < BK; km += MK) {
                    const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 3u && km + MK >= BK);
                    const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                    auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, l1a[as], 0, km);
                    if (kb > 0u) copy_l1_to_l0b(b_t, cur_b, 0, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
                    if (kb > 0u) copy_l1_to_l0b_mx(b_t, l1_sfb[0], 0, sf_y, MK);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(as));
                if (kb + kL1S < 4u) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(as));
                    copy_gm_to_l1(l1a[as], gm_a.index(0, (kb + kL1S) * BK), static_cast<uint32_t>(M), BK);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(as));
                }
                // After K=2048 the final WO-a low-panel read is enqueued.
                // MTE1 -> MTE2 handoff lets WO-b K[0:512] use the same
                // 128 KiB while WO-a is consuming its high half.
                if (early_wo && kb == 1u) {
                    constexpr l1_ptr<float8_e4m3_t, Major::K> first_panel(256u, 512u, L1Map::oa_b_lo.offset);
                    static_assert(first_panel.addr == oa_b_lo.addr && first_panel.offset(1) == oa_b_lo.offset(2));
                    static_assert(first_panel.offset(1) <= oa_b_hi.addr);
                    const gm_ptr<float8_e4m3_t, Major::K> prefetched_b(kResWoMid, reinterpret_cast<uintptr_t>(wob_q));
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                    res_load_w_b(true, first_panel[0], prefetched_b, (run.bid - 12u) * 256u, 0u, 256u, 512u, dense_l2);
                }
            }
            copy_l0c_to_ub(ub_oa, l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
            set_intra_block(PIPE_FIX, 0, 0);
            wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
            wait_flags<PIPE_MTE1, PIPE_MTE2, kL1S>();

            if (early_wo) {
                // Last MTE1 read is retired before WO_b overwrites the
                // upper panel. The L0C handoff need only precede the
                // next WO_b MAD, not the independent B and scale copies.
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                asc_sync_notify(PIPE_FIX, PIPE_MTE2, EVENT_ID6);
            } else {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID4);
                asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID4);
                pipe_barrier(PIPE_FIX);
            }
            if (!early_wo) wait_intra_block(PIPE_MTE2, 0, 14);
        }

        // idx_sc_out. Reuse L1/L0 here before Gate prefetch.
    }
}

__aicore__ __forceinline__ void VerifyLayer::project_wo_b(bool early_wo) {
    if (run.bid >= kStripeBegin) {
        // Blocks 12..15 finish WO-A first. Blocks 16..31 can prefetch WO-B during MLA.
        constexpr uint32_t BM = Cfg::bm, BN = 256, BK = 1024;
        using WobT = float8_e4m3_t;
        constexpr uint32_t MM = Cfg::bm, MN = 128, MK = 256;
        constexpr uint32_t kWobKStride = kResWoMid;
        constexpr uint32_t kL0S = 2, kSFPairs = 16;
        constexpr l1_ptr<WobT, Major::K> l1a(BM, BK, L1Map::wob_a.offset);
        constexpr l1_ptr<WobT, Major::K> l1b(BN, BK, l1a.offset(1));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(1));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        constexpr l0a_ptr<WobT> l0a(MM, MK);
        constexpr l0b_ptr<WobT> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);

        const uint32_t n0 = (run.bid - kStripeBegin) * BN;
        const gm_ptr<WobT, Major::K> gm_a(kWobKStride, reinterpret_cast<uintptr_t>(run.wo_mid_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, reinterpret_cast<uintptr_t>(run.wo_mid_sf));
        const gm_ptr<WobT, Major::K> gm_b(kWobKStride, reinterpret_cast<uintptr_t>(wob_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(dsv41::kHiddenSize, reinterpret_cast<uintptr_t>(wob_sf));

        if (early_wo) {
            constexpr l1_ptr<WobT, Major::K> second(BN, BK / 2u, l1b.addr + L1Map::wob_b.bytes / 2);
            static_assert(BK == 1024u && BN == 256u && second.offset(1) == l1b.offset(1));
            res_load_w_b(true, second[0], gm_b, n0, 512u, BN, 512u, dense_l2);
        } else {
            res_load_w_b(Ca::nz_weights, l1b[0], gm_b, n0, 0, BN, BK, dense_l2);
        }
        res_load_sf_b(Ca::nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        {
            auto b0_pre = l0b[0].as_mad_aligned(MN, MK);
            auto b1_pre = l0b[1].as_mad_aligned(MN, MK);
            copy_l1_to_l0b(b0_pre, l1b[0], 0, 0);
            copy_l1_to_l0b_mx(b0_pre, l1_sfb[0], 0, 0, MK);
            copy_l1_to_l0b(b1_pre, l1b[0], MN, 0);
            copy_l1_to_l0b_mx(b1_pre, l1_sfb[0], MN, 0, MK);
        }
        if (early_wo) {
            asc_sync_wait(PIPE_FIX, PIPE_MTE2, EVENT_ID6);
            wait_intra_block(PIPE_MTE2, 0, 14);
        } else if (run.bid >= 16u) {
            wait_intra_block(PIPE_MTE2, 0, 14);
            wait_intra_block(PIPE_MTE2, 0, 14);
        }
        copy_gm_to_l1(l1a[0], gm_a.index(0, 0), static_cast<uint32_t>(M), BK);
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        auto l0c0 = l0c[0].as_mad_aligned(static_cast<uint32_t>(M), MN);
        auto l0c1 = l0c[1].as_mad_aligned(static_cast<uint32_t>(M), MN);
        set_flags<PIPE_M, PIPE_MTE1, 2, 4>();
        for (uint32_t ki = 0; ki < BK / MK; ++ki) {
            const uint32_t km = ki * MK;
            const uint32_t a_s = ki & 1u;
            const bool is_first = (ki == 0u), is_last = (ki + 1u == BK / MK);
            const uint16_t sf_y = static_cast<uint16_t>(km / MX_SF_DIVISOR);
            auto a_t = l0a[a_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto b0_t = l0b[0].as_mad_aligned(MN, MK);
            auto b1_t = l0b[1].as_mad_aligned(MN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(EVENT_ID4 + a_s));
            copy_l1_to_l0a(a_t, l1a[0], 0, km);
            copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
            if (ki > 0u) {
                asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID2);
                copy_l1_to_l0b(b0_t, l1b[0], 0, km);
                copy_l1_to_l0b_mx(b0_t, l1_sfb[0], 0, sf_y, MK);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
            asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
            mad(l0c0, a_t, b0_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID2);
            if (ki > 0u) {
                asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID3);
                copy_l1_to_l0b(b1_t, l1b[0], MN, km);
                copy_l1_to_l0b_mx(b1_t, l1_sfb[0], MN, sf_y, MK);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID1);
            asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID1);
            mad(l0c1, a_t, b1_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID3);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(EVENT_ID4 + a_s));
        }
        const uint32_t stripe0 = 2u * (run.bid - kStripeBegin);
        copy_l0c_to_gm(wo_slot_ptr + stripe0 * M * MN, l0c0, static_cast<uint32_t>(M), MN, MN);
        copy_l0c_to_gm(wo_slot_ptr + (stripe0 + 1u) * M * MN, l0c1, static_cast<uint32_t>(M), MN, MN);
        set_intra_block(PIPE_FIX, 0, 7);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID2);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flags<PIPE_M, PIPE_MTE1, 2, 4>();
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID7);
        asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID7);
        pipe_barrier(PIPE_FIX);
    }
}

__aicore__ __forceinline__ void VerifyLayer::quantize_wo() {
    if (run.bid < 16u && sub == 0u) {
        __ubuf__ float *ub_oa = reinterpret_cast<__ubuf__ float *>(Scratch::Wo::tile.offset);
        __ubuf__ uint8_t *ub_q = reinterpret_cast<__ubuf__ uint8_t *>(Scratch::Wo::quant.offset);
        __ubuf__ int16_t *ub_sf = reinterpret_cast<__ubuf__ int16_t *>(Scratch::Wo::scales.offset);
        wait_intra_block(PIPE_V, 0, 0);
        asc_vf_call<vf_res_quant_fp8_mx64>(ub_oa, ub_q, ub_sf, M);
        set_intra_block(PIPE_V, 0, 0);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const uint16_t n_even = static_cast<uint16_t>((M + 1) >> 1);
        const uint16_t n_odd = static_cast<uint16_t>(M >> 1);
        asc_copy_ub2gm_align(run.wo_mid_q + run.bid * 64u, ub_q, n_even, 64u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * kResWoMid), 256u);
        if (n_odd > 0u) {
            asc_copy_ub2gm_align(run.wo_mid_q + kResWoMid + run.bid * 64u, ub_q + 64u, n_odd, 64u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * kResWoMid),
                                 256u);
        }
        asc_copy_ub2gm_align(run.wo_mid_sf + static_cast<uint64_t>(run.bid) * Cfg::bm, ub_sf, Cfg::bm * 2u);
    }
    asc_sync_inter_arrive(PIPE_MTE3, 8);
    asc_sync_inter_wait(PIPE_S, 8);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 14); // Wake WO_b AICs.
}

__aicore__ __forceinline__ void VerifyLayer::publish_wo() {
    // Join every producer on the same pipe that arrives at bar 9.
    if (run.bid >= kStripeBegin && sub == 0u) wait_intra_block(PIPE_MTE3, 0, 7);
    asc_sync_inter_arrive(PIPE_MTE3, 9);
    asc_sync_inter_wait(PIPE_S, 9);
    ++run.reg_local_epoch;
    if (run.bid < 8u && sub == 0u) {
        if constexpr (Cfg::owner_reduce_scatter) {
            dsv41::memory::peer_pull::signal(run.peer_ptrs, run.my_rank, run.bid, kResLocalFlags, run.reg_local_epoch);
        } else {
            res_ub_local8_parallel(run.peer_ptrs, run.local_base, run.my_rank, static_cast<int32_t>(run.bid),
                                   run.reg_local_epoch);
        }
    }
    if (run.bid >= kStripeBegin) {
        const int32_t c = static_cast<int32_t>(run.bid - kStripeBegin);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        __ubuf__ float *ub_coeff = reinterpret_cast<__ubuf__ float *>(Ub::coeff.offset);
        __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
        if constexpr (!Cfg::owner_reduce_scatter) {
            {
                const int stripe = col0 / 128;
                const int own = ((run.my_rank & 7) + 40 - stripe) & 7;
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::peers.offset) +
                                         own * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)),
                                     wo_slot_ptr + stripe * M * 128, M * 256u);
            }
        }
        // Preload packed run.coeff_a + ffn_norm_w DURING Intra8 barrier.
        asc_copy_gm2ub_align(ub_coeff, run.coeff_a, static_cast<uint32_t>(M * 32 * sizeof(float)));
        asc_copy_gm2ub_align(ub_nw, ffn_norm_w + col0, 256u);
    }
    if constexpr (!Cfg::owner_reduce_scatter) {
        asc_sync_inter_arrive(PIPE_MTE3, 12);
        asc_sync_inter_wait(PIPE_S, 12);
    }

    // WO_a drained at bar 8. FIX 13 and the WO publication join
    // precede the common Intra8 epoch. Bar 11 drains both stores.

    if constexpr (Cfg::owner_reduce_scatter) {
        Owner::publish(run.bid, sub, li, run.my_rank, run.peer_ptrs, run.local_base, wo_slot, run.reg_local_epoch,
                       run.reg_owner_epoch, dsv41::memory::OwnerStage::Wo);
    }
}

__aicore__ __forceinline__ void VerifyLayer::reduce_wo() {
    if (run.bid >= kStripeBegin) {
        const int32_t c = static_cast<int32_t>(run.bid - kStripeBegin);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        const int32_t wid40 = c * 2 + static_cast<int32_t>(sub);
        const uint64_t stripe_off_bytes = static_cast<uint64_t>(wid40) * static_cast<uint64_t>(M) * 256u;
        const int32_t node_base = run.my_rank & ~7, lr = run.my_rank & 7;
        __ubuf__ bfloat16_t *ub_peers = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::peers.offset);
        __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
        __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::q8.offset);
        __ubuf__ float *ub_sq_out = reinterpret_cast<__ubuf__ float *>(Ub::sq.offset);
        __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset);
        __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf8.offset);

        if constexpr (Cfg::owner_reduce_scatter) {
            Owner::gather(li, wid40, node_base, run.peer_ptrs, run.local_base, run.reg_owner_epoch,
                          dsv41::memory::OwnerStage::Wo);
        } else {
            const int own = ((run.my_rank & 7) + 40 - wid40) & 7;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p == own) continue;
                const int pr = (wid40 + p) & 7;
                const uint64_t src = run.peer_ptrs[node_base + pr] + wo_slot + stripe_off_bytes;
                asc_copy_gm2ub_align(ub_peers + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)),
                                     reinterpret_cast<__gm__ bfloat16_t *>(src), M * 256u);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
#pragma unroll
            for (int p = 4; p < 8; ++p) {
                if (p == own) continue;
                const int pr = (wid40 + p) & 7;
                const uint64_t src = run.peer_ptrs[node_base + pr] + wo_slot + stripe_off_bytes;
                asc_copy_gm2ub_align(ub_peers + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)),
                                     reinterpret_cast<__gm__ bfloat16_t *>(src), M * 256u);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_vf_call<vf_res_sum4_part>(ub_peers, reinterpret_cast<__ubuf__ float *>(Ub::y.offset), M);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_vf_call<vf_res_mhc_128_post_inplace<ResidualInput::SplitPeers>>(
                reinterpret_cast<__ubuf__ uint8_t *>(ub_peers), M);
        }

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_copy_ub2gm_align(run.scratch_sq_a + static_cast<int64_t>(wid40) * 64, ub_sq_out, 256u);
        {
            constexpr uint64_t kSqRepS3 = Arena::sq_s3.offset;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS3 + 0ull * Arena::large_replica) +
                    static_cast<int64_t>(wid40) * 64,
                ub_sq_out, 256u);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS3 + 1ull * Arena::large_replica) +
                    static_cast<int64_t>(wid40) * 64,
                ub_sq_out, 256u);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS3 + 2ull * Arena::large_replica) +
                    static_cast<int64_t>(wid40) * 64,
                ub_sq_out, 256u);
        }

        asc_sync_inter_arrive(PIPE_MTE3, 11);
        asc_sync_inter_wait(PIPE_S, 11);

        {
            constexpr uint64_t kSqRepS3 = Arena::sq_s3.offset;
            const uint32_t pl = static_cast<uint32_t>(wid40) & 3u;
            __gm__ float *sq_src =
                (pl == 0u) ? run.scratch_sq_a
                           : reinterpret_cast<__gm__ float *>(run.local_base + kSqRepS3 +
                                                              static_cast<uint64_t>(pl - 1u) * Arena::large_replica);
            asc_copy_gm2ub_align(ub_all_sq, sq_src, 40u * 64u * sizeof(float));
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        // Post UB2L1 while MTE2 fetches the squares and V normalizes.
        res_publish_ffn(ub2l1_hc, run.bid, sub, M, run.r_packed);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
        asc_vf_call<vf_ep8_rmsnorm_bf16_fp8_128_bs4>(M);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        if (run.has_shared) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(run.local_base + Arena::x_fp8.offset) + col0,
                                 reinterpret_cast<__ubuf__ uint8_t *>(Ub::q8.offset), static_cast<uint16_t>(M), 128u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 5120u, 128u);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint16_t *>(run.local_base + Arena::x_scale.offset) +
                                     static_cast<int64_t>(wid40 * 2) * Cfg::bm,
                                 reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf8.offset), Cfg::bm * 4u);
        }
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t *>(run.local_base + Arena::x_bf16.offset) + col0,
                             reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::bf16.offset), static_cast<uint16_t>(M), 256u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 10240u, 256u);
    } else {
        asc_sync_inter_arrive(PIPE_MTE3, 11);
        asc_sync_inter_wait(PIPE_S, 11);
    }
}
