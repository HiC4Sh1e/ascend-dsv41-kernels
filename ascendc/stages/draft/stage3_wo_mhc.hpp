#pragma once

#include "layer.hpp"
#include "detail/residual.hpp"
#include "detail/hyperconnection.hpp"

namespace dsv41::draft {

__aicore__ __forceinline__ void Layer::wo_mhc_cube() {
    if (run.bid < 16u) {
        constexpr uint32_t BM = Shape::bm, BN = 64, BK = 1024;
        constexpr uint32_t MM = Shape::bm, MN = 64, MK = 512;
        constexpr uint32_t kL1S = 4, kL0S = 2, kSFPairs = 64;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, L1Map::bank.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(1) <= L1Map::bank.bytes);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_oa(MM, MN, Wo::tile.offset);
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(kAttnDim, reinterpret_cast<uintptr_t>(run.mla_out_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(run.mla_out_sf));
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(kAttnDim, reinterpret_cast<uintptr_t>(woa_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(kWoMid, reinterpret_cast<uintptr_t>(woa_sf));
        const uint32_t n0 = run.bid * BN;
        res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
        if (nz_weights)
            res_load_w_b(true, l1b[0], gm_b, n0, 0, BN, 4u * BK, dense_l2);
        else {
            for (uint32_t kb = 0; kb < 4u; ++kb) res_load_w_b(false, l1b[kb], gm_b, n0, kb * BK, BN, BK, dense_l2);
        }
        wait_intra_block(PIPE_MTE2, 0, 14);
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        for (uint32_t kb = 0; kb < 4u; ++kb) {
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
        }
        wait_intra_block(PIPE_FIX, 0, 0);
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        for (uint32_t kb = 0; kb < 4u; ++kb) {
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
            for (uint32_t km = 0; km < BK; km += MK) {
                const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 3u && km + MK >= BK);
                const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                copy_l1_to_l0a(a_t, l1a[kb], 0, km);
                copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
                copy_l1_to_l0b(b_t, l1b[kb], 0, km);
                copy_l1_to_l0b_mx(b_t, l1_sfb[0], 0, sf_y, MK);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
            }
        }
        copy_l0c_to_ub(ub_oa, l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
        set_intra_block(PIPE_FIX, 0, 0);
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_ALL);
        wait_intra_block(PIPE_MTE2, 0, 14);
    }
    if (run.bid >= kFirstStripeBlock) {
        constexpr uint32_t BM = Shape::bm, BN = 256, BK = 1024;
        constexpr uint32_t MM = Shape::bm, MN = 128, MK = 256;
        constexpr uint32_t kL0S = 2, kSFPairs = 16;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, L1Map::bank.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(1));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(1));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(1) <= L1Map::hc_a.offset);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        const uint32_t n0 = (run.bid - kFirstStripeBlock) * BN;
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(kWoMid, reinterpret_cast<uintptr_t>(run.wo_mid_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(run.wo_mid_sf));
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(kWoMid, reinterpret_cast<uintptr_t>(wob_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(kHiddenSize, reinterpret_cast<uintptr_t>(wob_sf));
        res_load_w_b(nz_weights, l1b[0], gm_b, n0, 0, BN, BK, dense_l2);
        res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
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
        if (run.bid >= 16u) {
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
        const uint32_t stripe0 = 2u * (run.bid - kFirstStripeBlock);
        copy_l0c_to_gm(wo_slot_ptr + stripe0 * M * MN, l0c0, static_cast<uint32_t>(M), MN, MN);
        copy_l0c_to_gm(wo_slot_ptr + (stripe0 + 1u) * M * MN, l0c1, static_cast<uint32_t>(M), MN, MN);
        set_intra_block(PIPE_FIX, 0, 7);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID2);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flags<PIPE_M, PIPE_MTE1, 2, 4>();
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ __forceinline__ void Layer::wo_mhc_vector() {
    const uint32_t sub = asc_get_sub_block_id();
    if (run.bid < 16u && sub == 0u) {
        __ubuf__ float *ub_oa = reinterpret_cast<__ubuf__ float *>(Wo::tile.offset);
        __ubuf__ uint8_t *ub_q = reinterpret_cast<__ubuf__ uint8_t *>(Wo::quant.offset);
        __ubuf__ int16_t *ub_sf = reinterpret_cast<__ubuf__ int16_t *>(Wo::scales.offset);
        wait_intra_block(PIPE_V, 0, 0);
        asc_vf_call<vf_quant_fp8_mx64>(ub_oa, ub_q, ub_sf, M);
        set_intra_block(PIPE_V, 0, 0);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const uint16_t n_even = static_cast<uint16_t>((M + 1) >> 1);
        const uint16_t n_odd = static_cast<uint16_t>(M >> 1);
        asc_copy_ub2gm_align(run.wo_mid_q + run.bid * 64u, ub_q, n_even, 64u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * kWoMid), 256u);
        if (n_odd > 0u) {
            asc_copy_ub2gm_align(run.wo_mid_q + kWoMid + run.bid * 64u, ub_q + 64u, n_odd, 64u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * kWoMid),
                                 256u);
        }
        asc_copy_ub2gm_align(run.wo_mid_sf + static_cast<uint64_t>(run.bid) * Shape::bm, ub_sf, Shape::bm * 2u);
    }
    asc_sync_inter_arrive(PIPE_MTE3, 8);
    asc_sync_inter_wait(PIPE_S, 8);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 14);
    // Join every producer on the same pipe that arrives at bar 9.
    if (run.bid >= kFirstStripeBlock && sub == 0u) wait_intra_block(PIPE_MTE3, 0, 7);
    asc_sync_inter_arrive(PIPE_MTE3, 9);
    asc_sync_inter_wait(PIPE_S, 9);
    ++run.reg_local_epoch;
    if (run.bid < 8u && sub == 0u && run.bid != static_cast<uint32_t>(run.my_rank))
        asc_store_dev(
            reinterpret_cast<__gm__ int32_t *>(run.peer_ptrs[run.bid] + Arena::local_flags.offset + run.my_rank * 64u),
            run.reg_local_epoch);
    if (run.bid >= 2u && run.bid < 12u)
        memory::draft::publish(run.peer_ptrs, run.local_base, run.my_rank, (run.bid - 2u) * 2u + sub, wo_slot,
                               run.reg_local_epoch);
    if (run.bid >= kFirstStripeBlock) {
        const int32_t c = static_cast<int32_t>(run.bid - kFirstStripeBlock);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        __ubuf__ float *ub_coeff = reinterpret_cast<__ubuf__ float *>(Ub::coeff.offset);
        __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
        asc_copy_gm2ub_align(ub_coeff, run.coeff_a, static_cast<uint32_t>(M * 32 * sizeof(float)));
        asc_copy_gm2ub_align(ub_nw, ffn_norm_w + col0, 256u);
    }
    if (run.bid >= kFirstStripeBlock) {
        const int32_t c = static_cast<int32_t>(run.bid - kFirstStripeBlock);
        const int32_t col0 = c * 256 + static_cast<int32_t>(sub) * 128;
        const int32_t wid40 = c * 2 + static_cast<int32_t>(sub);
        const uint64_t stripe_off_bytes = static_cast<uint64_t>(wid40) * static_cast<uint64_t>(M) * 256u;
        const int32_t node_base = run.my_rank & ~7, lr = run.my_rank & 7;
        __ubuf__ bfloat16_t *ub_peers = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::peers.offset);
        __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::yq.offset);
        __ubuf__ float *ub_sq_out = reinterpret_cast<__ubuf__ float *>(Ub::sq.offset);
        __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset);
        __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf.offset);
        memory::draft::collect(ub_peers, run.peer_ptrs, run.local_base, wid40, wo_slot, run.reg_local_epoch);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_vf_call<vf_mhc_128_post_inplace>(ub_peers, M);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_copy_ub2gm_align(run.scratch_sq_a + static_cast<int64_t>(wid40) * 32, ub_sq_out, 128u);
        asc_copy_ub2gm_align(run.scratch_sq_a + 1280 + static_cast<int64_t>(wid40) * 32, ub_sq_out + 32, 128u);
        asc_sync_inter_arrive(PIPE_MTE3, 11);
        asc_sync_inter_wait(PIPE_S, 11);
        asc_copy_gm2ub_align(ub_all_sq, run.scratch_sq_a, 40u * 32u * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        // Post UB2L1 while MTE2 fetches the squares and V normalizes.
        publish_res_hc(false, run.bid, sub, M, run.r_packed);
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
    asc_sync_inter_arrive(PIPE_MTE3, 10);
    asc_sync_inter_wait(PIPE_S, 10);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 10);
}

} // namespace dsv41::draft
