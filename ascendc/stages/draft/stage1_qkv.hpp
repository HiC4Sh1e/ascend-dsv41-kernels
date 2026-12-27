#pragma once

#include "layer.hpp"
#include "detail/qkv.hpp"
#include "detail/hyperconnection.hpp"

namespace dsv41::draft {

// Project twenty rows together. Only valid requests may update their own SWA ring.
__aicore__ __forceinline__ void Layer::qkv_cube() {
    asc_set_mmad_direction_n();

    if (run.bid < 28u) {
        constexpr uint32_t BM = Shape::bm, BN = 64, BK = 1024;
        constexpr uint32_t MM = Shape::bm, MN = 64, MK = 512;
        constexpr uint32_t kL1S = 5, kL0S = 2, kSFPairs = 80;
        constexpr uint32_t kL1Ev = 0, kSFEv = 5;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, L1Map::bank.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(1) <= L1Map::bank.bytes);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_qa(MM, MN, Qa::tile.offset);
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(kHiddenSize, reinterpret_cast<uintptr_t>(run.x_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(run.x_sf));
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(kHiddenSize, reinterpret_cast<uintptr_t>(wqkva_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(kQkvN, reinterpret_cast<uintptr_t>(wqkva_sf));
        const uint32_t n0 = run.bid * BN;
        const bool need_load_w = (li == 0);
        set_flags<PIPE_MTE1, PIPE_MTE2, kL1S, kL1Ev>();
        set_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        if (need_load_w) res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
            if (need_load_w) res_load_w_b(nz_weights, l1b[kb], gm_b, n0, kb * BK, BN, BK, dense_l2);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
        }
        wait_intra_block(PIPE_FIX, 0, 0);
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        uint32_t l0_s = 0;
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
            if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
            for (uint32_t km = 0; km < BK; km += MK) {
                const bool is_first = (kb == 0u && km == 0u);
                const bool is_last = (kb == 4u && km + MK >= BK);
                const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                auto l0a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                auto l0b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                copy_l1_to_l0a(l0a_t, l1a[kb], 0, km);
                copy_l1_to_l0a_mx(l0a_t, l1_sfa[0], 0, sf_y, MK);
                copy_l1_to_l0b(l0b_t, l1b[kb], 0, km);
                copy_l1_to_l0b_mx(l0b_t, l1_sfb[0], 0, sf_y, MK);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, l0a_t, l0b_t, static_cast<uint32_t>(M), MN, MK,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
            }
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
        }
        copy_l0c_to_ub(ub_qa, l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
        set_intra_block(PIPE_FIX, 0, 0);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1S, kL1Ev>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_ALL);
    }
    if (li > 0 && run.bid >= kFirstStripeBlock) {
        run_hc_fn_aic(nz_bf16, false, false, run.bid, 30u, false, run.prev_ffn_fn_pack, run.r_packed, run.scratch_fn_b,
                      M, dense_l2);
        pipe_barrier(PIPE_ALL);
    }

    if (run.bid < 32u) {
        constexpr uint32_t BM = Shape::bm, BN = 128, BK = 1280;
        constexpr uint32_t MM = Shape::bm, MN = 128, MK = 256;
        constexpr uint32_t kL0S = 2, kSFPairs = 20;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, L1Map::bank.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(1));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(1));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(1) <= L1Map::hc_a.offset);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_qb(MM, MN, Qb::tile.offset);
        const uint32_t n0 = run.bid * BN;
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(kQRank, reinterpret_cast<uintptr_t>(run.qkv_mid_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(run.qkv_mid_sf));
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(kQRank, reinterpret_cast<uintptr_t>(wqb_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(kAttnDim, reinterpret_cast<uintptr_t>(wqb_sf));
        res_load_w_b(nz_weights, l1b[0], gm_b, n0, 0, BN, BK, dense_l2);
        res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n0, 0, BN, kSFPairs, 1u, dense_l2);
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
        const bool is_rope_tile = ((run.bid & 3u) == 3u);
        if (is_rope_tile) wait_intra_block(PIPE_FIX, 1, 4);
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        for (uint32_t km = 0; km < BK; km += MK) {
            const bool is_first = (km == 0u), is_last = (km + MK >= BK);
            const uint16_t sf_y = static_cast<uint16_t>(km / MX_SF_DIVISOR);
            auto l0a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto l0b_t = l0b[l0_s].as_mad_aligned(MN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(l0a_t, l1a[0], 0, km);
            copy_l1_to_l0a_mx(l0a_t, l1_sfa[0], 0, sf_y, MK);
            if (km >= 2u * MK) {
                copy_l1_to_l0b(l0b_t, l1b[0], 0, km);
                copy_l1_to_l0b_mx(l0b_t, l1_sfb[0], 0, sf_y, MK);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, l0a_t, l0b_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
        if (is_rope_tile) {
            copy_l0c_to_ub(ub_qb, l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
            set_intra_block(PIPE_FIX, 1, 4);
        } else {
            copy_l0c_to_gm(run.q_out + run.bid * 128u, l0c_tile, static_cast<uint32_t>(M), MN, kAttnDim);
        }
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_ALL);
    } else {
        wait_intra_block(PIPE_MTE2, 0, 14);
    }
    pipe_barrier(PIPE_FIX);
    set_intra_block(PIPE_FIX, 0, 13);
}

__aicore__ __forceinline__ void Layer::qkv_vector() {
    const uint32_t sub = asc_get_sub_block_id();
    if (li == 0) {
        set_intra_block(PIPE_V, sub, 0);
        set_intra_block(PIPE_V, sub, 1);
        set_intra_block(PIPE_V, sub, 4);
        set_intra_block(PIPE_V, sub, 5);
        if (sub == 0u) set_intra_block(PIPE_V, 0, 6);
        if (run.bid >= kFirstStripeBlock) {
            const uint32_t col0 = (run.bid - kFirstStripeBlock) * 256u + sub * 128u;
            __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
            asc_copy_gm2ub_align(ub_res_live, run.res_gm + col0, static_cast<uint16_t>(M * 4), 256u, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 10240u, 256u);
        }
    }

    if (run.bid < 28u && sub == 0u) {
        __ubuf__ float *ub_qa = reinterpret_cast<__ubuf__ float *>(Qa::tile.offset);
        __ubuf__ float *ub_sq = reinterpret_cast<__ubuf__ float *>(Qa::squares.offset);
        __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Qa::partials.offset);
        __ubuf__ float *ub_inv = reinterpret_cast<__ubuf__ float *>(Qa::inverse.offset);
        __ubuf__ bfloat16_t *ub_w = reinterpret_cast<__ubuf__ bfloat16_t *>(Qa::norm.offset);
        __ubuf__ uint8_t *ub_q = reinterpret_cast<__ubuf__ uint8_t *>(Qa::quant.offset);
        __ubuf__ int16_t *ub_sf = reinterpret_cast<__ubuf__ int16_t *>(Qa::scales.offset);
        __ubuf__ float *ub_cos = reinterpret_cast<__ubuf__ float *>(Qa::cosine.offset);
        __ubuf__ float *ub_sin = reinterpret_cast<__ubuf__ float *>(Qa::sine.offset);
        __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(Qa::bf16.offset);
        if (run.bid < 20u)
            asc_copy_gm2ub_align(ub_w, q_norm_w + run.bid * 64u, 128u);
        else {
            asc_copy_gm2ub_align(ub_w, kv_norm_w + (run.bid - 20u) * 64u, 128u);
            if (run.bid == 27u) {
                asc_copy_gm2ub_align(ub_cos, run.cos_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
                asc_copy_gm2ub_align(ub_sin, run.sin_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
            }
        }
        wait_intra_block(PIPE_V, 0, 0);
        asc_vf_call<vf_qkv_sq64>(ub_qa, ub_sq, M);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(run.qkv_sq + run.bid * Shape::bm, ub_sq, Shape::bm * 4u);
        asc_sync_inter_arrive(PIPE_MTE3, 7);
        asc_sync_inter_wait(PIPE_S, 7);
        if (run.bid < 20u) {
            asc_copy_gm2ub_align(ub_all_sq, run.qkv_sq, 20u * Shape::bm * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_vf_call<vf_rmsnorm_q_fp8_mx64>(ub_qa, ub_w, ub_all_sq, ub_q, ub_sf, M);
            set_intra_block(PIPE_V, 0, 0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            const uint16_t n_even = static_cast<uint16_t>((M + 1) >> 1);
            const uint16_t n_odd = static_cast<uint16_t>(M >> 1);
            asc_copy_ub2gm_align(run.qkv_mid_q + run.bid * 64u, ub_q, n_even, 64u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * kQRank),
                                 256u);
            if (n_odd > 0u) {
                asc_copy_ub2gm_align(run.qkv_mid_q + kQRank + run.bid * 64u, ub_q + 64u, n_odd, 64u,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * kQRank),
                                     256u);
            }
            asc_copy_ub2gm_align(run.qkv_mid_sf + static_cast<uint64_t>(run.bid) * Shape::bm, ub_sf, Shape::bm * 2u);
        }
        asc_sync_inter_arrive(PIPE_MTE3, 8);
        asc_sync_inter_wait(PIPE_S, 8);
        set_intra_block(PIPE_S, 0, 14);
        if (run.bid >= 20u) {
            asc_copy_gm2ub_align(ub_all_sq, run.qkv_sq + 20u * Shape::bm, 8u * Shape::bm * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_vf_call<vf_qkv_reduce_inv_rms>(ub_all_sq, ub_inv, 1e-6f, 8, 1.0f / 512.0f);
            asc_vf_call<vf_rmsnorm_kv_64>(ub_qa, ub_w, ub_inv, ub_cos, ub_sin, ub_bf, M, (run.bid == 27u) ? 1 : 0);
            set_intra_block(PIPE_V, 0, 0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            for (uint32_t sb = 0u; sb < Shape::batch; ++sb) {
                if (!run.bs_valid[sb]) continue;
                auto *kv_out_b = (run.bs_rings_base[sb] != 0ull)
                                     ? reinterpret_cast<__gm__ bfloat16_t *>(
                                           run.bs_rings_base[sb] +
                                           (static_cast<uint64_t>(40 + li) * 134ull + 128ull) * 512ull * 2ull)
                                     : kv_out;
                asc_copy_ub2gm_align(kv_out_b + (run.bid - 20u) * 64u, ub_bf + sb * 5u * 128u, 5u, 128u,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 1024u, 256u);
            }
        }
    } else {
        asc_sync_inter_arrive(PIPE_MTE3, 7);
        asc_sync_inter_wait(PIPE_S, 7);
        asc_sync_inter_arrive(PIPE_MTE3, 8);
        asc_sync_inter_wait(PIPE_S, 8);
        if (sub == 0u) set_intra_block(PIPE_S, 0, 14);
    }
    if (run.bid < 32u && sub == 1u && ((run.bid & 3u) == 3u)) {
        __ubuf__ float *ub_qb = reinterpret_cast<__ubuf__ float *>(Qb::tile.offset);
        __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(Qb::bf16.offset);
        __ubuf__ float *ub_cos = reinterpret_cast<__ubuf__ float *>(Qb::cosine.offset);
        __ubuf__ float *ub_sin = reinterpret_cast<__ubuf__ float *>(Qb::sine.offset);
        asc_copy_gm2ub_align(ub_cos, run.cos_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
        asc_copy_gm2ub_align(ub_sin, run.sin_int, static_cast<uint32_t>(M * 64 * sizeof(float)));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID5);
        wait_intra_block(PIPE_V, 1, 4);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID5);
        asc_vf_call<vf_cvt_qb_rope_bf16>(ub_qb, ub_cos, ub_sin, ub_bf, M);
        set_intra_block(PIPE_V, 1, 4);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align(run.q_out + run.bid * 128u, ub_bf, static_cast<uint16_t>(M), 256u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 8192u, 256u);
    }
    pipe_barrier(PIPE_ALL);
    if (sub == 0u) wait_intra_block(PIPE_MTE3, 0, 13);
    asc_sync_inter_arrive(PIPE_MTE3, 11);
    asc_sync_inter_wait(PIPE_S, 11);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 14);
}

} // namespace dsv41::draft
