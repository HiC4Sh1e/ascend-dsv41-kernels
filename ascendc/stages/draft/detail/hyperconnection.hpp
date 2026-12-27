#pragma once

#include "../device.hpp"

namespace dsv41::draft {

// Sinkhorn packs one coefficient row per token. Base selects the current UB live set.
template <uint32_t Base = 0u>
__simd_vf__ __forceinline__ void vf_sinkhorn_pack_row(int32_t row, int32_t num_sinkhorn_iters) {
    __ubuf__ float *ub_partials = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::partials.offset);
    __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::squares.offset);
    __ubuf__ float *ub_scale = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::scale.offset);
    __ubuf__ float *ub_base = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::base.offset);
    __ubuf__ float *ub_params = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::params.offset);
    __ubuf__ float *ub_pack_out = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::output.offset);
    vector_float packed;
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_float sq_v;
    asc_loadalign(sq_v, ub_all_sq);
#pragma unroll 1
    for (int32_t i = 1; i < 20; ++i) {
        vector_float v;
        asc_loadalign(v, ub_all_sq + i * 64);
        asc_add(sq_v, sq_v, v, m32);
    }
    vector_int32_t lane_idx, sh32, r_idx;
    asc_arange(lane_idx, 0);
    asc_add_scalar(sh32, lane_idx, 32, m32);
    vector_float hi_sq;
    asc_gather(hi_sq, sq_v, reinterpret_cast<vector_uint32_t &>(sh32));
    asc_add(sq_v, sq_v, hi_sq, m32);
    asc_duplicate_scalar(r_idx, row, m32);
    vector_float rms_s, one, zero, v_tmp;
    asc_gather(rms_s, sq_v, reinterpret_cast<vector_uint32_t &>(r_idx));
    asc_loadalign_brc_elem(v_tmp, ub_params + 0);
    asc_mul_scalar(rms_s, rms_s, 1.0f / 20480.0f, m32);
    asc_add(rms_s, rms_s, v_tmp, m32);
    asc_sqrt(rms_s, rms_s, m32);
    asc_duplicate_scalar(one, 1.0f, m32);
    asc_duplicate_scalar(zero, 0.0f, m32);
    asc_div(rms_s, one, rms_s, m32);
    vector_float sum_pair;
    asc_loadalign(sum_pair, ub_partials);
#pragma unroll 1
    for (int32_t pair = 1; pair < 10; ++pair) {
        vector_float v;
        asc_loadalign(v, ub_partials + pair * 64);
        asc_add(sum_pair, sum_pair, v, m32);
    }
    vector_float hi_half, tot;
    asc_gather(hi_half, sum_pair, reinterpret_cast<vector_uint32_t &>(sh32));
    asc_add(tot, sum_pair, hi_half, m32);
    vector_float bases;
    asc_loadalign(bases, ub_base);
    {
        vector_float pre_v, s_pre;
        asc_loadalign_brc_elem(s_pre, ub_scale + 0);
        asc_mul(pre_v, tot, rms_s, m32);
        asc_mul(pre_v, pre_v, s_pre, m32);
        asc_add(pre_v, pre_v, bases, m32);
        asc_exp_sub(pre_v, zero, pre_v, m32);
        asc_add_scalar(pre_v, pre_v, 1.0f, m32);
        asc_div(pre_v, one, pre_v, m32);
        asc_loadalign_brc_elem(v_tmp, ub_params + 1);
        asc_add(pre_v, pre_v, v_tmp, m32);
        packed = pre_v;
    }
    {
        vector_int32_t idx_p4, idx_m3;
        asc_duplicate_scalar(idx_m3, 3, m32);
        asc_and(idx_p4, lane_idx, idx_m3, m32);
        asc_add_scalar(idx_p4, idx_p4, 4, m32);
        vector_float post_v, b_post, s_post;
        asc_gather(post_v, tot, reinterpret_cast<vector_uint32_t &>(idx_p4));
        asc_gather(b_post, bases, reinterpret_cast<vector_uint32_t &>(idx_p4));
        asc_loadalign_brc_elem(s_post, ub_scale + 1);
        asc_mul(post_v, post_v, rms_s, m32);
        asc_mul(post_v, post_v, s_post, m32);
        asc_add(post_v, post_v, b_post, m32);
        asc_exp_sub(post_v, zero, post_v, m32);
        asc_add_scalar(post_v, post_v, 1.0f, m32);
        asc_div(post_v, one, post_v, m32);
        asc_loadalign_brc_elem(v_tmp, ub_params + 2);
        asc_mul(post_v, post_v, v_tmp, m32);
        asc_select(packed, packed, post_v, asc_create_mask_b32(PAT_VL4));
    }
    {
        vector_int32_t idx_m15, idx_c;
        asc_duplicate_scalar(idx_m15, 15, m32);
        asc_and(idx_c, lane_idx, idx_m15, m32);
        asc_add_scalar(idx_c, idx_c, 8, m32);
        vector_float comb_v, b_comb, s_comb, v_sk_eps;
        asc_gather(comb_v, tot, reinterpret_cast<vector_uint32_t &>(idx_c));
        asc_gather(b_comb, bases, reinterpret_cast<vector_uint32_t &>(idx_c));
        asc_loadalign_brc_elem(s_comb, ub_scale + 2);
        asc_mul(comb_v, comb_v, rms_s, m32);
        asc_mul(comb_v, comb_v, s_comb, m32);
        asc_add(comb_v, comb_v, b_comb, m32);
        asc_loadalign_brc_elem(v_sk_eps, ub_params + 3);
        vector_int32_t rs1, rs2, cs1, cs2, mv;
        asc_duplicate_scalar(mv, 1, m32);
        asc_xor(rs1, lane_idx, mv, m32);
        asc_duplicate_scalar(mv, 2, m32);
        asc_xor(rs2, lane_idx, mv, m32);
        asc_duplicate_scalar(mv, 4, m32);
        asc_xor(cs1, lane_idx, mv, m32);
        asc_duplicate_scalar(mv, 8, m32);
        asc_xor(cs2, lane_idx, mv, m32);
        auto rsw1 = reinterpret_cast<vector_uint32_t &>(rs1);
        auto rsw2 = reinterpret_cast<vector_uint32_t &>(rs2);
        auto csw1 = reinterpret_cast<vector_uint32_t &>(cs1);
        auto csw2 = reinterpret_cast<vector_uint32_t &>(cs2);
        vector_float nb, pair_v, red_v;
        asc_gather(nb, comb_v, rsw1);
        asc_max(pair_v, comb_v, nb, m32);
        asc_gather(nb, pair_v, rsw2);
        asc_max(red_v, pair_v, nb, m32);
        asc_exp_sub(comb_v, comb_v, red_v, m32);
        asc_gather(nb, comb_v, rsw1);
        asc_add(pair_v, comb_v, nb, m32);
        asc_gather(nb, pair_v, rsw2);
        asc_add(red_v, pair_v, nb, m32);
        asc_div(comb_v, comb_v, red_v, m32);
        asc_add(comb_v, comb_v, v_sk_eps, m32);
        asc_gather(nb, comb_v, csw1);
        asc_add(pair_v, comb_v, nb, m32);
        asc_gather(nb, pair_v, csw2);
        asc_add(red_v, pair_v, nb, m32);
        asc_add(red_v, red_v, v_sk_eps, m32);
        asc_div(comb_v, comb_v, red_v, m32);
#pragma unroll 1
        for (int32_t it = 1; it < num_sinkhorn_iters; ++it) {
            asc_gather(nb, comb_v, rsw1);
            asc_add(pair_v, comb_v, nb, m32);
            asc_gather(nb, pair_v, rsw2);
            asc_add(red_v, pair_v, nb, m32);
            asc_add(red_v, red_v, v_sk_eps, m32);
            asc_div(comb_v, comb_v, red_v, m32);
            asc_gather(nb, comb_v, csw1);
            asc_add(pair_v, comb_v, nb, m32);
            asc_gather(nb, pair_v, csw2);
            asc_add(red_v, pair_v, nb, m32);
            asc_add(red_v, red_v, v_sk_eps, m32);
            asc_div(comb_v, comb_v, red_v, m32);
        }
        vector_float shifted;
        asc_gather(shifted, comb_v, csw2);
        asc_select(packed, packed, shifted, asc_create_mask_b32(PAT_VL8));
        asc_storealign(ub_pack_out, packed, m32);
    }
}

template <uint32_t Base = 0u>
__aicore__ __forceinline__ void
run_sinkhorn_aiv(int32_t row, int32_t M, int32_t num_sinkhorn_iters, __gm__ float *scratch_fn, __gm__ float *scratch_sq,
                 __gm__ float *hc_scale, __gm__ float *hc_base, __gm__ float *coeff_out) {
    if (row >= M) return;
    __ubuf__ float *ub_partials = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::partials.offset);
    __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::squares.offset);
    __ubuf__ float *ub_scale = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::scale.offset);
    __ubuf__ float *ub_base = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::base.offset);
    __ubuf__ float *ub_params = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::params.offset);
    __ubuf__ float *ub_pack_out = reinterpret_cast<__ubuf__ float *>(Base + Sinkhorn::output.offset);
    asc_copy_gm2ub_align(ub_partials, scratch_fn + static_cast<int64_t>(row) * 20 * 32, 20u * 32u * sizeof(float));
    asc_copy_gm2ub_align(ub_all_sq, scratch_sq + 1280u, 40u * 32u * sizeof(float));
    asc_copy_gm2ub_align(ub_scale, hc_scale, 32u);
    asc_copy_gm2ub_align(ub_base, hc_base, 96u);
    ub_params[0] = 1e-6f;
    ub_params[1] = 1e-6f;
    ub_params[2] = 2.0f;
    ub_params[3] = 1e-6f;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID6);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID6);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
    asc_vf_call<vf_sinkhorn_pack_row<Base>>(row, num_sinkhorn_iters);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_copy_ub2gm_align(coeff_out + static_cast<int64_t>(row) * 32, ub_pack_out, 32u * sizeof(float));
}

__aicore__ __attribute__((noinline)) void
run_hc_fn_aic(bool nz, bool ub2l1_hc, bool b_ready, uint32_t bid, uint32_t sk_base_bid, bool do_barrier_wake,
              __gm__ bfloat16_t *fn_bf16_pack, __gm__ bfloat16_t *r_packed, __gm__ float *scratch_fn, int32_t M,
              asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    if (bid >= kFirstStripeBlock) {
        const uint32_t c = bid - kFirstStripeBlock;
        constexpr uint32_t BM = Shape::bm, BN = 32, BK = 1024;
        constexpr uint32_t MM = Shape::bm, MN = 32, MK = 256, kL0S = 2;
        constexpr l1_ptr<bfloat16_t, Major::K> l1a(BM, BK, L1Map::hc_a.offset);
        constexpr l1_ptr<bfloat16_t, Major::K> l1b(BN, BK, l1a.offset(1));
        static_assert(l1b.offset(1) <= L1Map::bank.bytes);
        constexpr l0a_ptr<bfloat16_t> l0a(MM, MK);
        constexpr l0b_ptr<bfloat16_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        const gm_ptr<bfloat16_t, Major::K> gm_b(BK, reinterpret_cast<uintptr_t>(fn_bf16_pack) +
                                                        static_cast<uint64_t>(c) * BN * BK * sizeof(bfloat16_t));
        if (!b_ready) {
            if (nz)
                res_nz_copy(l1b.ptr<uint8_t>(), gm_b.ptr<uint8_t>(), 1, 65536, 65536, l2_mode);
            else
                copy_gm_to_l1(l1b[0], gm_b.index(0, 0), BN, BK, l2_mode);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        copy_l1_to_l0b(l0b[0].as_mad_aligned(MN, MK), l1b[0], 0, 0);
        copy_l1_to_l0b(l0b[1].as_mad_aligned(MN, MK), l1b[0], 0, MK);
        if (ub2l1_hc) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            wait_intra_block(PIPE_MTE1, 0, 15);
            wait_intra_block(PIPE_MTE1, 1, 15);
        } else {
            wait_intra_block(PIPE_MTE2, 0, 15);
            wait_intra_block(PIPE_MTE2, 1, 15);
            const gm_ptr<bfloat16_t, Major::K> gm_a(BK, reinterpret_cast<uintptr_t>(r_packed) +
                                                            static_cast<uint64_t>(c) * M * BK * sizeof(bfloat16_t));
            copy_gm_to_l1(l1a[0], gm_a.index(0, 0), static_cast<uint32_t>(M), BK);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        }
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        for (uint32_t km = 0; km < BK; km += MK) {
            const bool is_first = (km == 0u), is_last = (km + MK >= BK);
            auto l0a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto l0b_t = l0b[l0_s].as_mad_aligned(MN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(l0a_t, l1a[0], 0, km);
            if (km >= 2u * MK) copy_l1_to_l0b(l0b_t, l1b[0], 0, km);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, l0a_t, l0b_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
        copy_l0c_to_gm(scratch_fn + static_cast<uint64_t>(c) * 32u, l0c_tile, static_cast<uint32_t>(M), 32u, 20u * 32u);
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    }
    if (do_barrier_wake) {
        pipe_barrier(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_FIX, 13);
        asc_sync_inter_wait(PIPE_FIX, 13);
        const uint32_t sk_end = (Shape::cores == 32u && sk_base_bid == 30u) ? 32u : (sk_base_bid + 3u);
        if (bid >= sk_base_bid && bid < sk_end) {
            set_intra_block(PIPE_FIX, 0, 13);
            set_intra_block(PIPE_FIX, 1, 13);
        }
    }
}

__aicore__ __forceinline__ void publish_res_hc(bool ub2l1_hc, uint32_t bid, uint32_t sub, int32_t M,
                                               __gm__ bfloat16_t *r_packed) {
    auto *live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
    if (ub2l1_hc) {
        auto *dst = reinterpret_cast<__cbuf__ uint8_t *>(L1Map::hc_a.offset + sub * 16384u);
        for (int32_t m = 0; m < M; ++m) {
            asc_copy_ub2l1(dst + m * 32, live + m * 512, 32, 1, 0, 15);
        }
        pipe_barrier(PIPE_MTE3);
        set_intra_block(PIPE_MTE3, sub, 15);
    } else {
        asc_copy_ub2gm_align(r_packed + (bid - kFirstStripeBlock) * M * 1024u + sub * 512u, live,
                             static_cast<uint16_t>(M), 1024u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 2048u,
                             1024u);
        pipe_barrier(PIPE_MTE3);
        set_intra_block(PIPE_MTE3, sub, 15);
    }
}

} // namespace dsv41::draft
