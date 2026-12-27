#pragma once

template <uint32_t Base = 0u>
__simd_vf__ __forceinline__ void vf_res_sinkhorn_pack_row(int32_t row, int32_t num_sinkhorn_iters) {
    __ubuf__ float *ub_partials = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::partials.offset);
    __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::squares.offset);
    __ubuf__ float *ub_scale = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::scale.offset);
    __ubuf__ float *ub_base = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::base.offset);
    __ubuf__ float *ub_pack_out = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::output.offset);
    vector_float packed;
    __ubuf__ float *ub_params = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::parameters.offset);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);

    vector_float sq_v;
    asc_loadalign(sq_v, ub_all_sq);
#pragma unroll 4
    for (int32_t i = 1; i < 40; ++i) {
        vector_float v;
        asc_loadalign(v, ub_all_sq + i * 64);
        asc_add(sq_v, sq_v, v, m32);
    }
    vector_int32_t lane_idx, sh32, r_idx;
    asc_arange(lane_idx, 0);
    asc_add_scalar(sh32, lane_idx, 32, m32);
    asc_duplicate_scalar(r_idx, 32 + row, m32);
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
        // comb repeats every 16 lanes. Rotate by eight so lane 8 holds comb[0].
        vector_float shifted;
        asc_gather(shifted, comb_v, csw2);
        asc_select(packed, packed, shifted, asc_create_mask_b32(PAT_VL8));
        asc_storealign(ub_pack_out, packed, m32);
    }
}

template <int Chunk>
__simd_callee__ __forceinline__ void score_chunk(__ubuf__ float *ub_logits, __ubuf__ float *ub_bias, vector_bool m32,
                                                 vector_float v_zero, vector_float v_one, vector_float &score,
                                                 vector_float &biased) {
    vector_float _x, _ax, _pos, _e, _sp, _b;
    asc_loadalign(_x, ub_logits + Chunk * 64);
    asc_abs(_ax, _x, m32);
    asc_max(_pos, _x, v_zero, m32);
    asc_exp_sub(_e, v_zero, _ax, m32);
    asc_add(_e, _e, v_one, m32);
    asc_ln(_sp, _e, m32);
    asc_add(_sp, _sp, _pos, m32);
    asc_sqrt(score, _sp, m32);
    asc_loadalign(_b, ub_bias + Chunk * 64);
    asc_add(biased, score, _b, m32);
}

__simd_vf__ __forceinline__ void vf_res_gate_score_and_topk(__ubuf__ float *ub_logits, __ubuf__ float *ub_bias,
                                                            __ubuf__ int32_t *ub_ids, __ubuf__ float *ub_w,
                                                            int32_t topk) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_float v_zero, v_one, v_neg, v_15;
    asc_duplicate_scalar(v_zero, 0.0f, m32);
    asc_duplicate_scalar(v_one, 1.0f, m32);
    asc_duplicate_scalar(v_neg, -1e30f, m32);
    asc_duplicate_scalar(v_15, 1.5f, m32);
    vector_int32_t v_lane, v_inf_i, v_win_ids;
    vector_float v_win_w;
    asc_arange(v_lane, 0);
    asc_duplicate_scalar(v_inf_i, 999999, m32);
    asc_duplicate_scalar(v_win_ids, 0, m32);
    asc_duplicate_scalar(v_win_w, 0.0f, m32);

    {
        vector_float vs0, vs1, vs2, vs3, vs4, vs5;
        vector_float vb0, vb1, vb2, vb3, vb4, vb5;
        score_chunk<0>(ub_logits, ub_bias, m32, v_zero, v_one, vs0, vb0);
        score_chunk<1>(ub_logits, ub_bias, m32, v_zero, v_one, vs1, vb1);
        score_chunk<2>(ub_logits, ub_bias, m32, v_zero, v_one, vs2, vb2);
        score_chunk<3>(ub_logits, ub_bias, m32, v_zero, v_one, vs3, vb3);
        score_chunk<4>(ub_logits, ub_bias, m32, v_zero, v_one, vs4, vb4);
        score_chunk<5>(ub_logits, ub_bias, m32, v_zero, v_one, vs5, vb5);
        vector_int32_t v_id1, v_id2, v_id3, v_id4, v_id5;
        vector_uint32_t v_mask63;
        asc_add_scalar(v_id1, v_lane, 64, m32);
        asc_add_scalar(v_id2, v_lane, 128, m32);
        asc_add_scalar(v_id3, v_lane, 192, m32);
        asc_add_scalar(v_id4, v_lane, 256, m32);
        asc_add_scalar(v_id5, v_lane, 320, m32);
        asc_duplicate_scalar(v_mask63, 63u, m32);

#pragma unroll 1
        for (int32_t k = 0; k < topk; ++k) {
            vector_bool m01, m23, m45, m0123, m_all;
            vector_float v01, v23, v45, v0123, v_best_v;
            vector_int32_t i01, i23, i45, i0123, v_best_i;
            asc_gt(m01, vb1, vb0, m32);
            asc_select(v01, vb1, vb0, m01);
            asc_select(i01, v_id1, v_lane, m01);
            asc_gt(m23, vb3, vb2, m32);
            asc_select(v23, vb3, vb2, m23);
            asc_select(i23, v_id3, v_id2, m23);
            asc_gt(m45, vb5, vb4, m32);
            asc_select(v45, vb5, vb4, m45);
            asc_select(i45, v_id5, v_id4, m45);
            asc_gt(m0123, v23, v01, m32);
            asc_select(v0123, v23, v01, m0123);
            asc_select(i0123, i23, i01, m0123);
            asc_gt(m_all, v45, v0123, m32);
            asc_select(v_best_v, v45, v0123, m_all);
            asc_select(v_best_i, i45, i0123, m_all);
            vector_float r_max;
            vector_bool m_eq, mk, mh;
            vector_int32_t v_cand, r_min;
            asc_reduce_max(r_max, v_best_v, m32);
            asc_duplicate(r_max, r_max, m32);
            asc_eq(m_eq, v_best_v, r_max, m32);
            asc_select(v_cand, v_best_i, v_inf_i, m_eq);
            asc_reduce_min(r_min, v_cand, m32);
            asc_duplicate(r_min, r_min, m32);
            asc_eq(mh, v_lane, r_min, m32);
            asc_select(vb0, v_neg, vb0, mh);
            asc_eq(mh, v_id1, r_min, m32);
            asc_select(vb1, v_neg, vb1, mh);
            asc_eq(mh, v_id2, r_min, m32);
            asc_select(vb2, v_neg, vb2, mh);
            asc_eq(mh, v_id3, r_min, m32);
            asc_select(vb3, v_neg, vb3, mh);
            asc_eq(mh, v_id4, r_min, m32);
            asc_select(vb4, v_neg, vb4, mh);
            asc_eq(mh, v_id5, r_min, m32);
            asc_select(vb5, v_neg, vb5, mh);
            asc_eq_scalar(mk, v_lane, k, m32);
            asc_select(v_win_ids, r_min, v_win_ids, mk);
        }
        {
            vector_uint32_t u_ids = reinterpret_cast<vector_uint32_t &>(v_win_ids);
            vector_uint32_t u_lane, u_chk;
            asc_and(u_lane, u_ids, v_mask63, m32);
            asc_shiftright_scalar(u_chk, u_ids, 6u, m32);
            vector_float g0, g1, g2, g3, g4, g5, picked;
            asc_gather(g0, vs0, u_lane);
            asc_gather(g1, vs1, u_lane);
            asc_gather(g2, vs2, u_lane);
            asc_gather(g3, vs3, u_lane);
            asc_gather(g4, vs4, u_lane);
            asc_gather(g5, vs5, u_lane);
            vector_bool mc, m_valid;
            picked = g0;
            asc_eq_scalar(mc, u_chk, 1u, m32);
            asc_select(picked, g1, picked, mc);
            asc_eq_scalar(mc, u_chk, 2u, m32);
            asc_select(picked, g2, picked, mc);
            asc_eq_scalar(mc, u_chk, 3u, m32);
            asc_select(picked, g3, picked, mc);
            asc_eq_scalar(mc, u_chk, 4u, m32);
            asc_select(picked, g4, picked, mc);
            asc_eq_scalar(mc, u_chk, 5u, m32);
            asc_select(picked, g5, picked, mc);
            asc_le_scalar(m_valid, v_lane, topk - 1, m32);
            asc_select(v_win_w, picked, v_zero, m_valid);
        }
    }

    vector_float v_sum, v_inv;
    asc_reduce_sum(v_sum, v_win_w, m32);
    asc_duplicate(v_sum, v_sum, m32);
    asc_add_scalar(v_sum, v_sum, 1e-20f, m32);
    asc_div(v_inv, v_15, v_sum, m32);
    asc_mul(v_win_w, v_win_w, v_inv, m32);
    asc_storealign(ub_ids, v_win_ids, m32);
    asc_storealign(ub_w, v_win_w, m32);
}

// Helper: execute 6-row Sinkhorn on 3 idle blocks -> writes packed coeff [M, 32] FP32 in 128B DMA.
