#pragma once

#include "../device.hpp"

namespace dsv41::draft {

// Apply the routing bias for selection and preserve the original scores for expert weights.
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

__simd_vf__ __forceinline__ void vf_gate_score_and_topk_128(__ubuf__ float *ub_logits, __ubuf__ float *ub_bias,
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
    vector_float vs0, vs1, vb0, vb1;
    score_chunk<0>(ub_logits, ub_bias, m32, v_zero, v_one, vs0, vb0);
    score_chunk<1>(ub_logits, ub_bias, m32, v_zero, v_one, vs1, vb1);
#pragma unroll 1
    for (int32_t k = 0; k < topk; ++k) {
        vector_float v_best_v = vb0;
        vector_int32_t v_best_i = v_lane, ic1;
        vector_bool mgt;
        asc_add_scalar(ic1, v_lane, 64, m32);
        asc_gt(mgt, vb1, v_best_v, m32);
        asc_select(v_best_v, vb1, v_best_v, mgt);
        asc_select(v_best_i, ic1, v_best_i, mgt);
        vector_float r_max;
        vector_bool m_eq, mk, mh0, mh1;
        vector_int32_t v_cand, r_min;
        asc_reduce_max(r_max, v_best_v, m32);
        asc_duplicate(r_max, r_max, m32);
        asc_eq(m_eq, v_best_v, r_max, m32);
        asc_select(v_cand, v_best_i, v_inf_i, m_eq);
        asc_reduce_min(r_min, v_cand, m32);
        asc_duplicate(r_min, r_min, m32);
        vector_float v_pick_sc = v_zero;
        asc_eq(mh0, v_lane, r_min, m32);
        asc_select(v_pick_sc, vs0, v_pick_sc, mh0);
        asc_select(vb0, v_neg, vb0, mh0);
        asc_eq(mh1, ic1, r_min, m32);
        asc_select(v_pick_sc, vs1, v_pick_sc, mh1);
        asc_select(vb1, v_neg, vb1, mh1);
        asc_reduce_max(v_pick_sc, v_pick_sc, m32);
        asc_duplicate(v_pick_sc, v_pick_sc, m32);
        asc_eq_scalar(mk, v_lane, k, m32);
        asc_select(v_win_ids, r_min, v_win_ids, mk);
        asc_select(v_win_w, v_pick_sc, v_win_w, mk);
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

} // namespace dsv41::draft
