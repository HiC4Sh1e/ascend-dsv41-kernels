#pragma once

template <int h, bool Masked>
__simd_callee__ __forceinline__ void softmax_head(__ubuf__ float *ub_s, __ubuf__ bfloat16_t *ub_p_bf16,
                                                  vector_uint32_t z_u32, vector_bool m32, vector_bool m16,
                                                  vector_float neg, vector_bool v0, vector_bool v1,
                                                  vector_float &maximum, vector_float &sum) {
    vector_float s0, s1;
    asc_loadalign(s0, ub_s + h * 128 + 0);
    asc_loadalign(s1, ub_s + h * 128 + 64);
    asc_mul_scalar(s0, s0, kResSmScale, m32);
    asc_mul_scalar(s1, s1, kResSmScale, m32);
    if constexpr (Masked) {
        asc_select(s0, s0, neg, v0);
        asc_select(s1, s1, neg, v1);
    }
    vector_float vmax, rmax, bmax;
    asc_max(vmax, s0, s1, m32);
    asc_reduce_max(rmax, vmax, m32);
    asc_gather(bmax, rmax, z_u32);
    vector_float p0, p1, psum, rsum;
    asc_exp_sub(p0, s0, bmax, m32);
    asc_exp_sub(p1, s1, bmax, m32);
    asc_add(psum, p0, p1, m32);
    asc_reduce_sum(rsum, psum, m32);
    vector_bfloat16_t b0, b1;
    asc_float2bfloat16_rn(b0, p0, m32, ASC_POSITION_EVEN);
    asc_float2bfloat16_rn(b1, p1, m32, ASC_POSITION_EVEN);
    asc_deintlv(b0, b1, b0, b1);
    asc_storealign(ub_p_bf16 + h * 16, b0, 8, 0, m16);
    maximum = rmax;
    sum = rsum;
}

__simd_callee__ __forceinline__ void pack_heads(vector_float &v0, vector_float v1, vector_float v2, vector_float v3,
                                                vector_float v4, vector_float v5, vector_float v6, vector_float v7) {
    vector_float unused;
    asc_intlv(v0, unused, v0, v4);
    asc_intlv(v1, unused, v1, v5);
    asc_intlv(v2, unused, v2, v6);
    asc_intlv(v3, unused, v3, v7);
    asc_intlv(v0, unused, v0, v2);
    asc_intlv(v1, unused, v1, v3);
    asc_intlv(v0, unused, v0, v1);
}

template <int i>
__simd_callee__ __forceinline__ void merge_split(__ubuf__ bfloat16_t *ub_o_in, int32_t m, vector_float ew,
                                                 vector_uint32_t index, vector_bfloat16_t z_bf, vector_bool m32,
                                                 vector_float &acc0, vector_float &acc1) {
    vector_float w0;
    vector_bfloat16_t ob;
    vector_float o0, o1;
    asc_gather(w0, ew, index);
    asc_loadalign(ob, ub_o_in + (m * 5 + i) * 128);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(o0), reinterpret_cast<vector_bfloat16_t &>(o1), z_bf, ob);
    asc_mula(acc0, w0, o0, m32);
    asc_mula(acc1, w0, o1, m32);
}

__simd_vf__ __forceinline__ void vf_res_mla_softmax_8x128(__ubuf__ float *ub_s, __ubuf__ bfloat16_t *ub_p_bf16,
                                                          __ubuf__ float *ub_ml_tmp, int32_t tile_rows) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint32_t z_u32;
    asc_duplicate_scalar(z_u32, 0u, m32);
    vector_float v_neg;
    asc_duplicate_scalar(v_neg, kResNegLarge, m32);
    vector_int32_t lane, lane_hi;
    asc_arange(lane, 0);
    asc_add_scalar(lane_hi, lane, 64, m32);
    vector_bool mv0, mv1;
    asc_lt_scalar(mv0, lane, tile_rows, m32);
    asc_lt_scalar(mv1, lane_hi, tile_rows, m32);

#pragma unroll 1
    for (int32_t h = 0; h < 8; ++h) {
        vector_float s0, s1;
        asc_loadalign(s0, ub_s + h * 128 + 0);
        asc_loadalign(s1, ub_s + h * 128 + 64);
        asc_mul_scalar(s0, s0, kResSmScale, m32);
        asc_mul_scalar(s1, s1, kResSmScale, m32);
        asc_select(s0, s0, v_neg, mv0);
        asc_select(s1, s1, v_neg, mv1);
        vector_float vmax, rmax, bmax;
        asc_max(vmax, s0, s1, m32);
        asc_reduce_max(rmax, vmax, m32);
        asc_gather(bmax, rmax, z_u32);
        vector_float p0, p1, psum, rsum;
        asc_exp_sub(p0, s0, bmax, m32);
        asc_exp_sub(p1, s1, bmax, m32);
        asc_add(psum, p0, p1, m32);
        asc_reduce_sum(rsum, psum, m32);
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, p0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, p1, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_storealign(ub_p_bf16 + h * 128, b0, m16);
        asc_storealign_1st(ub_ml_tmp + h * 2, rmax);
        asc_storealign_1st(ub_ml_tmp + h * 2 + 1, rsum);
    }
}

__simd_vf__ __forceinline__ void vf_res_mla_softmax_8x128_nz(__ubuf__ float *ub_s, __ubuf__ bfloat16_t *ub_p_bf16,
                                                             __ubuf__ float *ub_ml_tmp) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint32_t z_u32;
    asc_duplicate_scalar(z_u32, 0u, m32);
    vector_float mx0, mx1, mx2, mx3, mx4, mx5, mx6, mx7;
    vector_float sm0, sm1, sm2, sm3, sm4, sm5, sm6, sm7;
    // Each reduction defines lane zero. Interleave only the low halves.
    softmax_head<0, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx0, sm0);
    softmax_head<1, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx1, sm1);
    softmax_head<2, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx2, sm2);
    softmax_head<3, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx3, sm3);
    softmax_head<4, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx4, sm4);
    softmax_head<5, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx5, sm5);
    softmax_head<6, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx6, sm6);
    softmax_head<7, false>(ub_s, ub_p_bf16, z_u32, m32, m16, vector_float{}, m32, m32, mx7, sm7);
    vector_float unused, pairs;
    pack_heads(mx0, mx1, mx2, mx3, mx4, mx5, mx6, mx7);
    pack_heads(sm0, sm1, sm2, sm3, sm4, sm5, sm6, sm7);
    asc_intlv(pairs, unused, mx0, sm0);
    asc_storealign(ub_ml_tmp, pairs, asc_create_mask_b32(PAT_VL16));
}

__simd_vf__ __forceinline__ void vf_masked_softmax(__ubuf__ float *ub_s, __ubuf__ bfloat16_t *ub_p_bf16,
                                                   __ubuf__ float *ub_ml_tmp, int32_t lo, int32_t hi) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint32_t z_u32;
    asc_duplicate_scalar(z_u32, 0u, m32);
    vector_float mx0, mx1, mx2, mx3, mx4, mx5, mx6, mx7;
    vector_float sm0, sm1, sm2, sm3, sm4, sm5, sm6, sm7;
    // Each reduction defines lane zero. Interleave only the low halves.
    vector_int32_t lane, upper;
    vector_bool v0, v1, l0, l1, r0, r1;
    vector_float neg;
    asc_arange(lane, 0);
    asc_add_scalar(upper, lane, 64, m32);
    asc_duplicate_scalar(neg, -1e30f, m32);
    asc_ge_scalar(l0, lane, lo, m32);
    asc_lt_scalar(r0, lane, hi, m32);
    asc_ge_scalar(l1, upper, lo, m32);
    asc_lt_scalar(r1, upper, hi, m32);
    asc_and(v0, l0, r0, m32);
    asc_and(v1, l1, r1, m32);
    softmax_head<0, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx0, sm0);
    softmax_head<1, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx1, sm1);
    softmax_head<2, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx2, sm2);
    softmax_head<3, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx3, sm3);
    softmax_head<4, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx4, sm4);
    softmax_head<5, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx5, sm5);
    softmax_head<6, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx6, sm6);
    softmax_head<7, true>(ub_s, ub_p_bf16, z_u32, m32, m16, neg, v0, v1, mx7, sm7);
    vector_float unused, pairs;
    pack_heads(mx0, mx1, mx2, mx3, mx4, mx5, mx6, mx7);
    pack_heads(sm0, sm1, sm2, sm3, sm4, sm5, sm6, sm7);
    asc_intlv(pairs, unused, mx0, sm0);
    asc_storealign(ub_ml_tmp, pairs, asc_create_mask_b32(PAT_VL16));
}

template <bool Fast>
__simd_vf__ __forceinline__ void vf_res_mla_merge_fp8(__ubuf__ bfloat16_t *ub_o_in, __ubuf__ float *raw, int32_t head,
                                                      float sink, __ubuf__ float *ub_cs_in, __ubuf__ uint8_t *ub_q_out,
                                                      __ubuf__ int16_t *ub_sfo, int32_t M, int32_t n_splits,
                                                      int32_t do_inv_rope) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m8 = asc_create_mask_b8(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m32);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    vector_uint32_t z_u32;
    asc_duplicate_scalar(z_u32, 0u, m32);
    vector_int16_t lane_i16;
    asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t &>(lane_i16);
    vector_uint16_t v_7fff, v254_16, v_15, lane_mod16, v_sf_16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m16);
    asc_duplicate_scalar(v_15, static_cast<uint16_t>(Cfg::bm - 1u), m16);
    asc_duplicate_scalar(v_sf_16, static_cast<uint16_t>(0u), m16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m16);
    vector_uint16_t idx_01 = asc_shiftright_scalar(lane16, static_cast<uint16_t>((Cfg::bm == 32u) ? 5u : 4u), m16);
    asc_and(lane_mod16, lane16, v_15, m16);
    vector_bool m32_b16 = Cfg::wide_mask ? asc_create_mask_b16(PAT_VL64) : asc_create_mask_b16(PAT_VL32);

    vector_int32_t lane, mask1, swap_i, bit0, c_idx, s_idx;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask1, 1, m32);
    asc_xor(swap_i, lane, mask1, m32);
    asc_and(bit0, lane, mask1, m32);
    vector_bool m_even, m_sp;
    asc_eq_scalar(m_even, bit0, 0, m32);
    asc_le_scalar(m_sp, lane, n_splits, m32);
    asc_shiftright_scalar(c_idx, lane, 1, m32);
    asc_add_scalar(s_idx, c_idx, 32, m32);
    vector_float v_neg, v_zero, v_one, v_pos1, v_neg1, sign_v;
    asc_duplicate_scalar(v_neg, kResNegLarge, m32);
    asc_duplicate_scalar(v_zero, 0.0f, m32);
    asc_duplicate_scalar(v_one, 1.0f, m32);
    asc_duplicate_scalar(v_pos1, 1.0f, m32);
    asc_duplicate_scalar(v_neg1, -1.0f, m32);
    asc_select(sign_v, v_pos1, v_neg1, m_even);

    vector_int32_t idx, zero_i;
    vector_bool in_range, sink_lane;
    asc_lt_scalar(in_range, lane, M * n_splits, m32);
    asc_eq_scalar(sink_lane, lane, n_splits, m32);
    asc_duplicate_scalar(zero_i, 0, m32);
    asc_select(idx, lane, zero_i, in_range);
    asc_shiftleft_scalar(idx, idx, 4, m32);
    asc_add_scalar(idx, idx, head * 2, m32);
    vector_float maxima = asc_gather(raw, reinterpret_cast<vector_uint32_t &>(idx), m32);
    asc_add_scalar(idx, idx, 1, m32);
    vector_float sums = asc_gather(raw, reinterpret_cast<vector_uint32_t &>(idx), m32);
    vector_float sink_vec;
    asc_duplicate_scalar(sink_vec, sink, m32);
    vector_uint32_t sp1, sp2, sp3, sp4;
    if constexpr (Fast) {
        asc_duplicate_scalar(sp1, 1u, m32);
        asc_duplicate_scalar(sp2, 2u, m32);
        asc_duplicate_scalar(sp3, 3u, m32);
        asc_duplicate_scalar(sp4, 4u, m32);
    }
    vector_int32_t split_lane;
    asc_min_scalar(split_lane, lane, n_splits - 1, m32);
#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        vector_float mv, lv, rmax, gmax, ew, wlv, lsum, inv_l;
        vector_int32_t at;
        asc_add_scalar(at, split_lane, m * n_splits, m32);
        asc_gather(mv, maxima, reinterpret_cast<vector_uint32_t &>(at));
        asc_gather(lv, sums, reinterpret_cast<vector_uint32_t &>(at));
        asc_select(mv, sink_vec, mv, sink_lane);
        asc_select(lv, v_one, lv, sink_lane);
        asc_select(mv, mv, v_neg, m_sp);
        asc_select(lv, lv, v_zero, m_sp);
        asc_reduce_max(rmax, mv, m32);
        asc_gather(gmax, rmax, z_u32);
        asc_exp_sub(ew, mv, gmax, m32);
        asc_mul(wlv, ew, lv, m32);
        asc_reduce_sum(lsum, wlv, m32);
        asc_gather(lsum, lsum, z_u32);
        asc_div(inv_l, v_one, lsum, m32);
        asc_mul(ew, ew, inv_l, m32);

        vector_float acc0, acc1, w0;
        asc_duplicate_scalar(acc0, 0.0f, m32);
        asc_duplicate_scalar(acc1, 0.0f, m32);
        if (n_splits == 1) {
            vector_bfloat16_t ob;
            vector_float o0, o1;
            asc_gather(w0, ew, z_u32);
            asc_loadalign(ob, ub_o_in + m * 5 * 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t &>(o0), reinterpret_cast<vector_bfloat16_t &>(o1), z_bf, ob);
            asc_mula(acc0, w0, o0, m32);
            asc_mula(acc1, w0, o1, m32);
        } else if constexpr (Fast) {
            merge_split<0>(ub_o_in, m, ew, z_u32, z_bf, m32, acc0, acc1);
            merge_split<1>(ub_o_in, m, ew, sp1, z_bf, m32, acc0, acc1);
            merge_split<2>(ub_o_in, m, ew, sp2, z_bf, m32, acc0, acc1);
            merge_split<3>(ub_o_in, m, ew, sp3, z_bf, m32, acc0, acc1);
            merge_split<4>(ub_o_in, m, ew, sp4, z_bf, m32, acc0, acc1);
        } else {
#pragma unroll 1
            for (int32_t sp = 0; sp < n_splits; ++sp) {
                vector_int32_t spi;
                asc_duplicate_scalar(spi, sp, m32);
                asc_gather(w0, ew, reinterpret_cast<vector_uint32_t &>(spi));
                vector_bfloat16_t ob;
                vector_float o0, o1;
                asc_loadalign(ob, ub_o_in + (m * 5 + sp) * 128);
                asc_intlv(reinterpret_cast<vector_bfloat16_t &>(o0), reinterpret_cast<vector_bfloat16_t &>(o1), z_bf,
                          ob);
                asc_mula(acc0, w0, o0, m32);
                asc_mula(acc1, w0, o1, m32);
            }
        }
        if (do_inv_rope) {
            vector_float cs_raw, cv, sv, sw, t0, t1;
            asc_loadalign(cs_raw, ub_cs_in + m * 64);
            asc_gather(cv, cs_raw, reinterpret_cast<vector_uint32_t &>(c_idx));
            asc_gather(sv, cs_raw, reinterpret_cast<vector_uint32_t &>(s_idx));
            asc_gather(sw, acc1, reinterpret_cast<vector_uint32_t &>(swap_i));
            asc_mul(t0, acc1, cv, m32);
            asc_mul(t1, sw, sv, m32);
            asc_mul(t1, t1, sign_v, m32);
            asc_add(acc1, t0, t1, m32);
        }
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, acc0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, acc1, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(acc0), reinterpret_cast<vector_bfloat16_t &>(acc1), z_bf, b0);

        vector_uint16_t p16, p16_brc;
        vector_float iu0, iu1;
        ep8_bf16_b32_scales<0x03E1u, 0x0461u>(b0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
        asc_gather(p16_brc, p16, idx_01);
        vector_bool ms;
        asc_eq_scalar(ms, lane_mod16, static_cast<uint16_t>(m), m16);
        asc_and(ms, ms, m32_b16, m16);
        asc_select(v_sf_16, p16_brc, v_sf_16, ms);
        asc_mul(acc0, acc0, iu0, m32);
        asc_mul(acc1, acc1, iu1, m32);
        vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(acc0, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(acc1, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t e01, out_u8, tmp;
        asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
        asc_deintlv(out_u8, tmp, e01, e01);
        asc_storealign(ub_q_out + m * 256, out_u8, m8);
    }
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t *>(ub_sfo), v_sf_16, m16);
}
