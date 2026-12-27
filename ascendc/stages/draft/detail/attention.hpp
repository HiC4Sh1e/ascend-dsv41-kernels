#pragma once

#include "../device.hpp"

namespace dsv41::draft {

template <int h>
__simd_callee__ __forceinline__ void softmax_head(__ubuf__ float *ub_s, __ubuf__ bfloat16_t *ub_p_bf16,
                                                  vector_uint32_t z_u32, vector_bool m32, vector_bool m16,
                                                  vector_float neg, vector_bool v0, vector_bool v1,
                                                  vector_float &maximum, vector_float &sum) {
    vector_float s0, s1;
    asc_loadalign(s0, ub_s + h * 128 + 0);
    asc_loadalign(s1, ub_s + h * 128 + 64);
    asc_mul_scalar(s0, s0, kSmScale, m32);
    asc_mul_scalar(s1, s1, kSmScale, m32);
    {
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
    asc_storealign(ub_p_bf16 + h * 128, b0, m16);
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

__simd_vf__ __forceinline__ void vf_mla_softmax_8x128_nz(__ubuf__ float *ub_s, __ubuf__ bfloat16_t *ub_p_bf16,
                                                         __ubuf__ float *ub_ml_tmp, int32_t valid_count) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint32_t z_u32;
    asc_duplicate_scalar(z_u32, 0u, m32);
    vector_float mx0, mx1, mx2, mx3, mx4, mx5, mx6, mx7;
    vector_float sm0, sm1, sm2, sm3, sm4, sm5, sm6, sm7;
    vector_int32_t lane, high_lane, valid_k;
    vector_bool keep_lo, keep_hi;
    vector_float negative;
    asc_arange(lane, 0);
    asc_add_scalar(high_lane, lane, 64, m32);
    asc_duplicate_scalar(valid_k, valid_count, m32);
    asc_duplicate_scalar(negative, -1e30f, m32);
    asc_lt(keep_lo, lane, valid_k, m32);
    asc_lt(keep_hi, high_lane, valid_k, m32);
    softmax_head<0>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx0, sm0);
    softmax_head<1>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx1, sm1);
    softmax_head<2>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx2, sm2);
    softmax_head<3>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx3, sm3);
    softmax_head<4>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx4, sm4);
    softmax_head<5>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx5, sm5);
    softmax_head<6>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx6, sm6);
    softmax_head<7>(ub_s, ub_p_bf16, z_u32, m32, m16, negative, keep_lo, keep_hi, mx7, sm7);
    vector_float unused, pairs;
    pack_heads(mx0, mx1, mx2, mx3, mx4, mx5, mx6, mx7);
    pack_heads(sm0, sm1, sm2, sm3, sm4, sm5, sm6, sm7);
    asc_intlv(pairs, unused, mx0, sm0);
    asc_storealign(ub_ml_tmp, pairs, asc_create_mask_b32(PAT_VL16));
}
// SWA MLA Merge -> Direct MXFP8 ([M, 128] per worker, stored at ub_q_out + m * 256)
__simd_vf__ __forceinline__ void vf_mla_merge_fp8(__ubuf__ bfloat16_t *ub_o_in, __ubuf__ float *raw, int32_t head,
                                                  float sink, __ubuf__ float *ub_cs_in, __ubuf__ uint8_t *ub_q_out,
                                                  __ubuf__ int16_t *ub_sfo, int32_t M, int32_t do_inv_rope) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m8 = asc_create_mask_b8(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m32);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    vector_uint32_t z_u32, v_254, v_32, v_sf_u32;
    asc_duplicate_scalar(z_u32, 0u, m32);
    asc_duplicate_scalar(v_254, 254u, m32);
    asc_duplicate_scalar(v_32, 32u, m32);
    asc_duplicate_scalar(v_sf_u32, 0u, m32);
    vector_int32_t lane, mask1, swap_i, bit0, c_idx, s_idx;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask1, 1, m32);
    asc_xor(swap_i, lane, mask1, m32);
    asc_and(bit0, lane, mask1, m32);
    vector_bool m_even, m_sp;
    asc_eq_scalar(m_even, bit0, 0, m32);
    asc_le_scalar(m_sp, lane, 2, m32);
    asc_shiftright_scalar(c_idx, lane, 1, m32);
    asc_add_scalar(s_idx, c_idx, 32, m32);
    vector_float v_neg, v_zero, v_one, v_pos1, v_neg1, sign_v;
    asc_duplicate_scalar(v_neg, kNegLarge, m32);
    asc_duplicate_scalar(v_zero, 0.0f, m32);
    asc_duplicate_scalar(v_one, 1.0f, m32);
    asc_duplicate_scalar(v_pos1, 1.0f, m32);
    asc_duplicate_scalar(v_neg1, -1.0f, m32);
    asc_select(sign_v, v_pos1, v_neg1, m_even);
    vector_int32_t idx, zero_i;
    vector_bool in_range, sink_lane;
    asc_lt_scalar(in_range, lane, M * 2, m32);
    asc_eq_scalar(sink_lane, lane, 2, m32);
    asc_duplicate_scalar(zero_i, 0, m32);
    asc_select(idx, lane, zero_i, in_range);
    asc_shiftleft_scalar(idx, idx, 4, m32);
    asc_add_scalar(idx, idx, head * 2, m32);
    vector_float maxima = asc_gather(raw, reinterpret_cast<vector_uint32_t &>(idx), m32);
    asc_add_scalar(idx, idx, 1, m32);
    vector_float sums = asc_gather(raw, reinterpret_cast<vector_uint32_t &>(idx), m32);
    vector_float sink_vec;
    asc_duplicate_scalar(sink_vec, sink, m32);
#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        vector_float mv, lv, rmax, gmax, ew, wlv, lsum, inv_l;
        vector_int32_t at;
        asc_add_scalar(at, bit0, m * 2, m32);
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
        vector_bfloat16_t ob;
        vector_float o0, o1;
        asc_gather(w0, ew, z_u32);
        asc_loadalign(ob, ub_o_in + m * 2 * 128);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(o0), reinterpret_cast<vector_bfloat16_t &>(o1), z_bf, ob);
        asc_mula(acc0, w0, o0, m32);
        asc_mula(acc1, w0, o1, m32);
        vector_uint32_t second;
        asc_duplicate_scalar(second, 1u, m32);
        asc_gather(w0, ew, second);
        asc_loadalign(ob, ub_o_in + (m * 2 + 1) * 128);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(o0), reinterpret_cast<vector_bfloat16_t &>(o1), z_bf, ob);
        asc_mula(acc0, w0, o0, m32);
        asc_mula(acc1, w0, o1, m32);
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
        vector_float a0, a1, r0, r1, r2, r3, am0, am1;
        asc_abs(a0, acc0, m32);
        asc_abs(a1, acc1, m32);
        asc_reduce_max(r0, a0, m_lo);
        asc_gather(r0, r0, z_u32);
        asc_reduce_max(r1, a0, m_hi);
        asc_gather(r1, r1, z_u32);
        asc_reduce_max(r2, a1, m_lo);
        asc_gather(r2, r2, z_u32);
        asc_reduce_max(r3, a1, m_hi);
        asc_gather(r3, r3, z_u32);
        asc_select(am0, r0, r1, m_lo);
        asc_select(am1, r2, r3, m_lo);
        vector_uint32_t u0 = reinterpret_cast<vector_uint32_t &>(am0);
        vector_uint32_t u1 = reinterpret_cast<vector_uint32_t &>(am1);
        asc_max_scalar(u0, u0, kSF8MinPlus, m32);
        asc_max_scalar(u1, u1, kSF8MinPlus, m32);
        asc_add_scalar(u0, u0, static_cast<uint32_t>(-kSF8Offset), m32);
        asc_add_scalar(u1, u1, static_cast<uint32_t>(-kSF8Offset), m32);
        asc_shiftright_scalar(u0, u0, 23u, m32);
        asc_shiftright_scalar(u1, u1, 23u, m32);
        asc_min(u0, u0, v_254, m32);
        asc_min(u1, u1, v_254, m32);
        vector_uint32_t l0, h0, l1, h1, p0, p1;
        asc_gather(l0, u0, z_u32);
        asc_gather(h0, u0, v_32);
        asc_shiftleft_scalar(h0, h0, 8u, m32);
        asc_or(p0, l0, h0, m32);
        asc_gather(l1, u1, z_u32);
        asc_gather(h1, u1, v_32);
        asc_shiftleft_scalar(h1, h1, 8u, m32);
        asc_or(p1, l1, h1, m32);
        vector_bool ms;
        asc_eq_scalar(ms, lane, m, m32);
        asc_select(v_sf_u32, p0, v_sf_u32, ms);
        asc_eq_scalar(ms, lane, static_cast<int32_t>(Shape::bm) + m, m32);
        asc_select(v_sf_u32, p1, v_sf_u32, ms);
        vector_uint32_t iu0, iu1;
        asc_sub(iu0, v_254, u0, m32);
        asc_shiftleft_scalar(iu0, iu0, 23u, m32);
        asc_sub(iu1, v_254, u1, m32);
        asc_shiftleft_scalar(iu1, iu1, 23u, m32);
        asc_mul(acc0, acc0, reinterpret_cast<vector_float &>(iu0), m32);
        asc_mul(acc1, acc1, reinterpret_cast<vector_float &>(iu1), m32);
        vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(acc0, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(acc1, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t e01, out_u8, tmp;
        asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
        asc_deintlv(out_u8, tmp, e01, e01);
        asc_storealign(ub_q_out + m * 256, out_u8, m8);
    }
    vector_uint16_t sf_ev, sf_od;
    asc_deintlv(sf_ev, sf_od, reinterpret_cast<vector_uint16_t &>(v_sf_u32),
                reinterpret_cast<vector_uint16_t &>(v_sf_u32));
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t *>(ub_sfo), sf_ev, m16);
}

} // namespace dsv41::draft
