#pragma once

#include "../device.hpp"

namespace dsv41::draft {

// The reduction order follows the producer tile layout. Keep FP32 partials until the final scale.
template <int N>
__simd_callee__ __forceinline__ vector_float inv_rms(__ubuf__ float *ub_all_sq, float eps, float inv_dim) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    if constexpr (N == 10 || (N == 5 && Shape::bm == 32u)) {
        constexpr int32_t kV = (N == 10) ? 20 : 10;
        vector_float s;
        asc_loadalign(s, ub_all_sq);
#pragma unroll
        for (int32_t i = 1; i < kV; ++i) {
            vector_float v;
            asc_loadalign(v, ub_all_sq + i * 64);
            asc_add(s, s, v, m32);
        }
        vector_int32_t lane, sh32;
        asc_arange(lane, 0);
        asc_add_scalar(sh32, lane, 32, m32);
        vector_float hi, one;
        asc_gather(hi, s, reinterpret_cast<vector_uint32_t &>(sh32));
        asc_add(s, s, hi, m32);
        asc_mul_scalar(s, s, inv_dim, m32);
        asc_add_scalar(s, s, eps, m32);
        asc_sqrt(s, s, m32);
        asc_duplicate_scalar(one, 1.0f, m32);
        asc_div(s, one, s, m32);
        return s;
    }
    vector_float s;
    asc_loadalign(s, ub_all_sq);
#pragma unroll
    for (int32_t i = 1; i < N; ++i) {
        vector_float v;
        asc_loadalign(v, ub_all_sq + i * 64);
        asc_add(s, s, v, m32);
    }
    vector_int32_t lane, sh32, sh16;
    asc_arange(lane, 0);
    asc_add_scalar(sh32, lane, 32, m32);
    asc_add_scalar(sh16, lane, 16, m32);
    vector_float hi, one;
    asc_gather(hi, s, reinterpret_cast<vector_uint32_t &>(sh32));
    asc_add(s, s, hi, m32);
    asc_gather(hi, s, reinterpret_cast<vector_uint32_t &>(sh16));
    asc_add(s, s, hi, m32);
    asc_mul_scalar(s, s, inv_dim, m32);
    asc_add_scalar(s, s, eps, m32);
    asc_sqrt(s, s, m32);
    asc_duplicate_scalar(one, 1.0f, m32);
    asc_div(s, one, s, m32);
    return s;
}

__simd_vf__ __forceinline__ void vf_quant_fp8_mx64(__ubuf__ float *ub_in, __ubuf__ uint8_t *ub_q,
                                                   __ubuf__ int16_t *ub_sf, int32_t M) {
    vector_bool m_all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_b16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m_b8 = asc_create_mask_b8(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m_all);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m_b16);
    vector_uint32_t z_u32, v_254, v_32, v_sf_u32;
    vector_int32_t lane;
    asc_arange(lane, 0);
    asc_duplicate_scalar(z_u32, 0u, m_all);
    asc_duplicate_scalar(v_254, 254u, m_all);
    asc_duplicate_scalar(v_32, 32u, m_all);
    asc_duplicate_scalar(v_sf_u32, 0u, m_all);
#pragma unroll
    for (int32_t m = 0; m < static_cast<int32_t>(Shape::rows); m += 2) {
        if (m >= M) continue;
        int32_t m1 = (m + 1 < M) ? (m + 1) : m;
        vector_float v0, v1;
        asc_loadalign(v0, ub_in + m * 64);
        asc_loadalign(v1, ub_in + m1 * 64);
        vector_bfloat16_t rb0, rb1;
        asc_float2bfloat16_rn(rb0, v0, m_all, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(rb1, v1, m_all, ASC_POSITION_EVEN);
        asc_deintlv(rb0, rb1, rb0, rb1);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(v0), reinterpret_cast<vector_bfloat16_t &>(v1), z_bf, rb0);
        vector_float a0, a1, r0, r1, r2, r3, am0, am1;
        asc_abs(a0, v0, m_all);
        asc_abs(a1, v1, m_all);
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
        asc_max_scalar(u0, u0, kSF8MinPlus, m_all);
        asc_max_scalar(u1, u1, kSF8MinPlus, m_all);
        asc_add_scalar(u0, u0, static_cast<uint32_t>(-kSF8Offset), m_all);
        asc_add_scalar(u1, u1, static_cast<uint32_t>(-kSF8Offset), m_all);
        asc_shiftright_scalar(u0, u0, 23u, m_all);
        asc_shiftright_scalar(u1, u1, 23u, m_all);
        asc_min(u0, u0, v_254, m_all);
        asc_min(u1, u1, v_254, m_all);
        vector_uint32_t l0, h0, l1, h1, p0, p1;
        asc_gather(l0, u0, z_u32);
        asc_gather(h0, u0, v_32);
        asc_shiftleft_scalar(h0, h0, 8u, m_all);
        asc_or(p0, l0, h0, m_all);
        asc_gather(l1, u1, z_u32);
        asc_gather(h1, u1, v_32);
        asc_shiftleft_scalar(h1, h1, 8u, m_all);
        asc_or(p1, l1, h1, m_all);
        vector_bool ms;
        asc_eq_scalar(ms, lane, m, m_all);
        asc_select(v_sf_u32, p0, v_sf_u32, ms);
        if (m + 1 < M) {
            asc_eq_scalar(ms, lane, m1, m_all);
            asc_select(v_sf_u32, p1, v_sf_u32, ms);
        }
        vector_uint32_t iu0, iu1;
        asc_sub(iu0, v_254, u0, m_all);
        asc_shiftleft_scalar(iu0, iu0, 23u, m_all);
        asc_sub(iu1, v_254, u1, m_all);
        asc_shiftleft_scalar(iu1, iu1, 23u, m_all);
        asc_mul(v0, v0, reinterpret_cast<vector_float &>(iu0), m_all);
        asc_mul(v1, v1, reinterpret_cast<vector_float &>(iu1), m_all);
        vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(v0, m_all, ASC_DISPERSE_FIRST_QUARTER);
        vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(v1, m_all, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t e01, out_u8, tmp;
        asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
        asc_deintlv(out_u8, tmp, e01, e01);
        asc_storealign(ub_q + (m >> 1) * 256, out_u8, m_b8);
    }
    vector_uint16_t sf_ev, sf_od;
    asc_deintlv(sf_ev, sf_od, reinterpret_cast<vector_uint16_t &>(v_sf_u32),
                reinterpret_cast<vector_uint16_t &>(v_sf_u32));
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t *>(ub_sf), sf_ev, m_b16);
}

__simd_vf__ __forceinline__ void vf_swiglu_quant_fp8_mx64(__ubuf__ float *ub_w13, __ubuf__ float *ub_w,
                                                          __ubuf__ uint8_t *ub_q, __ubuf__ int16_t *ub_sf, int32_t M) {
    vector_bool m_all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_b16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m_b8 = asc_create_mask_b8(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m_all);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m_b16);
    vector_float v_zero, v_one, v_cmax, v_cmin;
    asc_duplicate_scalar(v_zero, 0.0f, m_all);
    asc_duplicate_scalar(v_one, 1.0f, m_all);
    asc_duplicate_scalar(v_cmax, 10.0f, m_all);
    asc_duplicate_scalar(v_cmin, -10.0f, m_all);
    vector_uint32_t z_u32, v_254, v_32, v_sf_u32;
    vector_int32_t lane;
    asc_arange(lane, 0);
    asc_duplicate_scalar(z_u32, 0u, m_all);
    asc_duplicate_scalar(v_254, 254u, m_all);
    asc_duplicate_scalar(v_32, 32u, m_all);
    asc_duplicate_scalar(v_sf_u32, 0u, m_all);
#pragma unroll
    for (int32_t m = 0; m < static_cast<int32_t>(Shape::rows); m += 2) {
        if (m >= M) continue;
        int32_t m1 = (m + 1 < M) ? (m + 1) : m;
        vector_float g0, u0, e0, y0, w0, g1, u1, e1, y1, w1;
        asc_loadalign(g0, ub_w13 + m * 128);
        asc_loadalign(u0, ub_w13 + m * 128 + 64);
        asc_min(g0, g0, v_cmax, m_all);
        asc_min(u0, u0, v_cmax, m_all);
        asc_max(u0, u0, v_cmin, m_all);
        asc_exp_sub(e0, v_zero, g0, m_all);
        asc_add(e0, e0, v_one, m_all);
        asc_div(y0, g0, e0, m_all);
        asc_mul(y0, y0, u0, m_all);
        asc_loadalign_brc_elem(w0, ub_w + m);
        asc_mul(y0, y0, w0, m_all);
        asc_loadalign(g1, ub_w13 + m1 * 128);
        asc_loadalign(u1, ub_w13 + m1 * 128 + 64);
        asc_min(g1, g1, v_cmax, m_all);
        asc_min(u1, u1, v_cmax, m_all);
        asc_max(u1, u1, v_cmin, m_all);
        asc_exp_sub(e1, v_zero, g1, m_all);
        asc_add(e1, e1, v_one, m_all);
        asc_div(y1, g1, e1, m_all);
        asc_mul(y1, y1, u1, m_all);
        asc_loadalign_brc_elem(w1, ub_w + m1);
        asc_mul(y1, y1, w1, m_all);
        vector_bfloat16_t rb0, rb1;
        asc_float2bfloat16_rn(rb0, y0, m_all, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(rb1, y1, m_all, ASC_POSITION_EVEN);
        asc_deintlv(rb0, rb1, rb0, rb1);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(y0), reinterpret_cast<vector_bfloat16_t &>(y1), z_bf, rb0);
        vector_float a0, a1, r0, r1, r2, r3, am0, am1;
        asc_abs(a0, y0, m_all);
        asc_abs(a1, y1, m_all);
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
        vector_uint32_t eu0 = reinterpret_cast<vector_uint32_t &>(am0);
        vector_uint32_t eu1 = reinterpret_cast<vector_uint32_t &>(am1);
        asc_max_scalar(eu0, eu0, kSF8MinPlus, m_all);
        asc_max_scalar(eu1, eu1, kSF8MinPlus, m_all);
        asc_add_scalar(eu0, eu0, static_cast<uint32_t>(-kSF8Offset), m_all);
        asc_add_scalar(eu1, eu1, static_cast<uint32_t>(-kSF8Offset), m_all);
        asc_shiftright_scalar(eu0, eu0, 23u, m_all);
        asc_shiftright_scalar(eu1, eu1, 23u, m_all);
        asc_min(eu0, eu0, v_254, m_all);
        asc_min(eu1, eu1, v_254, m_all);
        vector_uint32_t l0, h0, l1, h1, p0, p1;
        asc_gather(l0, eu0, z_u32);
        asc_gather(h0, eu0, v_32);
        asc_shiftleft_scalar(h0, h0, 8u, m_all);
        asc_or(p0, l0, h0, m_all);
        asc_gather(l1, eu1, z_u32);
        asc_gather(h1, eu1, v_32);
        asc_shiftleft_scalar(h1, h1, 8u, m_all);
        asc_or(p1, l1, h1, m_all);
        vector_bool ms;
        asc_eq_scalar(ms, lane, m, m_all);
        asc_select(v_sf_u32, p0, v_sf_u32, ms);
        if (m + 1 < M) {
            asc_eq_scalar(ms, lane, m1, m_all);
            asc_select(v_sf_u32, p1, v_sf_u32, ms);
        }
        vector_uint32_t iu0, iu1;
        asc_sub(iu0, v_254, eu0, m_all);
        asc_shiftleft_scalar(iu0, iu0, 23u, m_all);
        asc_sub(iu1, v_254, eu1, m_all);
        asc_shiftleft_scalar(iu1, iu1, 23u, m_all);
        asc_mul(y0, y0, reinterpret_cast<vector_float &>(iu0), m_all);
        asc_mul(y1, y1, reinterpret_cast<vector_float &>(iu1), m_all);
        vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(y0, m_all, ASC_DISPERSE_FIRST_QUARTER);
        vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(y1, m_all, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t e01, out_u8, tmp;
        asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
        asc_deintlv(out_u8, tmp, e01, e01);
        asc_storealign(ub_q + (m >> 1) * 256, out_u8, m_b8);
    }
    vector_uint16_t sf_ev, sf_od;
    asc_deintlv(sf_ev, sf_od, reinterpret_cast<vector_uint16_t &>(v_sf_u32),
                reinterpret_cast<vector_uint16_t &>(v_sf_u32));
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t *>(ub_sf), sf_ev, m_b16);
}

template <bool Final>
__simd_vf__ __forceinline__ void vf_acc_6x80(__ubuf__ float *ub_w2, __ubuf__ float *ub_acc, int32_t M, int32_t is_first,
                                             __ubuf__ bfloat16_t *ub_bf) {
    vector_bool m_all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_16 = asc_create_mask_b32(PAT_VL16);
#pragma unroll
    for (int32_t m = 0; m < static_cast<int32_t>(Shape::rows); ++m) {
        if (m >= M) continue;
        vector_float s0, s1;
        asc_loadalign(s0, ub_w2 + m * 80);
        asc_loadalign(s1, ub_w2 + m * 80 + 64);
        if (!is_first) {
            vector_float a0, a1;
            asc_loadalign(a0, ub_acc + m * 128);
            asc_loadalign(a1, ub_acc + m * 128 + 64);
            asc_add(s0, a0, s0, m_all);
            asc_add(s1, a1, s1, m_16);
        }
        if constexpr (Final) {
            vector_bfloat16_t b0, b1;
            asc_float2bfloat16_rn(b0, s0, m_all, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(b1, s1, m_16, ASC_POSITION_EVEN);
            asc_deintlv(b0, b1, b0, b1);
            asc_storealign(ub_bf + m * 128, b0, asc_create_mask_b16(PAT_ALL));
        } else {
            asc_storealign(ub_acc + m * 128, s0, m_all);
            asc_storealign(ub_acc + m * 128 + 64, s1, m_16);
        }
    }
}

} // namespace dsv41::draft
