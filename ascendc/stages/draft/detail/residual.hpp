#pragma once

#include "../device.hpp"
#include "quantize.hpp"

namespace dsv41::draft {

__simd_vf__ __forceinline__ void vf_mhc_128_post_inplace(__ubuf__ bfloat16_t *ub_in, int32_t M) {
    __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
    __ubuf__ float *ub_y_f32 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
    __ubuf__ float *ub_sq_out = reinterpret_cast<__ubuf__ float *>(Ub::sq.offset);
    __ubuf__ float *ub_coeff = reinterpret_cast<__ubuf__ float *>(Ub::coeff.offset);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_int32_t lane;
    asc_arange(lane, 0);
    vector_float v_sq_pack;
    asc_duplicate_scalar(v_sq_pack, 0.0f, m32);
#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        __ubuf__ float *cm = ub_coeff + m * 32;
        __ubuf__ float *post = cm + 4;
        vector_bfloat16_t vp;
        vector_float x0, x1;
        asc_loadalign(vp, ub_in + m * 128);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(x0), reinterpret_cast<vector_bfloat16_t &>(x1), z_bf, vp);
        vector_float r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, c0;
        asc_loadalign_brc_elem_postupdate(c0, post, 1);
        asc_mul(r0a, c0, x0, m32);
        asc_mul(r0b, c0, x1, m32);
        asc_loadalign_brc_elem_postupdate(c0, post, 1);
        asc_mul(r1a, c0, x0, m32);
        asc_mul(r1b, c0, x1, m32);
        asc_loadalign_brc_elem_postupdate(c0, post, 1);
        asc_mul(r2a, c0, x0, m32);
        asc_mul(r2b, c0, x1, m32);
        asc_loadalign_brc_elem_postupdate(c0, post, 1);
        asc_mul(r3a, c0, x0, m32);
        asc_mul(r3b, c0, x1, m32);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            vector_bfloat16_t vo;
            vector_float rk0, rk1, cc;
            asc_loadalign(vo, ub_res_live + (m * 4 + k) * 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t &>(rk0), reinterpret_cast<vector_bfloat16_t &>(rk1), z_bf, vo);
            asc_loadalign_brc_elem_postupdate(cc, post, 1);
            asc_mula(r0a, cc, rk0, m32);
            asc_mula(r0b, cc, rk1, m32);
            asc_loadalign_brc_elem_postupdate(cc, post, 1);
            asc_mula(r1a, cc, rk0, m32);
            asc_mula(r1b, cc, rk1, m32);
            asc_loadalign_brc_elem_postupdate(cc, post, 1);
            asc_mula(r2a, cc, rk0, m32);
            asc_mula(r2b, cc, rk1, m32);
            asc_loadalign_brc_elem_postupdate(cc, post, 1);
            asc_mula(r3a, cc, rk0, m32);
            asc_mula(r3b, cc, rk1, m32);
        }
        vector_float sq_hc_acc, y0, y1;
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, r0a, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, r0b, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_storealign(ub_res_live + (m * 4 + 0) * 128, b0, m16);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(r0a), reinterpret_cast<vector_bfloat16_t &>(r0b), z_bf, b0);
        asc_mul(sq_hc_acc, r0a, r0a, m32);
        asc_mula(sq_hc_acc, r0b, r0b, m32);
        asc_loadalign_brc_elem_postupdate(c0, cm, 1);
        asc_mul(y0, c0, r0a, m32);
        asc_mul(y1, c0, r0b, m32);
        asc_float2bfloat16_rn(b0, r1a, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, r1b, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_storealign(ub_res_live + (m * 4 + 1) * 128, b0, m16);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(r1a), reinterpret_cast<vector_bfloat16_t &>(r1b), z_bf, b0);
        asc_mula(sq_hc_acc, r1a, r1a, m32);
        asc_mula(sq_hc_acc, r1b, r1b, m32);
        asc_loadalign_brc_elem_postupdate(c0, cm, 1);
        asc_mula(y0, c0, r1a, m32);
        asc_mula(y1, c0, r1b, m32);
        asc_float2bfloat16_rn(b0, r2a, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, r2b, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_storealign(ub_res_live + (m * 4 + 2) * 128, b0, m16);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(r2a), reinterpret_cast<vector_bfloat16_t &>(r2b), z_bf, b0);
        asc_mula(sq_hc_acc, r2a, r2a, m32);
        asc_mula(sq_hc_acc, r2b, r2b, m32);
        asc_loadalign_brc_elem_postupdate(c0, cm, 1);
        asc_mula(y0, c0, r2a, m32);
        asc_mula(y1, c0, r2b, m32);
        asc_float2bfloat16_rn(b0, r3a, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, r3b, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_storealign(ub_res_live + (m * 4 + 3) * 128, b0, m16);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(r3a), reinterpret_cast<vector_bfloat16_t &>(r3b), z_bf, b0);
        asc_mula(sq_hc_acc, r3a, r3a, m32);
        asc_mula(sq_hc_acc, r3b, r3b, m32);
        asc_loadalign_brc_elem_postupdate(c0, cm, 1);
        asc_mula(y0, c0, r3a, m32);
        asc_mula(y1, c0, r3b, m32);
        asc_storealign(ub_y_f32 + m * 128, y0, m32);
        asc_storealign(ub_y_f32 + m * 128 + 64, y1, m32);
        vector_float sq_y_acc, red_y, red_hc;
        asc_mul(sq_y_acc, y0, y0, m32);
        asc_mula(sq_y_acc, y1, y1, m32);
        asc_reduce_sum(red_y, sq_y_acc, m32);
        asc_duplicate(red_y, red_y, m32);
        asc_reduce_sum(red_hc, sq_hc_acc, m32);
        asc_duplicate(red_hc, red_hc, m32);
        vector_bool ms;
        asc_eq_scalar(ms, lane, m, m32);
        asc_select(v_sq_pack, red_y, v_sq_pack, ms);
        asc_eq_scalar(ms, lane, 32 + m, m32);
        asc_select(v_sq_pack, red_hc, v_sq_pack, ms);
    }
    asc_storealign(ub_sq_out, v_sq_pack, m32);
}
// mHC RMSNorm -> MXFP8 (128 bytes per row at ub_y_q + m * 128)
__simd_vf__ __forceinline__ void vf_rmsnorm_fp8_only_128(int32_t M) {
    vector_float inv = inv_rms<10>(reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset), 1e-20f, 1.0f / 5120.0f);
    __ubuf__ float *ub_y_f32 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
    __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
    __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::yq.offset);
    __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf.offset);
    vector_bfloat16_t z_bf, vw;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_float w0, w1;
    asc_loadalign(vw, ub_nw);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(w0), reinterpret_cast<vector_bfloat16_t &>(w1), z_bf, vw);
    vector_bool bytes128 = asc_create_mask_b8(PAT_VL128);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m32);
    vector_uint32_t z_u32, v_254, v_32, v_sf_u32;
    vector_int32_t lane;
    asc_arange(lane, 0);
    asc_duplicate_scalar(z_u32, 0u, m32);
    asc_duplicate_scalar(v_254, 254u, m32);
    asc_duplicate_scalar(v_32, 32u, m32);
    asc_duplicate_scalar(v_sf_u32, 0u, m32);
#pragma unroll
    for (int32_t mp = 0; mp < static_cast<int32_t>(Shape::rows); mp += 2) {
        if (mp >= M) continue;
#pragma unroll
        for (int32_t r = 0; r < 2; ++r) {
            const int32_t m = mp + r;
            if (m < M) {
                vector_float v_inv, y0, y1;
                vector_uint32_t row;
                asc_duplicate_scalar(row, static_cast<uint32_t>(m), m32);
                asc_gather(v_inv, inv, row);
                asc_loadalign(y0, ub_y_f32 + m * 128);
                asc_loadalign(y1, ub_y_f32 + m * 128 + 64);
                asc_mul(y0, y0, v_inv, m32);
                asc_mul(y1, y1, v_inv, m32);
                asc_mul(y0, y0, w0, m32);
                asc_mul(y1, y1, w1, m32);
                vector_bfloat16_t rb0, rb1;
                asc_float2bfloat16_rn(rb0, y0, m32, ASC_POSITION_EVEN);
                asc_float2bfloat16_rn(rb1, y1, m32, ASC_POSITION_EVEN);
                asc_deintlv(rb0, rb1, rb0, rb1);
                asc_intlv(reinterpret_cast<vector_bfloat16_t &>(y0), reinterpret_cast<vector_bfloat16_t &>(y1), z_bf,
                          rb0);
                vector_float a0, a1, r0, r1, r2, r3, am0, am1;
                asc_abs(a0, y0, m32);
                asc_abs(a1, y1, m32);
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
                vector_uint32_t u0_lo, u0_hi, u1_lo, u1_hi, p0, p1;
                asc_gather(u0_lo, u0, z_u32);
                asc_gather(u0_hi, u0, v_32);
                asc_shiftleft_scalar(u0_hi, u0_hi, 8u, m32);
                asc_or(p0, u0_lo, u0_hi, m32);
                asc_gather(u1_lo, u1, z_u32);
                asc_gather(u1_hi, u1, v_32);
                asc_shiftleft_scalar(u1_hi, u1_hi, 8u, m32);
                asc_or(p1, u1_lo, u1_hi, m32);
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
                asc_mul(y0, y0, reinterpret_cast<vector_float &>(iu0), m32);
                asc_mul(y1, y1, reinterpret_cast<vector_float &>(iu1), m32);
                vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(y0, m32, ASC_DISPERSE_FIRST_QUARTER);
                vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(y1, m32, ASC_DISPERSE_FIRST_QUARTER);
                vector_uint8_t e01, out_u8, tmp;
                asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
                asc_deintlv(out_u8, tmp, e01, e01);
                asc_storealign(ub_y_q + m * 128, out_u8, bytes128);
            }
        }
    }
    vector_uint16_t sf_even, sf_odd;
    asc_deintlv(sf_even, sf_odd, reinterpret_cast<vector_uint16_t &>(v_sf_u32),
                reinterpret_cast<vector_uint16_t &>(v_sf_u32));
    asc_storealign(ub_sf_out, sf_even, m16);
}

} // namespace dsv41::draft
