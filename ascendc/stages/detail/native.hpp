#pragma once

#include <cstdint>
#include <deep_gemm/ascend.hpp>
#include "config/verify.hpp"
template <uint16_t kOff16, uint16_t kMin16>
__simd_callee__ __forceinline__ void
ep8_bf16_b32_scales(vector_bfloat16_t rb0, vector_bfloat16_t z_bf, vector_uint16_t v_7fff, vector_uint16_t v254_16,
                    vector_uint16_t idx_b32, vector_bool m16, vector_uint16_t &p16_out, vector_float &iu0,
                    vector_float &iu1) {
    vector_uint16_t mag, dbmax, db_ev, db_od, b32, e16, inv16, e_ev, e_od;
    asc_and(mag, reinterpret_cast<vector_uint16_t &>(rb0), v_7fff, m16);
    asc_reduce_max_datablock(dbmax, mag, m16); // dbmax[0..7] = max of 8 x 16-elem blocks
    asc_deintlv(db_ev, db_od, dbmax, dbmax);
    asc_max(b32, db_ev, db_od, m16); // b32[0..3] = 4 x 32-elem block maxima
    asc_max_scalar(e16, b32, kMin16, m16);
    asc_add_scalar(e16, e16, static_cast<uint16_t>(0u - kOff16), m16);
    e16 = asc_shiftright_scalar(e16, static_cast<uint16_t>(7u), m16);
    asc_min_scalar(e16, e16, static_cast<uint16_t>(254u), m16);
    asc_sub(inv16, v254_16, e16, m16);
    inv16 = asc_shiftleft_scalar(inv16, static_cast<uint16_t>(7u), m16);
    asc_gather(inv16, inv16, idx_b32);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(iu0), reinterpret_cast<vector_bfloat16_t &>(iu1), z_bf,
              reinterpret_cast<vector_bfloat16_t &>(inv16));
    asc_deintlv(e_ev, e_od, e16, e16); // e_ev[0..1]={e0,e2}, e_od[0..1]={e1,e3}
    e_od = asc_shiftleft_scalar(e_od, static_cast<uint16_t>(8u), m16);
    asc_or(p16_out, e_ev, e_od, m16); // p16_out[0]=e0|(e1<<8), p16_out[1]=e2|(e3<<8)
}

#include "res_nz.hpp"

// SIMD per-wave expert weight extraction on PIPE_V (0-ULP BIT-EXACT, ~15 ns/wave,
__simd_vf__ __forceinline__ void vf_bs4_extract_w(__ubuf__ int32_t *ub_all_ids, __ubuf__ float *ub_all_w,
                                                  __ubuf__ float *ub_w_out, int32_t eid) {
    vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane;
    asc_arange(lane, 0);
    vector_uint32_t ulane = reinterpret_cast<vector_uint32_t &>(lane);
    vector_uint32_t v7, v4, v2, v1, k_in_row, i_xor4, i_xor2, i_xor1, i_mul8, grp;
    asc_duplicate_scalar(v7, 7u, m64);
    asc_duplicate_scalar(v4, 4u, m64);
    asc_duplicate_scalar(v2, 2u, m64);
    asc_duplicate_scalar(v1, 1u, m64);
    asc_and(k_in_row, ulane, v7, m64);
    vector_bool m_k6;
    asc_lt_scalar(m_k6, k_in_row, 6u, m64);
    asc_xor(i_xor4, ulane, v4, m64);
    asc_xor(i_xor2, ulane, v2, m64);
    asc_xor(i_xor1, ulane, v1, m64);
    asc_shiftleft_scalar(i_mul8, k_in_row, 3u, m64);
    asc_shiftright_scalar(grp, ulane, 3u, m64);
    vector_float v_zero, v_out;
    asc_duplicate_scalar(v_zero, 0.0f, m64);
    asc_duplicate_scalar(v_out, 0.0f, m64);

    constexpr int32_t n_grp = (static_cast<int32_t>(Cfg::rows) + 7) / 8;
#pragma unroll
    for (int32_t g = 0; g < n_grp; ++g) {
        vector_int32_t vid;
        vector_float vw, mw, hi, r8;
        asc_loadalign(vid, ub_all_ids + g * 64);
        asc_loadalign(vw, ub_all_w + g * 64);
        vector_bool eq, mg;
        asc_eq_scalar(eq, vid, eid, m64);
        asc_select(mw, vw, v_zero, eq);
        asc_select(mw, mw, v_zero, m_k6);
        asc_gather(hi, mw, i_xor4);
        asc_add(mw, mw, hi, m64);
        asc_gather(hi, mw, i_xor2);
        asc_add(mw, mw, hi, m64);
        asc_gather(hi, mw, i_xor1);
        asc_add(mw, mw, hi, m64);
        asc_gather(r8, mw, i_mul8);
        asc_eq_scalar(mg, grp, static_cast<uint32_t>(g), m64);
        asc_select(v_out, r8, v_out, mg);
    }
    asc_storealign(ub_w_out, v_out, m64);
}

__simd_vf__ __forceinline__ void vf_ep8_rmsnorm_bf16_fp8_128_bs4(int32_t M) {
    __ubuf__ float *ub_y_f32 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
    __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
    __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::bf16.offset);
    __ubuf__ uint8_t *ub_q8 = reinterpret_cast<__ubuf__ uint8_t *>(Ub::q8.offset);
    __ubuf__ uint16_t *ub_sf8 = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf8.offset);
    __ubuf__ float *sq_src = reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool bytes128 = asc_create_mask_b8(PAT_VL128);
    vector_float s_sq;
    asc_loadalign(s_sq, sq_src);
#pragma unroll 4
    for (int i = 1; i < 40; ++i) {
        vector_float t_sq;
        asc_loadalign(t_sq, sq_src + i * 64);
        asc_add(s_sq, s_sq, t_sq, m32);
    }
    vector_float inv, one;
    asc_mul_scalar(s_sq, s_sq, 1.0f / 5120.0f, m32);
    asc_add_scalar(s_sq, s_sq, 1e-20f, m32);
    asc_sqrt(s_sq, s_sq, m32);
    asc_duplicate_scalar(one, 1.0f, m32);
    asc_div(inv, one, s_sq, m32);
    vector_bfloat16_t z_bf, vw;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    vector_float w0, w1;
    asc_loadalign(vw, ub_nw);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(w0), reinterpret_cast<vector_bfloat16_t &>(w1), z_bf, vw);
    constexpr uint16_t kBmShift = (Cfg::bm == 32u) ? 5u : 4u;
    constexpr uint16_t kBmMask = static_cast<uint16_t>(Cfg::bm - 1u);
    vector_int16_t lane_i16;
    asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t &>(lane_i16);
    vector_uint16_t v_7fff, v254_16, v_bmmask, lane_mod_bm, v_sf8_16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m16);
    asc_duplicate_scalar(v_bmmask, kBmMask, m16);
    asc_duplicate_scalar(v_sf8_16, static_cast<uint16_t>(0u), m16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m16);
    vector_uint16_t idx_01 = asc_shiftright_scalar(lane16, kBmShift, m16);
    asc_and(lane_mod_bm, lane16, v_bmmask, m16);
    vector_bool m2bm_b16 = Cfg::wide_mask ? asc_create_mask_b16(PAT_VL64) : asc_create_mask_b16(PAT_VL32);
#pragma unroll 1
    for (int32_t m = 0; m < static_cast<int32_t>(Cfg::rows); ++m) {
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
            asc_storealign(ub_bf + m * 128, rb0, m16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t &>(y0), reinterpret_cast<vector_bfloat16_t &>(y1), z_bf, rb0);
            vector_uint16_t p16, p16_brc;
            vector_float iu0, iu1;
            ep8_bf16_b32_scales<0x03E1u, 0x0461u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
            asc_gather(p16_brc, p16, idx_01);
            vector_bool ms;
            asc_eq_scalar(ms, lane_mod_bm, static_cast<uint16_t>(m), m16);
            asc_and(ms, ms, m2bm_b16, m16);
            asc_select(v_sf8_16, p16_brc, v_sf8_16, ms);
            asc_mul(y0, y0, iu0, m32);
            asc_mul(y1, y1, iu1, m32);
            vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(y0, m32, ASC_DISPERSE_FIRST_QUARTER);
            vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(y1, m32, ASC_DISPERSE_FIRST_QUARTER);
            vector_uint8_t e01, out8, tmp8;
            asc_deintlv(e01, tmp8, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
            asc_deintlv(out8, tmp8, e01, e01);
            asc_storealign(ub_q8 + m * 128, out8, bytes128);
        }
    }
    asc_storealign(ub_sf8, v_sf8_16, m16);
}
__simd_vf__ __forceinline__ void vf_ep8_quant_fp4_only_128_bs4(int32_t M) {
    __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::yq.offset);
    __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf.offset);
    __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::bf16.offset);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool bytes64 = asc_create_mask_b8(PAT_VL64);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    constexpr uint16_t kBmShift = (Cfg::bm == 32u) ? 5u : 4u;
    constexpr uint16_t kBmMask = static_cast<uint16_t>(Cfg::bm - 1u);
    vector_int16_t lane_i16;
    asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t &>(lane_i16);
    vector_uint16_t v_7fff, v254_16, v_bmmask, lane_mod_bm, v_sf4_16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m16);
    asc_duplicate_scalar(v_bmmask, kBmMask, m16);
    asc_duplicate_scalar(v_sf4_16, static_cast<uint16_t>(0u), m16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m16);
    vector_uint16_t idx_01 = asc_shiftright_scalar(lane16, kBmShift, m16);
    asc_and(lane_mod_bm, lane16, v_bmmask, m16);
    vector_bool m2bm_b16 = Cfg::wide_mask ? asc_create_mask_b16(PAT_VL64) : asc_create_mask_b16(PAT_VL32);
#pragma unroll 1
    for (int32_t m = 0; m < static_cast<int32_t>(Cfg::rows); ++m) {
        if (m < M) {
            vector_bfloat16_t rb0;
            asc_loadalign(rb0, ub_bf + m * 128);
            vector_float y0, y1;
            asc_intlv(reinterpret_cast<vector_bfloat16_t &>(y0), reinterpret_cast<vector_bfloat16_t &>(y1), z_bf, rb0);
            vector_uint16_t p16, p16_brc;
            vector_float iu0, iu1;
            ep8_bf16_b32_scales<0x00C1u, 0x0141u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
            asc_gather(p16_brc, p16, idx_01);
            vector_bool ms;
            asc_eq_scalar(ms, lane_mod_bm, static_cast<uint16_t>(m), m16);
            asc_and(ms, ms, m2bm_b16, m16);
            asc_select(v_sf4_16, p16_brc, v_sf4_16, ms);
            asc_mul(y0, y0, iu0, m32);
            asc_mul(y1, y1, iu1, m32);
            vector_bfloat16_t s0, s1;
            asc_float2bfloat16_rn(s0, y0, m32, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(s1, y1, m32, ASC_POSITION_EVEN);
            asc_deintlv(s0, s1, s0, s1);
            vector_fp4x2_e2m1_t fp4_v = asc_bfloat162e2m1x2_rn(s0, m16, ASC_DISPERSE_FIRST_QUARTER);
            vector_uint8_t t1, out4, tmp4;
            asc_deintlv(t1, tmp4, reinterpret_cast<vector_uint8_t &>(fp4_v), reinterpret_cast<vector_uint8_t &>(fp4_v));
            asc_deintlv(out4, tmp4, t1, t1);
            asc_storealign(ub_y_q + m * 64, out4, bytes64);
        }
    }
    asc_storealign(ub_sf_out, v_sf4_16, m16);
}

__simd_vf__ __forceinline__ void vf_swiglu_quant_fp8_mx64_bs4(__ubuf__ float *ub_w13, __ubuf__ float *ub_w,
                                                              __ubuf__ uint8_t *ub_q, __ubuf__ int16_t *ub_sf,
                                                              int32_t M) {
    vector_bool m_all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m_all);
    vector_bool m_b8 = asc_create_mask_b8(PAT_ALL);
    vector_bool m_b16 = Cfg::wide_mask ? asc_create_mask_b16(PAT_VL32) : asc_create_mask_b16(PAT_VL16);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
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
#pragma unroll 1
    for (int32_t m = 0; m < static_cast<int32_t>(Cfg::rows); m += 2) {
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
        asc_max_scalar(eu0, eu0, kResSF8MinPlus, m_all);
        asc_max_scalar(eu1, eu1, kResSF8MinPlus, m_all);
        asc_add_scalar(eu0, eu0, static_cast<uint32_t>(-kResSF8Offset), m_all);
        asc_add_scalar(eu1, eu1, static_cast<uint32_t>(-kResSF8Offset), m_all);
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

__aicore__ __attribute__((noinline)) void
run_bf16_gate_local_aic_bs4(uint32_t bid, int32_t M, uint32_t E, uint64_t local_base,
                            __gm__ const uint8_t *w_gate_bf16_nz, __gm__ float *gate_logits,
                            asc_load_l2_cache_mode gate_l2) {
    using namespace deep_gemm;
    if ASCEND_IS_AIC {
        constexpr uint32_t BM = Cfg::bm, BN = 32u, BK = 1024u, MK = 256u, kL0S = 2u;
        constexpr uint32_t kASlots = (Cfg::bm == 32u) ? 3u : 5u;
        constexpr uint32_t kGateBOff = L1Map::gate_b.offset;
        static_assert(2u * BM * MK * 2u <= 65536u && 2u * BN * MK * 2u <= 65536u);
        constexpr l1_ptr<bfloat16_t, Major::K> l1a(BM, BK, L1Map::gate_a.offset);
        constexpr l1_ptr<bfloat16_t, Major::K> l1b(BN, 5120u, kGateBOff);
        static_assert(l1a.offset(kASlots) <= kGateBOff && l1b.offset(1) <= L1Map::bank.bytes);
        constexpr l0a_ptr<bfloat16_t> l0a(BM, MK);
        constexpr l0b_ptr<bfloat16_t> l0b(BN, MK);
        constexpr l0c_ptr<float> l0c(BM, BN);
        constexpr uint32_t panel_bytes = BN * dsv41::kHiddenSize * sizeof(bfloat16_t);
        static_assert(panel_bytes == 327680u);
        res_nz_copy(l1b.ptr<uint8_t>(), const_cast<__gm__ uint8_t *>(w_gate_bf16_nz) + bid * panel_bytes,
                    1u, panel_bytes, panel_bytes, gate_l2);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        copy_l1_to_l0b(l0b[0].as_mad_aligned(BN, MK), l1b[0], 0, 0u);
        copy_l1_to_l0b(l0b[1].as_mad_aligned(BN, MK), l1b[0], 0, MK);
        wait_intra_block(PIPE_MTE2, 0, 10);
        const gm_ptr<bfloat16_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(local_base + Arena::x_bf16.offset));
        set_flags<PIPE_MTE1, PIPE_MTE2, kASlots>();
        for (uint32_t kb = 0; kb < kASlots; ++kb) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kb));
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
        }
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), BN);
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            const uint32_t as = kb % kASlots;
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(as));
            for (uint32_t km = 0; km < BK; km += MK) {
                const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 4u && km + MK >= BK);
                auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                auto b_t = l0b[l0_s].as_mad_aligned(BN, MK);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                copy_l1_to_l0a(a_t, l1a[as], 0, km);
                if (kb > 0u || km >= 2u * MK) copy_l1_to_l0b(b_t, l1b[0], 0, kb * BK + km);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), BN, MK,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
            }
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(as));
            if (kb + kASlots < 5u) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(as));
                copy_gm_to_l1(l1a[as], gm_a.index(0, (kb + kASlots) * BK), static_cast<uint32_t>(M), BK);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(as));
            }
        }
        copy_l0c_to_gm(gate_logits + bid * BN, l0c_tile, static_cast<uint32_t>(M), BN, E);
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, kASlots>();
        pipe_barrier(PIPE_FIX);
    }
}

__aicore__ __forceinline__ void preload_shared_ws13_b3_aic_bs4(uint32_t bid, int32_t shared_inter, bool nz_weights,
                                                               __gm__ uint8_t *ws13_q, __gm__ int16_t *ws13_sf,
                                                               asc_load_l2_cache_mode sh_l2, uint32_t sh_b0 = 28u) {
    using namespace deep_gemm;
    constexpr uint32_t BN = 128, BK = 1024, kSFPairs = 80;
    constexpr l1_ptr<float8_e4m3_t, Major::K> b0(BN, BK, L1Map::sh_b0.offset); // [0, 128) KiB
    constexpr l1_ptr<float8_e4m3_t, Major::K> b1(BN, BK, L1Map::sh_b1.offset); // [192, 320) KiB
    constexpr l1_ptr<float8_e4m3_t, Major::K> b2(BN, BK, L1Map::sh_b2.offset); // [384, 512) KiB (BM=16 only)
    constexpr l1_ptr<int16_t> sfb(BN, kSFPairs, L1Map::sh_sfb.offset);         // [320, 340) KiB
    static_assert(b0.offset(1) <= L1Map::sh_a_lo.offset && sfb.offset(1) <= L1Map::hc_a.offset &&
                  b2.offset(1) <= L1Map::bank.bytes);

    const uint32_t n_off = (bid - sh_b0) * BN;
    const uint64_t sn = static_cast<uint64_t>(shared_inter) * 2u;
    const gm_ptr<float8_e4m3_t, Major::K> gm_b(5120u, reinterpret_cast<uintptr_t>(ws13_q));
    const gm_ptr<int16_t, Major::MN> gm_sfb(sn, reinterpret_cast<uintptr_t>(ws13_sf));
    res_load_sf_b(nz_weights, sfb[0], gm_sfb, n_off, 0, BN, kSFPairs, 1u, sh_l2);
    res_load_w_b(nz_weights, b0[0], gm_b, n_off, 0u * BK, BN, BK, sh_l2);
    res_load_w_b(nz_weights, b1[0], gm_b, n_off, 1u * BK, BN, BK, sh_l2);
    // At BM=32 (BS=3/4), run_shared_ws13_w8_aic_bs4 reloads kb==2 anyway, and ub2l1_hc uses [352, 416) KiB.
    if constexpr (Cfg::bm != 32u) {
        res_load_w_b(nz_weights, b2[0], gm_b, n_off, 2u * BK, BN, BK, sh_l2);
    }
}

__aicore__ __attribute__((noinline)) void
run_shared_ws13_w8_aic_bs4(uint32_t bid, int32_t M, int32_t shared_inter, bool nz_weights, uint64_t local_base,
                           __gm__ uint8_t *ws13_q, __gm__ int16_t *ws13_sf, asc_load_l2_cache_mode sh_l2,
                           uint32_t my_shared_tiles = 1u, uint32_t sh_b0 = 28u) {
    using namespace deep_gemm;
    if ASCEND_IS_AIC {
        constexpr uint32_t BM = Cfg::bm, BN = 128u, BK = 1024u, MM = Cfg::bm, MN = 128u, MK = 256u;
        constexpr uint32_t kL1BS = 3u, kL0S = 2u, kSFPairs = 80u;
        constexpr uint32_t kBEv = 0u, kAEv = 3u, kSFEv = 5u;
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_w13(MM, MN, Scratch::W13::tile.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> b0(BN, BK, L1Map::sh_b0.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> b1(BN, BK, L1Map::sh_b1.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> b2(BN, BK, L1Map::sh_b2.offset);
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, L1Map::sh_sfb.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> a_lo(BM, BK, L1Map::sh_a_lo.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> a_hi(BM, BK, L1Map::sh_a_hi.offset);
        constexpr uint32_t kSfaOff = L1Map::sh_sfa.offset;
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, kSfaOff);
        static_assert(a_lo.offset((Cfg::bm == 32u) ? 2u : 4u) == 192u * 1024u && l1_sfa.offset(1) <= 384u * 1024u);
        const uint64_t sn = static_cast<uint64_t>(shared_inter) * 2u;
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(local_base + Arena::x_fp8.offset));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, static_cast<uintptr_t>(local_base + Arena::x_scale.offset));
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(5120u, reinterpret_cast<uintptr_t>(ws13_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(sn, reinterpret_cast<uintptr_t>(ws13_sf));
        set_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kBEv>();
        set_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        if constexpr (Cfg::bm == 32u) set_flags<PIPE_MTE1, PIPE_MTE2, 2, kAEv>();
        uint32_t l0_s = 0;
        for (uint32_t sh_i = 0; sh_i < my_shared_tiles; ++sh_i) {
            const uint32_t tile_j = (bid - sh_b0) + sh_i * 4u, n_off = tile_j * BN;
            const uint32_t aiv_id = sh_i & 1u, epi_stage = (sh_i >> 1u) & 1u;
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
            if (sh_i == 0u) {
                copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
                if constexpr (Cfg::bm == 16u) {
                    for (uint32_t kb = 0; kb < 4u; ++kb)
                        copy_gm_to_l1(a_lo[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
                    copy_gm_to_l1(a_hi[0], gm_a.index(0, 4u * BK), static_cast<uint32_t>(M), BK);
                }
            } else {
                res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n_off, 0, BN, kSFPairs, 1u, sh_l2);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
            if constexpr (Cfg::bm == 32u) {
                for (uint32_t kb = 0; kb < 2u; ++kb) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kAEv + kb));
                    copy_gm_to_l1(a_lo[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kAEv + kb));
                }
            }
            for (uint32_t kb = 0; kb < kL1BS; ++kb) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kBEv + kb));
                if (sh_i > 0u || (Cfg::bm == 32u && kb == 2u)) {
                    const auto cur_b = (kb == 0u) ? b0[0] : ((kb == 1u) ? b1[0] : b2[0]);
                    res_load_w_b(nz_weights, cur_b, gm_b, n_off, kb * BK, BN, BK, sh_l2);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kBEv + kb));
            }
            wait_intra_block(PIPE_FIX, aiv_id, epi_stage);
            auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
            for (uint32_t kb = 0; kb < 5u; ++kb) {
                const uint32_t bs = kb % kL1BS;
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kBEv + bs));
                if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
                if constexpr (Cfg::bm == 32u)
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kAEv + (kb & 1u)));
                const auto cur_a = (Cfg::bm == 32u) ? a_lo[kb & 1u] : ((kb < 4u) ? a_lo[kb] : a_hi[0]);
                const auto cur_b = (bs == 0u) ? b0[0] : ((bs == 1u) ? b1[0] : b2[0]);
                for (uint32_t km = 0; km < BK; km += MK) {
                    const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 4u && km + MK >= BK);
                    const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                    auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, cur_a, 0, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
                    if (!(sh_i == 0u && kb == 0u && km < 2u * MK)) {
                        copy_l1_to_l0b(b_t, cur_b, 0, km);
                        copy_l1_to_l0b_mx(b_t, l1_sfb[0], 0, sf_y, MK);
                    }
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kBEv + bs));
                if (kb + kL1BS < 5u) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kBEv + bs));
                    res_load_w_b(nz_weights, cur_b, gm_b, n_off, (kb + kL1BS) * BK, BN, BK, sh_l2);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kBEv + bs));
                }
                if constexpr (Cfg::bm == 32u) {
                    const uint32_t as = kb & 1u;
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kAEv + as));
                    if (kb + 2u < 5u) {
                        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kAEv + as));
                        copy_gm_to_l1(a_lo[as], gm_a.index(0, (kb + 2u) * BK), static_cast<uint32_t>(M), BK);
                        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kAEv + as));
                    }
                }
            }
            copy_l0c_to_ub(ub_w13[epi_stage], l0c_tile, static_cast<uint32_t>(M), MN,
                           asc_dual_dst_mode::DUAL_DST_DISABLE, aiv_id);
            set_intra_block(PIPE_FIX, aiv_id, epi_stage);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
        }
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kBEv>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
        if constexpr (Cfg::bm == 32u) wait_flags<PIPE_MTE1, PIPE_MTE2, 2, kAEv>();
        pipe_barrier(PIPE_FIX);
    }
}

__aicore__ __forceinline__ void preload_shared_ws2_a_aic_bs4(uint32_t bid, int32_t M, uint64_t local_base,
                                                             int32_t shared_inter = 288) {
    using namespace deep_gemm;
    if (bid >= 32u) return;
    const uint32_t k_sh = static_cast<uint32_t>(shared_inter), sfp = k_sh / 64u;
    const l1_ptr<float8_e4m3_t, Major::K> sh2_a(Cfg::bm, k_sh, L1Map::shared_a.offset);
    const l1_ptr<int16_t> sh2_sfa(Cfg::bm, sfp, L1Map::shared_sfa.offset);
    const gm_ptr<float8_e4m3_t, Major::K> gm_a(k_sh, static_cast<uintptr_t>(local_base + Arena::shared_q.offset));
    const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, static_cast<uintptr_t>(local_base + Arena::shared_sf.offset));
    copy_gm_to_l1(sh2_a[0], gm_a.index(0, 0), static_cast<uint32_t>(M), k_sh);
    copy_gm_to_l1_mx(sh2_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), sfp);
}

__aicore__ __attribute__((noinline)) void run_shared_ws2_w8_aic_bs4(uint32_t bid, int32_t M, uint32_t es,
                                                                    bool nz_weights, uint64_t local_base,
                                                                    __gm__ uint8_t *ws2_q, __gm__ int16_t *ws2_sf,
                                                                    asc_load_l2_cache_mode sh_l2,
                                                                    int32_t shared_inter = 288) {
    using namespace deep_gemm;
    if ASCEND_IS_AIC {
        if (bid < 32u) {
            constexpr uint32_t BM = Cfg::bm, BN = 160u, MM = Cfg::bm, MN = 80u, kL0S = 2u, MK_MAX = 128u;
            const uint32_t k_sh = static_cast<uint32_t>(shared_inter), sfp = k_sh / 64u;
            const l1_ptr<float8_e4m3_t, Major::K> l1b(BN, k_sh, L1Map::shared_b.offset);
            const l1_ptr<int16_t> l1_sfb(BN, sfp, L1Map::shared_sfb.offset);
            const l1_ptr<float8_e4m3_t, Major::K> l1a(BM, k_sh, L1Map::shared_a.offset);
            const l1_ptr<int16_t> l1_sfa(BM, sfp, L1Map::shared_sfa.offset);
            constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK_MAX);
            constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK_MAX);
            constexpr l0c_ptr<float> l0c(MM, MN);
            constexpr ub_ptr<float> ub_w2(MM, MN, Scratch::W2::tile.offset);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            set_flags<PIPE_M, PIPE_MTE1, kL0S>();
            uint32_t l0_s = 0;
            for (uint32_t s_cd = 0; s_cd < 2u; ++s_cd) {
                const uint32_t n_mad = s_cd * MN;
                auto l0c_tile = l0c[s_cd].as_mad_aligned(static_cast<uint32_t>(M), MN);
                wait_intra_block(PIPE_FIX, s_cd, 4u + es);
                for (uint32_t km = 0; km < k_sh; km += MK_MAX) {
                    const uint32_t emk = (km + MK_MAX <= k_sh) ? MK_MAX : (k_sh - km);
                    const bool is_first = (km == 0u), is_last = (km + emk >= k_sh);
                    const uint16_t sf_y = static_cast<uint16_t>(km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), emk);
                    auto b_t = l0b[l0_s].as_mad_aligned(MN, emk);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, l1a[0], 0, km);
                    copy_l1_to_l0b(b_t, l1b[0], n_mad, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, emk);
                    copy_l1_to_l0b_mx(b_t, l1_sfb[0], n_mad, sf_y, emk);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, emk,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                copy_l0c_to_ub(ub_w2[es], l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE,
                               s_cd);
                set_intra_block(PIPE_FIX, s_cd, 4u + es);
            }
            wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
            pipe_barrier(PIPE_FIX);
        }
    }
}

__aicore__ __forceinline__ void preload_shared_ws2_b_aic(uint32_t bid, bool nz_weights, __gm__ uint8_t *ws2_q,
                                                         __gm__ int16_t *ws2_sf, asc_load_l2_cache_mode sh_l2,
                                                         int32_t shared_inter = 128) {
    using namespace deep_gemm;
    if (bid < 32u) {
        constexpr uint32_t BN = 160;
        const uint32_t k_sh = static_cast<uint32_t>(shared_inter);
        const uint32_t sfp = k_sh / 64u;
        const l1_ptr<float8_e4m3_t, Major::K> sh2_b(BN, k_sh, L1Map::shared_b.offset);
        const l1_ptr<int16_t> sh2_sfb(BN, sfp, L1Map::shared_sfb.offset);
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(k_sh, reinterpret_cast<uintptr_t>(ws2_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(5120u, reinterpret_cast<uintptr_t>(ws2_sf));
        res_load_w_b(nz_weights, sh2_b[0], gm_b, bid * BN, 0, BN, k_sh, sh_l2);
        res_load_sf_b(nz_weights, sh2_sfb[0], gm_sfb, bid * BN, 0, BN, sfp, 1u, sh_l2);
    }
}
