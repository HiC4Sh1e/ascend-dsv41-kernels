#pragma once

__simd_vf__ __forceinline__ void vf_res_quant_fp8_mx64(__ubuf__ float *ub_in, __ubuf__ uint8_t *ub_q,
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
    vector_int16_t lane_i16;
    asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t &>(lane_i16);
    vector_uint16_t v_7fff, v254_16, z_u16, one_u16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m_b16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m_b16);
    asc_duplicate_scalar(z_u16, static_cast<uint16_t>(0u), m_b16);
    asc_duplicate_scalar(one_u16, static_cast<uint16_t>(1u), m_b16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m_b16);
#pragma unroll 1
    for (int32_t m = 0; m < static_cast<int32_t>(Cfg::rows); m += 2) {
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
        {
            vector_uint16_t p16, p16_0, p16_1, unused16;
            vector_float iu0_f, iu1_f;
            bf16_b32_scales<0x03E1u, 0x0461u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m_b16, p16, iu0_f, iu1_f);
            asc_gather(p16_0, p16, z_u16);
            vector_uint32_t p32_0, p32_1;
            asc_intlv(reinterpret_cast<vector_uint16_t &>(p32_0), unused16, p16_0, z_u16);
            vector_bool ms;
            asc_eq_scalar(ms, lane, m, m_all);
            asc_select(v_sf_u32, p32_0, v_sf_u32, ms);
            if (m + 1 < M) {
                asc_gather(p16_1, p16, one_u16);
                asc_intlv(reinterpret_cast<vector_uint16_t &>(p32_1), unused16, p16_1, z_u16);
                asc_eq_scalar(ms, lane, m1, m_all);
                asc_select(v_sf_u32, p32_1, v_sf_u32, ms);
            }
            asc_mul(v0, v0, iu0_f, m_all);
            asc_mul(v1, v1, iu1_f, m_all);
        }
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

__simd_vf__ __forceinline__ void vf_res_swiglu_quant_fp4_mx64(__ubuf__ float *ub_w13, __ubuf__ float *ub_w,
                                                              __ubuf__ uint8_t *ub_q, __ubuf__ int16_t *ub_sf,
                                                              int32_t M) {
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
    constexpr uint32_t kSFOffset = 0x0C00001u, kMinPlusOff = 0x0800000u + kSFOffset;
    vector_int16_t lane_i16;
    asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t &>(lane_i16);
    vector_uint16_t v_7fff, v254_16, z_u16, one_u16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m_b16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m_b16);
    asc_duplicate_scalar(z_u16, static_cast<uint16_t>(0u), m_b16);
    asc_duplicate_scalar(one_u16, static_cast<uint16_t>(1u), m_b16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m_b16);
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

        {
            vector_uint16_t p16, p16_0, p16_1, unused16;
            vector_float iu0_f, iu1_f;
            bf16_b32_scales<0x00C1u, 0x0141u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m_b16, p16, iu0_f, iu1_f);
            asc_gather(p16_0, p16, z_u16);
            vector_uint32_t p32_0, p32_1;
            asc_intlv(reinterpret_cast<vector_uint16_t &>(p32_0), unused16, p16_0, z_u16);
            vector_bool ms;
            asc_eq_scalar(ms, lane, m, m_all);
            asc_select(v_sf_u32, p32_0, v_sf_u32, ms);
            if (m + 1 < M) {
                asc_gather(p16_1, p16, one_u16);
                asc_intlv(reinterpret_cast<vector_uint16_t &>(p32_1), unused16, p16_1, z_u16);
                asc_eq_scalar(ms, lane, m1, m_all);
                asc_select(v_sf_u32, p32_1, v_sf_u32, ms);
            }
            asc_mul(y0, y0, iu0_f, m_all);
            asc_mul(y1, y1, iu1_f, m_all);
        }
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, y0, m_all, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, y1, m_all, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        vector_fp4x2_e2m1_t fp4_v = asc_bfloat162e2m1x2_rn(b0, m_b16, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t t1, out_u8, tmp;
        asc_deintlv(t1, tmp, reinterpret_cast<vector_uint8_t &>(fp4_v), reinterpret_cast<vector_uint8_t &>(fp4_v));
        asc_deintlv(out_u8, tmp, t1, t1);
        asc_storealign(ub_q + (m >> 1) * 256, out_u8, m_b8);
    }
    vector_uint16_t sf_ev, sf_od;
    asc_deintlv(sf_ev, sf_od, reinterpret_cast<vector_uint16_t &>(v_sf_u32),
                reinterpret_cast<vector_uint16_t &>(v_sf_u32));
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t *>(ub_sf), sf_ev, m_b16);
}

__simd_vf__ __forceinline__ void vf_res_acc2_6x80(__ubuf__ float *ub_w2_0, __ubuf__ float *ub_w2_1, int32_t M,
                                                  __ubuf__ bfloat16_t *ub_bf) {
    vector_bool m_all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_16 = asc_create_mask_b32(PAT_VL16);
    vector_bool full = asc_create_mask_b16(PAT_ALL);
#pragma unroll 1
    for (int32_t m = 0; m < static_cast<int32_t>(Cfg::rows); ++m) {
        if (m >= M) continue;
        vector_float r0, r1, sh0, sh1;
        asc_loadalign(r0, ub_w2_0 + m * 80);
        asc_loadalign(r1, ub_w2_0 + m * 80 + 64);
        asc_loadalign(sh0, ub_w2_1 + m * 80);
        asc_loadalign(sh1, ub_w2_1 + m * 80 + 64);
        asc_add(r0, r0, sh0, m_all);
        asc_add(r1, r1, sh1, m_16);
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, r0, m_all, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, r1, m_16, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_storealign(ub_bf + m * 128, b0, full);
    }
}

__simd_vf__ __forceinline__ void vf_res_sum4_part(__ubuf__ bfloat16_t *ub_in, __ubuf__ float *ub_sum4, int32_t M) {
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        const int32_t off = m * 128;
        vector_bfloat16_t vp;
        vector_float x0, x1;
        asc_loadalign(vp, ub_in + off);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(x0), reinterpret_cast<vector_bfloat16_t &>(x1), z_bf, vp);
#pragma unroll
        for (int p = 1; p < 4; ++p) {
            vector_float f0, f1;
            asc_loadalign(vp, ub_in + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)) + off);
            asc_intlv(reinterpret_cast<vector_bfloat16_t &>(f0), reinterpret_cast<vector_bfloat16_t &>(f1), z_bf, vp);
            asc_add(x0, x0, f0, m32);
            asc_add(x1, x1, f1, m32);
        }
        asc_storealign(ub_sum4 + m * 128, x0, m32);
        asc_storealign(ub_sum4 + m * 128 + 64, x1, m32);
    }
}

template <bool Final>
__simd_vf__ __forceinline__ void vf_res_acc_6x80(__ubuf__ float *ub_w2, __ubuf__ float *ub_acc, int32_t M,
                                                 int32_t is_first, __ubuf__ bfloat16_t *ub_bf) {
    vector_bool m_all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_16 = asc_create_mask_b32(PAT_VL16);
#pragma unroll 1
    for (int32_t m = 0; m < static_cast<int32_t>(Cfg::rows); ++m) {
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
            vector_bool full = asc_create_mask_b16(PAT_ALL);
            asc_storealign(ub_bf + m * 128, b0, full); // MTE3 consumes only 80
        } else {
            asc_storealign(ub_acc + m * 128, s0, m_all);
            asc_storealign(ub_acc + m * 128 + 64, s1, m_16);
        }
    }
}
