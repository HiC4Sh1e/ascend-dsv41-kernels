#pragma once

// Accumulate eight BF16 stripes in FP32 in peer order. Each vector holds
// one half of the 128-column stripe.
__simd_callee__ __forceinline__ void res_sum8(__ubuf__ bfloat16_t *ub_in, int32_t m, vector_float &x0, vector_float &x1,
                                              vector_bfloat16_t z_bf, vector_bool m32) {
    int32_t off = m * 128;
    vector_bfloat16_t vp;
    asc_loadalign(vp, ub_in + off);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(x0), reinterpret_cast<vector_bfloat16_t &>(x1), z_bf, vp);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
        vector_float f0, f1;
        asc_loadalign(vp, ub_in + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)) + off);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(f0), reinterpret_cast<vector_bfloat16_t &>(f1), z_bf, vp);
        asc_add(x0, x0, f0, m32);
        asc_add(x1, x1, f1, m32);
    }
}

__simd_vf__ __forceinline__ void vf_res_sum8_f32(__ubuf__ bfloat16_t *ub_in, __ubuf__ float *ub_out, int32_t M) {
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        vector_float x0, x1;
        res_sum8(ub_in, m, x0, x1, z_bf, m32);
        asc_storealign(ub_out + m * 128, x0, m32);
        asc_storealign(ub_out + m * 128 + 64, x1, m32);
    }
}

// BS=2 combines the partial sum of peers 0..3 with four BF16 stripes.
// The owner path supplies the complete FP32 stripe to the same BF16 boundary.
enum class ResidualInput { SplitPeers, OwnerSum };

template <ResidualInput Input>
__simd_vf__ __forceinline__ void vf_res_mhc_128_post_inplace(__ubuf__ uint8_t *ub_in, int32_t M) {
    __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
    __ubuf__ float *ub_y_f32 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
    __ubuf__ float *ub_sq_out = reinterpret_cast<__ubuf__ float *>(Ub::sq.offset);
    __ubuf__ float *ub_coeff = reinterpret_cast<__ubuf__ float *>(Ub::coeff.offset);
    static_assert(Ub::dense_hc.offset + Cfg::rows * 4u * 256u <= Ub::residual.offset);
    auto *dense_hc = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::dense_hc.offset);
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
        // Consume [4..23] in FMA order, then [0..3] in output order.
        // Post-update uses element offsets and keeps just two scalar cursors.
        __ubuf__ float *cm = ub_coeff + m * 32;
        __ubuf__ float *post = cm + 4;
        vector_bfloat16_t vp;
        vector_float x0, x1;
        if constexpr (Input == ResidualInput::SplitPeers) {
            const int32_t off = m * 128;
            auto *ub_sum4 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
            auto *ub_hi4 = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_in) +
                           4 * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns));
            asc_loadalign(x0, ub_sum4 + off);
            asc_loadalign(x1, ub_sum4 + off + 64);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                vector_float f0, f1;
                asc_loadalign(vp, ub_hi4 + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)) + off);
                asc_intlv(reinterpret_cast<vector_bfloat16_t &>(f0), reinterpret_cast<vector_bfloat16_t &>(f1), z_bf,
                          vp);
                asc_add(x0, x0, f0, m32);
                asc_add(x1, x1, f1, m32);
            }
        } else {
            auto *ub_f32_in = reinterpret_cast<__ubuf__ float *>(ub_in);
            asc_loadalign(x0, ub_f32_in + m * 128);
            asc_loadalign(x1, ub_f32_in + m * 128 + 64);
        }
        // Keep the original BF16 boundary in registers.
        vector_bfloat16_t high;
        asc_float2bfloat16_rn(vp, x0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(high, x1, m32, ASC_POSITION_EVEN);
        asc_deintlv(vp, high, vp, high);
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
        asc_storealign(dense_hc + 0 + m * 16, b0, static_cast<uint16_t>(Cfg::rows), 0, m16);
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
        asc_storealign(dense_hc + 1u * (Cfg::rows * Cfg::stripe_columns) + m * 16, b0, static_cast<uint16_t>(Cfg::rows),
                       0, m16);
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
        asc_storealign(dense_hc + 2u * (Cfg::rows * Cfg::stripe_columns) + m * 16, b0, static_cast<uint16_t>(Cfg::rows),
                       0, m16);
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
        asc_storealign(dense_hc + 3u * (Cfg::rows * Cfg::stripe_columns) + m * 16, b0, static_cast<uint16_t>(Cfg::rows),
                       0, m16);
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

__simd_vf__ __forceinline__ void vf_res_rmsnorm_fp4_only_128(int32_t M) {
    vector_float inv;
    inv = res_inv_rms_40x64_bs4(reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset), 1e-20f, 1.0f / 5120.0f);
    __ubuf__ float *ub_y_f32 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
    __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
    __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::yq.offset);
    __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf.offset);
    vector_bfloat16_t z_bf, vw;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m8 = asc_create_mask_b8(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m32);
    vector_float w0, w1;
    asc_loadalign(vw, ub_nw);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(w0), reinterpret_cast<vector_bfloat16_t &>(w1), z_bf, vw);
    vector_uint32_t z_u32, v_254, v_32, v_sf_u32;
    vector_int32_t lane;
    asc_arange(lane, 0);
    asc_duplicate_scalar(z_u32, 0u, m32);
    asc_duplicate_scalar(v_254, 254u, m32);
    asc_duplicate_scalar(v_32, 32u, m32);
    asc_duplicate_scalar(v_sf_u32, 0u, m32);
    constexpr uint32_t kSFOffset = 0x0C00001u, kMinPlusOff = 0x0800000u + kSFOffset;

#pragma unroll
    for (int32_t mp = 0; mp < static_cast<int32_t>(Cfg::rows); mp += 2) {
        if (mp >= M) continue;
        // Store the scale for each live row at the stride expected by QKV.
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
                asc_storealign(reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::bf16.offset) + m * 128, rb0, m16);
                asc_intlv(reinterpret_cast<vector_bfloat16_t &>(y0), reinterpret_cast<vector_bfloat16_t &>(y1), z_bf,
                          rb0);

                {
                    vector_int16_t lane_i16;
                    asc_arange(lane_i16, 0);
                    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t &>(lane_i16);
                    vector_uint16_t v_7fff, v254_16, z_u16, one_u16, p16, p16_0, p16_1, unused16;
                    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m16);
                    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m16);
                    asc_duplicate_scalar(z_u16, static_cast<uint16_t>(0u), m16);
                    asc_duplicate_scalar(one_u16, static_cast<uint16_t>(1u), m16);
                    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m16);
                    vector_float iu0_f, iu1_f;
                    bf16_b32_scales<0x00C1u, 0x0141u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0_f, iu1_f);
                    asc_gather(p16_0, p16, z_u16);
                    asc_gather(p16_1, p16, one_u16);
                    vector_uint32_t p32_0, p32_1;
                    asc_intlv(reinterpret_cast<vector_uint16_t &>(p32_0), unused16, p16_0, z_u16);
                    asc_intlv(reinterpret_cast<vector_uint16_t &>(p32_1), unused16, p16_1, z_u16);
                    vector_bool ms;
                    asc_eq_scalar(ms, lane, m, m32);
                    asc_select(v_sf_u32, p32_0, v_sf_u32, ms);
                    asc_eq_scalar(ms, lane, static_cast<int32_t>(Cfg::bm) + m, m32);
                    asc_select(v_sf_u32, p32_1, v_sf_u32, ms);
                    asc_mul(y0, y0, iu0_f, m32);
                    asc_mul(y1, y1, iu1_f, m32);
                }
                vector_bfloat16_t s0, s1;
                asc_float2bfloat16_rn(s0, y0, m32, ASC_POSITION_EVEN);
                asc_float2bfloat16_rn(s1, y1, m32, ASC_POSITION_EVEN);
                asc_deintlv(s0, s1, s0, s1);
                vector_fp4x2_e2m1_t fp4_v = asc_bfloat162e2m1x2_rn(s0, m16, ASC_DISPERSE_FIRST_QUARTER);
                vector_uint8_t t1, out_u8, tmp;
                asc_deintlv(t1, tmp, reinterpret_cast<vector_uint8_t &>(fp4_v),
                            reinterpret_cast<vector_uint8_t &>(fp4_v));
                asc_deintlv(out_u8, tmp, t1, t1);
                vector_bool bytes = asc_create_mask_b8(PAT_VL64);
                asc_storealign(ub_y_q + m * 64, out_u8, bytes);
            }
        }
    }
    vector_uint16_t sf_even, sf_odd;
    asc_deintlv(sf_even, sf_odd, reinterpret_cast<vector_uint16_t &>(v_sf_u32),
                reinterpret_cast<vector_uint16_t &>(v_sf_u32));
    asc_storealign(ub_sf_out, sf_even, m16);
}

__simd_vf__ __forceinline__ void vf_res_rmsnorm_fp8_only_128(int32_t M) {
    vector_float inv =
        res_inv_rms_40x64_bs4(reinterpret_cast<__ubuf__ float *>(Ub::all_sq.offset), 1e-20f, 1.0f / 5120.0f);
    __ubuf__ float *ub_y_f32 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
    __ubuf__ bfloat16_t *ub_nw = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::norm.offset);
    __ubuf__ uint8_t *ub_y_q = reinterpret_cast<__ubuf__ uint8_t *>(Ub::q8.offset);
    __ubuf__ uint16_t *ub_sf_out = reinterpret_cast<__ubuf__ uint16_t *>(Ub::sf8.offset);
    vector_bfloat16_t z_bf, vw;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_float w0, w1;
    asc_loadalign(vw, ub_nw);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(w0), reinterpret_cast<vector_bfloat16_t &>(w1), z_bf, vw);
    vector_bool bytes128 = asc_create_mask_b8(PAT_VL128);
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

#pragma unroll 1
    for (int32_t mp = 0; mp < static_cast<int32_t>(Cfg::rows); mp += 2) {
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
                asc_storealign(reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::bf16.offset) + m * 128, rb0, m16);
                asc_intlv(reinterpret_cast<vector_bfloat16_t &>(y0), reinterpret_cast<vector_bfloat16_t &>(y1), z_bf,
                          rb0);

                vector_uint16_t p16, p16_brc;
                vector_float iu0, iu1;
                ep8_bf16_b32_scales<0x03E1u, 0x0461u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
                asc_gather(p16_brc, p16, idx_01);
                vector_bool ms;
                asc_eq_scalar(ms, lane_mod16, static_cast<uint16_t>(m), m16);
                asc_and(ms, ms, m32_b16, m16);
                asc_select(v_sf_16, p16_brc, v_sf_16, ms);
                asc_mul(y0, y0, iu0, m32);
                asc_mul(y1, y1, iu1, m32);
                vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(y0, m32, ASC_DISPERSE_FIRST_QUARTER);
                vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(y1, m32, ASC_DISPERSE_FIRST_QUARTER);
                vector_uint8_t e01, out_u8, tmp;
                asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
                asc_deintlv(out_u8, tmp, e01, e01);
                asc_storealign(ub_y_q + m * 128, out_u8, bytes128);
            }
        }
    }
    asc_storealign(ub_sf_out, v_sf_16, m16);
}
