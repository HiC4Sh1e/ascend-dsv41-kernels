#pragma once

__simd_vf__ __forceinline__ void vf_res_qkv_sq64(__ubuf__ float *ub_in, __ubuf__ float *ub_sq, int32_t M) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        vector_float v, v2, dummy;
        asc_loadalign(v, ub_in + m * 64);
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, v, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b0);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(v), reinterpret_cast<vector_bfloat16_t &>(dummy), z_bf, b0);
        asc_storealign(ub_in + m * 64, v, m32);
        asc_mul(v2, v, v, m32);
        asc_reduce_sum(v2, v2, m32);
        asc_storealign_1st(ub_sq + m, v2);
    }
}

// RMS helpers for 32-float per-tile qkv_sq and 64-float per-stripe scratch_sq
template <int32_t NVecs>
__simd_callee__ __forceinline__ vector_float res_inv_rms_qkv_bs4(__ubuf__ float *ub_all_sq, float eps, float inv_dim) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_float s;
    asc_loadalign(s, ub_all_sq);
#pragma unroll 1
    for (int32_t i = 1; i < NVecs; ++i) {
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
__simd_callee__ __forceinline__ vector_float res_inv_rms_40x64_bs4(__ubuf__ float *ub_all_sq, float eps,
                                                                   float inv_dim) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_float s;
    asc_loadalign(s, ub_all_sq);
#pragma unroll 4
    for (int32_t i = 1; i < 40; ++i) {
        vector_float v;
        asc_loadalign(v, ub_all_sq + i * 64);
        asc_add(s, s, v, m32);
    }
    vector_float one;
    asc_mul_scalar(s, s, inv_dim, m32);
    asc_add_scalar(s, s, eps, m32);
    asc_sqrt(s, s, m32);
    asc_duplicate_scalar(one, 1.0f, m32);
    asc_div(s, one, s, m32);
    return s;
}

__simd_vf__ __forceinline__ void vf_res_qkv_reduce_inv_rms(__ubuf__ float *ub_all_sq, __ubuf__ float *ub_inv_rms,
                                                           float eps, int32_t n_tiles, float inv_dim) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_float s;
    asc_loadalign(s, ub_all_sq);
    int32_t n_vecs = (n_tiles + 1) >> 1;
#pragma unroll 1
    for (int32_t i = 1; i < n_vecs; ++i) {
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
    asc_storealign(ub_inv_rms, s, m32);
}

__simd_vf__ __forceinline__ void vf_res_rmsnorm_q_fp8_mx64(__ubuf__ float *ub_in, __ubuf__ bfloat16_t *ub_w,
                                                           __ubuf__ float *ub_stats, __ubuf__ uint8_t *ub_q,
                                                           __ubuf__ int16_t *ub_sf, int32_t M) {
    vector_float inv;
    inv = res_inv_rms_qkv_bs4<10>(ub_stats, 1e-6f, 1.0f / 1280.0f);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi;
    asc_not(m_hi, m_lo, m32);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m8 = asc_create_mask_b8(PAT_ALL);
    vector_bfloat16_t z_bf, wb;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    asc_loadalign(wb, ub_w);
    vector_float wf, wf_hi;
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(wf), reinterpret_cast<vector_bfloat16_t &>(wf_hi), z_bf, wb);
    vector_int16_t lane_i16;
    asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t &>(lane_i16);
    vector_uint16_t v_7fff, v254_16, v_1, idx_01_m, v_sf_16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m16);
    asc_duplicate_scalar(v_1, static_cast<uint16_t>(1u), m16);
    asc_duplicate_scalar(v_sf_16, static_cast<uint16_t>(0u), m16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m16);
    asc_and(idx_01_m, lane16, v_1, m16);

#pragma unroll 1
    for (int32_t mp = 0; mp < static_cast<int32_t>(Cfg::rows); mp += 2) {
        if (mp >= M) continue;
        int32_t m0 = mp, m1 = (mp + 1 < M) ? (mp + 1) : mp;
        vector_float z0, z1, ir0, ir1;
        asc_loadalign(z0, ub_in + m0 * 64);
        asc_loadalign(z1, ub_in + m1 * 64);
        vector_uint32_t row;
        asc_duplicate_scalar(row, static_cast<uint32_t>(m0), m32);
        asc_gather(ir0, inv, row);
        asc_duplicate_scalar(row, static_cast<uint32_t>(m1), m32);
        asc_gather(ir1, inv, row);
        asc_mul(z0, z0, ir0, m32);
        asc_mul(z0, z0, wf, m32);
        asc_mul(z1, z1, ir1, m32);
        asc_mul(z1, z1, wf, m32);
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, z0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, z1, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);

        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(z0), reinterpret_cast<vector_bfloat16_t &>(z1), z_bf, b0);

        vector_uint16_t p16, p16_brc;
        vector_float iu0, iu1;
        ep8_bf16_b32_scales<0x03E1u, 0x0461u>(b0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
        asc_gather(p16_brc, p16, idx_01_m);
        vector_bool m_ge, m_lt, m_pair;
        asc_gt_scalar(m_ge, lane16, static_cast<uint16_t>(mp == 0 ? 65535u : mp - 1), m16);
        const uint16_t hi_lim = static_cast<uint16_t>((mp + 1 < M) ? (mp + 2) : (mp + 1));
        asc_lt_scalar(m_lt, lane16, hi_lim, m16);
        if (mp == 0) {
            m_pair = m_lt;
        } else {
            asc_and(m_pair, m_ge, m_lt, m16);
        }
        asc_select(v_sf_16, p16_brc, v_sf_16, m_pair);
        asc_mul(z0, z0, iu0, m32);
        asc_mul(z1, z1, iu1, m32);
        vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(z0, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(z1, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t e01, out_u8, tmp;
        asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
        asc_deintlv(out_u8, tmp, e01, e01);
        asc_storealign(ub_q + (mp >> 1) * 256, out_u8, m8);
    }
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t *>(ub_sf), v_sf_16, m16);
}

__simd_vf__ __forceinline__ void vf_res_rmsnorm_kv_64(__ubuf__ float *ub_in, __ubuf__ bfloat16_t *ub_w,
                                                      __ubuf__ float *ub_inv_rms, __ubuf__ float *ub_cos,
                                                      __ubuf__ float *ub_sin, __ubuf__ bfloat16_t *ub_bf, int32_t M,
                                                      int32_t do_rope) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t z_bf, wb;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    asc_loadalign(wb, ub_w);
    vector_float wf, wf_hi;
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(wf), reinterpret_cast<vector_bfloat16_t &>(wf_hi), z_bf, wb);
    vector_int32_t lane, mask1, swap_i;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask1, 1, m32);
    asc_xor(swap_i, lane, mask1, m32);
    vector_int32_t bit0;
    asc_and(bit0, lane, mask1, m32);
    vector_bool m_even;
    asc_eq_scalar(m_even, bit0, 0, m32);
    vector_float v_neg1, v_pos1, sign_v;
    asc_duplicate_scalar(v_neg1, -1.0f, m32);
    asc_duplicate_scalar(v_pos1, 1.0f, m32);
    asc_select(sign_v, v_neg1, v_pos1, m_even);

#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        vector_float z, ir;
        asc_loadalign(z, ub_in + m * 64);
        asc_loadalign_brc_elem(ir, ub_inv_rms + m);
        asc_mul(z, z, ir, m32);
        asc_mul(z, z, wf, m32);
        if (do_rope) {
            vector_float vc, vs, z_sw, t0, t1;
            asc_loadalign(vc, ub_cos + m * 64);
            asc_loadalign(vs, ub_sin + m * 64);
            asc_gather(z_sw, z, reinterpret_cast<vector_uint32_t &>(swap_i));
            asc_mul(t0, z, vc, m32);
            asc_mul(t1, z_sw, vs, m32);
            asc_mul(t1, t1, sign_v, m32);
            asc_add(z, t0, t1, m32);
        }
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, z, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b0);
        asc_storealign(ub_bf + m * 128, b0, m16);
    }
}

// Q_b fused RoPE on last 64 dims of each 512-dim head.
// For bid 0..31: head = bid / 4, col_in_head = (bid % 4) * 128; RoPE applies to cols 448..511 -> (bid % 4) == 3, second
// 64 floats.
__simd_vf__ __forceinline__ void vf_res_cvt_qb_rope_bf16(__ubuf__ float *ub_src, __ubuf__ float *ub_cos,
                                                         __ubuf__ float *ub_sin, __ubuf__ bfloat16_t *ub_dst,
                                                         int32_t M) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_int32_t lane, mask1, swap_i, bit0;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask1, 1, m32);
    asc_xor(swap_i, lane, mask1, m32);
    asc_and(bit0, lane, mask1, m32);
    vector_bool m_even;
    asc_eq_scalar(m_even, bit0, 0, m32);
    vector_float v_neg1, v_pos1, sign_v;
    asc_duplicate_scalar(v_neg1, -1.0f, m32);
    asc_duplicate_scalar(v_pos1, 1.0f, m32);
    asc_select(sign_v, v_neg1, v_pos1, m_even);

#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        vector_float f0, f1, vc, vs, f1_sw, t0, t1;
        asc_loadalign(f0, ub_src + m * 128);
        asc_loadalign(f1, ub_src + m * 128 + 64);
        asc_loadalign(vc, ub_cos + m * 64);
        asc_loadalign(vs, ub_sin + m * 64);
        asc_gather(f1_sw, f1, reinterpret_cast<vector_uint32_t &>(swap_i));
        asc_mul(t0, f1, vc, m32);
        asc_mul(t1, f1_sw, vs, m32);
        asc_mul(t1, t1, sign_v, m32);
        asc_add(f1, t0, t1, m32);
        vector_bfloat16_t b0, b1;
        asc_float2bfloat16_rn(b0, f0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b1, f1, m32, ASC_POSITION_EVEN);
        asc_deintlv(b0, b1, b0, b1);
        asc_storealign(ub_dst + m * 128, b0, m16);
    }
}
