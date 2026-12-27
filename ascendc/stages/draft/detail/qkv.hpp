#pragma once

#include "../device.hpp"
#include "quantize.hpp"

namespace dsv41::draft {

__simd_vf__ __forceinline__ void vf_qkv_sq64(__ubuf__ float *ub_in, __ubuf__ float *ub_sq, int32_t M) {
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

__simd_vf__ __forceinline__ void vf_qkv_reduce_inv_rms(__ubuf__ float *ub_all_sq, __ubuf__ float *ub_inv_rms, float eps,
                                                       int32_t n_tiles, float inv_dim) {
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
    vector_int32_t lane, sh32, sh16;
    asc_arange(lane, 0);
    asc_add_scalar(sh32, lane, 32, m32);
    asc_add_scalar(sh16, lane, 16, m32);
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
// Q_a RMSNorm -> MXFP8 ([M, 64] packed in row-pairs at ub_q + pair*256: [0..63]=row mp, [64..127]=row mp+1)
__simd_vf__ __forceinline__ void vf_rmsnorm_q_fp8_mx64(__ubuf__ float *ub_in, __ubuf__ bfloat16_t *ub_w,
                                                       __ubuf__ float *ub_stats, __ubuf__ uint8_t *ub_q,
                                                       __ubuf__ int16_t *ub_sf, int32_t M) {
    vector_float inv = inv_rms<5>(ub_stats, 1e-6f, 1.0f / 1280.0f);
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
        vector_float a0, a1, r0, r1, r2, r3, am0, am1;
        asc_abs(a0, z0, m32);
        asc_abs(a1, z1, m32);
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
        vector_uint32_t su0 = reinterpret_cast<vector_uint32_t &>(am0);
        vector_uint32_t su1 = reinterpret_cast<vector_uint32_t &>(am1);
        asc_max_scalar(su0, su0, kSF8MinPlus, m32);
        asc_max_scalar(su1, su1, kSF8MinPlus, m32);
        asc_add_scalar(su0, su0, static_cast<uint32_t>(-kSF8Offset), m32);
        asc_add_scalar(su1, su1, static_cast<uint32_t>(-kSF8Offset), m32);
        asc_shiftright_scalar(su0, su0, 23u, m32);
        asc_shiftright_scalar(su1, su1, 23u, m32);
        asc_min(su0, su0, v_254, m32);
        asc_min(su1, su1, v_254, m32);
        vector_uint32_t l0, h0, l1, h1, p0, p1;
        asc_gather(l0, su0, z_u32);
        asc_gather(h0, su0, v_32);
        asc_shiftleft_scalar(h0, h0, 8u, m32);
        asc_or(p0, l0, h0, m32);
        asc_gather(l1, su1, z_u32);
        asc_gather(h1, su1, v_32);
        asc_shiftleft_scalar(h1, h1, 8u, m32);
        asc_or(p1, l1, h1, m32);
        vector_bool ms;
        asc_eq_scalar(ms, lane, m0, m32);
        asc_select(v_sf_u32, p0, v_sf_u32, ms);
        if (mp + 1 < M) {
            asc_eq_scalar(ms, lane, m1, m32);
            asc_select(v_sf_u32, p1, v_sf_u32, ms);
        }
        vector_uint32_t iu0, iu1;
        asc_sub(iu0, v_254, su0, m32);
        asc_shiftleft_scalar(iu0, iu0, 23u, m32);
        asc_sub(iu1, v_254, su1, m32);
        asc_shiftleft_scalar(iu1, iu1, 23u, m32);
        asc_mul(z0, z0, reinterpret_cast<vector_float &>(iu0), m32);
        asc_mul(z1, z1, reinterpret_cast<vector_float &>(iu1), m32);
        vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(z0, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(z1, m32, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t e01, out_u8, tmp;
        asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t &>(f0), reinterpret_cast<vector_uint8_t &>(f1));
        asc_deintlv(out_u8, tmp, e01, e01);
        asc_storealign(ub_q + (mp >> 1) * 256, out_u8, m8);
    }
    vector_uint16_t sf_ev, sf_od;
    asc_deintlv(sf_ev, sf_od, reinterpret_cast<vector_uint16_t &>(v_sf_u32),
                reinterpret_cast<vector_uint16_t &>(v_sf_u32));
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t *>(ub_sf), sf_ev, m16);
}

__simd_vf__ __forceinline__ void vf_rmsnorm_kv_64(__ubuf__ float *ub_in, __ubuf__ bfloat16_t *ub_w,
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

__simd_vf__ __forceinline__ void vf_cvt_qb_rope_bf16(__ubuf__ float *ub_src, __ubuf__ float *ub_cos,
                                                     __ubuf__ float *ub_sin, __ubuf__ bfloat16_t *ub_dst, int32_t M) {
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

__aicore__ __forceinline__ void stage_qkv(uint32_t bid, const __gm__ LayerDesc &dn, bool nz_weights,
                                          asc_load_l2_cache_mode qkva_l2) {
    constexpr uint32_t BM = Shape::bm, BN = 64, BK = 1024, kL1S = 5, kSFPairs = 80;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a_n(BM, BK, L1Map::bank.offset);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b_n(BN, BK, l1a_n.offset(kL1S));
    constexpr l1_ptr<int16_t> l1_sfa_n(BM, kSFPairs, l1b_n.offset(kL1S));
    constexpr l1_ptr<int16_t> l1_sfb_n(BN, kSFPairs, l1_sfa_n.offset(1));
    static_assert(l1_sfb_n.offset(1) <= L1Map::bank.bytes);
    const gm_ptr<float8_e4m3_t, Major::K> gm_bn(
        kHiddenSize, static_cast<uintptr_t>(dn.words[static_cast<unsigned>(DescCol::WQKVA_Q)]));
    const gm_ptr<int16_t, Major::MN> gm_sfbn(
        kQkvN, static_cast<uintptr_t>(dn.words[static_cast<unsigned>(DescCol::WQKVA_SF)]));
    const uint32_t n0 = bid * BN;
    res_load_sf_b(nz_weights, l1_sfb_n[0], gm_sfbn, n0, 0, BN, kSFPairs, 1u, qkva_l2);
    if (nz_weights)
        res_load_w_b(true, l1b_n[0], gm_bn, n0, 0, BN, 5u * BK, qkva_l2);
    else {
        for (uint32_t kb = 0; kb < 5u; ++kb) res_load_w_b(false, l1b_n[kb], gm_bn, n0, kb * BK, BN, BK, qkva_l2);
    }
}

} // namespace dsv41::draft
