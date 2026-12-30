#pragma once
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"
#include "c_api/scalar_compute/scalar_compute.h"
#include "ca_primitives.hpp"

#ifndef RESIDENT_VERIFY_KRESM_DEFINED
#define RESIDENT_VERIFY_KRESM_DEFINED
#ifndef RESIDENT_VERIFY_M
#define RESIDENT_VERIFY_M 6
#endif
static constexpr int32_t kResM = RESIDENT_VERIFY_M;
static_assert(kResM == 6 || kResM == 8, "Resident Verify supports M in {6, 8}");
#endif
namespace ca_m {
static constexpr int64_t  kM              = static_cast<int64_t>(kResM);
static constexpr int64_t  kQliPerPair     = (kResM == 6) ? 10 : 8;          // 3x10=30 vs 4x8=32
static constexpr int64_t  kQliActive32k   = (kResM == 6) ? 30 : 32;
static constexpr int64_t  kQliPerTok      = (kResM == 6) ? 5 : 4;           // 6x5=30 vs 8x4=32
static constexpr int64_t  kQliActiveGt32k = (kResM == 6) ? 30 : 32;
static constexpr int64_t  kQliClamp       = kM - 2;                         // 4 vs 6
static constexpr uint64_t kWinReg2Off     = 8704ull + static_cast<uint64_t>(kResM) * 3072ull; // 27136 vs 33280
static constexpr uint64_t kUbShiftSin     = (kResM > 6) ? 512ull : 0ull;
static constexpr uint64_t kUbShiftBody    = (kResM > 6) ? 1024ull : 0ull;
static constexpr uint64_t kUbShiftSf      = (kResM > 6) ? 1280ull : 0ull;
} // namespace ca_m

namespace ca_tp8 {

// Direct-UB Slot 58: 64 KiB private arena for Token-Owner TP8 Indexer self-tagged push.
// Layout inside local_base + kTp8IdxBase:
//   [0 .. 16383]     : Bank 0 (8 sender slots x 2048 B max; 1 KiB used for ctx<=16K, 2 KiB for >16K)
//   [16384 .. 32767] : Bank 1 (8 sender slots x 2048 B max)
//   [32768 + r*64]   : per-consumer-worker epoch counter (r = 0..7, 64B-aligned)
//   [32768 + 8*64]   : owner push epoch counter (64B-aligned)
static constexpr uint64_t kTp8IdxBase   = 58ull * 65536ull;
static constexpr uint64_t kTp8BankBytes = 16384ull;
static constexpr uint64_t kTp8EpBase    = kTp8IdxBase + 32768ull;
static constexpr uint64_t kTp8OwnerEp   = kTp8EpBase + 8ull * 64ull;

// Shared UB offsets inside shared_ca (143,520 B, all 256B-aligned):
static constexpr uint64_t kUbScores  = 0ull;
static constexpr uint64_t kUbRawIdx  = 32768ull;
static constexpr uint64_t kUbBitmap  = 65536ull;
static constexpr uint64_t kUbSorted  = 98304ull;
static constexpr uint64_t kUbOutI32  = 102400ull;
static constexpr uint64_t kUbGidx    = 110592ull;
static constexpr uint64_t kUbPacked  = 126976ull;
static constexpr uint64_t kUbRx      = 129024ull;
static constexpr uint64_t kUbZeros   = 131072ull;
static constexpr uint64_t kUbFlag    = 133120ull;

__aicore__ inline uint16_t ffts_cfg(uint16_t flagId, uint16_t mode) {
    return static_cast<uint16_t>(0x1u + ((mode & 0x3u) << 4) + ((flagId & 0xfu) << 8));
}

__aicore__ inline int32_t vis_ratio1(
    int32_t used, int32_t t_valid, const __gm__ int64_t* pos_gm, int32_t tok) {
    if (tok >= t_valid) return 0;
    int32_t p1 = static_cast<int32_t>(pos_gm[tok]) + 1;
    int32_t u1 = used - t_valid + tok + 1;
    int32_t v = (p1 < u1) ? p1 : u1;
    return (v > 0) ? v : 0;
}

__aicore__ inline int32_t vis_ratio2(
    int32_t used, int32_t residual, int32_t t_valid, const __gm__ int64_t* pos_gm, int32_t tok) {
    if (tok >= t_valid) return 0;
    int32_t u = (used * 2 + residual - t_valid + tok + 1) >> 1;
    int32_t p = (static_cast<int32_t>(pos_gm[tok]) + 1) >> 1;
    if (p > used) p = used;
    if (p < 0) p = 0;
    int32_t v = (u < p) ? u : p;
    return (v > 0) ? v : 0;
}

// =========================================================================
// 1-Token RoPE + MXFP4 Quantization (replaces M-token vf3/vf7 on owner ranks!)
// Exact bit-for-bit match to ca1::vf3 / ca2::vf3 / ca3::vf7 for token `tok`.
// =========================================================================
__simd_vf__ inline void vf_rope_fp4_1tok(
    __ubuf__ bfloat16_t* buf_q,
    __ubuf__ float* buf_sin,
    __ubuf__ float* buf_cos,
    __ubuf__ uint8_t* buf_out_q,
    __ubuf__ uint8_t* buf_out_sf,
    int32_t tok) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m16_8 = asc_create_mask_b16(PAT_VL8);

    // 1. RoPE on token `tok` dims [64..127] (1 iteration instead of kResM!)
    vector_int32_t lane; asc_arange(lane, 0);
    vector_int32_t v_one_i; asc_duplicate_scalar(v_one_i, 1, m32);
    vector_int32_t v_xor; asc_xor(v_xor, lane, v_one_i, m32);
    vector_int32_t v_odd; asc_and(v_odd, lane, v_one_i, m32);
    vector_float v_p1; asc_duplicate_scalar(v_p1, 1.0f, m32);
    vector_float v_m1; asc_duplicate_scalar(v_m1, -1.0f, m32);
    vector_int32_t v_z0; asc_duplicate_scalar(v_z0, 0, m32);
    vector_bool m_odd; asc_ne(m_odd, v_odd, v_z0, m32);
    vector_float v_sign; asc_select(v_sign, v_p1, v_m1, m_odd);

    int32_t q_off = tok * 128 + 64;
    int32_t cs_off = tok * 64;
    vector_float v_bfu, v_f32;
    asc_loadalign_unpack(*reinterpret_cast<vector_bfloat16_t*>(&v_bfu), buf_q + q_off);
    asc_bfloat162float(v_f32, *reinterpret_cast<vector_bfloat16_t*>(&v_bfu), m32);
    vector_int32_t v_swp;
    asc_gather(v_swp, reinterpret_cast<vector_int32_t&>(v_f32), reinterpret_cast<vector_uint32_t&>(v_xor));
    vector_float v_rot;
    asc_mul(v_rot, reinterpret_cast<vector_float&>(v_swp), v_sign, m32);
    vector_float v_sin, v_cos, v_qc;
    asc_loadalign(v_sin, buf_sin + cs_off);
    asc_loadalign(v_cos, buf_cos + cs_off);
    asc_mul(v_qc, v_f32, v_cos, m32);
    asc_madd(v_rot, v_sin, v_qc, m32);
    vector_bfloat16_t v_rq;
    asc_float2bfloat16_rn(v_rq, v_rot, m32, ASC_POSITION_EVEN);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(buf_q + q_off),
                        *reinterpret_cast<vector_uint32_t*>(&v_rq), m32);
    asc_mem_bar(VST_VLD);

    // 2. MXFP4 quant on single 2-token pair (pair = tok & ~1) instead of kResM/2 pairs!
    int32_t pair_off = (tok & ~1) * 128;
    vector_uint16_t v_7fff; asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(32767), m16);
    vector_bfloat16_t ve, vo;
    asc_loadalign_deintlv(ve, vo, buf_q + pair_off);
    vector_uint16_t& re = reinterpret_cast<vector_uint16_t&>(ve);
    vector_uint16_t& ro = reinterpret_cast<vector_uint16_t&>(vo);
    vector_uint16_t ae, ao, amax, dbmax;
    asc_and(ae, re, v_7fff, m16);
    asc_and(ao, ro, v_7fff, m16);
    asc_max(amax, ae, ao, m16);
    asc_reduce_max_datablock(dbmax, amax, m16);

    vector_uint16_t v_63;  asc_duplicate_scalar(v_63,  static_cast<uint16_t>(63),  m16);
    vector_uint16_t v_3;   asc_duplicate_scalar(v_3,   static_cast<uint16_t>(3),   m16);
    vector_uint16_t v_2;   asc_duplicate_scalar(v_2,   static_cast<uint16_t>(2),   m16);
    vector_uint16_t v_254; asc_duplicate_scalar(v_254, static_cast<uint16_t>(254), m16);
    vector_uint16_t v_add, v_exp, v_clmp, v_sf, v_inv_e, v_inv_bf;
    asc_add(v_add, dbmax, v_63, m16);
    asc_shiftright_scalar(v_exp, v_add, 7, m16);
    asc_max(v_clmp, v_exp, v_3, m16);
    asc_sub(v_sf, v_clmp, v_2, m16);
    asc_sub(v_inv_e, v_254, v_sf, m16);
    asc_shiftleft_scalar(v_inv_bf, v_inv_e, 7, m16);

    vector_uint16_t ar16, idx16, brc_inv;
    asc_arange(reinterpret_cast<vector_int16_t&>(ar16), static_cast<int16_t>(0));
    asc_shiftright_scalar(idx16, ar16, 4, m16);
    asc_gather(brc_inv, v_inv_bf, idx16);
    vector_bfloat16_t& r_inv = reinterpret_cast<vector_bfloat16_t&>(brc_inv);

    vector_uint16_t v_1;   asc_duplicate_scalar(v_1,   static_cast<uint16_t>(1),   m16);
    vector_uint16_t v_0;   asc_duplicate_scalar(v_0,   static_cast<uint16_t>(0),   m16);
    vector_uint16_t v_31;  asc_duplicate_scalar(v_31,  static_cast<uint16_t>(31),  m16);
    vector_uint16_t v_252; asc_duplicate_scalar(v_252, static_cast<uint16_t>(252), m16);
    vector_uint16_t v_8;   asc_duplicate_scalar(v_8,   static_cast<uint16_t>(8),   m16);

    // Even lane quant
    vector_bfloat16_t se; asc_mul(se, ve, r_inv, m16);
    vector_uint16_t me; asc_and(me, reinterpret_cast<vector_uint16_t&>(se), v_7fff, m16);
    vector_bool mgt1, mgt2, mlt3, msgn;
    vector_uint16_t q1, q2, q3, q4, q5, q6, qe, qo;
    asc_gt_scalar(mgt1, me, static_cast<uint16_t>(16000), m16); asc_select(q1, v_1, v_0, mgt1);
    asc_gt_scalar(mgt2, me, static_cast<uint16_t>(16192), m16); asc_select(q2, v_2, q1, mgt2);
    asc_add(q3, me, v_31, m16); asc_shiftright_scalar(q4, q3, 6, m16); asc_sub(q5, q4, v_252, m16);
    asc_lt_scalar(mlt3, me, static_cast<uint16_t>(16256), m16); asc_select(q6, q2, q5, mlt3);
    asc_gt_scalar(msgn, re, static_cast<uint16_t>(32768), m16);
    asc_or(qe, q6, v_8, m16); asc_select(qe, qe, q6, msgn);

    // Odd lane quant
    vector_bfloat16_t so; asc_mul(so, vo, r_inv, m16);
    vector_uint16_t mo; asc_and(mo, reinterpret_cast<vector_uint16_t&>(so), v_7fff, m16);
    asc_gt_scalar(mgt1, mo, static_cast<uint16_t>(16000), m16); asc_select(q1, v_1, v_0, mgt1);
    asc_gt_scalar(mgt2, mo, static_cast<uint16_t>(16192), m16); asc_select(q2, v_2, q1, mgt2);
    asc_add(q3, mo, v_31, m16); asc_shiftright_scalar(q4, q3, 6, m16); asc_sub(q5, q4, v_252, m16);
    asc_lt_scalar(mlt3, mo, static_cast<uint16_t>(16256), m16); asc_select(q6, q2, q5, mlt3);
    asc_gt_scalar(msgn, ro, static_cast<uint16_t>(32768), m16);
    asc_or(qo, q6, v_8, m16); asc_select(qo, qo, q6, msgn);

    vector_uint16_t qo_hi, q_pk;
    asc_shiftleft_scalar(qo_hi, qo, 4, m16);
    asc_or(q_pk, qe, qo_hi, m16);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(buf_out_q), q_pk, m16);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(buf_out_sf), v_sf, m16_8);
    asc_mem_bar(VST_VLD);
}

// =========================================================================
// Fast 1 KiB 14-bit Self-Tagged Packing (0x8080, used <= 16384 && vis >= 512)
// Self-tagged 14-bit encoding: 0x8080 | (id & 0x7F) | ((id & 0x3F80) << 1)
// =========================================================================
__simd_vf__ inline void vf_pack_14b_u16(
    const __ubuf__ int32_t* in_i32, __ubuf__ uint16_t* out_u16) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v_tag; asc_duplicate_scalar(v_tag, static_cast<uint16_t>(0x8080u), m16);
    vector_uint16_t v_lo;  asc_duplicate_scalar(v_lo,  static_cast<uint16_t>(0x007Fu), m16);
    vector_uint16_t v_hi;  asc_duplicate_scalar(v_hi,  static_cast<uint16_t>(0x3F80u), m16);
    #pragma unroll 4
    for (int32_t j = 0; j < 4; ++j) {
        vector_int32_t a, b;
        asc_loadalign(a, const_cast<__ubuf__ int32_t*>(in_i32) + j * 128);
        asc_loadalign(b, const_cast<__ubuf__ int32_t*>(in_i32) + j * 128 + 64);
        vector_uint16_t v, unused;
        asc_deintlv(v, unused, reinterpret_cast<vector_uint16_t&>(a), reinterpret_cast<vector_uint16_t&>(b));
        vector_uint16_t x, y, c;
        asc_and(x, v, v_lo, m16);
        asc_and(y, v, v_hi, m16);
        asc_shiftleft_scalar(y, y, 1, m16);
        asc_or(c, x, y, m16);
        asc_or(c, c, v_tag, m16);
        asc_storealign(out_u16 + j * 128, c, m16);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_check_ready_14b_u16(
    const __ubuf__ uint16_t* in_u16, __ubuf__ uint16_t* ub_flag) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t acc; asc_duplicate_scalar(acc, static_cast<uint16_t>(0x8080u), m16);
    #pragma unroll 4
    for (int32_t j = 0; j < 4; ++j) {
        vector_uint16_t w; asc_loadalign(w, const_cast<__ubuf__ uint16_t*>(in_u16) + j * 128);
        asc_and(acc, acc, w, m16);
    }
    vector_uint16_t rmin; asc_reduce_min(rmin, acc, m16);
    asc_storealign_1st(ub_flag, rmin);
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_unpack_14b_u16(
    const __ubuf__ uint16_t* in_u16, __ubuf__ int32_t* out_i32) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t v_lo; asc_duplicate_scalar(v_lo, static_cast<uint16_t>(0x007Fu), m16);
    vector_uint16_t v_hi; asc_duplicate_scalar(v_hi, static_cast<uint16_t>(0x3F80u), m16);
    vector_uint16_t v_z;  asc_duplicate_scalar(v_z,  static_cast<uint16_t>(0), m16);
    #pragma unroll 4
    for (int32_t j = 0; j < 4; ++j) {
        vector_uint16_t c, lo, hi, u;
        asc_loadalign(c, const_cast<__ubuf__ uint16_t*>(in_u16) + j * 128);
        asc_and(lo, c, v_lo, m16);
        asc_shiftright_scalar(hi, c, 1, m16);
        asc_and(hi, hi, v_hi, m16);
        asc_or(u, lo, hi, m16);
        vector_uint16_t o0, o1;
        asc_intlv(o0, o1, u, v_z);
        asc_storealign(out_i32 + j * 128,      reinterpret_cast<vector_int32_t&>(o0), m32);
        asc_storealign(out_i32 + j * 128 + 64, reinterpret_cast<vector_int32_t&>(o1), m32);
    }
    asc_mem_bar(VST_VLD);
}

// =========================================================================
// 2 KiB 28-bit Self-Tagged Packing (0x80808080u, ctx > 16384 up to 268M, or vis < 512)
// =========================================================================
__simd_vf__ inline void vf_pack_28b_u32(
    const __ubuf__ int32_t* in_i32, __ubuf__ uint32_t* out_u32) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t v_tag; asc_duplicate_scalar(v_tag, 0x80808080u, m32);
    vector_uint32_t v_m0;  asc_duplicate_scalar(v_m0,  0x0000007Fu, m32);
    vector_uint32_t v_m1;  asc_duplicate_scalar(v_m1,  0x00003F80u, m32);
    vector_uint32_t v_m2;  asc_duplicate_scalar(v_m2,  0x001FC000u, m32);
    vector_uint32_t v_m3;  asc_duplicate_scalar(v_m3,  0x0FE00000u, m32);
    #pragma unroll 8
    for (int32_t j = 0; j < 8; ++j) {
        vector_int32_t xi; asc_loadalign(xi, const_cast<__ubuf__ int32_t*>(in_i32) + j * 64);
        vector_uint32_t u = reinterpret_cast<vector_uint32_t&>(xi);
        vector_uint32_t b0, b1, b2, b3, c;
        asc_and(b0, u, v_m0, m32);
        asc_and(b1, u, v_m1, m32); asc_shiftleft_scalar(b1, b1, 1, m32);
        asc_and(b2, u, v_m2, m32); asc_shiftleft_scalar(b2, b2, 2, m32);
        asc_and(b3, u, v_m3, m32); asc_shiftleft_scalar(b3, b3, 3, m32);
        asc_or(c, v_tag, b0, m32);
        asc_or(c, c, b1, m32);
        asc_or(c, c, b2, m32);
        asc_or(c, c, b3, m32);
        asc_storealign(out_u32 + j * 64, c, m32);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_check_ready_28b_u32(
    const __ubuf__ uint32_t* in_u32, __ubuf__ int32_t* ub_flag) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t acc; asc_duplicate_scalar(acc, 0x80808080u, m32);
    #pragma unroll 8
    for (int32_t j = 0; j < 8; ++j) {
        vector_uint32_t w; asc_loadalign(w, const_cast<__ubuf__ uint32_t*>(in_u32) + j * 64);
        asc_and(acc, acc, w, m32);
    }
    vector_uint32_t acc_s; asc_shiftright_scalar(acc_s, acc, 1, m32);
    vector_int32_t rmin; asc_reduce_min(rmin, reinterpret_cast<vector_int32_t&>(acc_s), m32);
    asc_storealign_1st(ub_flag, rmin);
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_unpack_28b_u32(
    const __ubuf__ uint32_t* in_u32, __ubuf__ int32_t* out_i32) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t v_m0;   asc_duplicate_scalar(v_m0,   0x0000007Fu, m32);
    vector_uint32_t v_m1;   asc_duplicate_scalar(v_m1,   0x00003F80u, m32);
    vector_uint32_t v_m2;   asc_duplicate_scalar(v_m2,   0x001FC000u, m32);
    vector_uint32_t v_m3;   asc_duplicate_scalar(v_m3,   0x0FE00000u, m32);
    vector_int32_t  v_sent; asc_duplicate_scalar(v_sent, 0x0FFFFFFF,  m32);
    vector_int32_t  v_neg1; asc_duplicate_scalar(v_neg1, -1,          m32);
    #pragma unroll 8
    for (int32_t j = 0; j < 8; ++j) {
        vector_uint32_t c; asc_loadalign(c, const_cast<__ubuf__ uint32_t*>(in_u32) + j * 64);
        vector_uint32_t b0, b1, b2, b3, u;
        asc_and(b0, c, v_m0, m32);
        asc_shiftright_scalar(b1, c, 1, m32); asc_and(b1, b1, v_m1, m32);
        asc_shiftright_scalar(b2, c, 2, m32); asc_and(b2, b2, v_m2, m32);
        asc_shiftright_scalar(b3, c, 3, m32); asc_and(b3, b3, v_m3, m32);
        asc_or(u, b0, b1, m32);
        asc_or(u, u,  b2, m32);
        asc_or(u, u,  b3, m32);
        vector_int32_t ui = reinterpret_cast<vector_int32_t&>(u);
        vector_bool m_neg; asc_eq(m_neg, ui, v_sent, m32);
        vector_int32_t res; asc_select(res, v_neg1, ui, m_neg);
        asc_storealign(out_i32 + j * 64, res, m32);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_zero_2048b(__ubuf__ uint32_t* dst) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t z; asc_duplicate_scalar(z, 0u, m32);
    #pragma unroll 8
    for (int32_t j = 0; j < 8; ++j) {
        asc_storealign(dst + j * 64, z, m32);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_zero_u16_range(__ubuf__ uint16_t* dst, int32_t start, int32_t end) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t z; asc_duplicate_scalar(z, static_cast<uint16_t>(0), m16);
    for (int32_t off = start; off < end; off += 128) {
        asc_storealign(dst + off, z, m16);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_fill_identity_i32(__ubuf__ int32_t* dst, int32_t n_valid, int32_t n_total) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t v_neg1; asc_duplicate_scalar(v_neg1, -1, m32);
    for (int32_t off = 0; off < n_total; off += 64) {
        vector_int32_t idx; asc_arange(idx, off);
        vector_bool m; asc_lt_scalar(m, idx, n_valid, m32);
        vector_int32_t out; asc_select(out, idx, v_neg1, m);
        asc_storealign(dst + off, out, m32);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_w_f32_to_bf16(__ubuf__ float* w_f32, __ubuf__ bfloat16_t* w_bf16) {
    uint32_t rem32 = 32u;
    vector_bool m32 = asc_update_mask_b32(rem32);
    vector_float vf; asc_loadalign(vf, w_f32);
    vector_bfloat16_t vb; asc_float2bfloat16_rn(vb, vf, m32, ASC_POSITION_EVEN);
    vector_uint16_t vp; asc_pack_to_low(vp, reinterpret_cast<vector_uint32_t&>(vb));
    uint32_t rem16 = 32u;
    vector_bool m16 = asc_update_mask_b16(rem16);
    asc_storealign(w_bf16, reinterpret_cast<vector_bfloat16_t&>(vp), m16);
    asc_mem_bar(VST_VLD);
}

template <bool USE_VIS_MASK, bool EMIT_BLK8>
__simd_vf__ inline void vf_score_128(
    __ubuf__ bfloat16_t* tile_bf16,
    __ubuf__ bfloat16_t* w_bf16,
    int64_t rem_vis,
    __ubuf__ uint16_t* out_sc,
    __ubuf__ uint16_t* out_blk) {
    bfloat16_t zbf = __builtin_bit_cast(bfloat16_t, static_cast<uint16_t>(0));
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t vzero; asc_duplicate_scalar(vzero, zbf, m16);
    vector_bfloat16_t acc = vzero;
    #pragma unroll 4
    for (int32_t h = 0; h < 32; ++h) {
        vector_bfloat16_t s; asc_loadalign(s, tile_bf16 + h * 128);
        vector_bfloat16_t r; asc_max_scalar(r, s, zbf, m16);
        vector_bfloat16_t w; asc_loadalign_brc(w, w_bf16 + h);
        ca_prim::ca_madd_bfloat16(r, w, acc, m16);
        acc = r;
    }
    vector_bfloat16_t sum; asc_add(sum, acc, vzero, m16);
    vector_uint16_t& ru = reinterpret_cast<vector_uint16_t&>(sum);
    vector_uint16_t v_sign; asc_duplicate_scalar(v_sign, static_cast<uint16_t>(0x8000u), m16);
    vector_uint16_t v_all1; asc_duplicate_scalar(v_all1, static_cast<uint16_t>(0xFFFFu), m16);
    vector_uint16_t x_pos; asc_xor(x_pos, ru, v_sign, m16);
    vector_uint16_t x_neg; asc_xor(x_neg, ru, v_all1, m16);
    vector_bool m_pos; asc_lt(m_pos, ru, v_sign, m16);
    vector_uint16_t ord; asc_select(ord, x_pos, x_neg, m_pos);
    if constexpr (USE_VIS_MASK) {
        if (rem_vis <= 0) {
            asc_duplicate_scalar(ord, static_cast<uint16_t>(0), m16);
        } else if (rem_vis < 128) {
            vector_uint16_t vz; asc_duplicate_scalar(vz, static_cast<uint16_t>(0), m16);
            vector_uint16_t ar; asc_arange(reinterpret_cast<vector_int16_t&>(ar), static_cast<int16_t>(0));
            vector_bool mv; asc_lt_scalar(mv, ar, static_cast<int16_t>(rem_vis), m16);
            asc_select(ord, ord, vz, mv);
        }
    }
    asc_storealign(out_sc, ord, m16);
    if constexpr (EMIT_BLK8) {
        vector_uint16_t a0, b0, m0, a1, b1, m1, a2, b2, m2;
        asc_deintlv(a0, b0, ord, ord); asc_max(m0, a0, b0, m16);
        asc_deintlv(a1, b1, m0,  m0);  asc_max(m1, a1, b1, m16);
        asc_deintlv(a2, b2, m1,  m1);  asc_max(m2, a2, b2, m16);
        asc_storealign(out_blk, m2, m16);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_radix_topk_u16(
    __ubuf__ uint16_t* ub_scores, int32_t n_256, int16_t k_thresh,
    __ubuf__ uint16_t* ub_raw_idx, int32_t n_128) {
    vector_store_unalign sua;
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m8  = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t vz;   asc_duplicate_scalar(vz,   static_cast<uint16_t>(0),      m16);
    vector_uint16_t vmax; asc_duplicate_scalar(vmax, static_cast<uint16_t>(0xFFFFu), m16);
    vector_uint16_t h0 = vz, h1 = vz;
    for (int32_t i = 0; i < n_256; ++i) {
        vector_uint16_t s0, s1;
        asc_loadalign(s0, ub_scores + i * 256);
        asc_loadalign(s1, ub_scores + i * 256 + 128);
        vector_uint8_t lo, hi;
        asc_deintlv(lo, hi, reinterpret_cast<vector_uint8_t&>(s0), reinterpret_cast<vector_uint8_t&>(s1));
        asc_cumulative_histogram_bin0(h0, hi, m8);
        asc_cumulative_histogram_bin1(h1, hi, m8);
    }
    vector_uint16_t vkt;  asc_duplicate_scalar(vkt, static_cast<uint16_t>(k_thresh), m16);
    vector_uint16_t ar0;  asc_arange(reinterpret_cast<vector_int16_t&>(ar0), static_cast<int16_t>(0));
    vector_uint16_t ar1;  asc_arange(reinterpret_cast<vector_int16_t&>(ar1), static_cast<int16_t>(128));
    vector_bool mb0, mb1;
    asc_ge(mb0, h0, vkt, m16);
    asc_ge(mb1, h1, vkt, m16);
    vector_uint16_t c0, c1, cmin, rhi, vhi;
    asc_select(c0, ar0, vmax, mb0);
    asc_select(c1, ar1, vmax, mb1);
    asc_min(cmin, c0, c1, m16);
    asc_reduce_min(rhi, cmin, m16);
    asc_duplicate(vhi, rhi, m16);

    vector_uint16_t l0 = vz, l1 = vz;
    for (int32_t i = 0; i < n_256; ++i) {
        vector_uint16_t s0, s1, sh0, sh1, f0, f1;
        asc_loadalign(s0, ub_scores + i * 256);
        asc_loadalign(s1, ub_scores + i * 256 + 128);
        asc_shiftright_scalar(sh0, s0, 8, m16);
        asc_shiftright_scalar(sh1, s1, 8, m16);
        vector_bool mlt0, mlt1, mgt0, mgt1;
        asc_lt(mlt0, sh0, vhi, m16); asc_select(f0, vz, s0, mlt0);
        asc_lt(mlt1, sh1, vhi, m16); asc_select(f1, vz, s1, mlt1);
        asc_gt(mgt0, sh0, vhi, m16); asc_select(f0, vmax, f0, mgt0);
        asc_gt(mgt1, sh1, vhi, m16); asc_select(f1, vmax, f1, mgt1);
        vector_uint8_t lo, hi;
        asc_deintlv(lo, hi, reinterpret_cast<vector_uint8_t&>(f0), reinterpret_cast<vector_uint8_t&>(f1));
        asc_cumulative_histogram_bin0(l0, lo, m8);
        asc_cumulative_histogram_bin1(l1, lo, m8);
    }
    asc_ge(mb0, l0, vkt, m16);
    asc_ge(mb1, l1, vkt, m16);
    asc_select(c0, ar0, vmax, mb0);
    asc_select(c1, ar1, vmax, mb1);
    asc_min(cmin, c0, c1, m16);
    vector_uint16_t rlo, vlo, thresh;
    asc_reduce_min(rlo, cmin, m16);
    asc_duplicate(vlo, rlo, m16);
    asc_shiftleft_scalar(thresh, vhi, 8, m16);
    asc_add(thresh, thresh, vlo, m16);

    ca_prim::ca_squeeze_store_init();
    for (int32_t i = 0; i < n_128; ++i) {
        vector_uint16_t idx; asc_arange(reinterpret_cast<vector_int16_t&>(idx), static_cast<int16_t>(i * 128));
        vector_uint16_t sc;  asc_loadalign(sc, ub_scores + i * 128);
        vector_bool mgt;     asc_gt(mgt, sc, thresh, m16);
        vector_uint16_t sq;
        ca_prim::ca_squeeze_store(ub_raw_idx, sq, sua, idx, mgt);
    }
    for (int32_t i = 0; i < n_128; ++i) {
        vector_uint16_t idx; asc_arange(reinterpret_cast<vector_int16_t&>(idx), static_cast<int16_t>(i * 128));
        vector_uint16_t sc;  asc_loadalign(sc, ub_scores + i * 128);
        vector_bool meq;     asc_eq(meq, sc, thresh, m16);
        vector_uint16_t sq;
        ca_prim::ca_squeeze_store(ub_raw_idx, sq, sua, idx, meq);
    }
    ca_prim::ca_squeeze_store_finalize(ub_raw_idx, sua);
    asc_mem_bar(VST_VLD);
}

template <int32_t K>
__simd_vf__ inline void vf_sort_mask_topk_u16(
    __ubuf__ uint16_t* ub_bitmap, int32_t n_128,
    __ubuf__ uint16_t* ub_raw_idx, __ubuf__ uint16_t* ub_sorted) {
    vector_store_unalign sua;
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t vz;   asc_duplicate_scalar(vz,   static_cast<uint16_t>(0), m16);
    vector_uint16_t vone; asc_duplicate_scalar(vone, static_cast<uint16_t>(1), m16);
    for (int32_t i = 0; i < n_128; ++i) {
        asc_storealign(ub_bitmap + i * 128, vz, m16);
    }
    asc_mem_bar(VST_VLD);
    #pragma unroll
    for (int32_t j = 0; j < K / 128; ++j) {
        vector_uint16_t idx; asc_loadalign(idx, ub_raw_idx + j * 128);
        asc_scatter(ub_bitmap, vone, idx, m16);
    }
    asc_mem_bar(VST_VLD);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i = 0; i < n_128; ++i) {
        vector_uint16_t bm;  asc_loadalign(bm, ub_bitmap + i * 128);
        vector_uint16_t idx; asc_arange(reinterpret_cast<vector_int16_t&>(idx), static_cast<int16_t>(i * 128));
        vector_bool m;       asc_eq_scalar(m, bm, static_cast<uint16_t>(1), m16);
        vector_uint16_t sq;
        ca_prim::ca_squeeze_store(ub_sorted, sq, sua, idx, m);
    }
    ca_prim::ca_squeeze_store_finalize(ub_sorted, sua);
    asc_mem_bar(VST_VLD);
}

template <int32_t K>
__simd_vf__ inline void vf_u16_to_i32_add(
    __ubuf__ uint16_t* ub_u16, __ubuf__ int32_t* ub_i32, int32_t base_off) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t vbase; asc_duplicate_scalar(vbase, base_off, m32);
    #pragma unroll
    for (int32_t j = 0; j < K / 64; ++j) {
        vector_uint32_t vu;
        asc_loadalign_unpack(*reinterpret_cast<vector_uint16_t*>(&vu), ub_u16 + j * 64);
        vector_int32_t vi = reinterpret_cast<vector_int32_t&>(vu);
        if (base_off != 0) {
            asc_add(vi, vi, vbase, m32);
        }
        asc_storealign(ub_i32 + j * 64, vi, m32);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_gather_chunk_top512(
    __ubuf__ uint16_t* ub_scores, __ubuf__ uint16_t* ub_sorted,
    __ubuf__ uint16_t* ub_out_sc, __ubuf__ int32_t* ub_out_gidx, int32_t base_off) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    #pragma unroll 4
    for (int32_t j = 0; j < 4; ++j) {
        vector_uint16_t idx; asc_loadalign(idx, ub_sorted + j * 128);
        vector_uint16_t sc;  asc_gather(sc, ub_scores, idx, m16);
        asc_storealign(ub_out_sc + j * 128, sc, m16);
    }
    vector_int32_t vbase; asc_duplicate_scalar(vbase, base_off, m32);
    #pragma unroll 8
    for (int32_t j = 0; j < 8; ++j) {
        vector_uint32_t vu;
        asc_loadalign_unpack(*reinterpret_cast<vector_uint16_t*>(&vu), ub_sorted + j * 64);
        vector_int32_t vi = reinterpret_cast<vector_int32_t&>(vu);
        asc_add(vi, vi, vbase, m32);
        asc_storealign(ub_out_gidx + j * 64, vi, m32);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_gather_i32_512(
    __ubuf__ int32_t* ub_gidx, __ubuf__ uint16_t* ub_sorted, __ubuf__ int32_t* ub_out_i32) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    #pragma unroll 8
    for (int32_t j = 0; j < 8; ++j) {
        vector_uint32_t vu;
        asc_loadalign_unpack(*reinterpret_cast<vector_uint16_t*>(&vu), ub_sorted + j * 64);
        vector_int32_t gi;
        asc_gather(gi, ub_gidx, vu, m32);
        asc_storealign(ub_out_i32 + j * 64, gi, m32);
    }
    asc_mem_bar(VST_VLD);
}

// =========================================================================
// Direct-UB Self-Tagged Push (1 KiB 0x8080 for ctx<=16K, 2 KiB 0x80808080u for >16K)
// =========================================================================
__aicore__ inline void tp8_owner_push_and_store(
    __ubuf__ uint8_t* shared_ca,
    const __gm__ uint64_t* peer_ptrs,
    uint64_t local_base,
    int32_t my_rank,
    const __ubuf__ int32_t* ub_out_i32,
    __gm__ int32_t* gm_out,
    __gm__ int32_t* gm_lens,
    int32_t my_len,
    bool use_1k) {
    __ubuf__ uint32_t* ub_packed32 = reinterpret_cast<__ubuf__ uint32_t*>(shared_ca + kUbPacked);
    __ubuf__ uint16_t* ub_packed16 = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + kUbPacked);
    if (use_1k) {
        vf_pack_14b_u16(ub_out_i32, ub_packed16);
    } else {
        vf_pack_28b_u32(ub_out_i32, ub_packed32);
    }
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

    __gm__ uint64_t* ep_ptr = reinterpret_cast<__gm__ uint64_t*>(local_base + kTp8OwnerEp);
    uint64_t ep = asc_load_dev(ep_ptr);
    uint64_t off = kTp8IdxBase + (ep & 1ull) * kTp8BankBytes + static_cast<uint64_t>(my_rank) * 2048ull;
    uint32_t nbytes = use_1k ? 1024u : 2048u;

    // Push to all 7 remote peers FIRST so HCCS/RoCE flight time overlaps local gm_out write.
    #pragma unroll 7
    for (int32_t step = 1; step < 8; ++step) {
        int32_t peer = (my_rank + step) & 7;
        uint64_t peer_base = peer_ptrs[peer];
        ca_prim::ca_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint32_t*>(peer_base + off),
            ub_packed32, 1, nbytes, static_cast<uint8_t>(4), 0, 0);
    }
    ca_prim::ca_copy_ub2gm_align(
        gm_out + static_cast<int64_t>(my_rank) * 512,
        const_cast<__ubuf__ int32_t*>(ub_out_i32), 1, 2048, static_cast<uint8_t>(0), 0, 0);
    asc_store_dev(gm_lens + my_rank, my_len);
    asc_sync_pipe(PIPE_MTE3);
    asc_store_dev(ep_ptr, ep + 1ull);
}

__aicore__ inline void tp8_recv_slot(
    __ubuf__ uint8_t* shared_ca,
    uint64_t local_base,
    int32_t src,
    __gm__ int32_t* gm_out,
    __gm__ int32_t* gm_lens,
    int32_t src_len,
    bool use_1k) {
    __ubuf__ uint32_t* ub_rx32  = reinterpret_cast<__ubuf__ uint32_t*>(shared_ca + kUbRx);
    __ubuf__ uint16_t* ub_rx16  = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + kUbRx);
    __ubuf__ uint32_t* ub_zeros = reinterpret_cast<__ubuf__ uint32_t*>(shared_ca + kUbZeros);
    __ubuf__ int32_t*  ub_flag32 = reinterpret_cast<__ubuf__ int32_t*>(shared_ca + kUbFlag);
    __ubuf__ uint16_t* ub_flag16 = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + kUbFlag);
    __ubuf__ int32_t*  ub_out   = reinterpret_cast<__ubuf__ int32_t*>(shared_ca + kUbOutI32);

    vf_zero_2048b(ub_zeros);

    __gm__ uint64_t* ep_ptr = reinterpret_cast<__gm__ uint64_t*>(
        local_base + kTp8EpBase + static_cast<uint64_t>(src) * 64ull);
    uint64_t ep = asc_load_dev(ep_ptr);
    uint64_t off = kTp8IdxBase + (ep & 1ull) * kTp8BankBytes + static_cast<uint64_t>(src) * 2048ull;
    __gm__ uint32_t* inbox_ptr = reinterpret_cast<__gm__ uint32_t*>(local_base + off);

    if (use_1k) {
        while (true) {
            ca_prim::ca_copy_gm2ub_align(ub_rx32, inbox_ptr, 1, 1024, 0, 0, false, static_cast<uint8_t>(5), 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vf_check_ready_14b_u16(ub_rx16, ub_flag16);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            if (ub_flag16[0] == static_cast<uint16_t>(0x8080u)) break;
        }
        vf_unpack_14b_u16(ub_rx16, ub_out);
    } else {
        while (true) {
            ca_prim::ca_copy_gm2ub_align(ub_rx32, inbox_ptr, 1, 2048, 0, 0, false, static_cast<uint8_t>(5), 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vf_check_ready_28b_u32(ub_rx32, ub_flag32);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            if (ub_flag32[0] == 0x40404040) break;
        }
        vf_unpack_28b_u32(ub_rx32, ub_out);
    }

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    ca_prim::ca_copy_ub2gm_align(
        gm_out + static_cast<int64_t>(src) * 512, ub_out, 1, 2048, static_cast<uint8_t>(0), 0, 0);
    ca_prim::ca_copy_ub2gm_align(
        inbox_ptr, ub_zeros, 1, use_1k ? 1024u : 2048u, static_cast<uint8_t>(4), 0, 0);
    asc_store_dev(gm_lens + src, src_len);
    asc_sync_pipe(PIPE_MTE3);
    asc_store_dev(ep_ptr, ep + 1ull);
}

template <int32_t RATIO>
__aicore__ inline void tp8_recv_worker(
    __ubuf__ uint8_t* shared_ca,
    uint64_t local_base,
    int32_t my_rank,
    int64_t wid,
    __gm__ int32_t* gm_out,
    __gm__ int32_t* gm_lens,
    int32_t used,
    int32_t residual,
    int32_t t_valid,
    const __gm__ int64_t* pos_gm) {
    if (wid >= 16 && wid < 16 + ca_m::kM) {
        int32_t src = static_cast<int32_t>(wid - 16);
        if (src != my_rank) {
            int32_t v = (RATIO == 1)
                ? vis_ratio1(used, t_valid, pos_gm, src)
                : vis_ratio2(used, residual, t_valid, pos_gm, src);
            int32_t slen = (v < 512) ? v : 512;
            bool use_1k = (used <= 16384) && (v >= 512);
            tp8_recv_slot(shared_ca, local_base, src, gm_out, gm_lens, slen, use_1k);
        }
    }
}

// =========================================================================
// 1-Token MXFP4 Scoring (ALL 32 AICs + ALL 64 AIVs working on tok = my_rank!)
// =========================================================================
template <int32_t K_MODE>
__aicore__ inline void tp8_score_aic_1tok(
    int64_t bid,
    int32_t tok,
    int32_t n_tiles,
    int32_t used,
    __gm__ uint8_t* gm_iq,
    __gm__ uint8_t* gm_isf,
    __gm__ uint8_t* gm_k,
    int64_t k_stride,
    __gm__ uint8_t* gm_ks,
    int64_t ks_stride,
    __gm__ int32_t* gm_table,
    __cbuf__ fp4x2_e2m1_t* l1_q,
    __cbuf__ fp8_e8m0_t*   l1_qsf,
    __cbuf__ fp4x2_e2m1_t* l1_k0,
    __cbuf__ fp4x2_e2m1_t* l1_k1,
    __cbuf__ fp4x2_e2m1_t* l1_k2,
    __cbuf__ fp4x2_e2m1_t* l1_k3,
    __cbuf__ fp8_e8m0_t*   l1_ks0,
    __cbuf__ fp8_e8m0_t*   l1_ks1,
    __cbuf__ fp8_e8m0_t*   l1_ks2,
    __cbuf__ fp8_e8m0_t*   l1_ks3,
    __ca__   fp4x2_e2m1_t* l0a,
    __cb__   fp4x2_e2m1_t* l0b0,
    __cb__   fp4x2_e2m1_t* l0b1,
    __cb__   fp4x2_e2m1_t* l0b2,
    __cb__   fp4x2_e2m1_t* l0b3,
    __cc__   float*        l0c0,
    __cc__   float*        l0c1,
    __cc__   float*        l0c2,
    __cc__   float*        l0c3,
    __ubuf__ bfloat16_t*   ub0,
    __ubuf__ bfloat16_t*   ub1,
    __ubuf__ bfloat16_t*   ub2,
    __ubuf__ bfloat16_t*   ub3) {
    set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(32) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
    asc_copy_gm2l1_nd2nz(reinterpret_cast<__cbuf__ uint8_t*>(l1_q),
                         gm_iq + static_cast<int64_t>(tok) * 2048,
                         64, 0, 32, 64, 0, false);
    asc_lock(PIPE_MTE2, 5);
    set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(2) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
    asc_copy_gm2l1_dn2nz(reinterpret_cast<__cbuf__ int16_t*>(l1_qsf),
                         reinterpret_cast<__gm__ int16_t*>(gm_isf + static_cast<int64_t>(tok) * 128),
                         4, 0, 2, 32, 0, false);
    asc_unlock(PIPE_MTE2, 5);

    uint64_t l0a_mx = static_cast<uint64_t>(reinterpret_cast<uint64_t>(l0a)) / 16ull;
    asc_lock(PIPE_MTE1, 10);
    asc_lock(PIPE_MTE1, 5);
    asc_copy_l12l0a(l0a, l1_q, 0, 0, 2, 2, 2, 2);
    asc_copy_l12l0a_mx(l0a_mx, l1_qsf, 0, 0, 2, 2, 2, 2);
    asc_unlock(PIPE_MTE1, 5);
    asc_unlock(PIPE_MTE1, 10);

    int64_t iter = 0;
    const int64_t max_p64 = (K_MODE == 1) ? static_cast<int64_t>((used - 1) / 64) : 0;
    #pragma unroll 1
    for (int64_t p = bid; p < static_cast<int64_t>(n_tiles); p += 32) {
        const int64_t ring = iter & 3;
        __cbuf__ fp4x2_e2m1_t* cur_l1k  = (ring == 0) ? l1_k0  : ((ring == 1) ? l1_k1  : ((ring == 2) ? l1_k2  : l1_k3));
        __cbuf__ fp8_e8m0_t*   cur_l1ks = (ring == 0) ? l1_ks0 : ((ring == 1) ? l1_ks1 : ((ring == 2) ? l1_ks2 : l1_ks3));
        __cb__   fp4x2_e2m1_t* cur_l0b  = (ring == 0) ? l0b0   : ((ring == 1) ? l0b1   : ((ring == 2) ? l0b2   : l0b3));
        __cc__   float*        cur_l0c  = (ring == 0) ? l0c0   : ((ring == 1) ? l0c1   : ((ring == 2) ? l0c2   : l0c3));
        const int64_t lk_id  = 1 + ring;
        const int64_t lks_id = 6 + ring;
        const int64_t l0b_id = 11 + ring;
        const int64_t l0c_id = 15 + ring;

        if constexpr (K_MODE == 0) {
            int64_t phys = static_cast<int64_t>(gm_table[p]);
            asc_lock(PIPE_MTE2, lk_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(128) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(reinterpret_cast<__cbuf__ int8_t*>(cur_l1k),
                                 reinterpret_cast<__gm__ int8_t*>(gm_k + phys * k_stride),
                                 64, 0, 128, 64, 0, false);
            asc_unlock(PIPE_MTE2, lk_id);

            asc_lock(PIPE_MTE2, lks_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(2) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_dn2nz(reinterpret_cast<__cbuf__ int16_t*>(cur_l1ks),
                                 reinterpret_cast<__gm__ int16_t*>(gm_ks + phys * ks_stride),
                                 4, 0, 2, 128, 0, false);
            asc_unlock(PIPE_MTE2, lks_id);
        } else if constexpr (K_MODE == 1) {
            int64_t idx0 = (p * 2 < max_p64) ? (p * 2) : max_p64;
            int64_t idx1 = (p * 2 + 1 < max_p64) ? (p * 2 + 1) : max_p64;
            int64_t phys0 = static_cast<int64_t>(gm_table[idx0]);
            int64_t phys1 = static_cast<int64_t>(gm_table[idx1]);

            asc_lock(PIPE_MTE2, lk_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(128) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(reinterpret_cast<__cbuf__ int8_t*>(cur_l1k),
                                 reinterpret_cast<__gm__ int8_t*>(gm_k + phys0 * k_stride),
                                 64, 0, 64, 64, 0, false);
            asc_unlock(PIPE_MTE2, lk_id);

            asc_lock(PIPE_MTE2, lks_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(2) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_dn2nz(reinterpret_cast<__cbuf__ int16_t*>(cur_l1ks),
                                 reinterpret_cast<__gm__ int16_t*>(gm_ks + phys0 * ks_stride),
                                 4, 0, 2, 64, 0, false);
            asc_unlock(PIPE_MTE2, lks_id);

            asc_lock(PIPE_MTE2, lk_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(128) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(reinterpret_cast<__cbuf__ int8_t*>(reinterpret_cast<__cbuf__ uint8_t*>(cur_l1k) + 2048),
                                 reinterpret_cast<__gm__ int8_t*>(gm_k + phys1 * k_stride),
                                 64, 0, 64, 64, 0, false);
            asc_unlock(PIPE_MTE2, lk_id);

            asc_lock(PIPE_MTE2, lks_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(2) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_dn2nz(reinterpret_cast<__cbuf__ int16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(cur_l1ks) + 256),
                                 reinterpret_cast<__gm__ int16_t*>(gm_ks + phys1 * ks_stride),
                                 4, 0, 2, 64, 0, false);
            asc_unlock(PIPE_MTE2, lks_id);
        } else {
            int64_t base_b = p * 8704;
            asc_lock(PIPE_MTE2, lk_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(128) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(reinterpret_cast<__cbuf__ int8_t*>(cur_l1k),
                                 reinterpret_cast<__gm__ int8_t*>(gm_k + base_b),
                                 64, 0, 128, 64, 0, false);
            asc_unlock(PIPE_MTE2, lk_id);

            asc_lock(PIPE_MTE2, lks_id);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(2) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_dn2nz(reinterpret_cast<__cbuf__ int16_t*>(cur_l1ks),
                                 reinterpret_cast<__gm__ int16_t*>(gm_k + base_b + 8192),
                                 4, 0, 2, 128, 0, false);
            asc_unlock(PIPE_MTE2, lks_id);
        }

        uint64_t l0b_mx = static_cast<uint64_t>(reinterpret_cast<uint64_t>(cur_l0b)) / 16ull;
        asc_lock(PIPE_MTE1, l0b_id);
        asc_lock(PIPE_MTE1, lk_id);
        asc_lock(PIPE_MTE1, lks_id);
        asc_copy_l12l0b(cur_l0b, cur_l1k, 0, 0, 8, 2, 8, 8);
        asc_copy_l12l0b_mx(l0b_mx, cur_l1ks, 0, 0, 8, 2, 2, 2);
        asc_unlock(PIPE_MTE1, lks_id);
        asc_unlock(PIPE_MTE1, lk_id);
        asc_unlock(PIPE_MTE1, l0b_id);

        asc_lock(PIPE_M, l0c_id);
        asc_lock(PIPE_M, 10);
        asc_lock(PIPE_M, l0b_id);
        asc_mmad_mx(cur_l0c, l0a, cur_l0b, 32, 128, 128, 0, true, false, true);
        asc_unlock(PIPE_M, l0b_id);
        asc_unlock(PIPE_M, 10);
        asc_unlock(PIPE_M, l0c_id);

        const bool target_sub = static_cast<bool>(iter & 1);
        const int64_t ub_slot = (iter >> 1) & 3;
        __ubuf__ bfloat16_t* cur_ub = (ub_slot == 0) ? ub0 : ((ub_slot == 1) ? ub1 : ((ub_slot == 2) ? ub2 : ub3));
        const int64_t aic_flag = (target_sub ? 18 : 2) + ub_slot;

        asc_sync_intra_wait(PIPE_FIX, aic_flag);
        asc_lock(PIPE_FIX, l0c_id);
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2ub(cur_ub, cur_l0c, 128, 32, 128, 32, 0, target_sub,
                                 0, 0, QuantMode_t::F322BF16, 0, false, true,
                                 0, 0, false, 0, false, false, false, false);
        asc_unlock(PIPE_FIX, l0c_id);
        asc_sync_intra_arrive(PIPE_FIX, aic_flag);
        iter += 1;
    }

    asc_sync_intra_wait(PIPE_FIX, 2);
    asc_sync_intra_wait(PIPE_FIX, 18);
    asc_sync_intra_wait(PIPE_FIX, 3);
    asc_sync_intra_wait(PIPE_FIX, 19);
    asc_sync_intra_wait(PIPE_FIX, 4);
    asc_sync_intra_wait(PIPE_FIX, 20);
    asc_sync_intra_wait(PIPE_FIX, 5);
    asc_sync_intra_wait(PIPE_FIX, 21);
}

template <bool USE_VIS_MASK, bool EMIT_BLK8>
__aicore__ inline void tp8_score_aiv_1tok(
    __ubuf__ uint8_t* shared_ca,
    int64_t bid,
    int64_t sub,
    int32_t tok,
    int32_t n_tiles,
    int32_t vis,
    __gm__ float* gm_iw,
    __gm__ uint16_t* gm_scores_row0,
    __gm__ uint16_t* gm_blk_row0) {
    asc_sync_intra_arrive(PIPE_V, 5);
    asc_sync_intra_arrive(PIPE_V, 4);
    asc_sync_intra_arrive(PIPE_V, 3);
    asc_sync_intra_arrive(PIPE_V, 2);

    if (bid + sub * 32 < static_cast<int64_t>(n_tiles)) {
        __ubuf__ float*      ub_wf  = reinterpret_cast<__ubuf__ float*>(shared_ca + 32768);
        __ubuf__ bfloat16_t* ub_wb  = reinterpret_cast<__ubuf__ bfloat16_t*>(shared_ca + 32896);
        asc_lock(PIPE_MTE2, 0);
        ca_prim::ca_copy_gm2ub_align(ub_wf, gm_iw + static_cast<int64_t>(tok) * 32, 1, 128, 0, 0, false, static_cast<uint8_t>(0), 0, 0);
        asc_unlock(PIPE_MTE2, 0);
        asc_lock(PIPE_V, 0);
        vf_w_f32_to_bf16(ub_wf, ub_wb);
        asc_unlock(PIPE_V, 0);

        int64_t aiv_iter = 0;
        #pragma unroll 1
        for (int64_t p = bid + sub * 32; p < static_cast<int64_t>(n_tiles); p += 64) {
            const int64_t slot = aiv_iter & 3;
            const int64_t aiv_flag = 2 + slot;
            const int64_t sc_id  = 1 + slot;
            const int64_t blk_id = 5 + slot;
            __ubuf__ bfloat16_t* cur_tile = reinterpret_cast<__ubuf__ bfloat16_t*>(shared_ca + static_cast<uint64_t>(slot) * 8192ull);
            __ubuf__ uint16_t*   cur_sc   = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + 33024ull + static_cast<uint64_t>(slot) * 256ull);
            __ubuf__ uint16_t*   cur_blk  = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + 34048ull + static_cast<uint64_t>(slot) * 256ull);

            int64_t rem_vis = static_cast<int64_t>(vis) - p * 128;
            asc_sync_intra_wait(PIPE_V, aiv_flag);
            asc_lock(PIPE_V, sc_id);
            if constexpr (EMIT_BLK8) { asc_lock(PIPE_V, blk_id); }
            vf_score_128<USE_VIS_MASK, EMIT_BLK8>(cur_tile, ub_wb, rem_vis, cur_sc, cur_blk);
            if constexpr (EMIT_BLK8) { asc_unlock(PIPE_V, blk_id); }
            asc_unlock(PIPE_V, sc_id);
            asc_sync_intra_arrive(PIPE_V, aiv_flag);

            asc_lock(PIPE_MTE3, sc_id);
            ca_prim::ca_copy_ub2gm_align(gm_scores_row0 + p * 128, cur_sc, 1, 256, static_cast<uint8_t>(0), 0, 0);
            asc_unlock(PIPE_MTE3, sc_id);
            if constexpr (EMIT_BLK8) {
                asc_lock(PIPE_MTE3, blk_id);
                ca_prim::ca_copy_ub2gm_align(gm_blk_row0 + p * 16, cur_blk, 1, 32, static_cast<uint8_t>(0), 0, 0);
                asc_unlock(PIPE_MTE3, blk_id);
            }
            aiv_iter += 1;
        }
    }
}

template <int32_t RATIO, bool EMIT_CAND>
__aicore__ inline void tp8_select_and_exchange(
    __ubuf__ uint8_t* shared_ca,
    const __gm__ uint64_t* peer_ptrs,
    uint64_t local_base,
    int32_t my_rank,
    int64_t wid,
    int32_t used,
    int32_t residual,
    int32_t t_valid,
    const __gm__ int64_t* pos_gm,
    __gm__ uint16_t* gm_scores,
    int64_t scores_stride,
    __gm__ uint16_t* gm_bscores,
    __gm__ int32_t* gm_out,
    __gm__ int32_t* gm_lens,
    __gm__ int32_t* gm_cand_out,
    __gm__ int32_t* gm_cand_lens) {
    const int32_t n_tiles = (used + 127) / 128;
    const int32_t n_total = n_tiles * 128;
    const int32_t vis = (RATIO == 1)
        ? vis_ratio1(used, t_valid, pos_gm, my_rank)
        : vis_ratio2(used, residual, t_valid, pos_gm, my_rank);

    __ubuf__ uint16_t* ub_sc   = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + kUbScores);
    __ubuf__ uint16_t* ub_raw  = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + kUbRawIdx);
    __ubuf__ uint16_t* ub_bm   = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + kUbBitmap);
    __ubuf__ uint16_t* ub_sort = reinterpret_cast<__ubuf__ uint16_t*>(shared_ca + kUbSorted);
    __ubuf__ int32_t*  ub_out  = reinterpret_cast<__ubuf__ int32_t*>(shared_ca + kUbOutI32);
    __ubuf__ int32_t*  ub_gidx = reinterpret_cast<__ubuf__ int32_t*>(shared_ca + kUbGidx);

    const bool multi_chunk = (vis > 512) && (n_total > 16384);
    const int32_t n_chunks = multi_chunk ? ((n_total + 16383) / 16384) : 1;

    if (multi_chunk) {
        if (wid < static_cast<int64_t>(n_chunks)) {
            int32_t c = static_cast<int32_t>(wid);
            int32_t start = c * 16384;
            int32_t len = n_total - start;
            if (len > 16384) len = 16384;
            int32_t len_pad = (len + 255) & ~255;
            if (len_pad < 512) len_pad = 512;

            ca_prim::ca_copy_gm2ub_align(ub_sc, gm_scores + start, 1, static_cast<uint32_t>(len * 2),
                                         0, 0, false, static_cast<uint8_t>(0), 0, 0);
            asc_sync();
            if (len_pad > len) {
                vf_zero_u16_range(ub_sc, len, len_pad);
                asc_sync();
            }
            vf_radix_topk_u16(ub_sc, len_pad / 256, static_cast<int16_t>(len_pad - 511), ub_raw, len_pad / 128);
            vf_sort_mask_topk_u16<512>(ub_bm, len_pad / 128, ub_raw, ub_sort);
            vf_gather_chunk_top512(ub_sc, ub_sort, ub_raw, ub_out, start);
            asc_sync();
            __gm__ uint16_t* row1 = gm_scores + scores_stride;
            __gm__ int32_t*  row2 = reinterpret_cast<__gm__ int32_t*>(gm_scores + scores_stride * 2);
            ca_prim::ca_copy_ub2gm_align(row1 + static_cast<int64_t>(c) * 512, ub_raw, 1, 1024, static_cast<uint8_t>(0), 0, 0);
            ca_prim::ca_copy_ub2gm_align(row2 + static_cast<int64_t>(c) * 512, ub_out, 1, 2048, static_cast<uint8_t>(0), 0, 0);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ffts_cfg(6, 0));
        asc_sync_block_wait(PIPE_MTE2, 6);
    }

    if (wid == 0) {
        int32_t my_len = 512;
        if (vis <= 512) {
            vf_fill_identity_i32(ub_out, vis, 512);
            my_len = vis;
        } else if (!multi_chunk) {
            int32_t n_pad = (n_total + 255) & ~255;
            if (n_pad < 512) n_pad = 512;
            ca_prim::ca_copy_gm2ub_align(ub_sc, gm_scores, 1, static_cast<uint32_t>(n_total * 2),
                                         0, 0, false, static_cast<uint8_t>(0), 0, 0);
            asc_sync();
            if (n_pad > n_total) {
                vf_zero_u16_range(ub_sc, n_total, n_pad);
                asc_sync();
            }
            vf_radix_topk_u16(ub_sc, n_pad / 256, static_cast<int16_t>(n_pad - 511), ub_raw, n_pad / 128);
            vf_sort_mask_topk_u16<512>(ub_bm, n_pad / 128, ub_raw, ub_sort);
            vf_u16_to_i32_add<512>(ub_sort, ub_out, 0);
        } else {
            int32_t m_cand = n_chunks * 512;
            __gm__ uint16_t* row1 = gm_scores + scores_stride;
            __gm__ int32_t*  row2 = reinterpret_cast<__gm__ int32_t*>(gm_scores + scores_stride * 2);
            ca_prim::ca_copy_gm2ub_align(ub_sc, row1, 1, static_cast<uint32_t>(m_cand * 2),
                                         0, 0, false, static_cast<uint8_t>(0), 0, 0);
            ca_prim::ca_copy_gm2ub_align(ub_gidx, row2, 1, static_cast<uint32_t>(m_cand * 4),
                                         0, 0, false, static_cast<uint8_t>(0), 0, 0);
            asc_sync();
            vf_radix_topk_u16(ub_sc, m_cand / 256, static_cast<int16_t>(m_cand - 511), ub_raw, m_cand / 128);
            vf_sort_mask_topk_u16<512>(ub_bm, m_cand / 128, ub_raw, ub_sort);
            vf_gather_i32_512(ub_gidx, ub_sort, ub_out);
        }
        bool use_1k = (used <= 16384) && (vis >= 512);
        tp8_owner_push_and_store(shared_ca, peer_ptrs, local_base, my_rank, ub_out, gm_out, gm_lens, my_len, use_1k);
    } else if constexpr (EMIT_CAND) {
        if (wid == 8) {
            int32_t n_cand_blocks = (vis + 7) / 8;
            int32_t clen = (n_cand_blocks <= 2048) ? n_cand_blocks : 2048;
            if (n_cand_blocks <= 2048) {
                vf_fill_identity_i32(ub_out, n_cand_blocks, 2048);
            } else {
                int32_t n_blk = n_tiles * 16;
                int32_t n_blk_pad = (n_blk + 255) & ~255;
                if (n_blk_pad < 2048) n_blk_pad = 2048;
                ca_prim::ca_copy_gm2ub_align(ub_sc, gm_bscores, 1, static_cast<uint32_t>(n_blk * 2),
                                             0, 0, false, static_cast<uint8_t>(0), 0, 0);
                asc_sync();
                if (n_blk_pad > n_blk) {
                    vf_zero_u16_range(ub_sc, n_blk, n_blk_pad);
                    asc_sync();
                }
                if ((vis & 7) != 0) {
                    ub_sc[vis >> 3] = static_cast<uint16_t>(0xFFFFu);
                    asc_sync();
                }
                vf_radix_topk_u16(ub_sc, n_blk_pad / 256, static_cast<int16_t>(n_blk_pad - 2047), ub_raw, n_blk_pad / 128);
                vf_sort_mask_topk_u16<2048>(ub_bm, n_blk_pad / 128, ub_raw, ub_sort);
                vf_u16_to_i32_add<2048>(ub_sort, ub_out, 0);
            }
            asc_sync();
            ca_prim::ca_copy_ub2gm_align(
                gm_cand_out + static_cast<int64_t>(my_rank) * 2048,
                ub_out, 1, 8192, static_cast<uint8_t>(0), 0, 0);
            asc_store_dev(gm_cand_lens + my_rank, clen);
            asc_sync_pipe(PIPE_MTE3);
        }
    }
    tp8_recv_worker<RATIO>(shared_ca, local_base, my_rank, wid, gm_out, gm_lens, used, residual, t_valid, pos_gm);
}

} // namespace ca_tp8


namespace ca1 {




__aicore__ inline uint16_t ca_get_ffts_config(uint16_t flagId, uint16_t mode)
{
    constexpr uint16_t SYNC_MODE_SHIFT_VALUE = 4;
    constexpr uint16_t SYNC_FLAG_SHIFT_VALUE = 8;
    return 0x1 + ((mode & 0x3) << SYNC_MODE_SHIFT_VALUE) + ((flagId & 0xf) << SYNC_FLAG_SHIFT_VALUE);
}

struct KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss {
    __gm__ fp8_e4m3fn_t* ptr;
};

struct KernelArgTensor_uint8_t_1d_Device_s_s {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_uint8_t_3d_Device_sss_sss {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_bfloat16_t_1d_Device_s_s {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ss_ss {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_float_2d_Device_ss_ss {
    __gm__ float* ptr;
};

struct KernelArgTensor_int64_t_1d_Device_s_s {
    __gm__ int64_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ds_ss {
    __gm__ uint8_t* ptr;
    int64_t shape[1];
};

struct KernelArgTensor_float_3d_Device_sss_sss {
    __gm__ float* ptr;
};

struct KernelArgTensor_bfloat16_t_2d_Device_ss_ss {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_uint32_t_1d_Device_s_s {
    __gm__ uint32_t* ptr;
};

struct KernelArgTensor_int32_t_2d_Device_ss_ss {
    __gm__ int32_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ds_ds {
    __gm__ uint8_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

struct KernelArgTensor_int32_t_2d_Device_sd_ds {
    __gm__ int32_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

struct KernelArgTensor_int32_t_1d_Device_s_s {
    __gm__ int32_t* ptr;
};

struct KernelArgTensor_uint16_t_2d_Device_sd_ds {
    __gm__ uint16_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf0(__ubuf__ float* buf69, __ubuf__ float* buf70, float arg71, __ubuf__ bfloat16_t* buf72, __ubuf__ bfloat16_t* buf73, __ubuf__ uint8_t* buf74, __ubuf__ uint8_t* buf75, __ubuf__ uint8_t* buf76)
{
    vector_bool vmask;
    bfloat16_t c77 = __builtin_bit_cast(bfloat16_t, (uint16_t)14546);
    float c78 = 0.5f;
    float c79 = -1.0f;
    float c80 = 1.0f;
    float c81 = 7.81250012E-4f;
    float c82 = 0.0f;
    vector_bool mask83 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask84 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask85 = asc_create_mask_b8(PAT_ALL);
    vector_bool mask86 = asc_create_mask_b16(PAT_VL8);
    vector_float v87;
    asc_duplicate_scalar(v87, c82);
    vector_float iter88 = v87;
    #pragma unroll 5
    for (int32_t i89 = 0; i89 < 1280; i89 = (int32_t)((uint32_t)i89 + (uint32_t)64)) {
        int32_t t90 = i89;
        vector_float v91;
        asc_loadalign(v91, buf69 + t90);
        vector_float v92;
        asc_loadalign(v92, buf70 + t90);
        vector_float v93;
        asc_add(v93, v91, v92, mask83);
        vector_bfloat16_t v94;
        asc_float2bfloat16_rn(v94, v93, mask83, ASC_POSITION_EVEN);
        vector_float v95;
        asc_bfloat162float(v95, *(vector_bfloat16_t*)&v94, mask83
);
        asc_storealign(buf69 + t90, v95, mask83);
        vector_float v96;
        asc_mul(v96, v95, v95, mask83);
        vector_float v97;
        asc_add(v97, iter88, v96, mask83);
        iter88 = v97;
    }
    vector_float v98;
    asc_reduce_sum(v98, iter88, mask83);
    vector_float v99;
    asc_mul_scalar(v99, v98, c81, mask83);
    vector_float v100;
    asc_add_scalar(v100, v99, arg71, mask83);
    vector_float v101;
    asc_duplicate_scalar(v101, c80);
    vector_float v102;
    asc_sqrt(v102, v100, mask83);
    vector_float v103;
    asc_div(v103, v101, v102, mask83);
    vector_float v104;
    asc_mul(v104, v103, v103, mask83);
    vector_float v105;
    asc_mul_scalar(v105, v104, c79, mask83);
    asc_mula(v105, v103, v103, mask83);
    vector_float v106;
    asc_mul_scalar(v106, v100, c79, mask83);
    asc_mula(v101, v106, v104, mask83);
    asc_mula(v101, v106, v105, mask83);
    vector_float v107;
    asc_mul_scalar(v107, v103, c78, mask83);
    asc_mula(v103, v107, v101, mask83);
    vector_float v108;
    asc_duplicate(v108, v103, mask83);
    asc_mem_bar(VST_VLD);
    #pragma unroll 5
    for (int32_t i109 = 0; i109 < 1280; i109 = (int32_t)((uint32_t)i109 + (uint32_t)64)) {
        int32_t t110 = i109;
        vector_float v111;
        asc_loadalign(v111, buf69 + t110);
        vector_float v112;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v112, (__ubuf__ bfloat16_t*) (buf72 + t110));
        vector_float v113;
        asc_bfloat162float(v113, *(vector_bfloat16_t*)&v112, mask83
);
        vector_float v114;
        asc_mul(v114, v111, v108, mask83);
        vector_float v115;
        asc_mul(v115, v114, v113, mask83);
        vector_bfloat16_t v116;
        asc_float2bfloat16_rn(v116, v115, mask83, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf73 + t110), *(vector_uint32_t*)&v116, mask83);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v117;
    asc_duplicate_scalar(v117, 32767, mask84);
    vector_uint16_t v118;
    asc_duplicate_scalar(v118, 31, mask84);
    vector_uint16_t v119;
    asc_duplicate_scalar(v119, 8, mask84);
    vector_uint16_t v120;
    asc_duplicate_scalar(v120, 254, mask84);
    vector_bfloat16_t v121;
    asc_duplicate_scalar(v121, c77, mask84);
    #pragma unroll 5
    for (int32_t i122 = 0; i122 < 5; i122 = (int32_t)((uint32_t)i122 + (uint32_t)1)) {
        int32_t t123 = i122 * 256;
        int32_t t124 = t123;
        vector_bfloat16_t v125;
        vector_bfloat16_t v126;
        asc_loadalign_deintlv(v125, v126, (__ubuf__ bfloat16_t*)(buf73 + t124));
        vector_uint16_t &r127 = (vector_uint16_t &)v125;
        vector_uint16_t v128;
        asc_and(v128, r127, v117, mask84);
        vector_uint16_t &r129 = (vector_uint16_t &)v126;
        vector_uint16_t v130;
        asc_and(v130, r129, v117, mask84);
        vector_uint16_t v131;
        asc_max(v131, v128, v130, mask84);
        vector_uint16_t v132;
        asc_reduce_max_datablock(v132, v131, mask84);
        vector_uint16_t &r133 = (vector_uint16_t &)v121;
        vector_uint16_t v134;
        asc_max(v134, v132, r133, mask84);
        vector_uint16_t v135;
        asc_add(v135, v134, v118, mask84);
        vector_uint16_t v136;
        asc_shiftright_scalar(v136, v135, 7, mask84);
        vector_uint16_t v137;
        asc_sub(v137, v136, v119, mask84);
        vector_uint16_t v138;
        asc_sub(v138, v120, v137, mask84);
        vector_uint16_t v139;
        asc_shiftleft_scalar(v139, v138, 7, mask84);
        int32_t t140 = i122 * 32;
        int32_t t141 = t140;
        asc_storealign_pack((__ubuf__ uint16_t*)(buf74 + t141), *(vector_uint16_t*)&v137, mask86);
        vector_uint16_t v142;
        asc_arange(*(vector_int16_t*)&v142, static_cast<int16_t>(0));
        vector_uint16_t v143;
        asc_shiftright_scalar(v143, v142, 4, mask84);
        vector_uint16_t v144;
        asc_gather(v144, v139, v143);
        vector_bfloat16_t &r145 = (vector_bfloat16_t &)v144;
        vector_bfloat16_t v146;
        asc_mul(v146, v125, r145, mask84);
        vector_bfloat16_t v147;
        asc_mul(v147, v126, r145, mask84);
        vector_float v148;
        asc_bfloat162float(v148, *(vector_bfloat16_t*)&v146, mask84
);
        vector_fp8_e4m3fn_t v149;
        asc_float2e4m3_rn_sat(v149, v148, mask83
);
        vector_float v150;
        asc_bfloat162float(v150, *(vector_bfloat16_t*)&v147, mask84
);
        vector_fp8_e4m3fn_t v151;
        asc_float2e4m3_rn_sat_v2(v151, v150, mask83);
        vector_float v152;
        asc_bfloat162float_v2(v152, v146, mask84
);
        vector_fp8_e4m3fn_t v153;
        asc_float2e4m3_rn_sat_v3(v153, v152, mask83);
        vector_float v154;
        asc_bfloat162float_v2(v154, v147, mask84
);
        vector_fp8_e4m3fn_t v155;
        asc_float2e4m3_rn_sat_v4(v155, v154, mask83);
        vector_uint8_t &r156 = (vector_uint8_t &)v149;
        vector_uint8_t &r157 = (vector_uint8_t &)v151;
        vector_uint8_t v158;
        asc_or(v158, r156, r157, mask85);
        vector_uint8_t &r159 = (vector_uint8_t &)v153;
        vector_uint8_t &r160 = (vector_uint8_t &)v155;
        vector_uint8_t v161;
        asc_or(v161, r159, r160, mask85);
        vector_uint8_t v162;
        asc_or(v162, v158, v161, mask85);
        asc_storealign(buf75 + t124, v162, mask85);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i163 = 0; i163 < 1; i163 = (int32_t)((uint32_t)i163 + (uint32_t)1)) {
        vector_uint8_t v164;
        asc_loadalign(v164, buf74 + 0);
        vector_uint8_t v165;
        asc_arange(*(vector_int8_t*)&v165, static_cast<int8_t>(0));
        vector_uint8_t v166;
        asc_duplicate_scalar(v166, 56, mask85);
        vector_uint8_t v167;
        asc_and(v167, v165, v166, mask85);
        vector_uint8_t v168;
        asc_shiftleft_scalar(v168, v167, 2, mask85);
        vector_uint8_t v169;
        asc_duplicate_scalar(v169, 7, mask85);
        vector_uint8_t v170;
        asc_and(v170, v165, v169, mask85);
        vector_uint8_t v171;
        asc_or(v171, v168, v170, mask85);
        vector_uint8_t v172;
        asc_gather(v172, v164, v171);
        asc_storealign(buf76 + 0, v172, mask85);
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf1(__ubuf__ float* buf173, __ubuf__ float* buf174, float arg175, __ubuf__ bfloat16_t* buf176, __ubuf__ bfloat16_t* buf177, __ubuf__ float* buf178, __ubuf__ float* buf179, __ubuf__ uint16_t* buf180, __ubuf__ uint16_t* buf181, __ubuf__ uint8_t* buf182, __ubuf__ uint16_t* buf183)
{
    vector_bool vmask;
    bfloat16_t c184 = __builtin_bit_cast(bfloat16_t, (uint16_t)14546);
    float c185 = 0.5f;
    float c186 = -1.0f;
    float c187 = 1.0f;
    float c188 = 0.001953125f;
    float c189 = 0.0f;
    vector_bool mask190 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask191 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask192 = asc_create_mask_b16(PAT_VL16);
    vector_bool mask193 = asc_create_mask_b8(PAT_ALL);
    vector_float v194;
    asc_duplicate_scalar(v194, c189);
    vector_float iter195 = v194;
    #pragma unroll 8
    for (int32_t i196 = 0; i196 < 512; i196 = (int32_t)((uint32_t)i196 + (uint32_t)64)) {
        int32_t t197 = i196;
        vector_float v198;
        asc_loadalign(v198, buf173 + t197);
        vector_float v199;
        asc_loadalign(v199, buf174 + t197);
        vector_float v200;
        asc_add(v200, v198, v199, mask190);
        vector_bfloat16_t v201;
        asc_float2bfloat16_rn(v201, v200, mask190, ASC_POSITION_EVEN);
        vector_float v202;
        asc_bfloat162float(v202, *(vector_bfloat16_t*)&v201, mask190
);
        asc_storealign(buf173 + t197, v202, mask190);
        vector_float v203;
        asc_mul(v203, v202, v202, mask190);
        vector_float v204;
        asc_add(v204, iter195, v203, mask190);
        iter195 = v204;
    }
    vector_float v205;
    asc_reduce_sum(v205, iter195, mask190);
    vector_float v206;
    asc_mul_scalar(v206, v205, c188, mask190);
    vector_float v207;
    asc_add_scalar(v207, v206, arg175, mask190);
    vector_float v208;
    asc_duplicate_scalar(v208, c187);
    vector_float v209;
    asc_sqrt(v209, v207, mask190);
    vector_float v210;
    asc_div(v210, v208, v209, mask190);
    vector_float v211;
    asc_mul(v211, v210, v210, mask190);
    vector_float v212;
    asc_mul_scalar(v212, v211, c186, mask190);
    asc_mula(v212, v210, v210, mask190);
    vector_float v213;
    asc_mul_scalar(v213, v207, c186, mask190);
    asc_mula(v208, v213, v211, mask190);
    asc_mula(v208, v213, v212, mask190);
    vector_float v214;
    asc_mul_scalar(v214, v210, c185, mask190);
    asc_mula(v210, v214, v208, mask190);
    vector_float v215;
    asc_duplicate(v215, v210, mask190);
    asc_mem_bar(VST_VLD);
    #pragma unroll 8
    for (int32_t i216 = 0; i216 < 512; i216 = (int32_t)((uint32_t)i216 + (uint32_t)64)) {
        int32_t t217 = i216;
        vector_float v218;
        asc_loadalign(v218, buf173 + t217);
        vector_float v219;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v219, (__ubuf__ bfloat16_t*) (buf176 + t217));
        vector_float v220;
        asc_bfloat162float(v220, *(vector_bfloat16_t*)&v219, mask190
);
        vector_float v221;
        asc_mul(v221, v218, v215, mask190);
        vector_float v222;
        asc_mul(v222, v221, v220, mask190);
        vector_bfloat16_t v223;
        asc_float2bfloat16_rn(v223, v222, mask190, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf177 + t217), *(vector_uint32_t*)&v223, mask190);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i224 = 0; i224 < 1; i224 = (int32_t)((uint32_t)i224 + (uint32_t)1)) {
        vector_float v225;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v225, (__ubuf__ bfloat16_t*) (buf177 + 448));
        vector_float v226;
        asc_bfloat162float(v226, *(vector_bfloat16_t*)&v225, mask190
);
        asc_storealign(buf173 + 448, v226, mask190);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i227 = 0; i227 < 1; i227 = (int32_t)((uint32_t)i227 + (uint32_t)1)) {
        vector_float v228;
        vector_float v229;
        asc_loadalign_deintlv(v228, v229, (__ubuf__ float*)(buf173 + 448));
        vector_float v230;
        vector_float v231;
        asc_loadalign_deintlv(v230, v231, (__ubuf__ float*)(buf178 + 0));
        vector_float v232;
        vector_float v233;
        asc_loadalign_deintlv(v232, v233, (__ubuf__ float*)(buf179 + 0));
        vector_float v234;
        asc_mul(v234, v228, v230, mask190);
        vector_float v235;
        asc_mul(v235, v229, v232, mask190);
        vector_float v236;
        asc_sub(v236, v234, v235, mask190);
        vector_float v237;
        asc_mul(v237, v229, v230, mask190);
        vector_float v238;
        asc_mul(v238, v228, v232, mask190);
        vector_float v239;
        asc_add(v239, v237, v238, mask190);
        vector_float v240;
        vector_float v241;
        asc_intlv(v240, v241, v236, v239);
        vector_bfloat16_t v242;
        asc_float2bfloat16_rn(v242, v240, mask190, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf177 + 448), *(vector_uint32_t*)&v242, mask190);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v243;
    asc_duplicate_scalar(v243, 32767, mask191);
    vector_uint16_t v244;
    asc_duplicate_scalar(v244, 31, mask191);
    vector_uint16_t v245;
    asc_duplicate_scalar(v245, 8, mask191);
    vector_uint16_t v246;
    asc_duplicate_scalar(v246, 254, mask191);
    vector_bfloat16_t v247;
    asc_duplicate_scalar(v247, c184, mask191);
    #pragma unroll 2
    for (int32_t i248 = 0; i248 < 2; i248 = (int32_t)((uint32_t)i248 + (uint32_t)1)) {
        int32_t t249 = i248 * 256;
        int32_t t250 = t249;
        vector_bfloat16_t v251;
        vector_bfloat16_t v252;
        asc_loadalign_deintlv(v251, v252, (__ubuf__ bfloat16_t*)(buf177 + t250));
        vector_uint16_t &r253 = (vector_uint16_t &)v251;
        vector_uint16_t v254;
        asc_and(v254, r253, v243, mask191);
        vector_uint16_t &r255 = (vector_uint16_t &)v252;
        vector_uint16_t v256;
        asc_and(v256, r255, v243, mask191);
        vector_uint16_t v257;
        asc_max(v257, v254, v256, mask191);
        vector_uint16_t v258;
        asc_reduce_max_datablock(v258, v257, mask191);
        vector_uint16_t &r259 = (vector_uint16_t &)v247;
        vector_uint16_t v260;
        asc_max(v260, v258, r259, mask191);
        vector_uint16_t v261;
        asc_add(v261, v260, v244, mask191);
        vector_uint16_t v262;
        asc_shiftright_scalar(v262, v261, 7, mask191);
        vector_uint16_t v263;
        asc_sub(v263, v262, v245, mask191);
        vector_uint16_t v264;
        asc_shiftleft_scalar(v264, v263, 7, mask191);
        vector_uint16_t v265;
        vector_uint16_t v266;
        asc_intlv(v265, v266, v264, v264);
        int32_t t267 = i248 * 16;
        int32_t t268 = t267;
        asc_storealign(buf180 + t268, v265, mask192);
        vector_uint16_t v269;
        asc_sub(v269, v246, v263, mask191);
        vector_uint16_t v270;
        asc_shiftleft_scalar(v270, v269, 7, mask191);
        asc_storealign(buf181 + t268, v270, mask192);
    }
    asc_mem_bar(VST_VLD);
    #pragma unroll 2
    for (int32_t i271 = 0; i271 < 2; i271 = (int32_t)((uint32_t)i271 + (uint32_t)1)) {
        int32_t t272 = i271 * 256;
        int32_t t273 = t272;
        vector_bfloat16_t v274;
        vector_bfloat16_t v275;
        asc_loadalign_deintlv(v274, v275, (__ubuf__ bfloat16_t*)(buf177 + t273));
        int32_t t276 = i271 * 16;
        int32_t t277 = t276;
        vector_uint16_t v278;
        vlds(v278, (__ubuf__ uint16_t*)(buf181 + t277), 0, E2B_B16);
        vector_bfloat16_t &r279 = (vector_bfloat16_t &)v278;
        vector_bfloat16_t v280;
        asc_mul(v280, v274, r279, mask191);
        vector_bfloat16_t v281;
        asc_mul(v281, v275, r279, mask191);
        vector_float v282;
        asc_bfloat162float(v282, *(vector_bfloat16_t*)&v280, mask191
);
        vector_fp8_e4m3fn_t v283;
        asc_float2e4m3_rn_sat(v283, v282, mask190
);
        vector_float v284;
        asc_bfloat162float(v284, *(vector_bfloat16_t*)&v281, mask191
);
        vector_fp8_e4m3fn_t v285;
        asc_float2e4m3_rn_sat_v2(v285, v284, mask190);
        vector_float v286;
        asc_bfloat162float_v2(v286, v280, mask191
);
        vector_fp8_e4m3fn_t v287;
        asc_float2e4m3_rn_sat_v3(v287, v286, mask190);
        vector_float v288;
        asc_bfloat162float_v2(v288, v281, mask191
);
        vector_fp8_e4m3fn_t v289;
        asc_float2e4m3_rn_sat_v4(v289, v288, mask190);
        vector_uint8_t &r290 = (vector_uint8_t &)v283;
        vector_uint8_t &r291 = (vector_uint8_t &)v285;
        vector_uint8_t v292;
        asc_or(v292, r290, r291, mask193);
        vector_uint8_t &r293 = (vector_uint8_t &)v287;
        vector_uint8_t &r294 = (vector_uint8_t &)v289;
        vector_uint8_t v295;
        asc_or(v295, r293, r294, mask193);
        vector_uint8_t v296;
        asc_or(v296, v292, v295, mask193);
        asc_storealign(buf182 + t273, v296, mask193);
    }
    for (int32_t i297 = 0; i297 < 1; i297 = (int32_t)((uint32_t)i297 + (uint32_t)1)) {
        vector_uint16_t v298;
        vector_uint16_t v299;
        asc_loadalign_deintlv(v298, v299, (__ubuf__ uint16_t*)(buf180 + 0));
        asc_storealign(buf183 + 256, v298, mask192);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf2(__ubuf__ float* buf300, __ubuf__ float* buf301)
{
    vector_bool vmask;
    float c302 = 0.015625f;
    for (int32_t i303 = 0; i303 < 1; i303 = (int32_t)((uint32_t)i303 + (uint32_t)1)) {
        vector_bool mask304 = asc_create_mask_b32(PAT_ALL);
        vector_float v305;
        asc_loadalign(v305, buf300 + 0);
        vector_float v306;
        asc_loadalign(v306, buf300 + 64);
        vector_float v307;
        asc_add(v307, v305, v306, mask304);
        vector_float v308;
        asc_loadalign(v308, buf300 + 128);
        vector_float v309;
        asc_add(v309, v307, v308, mask304);
        vector_float v310;
        asc_loadalign(v310, buf300 + 192);
        vector_float v311;
        asc_add(v311, v309, v310, mask304);
        vector_float v312;
        asc_loadalign(v312, buf300 + 256);
        vector_float v313;
        asc_add(v313, v311, v312, mask304);
        vector_float v314;
        asc_loadalign(v314, buf300 + 320);
        vector_float v315;
        asc_add(v315, v313, v314, mask304);
        vector_float v316;
        asc_loadalign(v316, buf300 + 384);
        vector_float v317;
        asc_add(v317, v315, v316, mask304);
        vector_float v318;
        asc_loadalign(v318, buf300 + 448);
        vector_float v319;
        asc_add(v319, v317, v318, mask304);
        vector_float v320;
        asc_loadalign(v320, buf300 + 512);
        vector_float v321;
        asc_add(v321, v319, v320, mask304);
        vector_float v322;
        asc_loadalign(v322, buf300 + 576);
        vector_float v323;
        asc_add(v323, v321, v322, mask304);
        vector_float v324;
        asc_loadalign(v324, buf300 + 640);
        vector_float v325;
        asc_add(v325, v323, v324, mask304);
        vector_float v326;
        asc_loadalign(v326, buf300 + 704);
        vector_float v327;
        asc_add(v327, v325, v326, mask304);
        vector_float v328;
        asc_loadalign(v328, buf300 + 768);
        vector_float v329;
        asc_add(v329, v327, v328, mask304);
        vector_float v330;
        asc_loadalign(v330, buf300 + 832);
        vector_float v331;
        asc_add(v331, v329, v330, mask304);
        vector_float v332;
        asc_loadalign(v332, buf300 + 896);
        vector_float v333;
        asc_add(v333, v331, v332, mask304);
        vector_float v334;
        asc_loadalign(v334, buf300 + 960);
        vector_float v335;
        asc_add(v335, v333, v334, mask304);
        vector_bfloat16_t v336;
        asc_float2bfloat16_rn(v336, v335, mask304, ASC_POSITION_EVEN);
        vector_float v337;
        asc_bfloat162float(v337, *(vector_bfloat16_t*)&v336, mask304
);
        vector_float v338;
        asc_mul_scalar(v338, v337, c302, mask304);
        asc_storealign(buf301 + 0, v338, mask304);
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf3(__ubuf__ bfloat16_t* buf339, __ubuf__ float* buf340, __ubuf__ float* buf341, __ubuf__ uint8_t* buf342, __ubuf__ uint8_t* buf343, __ubuf__ uint8_t* buf344)
{
    vector_bool vmask;
    float c345 = -1.0f;
    float c346 = 1.0f;
    vector_bool mask347 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask348 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask349 = asc_create_mask_b8(PAT_ALL);
    vector_bool mask350 = asc_create_mask_b16(PAT_VL8);
    vector_int32_t v351;
    asc_arange(v351, 0);
    vector_int32_t v352;
    asc_duplicate_scalar(v352, 1, mask347);
    vector_int32_t v353;
    asc_xor(v353, v351, v352, mask347);
    vector_uint32_t &r354 = (vector_uint32_t &)v353;
    vector_int32_t v355;
    asc_and(v355, v351, v352, mask347);
    vector_float v356;
    asc_duplicate_scalar(v356, c346, mask347);
    vector_float v357;
    asc_duplicate_scalar(v357, c345, mask347);
    vector_int32_t v358;
    asc_duplicate_scalar(v358, 0, mask347);
    vector_bool m359;
    asc_ne(m359, v355, v358, mask347);
    vector_float v360;
    asc_select(v360, v356, v357, m359);
    #pragma unroll
    for (int32_t i361 = 0; i361 < kResM; i361 = (int32_t)((uint32_t)i361 + (uint32_t)1)) {
        int32_t t362 = i361 * 128;
        int32_t t363 = t362 + 64;
        int32_t t364 = t363;
        vector_float v365;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v365, (__ubuf__ bfloat16_t*) (buf339 + t364));
        vector_float v366;
        asc_bfloat162float(v366, *(vector_bfloat16_t*)&v365, mask347
);
        vector_int32_t &r367 = (vector_int32_t &)v366;
        vector_int32_t v368;
        asc_gather(v368, r367, r354);
        vector_float &r369 = (vector_float &)v368;
        vector_float v370;
        asc_mul(v370, r369, v360, mask347);
        int32_t t371 = i361 * 64;
        int32_t t372 = t371;
        vector_float v373;
        asc_loadalign(v373, buf340 + t372);
        vector_float v374;
        asc_loadalign(v374, buf341 + t372);
        vector_float v375;
        asc_mul(v375, v366, v374, mask347);
        asc_madd(v370, v373, v375, mask347);
        vector_bfloat16_t v376;
        asc_float2bfloat16_rn(v376, v370, mask347, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf339 + t364), *(vector_uint32_t*)&v376, mask347);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i377 = 0; i377 < 1; i377 = (int32_t)((uint32_t)i377 + (uint32_t)1)) {
        vector_uint16_t v378;
        asc_duplicate_scalar(v378, 32767, mask348);
        vector_bfloat16_t v379;
        vector_bfloat16_t v380;
        asc_loadalign_deintlv(v379, v380, (__ubuf__ bfloat16_t*)(buf339 + 0));
        vector_uint16_t &r381 = (vector_uint16_t &)v379;
        vector_uint16_t v382;
        asc_and(v382, r381, v378, mask348);
        vector_uint16_t &r383 = (vector_uint16_t &)v380;
        vector_uint16_t v384;
        asc_and(v384, r383, v378, mask348);
        vector_uint16_t v385;
        asc_max(v385, v382, v384, mask348);
        vector_uint16_t v386;
        asc_reduce_max_datablock(v386, v385, mask348);
        vector_uint16_t v387;
        asc_duplicate_scalar(v387, 63, mask348);
        vector_uint16_t v388;
        asc_add(v388, v386, v387, mask348);
        vector_uint16_t v389;
        asc_shiftright_scalar(v389, v388, 7, mask348);
        vector_uint16_t v390;
        asc_duplicate_scalar(v390, 3, mask348);
        vector_uint16_t v391;
        asc_max(v391, v389, v390, mask348);
        vector_uint16_t v392;
        asc_duplicate_scalar(v392, 2, mask348);
        vector_uint16_t v393;
        asc_sub(v393, v391, v392, mask348);
        vector_uint16_t v394;
        asc_duplicate_scalar(v394, 254, mask348);
        vector_uint16_t v395;
        asc_sub(v395, v394, v393, mask348);
        vector_uint16_t v396;
        asc_shiftleft_scalar(v396, v395, 7, mask348);
        vector_uint16_t v397;
        asc_arange(*(vector_int16_t*)&v397, static_cast<int16_t>(0));
        vector_uint16_t v398;
        asc_shiftright_scalar(v398, v397, 4, mask348);
        vector_uint16_t v399;
        asc_gather(v399, v396, v398);
        vector_bfloat16_t &r400 = (vector_bfloat16_t &)v399;
        vector_bfloat16_t v401;
        asc_mul(v401, v379, r400, mask348);
        vector_uint16_t &r402 = (vector_uint16_t &)v401;
        vector_uint16_t v403;
        asc_and(v403, r402, v378, mask348);
        vector_uint16_t v404;
        asc_duplicate_scalar(v404, 1, mask348);
        vector_uint16_t v405;
        asc_duplicate_scalar(v405, 0, mask348);
        vector_bool m406;
        asc_gt_scalar(m406, v403, 16000, mask348);
        vector_uint16_t v407;
        asc_select(v407, v404, v405, m406);
        vector_bool m408;
        asc_gt_scalar(m408, v403, 16192, mask348);
        vector_uint16_t v409;
        asc_select(v409, v392, v407, m408);
        vector_uint16_t v410;
        asc_duplicate_scalar(v410, 31, mask348);
        vector_uint16_t v411;
        asc_add(v411, v403, v410, mask348);
        vector_uint16_t v412;
        asc_shiftright_scalar(v412, v411, 6, mask348);
        vector_uint16_t v413;
        asc_duplicate_scalar(v413, 252, mask348);
        vector_uint16_t v414;
        asc_sub(v414, v412, v413, mask348);
        vector_bool m415;
        asc_lt_scalar(m415, v403, 16256, mask348);
        vector_uint16_t v416;
        asc_select(v416, v409, v414, m415);
        vector_bool m417;
        asc_gt_scalar(m417, r381, -32768, mask348);
        vector_uint16_t v418;
        asc_duplicate_scalar(v418, 8, mask348);
        vector_uint16_t v419;
        asc_or(v419, v416, v418, mask348);
        vector_uint16_t v420;
        asc_select(v420, v419, v416, m417);
        vector_bfloat16_t v421;
        asc_mul(v421, v380, r400, mask348);
        vector_uint16_t &r422 = (vector_uint16_t &)v421;
        vector_uint16_t v423;
        asc_and(v423, r422, v378, mask348);
        vector_bool m424;
        asc_gt_scalar(m424, v423, 16000, mask348);
        vector_uint16_t v425;
        asc_select(v425, v404, v405, m424);
        vector_bool m426;
        asc_gt_scalar(m426, v423, 16192, mask348);
        vector_uint16_t v427;
        asc_select(v427, v392, v425, m426);
        vector_uint16_t v428;
        asc_add(v428, v423, v410, mask348);
        vector_uint16_t v429;
        asc_shiftright_scalar(v429, v428, 6, mask348);
        vector_uint16_t v430;
        asc_sub(v430, v429, v413, mask348);
        vector_bool m431;
        asc_lt_scalar(m431, v423, 16256, mask348);
        vector_uint16_t v432;
        asc_select(v432, v427, v430, m431);
        vector_bool m433;
        asc_gt_scalar(m433, r383, -32768, mask348);
        vector_uint16_t v434;
        asc_or(v434, v432, v418, mask348);
        vector_uint16_t v435;
        asc_select(v435, v434, v432, m433);
        vector_uint16_t v436;
        asc_shiftleft_scalar(v436, v435, 4, mask348);
        vector_uint16_t v437;
        asc_or(v437, v420, v436, mask348);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf342 + 0), *(vector_uint16_t*)&v437, mask348);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf343 + 0), *(vector_uint16_t*)&v393, mask350);
        vector_bfloat16_t v438;
        vector_bfloat16_t v439;
        asc_loadalign_deintlv(v438, v439, (__ubuf__ bfloat16_t*)(buf339 + 256));
        vector_uint16_t &r440 = (vector_uint16_t &)v438;
        vector_uint16_t v441;
        asc_and(v441, r440, v378, mask348);
        vector_uint16_t &r442 = (vector_uint16_t &)v439;
        vector_uint16_t v443;
        asc_and(v443, r442, v378, mask348);
        vector_uint16_t v444;
        asc_max(v444, v441, v443, mask348);
        vector_uint16_t v445;
        asc_reduce_max_datablock(v445, v444, mask348);
        vector_uint16_t v446;
        asc_add(v446, v445, v387, mask348);
        vector_uint16_t v447;
        asc_shiftright_scalar(v447, v446, 7, mask348);
        vector_uint16_t v448;
        asc_max(v448, v447, v390, mask348);
        vector_uint16_t v449;
        asc_sub(v449, v448, v392, mask348);
        vector_uint16_t v450;
        asc_sub(v450, v394, v449, mask348);
        vector_uint16_t v451;
        asc_shiftleft_scalar(v451, v450, 7, mask348);
        vector_uint16_t v452;
        asc_gather(v452, v451, v398);
        vector_bfloat16_t &r453 = (vector_bfloat16_t &)v452;
        vector_bfloat16_t v454;
        asc_mul(v454, v438, r453, mask348);
        vector_uint16_t &r455 = (vector_uint16_t &)v454;
        vector_uint16_t v456;
        asc_and(v456, r455, v378, mask348);
        vector_bool m457;
        asc_gt_scalar(m457, v456, 16000, mask348);
        vector_uint16_t v458;
        asc_select(v458, v404, v405, m457);
        vector_bool m459;
        asc_gt_scalar(m459, v456, 16192, mask348);
        vector_uint16_t v460;
        asc_select(v460, v392, v458, m459);
        vector_uint16_t v461;
        asc_add(v461, v456, v410, mask348);
        vector_uint16_t v462;
        asc_shiftright_scalar(v462, v461, 6, mask348);
        vector_uint16_t v463;
        asc_sub(v463, v462, v413, mask348);
        vector_bool m464;
        asc_lt_scalar(m464, v456, 16256, mask348);
        vector_uint16_t v465;
        asc_select(v465, v460, v463, m464);
        vector_bool m466;
        asc_gt_scalar(m466, r440, -32768, mask348);
        vector_uint16_t v467;
        asc_or(v467, v465, v418, mask348);
        vector_uint16_t v468;
        asc_select(v468, v467, v465, m466);
        vector_bfloat16_t v469;
        asc_mul(v469, v439, r453, mask348);
        vector_uint16_t &r470 = (vector_uint16_t &)v469;
        vector_uint16_t v471;
        asc_and(v471, r470, v378, mask348);
        vector_bool m472;
        asc_gt_scalar(m472, v471, 16000, mask348);
        vector_uint16_t v473;
        asc_select(v473, v404, v405, m472);
        vector_bool m474;
        asc_gt_scalar(m474, v471, 16192, mask348);
        vector_uint16_t v475;
        asc_select(v475, v392, v473, m474);
        vector_uint16_t v476;
        asc_add(v476, v471, v410, mask348);
        vector_uint16_t v477;
        asc_shiftright_scalar(v477, v476, 6, mask348);
        vector_uint16_t v478;
        asc_sub(v478, v477, v413, mask348);
        vector_bool m479;
        asc_lt_scalar(m479, v471, 16256, mask348);
        vector_uint16_t v480;
        asc_select(v480, v475, v478, m479);
        vector_bool m481;
        asc_gt_scalar(m481, r442, -32768, mask348);
        vector_uint16_t v482;
        asc_or(v482, v480, v418, mask348);
        vector_uint16_t v483;
        asc_select(v483, v482, v480, m481);
        vector_uint16_t v484;
        asc_shiftleft_scalar(v484, v483, 4, mask348);
        vector_uint16_t v485;
        asc_or(v485, v468, v484, mask348);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf342 + 128), *(vector_uint16_t*)&v485, mask348);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf343 + 32), *(vector_uint16_t*)&v449, mask350);
        vector_bfloat16_t v486;
        vector_bfloat16_t v487;
        asc_loadalign_deintlv(v486, v487, (__ubuf__ bfloat16_t*)(buf339 + 512));
        vector_uint16_t &r488 = (vector_uint16_t &)v486;
        vector_uint16_t v489;
        asc_and(v489, r488, v378, mask348);
        vector_uint16_t &r490 = (vector_uint16_t &)v487;
        vector_uint16_t v491;
        asc_and(v491, r490, v378, mask348);
        vector_uint16_t v492;
        asc_max(v492, v489, v491, mask348);
        vector_uint16_t v493;
        asc_reduce_max_datablock(v493, v492, mask348);
        vector_uint16_t v494;
        asc_add(v494, v493, v387, mask348);
        vector_uint16_t v495;
        asc_shiftright_scalar(v495, v494, 7, mask348);
        vector_uint16_t v496;
        asc_max(v496, v495, v390, mask348);
        vector_uint16_t v497;
        asc_sub(v497, v496, v392, mask348);
        vector_uint16_t v498;
        asc_sub(v498, v394, v497, mask348);
        vector_uint16_t v499;
        asc_shiftleft_scalar(v499, v498, 7, mask348);
        vector_uint16_t v500;
        asc_gather(v500, v499, v398);
        vector_bfloat16_t &r501 = (vector_bfloat16_t &)v500;
        vector_bfloat16_t v502;
        asc_mul(v502, v486, r501, mask348);
        vector_uint16_t &r503 = (vector_uint16_t &)v502;
        vector_uint16_t v504;
        asc_and(v504, r503, v378, mask348);
        vector_bool m505;
        asc_gt_scalar(m505, v504, 16000, mask348);
        vector_uint16_t v506;
        asc_select(v506, v404, v405, m505);
        vector_bool m507;
        asc_gt_scalar(m507, v504, 16192, mask348);
        vector_uint16_t v508;
        asc_select(v508, v392, v506, m507);
        vector_uint16_t v509;
        asc_add(v509, v504, v410, mask348);
        vector_uint16_t v510;
        asc_shiftright_scalar(v510, v509, 6, mask348);
        vector_uint16_t v511;
        asc_sub(v511, v510, v413, mask348);
        vector_bool m512;
        asc_lt_scalar(m512, v504, 16256, mask348);
        vector_uint16_t v513;
        asc_select(v513, v508, v511, m512);
        vector_bool m514;
        asc_gt_scalar(m514, r488, -32768, mask348);
        vector_uint16_t v515;
        asc_or(v515, v513, v418, mask348);
        vector_uint16_t v516;
        asc_select(v516, v515, v513, m514);
        vector_bfloat16_t v517;
        asc_mul(v517, v487, r501, mask348);
        vector_uint16_t &r518 = (vector_uint16_t &)v517;
        vector_uint16_t v519;
        asc_and(v519, r518, v378, mask348);
        vector_bool m520;
        asc_gt_scalar(m520, v519, 16000, mask348);
        vector_uint16_t v521;
        asc_select(v521, v404, v405, m520);
        vector_bool m522;
        asc_gt_scalar(m522, v519, 16192, mask348);
        vector_uint16_t v523;
        asc_select(v523, v392, v521, m522);
        vector_uint16_t v524;
        asc_add(v524, v519, v410, mask348);
        vector_uint16_t v525;
        asc_shiftright_scalar(v525, v524, 6, mask348);
        vector_uint16_t v526;
        asc_sub(v526, v525, v413, mask348);
        vector_bool m527;
        asc_lt_scalar(m527, v519, 16256, mask348);
        vector_uint16_t v528;
        asc_select(v528, v523, v526, m527);
        vector_bool m529;
        asc_gt_scalar(m529, r490, -32768, mask348);
        vector_uint16_t v530;
        asc_or(v530, v528, v418, mask348);
        vector_uint16_t v531;
        asc_select(v531, v530, v528, m529);
        vector_uint16_t v532;
        asc_shiftleft_scalar(v532, v531, 4, mask348);
        vector_uint16_t v533;
        asc_or(v533, v516, v532, mask348);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf342 + 256), *(vector_uint16_t*)&v533, mask348);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf343 + 64), *(vector_uint16_t*)&v497, mask350);
        if constexpr (kResM > 6) {
            vector_bfloat16_t v486_p3;
            vector_bfloat16_t v487_p3;
            asc_loadalign_deintlv(v486_p3, v487_p3, (__ubuf__ bfloat16_t*)(buf339 + 768));
            vector_uint16_t &r488_p3 = (vector_uint16_t &)v486_p3;
            vector_uint16_t v489_p3;
            asc_and(v489_p3, r488_p3, v378, mask348);
            vector_uint16_t &r490_p3 = (vector_uint16_t &)v487_p3;
            vector_uint16_t v491_p3;
            asc_and(v491_p3, r490_p3, v378, mask348);
            vector_uint16_t v492_p3;
            asc_max(v492_p3, v489_p3, v491_p3, mask348);
            vector_uint16_t v493_p3;
            asc_reduce_max_datablock(v493_p3, v492_p3, mask348);
            vector_uint16_t v494_p3;
            asc_add(v494_p3, v493_p3, v387, mask348);
            vector_uint16_t v495_p3;
            asc_shiftright_scalar(v495_p3, v494_p3, 7, mask348);
            vector_uint16_t v496_p3;
            asc_max(v496_p3, v495_p3, v390, mask348);
            vector_uint16_t v497_p3;
            asc_sub(v497_p3, v496_p3, v392, mask348);
            vector_uint16_t v498_p3;
            asc_sub(v498_p3, v394, v497_p3, mask348);
            vector_uint16_t v499_p3;
            asc_shiftleft_scalar(v499_p3, v498_p3, 7, mask348);
            vector_uint16_t v500_p3;
            asc_gather(v500_p3, v499_p3, v398);
            vector_bfloat16_t &r501_p3 = (vector_bfloat16_t &)v500_p3;
            vector_bfloat16_t v502_p3;
            asc_mul(v502_p3, v486_p3, r501_p3, mask348);
            vector_uint16_t &r503_p3 = (vector_uint16_t &)v502_p3;
            vector_uint16_t v504_p3;
            asc_and(v504_p3, r503_p3, v378, mask348);
            vector_bool m505_p3;
            asc_gt_scalar(m505_p3, v504_p3, 16000, mask348);
            vector_uint16_t v506_p3;
            asc_select(v506_p3, v404, v405, m505_p3);
            vector_bool m507_p3;
            asc_gt_scalar(m507_p3, v504_p3, 16192, mask348);
            vector_uint16_t v508_p3;
            asc_select(v508_p3, v392, v506_p3, m507_p3);
            vector_uint16_t v509_p3;
            asc_add(v509_p3, v504_p3, v410, mask348);
            vector_uint16_t v510_p3;
            asc_shiftright_scalar(v510_p3, v509_p3, 6, mask348);
            vector_uint16_t v511_p3;
            asc_sub(v511_p3, v510_p3, v413, mask348);
            vector_bool m512_p3;
            asc_lt_scalar(m512_p3, v504_p3, 16256, mask348);
            vector_uint16_t v513_p3;
            asc_select(v513_p3, v508_p3, v511_p3, m512_p3);
            vector_bool m514_p3;
            asc_gt_scalar(m514_p3, r488_p3, -32768, mask348);
            vector_uint16_t v515_p3;
            asc_or(v515_p3, v513_p3, v418, mask348);
            vector_uint16_t v516_p3;
            asc_select(v516_p3, v515_p3, v513_p3, m514_p3);
            vector_bfloat16_t v517_p3;
            asc_mul(v517_p3, v487_p3, r501_p3, mask348);
            vector_uint16_t &r518_p3 = (vector_uint16_t &)v517_p3;
            vector_uint16_t v519_p3;
            asc_and(v519_p3, r518_p3, v378, mask348);
            vector_bool m520_p3;
            asc_gt_scalar(m520_p3, v519_p3, 16000, mask348);
            vector_uint16_t v521_p3;
            asc_select(v521_p3, v404, v405, m520_p3);
            vector_bool m522_p3;
            asc_gt_scalar(m522_p3, v519_p3, 16192, mask348);
            vector_uint16_t v523_p3;
            asc_select(v523_p3, v392, v521_p3, m522_p3);
            vector_uint16_t v524_p3;
            asc_add(v524_p3, v519_p3, v410, mask348);
            vector_uint16_t v525_p3;
            asc_shiftright_scalar(v525_p3, v524_p3, 6, mask348);
            vector_uint16_t v526_p3;
            asc_sub(v526_p3, v525_p3, v413, mask348);
            vector_bool m527_p3;
            asc_lt_scalar(m527_p3, v519_p3, 16256, mask348);
            vector_uint16_t v528_p3;
            asc_select(v528_p3, v523_p3, v526_p3, m527_p3);
            vector_bool m529_p3;
            asc_gt_scalar(m529_p3, r490_p3, -32768, mask348);
            vector_uint16_t v530_p3;
            asc_or(v530_p3, v528_p3, v418, mask348);
            vector_uint16_t v531_p3;
            asc_select(v531_p3, v530_p3, v528_p3, m529_p3);
            vector_uint16_t v532_p3;
            asc_shiftleft_scalar(v532_p3, v531_p3, 4, mask348);
            vector_uint16_t v533_p3;
            asc_or(v533_p3, v516_p3, v532_p3, mask348);
            asc_storealign_pack((__ubuf__ uint16_t*)(buf342 + 384), *(vector_uint16_t*)&v533_p3, mask348);
            asc_storealign_pack((__ubuf__ uint16_t*)(buf343 + 96), *(vector_uint16_t*)&v497_p3, mask350);
        }
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i534 = 0; i534 < 1; i534 = (int32_t)((uint32_t)i534 + (uint32_t)1)) {
        vector_uint8_t v535;
        asc_arange(*(vector_int8_t*)&v535, static_cast<int8_t>(0));
        vector_uint8_t v536;
        asc_duplicate_scalar(v536, 56, mask349);
        vector_uint8_t v537;
        asc_and(v537, v535, v536, mask349);
        vector_uint8_t v538;
        asc_shiftleft_scalar(v538, v537, 2, mask349);
        vector_uint8_t v539;
        asc_duplicate_scalar(v539, 7, mask349);
        vector_uint8_t v540;
        asc_and(v540, v535, v539, mask349);
        vector_uint8_t v541;
        asc_or(v541, v538, v540, mask349);
        vector_uint8_t v542;
        asc_loadalign(v542, buf343 + 0);
        vector_uint8_t v543;
        asc_gather(v543, v542, v541);
        asc_storealign(buf344 + 0, v543, mask349);
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf5(__ubuf__ bfloat16_t* buf573, __ubuf__ float* buf574, float arg575, __ubuf__ bfloat16_t* buf576, __ubuf__ bfloat16_t* buf577)
{
    vector_bool vmask;
    float c578 = 0.5f;
    float c579 = -1.0f;
    float c580 = 1.0f;
    float c581 = 0.001953125f;
    vector_bool mask582 = asc_create_mask_b32(PAT_ALL);
    #pragma unroll 8
    for (int32_t i583 = 0; i583 < 512; i583 = (int32_t)((uint32_t)i583 + (uint32_t)64)) {
        int32_t t584 = i583;
        vector_float v585;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v585, (__ubuf__ bfloat16_t*) (buf573 + t584));
        vector_float v586;
        asc_bfloat162float(v586, *(vector_bfloat16_t*)&v585, mask582
);
        asc_storealign(buf574 + t584, v586, mask582);
    }
    asc_mem_bar(VST_VLD);
    vector_float v587;
    asc_loadalign(v587, buf574 + 0);
    vector_float v588;
    asc_loadalign(v588, buf574 + 256);
    vector_float v589;
    asc_mul(v589, v587, v587, mask582);
    vector_float v590;
    asc_mul(v590, v588, v588, mask582);
    vector_float v591;
    asc_add(v591, v589, v590, mask582);
    vector_float v592;
    asc_reduce_sum(v592, v591, mask582);
    vector_float v593;
    asc_loadalign(v593, buf574 + 64);
    vector_float v594;
    asc_loadalign(v594, buf574 + 320);
    vector_float v595;
    asc_mul(v595, v593, v593, mask582);
    vector_float v596;
    asc_mul(v596, v594, v594, mask582);
    vector_float v597;
    asc_add(v597, v595, v596, mask582);
    vector_float v598;
    asc_reduce_sum(v598, v597, mask582);
    vector_float v599;
    asc_loadalign(v599, buf574 + 128);
    vector_float v600;
    asc_loadalign(v600, buf574 + 384);
    vector_float v601;
    asc_mul(v601, v599, v599, mask582);
    vector_float v602;
    asc_mul(v602, v600, v600, mask582);
    vector_float v603;
    asc_add(v603, v601, v602, mask582);
    vector_float v604;
    asc_reduce_sum(v604, v603, mask582);
    vector_float v605;
    asc_loadalign(v605, buf574 + 192);
    vector_float v606;
    asc_loadalign(v606, buf574 + 448);
    vector_float v607;
    asc_mul(v607, v605, v605, mask582);
    vector_float v608;
    asc_mul(v608, v606, v606, mask582);
    vector_float v609;
    asc_add(v609, v607, v608, mask582);
    vector_float v610;
    asc_reduce_sum(v610, v609, mask582);
    vector_float v611;
    asc_add(v611, v592, v598, mask582);
    vector_float v612;
    asc_add(v612, v604, v610, mask582);
    vector_float v613;
    asc_add(v613, v611, v612, mask582);
    vector_float v614;
    asc_mul_scalar(v614, v613, c581, mask582);
    vector_float v615;
    asc_add_scalar(v615, v614, arg575, mask582);
    vector_float v616;
    asc_duplicate_scalar(v616, c580);
    vector_float v617;
    asc_sqrt(v617, v615, mask582);
    vector_float v618;
    asc_div(v618, v616, v617, mask582);
    vector_float v619;
    asc_mul(v619, v618, v618, mask582);
    vector_float v620;
    asc_mul_scalar(v620, v619, c579, mask582);
    asc_mula(v620, v618, v618, mask582);
    vector_float v621;
    asc_mul_scalar(v621, v615, c579, mask582);
    asc_mula(v616, v621, v619, mask582);
    asc_mula(v616, v621, v620, mask582);
    vector_float v622;
    asc_mul_scalar(v622, v618, c578, mask582);
    asc_mula(v618, v622, v616, mask582);
    vector_float v623;
    asc_duplicate(v623, v618, mask582);
    asc_mem_bar(VST_VLD);
    #pragma unroll 8
    for (int32_t i624 = 0; i624 < 512; i624 = (int32_t)((uint32_t)i624 + (uint32_t)64)) {
        int32_t t625 = i624;
        vector_float v626;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v626, (__ubuf__ bfloat16_t*) (buf576 + t625));
        vector_float v627;
        asc_bfloat162float(v627, *(vector_bfloat16_t*)&v626, mask582
);
        vector_float v628;
        asc_loadalign(v628, buf574 + t625);
        vector_float v629;
        asc_mul(v629, v628, v623, mask582);
        vector_float v630;
        asc_mul(v630, v629, v627, mask582);
        vector_bfloat16_t v631;
        asc_float2bfloat16_rn(v631, v630, mask582, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf577 + t625), *(vector_uint32_t*)&v631, mask582);
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf6(__ubuf__ bfloat16_t* buf632, __ubuf__ float* buf633, __ubuf__ float* buf634, __ubuf__ float* buf635)
{
    vector_bool vmask;
    vector_bool mask636 = asc_create_mask_b32(PAT_ALL);
    uint32_t rem638 = 8;
    vector_bool mask637 = asc_update_mask_b16(rem638);
    uint32_t rem640 = 32;
    vector_bool mask639 = asc_update_mask_b16(rem640);
    uint32_t rem642 = 32;
    vector_bool mask641 = asc_update_mask_b32(rem642);
    vector_float v643;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v643, (__ubuf__ bfloat16_t*) (buf632 + 448));
    vector_float v644;
    asc_bfloat162float(v644, *(vector_bfloat16_t*)&v643, mask636
);
    asc_storealign(buf633 + 0, v644, mask636);
    asc_mem_bar(VST_VLD);
    for (int32_t i645 = 0; i645 < 1; i645 = (int32_t)((uint32_t)i645 + (uint32_t)1)) {
        vector_float v646;
        vector_float v647;
        asc_loadalign_deintlv(v646, v647, (__ubuf__ float*)(buf633 + 0));
        vector_float v648;
        vector_float v649;
        asc_loadalign_deintlv(v648, v649, (__ubuf__ float*)(buf634 + 0));
        vector_float v650;
        vector_float v651;
        asc_loadalign_deintlv(v650, v651, (__ubuf__ float*)(buf635 + 0));
        vector_float v652;
        asc_mul(v652, v646, v648, mask641);
        vector_float v653;
        asc_mul(v653, v647, v650, mask641);
        vector_float v654;
        asc_sub(v654, v652, v653, mask641);
        vector_float v655;
        asc_mul(v655, v647, v648, mask641);
        vector_float v656;
        asc_mul(v656, v646, v650, mask641);
        vector_float v657;
        asc_add(v657, v655, v656, mask641);
        vector_float v658;
        vector_float v659;
        asc_intlv(v658, v659, v654, v657);
        vector_bfloat16_t v660;
        asc_float2bfloat16_rn(v660, v658, mask636, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf632 + 448), *(vector_uint32_t*)&v660, mask636);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf7(__ubuf__ bfloat16_t* buf661, __ubuf__ bfloat16_t* buf662, __ubuf__ float* buf663, __ubuf__ float* buf664, float arg665, __ubuf__ float* buf666, __ubuf__ float* buf667, __ubuf__ bfloat16_t* buf668)
{
    vector_bool vmask;
    float c669 = 1.0f;
    float c670 = 0.0078125f;
    vector_bool mask671 = asc_create_mask_b32(PAT_ALL);
    vector_float v672;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v672, (__ubuf__ bfloat16_t*) (buf661 + 0));
    vector_float v673;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v673, (__ubuf__ bfloat16_t*) (buf662 + 0));
    vector_float v674;
    asc_bfloat162float(v674, *(vector_bfloat16_t*)&v672, mask671
);
    asc_storealign(buf663 + 0, v674, mask671);
    vector_float v675;
    asc_bfloat162float(v675, *(vector_bfloat16_t*)&v673, mask671
);
    asc_storealign(buf664 + 0, v675, mask671);
    vector_float v676;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v676, (__ubuf__ bfloat16_t*) (buf661 + 64));
    vector_float v677;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v677, (__ubuf__ bfloat16_t*) (buf662 + 64));
    vector_float v678;
    asc_bfloat162float(v678, *(vector_bfloat16_t*)&v676, mask671
);
    asc_storealign(buf663 + 64, v678, mask671);
    vector_float v679;
    asc_bfloat162float(v679, *(vector_bfloat16_t*)&v677, mask671
);
    asc_storealign(buf664 + 64, v679, mask671);
    asc_mem_bar(VST_VLD);
    for (int32_t i680 = 0; i680 < 1; i680 = (int32_t)((uint32_t)i680 + (uint32_t)1)) {
        vector_float v681;
        vector_float v682;
        asc_loadalign_deintlv(v681, v682, (__ubuf__ float*)(buf663 + 0));
        vector_float v683;
        vector_float v684;
        asc_loadalign_deintlv(v683, v684, (__ubuf__ float*)(buf664 + 0));
        vector_float v685;
        asc_mul(v685, v681, v681, mask671);
        vector_float v686;
        asc_mul(v686, v682, v682, mask671);
        vector_float v687;
        asc_add(v687, v685, v686, mask671);
        vector_float v688;
        asc_reduce_sum(v688, v687, mask671);
        vector_float v689;
        asc_duplicate(v689, v688, mask671);
        vector_float v690;
        asc_mul_scalar(v690, v689, c670, mask671);
        vector_float v691;
        asc_add_scalar(v691, v690, arg665, mask671);
        vector_float v692;
        asc_duplicate_scalar(v692, c669);
        vector_float v693;
        asc_sqrt(v693, v691, mask671);
        vector_float v694;
        asc_div(v694, v692, v693, mask671);
        vector_float v695;
        asc_mul(v695, v681, v694, mask671);
        vector_float v696;
        asc_mul(v696, v695, v683, mask671);
        vector_float v697;
        asc_mul(v697, v682, v694, mask671);
        vector_float v698;
        asc_mul(v698, v697, v684, mask671);
        vector_uint32_t &r699 = (vector_uint32_t &)v696;
        vector_uint32_t v700;
        asc_duplicate_scalar(v700, 1);
        vector_uint32_t v701;
        asc_shiftright_scalar(v701, r699, 16, mask671);
        vector_uint32_t v702;
        asc_and(v702, v701, v700, mask671);
        vector_uint32_t v703;
        asc_add_scalar(v703, v702, 32767, mask671);
        vector_uint32_t v704;
        asc_add(v704, r699, v703, mask671);
        vector_uint32_t v705;
        asc_duplicate_scalar(v705, -65536);
        vector_uint32_t v706;
        asc_and(v706, v704, v705, mask671);
        vector_float &r707 = (vector_float &)v706;
        vector_uint32_t &r708 = (vector_uint32_t &)v698;
        vector_uint32_t v709;
        asc_shiftright_scalar(v709, r708, 16, mask671);
        vector_uint32_t v710;
        asc_and(v710, v709, v700, mask671);
        vector_uint32_t v711;
        asc_add_scalar(v711, v710, 32767, mask671);
        vector_uint32_t v712;
        asc_add(v712, r708, v711, mask671);
        vector_uint32_t v713;
        asc_and(v713, v712, v705, mask671);
        vector_float &r714 = (vector_float &)v713;
        vector_float v715;
        vector_float v716;
        asc_loadalign_deintlv(v715, v716, (__ubuf__ float*)(buf666 + 0));
        vector_float v717;
        vector_float v718;
        asc_loadalign_deintlv(v717, v718, (__ubuf__ float*)(buf667 + 0));
        vector_float v719;
        asc_mul(v719, r707, v715, mask671);
        vector_float v720;
        asc_mul(v720, r714, v717, mask671);
        vector_float v721;
        asc_sub(v721, v719, v720, mask671);
        vector_float v722;
        asc_mul(v722, r714, v715, mask671);
        vector_float v723;
        asc_mul(v723, r707, v717, mask671);
        vector_float v724;
        asc_add(v724, v722, v723, mask671);
        vector_float v725;
        vector_float v726;
        asc_intlv(v725, v726, r707, r714);
        vector_float v727;
        vector_float v728;
        asc_intlv(v727, v728, v721, v724);
        vector_bfloat16_t v729;
        asc_float2bfloat16_rn(v729, v725, mask671, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf668 + 0), *(vector_uint32_t*)&v729, mask671);
        vector_bfloat16_t v730;
        asc_float2bfloat16_rn(v730, v728, mask671, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf668 + 64), *(vector_uint32_t*)&v730, mask671);
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf8(__ubuf__ bfloat16_t* buf731, __ubuf__ uint16_t* buf732, __ubuf__ uint8_t* buf733, __ubuf__ uint8_t* buf734)
{
    vector_bool vmask;
    vector_bool mask735 = asc_create_mask_b16(PAT_ALL);
    uint32_t rem737 = 4;
    vector_bool mask736 = asc_update_mask_b16(rem737);
    uint32_t rem739 = 64;
    vector_bool mask738 = asc_update_mask_b16(rem739);
    vector_bfloat16_t v740;
    vector_bfloat16_t v741;
    asc_loadalign_deintlv(v740, v741, (__ubuf__ bfloat16_t*)(buf731 + 0));
    vector_uint16_t v742;
    asc_duplicate_scalar(v742, 32767);
    vector_uint16_t &r743 = (vector_uint16_t &)v740;
    vector_uint16_t v744;
    asc_and(v744, r743, v742, mask735);
    vector_uint16_t &r745 = (vector_uint16_t &)v741;
    vector_uint16_t v746;
    asc_and(v746, r745, v742, mask735);
    vector_uint16_t v747;
    asc_max(v747, v744, v746, mask735);
    vector_uint16_t v748;
    asc_reduce_max_datablock(v748, v747, mask735);
    vector_uint16_t v749;
    asc_shiftright_scalar(v749, v748, 7, mask735);
    vector_uint16_t v750;
    asc_duplicate_scalar(v750, 127);
    vector_uint16_t v751;
    asc_and(v751, v748, v750, mask735);
    vector_uint16_t v752;
    asc_add_scalar(v752, v749, 1, mask735);
    vector_bool m753;
    asc_gt_scalar(m753, v751, 64, mask735);
    vector_uint16_t v754;
    asc_select(v754, v752, v749, m753);
    vector_uint16_t v755;
    asc_max_scalar(v755, v754, 3, mask735);
    vector_uint16_t v756;
    asc_duplicate_scalar(v756, 2);
    vector_uint16_t v757;
    asc_sub(v757, v755, v756, mask735);
    vector_uint16_t v758;
    asc_duplicate_scalar(v758, 254);
    vector_uint16_t v759;
    asc_sub(v759, v758, v757, mask735);
    vector_uint16_t v760;
    asc_shiftleft_scalar(v760, v759, 7, mask735);
    asc_storealign(buf732 + 0, v760, mask736);
    asc_storealign_pack((__ubuf__ uint16_t*)(buf733 + 0), *(vector_uint16_t*)&v757, mask736);
    asc_mem_bar(VST_VLD);
    for (int32_t i761 = 0; i761 < 1; i761 = (int32_t)((uint32_t)i761 + (uint32_t)1)) {
        vector_uint16_t v762;
        vlds(v762, (__ubuf__ uint16_t*)(buf732 + 0), 0, E2B_B16);
        vector_bfloat16_t &r763 = (vector_bfloat16_t &)v762;
        vector_bfloat16_t v764;
        asc_mul(v764, v740, r763, mask735);
        vector_uint16_t &r765 = (vector_uint16_t &)v764;
        vector_uint16_t v766;
        asc_and(v766, r765, v742, mask735);
        vector_uint16_t v767;
        asc_duplicate_scalar(v767, 0);
        vector_uint16_t v768;
        asc_duplicate_scalar(v768, 1);
        vector_uint16_t v769;
        asc_add(v769, v767, v768, mask735);
        vector_bool m770;
        asc_gt_scalar(m770, v766, 16000, mask735);
        vector_uint16_t v771;
        asc_select(v771, v769, v767, m770);
        vector_uint16_t v772;
        asc_add(v772, v771, v768, mask735);
        vector_bool m773;
        asc_gt_scalar(m773, v766, 16192, mask735);
        vector_uint16_t v774;
        asc_select(v774, v772, v771, m773);
        vector_uint16_t v775;
        asc_add(v775, v774, v768, mask735);
        vector_bool m776;
        asc_gt_scalar(m776, v766, 16288, mask735);
        vector_uint16_t v777;
        asc_select(v777, v775, v774, m776);
        vector_uint16_t v778;
        asc_add(v778, v777, v768, mask735);
        vector_bool m779;
        asc_gt_scalar(m779, v766, 16352, mask735);
        vector_uint16_t v780;
        asc_select(v780, v778, v777, m779);
        vector_uint16_t v781;
        asc_add(v781, v780, v768, mask735);
        vector_bool m782;
        asc_gt_scalar(m782, v766, 16416, mask735);
        vector_uint16_t v783;
        asc_select(v783, v781, v780, m782);
        vector_uint16_t v784;
        asc_add(v784, v783, v768, mask735);
        vector_bool m785;
        asc_gt_scalar(m785, v766, 16480, mask735);
        vector_uint16_t v786;
        asc_select(v786, v784, v783, m785);
        vector_uint16_t v787;
        asc_add(v787, v786, v768, mask735);
        vector_bool m788;
        asc_gt_scalar(m788, v766, 16544, mask735);
        vector_uint16_t v789;
        asc_select(v789, v787, v786, m788);
        vector_uint16_t v790;
        asc_shiftright_scalar(v790, r765, 15, mask735);
        vector_uint16_t v791;
        asc_shiftleft_scalar(v791, v790, 3, mask735);
        vector_bool m792;
        asc_gt(m792, v766, v767, mask735);
        vector_uint16_t v793;
        asc_select(v793, v791, v767, m792);
        vector_uint16_t v794;
        asc_or(v794, v789, v793, mask735);
        vector_bfloat16_t v795;
        asc_mul(v795, v741, r763, mask735);
        vector_uint16_t &r796 = (vector_uint16_t &)v795;
        vector_uint16_t v797;
        asc_and(v797, r796, v742, mask735);
        vector_bool m798;
        asc_gt_scalar(m798, v797, 16000, mask735);
        vector_uint16_t v799;
        asc_select(v799, v769, v767, m798);
        vector_uint16_t v800;
        asc_add(v800, v799, v768, mask735);
        vector_bool m801;
        asc_gt_scalar(m801, v797, 16192, mask735);
        vector_uint16_t v802;
        asc_select(v802, v800, v799, m801);
        vector_uint16_t v803;
        asc_add(v803, v802, v768, mask735);
        vector_bool m804;
        asc_gt_scalar(m804, v797, 16288, mask735);
        vector_uint16_t v805;
        asc_select(v805, v803, v802, m804);
        vector_uint16_t v806;
        asc_add(v806, v805, v768, mask735);
        vector_bool m807;
        asc_gt_scalar(m807, v797, 16352, mask735);
        vector_uint16_t v808;
        asc_select(v808, v806, v805, m807);
        vector_uint16_t v809;
        asc_add(v809, v808, v768, mask735);
        vector_bool m810;
        asc_gt_scalar(m810, v797, 16416, mask735);
        vector_uint16_t v811;
        asc_select(v811, v809, v808, m810);
        vector_uint16_t v812;
        asc_add(v812, v811, v768, mask735);
        vector_bool m813;
        asc_gt_scalar(m813, v797, 16480, mask735);
        vector_uint16_t v814;
        asc_select(v814, v812, v811, m813);
        vector_uint16_t v815;
        asc_add(v815, v814, v768, mask735);
        vector_bool m816;
        asc_gt_scalar(m816, v797, 16544, mask735);
        vector_uint16_t v817;
        asc_select(v817, v815, v814, m816);
        vector_uint16_t v818;
        asc_shiftright_scalar(v818, r796, 15, mask735);
        vector_uint16_t v819;
        asc_shiftleft_scalar(v819, v818, 3, mask735);
        vector_bool m820;
        asc_gt(m820, v797, v767, mask735);
        vector_uint16_t v821;
        asc_select(v821, v819, v767, m820);
        vector_uint16_t v822;
        asc_or(v822, v817, v821, mask735);
        vector_uint16_t v823;
        asc_shiftleft_scalar(v823, v822, 4, mask735);
        vector_uint16_t v824;
        asc_or(v824, v794, v823, mask735);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf734 + 0), *(vector_uint16_t*)&v824, mask738);
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf9(__ubuf__ float* buf825, __ubuf__ bfloat16_t* buf826)
{
    vector_bool vmask;
    for (int32_t i827 = 0; i827 < 1; i827 = (int32_t)((uint32_t)i827 + (uint32_t)1)) {
        uint32_t rem829 = 32;
        vector_bool mask828 = asc_update_mask_b32(rem829);
        vector_float v830;
        asc_loadalign(v830, buf825 + 0);
        vector_bfloat16_t v831;
        asc_float2bfloat16_rn(v831, v830, mask828, ASC_POSITION_EVEN);
        vector_uint32_t &r832 = (vector_uint32_t &)v831;
        vector_uint16_t v833;
        asc_pack_to_low(*(vector_uint16_t*)&v833, *(vector_uint32_t*)&r832);
        vector_bfloat16_t &r834 = (vector_bfloat16_t &)v833;
        uint32_t rem836 = 32;
        vector_bool mask835 = asc_update_mask_b16(rem836);
        asc_storealign(buf826 + 0, r834, mask835);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf10(__ubuf__ bfloat16_t* buf837, __ubuf__ bfloat16_t* buf838, int64_t arg839, bool arg840, __ubuf__ uint16_t* buf841, __ubuf__ uint16_t* buf842)
{
    vector_bool vmask;
    bfloat16_t c843 = __builtin_bit_cast(bfloat16_t, (uint16_t)0);
    vector_bool mask844 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t v845;
    asc_duplicate_scalar(v845, c843, mask844);
    vector_bfloat16_t iter846 = v845;
    #pragma unroll 4
    for (int32_t i847 = 0; i847 < 32; i847 = (int32_t)((uint32_t)i847 + (uint32_t)1)) {
        int32_t t848 = i847 * 128;
        int32_t t849 = t848;
        vector_bfloat16_t v850;
        asc_loadalign(v850, buf837 + t849);
        vector_bfloat16_t v851;
        asc_max_scalar(v851, v850, c843, mask844);
        int32_t t852 = i847;
        vector_bfloat16_t v853;
asc_loadalign_brc(v853, buf838 + t852);
        ca_prim::ca_madd_bfloat16(v851, v853, iter846, mask844);
        iter846 = v851;
    }
    vector_bfloat16_t v854;
    asc_add(v854, iter846, v845, mask844);
    vector_uint16_t &r855 = (vector_uint16_t &)v854;
    vector_uint16_t v856;
    asc_duplicate_scalar(v856, -32768, mask844);
    vector_uint16_t v857;
    asc_xor(v857, r855, v856, mask844);
    vector_uint16_t v858;
    asc_duplicate_scalar(v858, -1, mask844);
    vector_uint16_t v859;
    asc_xor(v859, r855, v858, mask844);
    vector_bool m860;
    asc_lt(m860, r855, v856, mask844);
    vector_uint16_t v861;
    asc_select(v861, v857, v859, m860);
    vector_uint16_t ifr862;
    if (arg840) {
        vector_uint16_t v863;
        asc_duplicate_scalar(v863, 0, mask844);
        ifr862 = v863;
    } else {
        bool cmp864 = arg839 < 128;
        vector_uint16_t ifr865;
        if (cmp864) {
            vector_uint16_t v866;
            asc_duplicate_scalar(v866, 0, mask844);
            vector_uint16_t v867;
            asc_arange(*(vector_int16_t*)&v867, static_cast<int16_t>(0));
            int16_t t868 = (int16_t)arg839;
            vector_bool m869;
            asc_lt_scalar(m869, v867, t868, mask844);
            vector_uint16_t v870;
            asc_select(v870, v861, v866, m869);
            ifr865 = v870;
        } else {
            ifr865 = v861;
        }
        ifr862 = ifr865;
    }
    for (int32_t i871 = 0; i871 < 1; i871 = (int32_t)((uint32_t)i871 + (uint32_t)1)) {
        asc_storealign(buf841 + 0, ifr862, mask844);
        vector_uint16_t v872;
        vector_uint16_t v873;
        asc_deintlv(v872, v873, ifr862, ifr862);
        vector_uint16_t v874;
        asc_max(v874, v872, v873, mask844);
        vector_uint16_t v875;
        vector_uint16_t v876;
        asc_deintlv(v875, v876, v874, v874);
        vector_uint16_t v877;
        asc_max(v877, v875, v876, mask844);
        vector_uint16_t v878;
        vector_uint16_t v879;
        asc_deintlv(v878, v879, v877, v877);
        vector_uint16_t v880;
        asc_max(v880, v878, v879, mask844);
        asc_storealign(buf842 + 0, v880, mask844);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf11(int32_t arg881, __ubuf__ int32_t* buf882, __ubuf__ int32_t* buf883)
{
    vector_bool vmask;
    for (int32_t i884 = 0; i884 < 1; i884 = (int32_t)((uint32_t)i884 + (uint32_t)1)) {
        vector_bool mask885 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v886;
        asc_arange(v886, 0);
        vector_int32_t v887;
        asc_duplicate_scalar(v887, -1, mask885);
        vector_bool m888;
        asc_lt_scalar(m888, v886, arg881, mask885);
        vector_int32_t v889;
        asc_select(v889, v886, v887, m888);
        asc_storealign(buf882 + 0, v889, mask885);
        vector_int32_t v890;
        asc_arange(v890, 64);
        vector_bool m891;
        asc_lt_scalar(m891, v890, arg881, mask885);
        vector_int32_t v892;
        asc_select(v892, v890, v887, m891);
        asc_storealign(buf882 + 64, v892, mask885);
        vector_int32_t v893;
        asc_arange(v893, 128);
        vector_bool m894;
        asc_lt_scalar(m894, v893, arg881, mask885);
        vector_int32_t v895;
        asc_select(v895, v893, v887, m894);
        asc_storealign(buf882 + 128, v895, mask885);
        vector_int32_t v896;
        asc_arange(v896, 192);
        vector_bool m897;
        asc_lt_scalar(m897, v896, arg881, mask885);
        vector_int32_t v898;
        asc_select(v898, v896, v887, m897);
        asc_storealign(buf882 + 192, v898, mask885);
        vector_int32_t v899;
        asc_arange(v899, 256);
        vector_bool m900;
        asc_lt_scalar(m900, v899, arg881, mask885);
        vector_int32_t v901;
        asc_select(v901, v899, v887, m900);
        asc_storealign(buf882 + 256, v901, mask885);
        vector_int32_t v902;
        asc_arange(v902, 320);
        vector_bool m903;
        asc_lt_scalar(m903, v902, arg881, mask885);
        vector_int32_t v904;
        asc_select(v904, v902, v887, m903);
        asc_storealign(buf882 + 320, v904, mask885);
        vector_int32_t v905;
        asc_arange(v905, 384);
        vector_bool m906;
        asc_lt_scalar(m906, v905, arg881, mask885);
        vector_int32_t v907;
        asc_select(v907, v905, v887, m906);
        asc_storealign(buf882 + 384, v907, mask885);
        vector_int32_t v908;
        asc_arange(v908, 448);
        vector_bool m909;
        asc_lt_scalar(m909, v908, arg881, mask885);
        vector_int32_t v910;
        asc_select(v910, v908, v887, m909);
        asc_storealign(buf882 + 448, v910, mask885);
        vector_int32_t v911;
        asc_duplicate_scalar(v911, arg881, mask885);
        asc_storealign_1st(buf883 + 0, v911);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf12(int32_t arg912, __ubuf__ int32_t* buf913, __ubuf__ int32_t* buf914)
{
    vector_bool vmask;
    for (int32_t i915 = 0; i915 < 1; i915 = (int32_t)((uint32_t)i915 + (uint32_t)1)) {
        vector_bool mask916 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v917;
        asc_arange(v917, 0);
        vector_int32_t v918;
        asc_duplicate_scalar(v918, -1, mask916);
        vector_bool m919;
        asc_lt_scalar(m919, v917, arg912, mask916);
        vector_int32_t v920;
        asc_select(v920, v917, v918, m919);
        asc_storealign(buf913 + 0, v920, mask916);
        vector_int32_t v921;
        asc_arange(v921, 64);
        vector_bool m922;
        asc_lt_scalar(m922, v921, arg912, mask916);
        vector_int32_t v923;
        asc_select(v923, v921, v918, m922);
        asc_storealign(buf913 + 64, v923, mask916);
        vector_int32_t v924;
        asc_arange(v924, 128);
        vector_bool m925;
        asc_lt_scalar(m925, v924, arg912, mask916);
        vector_int32_t v926;
        asc_select(v926, v924, v918, m925);
        asc_storealign(buf913 + 128, v926, mask916);
        vector_int32_t v927;
        asc_arange(v927, 192);
        vector_bool m928;
        asc_lt_scalar(m928, v927, arg912, mask916);
        vector_int32_t v929;
        asc_select(v929, v927, v918, m928);
        asc_storealign(buf913 + 192, v929, mask916);
        vector_int32_t v930;
        asc_arange(v930, 256);
        vector_bool m931;
        asc_lt_scalar(m931, v930, arg912, mask916);
        vector_int32_t v932;
        asc_select(v932, v930, v918, m931);
        asc_storealign(buf913 + 256, v932, mask916);
        vector_int32_t v933;
        asc_arange(v933, 320);
        vector_bool m934;
        asc_lt_scalar(m934, v933, arg912, mask916);
        vector_int32_t v935;
        asc_select(v935, v933, v918, m934);
        asc_storealign(buf913 + 320, v935, mask916);
        vector_int32_t v936;
        asc_arange(v936, 384);
        vector_bool m937;
        asc_lt_scalar(m937, v936, arg912, mask916);
        vector_int32_t v938;
        asc_select(v938, v936, v918, m937);
        asc_storealign(buf913 + 384, v938, mask916);
        vector_int32_t v939;
        asc_arange(v939, 448);
        vector_bool m940;
        asc_lt_scalar(m940, v939, arg912, mask916);
        vector_int32_t v941;
        asc_select(v941, v939, v918, m940);
        asc_storealign(buf913 + 448, v941, mask916);
        vector_int32_t v942;
        asc_arange(v942, 512);
        vector_bool m943;
        asc_lt_scalar(m943, v942, arg912, mask916);
        vector_int32_t v944;
        asc_select(v944, v942, v918, m943);
        asc_storealign(buf913 + 512, v944, mask916);
        vector_int32_t v945;
        asc_arange(v945, 576);
        vector_bool m946;
        asc_lt_scalar(m946, v945, arg912, mask916);
        vector_int32_t v947;
        asc_select(v947, v945, v918, m946);
        asc_storealign(buf913 + 576, v947, mask916);
        vector_int32_t v948;
        asc_arange(v948, 640);
        vector_bool m949;
        asc_lt_scalar(m949, v948, arg912, mask916);
        vector_int32_t v950;
        asc_select(v950, v948, v918, m949);
        asc_storealign(buf913 + 640, v950, mask916);
        vector_int32_t v951;
        asc_arange(v951, 704);
        vector_bool m952;
        asc_lt_scalar(m952, v951, arg912, mask916);
        vector_int32_t v953;
        asc_select(v953, v951, v918, m952);
        asc_storealign(buf913 + 704, v953, mask916);
        vector_int32_t v954;
        asc_arange(v954, 768);
        vector_bool m955;
        asc_lt_scalar(m955, v954, arg912, mask916);
        vector_int32_t v956;
        asc_select(v956, v954, v918, m955);
        asc_storealign(buf913 + 768, v956, mask916);
        vector_int32_t v957;
        asc_arange(v957, 832);
        vector_bool m958;
        asc_lt_scalar(m958, v957, arg912, mask916);
        vector_int32_t v959;
        asc_select(v959, v957, v918, m958);
        asc_storealign(buf913 + 832, v959, mask916);
        vector_int32_t v960;
        asc_arange(v960, 896);
        vector_bool m961;
        asc_lt_scalar(m961, v960, arg912, mask916);
        vector_int32_t v962;
        asc_select(v962, v960, v918, m961);
        asc_storealign(buf913 + 896, v962, mask916);
        vector_int32_t v963;
        asc_arange(v963, 960);
        vector_bool m964;
        asc_lt_scalar(m964, v963, arg912, mask916);
        vector_int32_t v965;
        asc_select(v965, v963, v918, m964);
        asc_storealign(buf913 + 960, v965, mask916);
        vector_int32_t v966;
        asc_arange(v966, 1024);
        vector_bool m967;
        asc_lt_scalar(m967, v966, arg912, mask916);
        vector_int32_t v968;
        asc_select(v968, v966, v918, m967);
        asc_storealign(buf913 + 1024, v968, mask916);
        vector_int32_t v969;
        asc_arange(v969, 1088);
        vector_bool m970;
        asc_lt_scalar(m970, v969, arg912, mask916);
        vector_int32_t v971;
        asc_select(v971, v969, v918, m970);
        asc_storealign(buf913 + 1088, v971, mask916);
        vector_int32_t v972;
        asc_arange(v972, 1152);
        vector_bool m973;
        asc_lt_scalar(m973, v972, arg912, mask916);
        vector_int32_t v974;
        asc_select(v974, v972, v918, m973);
        asc_storealign(buf913 + 1152, v974, mask916);
        vector_int32_t v975;
        asc_arange(v975, 1216);
        vector_bool m976;
        asc_lt_scalar(m976, v975, arg912, mask916);
        vector_int32_t v977;
        asc_select(v977, v975, v918, m976);
        asc_storealign(buf913 + 1216, v977, mask916);
        vector_int32_t v978;
        asc_arange(v978, 1280);
        vector_bool m979;
        asc_lt_scalar(m979, v978, arg912, mask916);
        vector_int32_t v980;
        asc_select(v980, v978, v918, m979);
        asc_storealign(buf913 + 1280, v980, mask916);
        vector_int32_t v981;
        asc_arange(v981, 1344);
        vector_bool m982;
        asc_lt_scalar(m982, v981, arg912, mask916);
        vector_int32_t v983;
        asc_select(v983, v981, v918, m982);
        asc_storealign(buf913 + 1344, v983, mask916);
        vector_int32_t v984;
        asc_arange(v984, 1408);
        vector_bool m985;
        asc_lt_scalar(m985, v984, arg912, mask916);
        vector_int32_t v986;
        asc_select(v986, v984, v918, m985);
        asc_storealign(buf913 + 1408, v986, mask916);
        vector_int32_t v987;
        asc_arange(v987, 1472);
        vector_bool m988;
        asc_lt_scalar(m988, v987, arg912, mask916);
        vector_int32_t v989;
        asc_select(v989, v987, v918, m988);
        asc_storealign(buf913 + 1472, v989, mask916);
        vector_int32_t v990;
        asc_arange(v990, 1536);
        vector_bool m991;
        asc_lt_scalar(m991, v990, arg912, mask916);
        vector_int32_t v992;
        asc_select(v992, v990, v918, m991);
        asc_storealign(buf913 + 1536, v992, mask916);
        vector_int32_t v993;
        asc_arange(v993, 1600);
        vector_bool m994;
        asc_lt_scalar(m994, v993, arg912, mask916);
        vector_int32_t v995;
        asc_select(v995, v993, v918, m994);
        asc_storealign(buf913 + 1600, v995, mask916);
        vector_int32_t v996;
        asc_arange(v996, 1664);
        vector_bool m997;
        asc_lt_scalar(m997, v996, arg912, mask916);
        vector_int32_t v998;
        asc_select(v998, v996, v918, m997);
        asc_storealign(buf913 + 1664, v998, mask916);
        vector_int32_t v999;
        asc_arange(v999, 1728);
        vector_bool m1000;
        asc_lt_scalar(m1000, v999, arg912, mask916);
        vector_int32_t v1001;
        asc_select(v1001, v999, v918, m1000);
        asc_storealign(buf913 + 1728, v1001, mask916);
        vector_int32_t v1002;
        asc_arange(v1002, 1792);
        vector_bool m1003;
        asc_lt_scalar(m1003, v1002, arg912, mask916);
        vector_int32_t v1004;
        asc_select(v1004, v1002, v918, m1003);
        asc_storealign(buf913 + 1792, v1004, mask916);
        vector_int32_t v1005;
        asc_arange(v1005, 1856);
        vector_bool m1006;
        asc_lt_scalar(m1006, v1005, arg912, mask916);
        vector_int32_t v1007;
        asc_select(v1007, v1005, v918, m1006);
        asc_storealign(buf913 + 1856, v1007, mask916);
        vector_int32_t v1008;
        asc_arange(v1008, 1920);
        vector_bool m1009;
        asc_lt_scalar(m1009, v1008, arg912, mask916);
        vector_int32_t v1010;
        asc_select(v1010, v1008, v918, m1009);
        asc_storealign(buf913 + 1920, v1010, mask916);
        vector_int32_t v1011;
        asc_arange(v1011, 1984);
        vector_bool m1012;
        asc_lt_scalar(m1012, v1011, arg912, mask916);
        vector_int32_t v1013;
        asc_select(v1013, v1011, v918, m1012);
        asc_storealign(buf913 + 1984, v1013, mask916);
        vector_int32_t v1014;
        asc_duplicate_scalar(v1014, arg912, mask916);
        asc_storealign_1st(buf914 + 0, v1014);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf13(int32_t arg1015, __ubuf__ int32_t* buf1016, __ubuf__ int32_t* buf1017)
{
    vector_bool vmask;
    for (int32_t i1018 = 0; i1018 < 1; i1018 = (int32_t)((uint32_t)i1018 + (uint32_t)1)) {
        vector_bool mask1019 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v1020;
        asc_arange(v1020, 0);
        vector_int32_t v1021;
        asc_duplicate_scalar(v1021, -1, mask1019);
        vector_bool m1022;
        asc_lt_scalar(m1022, v1020, arg1015, mask1019);
        vector_int32_t v1023;
        asc_select(v1023, v1020, v1021, m1022);
        asc_storealign(buf1016 + 0, v1023, mask1019);
        vector_int32_t v1024;
        asc_arange(v1024, 64);
        vector_bool m1025;
        asc_lt_scalar(m1025, v1024, arg1015, mask1019);
        vector_int32_t v1026;
        asc_select(v1026, v1024, v1021, m1025);
        asc_storealign(buf1016 + 64, v1026, mask1019);
        vector_int32_t v1027;
        asc_arange(v1027, 128);
        vector_bool m1028;
        asc_lt_scalar(m1028, v1027, arg1015, mask1019);
        vector_int32_t v1029;
        asc_select(v1029, v1027, v1021, m1028);
        asc_storealign(buf1016 + 128, v1029, mask1019);
        vector_int32_t v1030;
        asc_arange(v1030, 192);
        vector_bool m1031;
        asc_lt_scalar(m1031, v1030, arg1015, mask1019);
        vector_int32_t v1032;
        asc_select(v1032, v1030, v1021, m1031);
        asc_storealign(buf1016 + 192, v1032, mask1019);
        vector_int32_t v1033;
        asc_arange(v1033, 256);
        vector_bool m1034;
        asc_lt_scalar(m1034, v1033, arg1015, mask1019);
        vector_int32_t v1035;
        asc_select(v1035, v1033, v1021, m1034);
        asc_storealign(buf1016 + 256, v1035, mask1019);
        vector_int32_t v1036;
        asc_arange(v1036, 320);
        vector_bool m1037;
        asc_lt_scalar(m1037, v1036, arg1015, mask1019);
        vector_int32_t v1038;
        asc_select(v1038, v1036, v1021, m1037);
        asc_storealign(buf1016 + 320, v1038, mask1019);
        vector_int32_t v1039;
        asc_arange(v1039, 384);
        vector_bool m1040;
        asc_lt_scalar(m1040, v1039, arg1015, mask1019);
        vector_int32_t v1041;
        asc_select(v1041, v1039, v1021, m1040);
        asc_storealign(buf1016 + 384, v1041, mask1019);
        vector_int32_t v1042;
        asc_arange(v1042, 448);
        vector_bool m1043;
        asc_lt_scalar(m1043, v1042, arg1015, mask1019);
        vector_int32_t v1044;
        asc_select(v1044, v1042, v1021, m1043);
        asc_storealign(buf1016 + 448, v1044, mask1019);
        vector_int32_t v1045;
        asc_duplicate_scalar(v1045, arg1015, mask1019);
        asc_storealign_1st(buf1017 + 0, v1045);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf14(__ubuf__ uint16_t* buf1046, int32_t arg1047)
{
    vector_bool vmask;
    for (int32_t i1048 = 0; i1048 < 1; i1048 = (int32_t)((uint32_t)i1048 + (uint32_t)1)) {
        vector_bool mask1049 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t v1050;
        asc_duplicate_scalar(v1050, 0, mask1049);
        asc_storealign(buf1046 + arg1047, v1050, mask1049);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf15(__ubuf__ uint16_t* buf1051, int32_t arg1052, int16_t arg1053, __ubuf__ uint16_t* buf1054, int32_t arg1055)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1054;
    vector_bool mask1056 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1057 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1058;
    asc_duplicate_scalar(v1058, 0, mask1056);
    vector_uint16_t v1059;
    asc_duplicate_scalar(v1059, -1, mask1056);
    vector_uint16_t iter1060 = v1058;
    vector_uint16_t iter1061 = v1058;
    for (int32_t i1062 = 0; i1062 < arg1052; i1062 = (int32_t)((uint32_t)i1062 + (uint32_t)1)) {
        int32_t t1063 = (int32_t)((uint32_t)i1062 * (uint32_t)256);
        int32_t t1064 = t1063;
        vector_uint16_t v1065;
        asc_loadalign(v1065, buf1051 + t1064);
        int32_t t1066 = (int32_t)((uint32_t)t1063 + (uint32_t)128);
        int32_t t1067 = t1066;
        vector_uint16_t v1068;
        asc_loadalign(v1068, buf1051 + t1067);
        vector_uint8_t &r1069 = (vector_uint8_t &)v1065;
        vector_uint8_t &r1070 = (vector_uint8_t &)v1068;
        vector_uint8_t v1071;
        vector_uint8_t v1072;
        asc_deintlv(v1071, v1072, r1069, r1070);
        vector_uint16_t v1073 = iter1060;
        asc_cumulative_histogram_bin0(v1073, v1072, mask1057);
        vector_uint16_t v1074 = iter1061;
        asc_cumulative_histogram_bin1(v1074, v1072, mask1057);
        iter1060 = v1073;
        iter1061 = v1074;
    }
    vector_uint16_t v1075;
    asc_duplicate_scalar(v1075, arg1053, mask1056);
    vector_uint16_t v1076;
    asc_arange(*(vector_int16_t*)&v1076, static_cast<int16_t>(0));
    vector_bool m1077;
    asc_ge(m1077, iter1060, v1075, mask1056);
    vector_uint16_t v1078;
    asc_select(v1078, v1076, v1059, m1077);
    vector_uint16_t v1079;
    asc_arange(*(vector_int16_t*)&v1079, static_cast<int16_t>(128));
    vector_bool m1080;
    asc_ge(m1080, iter1061, v1075, mask1056);
    vector_uint16_t v1081;
    asc_select(v1081, v1079, v1059, m1080);
    vector_uint16_t v1082;
    asc_min(v1082, v1078, v1081, mask1056);
    vector_uint16_t v1083;
    asc_reduce_min(v1083, v1082, mask1056);
    vector_uint16_t v1084;
    asc_duplicate(v1084, v1083, mask1056);
    vector_uint16_t iter1085 = v1058;
    vector_uint16_t iter1086 = v1058;
    for (int32_t i1087 = 0; i1087 < arg1052; i1087 = (int32_t)((uint32_t)i1087 + (uint32_t)1)) {
        int32_t t1088 = (int32_t)((uint32_t)i1087 * (uint32_t)256);
        int32_t t1089 = t1088;
        vector_uint16_t v1090;
        asc_loadalign(v1090, buf1051 + t1089);
        int32_t t1091 = (int32_t)((uint32_t)t1088 + (uint32_t)128);
        int32_t t1092 = t1091;
        vector_uint16_t v1093;
        asc_loadalign(v1093, buf1051 + t1092);
        vector_uint16_t v1094;
        asc_shiftright_scalar(v1094, v1090, 8, mask1056);
        vector_uint16_t v1095;
        asc_shiftright_scalar(v1095, v1093, 8, mask1056);
        vector_bool m1096;
        asc_lt(m1096, v1094, v1084, mask1056);
        vector_uint16_t v1097;
        asc_select(v1097, v1058, v1090, m1096);
        vector_bool m1098;
        asc_lt(m1098, v1095, v1084, mask1056);
        vector_uint16_t v1099;
        asc_select(v1099, v1058, v1093, m1098);
        vector_bool m1100;
        asc_gt(m1100, v1094, v1084, mask1056);
        vector_uint16_t v1101;
        asc_select(v1101, v1059, v1097, m1100);
        vector_bool m1102;
        asc_gt(m1102, v1095, v1084, mask1056);
        vector_uint16_t v1103;
        asc_select(v1103, v1059, v1099, m1102);
        vector_uint8_t &r1104 = (vector_uint8_t &)v1101;
        vector_uint8_t &r1105 = (vector_uint8_t &)v1103;
        vector_uint8_t v1106;
        vector_uint8_t v1107;
        asc_deintlv(v1106, v1107, r1104, r1105);
        vector_uint16_t v1108 = iter1085;
        asc_cumulative_histogram_bin0(v1108, v1106, mask1057);
        vector_uint16_t v1109 = iter1086;
        asc_cumulative_histogram_bin1(v1109, v1106, mask1057);
        iter1085 = v1108;
        iter1086 = v1109;
    }
    vector_bool m1110;
    asc_ge(m1110, iter1085, v1075, mask1056);
    vector_uint16_t v1111;
    asc_select(v1111, v1076, v1059, m1110);
    vector_bool m1112;
    asc_ge(m1112, iter1086, v1075, mask1056);
    vector_uint16_t v1113;
    asc_select(v1113, v1079, v1059, m1112);
    vector_uint16_t v1114;
    asc_min(v1114, v1111, v1113, mask1056);
    vector_uint16_t v1115;
    asc_reduce_min(v1115, v1114, mask1056);
    vector_uint16_t v1116;
    asc_duplicate(v1116, v1115, mask1056);
    vector_uint16_t v1117;
    asc_shiftleft_scalar(v1117, v1084, 8, mask1056);
    vector_uint16_t v1118;
    asc_add(v1118, v1117, v1116, mask1056);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1119 = 0; i1119 < arg1055; i1119 = (int32_t)((uint32_t)i1119 + (uint32_t)1)) {
        int32_t t1120 = (int32_t)((uint32_t)i1119 * (uint32_t)128);
        int16_t t1121 = (int16_t)t1120;
        vector_uint16_t v1122;
        asc_arange(*(vector_int16_t*)&v1122, static_cast<int16_t>(t1121));
        int32_t t1123 = t1120;
        vector_uint16_t v1124;
        asc_loadalign(v1124, buf1051 + t1123);
        vector_bool m1125;
        asc_gt(m1125, v1124, v1118, mask1056);
        vector_uint16_t squeezed1126;
        ca_prim::ca_squeeze_store(buf1054 + 0, squeezed1126, _sua_buf1054, v1122, m1125);
    }
    for (int32_t i1127 = 0; i1127 < arg1055; i1127 = (int32_t)((uint32_t)i1127 + (uint32_t)1)) {
        int32_t t1128 = (int32_t)((uint32_t)i1127 * (uint32_t)128);
        int16_t t1129 = (int16_t)t1128;
        vector_uint16_t v1130;
        asc_arange(*(vector_int16_t*)&v1130, static_cast<int16_t>(t1129));
        int32_t t1131 = t1128;
        vector_uint16_t v1132;
        asc_loadalign(v1132, buf1051 + t1131);
        vector_bool m1133;
        asc_eq(m1133, v1132, v1118, mask1056);
        vector_uint16_t squeezed1134;
        ca_prim::ca_squeeze_store(buf1054 + 0, squeezed1134, _sua_buf1054, v1130, m1133);
    }
    for (int32_t i1135 = 0; i1135 < 1; i1135 = (int32_t)((uint32_t)i1135 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1054 + 0, _sua_buf1054);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf16(__ubuf__ uint16_t* buf1136, int32_t arg1137, __ubuf__ uint16_t* buf1138, __ubuf__ uint16_t* buf1139)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1139;
    vector_bool mask1140 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1141;
    asc_duplicate_scalar(v1141, 0, mask1140);
    vector_uint16_t v1142;
    asc_duplicate_scalar(v1142, 1, mask1140);
    for (int32_t i1143 = 0; i1143 < arg1137; i1143 = (int32_t)((uint32_t)i1143 + (uint32_t)1)) {
        int32_t t1144 = (int32_t)((uint32_t)i1143 * (uint32_t)128);
        int32_t t1145 = t1144;
        asc_storealign(buf1136 + t1145, v1141, mask1140);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1146 = 0; i1146 < 1; i1146 = (int32_t)((uint32_t)i1146 + (uint32_t)1)) {
        vector_uint16_t v1147;
        asc_loadalign(v1147, buf1138 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1136 + 0), v1142, v1147, mask1140);
        vector_uint16_t v1148;
        asc_loadalign(v1148, buf1138 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1136 + 0), v1142, v1148, mask1140);
        vector_uint16_t v1149;
        asc_loadalign(v1149, buf1138 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1136 + 0), v1142, v1149, mask1140);
        vector_uint16_t v1150;
        asc_loadalign(v1150, buf1138 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1136 + 0), v1142, v1150, mask1140);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1151 = 0; i1151 < 1; i1151 = (int32_t)((uint32_t)i1151 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1152 = 0; i1152 < arg1137; i1152 = (int32_t)((uint32_t)i1152 + (uint32_t)1)) {
        int32_t t1153 = (int32_t)((uint32_t)i1152 * (uint32_t)128);
        int32_t t1154 = t1153;
        vector_uint16_t v1155;
        asc_loadalign(v1155, buf1136 + t1154);
        int16_t t1156 = (int16_t)t1153;
        vector_uint16_t v1157;
        asc_arange(*(vector_int16_t*)&v1157, static_cast<int16_t>(t1156));
        vector_bool m1158;
        asc_eq_scalar(m1158, v1155, 1, mask1140);
        vector_uint16_t squeezed1159;
        ca_prim::ca_squeeze_store(buf1139 + 0, squeezed1159, _sua_buf1139, v1157, m1158);
    }
    for (int32_t i1160 = 0; i1160 < 1; i1160 = (int32_t)((uint32_t)i1160 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1139 + 0, _sua_buf1139);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf17(__ubuf__ uint16_t* buf1161, __ubuf__ int32_t* buf1162, __ubuf__ int32_t* buf1163)
{
    vector_bool vmask;
    for (int32_t i1164 = 0; i1164 < 1; i1164 = (int32_t)((uint32_t)i1164 + (uint32_t)1)) {
        vector_bool mask1165 = asc_create_mask_b32(PAT_ALL);
        vector_uint32_t v1166;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1166, (__ubuf__ uint16_t*) (buf1161 + 0));
        vector_int32_t &r1167 = (vector_int32_t &)v1166;
        asc_storealign(buf1162 + 0, r1167, mask1165);
        vector_uint32_t v1168;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1168, (__ubuf__ uint16_t*) (buf1161 + 64));
        vector_int32_t &r1169 = (vector_int32_t &)v1168;
        asc_storealign(buf1162 + 64, r1169, mask1165);
        vector_uint32_t v1170;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1170, (__ubuf__ uint16_t*) (buf1161 + 128));
        vector_int32_t &r1171 = (vector_int32_t &)v1170;
        asc_storealign(buf1162 + 128, r1171, mask1165);
        vector_uint32_t v1172;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1172, (__ubuf__ uint16_t*) (buf1161 + 192));
        vector_int32_t &r1173 = (vector_int32_t &)v1172;
        asc_storealign(buf1162 + 192, r1173, mask1165);
        vector_uint32_t v1174;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1174, (__ubuf__ uint16_t*) (buf1161 + 256));
        vector_int32_t &r1175 = (vector_int32_t &)v1174;
        asc_storealign(buf1162 + 256, r1175, mask1165);
        vector_uint32_t v1176;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1176, (__ubuf__ uint16_t*) (buf1161 + 320));
        vector_int32_t &r1177 = (vector_int32_t &)v1176;
        asc_storealign(buf1162 + 320, r1177, mask1165);
        vector_uint32_t v1178;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1178, (__ubuf__ uint16_t*) (buf1161 + 384));
        vector_int32_t &r1179 = (vector_int32_t &)v1178;
        asc_storealign(buf1162 + 384, r1179, mask1165);
        vector_uint32_t v1180;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1180, (__ubuf__ uint16_t*) (buf1161 + 448));
        vector_int32_t &r1181 = (vector_int32_t &)v1180;
        asc_storealign(buf1162 + 448, r1181, mask1165);
        vector_int32_t v1182;
        asc_duplicate_scalar(v1182, 512, mask1165);
        asc_storealign_1st(buf1163 + 0, v1182);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf18(int32_t arg1183, __ubuf__ int32_t* buf1184, __ubuf__ int32_t* buf1185)
{
    vector_bool vmask;
    for (int32_t i1186 = 0; i1186 < 1; i1186 = (int32_t)((uint32_t)i1186 + (uint32_t)1)) {
        vector_bool mask1187 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v1188;
        asc_arange(v1188, 0);
        vector_int32_t v1189;
        asc_duplicate_scalar(v1189, -1, mask1187);
        vector_bool m1190;
        asc_lt_scalar(m1190, v1188, arg1183, mask1187);
        vector_int32_t v1191;
        asc_select(v1191, v1188, v1189, m1190);
        asc_storealign(buf1184 + 0, v1191, mask1187);
        vector_int32_t v1192;
        asc_arange(v1192, 64);
        vector_bool m1193;
        asc_lt_scalar(m1193, v1192, arg1183, mask1187);
        vector_int32_t v1194;
        asc_select(v1194, v1192, v1189, m1193);
        asc_storealign(buf1184 + 64, v1194, mask1187);
        vector_int32_t v1195;
        asc_arange(v1195, 128);
        vector_bool m1196;
        asc_lt_scalar(m1196, v1195, arg1183, mask1187);
        vector_int32_t v1197;
        asc_select(v1197, v1195, v1189, m1196);
        asc_storealign(buf1184 + 128, v1197, mask1187);
        vector_int32_t v1198;
        asc_arange(v1198, 192);
        vector_bool m1199;
        asc_lt_scalar(m1199, v1198, arg1183, mask1187);
        vector_int32_t v1200;
        asc_select(v1200, v1198, v1189, m1199);
        asc_storealign(buf1184 + 192, v1200, mask1187);
        vector_int32_t v1201;
        asc_arange(v1201, 256);
        vector_bool m1202;
        asc_lt_scalar(m1202, v1201, arg1183, mask1187);
        vector_int32_t v1203;
        asc_select(v1203, v1201, v1189, m1202);
        asc_storealign(buf1184 + 256, v1203, mask1187);
        vector_int32_t v1204;
        asc_arange(v1204, 320);
        vector_bool m1205;
        asc_lt_scalar(m1205, v1204, arg1183, mask1187);
        vector_int32_t v1206;
        asc_select(v1206, v1204, v1189, m1205);
        asc_storealign(buf1184 + 320, v1206, mask1187);
        vector_int32_t v1207;
        asc_arange(v1207, 384);
        vector_bool m1208;
        asc_lt_scalar(m1208, v1207, arg1183, mask1187);
        vector_int32_t v1209;
        asc_select(v1209, v1207, v1189, m1208);
        asc_storealign(buf1184 + 384, v1209, mask1187);
        vector_int32_t v1210;
        asc_arange(v1210, 448);
        vector_bool m1211;
        asc_lt_scalar(m1211, v1210, arg1183, mask1187);
        vector_int32_t v1212;
        asc_select(v1212, v1210, v1189, m1211);
        asc_storealign(buf1184 + 448, v1212, mask1187);
        vector_int32_t v1213;
        asc_arange(v1213, 512);
        vector_bool m1214;
        asc_lt_scalar(m1214, v1213, arg1183, mask1187);
        vector_int32_t v1215;
        asc_select(v1215, v1213, v1189, m1214);
        asc_storealign(buf1184 + 512, v1215, mask1187);
        vector_int32_t v1216;
        asc_arange(v1216, 576);
        vector_bool m1217;
        asc_lt_scalar(m1217, v1216, arg1183, mask1187);
        vector_int32_t v1218;
        asc_select(v1218, v1216, v1189, m1217);
        asc_storealign(buf1184 + 576, v1218, mask1187);
        vector_int32_t v1219;
        asc_arange(v1219, 640);
        vector_bool m1220;
        asc_lt_scalar(m1220, v1219, arg1183, mask1187);
        vector_int32_t v1221;
        asc_select(v1221, v1219, v1189, m1220);
        asc_storealign(buf1184 + 640, v1221, mask1187);
        vector_int32_t v1222;
        asc_arange(v1222, 704);
        vector_bool m1223;
        asc_lt_scalar(m1223, v1222, arg1183, mask1187);
        vector_int32_t v1224;
        asc_select(v1224, v1222, v1189, m1223);
        asc_storealign(buf1184 + 704, v1224, mask1187);
        vector_int32_t v1225;
        asc_arange(v1225, 768);
        vector_bool m1226;
        asc_lt_scalar(m1226, v1225, arg1183, mask1187);
        vector_int32_t v1227;
        asc_select(v1227, v1225, v1189, m1226);
        asc_storealign(buf1184 + 768, v1227, mask1187);
        vector_int32_t v1228;
        asc_arange(v1228, 832);
        vector_bool m1229;
        asc_lt_scalar(m1229, v1228, arg1183, mask1187);
        vector_int32_t v1230;
        asc_select(v1230, v1228, v1189, m1229);
        asc_storealign(buf1184 + 832, v1230, mask1187);
        vector_int32_t v1231;
        asc_arange(v1231, 896);
        vector_bool m1232;
        asc_lt_scalar(m1232, v1231, arg1183, mask1187);
        vector_int32_t v1233;
        asc_select(v1233, v1231, v1189, m1232);
        asc_storealign(buf1184 + 896, v1233, mask1187);
        vector_int32_t v1234;
        asc_arange(v1234, 960);
        vector_bool m1235;
        asc_lt_scalar(m1235, v1234, arg1183, mask1187);
        vector_int32_t v1236;
        asc_select(v1236, v1234, v1189, m1235);
        asc_storealign(buf1184 + 960, v1236, mask1187);
        vector_int32_t v1237;
        asc_arange(v1237, 1024);
        vector_bool m1238;
        asc_lt_scalar(m1238, v1237, arg1183, mask1187);
        vector_int32_t v1239;
        asc_select(v1239, v1237, v1189, m1238);
        asc_storealign(buf1184 + 1024, v1239, mask1187);
        vector_int32_t v1240;
        asc_arange(v1240, 1088);
        vector_bool m1241;
        asc_lt_scalar(m1241, v1240, arg1183, mask1187);
        vector_int32_t v1242;
        asc_select(v1242, v1240, v1189, m1241);
        asc_storealign(buf1184 + 1088, v1242, mask1187);
        vector_int32_t v1243;
        asc_arange(v1243, 1152);
        vector_bool m1244;
        asc_lt_scalar(m1244, v1243, arg1183, mask1187);
        vector_int32_t v1245;
        asc_select(v1245, v1243, v1189, m1244);
        asc_storealign(buf1184 + 1152, v1245, mask1187);
        vector_int32_t v1246;
        asc_arange(v1246, 1216);
        vector_bool m1247;
        asc_lt_scalar(m1247, v1246, arg1183, mask1187);
        vector_int32_t v1248;
        asc_select(v1248, v1246, v1189, m1247);
        asc_storealign(buf1184 + 1216, v1248, mask1187);
        vector_int32_t v1249;
        asc_arange(v1249, 1280);
        vector_bool m1250;
        asc_lt_scalar(m1250, v1249, arg1183, mask1187);
        vector_int32_t v1251;
        asc_select(v1251, v1249, v1189, m1250);
        asc_storealign(buf1184 + 1280, v1251, mask1187);
        vector_int32_t v1252;
        asc_arange(v1252, 1344);
        vector_bool m1253;
        asc_lt_scalar(m1253, v1252, arg1183, mask1187);
        vector_int32_t v1254;
        asc_select(v1254, v1252, v1189, m1253);
        asc_storealign(buf1184 + 1344, v1254, mask1187);
        vector_int32_t v1255;
        asc_arange(v1255, 1408);
        vector_bool m1256;
        asc_lt_scalar(m1256, v1255, arg1183, mask1187);
        vector_int32_t v1257;
        asc_select(v1257, v1255, v1189, m1256);
        asc_storealign(buf1184 + 1408, v1257, mask1187);
        vector_int32_t v1258;
        asc_arange(v1258, 1472);
        vector_bool m1259;
        asc_lt_scalar(m1259, v1258, arg1183, mask1187);
        vector_int32_t v1260;
        asc_select(v1260, v1258, v1189, m1259);
        asc_storealign(buf1184 + 1472, v1260, mask1187);
        vector_int32_t v1261;
        asc_arange(v1261, 1536);
        vector_bool m1262;
        asc_lt_scalar(m1262, v1261, arg1183, mask1187);
        vector_int32_t v1263;
        asc_select(v1263, v1261, v1189, m1262);
        asc_storealign(buf1184 + 1536, v1263, mask1187);
        vector_int32_t v1264;
        asc_arange(v1264, 1600);
        vector_bool m1265;
        asc_lt_scalar(m1265, v1264, arg1183, mask1187);
        vector_int32_t v1266;
        asc_select(v1266, v1264, v1189, m1265);
        asc_storealign(buf1184 + 1600, v1266, mask1187);
        vector_int32_t v1267;
        asc_arange(v1267, 1664);
        vector_bool m1268;
        asc_lt_scalar(m1268, v1267, arg1183, mask1187);
        vector_int32_t v1269;
        asc_select(v1269, v1267, v1189, m1268);
        asc_storealign(buf1184 + 1664, v1269, mask1187);
        vector_int32_t v1270;
        asc_arange(v1270, 1728);
        vector_bool m1271;
        asc_lt_scalar(m1271, v1270, arg1183, mask1187);
        vector_int32_t v1272;
        asc_select(v1272, v1270, v1189, m1271);
        asc_storealign(buf1184 + 1728, v1272, mask1187);
        vector_int32_t v1273;
        asc_arange(v1273, 1792);
        vector_bool m1274;
        asc_lt_scalar(m1274, v1273, arg1183, mask1187);
        vector_int32_t v1275;
        asc_select(v1275, v1273, v1189, m1274);
        asc_storealign(buf1184 + 1792, v1275, mask1187);
        vector_int32_t v1276;
        asc_arange(v1276, 1856);
        vector_bool m1277;
        asc_lt_scalar(m1277, v1276, arg1183, mask1187);
        vector_int32_t v1278;
        asc_select(v1278, v1276, v1189, m1277);
        asc_storealign(buf1184 + 1856, v1278, mask1187);
        vector_int32_t v1279;
        asc_arange(v1279, 1920);
        vector_bool m1280;
        asc_lt_scalar(m1280, v1279, arg1183, mask1187);
        vector_int32_t v1281;
        asc_select(v1281, v1279, v1189, m1280);
        asc_storealign(buf1184 + 1920, v1281, mask1187);
        vector_int32_t v1282;
        asc_arange(v1282, 1984);
        vector_bool m1283;
        asc_lt_scalar(m1283, v1282, arg1183, mask1187);
        vector_int32_t v1284;
        asc_select(v1284, v1282, v1189, m1283);
        asc_storealign(buf1184 + 1984, v1284, mask1187);
        vector_int32_t v1285;
        asc_duplicate_scalar(v1285, arg1183, mask1187);
        asc_storealign_1st(buf1185 + 0, v1285);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(256) inline void dsv41_w9_ca_1_v1_kernel_vf19(int32_t arg1286, int32_t arg1287, __ubuf__ uint16_t* buf1288)
{
    uint32_t tid1289 = threadIdx.x;
    int32_t t1290 = (int32_t)((uint32_t)arg1286 + (uint32_t)tid1289);
    bool cmp1291 = t1290 < arg1287;
    if (cmp1291) {
        uint16_t bitcast1292 = static_cast<uint16_t>(0);
        int64_t t1293 = t1290;
        buf1288[t1293] = bitcast1292;
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf20(__ubuf__ uint16_t* buf1294, int32_t arg1295, int16_t arg1296, __ubuf__ uint16_t* buf1297, int32_t arg1298)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1297;
    vector_bool mask1299 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1300 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1301;
    asc_duplicate_scalar(v1301, 0, mask1299);
    vector_uint16_t v1302;
    asc_duplicate_scalar(v1302, -1, mask1299);
    vector_uint16_t iter1303 = v1301;
    vector_uint16_t iter1304 = v1301;
    for (int32_t i1305 = 0; i1305 < arg1295; i1305 = (int32_t)((uint32_t)i1305 + (uint32_t)1)) {
        int32_t t1306 = (int32_t)((uint32_t)i1305 * (uint32_t)256);
        int32_t t1307 = t1306;
        vector_uint16_t v1308;
        asc_loadalign(v1308, buf1294 + t1307);
        int32_t t1309 = (int32_t)((uint32_t)t1306 + (uint32_t)128);
        int32_t t1310 = t1309;
        vector_uint16_t v1311;
        asc_loadalign(v1311, buf1294 + t1310);
        vector_uint8_t &r1312 = (vector_uint8_t &)v1308;
        vector_uint8_t &r1313 = (vector_uint8_t &)v1311;
        vector_uint8_t v1314;
        vector_uint8_t v1315;
        asc_deintlv(v1314, v1315, r1312, r1313);
        vector_uint16_t v1316 = iter1303;
        asc_cumulative_histogram_bin0(v1316, v1315, mask1300);
        vector_uint16_t v1317 = iter1304;
        asc_cumulative_histogram_bin1(v1317, v1315, mask1300);
        iter1303 = v1316;
        iter1304 = v1317;
    }
    vector_uint16_t v1318;
    asc_duplicate_scalar(v1318, arg1296, mask1299);
    vector_uint16_t v1319;
    asc_arange(*(vector_int16_t*)&v1319, static_cast<int16_t>(0));
    vector_bool m1320;
    asc_ge(m1320, iter1303, v1318, mask1299);
    vector_uint16_t v1321;
    asc_select(v1321, v1319, v1302, m1320);
    vector_uint16_t v1322;
    asc_arange(*(vector_int16_t*)&v1322, static_cast<int16_t>(128));
    vector_bool m1323;
    asc_ge(m1323, iter1304, v1318, mask1299);
    vector_uint16_t v1324;
    asc_select(v1324, v1322, v1302, m1323);
    vector_uint16_t v1325;
    asc_min(v1325, v1321, v1324, mask1299);
    vector_uint16_t v1326;
    asc_reduce_min(v1326, v1325, mask1299);
    vector_uint16_t v1327;
    asc_duplicate(v1327, v1326, mask1299);
    vector_uint16_t iter1328 = v1301;
    vector_uint16_t iter1329 = v1301;
    for (int32_t i1330 = 0; i1330 < arg1295; i1330 = (int32_t)((uint32_t)i1330 + (uint32_t)1)) {
        int32_t t1331 = (int32_t)((uint32_t)i1330 * (uint32_t)256);
        int32_t t1332 = t1331;
        vector_uint16_t v1333;
        asc_loadalign(v1333, buf1294 + t1332);
        int32_t t1334 = (int32_t)((uint32_t)t1331 + (uint32_t)128);
        int32_t t1335 = t1334;
        vector_uint16_t v1336;
        asc_loadalign(v1336, buf1294 + t1335);
        vector_uint16_t v1337;
        asc_shiftright_scalar(v1337, v1333, 8, mask1299);
        vector_uint16_t v1338;
        asc_shiftright_scalar(v1338, v1336, 8, mask1299);
        vector_bool m1339;
        asc_lt(m1339, v1337, v1327, mask1299);
        vector_uint16_t v1340;
        asc_select(v1340, v1301, v1333, m1339);
        vector_bool m1341;
        asc_lt(m1341, v1338, v1327, mask1299);
        vector_uint16_t v1342;
        asc_select(v1342, v1301, v1336, m1341);
        vector_bool m1343;
        asc_gt(m1343, v1337, v1327, mask1299);
        vector_uint16_t v1344;
        asc_select(v1344, v1302, v1340, m1343);
        vector_bool m1345;
        asc_gt(m1345, v1338, v1327, mask1299);
        vector_uint16_t v1346;
        asc_select(v1346, v1302, v1342, m1345);
        vector_uint8_t &r1347 = (vector_uint8_t &)v1344;
        vector_uint8_t &r1348 = (vector_uint8_t &)v1346;
        vector_uint8_t v1349;
        vector_uint8_t v1350;
        asc_deintlv(v1349, v1350, r1347, r1348);
        vector_uint16_t v1351 = iter1328;
        asc_cumulative_histogram_bin0(v1351, v1349, mask1300);
        vector_uint16_t v1352 = iter1329;
        asc_cumulative_histogram_bin1(v1352, v1349, mask1300);
        iter1328 = v1351;
        iter1329 = v1352;
    }
    vector_bool m1353;
    asc_ge(m1353, iter1328, v1318, mask1299);
    vector_uint16_t v1354;
    asc_select(v1354, v1319, v1302, m1353);
    vector_bool m1355;
    asc_ge(m1355, iter1329, v1318, mask1299);
    vector_uint16_t v1356;
    asc_select(v1356, v1322, v1302, m1355);
    vector_uint16_t v1357;
    asc_min(v1357, v1354, v1356, mask1299);
    vector_uint16_t v1358;
    asc_reduce_min(v1358, v1357, mask1299);
    vector_uint16_t v1359;
    asc_duplicate(v1359, v1358, mask1299);
    vector_uint16_t v1360;
    asc_shiftleft_scalar(v1360, v1327, 8, mask1299);
    vector_uint16_t v1361;
    asc_add(v1361, v1360, v1359, mask1299);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1362 = 0; i1362 < arg1298; i1362 = (int32_t)((uint32_t)i1362 + (uint32_t)1)) {
        int32_t t1363 = (int32_t)((uint32_t)i1362 * (uint32_t)128);
        int16_t t1364 = (int16_t)t1363;
        vector_uint16_t v1365;
        asc_arange(*(vector_int16_t*)&v1365, static_cast<int16_t>(t1364));
        int32_t t1366 = t1363;
        vector_uint16_t v1367;
        asc_loadalign(v1367, buf1294 + t1366);
        vector_bool m1368;
        asc_gt(m1368, v1367, v1361, mask1299);
        vector_uint16_t squeezed1369;
        ca_prim::ca_squeeze_store(buf1297 + 0, squeezed1369, _sua_buf1297, v1365, m1368);
    }
    for (int32_t i1370 = 0; i1370 < arg1298; i1370 = (int32_t)((uint32_t)i1370 + (uint32_t)1)) {
        int32_t t1371 = (int32_t)((uint32_t)i1370 * (uint32_t)128);
        int16_t t1372 = (int16_t)t1371;
        vector_uint16_t v1373;
        asc_arange(*(vector_int16_t*)&v1373, static_cast<int16_t>(t1372));
        int32_t t1374 = t1371;
        vector_uint16_t v1375;
        asc_loadalign(v1375, buf1294 + t1374);
        vector_bool m1376;
        asc_eq(m1376, v1375, v1361, mask1299);
        vector_uint16_t squeezed1377;
        ca_prim::ca_squeeze_store(buf1297 + 0, squeezed1377, _sua_buf1297, v1373, m1376);
    }
    for (int32_t i1378 = 0; i1378 < 1; i1378 = (int32_t)((uint32_t)i1378 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1297 + 0, _sua_buf1297);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf21(__ubuf__ uint16_t* buf1379, int32_t arg1380, __ubuf__ uint16_t* buf1381, __ubuf__ uint16_t* buf1382)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1382;
    vector_bool mask1383 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1384;
    asc_duplicate_scalar(v1384, 0, mask1383);
    vector_uint16_t v1385;
    asc_duplicate_scalar(v1385, 1, mask1383);
    for (int32_t i1386 = 0; i1386 < arg1380; i1386 = (int32_t)((uint32_t)i1386 + (uint32_t)1)) {
        int32_t t1387 = (int32_t)((uint32_t)i1386 * (uint32_t)128);
        int32_t t1388 = t1387;
        asc_storealign(buf1379 + t1388, v1384, mask1383);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1389 = 0; i1389 < 1; i1389 = (int32_t)((uint32_t)i1389 + (uint32_t)1)) {
        vector_uint16_t v1390;
        asc_loadalign(v1390, buf1381 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1390, mask1383);
        vector_uint16_t v1391;
        asc_loadalign(v1391, buf1381 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1391, mask1383);
        vector_uint16_t v1392;
        asc_loadalign(v1392, buf1381 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1392, mask1383);
        vector_uint16_t v1393;
        asc_loadalign(v1393, buf1381 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1393, mask1383);
        vector_uint16_t v1394;
        asc_loadalign(v1394, buf1381 + 512);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1394, mask1383);
        vector_uint16_t v1395;
        asc_loadalign(v1395, buf1381 + 640);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1395, mask1383);
        vector_uint16_t v1396;
        asc_loadalign(v1396, buf1381 + 768);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1396, mask1383);
        vector_uint16_t v1397;
        asc_loadalign(v1397, buf1381 + 896);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1397, mask1383);
        vector_uint16_t v1398;
        asc_loadalign(v1398, buf1381 + 1024);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1398, mask1383);
        vector_uint16_t v1399;
        asc_loadalign(v1399, buf1381 + 1152);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1399, mask1383);
        vector_uint16_t v1400;
        asc_loadalign(v1400, buf1381 + 1280);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1400, mask1383);
        vector_uint16_t v1401;
        asc_loadalign(v1401, buf1381 + 1408);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1401, mask1383);
        vector_uint16_t v1402;
        asc_loadalign(v1402, buf1381 + 1536);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1402, mask1383);
        vector_uint16_t v1403;
        asc_loadalign(v1403, buf1381 + 1664);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1403, mask1383);
        vector_uint16_t v1404;
        asc_loadalign(v1404, buf1381 + 1792);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1404, mask1383);
        vector_uint16_t v1405;
        asc_loadalign(v1405, buf1381 + 1920);
        asc_scatter((__ubuf__ uint16_t*)(buf1379 + 0), v1385, v1405, mask1383);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1406 = 0; i1406 < 1; i1406 = (int32_t)((uint32_t)i1406 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1407 = 0; i1407 < arg1380; i1407 = (int32_t)((uint32_t)i1407 + (uint32_t)1)) {
        int32_t t1408 = (int32_t)((uint32_t)i1407 * (uint32_t)128);
        int32_t t1409 = t1408;
        vector_uint16_t v1410;
        asc_loadalign(v1410, buf1379 + t1409);
        int16_t t1411 = (int16_t)t1408;
        vector_uint16_t v1412;
        asc_arange(*(vector_int16_t*)&v1412, static_cast<int16_t>(t1411));
        vector_bool m1413;
        asc_eq_scalar(m1413, v1410, 1, mask1383);
        vector_uint16_t squeezed1414;
        ca_prim::ca_squeeze_store(buf1382 + 0, squeezed1414, _sua_buf1382, v1412, m1413);
    }
    for (int32_t i1415 = 0; i1415 < 1; i1415 = (int32_t)((uint32_t)i1415 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1382 + 0, _sua_buf1382);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf22(__ubuf__ uint16_t* buf1416, __ubuf__ int32_t* buf1417, __ubuf__ int32_t* buf1418)
{
    vector_bool vmask;
    for (int32_t i1419 = 0; i1419 < 1; i1419 = (int32_t)((uint32_t)i1419 + (uint32_t)1)) {
        vector_bool mask1420 = asc_create_mask_b32(PAT_ALL);
        vector_uint32_t v1421;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1421, (__ubuf__ uint16_t*) (buf1416 + 0));
        vector_int32_t &r1422 = (vector_int32_t &)v1421;
        asc_storealign(buf1417 + 0, r1422, mask1420);
        vector_uint32_t v1423;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1423, (__ubuf__ uint16_t*) (buf1416 + 64));
        vector_int32_t &r1424 = (vector_int32_t &)v1423;
        asc_storealign(buf1417 + 64, r1424, mask1420);
        vector_uint32_t v1425;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1425, (__ubuf__ uint16_t*) (buf1416 + 128));
        vector_int32_t &r1426 = (vector_int32_t &)v1425;
        asc_storealign(buf1417 + 128, r1426, mask1420);
        vector_uint32_t v1427;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1427, (__ubuf__ uint16_t*) (buf1416 + 192));
        vector_int32_t &r1428 = (vector_int32_t &)v1427;
        asc_storealign(buf1417 + 192, r1428, mask1420);
        vector_uint32_t v1429;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1429, (__ubuf__ uint16_t*) (buf1416 + 256));
        vector_int32_t &r1430 = (vector_int32_t &)v1429;
        asc_storealign(buf1417 + 256, r1430, mask1420);
        vector_uint32_t v1431;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1431, (__ubuf__ uint16_t*) (buf1416 + 320));
        vector_int32_t &r1432 = (vector_int32_t &)v1431;
        asc_storealign(buf1417 + 320, r1432, mask1420);
        vector_uint32_t v1433;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1433, (__ubuf__ uint16_t*) (buf1416 + 384));
        vector_int32_t &r1434 = (vector_int32_t &)v1433;
        asc_storealign(buf1417 + 384, r1434, mask1420);
        vector_uint32_t v1435;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1435, (__ubuf__ uint16_t*) (buf1416 + 448));
        vector_int32_t &r1436 = (vector_int32_t &)v1435;
        asc_storealign(buf1417 + 448, r1436, mask1420);
        vector_uint32_t v1437;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1437, (__ubuf__ uint16_t*) (buf1416 + 512));
        vector_int32_t &r1438 = (vector_int32_t &)v1437;
        asc_storealign(buf1417 + 512, r1438, mask1420);
        vector_uint32_t v1439;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1439, (__ubuf__ uint16_t*) (buf1416 + 576));
        vector_int32_t &r1440 = (vector_int32_t &)v1439;
        asc_storealign(buf1417 + 576, r1440, mask1420);
        vector_uint32_t v1441;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1441, (__ubuf__ uint16_t*) (buf1416 + 640));
        vector_int32_t &r1442 = (vector_int32_t &)v1441;
        asc_storealign(buf1417 + 640, r1442, mask1420);
        vector_uint32_t v1443;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1443, (__ubuf__ uint16_t*) (buf1416 + 704));
        vector_int32_t &r1444 = (vector_int32_t &)v1443;
        asc_storealign(buf1417 + 704, r1444, mask1420);
        vector_uint32_t v1445;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1445, (__ubuf__ uint16_t*) (buf1416 + 768));
        vector_int32_t &r1446 = (vector_int32_t &)v1445;
        asc_storealign(buf1417 + 768, r1446, mask1420);
        vector_uint32_t v1447;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1447, (__ubuf__ uint16_t*) (buf1416 + 832));
        vector_int32_t &r1448 = (vector_int32_t &)v1447;
        asc_storealign(buf1417 + 832, r1448, mask1420);
        vector_uint32_t v1449;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1449, (__ubuf__ uint16_t*) (buf1416 + 896));
        vector_int32_t &r1450 = (vector_int32_t &)v1449;
        asc_storealign(buf1417 + 896, r1450, mask1420);
        vector_uint32_t v1451;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1451, (__ubuf__ uint16_t*) (buf1416 + 960));
        vector_int32_t &r1452 = (vector_int32_t &)v1451;
        asc_storealign(buf1417 + 960, r1452, mask1420);
        vector_uint32_t v1453;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1453, (__ubuf__ uint16_t*) (buf1416 + 1024));
        vector_int32_t &r1454 = (vector_int32_t &)v1453;
        asc_storealign(buf1417 + 1024, r1454, mask1420);
        vector_uint32_t v1455;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1455, (__ubuf__ uint16_t*) (buf1416 + 1088));
        vector_int32_t &r1456 = (vector_int32_t &)v1455;
        asc_storealign(buf1417 + 1088, r1456, mask1420);
        vector_uint32_t v1457;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1457, (__ubuf__ uint16_t*) (buf1416 + 1152));
        vector_int32_t &r1458 = (vector_int32_t &)v1457;
        asc_storealign(buf1417 + 1152, r1458, mask1420);
        vector_uint32_t v1459;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1459, (__ubuf__ uint16_t*) (buf1416 + 1216));
        vector_int32_t &r1460 = (vector_int32_t &)v1459;
        asc_storealign(buf1417 + 1216, r1460, mask1420);
        vector_uint32_t v1461;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1461, (__ubuf__ uint16_t*) (buf1416 + 1280));
        vector_int32_t &r1462 = (vector_int32_t &)v1461;
        asc_storealign(buf1417 + 1280, r1462, mask1420);
        vector_uint32_t v1463;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1463, (__ubuf__ uint16_t*) (buf1416 + 1344));
        vector_int32_t &r1464 = (vector_int32_t &)v1463;
        asc_storealign(buf1417 + 1344, r1464, mask1420);
        vector_uint32_t v1465;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1465, (__ubuf__ uint16_t*) (buf1416 + 1408));
        vector_int32_t &r1466 = (vector_int32_t &)v1465;
        asc_storealign(buf1417 + 1408, r1466, mask1420);
        vector_uint32_t v1467;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1467, (__ubuf__ uint16_t*) (buf1416 + 1472));
        vector_int32_t &r1468 = (vector_int32_t &)v1467;
        asc_storealign(buf1417 + 1472, r1468, mask1420);
        vector_uint32_t v1469;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1469, (__ubuf__ uint16_t*) (buf1416 + 1536));
        vector_int32_t &r1470 = (vector_int32_t &)v1469;
        asc_storealign(buf1417 + 1536, r1470, mask1420);
        vector_uint32_t v1471;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1471, (__ubuf__ uint16_t*) (buf1416 + 1600));
        vector_int32_t &r1472 = (vector_int32_t &)v1471;
        asc_storealign(buf1417 + 1600, r1472, mask1420);
        vector_uint32_t v1473;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1473, (__ubuf__ uint16_t*) (buf1416 + 1664));
        vector_int32_t &r1474 = (vector_int32_t &)v1473;
        asc_storealign(buf1417 + 1664, r1474, mask1420);
        vector_uint32_t v1475;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1475, (__ubuf__ uint16_t*) (buf1416 + 1728));
        vector_int32_t &r1476 = (vector_int32_t &)v1475;
        asc_storealign(buf1417 + 1728, r1476, mask1420);
        vector_uint32_t v1477;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1477, (__ubuf__ uint16_t*) (buf1416 + 1792));
        vector_int32_t &r1478 = (vector_int32_t &)v1477;
        asc_storealign(buf1417 + 1792, r1478, mask1420);
        vector_uint32_t v1479;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1479, (__ubuf__ uint16_t*) (buf1416 + 1856));
        vector_int32_t &r1480 = (vector_int32_t &)v1479;
        asc_storealign(buf1417 + 1856, r1480, mask1420);
        vector_uint32_t v1481;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1481, (__ubuf__ uint16_t*) (buf1416 + 1920));
        vector_int32_t &r1482 = (vector_int32_t &)v1481;
        asc_storealign(buf1417 + 1920, r1482, mask1420);
        vector_uint32_t v1483;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1483, (__ubuf__ uint16_t*) (buf1416 + 1984));
        vector_int32_t &r1484 = (vector_int32_t &)v1483;
        asc_storealign(buf1417 + 1984, r1484, mask1420);
        vector_int32_t v1485;
        asc_duplicate_scalar(v1485, 2048, mask1420);
        asc_storealign_1st(buf1418 + 0, v1485);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf23(__ubuf__ uint16_t* buf1486, __ubuf__ int32_t* buf1487)
{
    vector_bool vmask;
    for (int32_t i1488 = 0; i1488 < 1; i1488 = (int32_t)((uint32_t)i1488 + (uint32_t)1)) {
        vector_bool mask1489 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1490 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1491;
        asc_duplicate_scalar(v1491, 0, mask1489);
        vector_int32_t v1492;
        asc_duplicate_scalar(v1492, -1, mask1490);
        asc_storealign(buf1486 + 0, v1491, mask1489);
        asc_storealign(buf1486 + 128, v1491, mask1489);
        asc_storealign(buf1486 + 256, v1491, mask1489);
        asc_storealign(buf1486 + 384, v1491, mask1489);
        asc_storealign(buf1487 + 0, v1492, mask1490);
        asc_storealign(buf1487 + 64, v1492, mask1490);
        asc_storealign(buf1487 + 128, v1492, mask1490);
        asc_storealign(buf1487 + 192, v1492, mask1490);
        asc_storealign(buf1487 + 256, v1492, mask1490);
        asc_storealign(buf1487 + 320, v1492, mask1490);
        asc_storealign(buf1487 + 384, v1492, mask1490);
        asc_storealign(buf1487 + 448, v1492, mask1490);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf24(int16_t arg1493, __ubuf__ uint16_t* buf1494, __ubuf__ uint16_t* buf1495, int32_t arg1496, __ubuf__ int32_t* buf1497)
{
    vector_bool vmask;
    for (int32_t i1498 = 0; i1498 < 1; i1498 = (int32_t)((uint32_t)i1498 + (uint32_t)1)) {
        vector_bool mask1499 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1500 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1501;
        asc_duplicate_scalar(v1501, 0, mask1499);
        vector_int32_t v1502;
        asc_duplicate_scalar(v1502, -1, mask1500);
        vector_uint16_t v1503;
        asc_arange(*(vector_int16_t*)&v1503, static_cast<int16_t>(0));
        vector_bool m1504;
        asc_lt_scalar(m1504, v1503, arg1493, mask1499);
        vector_uint16_t v1505;
        asc_loadalign(v1505, buf1494 + 0);
        vector_uint16_t v1506;
        asc_select(v1506, v1505, v1501, m1504);
        asc_storealign(buf1495 + 0, v1506, mask1499);
        vector_uint16_t v1507;
        asc_arange(*(vector_int16_t*)&v1507, static_cast<int16_t>(128));
        vector_bool m1508;
        asc_lt_scalar(m1508, v1507, arg1493, mask1499);
        vector_uint16_t v1509;
        asc_loadalign(v1509, buf1494 + 128);
        vector_uint16_t v1510;
        asc_select(v1510, v1509, v1501, m1508);
        asc_storealign(buf1495 + 128, v1510, mask1499);
        vector_uint16_t v1511;
        asc_arange(*(vector_int16_t*)&v1511, static_cast<int16_t>(256));
        vector_bool m1512;
        asc_lt_scalar(m1512, v1511, arg1493, mask1499);
        vector_uint16_t v1513;
        asc_loadalign(v1513, buf1494 + 256);
        vector_uint16_t v1514;
        asc_select(v1514, v1513, v1501, m1512);
        asc_storealign(buf1495 + 256, v1514, mask1499);
        vector_uint16_t v1515;
        asc_arange(*(vector_int16_t*)&v1515, static_cast<int16_t>(384));
        vector_bool m1516;
        asc_lt_scalar(m1516, v1515, arg1493, mask1499);
        vector_uint16_t v1517;
        asc_loadalign(v1517, buf1494 + 384);
        vector_uint16_t v1518;
        asc_select(v1518, v1517, v1501, m1516);
        asc_storealign(buf1495 + 384, v1518, mask1499);
        vector_int32_t v1519;
        asc_arange(v1519, 0);
        vector_bool m1520;
        asc_lt_scalar(m1520, v1519, arg1496, mask1500);
        vector_int32_t v1521;
        asc_select(v1521, v1519, v1502, m1520);
        asc_storealign(buf1497 + 0, v1521, mask1500);
        vector_int32_t v1522;
        asc_arange(v1522, 64);
        vector_bool m1523;
        asc_lt_scalar(m1523, v1522, arg1496, mask1500);
        vector_int32_t v1524;
        asc_select(v1524, v1522, v1502, m1523);
        asc_storealign(buf1497 + 64, v1524, mask1500);
        vector_int32_t v1525;
        asc_arange(v1525, 128);
        vector_bool m1526;
        asc_lt_scalar(m1526, v1525, arg1496, mask1500);
        vector_int32_t v1527;
        asc_select(v1527, v1525, v1502, m1526);
        asc_storealign(buf1497 + 128, v1527, mask1500);
        vector_int32_t v1528;
        asc_arange(v1528, 192);
        vector_bool m1529;
        asc_lt_scalar(m1529, v1528, arg1496, mask1500);
        vector_int32_t v1530;
        asc_select(v1530, v1528, v1502, m1529);
        asc_storealign(buf1497 + 192, v1530, mask1500);
        vector_int32_t v1531;
        asc_arange(v1531, 256);
        vector_bool m1532;
        asc_lt_scalar(m1532, v1531, arg1496, mask1500);
        vector_int32_t v1533;
        asc_select(v1533, v1531, v1502, m1532);
        asc_storealign(buf1497 + 256, v1533, mask1500);
        vector_int32_t v1534;
        asc_arange(v1534, 320);
        vector_bool m1535;
        asc_lt_scalar(m1535, v1534, arg1496, mask1500);
        vector_int32_t v1536;
        asc_select(v1536, v1534, v1502, m1535);
        asc_storealign(buf1497 + 320, v1536, mask1500);
        vector_int32_t v1537;
        asc_arange(v1537, 384);
        vector_bool m1538;
        asc_lt_scalar(m1538, v1537, arg1496, mask1500);
        vector_int32_t v1539;
        asc_select(v1539, v1537, v1502, m1538);
        asc_storealign(buf1497 + 384, v1539, mask1500);
        vector_int32_t v1540;
        asc_arange(v1540, 448);
        vector_bool m1541;
        asc_lt_scalar(m1541, v1540, arg1496, mask1500);
        vector_int32_t v1542;
        asc_select(v1542, v1540, v1502, m1541);
        asc_storealign(buf1497 + 448, v1542, mask1500);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf25(__ubuf__ uint16_t* buf1543, int32_t arg1544)
{
    vector_bool vmask;
    for (int32_t i1545 = 0; i1545 < 1; i1545 = (int32_t)((uint32_t)i1545 + (uint32_t)1)) {
        vector_bool mask1546 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t v1547;
        asc_duplicate_scalar(v1547, 0, mask1546);
        asc_storealign(buf1543 + arg1544, v1547, mask1546);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf26(__ubuf__ uint16_t* buf1548, int32_t arg1549, int16_t arg1550, __ubuf__ uint16_t* buf1551, int32_t arg1552)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1551;
    vector_bool mask1553 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1554 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1555;
    asc_duplicate_scalar(v1555, 0, mask1553);
    vector_uint16_t v1556;
    asc_duplicate_scalar(v1556, -1, mask1553);
    vector_uint16_t iter1557 = v1555;
    vector_uint16_t iter1558 = v1555;
    for (int32_t i1559 = 0; i1559 < arg1549; i1559 = (int32_t)((uint32_t)i1559 + (uint32_t)1)) {
        int32_t t1560 = (int32_t)((uint32_t)i1559 * (uint32_t)256);
        int32_t t1561 = t1560;
        vector_uint16_t v1562;
        asc_loadalign(v1562, buf1548 + t1561);
        int32_t t1563 = (int32_t)((uint32_t)t1560 + (uint32_t)128);
        int32_t t1564 = t1563;
        vector_uint16_t v1565;
        asc_loadalign(v1565, buf1548 + t1564);
        vector_uint8_t &r1566 = (vector_uint8_t &)v1562;
        vector_uint8_t &r1567 = (vector_uint8_t &)v1565;
        vector_uint8_t v1568;
        vector_uint8_t v1569;
        asc_deintlv(v1568, v1569, r1566, r1567);
        vector_uint16_t v1570 = iter1557;
        asc_cumulative_histogram_bin0(v1570, v1569, mask1554);
        vector_uint16_t v1571 = iter1558;
        asc_cumulative_histogram_bin1(v1571, v1569, mask1554);
        iter1557 = v1570;
        iter1558 = v1571;
    }
    vector_uint16_t v1572;
    asc_duplicate_scalar(v1572, arg1550, mask1553);
    vector_uint16_t v1573;
    asc_arange(*(vector_int16_t*)&v1573, static_cast<int16_t>(0));
    vector_bool m1574;
    asc_ge(m1574, iter1557, v1572, mask1553);
    vector_uint16_t v1575;
    asc_select(v1575, v1573, v1556, m1574);
    vector_uint16_t v1576;
    asc_arange(*(vector_int16_t*)&v1576, static_cast<int16_t>(128));
    vector_bool m1577;
    asc_ge(m1577, iter1558, v1572, mask1553);
    vector_uint16_t v1578;
    asc_select(v1578, v1576, v1556, m1577);
    vector_uint16_t v1579;
    asc_min(v1579, v1575, v1578, mask1553);
    vector_uint16_t v1580;
    asc_reduce_min(v1580, v1579, mask1553);
    vector_uint16_t v1581;
    asc_duplicate(v1581, v1580, mask1553);
    vector_uint16_t iter1582 = v1555;
    vector_uint16_t iter1583 = v1555;
    for (int32_t i1584 = 0; i1584 < arg1549; i1584 = (int32_t)((uint32_t)i1584 + (uint32_t)1)) {
        int32_t t1585 = (int32_t)((uint32_t)i1584 * (uint32_t)256);
        int32_t t1586 = t1585;
        vector_uint16_t v1587;
        asc_loadalign(v1587, buf1548 + t1586);
        int32_t t1588 = (int32_t)((uint32_t)t1585 + (uint32_t)128);
        int32_t t1589 = t1588;
        vector_uint16_t v1590;
        asc_loadalign(v1590, buf1548 + t1589);
        vector_uint16_t v1591;
        asc_shiftright_scalar(v1591, v1587, 8, mask1553);
        vector_uint16_t v1592;
        asc_shiftright_scalar(v1592, v1590, 8, mask1553);
        vector_bool m1593;
        asc_lt(m1593, v1591, v1581, mask1553);
        vector_uint16_t v1594;
        asc_select(v1594, v1555, v1587, m1593);
        vector_bool m1595;
        asc_lt(m1595, v1592, v1581, mask1553);
        vector_uint16_t v1596;
        asc_select(v1596, v1555, v1590, m1595);
        vector_bool m1597;
        asc_gt(m1597, v1591, v1581, mask1553);
        vector_uint16_t v1598;
        asc_select(v1598, v1556, v1594, m1597);
        vector_bool m1599;
        asc_gt(m1599, v1592, v1581, mask1553);
        vector_uint16_t v1600;
        asc_select(v1600, v1556, v1596, m1599);
        vector_uint8_t &r1601 = (vector_uint8_t &)v1598;
        vector_uint8_t &r1602 = (vector_uint8_t &)v1600;
        vector_uint8_t v1603;
        vector_uint8_t v1604;
        asc_deintlv(v1603, v1604, r1601, r1602);
        vector_uint16_t v1605 = iter1582;
        asc_cumulative_histogram_bin0(v1605, v1603, mask1554);
        vector_uint16_t v1606 = iter1583;
        asc_cumulative_histogram_bin1(v1606, v1603, mask1554);
        iter1582 = v1605;
        iter1583 = v1606;
    }
    vector_bool m1607;
    asc_ge(m1607, iter1582, v1572, mask1553);
    vector_uint16_t v1608;
    asc_select(v1608, v1573, v1556, m1607);
    vector_bool m1609;
    asc_ge(m1609, iter1583, v1572, mask1553);
    vector_uint16_t v1610;
    asc_select(v1610, v1576, v1556, m1609);
    vector_uint16_t v1611;
    asc_min(v1611, v1608, v1610, mask1553);
    vector_uint16_t v1612;
    asc_reduce_min(v1612, v1611, mask1553);
    vector_uint16_t v1613;
    asc_duplicate(v1613, v1612, mask1553);
    vector_uint16_t v1614;
    asc_shiftleft_scalar(v1614, v1581, 8, mask1553);
    vector_uint16_t v1615;
    asc_add(v1615, v1614, v1613, mask1553);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1616 = 0; i1616 < arg1552; i1616 = (int32_t)((uint32_t)i1616 + (uint32_t)1)) {
        int32_t t1617 = (int32_t)((uint32_t)i1616 * (uint32_t)128);
        int16_t t1618 = (int16_t)t1617;
        vector_uint16_t v1619;
        asc_arange(*(vector_int16_t*)&v1619, static_cast<int16_t>(t1618));
        int32_t t1620 = t1617;
        vector_uint16_t v1621;
        asc_loadalign(v1621, buf1548 + t1620);
        vector_bool m1622;
        asc_gt(m1622, v1621, v1615, mask1553);
        vector_uint16_t squeezed1623;
        ca_prim::ca_squeeze_store(buf1551 + 0, squeezed1623, _sua_buf1551, v1619, m1622);
    }
    for (int32_t i1624 = 0; i1624 < arg1552; i1624 = (int32_t)((uint32_t)i1624 + (uint32_t)1)) {
        int32_t t1625 = (int32_t)((uint32_t)i1624 * (uint32_t)128);
        int16_t t1626 = (int16_t)t1625;
        vector_uint16_t v1627;
        asc_arange(*(vector_int16_t*)&v1627, static_cast<int16_t>(t1626));
        int32_t t1628 = t1625;
        vector_uint16_t v1629;
        asc_loadalign(v1629, buf1548 + t1628);
        vector_bool m1630;
        asc_eq(m1630, v1629, v1615, mask1553);
        vector_uint16_t squeezed1631;
        ca_prim::ca_squeeze_store(buf1551 + 0, squeezed1631, _sua_buf1551, v1627, m1630);
    }
    for (int32_t i1632 = 0; i1632 < 1; i1632 = (int32_t)((uint32_t)i1632 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1551 + 0, _sua_buf1551);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf27(__ubuf__ uint16_t* buf1633, int32_t arg1634, __ubuf__ uint16_t* buf1635, __ubuf__ uint16_t* buf1636)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1636;
    vector_bool mask1637 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1638;
    asc_duplicate_scalar(v1638, 0, mask1637);
    vector_uint16_t v1639;
    asc_duplicate_scalar(v1639, 1, mask1637);
    for (int32_t i1640 = 0; i1640 < arg1634; i1640 = (int32_t)((uint32_t)i1640 + (uint32_t)1)) {
        int32_t t1641 = (int32_t)((uint32_t)i1640 * (uint32_t)128);
        int32_t t1642 = t1641;
        asc_storealign(buf1633 + t1642, v1638, mask1637);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1643 = 0; i1643 < 1; i1643 = (int32_t)((uint32_t)i1643 + (uint32_t)1)) {
        vector_uint16_t v1644;
        asc_loadalign(v1644, buf1635 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1633 + 0), v1639, v1644, mask1637);
        vector_uint16_t v1645;
        asc_loadalign(v1645, buf1635 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1633 + 0), v1639, v1645, mask1637);
        vector_uint16_t v1646;
        asc_loadalign(v1646, buf1635 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1633 + 0), v1639, v1646, mask1637);
        vector_uint16_t v1647;
        asc_loadalign(v1647, buf1635 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1633 + 0), v1639, v1647, mask1637);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1648 = 0; i1648 < 1; i1648 = (int32_t)((uint32_t)i1648 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1649 = 0; i1649 < arg1634; i1649 = (int32_t)((uint32_t)i1649 + (uint32_t)1)) {
        int32_t t1650 = (int32_t)((uint32_t)i1649 * (uint32_t)128);
        int32_t t1651 = t1650;
        vector_uint16_t v1652;
        asc_loadalign(v1652, buf1633 + t1651);
        int16_t t1653 = (int16_t)t1650;
        vector_uint16_t v1654;
        asc_arange(*(vector_int16_t*)&v1654, static_cast<int16_t>(t1653));
        vector_bool m1655;
        asc_eq_scalar(m1655, v1652, 1, mask1637);
        vector_uint16_t squeezed1656;
        ca_prim::ca_squeeze_store(buf1636 + 0, squeezed1656, _sua_buf1636, v1654, m1655);
    }
    for (int32_t i1657 = 0; i1657 < 1; i1657 = (int32_t)((uint32_t)i1657 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1636 + 0, _sua_buf1636);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(512) inline void dsv41_w9_ca_1_v1_kernel_vf28(__ubuf__ uint16_t* buf1658, __ubuf__ uint16_t* buf1659, __ubuf__ uint16_t* buf1660, __ubuf__ int32_t* buf1661)
{
    uint32_t tid1662 = threadIdx.x;
    int64_t t1663 = tid1662;
    uint16_t ld1664 = buf1658[t1663];
    int16_t bitcast1665 = static_cast<int16_t>(ld1664);
    int32_t t1666 = (int32_t)(uint16_t)bitcast1665;
    int64_t t1667 = (int64_t)(uint16_t)bitcast1665;
    int64_t t1668 = t1667;
    uint16_t ld1669 = buf1659[t1668];
    int16_t bitcast1670 = static_cast<int16_t>(ld1669);
    uint16_t bitcast1671 = static_cast<uint16_t>(bitcast1670);
    buf1660[t1663] = bitcast1671;
    buf1661[t1663] = t1666;
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf29(__ubuf__ uint16_t* buf1672, __ubuf__ uint16_t* buf1673)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1673;
    vector_bool mask1674 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1675 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1676;
    asc_duplicate_scalar(v1676, 0, mask1674);
    vector_uint16_t v1677;
    asc_duplicate_scalar(v1677, -1, mask1674);
    vector_uint16_t iter1678 = v1676;
    vector_uint16_t iter1679 = v1676;
    for (int32_t i1680 = 0; i1680 < 64; i1680 = (int32_t)((uint32_t)i1680 + (uint32_t)1)) {
        int32_t t1681 = i1680 * 256;
        int32_t t1682 = t1681;
        vector_uint16_t v1683;
        asc_loadalign(v1683, buf1672 + t1682);
        int32_t t1684 = t1681 + 128;
        int32_t t1685 = t1684;
        vector_uint16_t v1686;
        asc_loadalign(v1686, buf1672 + t1685);
        vector_uint8_t &r1687 = (vector_uint8_t &)v1683;
        vector_uint8_t &r1688 = (vector_uint8_t &)v1686;
        vector_uint8_t v1689;
        vector_uint8_t v1690;
        asc_deintlv(v1689, v1690, r1687, r1688);
        vector_uint16_t v1691 = iter1678;
        asc_cumulative_histogram_bin0(v1691, v1690, mask1675);
        vector_uint16_t v1692 = iter1679;
        asc_cumulative_histogram_bin1(v1692, v1690, mask1675);
        iter1678 = v1691;
        iter1679 = v1692;
    }
    vector_uint16_t v1693;
    asc_duplicate_scalar(v1693, 15873, mask1674);
    vector_uint16_t v1694;
    asc_arange(*(vector_int16_t*)&v1694, static_cast<int16_t>(0));
    vector_bool m1695;
    asc_ge(m1695, iter1678, v1693, mask1674);
    vector_uint16_t v1696;
    asc_select(v1696, v1694, v1677, m1695);
    vector_uint16_t v1697;
    asc_arange(*(vector_int16_t*)&v1697, static_cast<int16_t>(128));
    vector_bool m1698;
    asc_ge(m1698, iter1679, v1693, mask1674);
    vector_uint16_t v1699;
    asc_select(v1699, v1697, v1677, m1698);
    vector_uint16_t v1700;
    asc_min(v1700, v1696, v1699, mask1674);
    vector_uint16_t v1701;
    asc_reduce_min(v1701, v1700, mask1674);
    vector_uint16_t v1702;
    asc_duplicate(v1702, v1701, mask1674);
    vector_uint16_t iter1703 = v1676;
    vector_uint16_t iter1704 = v1676;
    for (int32_t i1705 = 0; i1705 < 64; i1705 = (int32_t)((uint32_t)i1705 + (uint32_t)1)) {
        int32_t t1706 = i1705 * 256;
        int32_t t1707 = t1706;
        vector_uint16_t v1708;
        asc_loadalign(v1708, buf1672 + t1707);
        int32_t t1709 = t1706 + 128;
        int32_t t1710 = t1709;
        vector_uint16_t v1711;
        asc_loadalign(v1711, buf1672 + t1710);
        vector_uint16_t v1712;
        asc_shiftright_scalar(v1712, v1708, 8, mask1674);
        vector_uint16_t v1713;
        asc_shiftright_scalar(v1713, v1711, 8, mask1674);
        vector_bool m1714;
        asc_lt(m1714, v1712, v1702, mask1674);
        vector_uint16_t v1715;
        asc_select(v1715, v1676, v1708, m1714);
        vector_bool m1716;
        asc_lt(m1716, v1713, v1702, mask1674);
        vector_uint16_t v1717;
        asc_select(v1717, v1676, v1711, m1716);
        vector_bool m1718;
        asc_gt(m1718, v1712, v1702, mask1674);
        vector_uint16_t v1719;
        asc_select(v1719, v1677, v1715, m1718);
        vector_bool m1720;
        asc_gt(m1720, v1713, v1702, mask1674);
        vector_uint16_t v1721;
        asc_select(v1721, v1677, v1717, m1720);
        vector_uint8_t &r1722 = (vector_uint8_t &)v1719;
        vector_uint8_t &r1723 = (vector_uint8_t &)v1721;
        vector_uint8_t v1724;
        vector_uint8_t v1725;
        asc_deintlv(v1724, v1725, r1722, r1723);
        vector_uint16_t v1726 = iter1703;
        asc_cumulative_histogram_bin0(v1726, v1724, mask1675);
        vector_uint16_t v1727 = iter1704;
        asc_cumulative_histogram_bin1(v1727, v1724, mask1675);
        iter1703 = v1726;
        iter1704 = v1727;
    }
    vector_bool m1728;
    asc_ge(m1728, iter1703, v1693, mask1674);
    vector_uint16_t v1729;
    asc_select(v1729, v1694, v1677, m1728);
    vector_bool m1730;
    asc_ge(m1730, iter1704, v1693, mask1674);
    vector_uint16_t v1731;
    asc_select(v1731, v1697, v1677, m1730);
    vector_uint16_t v1732;
    asc_min(v1732, v1729, v1731, mask1674);
    vector_uint16_t v1733;
    asc_reduce_min(v1733, v1732, mask1674);
    vector_uint16_t v1734;
    asc_duplicate(v1734, v1733, mask1674);
    vector_uint16_t v1735;
    asc_shiftleft_scalar(v1735, v1702, 8, mask1674);
    vector_uint16_t v1736;
    asc_add(v1736, v1735, v1734, mask1674);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1737 = 0; i1737 < 128; i1737 = (int32_t)((uint32_t)i1737 + (uint32_t)1)) {
        int32_t t1738 = i1737 * 128;
        int16_t t1739 = (int16_t)t1738;
        vector_uint16_t v1740;
        asc_arange(*(vector_int16_t*)&v1740, static_cast<int16_t>(t1739));
        int32_t t1741 = t1738;
        vector_uint16_t v1742;
        asc_loadalign(v1742, buf1672 + t1741);
        vector_bool m1743;
        asc_gt(m1743, v1742, v1736, mask1674);
        vector_uint16_t squeezed1744;
        ca_prim::ca_squeeze_store(buf1673 + 0, squeezed1744, _sua_buf1673, v1740, m1743);
    }
    for (int32_t i1745 = 0; i1745 < 128; i1745 = (int32_t)((uint32_t)i1745 + (uint32_t)1)) {
        int32_t t1746 = i1745 * 128;
        int16_t t1747 = (int16_t)t1746;
        vector_uint16_t v1748;
        asc_arange(*(vector_int16_t*)&v1748, static_cast<int16_t>(t1747));
        int32_t t1749 = t1746;
        vector_uint16_t v1750;
        asc_loadalign(v1750, buf1672 + t1749);
        vector_bool m1751;
        asc_eq(m1751, v1750, v1736, mask1674);
        vector_uint16_t squeezed1752;
        ca_prim::ca_squeeze_store(buf1673 + 0, squeezed1752, _sua_buf1673, v1748, m1751);
    }
    for (int32_t i1753 = 0; i1753 < 1; i1753 = (int32_t)((uint32_t)i1753 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1673 + 0, _sua_buf1673);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf30(__ubuf__ uint16_t* buf1754, __ubuf__ uint16_t* buf1755, __ubuf__ uint16_t* buf1756)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1756;
    vector_bool mask1757 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1758;
    asc_duplicate_scalar(v1758, 0, mask1757);
    vector_uint16_t v1759;
    asc_duplicate_scalar(v1759, 1, mask1757);
    for (int32_t i1760 = 0; i1760 < 128; i1760 = (int32_t)((uint32_t)i1760 + (uint32_t)1)) {
        int32_t t1761 = i1760 * 128;
        int32_t t1762 = t1761;
        asc_storealign(buf1754 + t1762, v1758, mask1757);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1763 = 0; i1763 < 1; i1763 = (int32_t)((uint32_t)i1763 + (uint32_t)1)) {
        vector_uint16_t v1764;
        asc_loadalign(v1764, buf1755 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1754 + 0), v1759, v1764, mask1757);
        vector_uint16_t v1765;
        asc_loadalign(v1765, buf1755 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1754 + 0), v1759, v1765, mask1757);
        vector_uint16_t v1766;
        asc_loadalign(v1766, buf1755 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1754 + 0), v1759, v1766, mask1757);
        vector_uint16_t v1767;
        asc_loadalign(v1767, buf1755 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1754 + 0), v1759, v1767, mask1757);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1768 = 0; i1768 < 1; i1768 = (int32_t)((uint32_t)i1768 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1769 = 0; i1769 < 128; i1769 = (int32_t)((uint32_t)i1769 + (uint32_t)1)) {
        int32_t t1770 = i1769 * 128;
        int32_t t1771 = t1770;
        vector_uint16_t v1772;
        asc_loadalign(v1772, buf1754 + t1771);
        int16_t t1773 = (int16_t)t1770;
        vector_uint16_t v1774;
        asc_arange(*(vector_int16_t*)&v1774, static_cast<int16_t>(t1773));
        vector_bool m1775;
        asc_eq_scalar(m1775, v1772, 1, mask1757);
        vector_uint16_t squeezed1776;
        ca_prim::ca_squeeze_store(buf1756 + 0, squeezed1776, _sua_buf1756, v1774, m1775);
    }
    for (int32_t i1777 = 0; i1777 < 1; i1777 = (int32_t)((uint32_t)i1777 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1756 + 0, _sua_buf1756);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf31(__ubuf__ uint16_t* buf1778, __ubuf__ uint16_t* buf1779, __ubuf__ uint16_t* buf1780, __ubuf__ int32_t* buf1781)
{
    vector_bool vmask;
    for (int32_t i1782 = 0; i1782 < 1; i1782 = (int32_t)((uint32_t)i1782 + (uint32_t)1)) {
        vector_bool mask1783 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1784 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1785;
        asc_loadalign(v1785, buf1778 + 0);
        vector_uint16_t v1786;
        asc_gather(v1786, (__ubuf__ uint16_t*)(buf1779 + 0), v1785, mask1783);
        asc_storealign(buf1780 + 0, v1786, mask1783);
        vector_uint16_t v1787;
        asc_loadalign(v1787, buf1778 + 128);
        vector_uint16_t v1788;
        asc_gather(v1788, (__ubuf__ uint16_t*)(buf1779 + 0), v1787, mask1783);
        asc_storealign(buf1780 + 128, v1788, mask1783);
        vector_uint16_t v1789;
        asc_loadalign(v1789, buf1778 + 256);
        vector_uint16_t v1790;
        asc_gather(v1790, (__ubuf__ uint16_t*)(buf1779 + 0), v1789, mask1783);
        asc_storealign(buf1780 + 256, v1790, mask1783);
        vector_uint16_t v1791;
        asc_loadalign(v1791, buf1778 + 384);
        vector_uint16_t v1792;
        asc_gather(v1792, (__ubuf__ uint16_t*)(buf1779 + 0), v1791, mask1783);
        asc_storealign(buf1780 + 384, v1792, mask1783);
        vector_uint32_t v1793;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1793, (__ubuf__ uint16_t*) (buf1778 + 0));
        vector_int32_t &r1794 = (vector_int32_t &)v1793;
        asc_storealign(buf1781 + 0, r1794, mask1784);
        vector_uint32_t v1795;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1795, (__ubuf__ uint16_t*) (buf1778 + 64));
        vector_int32_t &r1796 = (vector_int32_t &)v1795;
        asc_storealign(buf1781 + 64, r1796, mask1784);
        vector_uint32_t v1797;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1797, (__ubuf__ uint16_t*) (buf1778 + 128));
        vector_int32_t &r1798 = (vector_int32_t &)v1797;
        asc_storealign(buf1781 + 128, r1798, mask1784);
        vector_uint32_t v1799;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1799, (__ubuf__ uint16_t*) (buf1778 + 192));
        vector_int32_t &r1800 = (vector_int32_t &)v1799;
        asc_storealign(buf1781 + 192, r1800, mask1784);
        vector_uint32_t v1801;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1801, (__ubuf__ uint16_t*) (buf1778 + 256));
        vector_int32_t &r1802 = (vector_int32_t &)v1801;
        asc_storealign(buf1781 + 256, r1802, mask1784);
        vector_uint32_t v1803;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1803, (__ubuf__ uint16_t*) (buf1778 + 320));
        vector_int32_t &r1804 = (vector_int32_t &)v1803;
        asc_storealign(buf1781 + 320, r1804, mask1784);
        vector_uint32_t v1805;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1805, (__ubuf__ uint16_t*) (buf1778 + 384));
        vector_int32_t &r1806 = (vector_int32_t &)v1805;
        asc_storealign(buf1781 + 384, r1806, mask1784);
        vector_uint32_t v1807;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1807, (__ubuf__ uint16_t*) (buf1778 + 448));
        vector_int32_t &r1808 = (vector_int32_t &)v1807;
        asc_storealign(buf1781 + 448, r1808, mask1784);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf32(__ubuf__ uint16_t* buf1809, int32_t arg1810)
{
    vector_bool vmask;
    for (int32_t i1811 = 0; i1811 < 1; i1811 = (int32_t)((uint32_t)i1811 + (uint32_t)1)) {
        vector_bool mask1812 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t v1813;
        asc_duplicate_scalar(v1813, 0, mask1812);
        asc_storealign(buf1809 + arg1810, v1813, mask1812);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf33(__ubuf__ uint16_t* buf1814, __ubuf__ uint16_t* buf1815, __ubuf__ uint16_t* buf1816, int16_t arg1817, __ubuf__ int32_t* buf1818, __ubuf__ int32_t* buf1819, int32_t arg1820, int32_t arg1821)
{
    vector_bool vmask;
    for (int32_t i1822 = 0; i1822 < 1; i1822 = (int32_t)((uint32_t)i1822 + (uint32_t)1)) {
        vector_bool mask1823 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1824 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1825;
        asc_duplicate_scalar(v1825, 0, mask1823);
        vector_int32_t v1826;
        asc_duplicate_scalar(v1826, -1, mask1824);
        vector_uint16_t v1827;
        asc_loadalign(v1827, buf1814 + 0);
        asc_storealign(buf1815 + 0, v1827, mask1823);
        vector_uint16_t v1828;
        asc_arange(*(vector_int16_t*)&v1828, static_cast<int16_t>(0));
        vector_uint16_t v1829;
        asc_loadalign(v1829, buf1816 + 0);
        vector_bool m1830;
        asc_lt_scalar(m1830, v1828, arg1817, mask1823);
        vector_uint16_t v1831;
        asc_select(v1831, v1829, v1825, m1830);
        asc_storealign(buf1815 + 512, v1831, mask1823);
        vector_uint16_t v1832;
        asc_loadalign(v1832, buf1814 + 128);
        asc_storealign(buf1815 + 128, v1832, mask1823);
        vector_uint16_t v1833;
        asc_arange(*(vector_int16_t*)&v1833, static_cast<int16_t>(128));
        vector_uint16_t v1834;
        asc_loadalign(v1834, buf1816 + 128);
        vector_bool m1835;
        asc_lt_scalar(m1835, v1833, arg1817, mask1823);
        vector_uint16_t v1836;
        asc_select(v1836, v1834, v1825, m1835);
        asc_storealign(buf1815 + 640, v1836, mask1823);
        vector_uint16_t v1837;
        asc_loadalign(v1837, buf1814 + 256);
        asc_storealign(buf1815 + 256, v1837, mask1823);
        vector_uint16_t v1838;
        asc_arange(*(vector_int16_t*)&v1838, static_cast<int16_t>(256));
        vector_uint16_t v1839;
        asc_loadalign(v1839, buf1816 + 256);
        vector_bool m1840;
        asc_lt_scalar(m1840, v1838, arg1817, mask1823);
        vector_uint16_t v1841;
        asc_select(v1841, v1839, v1825, m1840);
        asc_storealign(buf1815 + 768, v1841, mask1823);
        vector_uint16_t v1842;
        asc_loadalign(v1842, buf1814 + 384);
        asc_storealign(buf1815 + 384, v1842, mask1823);
        vector_uint16_t v1843;
        asc_arange(*(vector_int16_t*)&v1843, static_cast<int16_t>(384));
        vector_uint16_t v1844;
        asc_loadalign(v1844, buf1816 + 384);
        vector_bool m1845;
        asc_lt_scalar(m1845, v1843, arg1817, mask1823);
        vector_uint16_t v1846;
        asc_select(v1846, v1844, v1825, m1845);
        asc_storealign(buf1815 + 896, v1846, mask1823);
        vector_int32_t v1847;
        asc_loadalign(v1847, buf1818 + 0);
        asc_storealign(buf1819 + 0, v1847, mask1824);
        vector_int32_t v1848;
        asc_arange(v1848, 0);
        vector_int32_t v1849;
        asc_add_scalar(v1849, v1848, arg1820, mask1824);
        vector_bool m1850;
        asc_lt_scalar(m1850, v1848, arg1821, mask1824);
        vector_int32_t v1851;
        asc_select(v1851, v1849, v1826, m1850);
        asc_storealign(buf1819 + 512, v1851, mask1824);
        vector_int32_t v1852;
        asc_loadalign(v1852, buf1818 + 64);
        asc_storealign(buf1819 + 64, v1852, mask1824);
        vector_int32_t v1853;
        asc_arange(v1853, 64);
        vector_int32_t v1854;
        asc_add_scalar(v1854, v1853, arg1820, mask1824);
        vector_bool m1855;
        asc_lt_scalar(m1855, v1853, arg1821, mask1824);
        vector_int32_t v1856;
        asc_select(v1856, v1854, v1826, m1855);
        asc_storealign(buf1819 + 576, v1856, mask1824);
        vector_int32_t v1857;
        asc_loadalign(v1857, buf1818 + 128);
        asc_storealign(buf1819 + 128, v1857, mask1824);
        vector_int32_t v1858;
        asc_arange(v1858, 128);
        vector_int32_t v1859;
        asc_add_scalar(v1859, v1858, arg1820, mask1824);
        vector_bool m1860;
        asc_lt_scalar(m1860, v1858, arg1821, mask1824);
        vector_int32_t v1861;
        asc_select(v1861, v1859, v1826, m1860);
        asc_storealign(buf1819 + 640, v1861, mask1824);
        vector_int32_t v1862;
        asc_loadalign(v1862, buf1818 + 192);
        asc_storealign(buf1819 + 192, v1862, mask1824);
        vector_int32_t v1863;
        asc_arange(v1863, 192);
        vector_int32_t v1864;
        asc_add_scalar(v1864, v1863, arg1820, mask1824);
        vector_bool m1865;
        asc_lt_scalar(m1865, v1863, arg1821, mask1824);
        vector_int32_t v1866;
        asc_select(v1866, v1864, v1826, m1865);
        asc_storealign(buf1819 + 704, v1866, mask1824);
        vector_int32_t v1867;
        asc_loadalign(v1867, buf1818 + 256);
        asc_storealign(buf1819 + 256, v1867, mask1824);
        vector_int32_t v1868;
        asc_arange(v1868, 256);
        vector_int32_t v1869;
        asc_add_scalar(v1869, v1868, arg1820, mask1824);
        vector_bool m1870;
        asc_lt_scalar(m1870, v1868, arg1821, mask1824);
        vector_int32_t v1871;
        asc_select(v1871, v1869, v1826, m1870);
        asc_storealign(buf1819 + 768, v1871, mask1824);
        vector_int32_t v1872;
        asc_loadalign(v1872, buf1818 + 320);
        asc_storealign(buf1819 + 320, v1872, mask1824);
        vector_int32_t v1873;
        asc_arange(v1873, 320);
        vector_int32_t v1874;
        asc_add_scalar(v1874, v1873, arg1820, mask1824);
        vector_bool m1875;
        asc_lt_scalar(m1875, v1873, arg1821, mask1824);
        vector_int32_t v1876;
        asc_select(v1876, v1874, v1826, m1875);
        asc_storealign(buf1819 + 832, v1876, mask1824);
        vector_int32_t v1877;
        asc_loadalign(v1877, buf1818 + 384);
        asc_storealign(buf1819 + 384, v1877, mask1824);
        vector_int32_t v1878;
        asc_arange(v1878, 384);
        vector_int32_t v1879;
        asc_add_scalar(v1879, v1878, arg1820, mask1824);
        vector_bool m1880;
        asc_lt_scalar(m1880, v1878, arg1821, mask1824);
        vector_int32_t v1881;
        asc_select(v1881, v1879, v1826, m1880);
        asc_storealign(buf1819 + 896, v1881, mask1824);
        vector_int32_t v1882;
        asc_loadalign(v1882, buf1818 + 448);
        asc_storealign(buf1819 + 448, v1882, mask1824);
        vector_int32_t v1883;
        asc_arange(v1883, 448);
        vector_int32_t v1884;
        asc_add_scalar(v1884, v1883, arg1820, mask1824);
        vector_bool m1885;
        asc_lt_scalar(m1885, v1883, arg1821, mask1824);
        vector_int32_t v1886;
        asc_select(v1886, v1884, v1826, m1885);
        asc_storealign(buf1819 + 960, v1886, mask1824);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf34(__ubuf__ uint16_t* buf1887, int32_t arg1888, int16_t arg1889, __ubuf__ uint16_t* buf1890, int32_t arg1891)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1890;
    vector_bool mask1892 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1893 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1894;
    asc_duplicate_scalar(v1894, 0, mask1892);
    vector_uint16_t v1895;
    asc_duplicate_scalar(v1895, -1, mask1892);
    vector_uint16_t iter1896 = v1894;
    vector_uint16_t iter1897 = v1894;
    for (int32_t i1898 = 0; i1898 < arg1888; i1898 = (int32_t)((uint32_t)i1898 + (uint32_t)1)) {
        int32_t t1899 = (int32_t)((uint32_t)i1898 * (uint32_t)256);
        int32_t t1900 = t1899;
        vector_uint16_t v1901;
        asc_loadalign(v1901, buf1887 + t1900);
        int32_t t1902 = (int32_t)((uint32_t)t1899 + (uint32_t)128);
        int32_t t1903 = t1902;
        vector_uint16_t v1904;
        asc_loadalign(v1904, buf1887 + t1903);
        vector_uint8_t &r1905 = (vector_uint8_t &)v1901;
        vector_uint8_t &r1906 = (vector_uint8_t &)v1904;
        vector_uint8_t v1907;
        vector_uint8_t v1908;
        asc_deintlv(v1907, v1908, r1905, r1906);
        vector_uint16_t v1909 = iter1896;
        asc_cumulative_histogram_bin0(v1909, v1908, mask1893);
        vector_uint16_t v1910 = iter1897;
        asc_cumulative_histogram_bin1(v1910, v1908, mask1893);
        iter1896 = v1909;
        iter1897 = v1910;
    }
    vector_uint16_t v1911;
    asc_duplicate_scalar(v1911, arg1889, mask1892);
    vector_uint16_t v1912;
    asc_arange(*(vector_int16_t*)&v1912, static_cast<int16_t>(0));
    vector_bool m1913;
    asc_ge(m1913, iter1896, v1911, mask1892);
    vector_uint16_t v1914;
    asc_select(v1914, v1912, v1895, m1913);
    vector_uint16_t v1915;
    asc_arange(*(vector_int16_t*)&v1915, static_cast<int16_t>(128));
    vector_bool m1916;
    asc_ge(m1916, iter1897, v1911, mask1892);
    vector_uint16_t v1917;
    asc_select(v1917, v1915, v1895, m1916);
    vector_uint16_t v1918;
    asc_min(v1918, v1914, v1917, mask1892);
    vector_uint16_t v1919;
    asc_reduce_min(v1919, v1918, mask1892);
    vector_uint16_t v1920;
    asc_duplicate(v1920, v1919, mask1892);
    vector_uint16_t iter1921 = v1894;
    vector_uint16_t iter1922 = v1894;
    for (int32_t i1923 = 0; i1923 < arg1888; i1923 = (int32_t)((uint32_t)i1923 + (uint32_t)1)) {
        int32_t t1924 = (int32_t)((uint32_t)i1923 * (uint32_t)256);
        int32_t t1925 = t1924;
        vector_uint16_t v1926;
        asc_loadalign(v1926, buf1887 + t1925);
        int32_t t1927 = (int32_t)((uint32_t)t1924 + (uint32_t)128);
        int32_t t1928 = t1927;
        vector_uint16_t v1929;
        asc_loadalign(v1929, buf1887 + t1928);
        vector_uint16_t v1930;
        asc_shiftright_scalar(v1930, v1926, 8, mask1892);
        vector_uint16_t v1931;
        asc_shiftright_scalar(v1931, v1929, 8, mask1892);
        vector_bool m1932;
        asc_lt(m1932, v1930, v1920, mask1892);
        vector_uint16_t v1933;
        asc_select(v1933, v1894, v1926, m1932);
        vector_bool m1934;
        asc_lt(m1934, v1931, v1920, mask1892);
        vector_uint16_t v1935;
        asc_select(v1935, v1894, v1929, m1934);
        vector_bool m1936;
        asc_gt(m1936, v1930, v1920, mask1892);
        vector_uint16_t v1937;
        asc_select(v1937, v1895, v1933, m1936);
        vector_bool m1938;
        asc_gt(m1938, v1931, v1920, mask1892);
        vector_uint16_t v1939;
        asc_select(v1939, v1895, v1935, m1938);
        vector_uint8_t &r1940 = (vector_uint8_t &)v1937;
        vector_uint8_t &r1941 = (vector_uint8_t &)v1939;
        vector_uint8_t v1942;
        vector_uint8_t v1943;
        asc_deintlv(v1942, v1943, r1940, r1941);
        vector_uint16_t v1944 = iter1921;
        asc_cumulative_histogram_bin0(v1944, v1942, mask1893);
        vector_uint16_t v1945 = iter1922;
        asc_cumulative_histogram_bin1(v1945, v1942, mask1893);
        iter1921 = v1944;
        iter1922 = v1945;
    }
    vector_bool m1946;
    asc_ge(m1946, iter1921, v1911, mask1892);
    vector_uint16_t v1947;
    asc_select(v1947, v1912, v1895, m1946);
    vector_bool m1948;
    asc_ge(m1948, iter1922, v1911, mask1892);
    vector_uint16_t v1949;
    asc_select(v1949, v1915, v1895, m1948);
    vector_uint16_t v1950;
    asc_min(v1950, v1947, v1949, mask1892);
    vector_uint16_t v1951;
    asc_reduce_min(v1951, v1950, mask1892);
    vector_uint16_t v1952;
    asc_duplicate(v1952, v1951, mask1892);
    vector_uint16_t v1953;
    asc_shiftleft_scalar(v1953, v1920, 8, mask1892);
    vector_uint16_t v1954;
    asc_add(v1954, v1953, v1952, mask1892);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1955 = 0; i1955 < arg1891; i1955 = (int32_t)((uint32_t)i1955 + (uint32_t)1)) {
        int32_t t1956 = (int32_t)((uint32_t)i1955 * (uint32_t)128);
        int16_t t1957 = (int16_t)t1956;
        vector_uint16_t v1958;
        asc_arange(*(vector_int16_t*)&v1958, static_cast<int16_t>(t1957));
        int32_t t1959 = t1956;
        vector_uint16_t v1960;
        asc_loadalign(v1960, buf1887 + t1959);
        vector_bool m1961;
        asc_gt(m1961, v1960, v1954, mask1892);
        vector_uint16_t squeezed1962;
        ca_prim::ca_squeeze_store(buf1890 + 0, squeezed1962, _sua_buf1890, v1958, m1961);
    }
    for (int32_t i1963 = 0; i1963 < arg1891; i1963 = (int32_t)((uint32_t)i1963 + (uint32_t)1)) {
        int32_t t1964 = (int32_t)((uint32_t)i1963 * (uint32_t)128);
        int16_t t1965 = (int16_t)t1964;
        vector_uint16_t v1966;
        asc_arange(*(vector_int16_t*)&v1966, static_cast<int16_t>(t1965));
        int32_t t1967 = t1964;
        vector_uint16_t v1968;
        asc_loadalign(v1968, buf1887 + t1967);
        vector_bool m1969;
        asc_eq(m1969, v1968, v1954, mask1892);
        vector_uint16_t squeezed1970;
        ca_prim::ca_squeeze_store(buf1890 + 0, squeezed1970, _sua_buf1890, v1966, m1969);
    }
    for (int32_t i1971 = 0; i1971 < 1; i1971 = (int32_t)((uint32_t)i1971 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1890 + 0, _sua_buf1890);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf35(__ubuf__ uint16_t* buf1972, int32_t arg1973, __ubuf__ uint16_t* buf1974, __ubuf__ uint16_t* buf1975)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1975;
    vector_bool mask1976 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1977;
    asc_duplicate_scalar(v1977, 0, mask1976);
    vector_uint16_t v1978;
    asc_duplicate_scalar(v1978, 1, mask1976);
    for (int32_t i1979 = 0; i1979 < arg1973; i1979 = (int32_t)((uint32_t)i1979 + (uint32_t)1)) {
        int32_t t1980 = (int32_t)((uint32_t)i1979 * (uint32_t)128);
        int32_t t1981 = t1980;
        asc_storealign(buf1972 + t1981, v1977, mask1976);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1982 = 0; i1982 < 1; i1982 = (int32_t)((uint32_t)i1982 + (uint32_t)1)) {
        vector_uint16_t v1983;
        asc_loadalign(v1983, buf1974 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1972 + 0), v1978, v1983, mask1976);
        vector_uint16_t v1984;
        asc_loadalign(v1984, buf1974 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1972 + 0), v1978, v1984, mask1976);
        vector_uint16_t v1985;
        asc_loadalign(v1985, buf1974 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1972 + 0), v1978, v1985, mask1976);
        vector_uint16_t v1986;
        asc_loadalign(v1986, buf1974 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1972 + 0), v1978, v1986, mask1976);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1987 = 0; i1987 < 1; i1987 = (int32_t)((uint32_t)i1987 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1988 = 0; i1988 < arg1973; i1988 = (int32_t)((uint32_t)i1988 + (uint32_t)1)) {
        int32_t t1989 = (int32_t)((uint32_t)i1988 * (uint32_t)128);
        int32_t t1990 = t1989;
        vector_uint16_t v1991;
        asc_loadalign(v1991, buf1972 + t1990);
        int16_t t1992 = (int16_t)t1989;
        vector_uint16_t v1993;
        asc_arange(*(vector_int16_t*)&v1993, static_cast<int16_t>(t1992));
        vector_bool m1994;
        asc_eq_scalar(m1994, v1991, 1, mask1976);
        vector_uint16_t squeezed1995;
        ca_prim::ca_squeeze_store(buf1975 + 0, squeezed1995, _sua_buf1975, v1993, m1994);
    }
    for (int32_t i1996 = 0; i1996 < 1; i1996 = (int32_t)((uint32_t)i1996 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1975 + 0, _sua_buf1975);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf36(__ubuf__ uint16_t* buf1997, __ubuf__ uint16_t* buf1998, __ubuf__ uint16_t* buf1999, __ubuf__ uint16_t* buf2000, __ubuf__ int32_t* buf2001, __ubuf__ int32_t* buf2002, int32_t arg2003)
{
    vector_bool vmask;
    for (int32_t i2004 = 0; i2004 < 1; i2004 = (int32_t)((uint32_t)i2004 + (uint32_t)1)) {
        vector_bool mask2005 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask2006 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v2007;
        asc_loadalign(v2007, buf1997 + 0);
        asc_storealign(buf1998 + 0, v2007, mask2005);
        vector_uint16_t v2008;
        asc_loadalign(v2008, buf1999 + 0);
        vector_uint16_t v2009;
        asc_gather(v2009, (__ubuf__ uint16_t*)(buf2000 + 0), v2008, mask2005);
        asc_storealign(buf1998 + 512, v2009, mask2005);
        vector_uint16_t v2010;
        asc_loadalign(v2010, buf1997 + 128);
        asc_storealign(buf1998 + 128, v2010, mask2005);
        vector_uint16_t v2011;
        asc_loadalign(v2011, buf1999 + 128);
        vector_uint16_t v2012;
        asc_gather(v2012, (__ubuf__ uint16_t*)(buf2000 + 0), v2011, mask2005);
        asc_storealign(buf1998 + 640, v2012, mask2005);
        vector_uint16_t v2013;
        asc_loadalign(v2013, buf1997 + 256);
        asc_storealign(buf1998 + 256, v2013, mask2005);
        vector_uint16_t v2014;
        asc_loadalign(v2014, buf1999 + 256);
        vector_uint16_t v2015;
        asc_gather(v2015, (__ubuf__ uint16_t*)(buf2000 + 0), v2014, mask2005);
        asc_storealign(buf1998 + 768, v2015, mask2005);
        vector_uint16_t v2016;
        asc_loadalign(v2016, buf1997 + 384);
        asc_storealign(buf1998 + 384, v2016, mask2005);
        vector_uint16_t v2017;
        asc_loadalign(v2017, buf1999 + 384);
        vector_uint16_t v2018;
        asc_gather(v2018, (__ubuf__ uint16_t*)(buf2000 + 0), v2017, mask2005);
        asc_storealign(buf1998 + 896, v2018, mask2005);
        vector_int32_t v2019;
        asc_loadalign(v2019, buf2001 + 0);
        asc_storealign(buf2002 + 0, v2019, mask2006);
        vector_uint32_t v2020;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2020, (__ubuf__ uint16_t*) (buf1999 + 0));
        vector_int32_t &r2021 = (vector_int32_t &)v2020;
        vector_int32_t v2022;
        asc_add_scalar(v2022, r2021, arg2003, mask2006);
        asc_storealign(buf2002 + 512, v2022, mask2006);
        vector_int32_t v2023;
        asc_loadalign(v2023, buf2001 + 64);
        asc_storealign(buf2002 + 64, v2023, mask2006);
        vector_uint32_t v2024;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2024, (__ubuf__ uint16_t*) (buf1999 + 64));
        vector_int32_t &r2025 = (vector_int32_t &)v2024;
        vector_int32_t v2026;
        asc_add_scalar(v2026, r2025, arg2003, mask2006);
        asc_storealign(buf2002 + 576, v2026, mask2006);
        vector_int32_t v2027;
        asc_loadalign(v2027, buf2001 + 128);
        asc_storealign(buf2002 + 128, v2027, mask2006);
        vector_uint32_t v2028;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2028, (__ubuf__ uint16_t*) (buf1999 + 128));
        vector_int32_t &r2029 = (vector_int32_t &)v2028;
        vector_int32_t v2030;
        asc_add_scalar(v2030, r2029, arg2003, mask2006);
        asc_storealign(buf2002 + 640, v2030, mask2006);
        vector_int32_t v2031;
        asc_loadalign(v2031, buf2001 + 192);
        asc_storealign(buf2002 + 192, v2031, mask2006);
        vector_uint32_t v2032;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2032, (__ubuf__ uint16_t*) (buf1999 + 192));
        vector_int32_t &r2033 = (vector_int32_t &)v2032;
        vector_int32_t v2034;
        asc_add_scalar(v2034, r2033, arg2003, mask2006);
        asc_storealign(buf2002 + 704, v2034, mask2006);
        vector_int32_t v2035;
        asc_loadalign(v2035, buf2001 + 256);
        asc_storealign(buf2002 + 256, v2035, mask2006);
        vector_uint32_t v2036;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2036, (__ubuf__ uint16_t*) (buf1999 + 256));
        vector_int32_t &r2037 = (vector_int32_t &)v2036;
        vector_int32_t v2038;
        asc_add_scalar(v2038, r2037, arg2003, mask2006);
        asc_storealign(buf2002 + 768, v2038, mask2006);
        vector_int32_t v2039;
        asc_loadalign(v2039, buf2001 + 320);
        asc_storealign(buf2002 + 320, v2039, mask2006);
        vector_uint32_t v2040;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2040, (__ubuf__ uint16_t*) (buf1999 + 320));
        vector_int32_t &r2041 = (vector_int32_t &)v2040;
        vector_int32_t v2042;
        asc_add_scalar(v2042, r2041, arg2003, mask2006);
        asc_storealign(buf2002 + 832, v2042, mask2006);
        vector_int32_t v2043;
        asc_loadalign(v2043, buf2001 + 384);
        asc_storealign(buf2002 + 384, v2043, mask2006);
        vector_uint32_t v2044;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2044, (__ubuf__ uint16_t*) (buf1999 + 384));
        vector_int32_t &r2045 = (vector_int32_t &)v2044;
        vector_int32_t v2046;
        asc_add_scalar(v2046, r2045, arg2003, mask2006);
        asc_storealign(buf2002 + 896, v2046, mask2006);
        vector_int32_t v2047;
        asc_loadalign(v2047, buf2001 + 448);
        asc_storealign(buf2002 + 448, v2047, mask2006);
        vector_uint32_t v2048;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2048, (__ubuf__ uint16_t*) (buf1999 + 448));
        vector_int32_t &r2049 = (vector_int32_t &)v2048;
        vector_int32_t v2050;
        asc_add_scalar(v2050, r2049, arg2003, mask2006);
        asc_storealign(buf2002 + 960, v2050, mask2006);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf37(__ubuf__ uint16_t* buf2051, __ubuf__ uint16_t* buf2052)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2052;
    vector_bool mask2053 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask2054 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v2055;
    asc_duplicate_scalar(v2055, 0, mask2053);
    vector_uint16_t v2056;
    asc_duplicate_scalar(v2056, -1, mask2053);
    vector_uint16_t iter2057 = v2055;
    vector_uint16_t iter2058 = v2055;
    for (int32_t i2059 = 0; i2059 < 4; i2059 = (int32_t)((uint32_t)i2059 + (uint32_t)1)) {
        int32_t t2060 = i2059 * 256;
        int32_t t2061 = t2060;
        vector_uint16_t v2062;
        asc_loadalign(v2062, buf2051 + t2061);
        int32_t t2063 = t2060 + 128;
        int32_t t2064 = t2063;
        vector_uint16_t v2065;
        asc_loadalign(v2065, buf2051 + t2064);
        vector_uint8_t &r2066 = (vector_uint8_t &)v2062;
        vector_uint8_t &r2067 = (vector_uint8_t &)v2065;
        vector_uint8_t v2068;
        vector_uint8_t v2069;
        asc_deintlv(v2068, v2069, r2066, r2067);
        vector_uint16_t v2070 = iter2057;
        asc_cumulative_histogram_bin0(v2070, v2069, mask2054);
        vector_uint16_t v2071 = iter2058;
        asc_cumulative_histogram_bin1(v2071, v2069, mask2054);
        iter2057 = v2070;
        iter2058 = v2071;
    }
    vector_uint16_t v2072;
    asc_duplicate_scalar(v2072, 513, mask2053);
    vector_uint16_t v2073;
    asc_arange(*(vector_int16_t*)&v2073, static_cast<int16_t>(0));
    vector_bool m2074;
    asc_ge(m2074, iter2057, v2072, mask2053);
    vector_uint16_t v2075;
    asc_select(v2075, v2073, v2056, m2074);
    vector_uint16_t v2076;
    asc_arange(*(vector_int16_t*)&v2076, static_cast<int16_t>(128));
    vector_bool m2077;
    asc_ge(m2077, iter2058, v2072, mask2053);
    vector_uint16_t v2078;
    asc_select(v2078, v2076, v2056, m2077);
    vector_uint16_t v2079;
    asc_min(v2079, v2075, v2078, mask2053);
    vector_uint16_t v2080;
    asc_reduce_min(v2080, v2079, mask2053);
    vector_uint16_t v2081;
    asc_duplicate(v2081, v2080, mask2053);
    vector_uint16_t iter2082 = v2055;
    vector_uint16_t iter2083 = v2055;
    for (int32_t i2084 = 0; i2084 < 4; i2084 = (int32_t)((uint32_t)i2084 + (uint32_t)1)) {
        int32_t t2085 = i2084 * 256;
        int32_t t2086 = t2085;
        vector_uint16_t v2087;
        asc_loadalign(v2087, buf2051 + t2086);
        int32_t t2088 = t2085 + 128;
        int32_t t2089 = t2088;
        vector_uint16_t v2090;
        asc_loadalign(v2090, buf2051 + t2089);
        vector_uint16_t v2091;
        asc_shiftright_scalar(v2091, v2087, 8, mask2053);
        vector_uint16_t v2092;
        asc_shiftright_scalar(v2092, v2090, 8, mask2053);
        vector_bool m2093;
        asc_lt(m2093, v2091, v2081, mask2053);
        vector_uint16_t v2094;
        asc_select(v2094, v2055, v2087, m2093);
        vector_bool m2095;
        asc_lt(m2095, v2092, v2081, mask2053);
        vector_uint16_t v2096;
        asc_select(v2096, v2055, v2090, m2095);
        vector_bool m2097;
        asc_gt(m2097, v2091, v2081, mask2053);
        vector_uint16_t v2098;
        asc_select(v2098, v2056, v2094, m2097);
        vector_bool m2099;
        asc_gt(m2099, v2092, v2081, mask2053);
        vector_uint16_t v2100;
        asc_select(v2100, v2056, v2096, m2099);
        vector_uint8_t &r2101 = (vector_uint8_t &)v2098;
        vector_uint8_t &r2102 = (vector_uint8_t &)v2100;
        vector_uint8_t v2103;
        vector_uint8_t v2104;
        asc_deintlv(v2103, v2104, r2101, r2102);
        vector_uint16_t v2105 = iter2082;
        asc_cumulative_histogram_bin0(v2105, v2103, mask2054);
        vector_uint16_t v2106 = iter2083;
        asc_cumulative_histogram_bin1(v2106, v2103, mask2054);
        iter2082 = v2105;
        iter2083 = v2106;
    }
    vector_bool m2107;
    asc_ge(m2107, iter2082, v2072, mask2053);
    vector_uint16_t v2108;
    asc_select(v2108, v2073, v2056, m2107);
    vector_bool m2109;
    asc_ge(m2109, iter2083, v2072, mask2053);
    vector_uint16_t v2110;
    asc_select(v2110, v2076, v2056, m2109);
    vector_uint16_t v2111;
    asc_min(v2111, v2108, v2110, mask2053);
    vector_uint16_t v2112;
    asc_reduce_min(v2112, v2111, mask2053);
    vector_uint16_t v2113;
    asc_duplicate(v2113, v2112, mask2053);
    vector_uint16_t v2114;
    asc_shiftleft_scalar(v2114, v2081, 8, mask2053);
    vector_uint16_t v2115;
    asc_add(v2115, v2114, v2113, mask2053);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i2116 = 0; i2116 < 8; i2116 = (int32_t)((uint32_t)i2116 + (uint32_t)1)) {
        int32_t t2117 = i2116 * 128;
        int16_t t2118 = (int16_t)t2117;
        vector_uint16_t v2119;
        asc_arange(*(vector_int16_t*)&v2119, static_cast<int16_t>(t2118));
        int32_t t2120 = t2117;
        vector_uint16_t v2121;
        asc_loadalign(v2121, buf2051 + t2120);
        vector_bool m2122;
        asc_gt(m2122, v2121, v2115, mask2053);
        vector_uint16_t squeezed2123;
        ca_prim::ca_squeeze_store(buf2052 + 0, squeezed2123, _sua_buf2052, v2119, m2122);
    }
    for (int32_t i2124 = 0; i2124 < 8; i2124 = (int32_t)((uint32_t)i2124 + (uint32_t)1)) {
        int32_t t2125 = i2124 * 128;
        int16_t t2126 = (int16_t)t2125;
        vector_uint16_t v2127;
        asc_arange(*(vector_int16_t*)&v2127, static_cast<int16_t>(t2126));
        int32_t t2128 = t2125;
        vector_uint16_t v2129;
        asc_loadalign(v2129, buf2051 + t2128);
        vector_bool m2130;
        asc_eq(m2130, v2129, v2115, mask2053);
        vector_uint16_t squeezed2131;
        ca_prim::ca_squeeze_store(buf2052 + 0, squeezed2131, _sua_buf2052, v2127, m2130);
    }
    for (int32_t i2132 = 0; i2132 < 1; i2132 = (int32_t)((uint32_t)i2132 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2052 + 0, _sua_buf2052);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf38(__ubuf__ uint16_t* buf2133, __ubuf__ uint16_t* buf2134, __ubuf__ uint16_t* buf2135)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2135;
    vector_bool mask2136 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v2137;
    asc_duplicate_scalar(v2137, 0, mask2136);
    vector_uint16_t v2138;
    asc_duplicate_scalar(v2138, 1, mask2136);
    for (int32_t i2139 = 0; i2139 < 8; i2139 = (int32_t)((uint32_t)i2139 + (uint32_t)1)) {
        int32_t t2140 = i2139 * 128;
        int32_t t2141 = t2140;
        asc_storealign(buf2133 + t2141, v2137, mask2136);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2142 = 0; i2142 < 1; i2142 = (int32_t)((uint32_t)i2142 + (uint32_t)1)) {
        vector_uint16_t v2143;
        asc_loadalign(v2143, buf2134 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf2133 + 0), v2138, v2143, mask2136);
        vector_uint16_t v2144;
        asc_loadalign(v2144, buf2134 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf2133 + 0), v2138, v2144, mask2136);
        vector_uint16_t v2145;
        asc_loadalign(v2145, buf2134 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf2133 + 0), v2138, v2145, mask2136);
        vector_uint16_t v2146;
        asc_loadalign(v2146, buf2134 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf2133 + 0), v2138, v2146, mask2136);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2147 = 0; i2147 < 1; i2147 = (int32_t)((uint32_t)i2147 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i2148 = 0; i2148 < 8; i2148 = (int32_t)((uint32_t)i2148 + (uint32_t)1)) {
        int32_t t2149 = i2148 * 128;
        int32_t t2150 = t2149;
        vector_uint16_t v2151;
        asc_loadalign(v2151, buf2133 + t2150);
        int16_t t2152 = (int16_t)t2149;
        vector_uint16_t v2153;
        asc_arange(*(vector_int16_t*)&v2153, static_cast<int16_t>(t2152));
        vector_bool m2154;
        asc_eq_scalar(m2154, v2151, 1, mask2136);
        vector_uint16_t squeezed2155;
        ca_prim::ca_squeeze_store(buf2135 + 0, squeezed2155, _sua_buf2135, v2153, m2154);
    }
    for (int32_t i2156 = 0; i2156 < 1; i2156 = (int32_t)((uint32_t)i2156 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2135 + 0, _sua_buf2135);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf39(__ubuf__ uint16_t* buf2157, __ubuf__ uint16_t* buf2158, __ubuf__ uint16_t* buf2159, __ubuf__ int32_t* buf2160, __ubuf__ int32_t* buf2161)
{
    vector_bool vmask;
    for (int32_t i2162 = 0; i2162 < 1; i2162 = (int32_t)((uint32_t)i2162 + (uint32_t)1)) {
        vector_bool mask2163 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask2164 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v2165;
        asc_loadalign(v2165, buf2157 + 0);
        vector_uint16_t v2166;
        asc_gather(v2166, (__ubuf__ uint16_t*)(buf2158 + 0), v2165, mask2163);
        asc_storealign(buf2159 + 0, v2166, mask2163);
        vector_uint16_t v2167;
        asc_loadalign(v2167, buf2157 + 128);
        vector_uint16_t v2168;
        asc_gather(v2168, (__ubuf__ uint16_t*)(buf2158 + 0), v2167, mask2163);
        asc_storealign(buf2159 + 128, v2168, mask2163);
        vector_uint16_t v2169;
        asc_loadalign(v2169, buf2157 + 256);
        vector_uint16_t v2170;
        asc_gather(v2170, (__ubuf__ uint16_t*)(buf2158 + 0), v2169, mask2163);
        asc_storealign(buf2159 + 256, v2170, mask2163);
        vector_uint16_t v2171;
        asc_loadalign(v2171, buf2157 + 384);
        vector_uint16_t v2172;
        asc_gather(v2172, (__ubuf__ uint16_t*)(buf2158 + 0), v2171, mask2163);
        asc_storealign(buf2159 + 384, v2172, mask2163);
        vector_uint32_t v2173;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2173, (__ubuf__ uint16_t*) (buf2157 + 0));
        vector_uint32_t &r2174 = (vector_uint32_t &)v2173;
        vector_int32_t v2175;
        asc_gather(v2175, (__ubuf__ int32_t*)(buf2160 + 0), r2174, mask2164);
        asc_storealign(buf2161 + 0, v2175, mask2164);
        vector_uint32_t v2176;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2176, (__ubuf__ uint16_t*) (buf2157 + 64));
        vector_uint32_t &r2177 = (vector_uint32_t &)v2176;
        vector_int32_t v2178;
        asc_gather(v2178, (__ubuf__ int32_t*)(buf2160 + 0), r2177, mask2164);
        asc_storealign(buf2161 + 64, v2178, mask2164);
        vector_uint32_t v2179;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2179, (__ubuf__ uint16_t*) (buf2157 + 128));
        vector_uint32_t &r2180 = (vector_uint32_t &)v2179;
        vector_int32_t v2181;
        asc_gather(v2181, (__ubuf__ int32_t*)(buf2160 + 0), r2180, mask2164);
        asc_storealign(buf2161 + 128, v2181, mask2164);
        vector_uint32_t v2182;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2182, (__ubuf__ uint16_t*) (buf2157 + 192));
        vector_uint32_t &r2183 = (vector_uint32_t &)v2182;
        vector_int32_t v2184;
        asc_gather(v2184, (__ubuf__ int32_t*)(buf2160 + 0), r2183, mask2164);
        asc_storealign(buf2161 + 192, v2184, mask2164);
        vector_uint32_t v2185;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2185, (__ubuf__ uint16_t*) (buf2157 + 256));
        vector_uint32_t &r2186 = (vector_uint32_t &)v2185;
        vector_int32_t v2187;
        asc_gather(v2187, (__ubuf__ int32_t*)(buf2160 + 0), r2186, mask2164);
        asc_storealign(buf2161 + 256, v2187, mask2164);
        vector_uint32_t v2188;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2188, (__ubuf__ uint16_t*) (buf2157 + 320));
        vector_uint32_t &r2189 = (vector_uint32_t &)v2188;
        vector_int32_t v2190;
        asc_gather(v2190, (__ubuf__ int32_t*)(buf2160 + 0), r2189, mask2164);
        asc_storealign(buf2161 + 320, v2190, mask2164);
        vector_uint32_t v2191;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2191, (__ubuf__ uint16_t*) (buf2157 + 384));
        vector_uint32_t &r2192 = (vector_uint32_t &)v2191;
        vector_int32_t v2193;
        asc_gather(v2193, (__ubuf__ int32_t*)(buf2160 + 0), r2192, mask2164);
        asc_storealign(buf2161 + 384, v2193, mask2164);
        vector_uint32_t v2194;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2194, (__ubuf__ uint16_t*) (buf2157 + 448));
        vector_uint32_t &r2195 = (vector_uint32_t &)v2194;
        vector_int32_t v2196;
        asc_gather(v2196, (__ubuf__ int32_t*)(buf2160 + 0), r2195, mask2164);
        asc_storealign(buf2161 + 448, v2196, mask2164);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(256) inline void dsv41_w9_ca_1_v1_kernel_vf40(int32_t arg2197, int32_t arg2198, __ubuf__ uint16_t* buf2199)
{
    uint32_t tid2200 = threadIdx.x;
    int32_t t2201 = (int32_t)((uint32_t)arg2197 + (uint32_t)tid2200);
    bool cmp2202 = t2201 < arg2198;
    if (cmp2202) {
        uint16_t bitcast2203 = static_cast<uint16_t>(0);
        int64_t t2204 = t2201;
        buf2199[t2204] = bitcast2203;
    }
}

__simt_vf__ __launch_bounds__(512) inline void dsv41_w9_ca_1_v1_kernel_vf41(int32_t arg2205, __ubuf__ uint16_t* buf2206, __ubuf__ uint16_t* buf2207, __ubuf__ uint16_t* buf2208)
{
    uint32_t tid2209 = threadIdx.x;
    bool cmp2210 = tid2209 < arg2205;
    if (cmp2210) {
        int64_t t2211 = tid2209;
        uint16_t ld2212 = buf2206[t2211];
        int16_t bitcast2213 = static_cast<int16_t>(ld2212);
        uint16_t bitcast2214 = static_cast<uint16_t>(bitcast2213);
        buf2207[t2211] = bitcast2214;
        int16_t t2215 = (int16_t)tid2209;
        uint16_t bitcast2216 = static_cast<uint16_t>(t2215);
        buf2208[t2211] = bitcast2216;
    } else {
        uint16_t bitcast2217 = static_cast<uint16_t>(0);
        int64_t t2218 = tid2209;
        buf2207[t2218] = bitcast2217;
        uint16_t bitcast2219 = static_cast<uint16_t>(-1);
        buf2208[t2218] = bitcast2219;
    }
    int32_t t2220 = (int32_t)((uint32_t)tid2209 + (uint32_t)512);
    bool cmp2221 = t2220 < arg2205;
    if (cmp2221) {
        int64_t t2222 = t2220;
        uint16_t ld2223 = buf2206[t2222];
        int16_t bitcast2224 = static_cast<int16_t>(ld2223);
        uint16_t bitcast2225 = static_cast<uint16_t>(bitcast2224);
        buf2207[t2222] = bitcast2225;
        int16_t t2226 = (int16_t)t2220;
        uint16_t bitcast2227 = static_cast<uint16_t>(t2226);
        buf2208[t2222] = bitcast2227;
    } else {
        uint16_t bitcast2228 = static_cast<uint16_t>(0);
        int64_t t2229 = t2220;
        buf2207[t2229] = bitcast2228;
        uint16_t bitcast2230 = static_cast<uint16_t>(-1);
        buf2208[t2229] = bitcast2230;
    }
    int32_t t2231 = (int32_t)((uint32_t)tid2209 + (uint32_t)1024);
    bool cmp2232 = t2231 < arg2205;
    if (cmp2232) {
        int64_t t2233 = t2231;
        uint16_t ld2234 = buf2206[t2233];
        int16_t bitcast2235 = static_cast<int16_t>(ld2234);
        uint16_t bitcast2236 = static_cast<uint16_t>(bitcast2235);
        buf2207[t2233] = bitcast2236;
        int16_t t2237 = (int16_t)t2231;
        uint16_t bitcast2238 = static_cast<uint16_t>(t2237);
        buf2208[t2233] = bitcast2238;
    } else {
        uint16_t bitcast2239 = static_cast<uint16_t>(0);
        int64_t t2240 = t2231;
        buf2207[t2240] = bitcast2239;
        uint16_t bitcast2241 = static_cast<uint16_t>(-1);
        buf2208[t2240] = bitcast2241;
    }
    int32_t t2242 = (int32_t)((uint32_t)tid2209 + (uint32_t)1536);
    bool cmp2243 = t2242 < arg2205;
    if (cmp2243) {
        int64_t t2244 = t2242;
        uint16_t ld2245 = buf2206[t2244];
        int16_t bitcast2246 = static_cast<int16_t>(ld2245);
        uint16_t bitcast2247 = static_cast<uint16_t>(bitcast2246);
        buf2207[t2244] = bitcast2247;
        int16_t t2248 = (int16_t)t2242;
        uint16_t bitcast2249 = static_cast<uint16_t>(t2248);
        buf2208[t2244] = bitcast2249;
    } else {
        uint16_t bitcast2250 = static_cast<uint16_t>(0);
        int64_t t2251 = t2242;
        buf2207[t2251] = bitcast2250;
        uint16_t bitcast2252 = static_cast<uint16_t>(-1);
        buf2208[t2251] = bitcast2252;
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf42(__ubuf__ uint16_t* buf2253, int32_t arg2254, int16_t arg2255, __ubuf__ uint16_t* buf2256, int32_t arg2257)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2256;
    vector_bool mask2258 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask2259 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v2260;
    asc_duplicate_scalar(v2260, 0, mask2258);
    vector_uint16_t v2261;
    asc_duplicate_scalar(v2261, -1, mask2258);
    vector_uint16_t iter2262 = v2260;
    vector_uint16_t iter2263 = v2260;
    for (int32_t i2264 = 0; i2264 < arg2254; i2264 = (int32_t)((uint32_t)i2264 + (uint32_t)1)) {
        int32_t t2265 = (int32_t)((uint32_t)i2264 * (uint32_t)256);
        int32_t t2266 = t2265;
        vector_uint16_t v2267;
        asc_loadalign(v2267, buf2253 + t2266);
        int32_t t2268 = (int32_t)((uint32_t)t2265 + (uint32_t)128);
        int32_t t2269 = t2268;
        vector_uint16_t v2270;
        asc_loadalign(v2270, buf2253 + t2269);
        vector_uint8_t &r2271 = (vector_uint8_t &)v2267;
        vector_uint8_t &r2272 = (vector_uint8_t &)v2270;
        vector_uint8_t v2273;
        vector_uint8_t v2274;
        asc_deintlv(v2273, v2274, r2271, r2272);
        vector_uint16_t v2275 = iter2262;
        asc_cumulative_histogram_bin0(v2275, v2274, mask2259);
        vector_uint16_t v2276 = iter2263;
        asc_cumulative_histogram_bin1(v2276, v2274, mask2259);
        iter2262 = v2275;
        iter2263 = v2276;
    }
    vector_uint16_t v2277;
    asc_duplicate_scalar(v2277, arg2255, mask2258);
    vector_uint16_t v2278;
    asc_arange(*(vector_int16_t*)&v2278, static_cast<int16_t>(0));
    vector_bool m2279;
    asc_ge(m2279, iter2262, v2277, mask2258);
    vector_uint16_t v2280;
    asc_select(v2280, v2278, v2261, m2279);
    vector_uint16_t v2281;
    asc_arange(*(vector_int16_t*)&v2281, static_cast<int16_t>(128));
    vector_bool m2282;
    asc_ge(m2282, iter2263, v2277, mask2258);
    vector_uint16_t v2283;
    asc_select(v2283, v2281, v2261, m2282);
    vector_uint16_t v2284;
    asc_min(v2284, v2280, v2283, mask2258);
    vector_uint16_t v2285;
    asc_reduce_min(v2285, v2284, mask2258);
    vector_uint16_t v2286;
    asc_duplicate(v2286, v2285, mask2258);
    vector_uint16_t iter2287 = v2260;
    vector_uint16_t iter2288 = v2260;
    for (int32_t i2289 = 0; i2289 < arg2254; i2289 = (int32_t)((uint32_t)i2289 + (uint32_t)1)) {
        int32_t t2290 = (int32_t)((uint32_t)i2289 * (uint32_t)256);
        int32_t t2291 = t2290;
        vector_uint16_t v2292;
        asc_loadalign(v2292, buf2253 + t2291);
        int32_t t2293 = (int32_t)((uint32_t)t2290 + (uint32_t)128);
        int32_t t2294 = t2293;
        vector_uint16_t v2295;
        asc_loadalign(v2295, buf2253 + t2294);
        vector_uint16_t v2296;
        asc_shiftright_scalar(v2296, v2292, 8, mask2258);
        vector_uint16_t v2297;
        asc_shiftright_scalar(v2297, v2295, 8, mask2258);
        vector_bool m2298;
        asc_lt(m2298, v2296, v2286, mask2258);
        vector_uint16_t v2299;
        asc_select(v2299, v2260, v2292, m2298);
        vector_bool m2300;
        asc_lt(m2300, v2297, v2286, mask2258);
        vector_uint16_t v2301;
        asc_select(v2301, v2260, v2295, m2300);
        vector_bool m2302;
        asc_gt(m2302, v2296, v2286, mask2258);
        vector_uint16_t v2303;
        asc_select(v2303, v2261, v2299, m2302);
        vector_bool m2304;
        asc_gt(m2304, v2297, v2286, mask2258);
        vector_uint16_t v2305;
        asc_select(v2305, v2261, v2301, m2304);
        vector_uint8_t &r2306 = (vector_uint8_t &)v2303;
        vector_uint8_t &r2307 = (vector_uint8_t &)v2305;
        vector_uint8_t v2308;
        vector_uint8_t v2309;
        asc_deintlv(v2308, v2309, r2306, r2307);
        vector_uint16_t v2310 = iter2287;
        asc_cumulative_histogram_bin0(v2310, v2308, mask2259);
        vector_uint16_t v2311 = iter2288;
        asc_cumulative_histogram_bin1(v2311, v2308, mask2259);
        iter2287 = v2310;
        iter2288 = v2311;
    }
    vector_bool m2312;
    asc_ge(m2312, iter2287, v2277, mask2258);
    vector_uint16_t v2313;
    asc_select(v2313, v2278, v2261, m2312);
    vector_bool m2314;
    asc_ge(m2314, iter2288, v2277, mask2258);
    vector_uint16_t v2315;
    asc_select(v2315, v2281, v2261, m2314);
    vector_uint16_t v2316;
    asc_min(v2316, v2313, v2315, mask2258);
    vector_uint16_t v2317;
    asc_reduce_min(v2317, v2316, mask2258);
    vector_uint16_t v2318;
    asc_duplicate(v2318, v2317, mask2258);
    vector_uint16_t v2319;
    asc_shiftleft_scalar(v2319, v2286, 8, mask2258);
    vector_uint16_t v2320;
    asc_add(v2320, v2319, v2318, mask2258);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i2321 = 0; i2321 < arg2257; i2321 = (int32_t)((uint32_t)i2321 + (uint32_t)1)) {
        int32_t t2322 = (int32_t)((uint32_t)i2321 * (uint32_t)128);
        int16_t t2323 = (int16_t)t2322;
        vector_uint16_t v2324;
        asc_arange(*(vector_int16_t*)&v2324, static_cast<int16_t>(t2323));
        int32_t t2325 = t2322;
        vector_uint16_t v2326;
        asc_loadalign(v2326, buf2253 + t2325);
        vector_bool m2327;
        asc_gt(m2327, v2326, v2320, mask2258);
        vector_uint16_t squeezed2328;
        ca_prim::ca_squeeze_store(buf2256 + 0, squeezed2328, _sua_buf2256, v2324, m2327);
    }
    for (int32_t i2329 = 0; i2329 < arg2257; i2329 = (int32_t)((uint32_t)i2329 + (uint32_t)1)) {
        int32_t t2330 = (int32_t)((uint32_t)i2329 * (uint32_t)128);
        int16_t t2331 = (int16_t)t2330;
        vector_uint16_t v2332;
        asc_arange(*(vector_int16_t*)&v2332, static_cast<int16_t>(t2331));
        int32_t t2333 = t2330;
        vector_uint16_t v2334;
        asc_loadalign(v2334, buf2253 + t2333);
        vector_bool m2335;
        asc_eq(m2335, v2334, v2320, mask2258);
        vector_uint16_t squeezed2336;
        ca_prim::ca_squeeze_store(buf2256 + 0, squeezed2336, _sua_buf2256, v2332, m2335);
    }
    for (int32_t i2337 = 0; i2337 < 1; i2337 = (int32_t)((uint32_t)i2337 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2256 + 0, _sua_buf2256);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf43(__ubuf__ uint16_t* buf2338, int32_t arg2339, __ubuf__ uint16_t* buf2340, __ubuf__ uint16_t* buf2341)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2341;
    vector_bool mask2342 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v2343;
    asc_duplicate_scalar(v2343, 0, mask2342);
    vector_uint16_t v2344;
    asc_duplicate_scalar(v2344, 1, mask2342);
    for (int32_t i2345 = 0; i2345 < arg2339; i2345 = (int32_t)((uint32_t)i2345 + (uint32_t)1)) {
        int32_t t2346 = (int32_t)((uint32_t)i2345 * (uint32_t)128);
        int32_t t2347 = t2346;
        asc_storealign(buf2338 + t2347, v2343, mask2342);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2348 = 0; i2348 < 1; i2348 = (int32_t)((uint32_t)i2348 + (uint32_t)1)) {
        vector_uint16_t v2349;
        asc_loadalign(v2349, buf2340 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2349, mask2342);
        vector_uint16_t v2350;
        asc_loadalign(v2350, buf2340 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2350, mask2342);
        vector_uint16_t v2351;
        asc_loadalign(v2351, buf2340 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2351, mask2342);
        vector_uint16_t v2352;
        asc_loadalign(v2352, buf2340 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2352, mask2342);
        vector_uint16_t v2353;
        asc_loadalign(v2353, buf2340 + 512);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2353, mask2342);
        vector_uint16_t v2354;
        asc_loadalign(v2354, buf2340 + 640);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2354, mask2342);
        vector_uint16_t v2355;
        asc_loadalign(v2355, buf2340 + 768);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2355, mask2342);
        vector_uint16_t v2356;
        asc_loadalign(v2356, buf2340 + 896);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2356, mask2342);
        vector_uint16_t v2357;
        asc_loadalign(v2357, buf2340 + 1024);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2357, mask2342);
        vector_uint16_t v2358;
        asc_loadalign(v2358, buf2340 + 1152);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2358, mask2342);
        vector_uint16_t v2359;
        asc_loadalign(v2359, buf2340 + 1280);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2359, mask2342);
        vector_uint16_t v2360;
        asc_loadalign(v2360, buf2340 + 1408);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2360, mask2342);
        vector_uint16_t v2361;
        asc_loadalign(v2361, buf2340 + 1536);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2361, mask2342);
        vector_uint16_t v2362;
        asc_loadalign(v2362, buf2340 + 1664);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2362, mask2342);
        vector_uint16_t v2363;
        asc_loadalign(v2363, buf2340 + 1792);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2363, mask2342);
        vector_uint16_t v2364;
        asc_loadalign(v2364, buf2340 + 1920);
        asc_scatter((__ubuf__ uint16_t*)(buf2338 + 0), v2344, v2364, mask2342);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2365 = 0; i2365 < 1; i2365 = (int32_t)((uint32_t)i2365 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i2366 = 0; i2366 < arg2339; i2366 = (int32_t)((uint32_t)i2366 + (uint32_t)1)) {
        int32_t t2367 = (int32_t)((uint32_t)i2366 * (uint32_t)128);
        int32_t t2368 = t2367;
        vector_uint16_t v2369;
        asc_loadalign(v2369, buf2338 + t2368);
        int16_t t2370 = (int16_t)t2367;
        vector_uint16_t v2371;
        asc_arange(*(vector_int16_t*)&v2371, static_cast<int16_t>(t2370));
        vector_bool m2372;
        asc_eq_scalar(m2372, v2369, 1, mask2342);
        vector_uint16_t squeezed2373;
        ca_prim::ca_squeeze_store(buf2341 + 0, squeezed2373, _sua_buf2341, v2371, m2372);
    }
    for (int32_t i2374 = 0; i2374 < 1; i2374 = (int32_t)((uint32_t)i2374 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2341 + 0, _sua_buf2341);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(512) inline void dsv41_w9_ca_1_v1_kernel_vf44(__ubuf__ uint16_t* buf2375, __ubuf__ uint16_t* buf2376, __ubuf__ uint16_t* buf2377)
{
    uint32_t tid2378 = threadIdx.x;
    int64_t t2379 = tid2378;
    uint16_t ld2380 = buf2375[t2379];
    int16_t bitcast2381 = static_cast<int16_t>(ld2380);
    int64_t t2382 = (int64_t)(uint16_t)bitcast2381;
    int64_t t2383 = t2382;
    uint16_t ld2384 = buf2376[t2383];
    int16_t bitcast2385 = static_cast<int16_t>(ld2384);
    uint16_t bitcast2386 = static_cast<uint16_t>(bitcast2385);
    buf2377[t2379] = bitcast2386;
    int32_t t2387 = (int32_t)((uint32_t)tid2378 + (uint32_t)512);
    int64_t t2388 = t2387;
    uint16_t ld2389 = buf2375[t2388];
    int16_t bitcast2390 = static_cast<int16_t>(ld2389);
    int64_t t2391 = (int64_t)(uint16_t)bitcast2390;
    int64_t t2392 = t2391;
    uint16_t ld2393 = buf2376[t2392];
    int16_t bitcast2394 = static_cast<int16_t>(ld2393);
    uint16_t bitcast2395 = static_cast<uint16_t>(bitcast2394);
    buf2377[t2388] = bitcast2395;
    int32_t t2396 = (int32_t)((uint32_t)tid2378 + (uint32_t)1024);
    int64_t t2397 = t2396;
    uint16_t ld2398 = buf2375[t2397];
    int16_t bitcast2399 = static_cast<int16_t>(ld2398);
    int64_t t2400 = (int64_t)(uint16_t)bitcast2399;
    int64_t t2401 = t2400;
    uint16_t ld2402 = buf2376[t2401];
    int16_t bitcast2403 = static_cast<int16_t>(ld2402);
    uint16_t bitcast2404 = static_cast<uint16_t>(bitcast2403);
    buf2377[t2397] = bitcast2404;
    int32_t t2405 = (int32_t)((uint32_t)tid2378 + (uint32_t)1536);
    int64_t t2406 = t2405;
    uint16_t ld2407 = buf2375[t2406];
    int16_t bitcast2408 = static_cast<int16_t>(ld2407);
    int64_t t2409 = (int64_t)(uint16_t)bitcast2408;
    int64_t t2410 = t2409;
    uint16_t ld2411 = buf2376[t2410];
    int16_t bitcast2412 = static_cast<int16_t>(ld2411);
    uint16_t bitcast2413 = static_cast<uint16_t>(bitcast2412);
    buf2377[t2406] = bitcast2413;
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf45(int32_t arg2414, __ubuf__ int32_t* buf2415, __ubuf__ int32_t* buf2416)
{
    vector_bool vmask;
    for (int32_t i2417 = 0; i2417 < 1; i2417 = (int32_t)((uint32_t)i2417 + (uint32_t)1)) {
        vector_bool mask2418 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v2419;
        asc_arange(v2419, 0);
        vector_int32_t v2420;
        asc_duplicate_scalar(v2420, -1, mask2418);
        vector_bool m2421;
        asc_lt_scalar(m2421, v2419, arg2414, mask2418);
        vector_int32_t v2422;
        asc_select(v2422, v2419, v2420, m2421);
        asc_storealign(buf2415 + 0, v2422, mask2418);
        vector_int32_t v2423;
        asc_arange(v2423, 64);
        vector_bool m2424;
        asc_lt_scalar(m2424, v2423, arg2414, mask2418);
        vector_int32_t v2425;
        asc_select(v2425, v2423, v2420, m2424);
        asc_storealign(buf2415 + 64, v2425, mask2418);
        vector_int32_t v2426;
        asc_arange(v2426, 128);
        vector_bool m2427;
        asc_lt_scalar(m2427, v2426, arg2414, mask2418);
        vector_int32_t v2428;
        asc_select(v2428, v2426, v2420, m2427);
        asc_storealign(buf2415 + 128, v2428, mask2418);
        vector_int32_t v2429;
        asc_arange(v2429, 192);
        vector_bool m2430;
        asc_lt_scalar(m2430, v2429, arg2414, mask2418);
        vector_int32_t v2431;
        asc_select(v2431, v2429, v2420, m2430);
        asc_storealign(buf2415 + 192, v2431, mask2418);
        vector_int32_t v2432;
        asc_arange(v2432, 256);
        vector_bool m2433;
        asc_lt_scalar(m2433, v2432, arg2414, mask2418);
        vector_int32_t v2434;
        asc_select(v2434, v2432, v2420, m2433);
        asc_storealign(buf2415 + 256, v2434, mask2418);
        vector_int32_t v2435;
        asc_arange(v2435, 320);
        vector_bool m2436;
        asc_lt_scalar(m2436, v2435, arg2414, mask2418);
        vector_int32_t v2437;
        asc_select(v2437, v2435, v2420, m2436);
        asc_storealign(buf2415 + 320, v2437, mask2418);
        vector_int32_t v2438;
        asc_arange(v2438, 384);
        vector_bool m2439;
        asc_lt_scalar(m2439, v2438, arg2414, mask2418);
        vector_int32_t v2440;
        asc_select(v2440, v2438, v2420, m2439);
        asc_storealign(buf2415 + 384, v2440, mask2418);
        vector_int32_t v2441;
        asc_arange(v2441, 448);
        vector_bool m2442;
        asc_lt_scalar(m2442, v2441, arg2414, mask2418);
        vector_int32_t v2443;
        asc_select(v2443, v2441, v2420, m2442);
        asc_storealign(buf2415 + 448, v2443, mask2418);
        vector_int32_t v2444;
        asc_duplicate_scalar(v2444, arg2414, mask2418);
        asc_storealign_1st(buf2416 + 0, v2444);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf46(__ubuf__ uint16_t* buf2445, __ubuf__ uint16_t* buf2446)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2446;
    vector_bool mask2447 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask2448 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v2449;
    asc_duplicate_scalar(v2449, 0, mask2447);
    vector_uint16_t v2450;
    asc_duplicate_scalar(v2450, -1, mask2447);
    vector_uint16_t iter2451 = v2449;
    vector_uint16_t iter2452 = v2449;
    for (int32_t i2453 = 0; i2453 < 16; i2453 = (int32_t)((uint32_t)i2453 + (uint32_t)1)) {
        int32_t t2454 = i2453 * 256;
        int32_t t2455 = t2454;
        vector_uint16_t v2456;
        asc_loadalign(v2456, buf2445 + t2455);
        int32_t t2457 = t2454 + 128;
        int32_t t2458 = t2457;
        vector_uint16_t v2459;
        asc_loadalign(v2459, buf2445 + t2458);
        vector_uint8_t &r2460 = (vector_uint8_t &)v2456;
        vector_uint8_t &r2461 = (vector_uint8_t &)v2459;
        vector_uint8_t v2462;
        vector_uint8_t v2463;
        asc_deintlv(v2462, v2463, r2460, r2461);
        vector_uint16_t v2464 = iter2451;
        asc_cumulative_histogram_bin0(v2464, v2463, mask2448);
        vector_uint16_t v2465 = iter2452;
        asc_cumulative_histogram_bin1(v2465, v2463, mask2448);
        iter2451 = v2464;
        iter2452 = v2465;
    }
    vector_uint16_t v2466;
    asc_duplicate_scalar(v2466, 3585, mask2447);
    vector_uint16_t v2467;
    asc_arange(*(vector_int16_t*)&v2467, static_cast<int16_t>(0));
    vector_bool m2468;
    asc_ge(m2468, iter2451, v2466, mask2447);
    vector_uint16_t v2469;
    asc_select(v2469, v2467, v2450, m2468);
    vector_uint16_t v2470;
    asc_arange(*(vector_int16_t*)&v2470, static_cast<int16_t>(128));
    vector_bool m2471;
    asc_ge(m2471, iter2452, v2466, mask2447);
    vector_uint16_t v2472;
    asc_select(v2472, v2470, v2450, m2471);
    vector_uint16_t v2473;
    asc_min(v2473, v2469, v2472, mask2447);
    vector_uint16_t v2474;
    asc_reduce_min(v2474, v2473, mask2447);
    vector_uint16_t v2475;
    asc_duplicate(v2475, v2474, mask2447);
    vector_uint16_t iter2476 = v2449;
    vector_uint16_t iter2477 = v2449;
    for (int32_t i2478 = 0; i2478 < 16; i2478 = (int32_t)((uint32_t)i2478 + (uint32_t)1)) {
        int32_t t2479 = i2478 * 256;
        int32_t t2480 = t2479;
        vector_uint16_t v2481;
        asc_loadalign(v2481, buf2445 + t2480);
        int32_t t2482 = t2479 + 128;
        int32_t t2483 = t2482;
        vector_uint16_t v2484;
        asc_loadalign(v2484, buf2445 + t2483);
        vector_uint16_t v2485;
        asc_shiftright_scalar(v2485, v2481, 8, mask2447);
        vector_uint16_t v2486;
        asc_shiftright_scalar(v2486, v2484, 8, mask2447);
        vector_bool m2487;
        asc_lt(m2487, v2485, v2475, mask2447);
        vector_uint16_t v2488;
        asc_select(v2488, v2449, v2481, m2487);
        vector_bool m2489;
        asc_lt(m2489, v2486, v2475, mask2447);
        vector_uint16_t v2490;
        asc_select(v2490, v2449, v2484, m2489);
        vector_bool m2491;
        asc_gt(m2491, v2485, v2475, mask2447);
        vector_uint16_t v2492;
        asc_select(v2492, v2450, v2488, m2491);
        vector_bool m2493;
        asc_gt(m2493, v2486, v2475, mask2447);
        vector_uint16_t v2494;
        asc_select(v2494, v2450, v2490, m2493);
        vector_uint8_t &r2495 = (vector_uint8_t &)v2492;
        vector_uint8_t &r2496 = (vector_uint8_t &)v2494;
        vector_uint8_t v2497;
        vector_uint8_t v2498;
        asc_deintlv(v2497, v2498, r2495, r2496);
        vector_uint16_t v2499 = iter2476;
        asc_cumulative_histogram_bin0(v2499, v2497, mask2448);
        vector_uint16_t v2500 = iter2477;
        asc_cumulative_histogram_bin1(v2500, v2497, mask2448);
        iter2476 = v2499;
        iter2477 = v2500;
    }
    vector_bool m2501;
    asc_ge(m2501, iter2476, v2466, mask2447);
    vector_uint16_t v2502;
    asc_select(v2502, v2467, v2450, m2501);
    vector_bool m2503;
    asc_ge(m2503, iter2477, v2466, mask2447);
    vector_uint16_t v2504;
    asc_select(v2504, v2470, v2450, m2503);
    vector_uint16_t v2505;
    asc_min(v2505, v2502, v2504, mask2447);
    vector_uint16_t v2506;
    asc_reduce_min(v2506, v2505, mask2447);
    vector_uint16_t v2507;
    asc_duplicate(v2507, v2506, mask2447);
    vector_uint16_t v2508;
    asc_shiftleft_scalar(v2508, v2475, 8, mask2447);
    vector_uint16_t v2509;
    asc_add(v2509, v2508, v2507, mask2447);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i2510 = 0; i2510 < 32; i2510 = (int32_t)((uint32_t)i2510 + (uint32_t)1)) {
        int32_t t2511 = i2510 * 128;
        int16_t t2512 = (int16_t)t2511;
        vector_uint16_t v2513;
        asc_arange(*(vector_int16_t*)&v2513, static_cast<int16_t>(t2512));
        int32_t t2514 = t2511;
        vector_uint16_t v2515;
        asc_loadalign(v2515, buf2445 + t2514);
        vector_bool m2516;
        asc_gt(m2516, v2515, v2509, mask2447);
        vector_uint16_t squeezed2517;
        ca_prim::ca_squeeze_store(buf2446 + 0, squeezed2517, _sua_buf2446, v2513, m2516);
    }
    for (int32_t i2518 = 0; i2518 < 32; i2518 = (int32_t)((uint32_t)i2518 + (uint32_t)1)) {
        int32_t t2519 = i2518 * 128;
        int16_t t2520 = (int16_t)t2519;
        vector_uint16_t v2521;
        asc_arange(*(vector_int16_t*)&v2521, static_cast<int16_t>(t2520));
        int32_t t2522 = t2519;
        vector_uint16_t v2523;
        asc_loadalign(v2523, buf2445 + t2522);
        vector_bool m2524;
        asc_eq(m2524, v2523, v2509, mask2447);
        vector_uint16_t squeezed2525;
        ca_prim::ca_squeeze_store(buf2446 + 0, squeezed2525, _sua_buf2446, v2521, m2524);
    }
    for (int32_t i2526 = 0; i2526 < 1; i2526 = (int32_t)((uint32_t)i2526 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2446 + 0, _sua_buf2446);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf47(__ubuf__ uint16_t* buf2527, __ubuf__ uint16_t* buf2528, __ubuf__ uint16_t* buf2529)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2529;
    vector_bool mask2530 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v2531;
    asc_duplicate_scalar(v2531, 0, mask2530);
    vector_uint16_t v2532;
    asc_duplicate_scalar(v2532, 1, mask2530);
    for (int32_t i2533 = 0; i2533 < 32; i2533 = (int32_t)((uint32_t)i2533 + (uint32_t)1)) {
        int32_t t2534 = i2533 * 128;
        int32_t t2535 = t2534;
        asc_storealign(buf2527 + t2535, v2531, mask2530);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2536 = 0; i2536 < 1; i2536 = (int32_t)((uint32_t)i2536 + (uint32_t)1)) {
        vector_uint16_t v2537;
        asc_loadalign(v2537, buf2528 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf2527 + 0), v2532, v2537, mask2530);
        vector_uint16_t v2538;
        asc_loadalign(v2538, buf2528 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf2527 + 0), v2532, v2538, mask2530);
        vector_uint16_t v2539;
        asc_loadalign(v2539, buf2528 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf2527 + 0), v2532, v2539, mask2530);
        vector_uint16_t v2540;
        asc_loadalign(v2540, buf2528 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf2527 + 0), v2532, v2540, mask2530);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2541 = 0; i2541 < 1; i2541 = (int32_t)((uint32_t)i2541 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i2542 = 0; i2542 < 32; i2542 = (int32_t)((uint32_t)i2542 + (uint32_t)1)) {
        int32_t t2543 = i2542 * 128;
        int32_t t2544 = t2543;
        vector_uint16_t v2545;
        asc_loadalign(v2545, buf2527 + t2544);
        int16_t t2546 = (int16_t)t2543;
        vector_uint16_t v2547;
        asc_arange(*(vector_int16_t*)&v2547, static_cast<int16_t>(t2546));
        vector_bool m2548;
        asc_eq_scalar(m2548, v2545, 1, mask2530);
        vector_uint16_t squeezed2549;
        ca_prim::ca_squeeze_store(buf2529 + 0, squeezed2549, _sua_buf2529, v2547, m2548);
    }
    for (int32_t i2550 = 0; i2550 < 1; i2550 = (int32_t)((uint32_t)i2550 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2529 + 0, _sua_buf2529);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(512) inline void dsv41_w9_ca_1_v1_kernel_vf48(__ubuf__ uint16_t* buf2551, int32_t arg2552, __ubuf__ int32_t* buf2553, __ubuf__ int32_t* buf2554)
{
    uint32_t tid2555 = threadIdx.x;
    int64_t t2556 = tid2555;
    uint16_t ld2557 = buf2551[t2556];
    int16_t bitcast2558 = static_cast<int16_t>(ld2557);
    int32_t t2559 = (int32_t)(uint16_t)bitcast2558;
    int32_t t2560 = t2559 % 512;
    bool cmp2561 = t2560 != 0;
    bool cmp2562 = t2560 < 0;
    bool t2563 = cmp2561 & cmp2562;
    int32_t t2564 = t2559 / 512;
    int32_t t2565 = (int32_t)(uint8_t)t2563;
    int32_t t2566 = (int32_t)((uint32_t)t2564 - (uint32_t)t2565);
    int32_t t2567 = (int32_t)((uint32_t)arg2552 * (uint32_t)t2566);
    int32_t t2568 = t2567 % 8;
    bool cmp2569 = t2568 != 0;
    bool cmp2570 = t2568 < 0;
    bool t2571 = cmp2569 & cmp2570;
    int32_t t2572 = t2567 / 8;
    int32_t t2573 = (int32_t)(uint8_t)t2571;
    int32_t t2574 = (int32_t)((uint32_t)t2572 - (uint32_t)t2573);
    int32_t t2575 = (int32_t)((uint32_t)t2574 * (uint32_t)128);
    int64_t t2576 = (int64_t)(uint16_t)bitcast2558;
    int64_t t2577 = t2576;
    int32_t ld2578 = buf2553[t2577];
    int32_t t2579 = (int32_t)((uint32_t)t2575 + (uint32_t)ld2578);
    buf2554[t2556] = t2579;
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf49(int32_t arg2580, __ubuf__ int32_t* buf2581, __ubuf__ int32_t* buf2582)
{
    vector_bool vmask;
    for (int32_t i2583 = 0; i2583 < 1; i2583 = (int32_t)((uint32_t)i2583 + (uint32_t)1)) {
        vector_bool mask2584 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v2585;
        asc_arange(v2585, 0);
        vector_int32_t v2586;
        asc_duplicate_scalar(v2586, -1, mask2584);
        vector_bool m2587;
        asc_lt_scalar(m2587, v2585, arg2580, mask2584);
        vector_int32_t v2588;
        asc_select(v2588, v2585, v2586, m2587);
        asc_storealign(buf2581 + 0, v2588, mask2584);
        vector_int32_t v2589;
        asc_arange(v2589, 64);
        vector_bool m2590;
        asc_lt_scalar(m2590, v2589, arg2580, mask2584);
        vector_int32_t v2591;
        asc_select(v2591, v2589, v2586, m2590);
        asc_storealign(buf2581 + 64, v2591, mask2584);
        vector_int32_t v2592;
        asc_arange(v2592, 128);
        vector_bool m2593;
        asc_lt_scalar(m2593, v2592, arg2580, mask2584);
        vector_int32_t v2594;
        asc_select(v2594, v2592, v2586, m2593);
        asc_storealign(buf2581 + 128, v2594, mask2584);
        vector_int32_t v2595;
        asc_arange(v2595, 192);
        vector_bool m2596;
        asc_lt_scalar(m2596, v2595, arg2580, mask2584);
        vector_int32_t v2597;
        asc_select(v2597, v2595, v2586, m2596);
        asc_storealign(buf2581 + 192, v2597, mask2584);
        vector_int32_t v2598;
        asc_arange(v2598, 256);
        vector_bool m2599;
        asc_lt_scalar(m2599, v2598, arg2580, mask2584);
        vector_int32_t v2600;
        asc_select(v2600, v2598, v2586, m2599);
        asc_storealign(buf2581 + 256, v2600, mask2584);
        vector_int32_t v2601;
        asc_arange(v2601, 320);
        vector_bool m2602;
        asc_lt_scalar(m2602, v2601, arg2580, mask2584);
        vector_int32_t v2603;
        asc_select(v2603, v2601, v2586, m2602);
        asc_storealign(buf2581 + 320, v2603, mask2584);
        vector_int32_t v2604;
        asc_arange(v2604, 384);
        vector_bool m2605;
        asc_lt_scalar(m2605, v2604, arg2580, mask2584);
        vector_int32_t v2606;
        asc_select(v2606, v2604, v2586, m2605);
        asc_storealign(buf2581 + 384, v2606, mask2584);
        vector_int32_t v2607;
        asc_arange(v2607, 448);
        vector_bool m2608;
        asc_lt_scalar(m2608, v2607, arg2580, mask2584);
        vector_int32_t v2609;
        asc_select(v2609, v2607, v2586, m2608);
        asc_storealign(buf2581 + 448, v2609, mask2584);
        vector_int32_t v2610;
        asc_arange(v2610, 512);
        vector_bool m2611;
        asc_lt_scalar(m2611, v2610, arg2580, mask2584);
        vector_int32_t v2612;
        asc_select(v2612, v2610, v2586, m2611);
        asc_storealign(buf2581 + 512, v2612, mask2584);
        vector_int32_t v2613;
        asc_arange(v2613, 576);
        vector_bool m2614;
        asc_lt_scalar(m2614, v2613, arg2580, mask2584);
        vector_int32_t v2615;
        asc_select(v2615, v2613, v2586, m2614);
        asc_storealign(buf2581 + 576, v2615, mask2584);
        vector_int32_t v2616;
        asc_arange(v2616, 640);
        vector_bool m2617;
        asc_lt_scalar(m2617, v2616, arg2580, mask2584);
        vector_int32_t v2618;
        asc_select(v2618, v2616, v2586, m2617);
        asc_storealign(buf2581 + 640, v2618, mask2584);
        vector_int32_t v2619;
        asc_arange(v2619, 704);
        vector_bool m2620;
        asc_lt_scalar(m2620, v2619, arg2580, mask2584);
        vector_int32_t v2621;
        asc_select(v2621, v2619, v2586, m2620);
        asc_storealign(buf2581 + 704, v2621, mask2584);
        vector_int32_t v2622;
        asc_arange(v2622, 768);
        vector_bool m2623;
        asc_lt_scalar(m2623, v2622, arg2580, mask2584);
        vector_int32_t v2624;
        asc_select(v2624, v2622, v2586, m2623);
        asc_storealign(buf2581 + 768, v2624, mask2584);
        vector_int32_t v2625;
        asc_arange(v2625, 832);
        vector_bool m2626;
        asc_lt_scalar(m2626, v2625, arg2580, mask2584);
        vector_int32_t v2627;
        asc_select(v2627, v2625, v2586, m2626);
        asc_storealign(buf2581 + 832, v2627, mask2584);
        vector_int32_t v2628;
        asc_arange(v2628, 896);
        vector_bool m2629;
        asc_lt_scalar(m2629, v2628, arg2580, mask2584);
        vector_int32_t v2630;
        asc_select(v2630, v2628, v2586, m2629);
        asc_storealign(buf2581 + 896, v2630, mask2584);
        vector_int32_t v2631;
        asc_arange(v2631, 960);
        vector_bool m2632;
        asc_lt_scalar(m2632, v2631, arg2580, mask2584);
        vector_int32_t v2633;
        asc_select(v2633, v2631, v2586, m2632);
        asc_storealign(buf2581 + 960, v2633, mask2584);
        vector_int32_t v2634;
        asc_arange(v2634, 1024);
        vector_bool m2635;
        asc_lt_scalar(m2635, v2634, arg2580, mask2584);
        vector_int32_t v2636;
        asc_select(v2636, v2634, v2586, m2635);
        asc_storealign(buf2581 + 1024, v2636, mask2584);
        vector_int32_t v2637;
        asc_arange(v2637, 1088);
        vector_bool m2638;
        asc_lt_scalar(m2638, v2637, arg2580, mask2584);
        vector_int32_t v2639;
        asc_select(v2639, v2637, v2586, m2638);
        asc_storealign(buf2581 + 1088, v2639, mask2584);
        vector_int32_t v2640;
        asc_arange(v2640, 1152);
        vector_bool m2641;
        asc_lt_scalar(m2641, v2640, arg2580, mask2584);
        vector_int32_t v2642;
        asc_select(v2642, v2640, v2586, m2641);
        asc_storealign(buf2581 + 1152, v2642, mask2584);
        vector_int32_t v2643;
        asc_arange(v2643, 1216);
        vector_bool m2644;
        asc_lt_scalar(m2644, v2643, arg2580, mask2584);
        vector_int32_t v2645;
        asc_select(v2645, v2643, v2586, m2644);
        asc_storealign(buf2581 + 1216, v2645, mask2584);
        vector_int32_t v2646;
        asc_arange(v2646, 1280);
        vector_bool m2647;
        asc_lt_scalar(m2647, v2646, arg2580, mask2584);
        vector_int32_t v2648;
        asc_select(v2648, v2646, v2586, m2647);
        asc_storealign(buf2581 + 1280, v2648, mask2584);
        vector_int32_t v2649;
        asc_arange(v2649, 1344);
        vector_bool m2650;
        asc_lt_scalar(m2650, v2649, arg2580, mask2584);
        vector_int32_t v2651;
        asc_select(v2651, v2649, v2586, m2650);
        asc_storealign(buf2581 + 1344, v2651, mask2584);
        vector_int32_t v2652;
        asc_arange(v2652, 1408);
        vector_bool m2653;
        asc_lt_scalar(m2653, v2652, arg2580, mask2584);
        vector_int32_t v2654;
        asc_select(v2654, v2652, v2586, m2653);
        asc_storealign(buf2581 + 1408, v2654, mask2584);
        vector_int32_t v2655;
        asc_arange(v2655, 1472);
        vector_bool m2656;
        asc_lt_scalar(m2656, v2655, arg2580, mask2584);
        vector_int32_t v2657;
        asc_select(v2657, v2655, v2586, m2656);
        asc_storealign(buf2581 + 1472, v2657, mask2584);
        vector_int32_t v2658;
        asc_arange(v2658, 1536);
        vector_bool m2659;
        asc_lt_scalar(m2659, v2658, arg2580, mask2584);
        vector_int32_t v2660;
        asc_select(v2660, v2658, v2586, m2659);
        asc_storealign(buf2581 + 1536, v2660, mask2584);
        vector_int32_t v2661;
        asc_arange(v2661, 1600);
        vector_bool m2662;
        asc_lt_scalar(m2662, v2661, arg2580, mask2584);
        vector_int32_t v2663;
        asc_select(v2663, v2661, v2586, m2662);
        asc_storealign(buf2581 + 1600, v2663, mask2584);
        vector_int32_t v2664;
        asc_arange(v2664, 1664);
        vector_bool m2665;
        asc_lt_scalar(m2665, v2664, arg2580, mask2584);
        vector_int32_t v2666;
        asc_select(v2666, v2664, v2586, m2665);
        asc_storealign(buf2581 + 1664, v2666, mask2584);
        vector_int32_t v2667;
        asc_arange(v2667, 1728);
        vector_bool m2668;
        asc_lt_scalar(m2668, v2667, arg2580, mask2584);
        vector_int32_t v2669;
        asc_select(v2669, v2667, v2586, m2668);
        asc_storealign(buf2581 + 1728, v2669, mask2584);
        vector_int32_t v2670;
        asc_arange(v2670, 1792);
        vector_bool m2671;
        asc_lt_scalar(m2671, v2670, arg2580, mask2584);
        vector_int32_t v2672;
        asc_select(v2672, v2670, v2586, m2671);
        asc_storealign(buf2581 + 1792, v2672, mask2584);
        vector_int32_t v2673;
        asc_arange(v2673, 1856);
        vector_bool m2674;
        asc_lt_scalar(m2674, v2673, arg2580, mask2584);
        vector_int32_t v2675;
        asc_select(v2675, v2673, v2586, m2674);
        asc_storealign(buf2581 + 1856, v2675, mask2584);
        vector_int32_t v2676;
        asc_arange(v2676, 1920);
        vector_bool m2677;
        asc_lt_scalar(m2677, v2676, arg2580, mask2584);
        vector_int32_t v2678;
        asc_select(v2678, v2676, v2586, m2677);
        asc_storealign(buf2581 + 1920, v2678, mask2584);
        vector_int32_t v2679;
        asc_arange(v2679, 1984);
        vector_bool m2680;
        asc_lt_scalar(m2680, v2679, arg2580, mask2584);
        vector_int32_t v2681;
        asc_select(v2681, v2679, v2586, m2680);
        asc_storealign(buf2581 + 1984, v2681, mask2584);
        vector_int32_t v2682;
        asc_duplicate_scalar(v2682, arg2580, mask2584);
        asc_storealign_1st(buf2582 + 0, v2682);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(256) inline void dsv41_w9_ca_1_v1_kernel_vf50(int32_t arg2683, int32_t arg2684, __ubuf__ uint16_t* buf2685)
{
    uint32_t tid2686 = threadIdx.x;
    int32_t t2687 = (int32_t)((uint32_t)arg2683 + (uint32_t)tid2686);
    bool cmp2688 = t2687 < arg2684;
    if (cmp2688) {
        uint16_t bitcast2689 = static_cast<uint16_t>(0);
        int64_t t2690 = t2687;
        buf2685[t2690] = bitcast2689;
    }
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf51(__ubuf__ uint16_t* buf2691, int32_t arg2692, int16_t arg2693, __ubuf__ uint16_t* buf2694, int32_t arg2695)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2694;
    vector_bool mask2696 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask2697 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v2698;
    asc_duplicate_scalar(v2698, 0, mask2696);
    vector_uint16_t v2699;
    asc_duplicate_scalar(v2699, -1, mask2696);
    vector_uint16_t iter2700 = v2698;
    vector_uint16_t iter2701 = v2698;
    for (int32_t i2702 = 0; i2702 < arg2692; i2702 = (int32_t)((uint32_t)i2702 + (uint32_t)1)) {
        int32_t t2703 = (int32_t)((uint32_t)i2702 * (uint32_t)256);
        int32_t t2704 = t2703;
        vector_uint16_t v2705;
        asc_loadalign(v2705, buf2691 + t2704);
        int32_t t2706 = (int32_t)((uint32_t)t2703 + (uint32_t)128);
        int32_t t2707 = t2706;
        vector_uint16_t v2708;
        asc_loadalign(v2708, buf2691 + t2707);
        vector_uint8_t &r2709 = (vector_uint8_t &)v2705;
        vector_uint8_t &r2710 = (vector_uint8_t &)v2708;
        vector_uint8_t v2711;
        vector_uint8_t v2712;
        asc_deintlv(v2711, v2712, r2709, r2710);
        vector_uint16_t v2713 = iter2700;
        asc_cumulative_histogram_bin0(v2713, v2712, mask2697);
        vector_uint16_t v2714 = iter2701;
        asc_cumulative_histogram_bin1(v2714, v2712, mask2697);
        iter2700 = v2713;
        iter2701 = v2714;
    }
    vector_uint16_t v2715;
    asc_duplicate_scalar(v2715, arg2693, mask2696);
    vector_uint16_t v2716;
    asc_arange(*(vector_int16_t*)&v2716, static_cast<int16_t>(0));
    vector_bool m2717;
    asc_ge(m2717, iter2700, v2715, mask2696);
    vector_uint16_t v2718;
    asc_select(v2718, v2716, v2699, m2717);
    vector_uint16_t v2719;
    asc_arange(*(vector_int16_t*)&v2719, static_cast<int16_t>(128));
    vector_bool m2720;
    asc_ge(m2720, iter2701, v2715, mask2696);
    vector_uint16_t v2721;
    asc_select(v2721, v2719, v2699, m2720);
    vector_uint16_t v2722;
    asc_min(v2722, v2718, v2721, mask2696);
    vector_uint16_t v2723;
    asc_reduce_min(v2723, v2722, mask2696);
    vector_uint16_t v2724;
    asc_duplicate(v2724, v2723, mask2696);
    vector_uint16_t iter2725 = v2698;
    vector_uint16_t iter2726 = v2698;
    for (int32_t i2727 = 0; i2727 < arg2692; i2727 = (int32_t)((uint32_t)i2727 + (uint32_t)1)) {
        int32_t t2728 = (int32_t)((uint32_t)i2727 * (uint32_t)256);
        int32_t t2729 = t2728;
        vector_uint16_t v2730;
        asc_loadalign(v2730, buf2691 + t2729);
        int32_t t2731 = (int32_t)((uint32_t)t2728 + (uint32_t)128);
        int32_t t2732 = t2731;
        vector_uint16_t v2733;
        asc_loadalign(v2733, buf2691 + t2732);
        vector_uint16_t v2734;
        asc_shiftright_scalar(v2734, v2730, 8, mask2696);
        vector_uint16_t v2735;
        asc_shiftright_scalar(v2735, v2733, 8, mask2696);
        vector_bool m2736;
        asc_lt(m2736, v2734, v2724, mask2696);
        vector_uint16_t v2737;
        asc_select(v2737, v2698, v2730, m2736);
        vector_bool m2738;
        asc_lt(m2738, v2735, v2724, mask2696);
        vector_uint16_t v2739;
        asc_select(v2739, v2698, v2733, m2738);
        vector_bool m2740;
        asc_gt(m2740, v2734, v2724, mask2696);
        vector_uint16_t v2741;
        asc_select(v2741, v2699, v2737, m2740);
        vector_bool m2742;
        asc_gt(m2742, v2735, v2724, mask2696);
        vector_uint16_t v2743;
        asc_select(v2743, v2699, v2739, m2742);
        vector_uint8_t &r2744 = (vector_uint8_t &)v2741;
        vector_uint8_t &r2745 = (vector_uint8_t &)v2743;
        vector_uint8_t v2746;
        vector_uint8_t v2747;
        asc_deintlv(v2746, v2747, r2744, r2745);
        vector_uint16_t v2748 = iter2725;
        asc_cumulative_histogram_bin0(v2748, v2746, mask2697);
        vector_uint16_t v2749 = iter2726;
        asc_cumulative_histogram_bin1(v2749, v2746, mask2697);
        iter2725 = v2748;
        iter2726 = v2749;
    }
    vector_bool m2750;
    asc_ge(m2750, iter2725, v2715, mask2696);
    vector_uint16_t v2751;
    asc_select(v2751, v2716, v2699, m2750);
    vector_bool m2752;
    asc_ge(m2752, iter2726, v2715, mask2696);
    vector_uint16_t v2753;
    asc_select(v2753, v2719, v2699, m2752);
    vector_uint16_t v2754;
    asc_min(v2754, v2751, v2753, mask2696);
    vector_uint16_t v2755;
    asc_reduce_min(v2755, v2754, mask2696);
    vector_uint16_t v2756;
    asc_duplicate(v2756, v2755, mask2696);
    vector_uint16_t v2757;
    asc_shiftleft_scalar(v2757, v2724, 8, mask2696);
    vector_uint16_t v2758;
    asc_add(v2758, v2757, v2756, mask2696);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i2759 = 0; i2759 < arg2695; i2759 = (int32_t)((uint32_t)i2759 + (uint32_t)1)) {
        int32_t t2760 = (int32_t)((uint32_t)i2759 * (uint32_t)128);
        int16_t t2761 = (int16_t)t2760;
        vector_uint16_t v2762;
        asc_arange(*(vector_int16_t*)&v2762, static_cast<int16_t>(t2761));
        int32_t t2763 = t2760;
        vector_uint16_t v2764;
        asc_loadalign(v2764, buf2691 + t2763);
        vector_bool m2765;
        asc_gt(m2765, v2764, v2758, mask2696);
        vector_uint16_t squeezed2766;
        ca_prim::ca_squeeze_store(buf2694 + 0, squeezed2766, _sua_buf2694, v2762, m2765);
    }
    for (int32_t i2767 = 0; i2767 < arg2695; i2767 = (int32_t)((uint32_t)i2767 + (uint32_t)1)) {
        int32_t t2768 = (int32_t)((uint32_t)i2767 * (uint32_t)128);
        int16_t t2769 = (int16_t)t2768;
        vector_uint16_t v2770;
        asc_arange(*(vector_int16_t*)&v2770, static_cast<int16_t>(t2769));
        int32_t t2771 = t2768;
        vector_uint16_t v2772;
        asc_loadalign(v2772, buf2691 + t2771);
        vector_bool m2773;
        asc_eq(m2773, v2772, v2758, mask2696);
        vector_uint16_t squeezed2774;
        ca_prim::ca_squeeze_store(buf2694 + 0, squeezed2774, _sua_buf2694, v2770, m2773);
    }
    for (int32_t i2775 = 0; i2775 < 1; i2775 = (int32_t)((uint32_t)i2775 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2694 + 0, _sua_buf2694);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf52(__ubuf__ uint16_t* buf2776, int32_t arg2777, __ubuf__ uint16_t* buf2778, __ubuf__ uint16_t* buf2779)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2779;
    vector_bool mask2780 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v2781;
    asc_duplicate_scalar(v2781, 0, mask2780);
    vector_uint16_t v2782;
    asc_duplicate_scalar(v2782, 1, mask2780);
    for (int32_t i2783 = 0; i2783 < arg2777; i2783 = (int32_t)((uint32_t)i2783 + (uint32_t)1)) {
        int32_t t2784 = (int32_t)((uint32_t)i2783 * (uint32_t)128);
        int32_t t2785 = t2784;
        asc_storealign(buf2776 + t2785, v2781, mask2780);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2786 = 0; i2786 < 1; i2786 = (int32_t)((uint32_t)i2786 + (uint32_t)1)) {
        vector_uint16_t v2787;
        asc_loadalign(v2787, buf2778 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2787, mask2780);
        vector_uint16_t v2788;
        asc_loadalign(v2788, buf2778 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2788, mask2780);
        vector_uint16_t v2789;
        asc_loadalign(v2789, buf2778 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2789, mask2780);
        vector_uint16_t v2790;
        asc_loadalign(v2790, buf2778 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2790, mask2780);
        vector_uint16_t v2791;
        asc_loadalign(v2791, buf2778 + 512);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2791, mask2780);
        vector_uint16_t v2792;
        asc_loadalign(v2792, buf2778 + 640);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2792, mask2780);
        vector_uint16_t v2793;
        asc_loadalign(v2793, buf2778 + 768);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2793, mask2780);
        vector_uint16_t v2794;
        asc_loadalign(v2794, buf2778 + 896);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2794, mask2780);
        vector_uint16_t v2795;
        asc_loadalign(v2795, buf2778 + 1024);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2795, mask2780);
        vector_uint16_t v2796;
        asc_loadalign(v2796, buf2778 + 1152);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2796, mask2780);
        vector_uint16_t v2797;
        asc_loadalign(v2797, buf2778 + 1280);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2797, mask2780);
        vector_uint16_t v2798;
        asc_loadalign(v2798, buf2778 + 1408);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2798, mask2780);
        vector_uint16_t v2799;
        asc_loadalign(v2799, buf2778 + 1536);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2799, mask2780);
        vector_uint16_t v2800;
        asc_loadalign(v2800, buf2778 + 1664);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2800, mask2780);
        vector_uint16_t v2801;
        asc_loadalign(v2801, buf2778 + 1792);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2801, mask2780);
        vector_uint16_t v2802;
        asc_loadalign(v2802, buf2778 + 1920);
        asc_scatter((__ubuf__ uint16_t*)(buf2776 + 0), v2782, v2802, mask2780);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2803 = 0; i2803 < 1; i2803 = (int32_t)((uint32_t)i2803 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i2804 = 0; i2804 < arg2777; i2804 = (int32_t)((uint32_t)i2804 + (uint32_t)1)) {
        int32_t t2805 = (int32_t)((uint32_t)i2804 * (uint32_t)128);
        int32_t t2806 = t2805;
        vector_uint16_t v2807;
        asc_loadalign(v2807, buf2776 + t2806);
        int16_t t2808 = (int16_t)t2805;
        vector_uint16_t v2809;
        asc_arange(*(vector_int16_t*)&v2809, static_cast<int16_t>(t2808));
        vector_bool m2810;
        asc_eq_scalar(m2810, v2807, 1, mask2780);
        vector_uint16_t squeezed2811;
        ca_prim::ca_squeeze_store(buf2779 + 0, squeezed2811, _sua_buf2779, v2809, m2810);
    }
    for (int32_t i2812 = 0; i2812 < 1; i2812 = (int32_t)((uint32_t)i2812 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2779 + 0, _sua_buf2779);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf53(__ubuf__ uint16_t* buf2813, __ubuf__ int32_t* buf2814, __ubuf__ int32_t* buf2815)
{
    vector_bool vmask;
    for (int32_t i2816 = 0; i2816 < 1; i2816 = (int32_t)((uint32_t)i2816 + (uint32_t)1)) {
        vector_bool mask2817 = asc_create_mask_b32(PAT_ALL);
        vector_uint32_t v2818;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2818, (__ubuf__ uint16_t*) (buf2813 + 0));
        vector_int32_t &r2819 = (vector_int32_t &)v2818;
        asc_storealign(buf2814 + 0, r2819, mask2817);
        vector_uint32_t v2820;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2820, (__ubuf__ uint16_t*) (buf2813 + 64));
        vector_int32_t &r2821 = (vector_int32_t &)v2820;
        asc_storealign(buf2814 + 64, r2821, mask2817);
        vector_uint32_t v2822;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2822, (__ubuf__ uint16_t*) (buf2813 + 128));
        vector_int32_t &r2823 = (vector_int32_t &)v2822;
        asc_storealign(buf2814 + 128, r2823, mask2817);
        vector_uint32_t v2824;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2824, (__ubuf__ uint16_t*) (buf2813 + 192));
        vector_int32_t &r2825 = (vector_int32_t &)v2824;
        asc_storealign(buf2814 + 192, r2825, mask2817);
        vector_uint32_t v2826;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2826, (__ubuf__ uint16_t*) (buf2813 + 256));
        vector_int32_t &r2827 = (vector_int32_t &)v2826;
        asc_storealign(buf2814 + 256, r2827, mask2817);
        vector_uint32_t v2828;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2828, (__ubuf__ uint16_t*) (buf2813 + 320));
        vector_int32_t &r2829 = (vector_int32_t &)v2828;
        asc_storealign(buf2814 + 320, r2829, mask2817);
        vector_uint32_t v2830;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2830, (__ubuf__ uint16_t*) (buf2813 + 384));
        vector_int32_t &r2831 = (vector_int32_t &)v2830;
        asc_storealign(buf2814 + 384, r2831, mask2817);
        vector_uint32_t v2832;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2832, (__ubuf__ uint16_t*) (buf2813 + 448));
        vector_int32_t &r2833 = (vector_int32_t &)v2832;
        asc_storealign(buf2814 + 448, r2833, mask2817);
        vector_uint32_t v2834;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2834, (__ubuf__ uint16_t*) (buf2813 + 512));
        vector_int32_t &r2835 = (vector_int32_t &)v2834;
        asc_storealign(buf2814 + 512, r2835, mask2817);
        vector_uint32_t v2836;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2836, (__ubuf__ uint16_t*) (buf2813 + 576));
        vector_int32_t &r2837 = (vector_int32_t &)v2836;
        asc_storealign(buf2814 + 576, r2837, mask2817);
        vector_uint32_t v2838;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2838, (__ubuf__ uint16_t*) (buf2813 + 640));
        vector_int32_t &r2839 = (vector_int32_t &)v2838;
        asc_storealign(buf2814 + 640, r2839, mask2817);
        vector_uint32_t v2840;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2840, (__ubuf__ uint16_t*) (buf2813 + 704));
        vector_int32_t &r2841 = (vector_int32_t &)v2840;
        asc_storealign(buf2814 + 704, r2841, mask2817);
        vector_uint32_t v2842;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2842, (__ubuf__ uint16_t*) (buf2813 + 768));
        vector_int32_t &r2843 = (vector_int32_t &)v2842;
        asc_storealign(buf2814 + 768, r2843, mask2817);
        vector_uint32_t v2844;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2844, (__ubuf__ uint16_t*) (buf2813 + 832));
        vector_int32_t &r2845 = (vector_int32_t &)v2844;
        asc_storealign(buf2814 + 832, r2845, mask2817);
        vector_uint32_t v2846;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2846, (__ubuf__ uint16_t*) (buf2813 + 896));
        vector_int32_t &r2847 = (vector_int32_t &)v2846;
        asc_storealign(buf2814 + 896, r2847, mask2817);
        vector_uint32_t v2848;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2848, (__ubuf__ uint16_t*) (buf2813 + 960));
        vector_int32_t &r2849 = (vector_int32_t &)v2848;
        asc_storealign(buf2814 + 960, r2849, mask2817);
        vector_uint32_t v2850;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2850, (__ubuf__ uint16_t*) (buf2813 + 1024));
        vector_int32_t &r2851 = (vector_int32_t &)v2850;
        asc_storealign(buf2814 + 1024, r2851, mask2817);
        vector_uint32_t v2852;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2852, (__ubuf__ uint16_t*) (buf2813 + 1088));
        vector_int32_t &r2853 = (vector_int32_t &)v2852;
        asc_storealign(buf2814 + 1088, r2853, mask2817);
        vector_uint32_t v2854;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2854, (__ubuf__ uint16_t*) (buf2813 + 1152));
        vector_int32_t &r2855 = (vector_int32_t &)v2854;
        asc_storealign(buf2814 + 1152, r2855, mask2817);
        vector_uint32_t v2856;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2856, (__ubuf__ uint16_t*) (buf2813 + 1216));
        vector_int32_t &r2857 = (vector_int32_t &)v2856;
        asc_storealign(buf2814 + 1216, r2857, mask2817);
        vector_uint32_t v2858;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2858, (__ubuf__ uint16_t*) (buf2813 + 1280));
        vector_int32_t &r2859 = (vector_int32_t &)v2858;
        asc_storealign(buf2814 + 1280, r2859, mask2817);
        vector_uint32_t v2860;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2860, (__ubuf__ uint16_t*) (buf2813 + 1344));
        vector_int32_t &r2861 = (vector_int32_t &)v2860;
        asc_storealign(buf2814 + 1344, r2861, mask2817);
        vector_uint32_t v2862;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2862, (__ubuf__ uint16_t*) (buf2813 + 1408));
        vector_int32_t &r2863 = (vector_int32_t &)v2862;
        asc_storealign(buf2814 + 1408, r2863, mask2817);
        vector_uint32_t v2864;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2864, (__ubuf__ uint16_t*) (buf2813 + 1472));
        vector_int32_t &r2865 = (vector_int32_t &)v2864;
        asc_storealign(buf2814 + 1472, r2865, mask2817);
        vector_uint32_t v2866;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2866, (__ubuf__ uint16_t*) (buf2813 + 1536));
        vector_int32_t &r2867 = (vector_int32_t &)v2866;
        asc_storealign(buf2814 + 1536, r2867, mask2817);
        vector_uint32_t v2868;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2868, (__ubuf__ uint16_t*) (buf2813 + 1600));
        vector_int32_t &r2869 = (vector_int32_t &)v2868;
        asc_storealign(buf2814 + 1600, r2869, mask2817);
        vector_uint32_t v2870;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2870, (__ubuf__ uint16_t*) (buf2813 + 1664));
        vector_int32_t &r2871 = (vector_int32_t &)v2870;
        asc_storealign(buf2814 + 1664, r2871, mask2817);
        vector_uint32_t v2872;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2872, (__ubuf__ uint16_t*) (buf2813 + 1728));
        vector_int32_t &r2873 = (vector_int32_t &)v2872;
        asc_storealign(buf2814 + 1728, r2873, mask2817);
        vector_uint32_t v2874;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2874, (__ubuf__ uint16_t*) (buf2813 + 1792));
        vector_int32_t &r2875 = (vector_int32_t &)v2874;
        asc_storealign(buf2814 + 1792, r2875, mask2817);
        vector_uint32_t v2876;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2876, (__ubuf__ uint16_t*) (buf2813 + 1856));
        vector_int32_t &r2877 = (vector_int32_t &)v2876;
        asc_storealign(buf2814 + 1856, r2877, mask2817);
        vector_uint32_t v2878;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2878, (__ubuf__ uint16_t*) (buf2813 + 1920));
        vector_int32_t &r2879 = (vector_int32_t &)v2878;
        asc_storealign(buf2814 + 1920, r2879, mask2817);
        vector_uint32_t v2880;
        asc_loadalign_unpack(*( vector_uint16_t*)&v2880, (__ubuf__ uint16_t*) (buf2813 + 1984));
        vector_int32_t &r2881 = (vector_int32_t &)v2880;
        asc_storealign(buf2814 + 1984, r2881, mask2817);
        vector_int32_t v2882;
        asc_duplicate_scalar(v2882, 2048, mask2817);
        asc_storealign_1st(buf2815 + 0, v2882);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf54(__ubuf__ uint16_t* buf2883, __ubuf__ uint16_t* buf2884)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2884;
    vector_bool mask2885 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask2886 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v2887;
    asc_duplicate_scalar(v2887, 0, mask2885);
    vector_uint16_t v2888;
    asc_duplicate_scalar(v2888, -1, mask2885);
    vector_uint16_t iter2889 = v2887;
    vector_uint16_t iter2890 = v2887;
    for (int32_t i2891 = 0; i2891 < 64; i2891 = (int32_t)((uint32_t)i2891 + (uint32_t)1)) {
        int32_t t2892 = i2891 * 256;
        int32_t t2893 = t2892;
        vector_uint16_t v2894;
        asc_loadalign(v2894, buf2883 + t2893);
        int32_t t2895 = t2892 + 128;
        int32_t t2896 = t2895;
        vector_uint16_t v2897;
        asc_loadalign(v2897, buf2883 + t2896);
        vector_uint8_t &r2898 = (vector_uint8_t &)v2894;
        vector_uint8_t &r2899 = (vector_uint8_t &)v2897;
        vector_uint8_t v2900;
        vector_uint8_t v2901;
        asc_deintlv(v2900, v2901, r2898, r2899);
        vector_uint16_t v2902 = iter2889;
        asc_cumulative_histogram_bin0(v2902, v2901, mask2886);
        vector_uint16_t v2903 = iter2890;
        asc_cumulative_histogram_bin1(v2903, v2901, mask2886);
        iter2889 = v2902;
        iter2890 = v2903;
    }
    vector_uint16_t v2904;
    asc_duplicate_scalar(v2904, 14337, mask2885);
    vector_uint16_t v2905;
    asc_arange(*(vector_int16_t*)&v2905, static_cast<int16_t>(0));
    vector_bool m2906;
    asc_ge(m2906, iter2889, v2904, mask2885);
    vector_uint16_t v2907;
    asc_select(v2907, v2905, v2888, m2906);
    vector_uint16_t v2908;
    asc_arange(*(vector_int16_t*)&v2908, static_cast<int16_t>(128));
    vector_bool m2909;
    asc_ge(m2909, iter2890, v2904, mask2885);
    vector_uint16_t v2910;
    asc_select(v2910, v2908, v2888, m2909);
    vector_uint16_t v2911;
    asc_min(v2911, v2907, v2910, mask2885);
    vector_uint16_t v2912;
    asc_reduce_min(v2912, v2911, mask2885);
    vector_uint16_t v2913;
    asc_duplicate(v2913, v2912, mask2885);
    vector_uint16_t iter2914 = v2887;
    vector_uint16_t iter2915 = v2887;
    for (int32_t i2916 = 0; i2916 < 64; i2916 = (int32_t)((uint32_t)i2916 + (uint32_t)1)) {
        int32_t t2917 = i2916 * 256;
        int32_t t2918 = t2917;
        vector_uint16_t v2919;
        asc_loadalign(v2919, buf2883 + t2918);
        int32_t t2920 = t2917 + 128;
        int32_t t2921 = t2920;
        vector_uint16_t v2922;
        asc_loadalign(v2922, buf2883 + t2921);
        vector_uint16_t v2923;
        asc_shiftright_scalar(v2923, v2919, 8, mask2885);
        vector_uint16_t v2924;
        asc_shiftright_scalar(v2924, v2922, 8, mask2885);
        vector_bool m2925;
        asc_lt(m2925, v2923, v2913, mask2885);
        vector_uint16_t v2926;
        asc_select(v2926, v2887, v2919, m2925);
        vector_bool m2927;
        asc_lt(m2927, v2924, v2913, mask2885);
        vector_uint16_t v2928;
        asc_select(v2928, v2887, v2922, m2927);
        vector_bool m2929;
        asc_gt(m2929, v2923, v2913, mask2885);
        vector_uint16_t v2930;
        asc_select(v2930, v2888, v2926, m2929);
        vector_bool m2931;
        asc_gt(m2931, v2924, v2913, mask2885);
        vector_uint16_t v2932;
        asc_select(v2932, v2888, v2928, m2931);
        vector_uint8_t &r2933 = (vector_uint8_t &)v2930;
        vector_uint8_t &r2934 = (vector_uint8_t &)v2932;
        vector_uint8_t v2935;
        vector_uint8_t v2936;
        asc_deintlv(v2935, v2936, r2933, r2934);
        vector_uint16_t v2937 = iter2914;
        asc_cumulative_histogram_bin0(v2937, v2935, mask2886);
        vector_uint16_t v2938 = iter2915;
        asc_cumulative_histogram_bin1(v2938, v2935, mask2886);
        iter2914 = v2937;
        iter2915 = v2938;
    }
    vector_bool m2939;
    asc_ge(m2939, iter2914, v2904, mask2885);
    vector_uint16_t v2940;
    asc_select(v2940, v2905, v2888, m2939);
    vector_bool m2941;
    asc_ge(m2941, iter2915, v2904, mask2885);
    vector_uint16_t v2942;
    asc_select(v2942, v2908, v2888, m2941);
    vector_uint16_t v2943;
    asc_min(v2943, v2940, v2942, mask2885);
    vector_uint16_t v2944;
    asc_reduce_min(v2944, v2943, mask2885);
    vector_uint16_t v2945;
    asc_duplicate(v2945, v2944, mask2885);
    vector_uint16_t v2946;
    asc_shiftleft_scalar(v2946, v2913, 8, mask2885);
    vector_uint16_t v2947;
    asc_add(v2947, v2946, v2945, mask2885);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i2948 = 0; i2948 < 128; i2948 = (int32_t)((uint32_t)i2948 + (uint32_t)1)) {
        int32_t t2949 = i2948 * 128;
        int16_t t2950 = (int16_t)t2949;
        vector_uint16_t v2951;
        asc_arange(*(vector_int16_t*)&v2951, static_cast<int16_t>(t2950));
        int32_t t2952 = t2949;
        vector_uint16_t v2953;
        asc_loadalign(v2953, buf2883 + t2952);
        vector_bool m2954;
        asc_gt(m2954, v2953, v2947, mask2885);
        vector_uint16_t squeezed2955;
        ca_prim::ca_squeeze_store(buf2884 + 0, squeezed2955, _sua_buf2884, v2951, m2954);
    }
    for (int32_t i2956 = 0; i2956 < 128; i2956 = (int32_t)((uint32_t)i2956 + (uint32_t)1)) {
        int32_t t2957 = i2956 * 128;
        int16_t t2958 = (int16_t)t2957;
        vector_uint16_t v2959;
        asc_arange(*(vector_int16_t*)&v2959, static_cast<int16_t>(t2958));
        int32_t t2960 = t2957;
        vector_uint16_t v2961;
        asc_loadalign(v2961, buf2883 + t2960);
        vector_bool m2962;
        asc_eq(m2962, v2961, v2947, mask2885);
        vector_uint16_t squeezed2963;
        ca_prim::ca_squeeze_store(buf2884 + 0, squeezed2963, _sua_buf2884, v2959, m2962);
    }
    for (int32_t i2964 = 0; i2964 < 1; i2964 = (int32_t)((uint32_t)i2964 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2884 + 0, _sua_buf2884);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_1_v1_kernel_vf55(__ubuf__ uint16_t* buf2965, __ubuf__ uint16_t* buf2966, __ubuf__ uint16_t* buf2967)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf2967;
    vector_bool mask2968 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v2969;
    asc_duplicate_scalar(v2969, 0, mask2968);
    vector_uint16_t v2970;
    asc_duplicate_scalar(v2970, 1, mask2968);
    for (int32_t i2971 = 0; i2971 < 128; i2971 = (int32_t)((uint32_t)i2971 + (uint32_t)1)) {
        int32_t t2972 = i2971 * 128;
        int32_t t2973 = t2972;
        asc_storealign(buf2965 + t2973, v2969, mask2968);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2974 = 0; i2974 < 1; i2974 = (int32_t)((uint32_t)i2974 + (uint32_t)1)) {
        vector_uint16_t v2975;
        asc_loadalign(v2975, buf2966 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2975, mask2968);
        vector_uint16_t v2976;
        asc_loadalign(v2976, buf2966 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2976, mask2968);
        vector_uint16_t v2977;
        asc_loadalign(v2977, buf2966 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2977, mask2968);
        vector_uint16_t v2978;
        asc_loadalign(v2978, buf2966 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2978, mask2968);
        vector_uint16_t v2979;
        asc_loadalign(v2979, buf2966 + 512);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2979, mask2968);
        vector_uint16_t v2980;
        asc_loadalign(v2980, buf2966 + 640);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2980, mask2968);
        vector_uint16_t v2981;
        asc_loadalign(v2981, buf2966 + 768);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2981, mask2968);
        vector_uint16_t v2982;
        asc_loadalign(v2982, buf2966 + 896);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2982, mask2968);
        vector_uint16_t v2983;
        asc_loadalign(v2983, buf2966 + 1024);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2983, mask2968);
        vector_uint16_t v2984;
        asc_loadalign(v2984, buf2966 + 1152);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2984, mask2968);
        vector_uint16_t v2985;
        asc_loadalign(v2985, buf2966 + 1280);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2985, mask2968);
        vector_uint16_t v2986;
        asc_loadalign(v2986, buf2966 + 1408);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2986, mask2968);
        vector_uint16_t v2987;
        asc_loadalign(v2987, buf2966 + 1536);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2987, mask2968);
        vector_uint16_t v2988;
        asc_loadalign(v2988, buf2966 + 1664);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2988, mask2968);
        vector_uint16_t v2989;
        asc_loadalign(v2989, buf2966 + 1792);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2989, mask2968);
        vector_uint16_t v2990;
        asc_loadalign(v2990, buf2966 + 1920);
        asc_scatter((__ubuf__ uint16_t*)(buf2965 + 0), v2970, v2990, mask2968);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i2991 = 0; i2991 < 1; i2991 = (int32_t)((uint32_t)i2991 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i2992 = 0; i2992 < 128; i2992 = (int32_t)((uint32_t)i2992 + (uint32_t)1)) {
        int32_t t2993 = i2992 * 128;
        int32_t t2994 = t2993;
        vector_uint16_t v2995;
        asc_loadalign(v2995, buf2965 + t2994);
        int16_t t2996 = (int16_t)t2993;
        vector_uint16_t v2997;
        asc_arange(*(vector_int16_t*)&v2997, static_cast<int16_t>(t2996));
        vector_bool m2998;
        asc_eq_scalar(m2998, v2995, 1, mask2968);
        vector_uint16_t squeezed2999;
        ca_prim::ca_squeeze_store(buf2967 + 0, squeezed2999, _sua_buf2967, v2997, m2998);
    }
    for (int32_t i3000 = 0; i3000 < 1; i3000 = (int32_t)((uint32_t)i3000 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf2967 + 0, _sua_buf2967);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(512) inline void dsv41_w9_ca_1_v1_kernel_vf56(__ubuf__ uint16_t* buf3001, int32_t arg3002, __ubuf__ uint16_t* buf3003, __ubuf__ int32_t* buf3004)
{
    uint32_t tid3005 = threadIdx.x;
    int64_t t3006 = tid3005;
    uint16_t ld3007 = buf3001[t3006];
    int16_t bitcast3008 = static_cast<int16_t>(ld3007);
    int32_t t3009 = (int32_t)(uint16_t)bitcast3008;
    int32_t t3010 = t3009 % 2048;
    bool cmp3011 = t3010 != 0;
    bool cmp3012 = t3010 < 0;
    bool t3013 = cmp3011 & cmp3012;
    int32_t t3014 = t3009 / 2048;
    int32_t t3015 = (int32_t)(uint8_t)t3013;
    int32_t t3016 = (int32_t)((uint32_t)t3014 - (uint32_t)t3015);
    int32_t t3017 = (int32_t)((uint32_t)arg3002 * (uint32_t)t3016);
    int32_t t3018 = t3017 % 8;
    bool cmp3019 = t3018 != 0;
    bool cmp3020 = t3018 < 0;
    bool t3021 = cmp3019 & cmp3020;
    int32_t t3022 = t3017 / 8;
    int32_t t3023 = (int32_t)(uint8_t)t3021;
    int32_t t3024 = (int32_t)((uint32_t)t3022 - (uint32_t)t3023);
    int32_t t3025 = (int32_t)((uint32_t)t3024 * (uint32_t)16);
    int64_t t3026 = (int64_t)(uint16_t)bitcast3008;
    int64_t t3027 = t3026;
    uint16_t ld3028 = buf3003[t3027];
    int16_t bitcast3029 = static_cast<int16_t>(ld3028);
    int32_t t3030 = (int32_t)(uint16_t)bitcast3029;
    int32_t t3031 = (int32_t)((uint32_t)t3025 + (uint32_t)t3030);
    buf3004[t3006] = t3031;
    int32_t t3032 = (int32_t)((uint32_t)tid3005 + (uint32_t)512);
    int64_t t3033 = t3032;
    uint16_t ld3034 = buf3001[t3033];
    int16_t bitcast3035 = static_cast<int16_t>(ld3034);
    int32_t t3036 = (int32_t)(uint16_t)bitcast3035;
    int32_t t3037 = t3036 % 2048;
    bool cmp3038 = t3037 != 0;
    bool cmp3039 = t3037 < 0;
    bool t3040 = cmp3038 & cmp3039;
    int32_t t3041 = t3036 / 2048;
    int32_t t3042 = (int32_t)(uint8_t)t3040;
    int32_t t3043 = (int32_t)((uint32_t)t3041 - (uint32_t)t3042);
    int32_t t3044 = (int32_t)((uint32_t)arg3002 * (uint32_t)t3043);
    int32_t t3045 = t3044 % 8;
    bool cmp3046 = t3045 != 0;
    bool cmp3047 = t3045 < 0;
    bool t3048 = cmp3046 & cmp3047;
    int32_t t3049 = t3044 / 8;
    int32_t t3050 = (int32_t)(uint8_t)t3048;
    int32_t t3051 = (int32_t)((uint32_t)t3049 - (uint32_t)t3050);
    int32_t t3052 = (int32_t)((uint32_t)t3051 * (uint32_t)16);
    int64_t t3053 = (int64_t)(uint16_t)bitcast3035;
    int64_t t3054 = t3053;
    uint16_t ld3055 = buf3003[t3054];
    int16_t bitcast3056 = static_cast<int16_t>(ld3055);
    int32_t t3057 = (int32_t)(uint16_t)bitcast3056;
    int32_t t3058 = (int32_t)((uint32_t)t3052 + (uint32_t)t3057);
    buf3004[t3033] = t3058;
    int32_t t3059 = (int32_t)((uint32_t)tid3005 + (uint32_t)1024);
    int64_t t3060 = t3059;
    uint16_t ld3061 = buf3001[t3060];
    int16_t bitcast3062 = static_cast<int16_t>(ld3061);
    int32_t t3063 = (int32_t)(uint16_t)bitcast3062;
    int32_t t3064 = t3063 % 2048;
    bool cmp3065 = t3064 != 0;
    bool cmp3066 = t3064 < 0;
    bool t3067 = cmp3065 & cmp3066;
    int32_t t3068 = t3063 / 2048;
    int32_t t3069 = (int32_t)(uint8_t)t3067;
    int32_t t3070 = (int32_t)((uint32_t)t3068 - (uint32_t)t3069);
    int32_t t3071 = (int32_t)((uint32_t)arg3002 * (uint32_t)t3070);
    int32_t t3072 = t3071 % 8;
    bool cmp3073 = t3072 != 0;
    bool cmp3074 = t3072 < 0;
    bool t3075 = cmp3073 & cmp3074;
    int32_t t3076 = t3071 / 8;
    int32_t t3077 = (int32_t)(uint8_t)t3075;
    int32_t t3078 = (int32_t)((uint32_t)t3076 - (uint32_t)t3077);
    int32_t t3079 = (int32_t)((uint32_t)t3078 * (uint32_t)16);
    int64_t t3080 = (int64_t)(uint16_t)bitcast3062;
    int64_t t3081 = t3080;
    uint16_t ld3082 = buf3003[t3081];
    int16_t bitcast3083 = static_cast<int16_t>(ld3082);
    int32_t t3084 = (int32_t)(uint16_t)bitcast3083;
    int32_t t3085 = (int32_t)((uint32_t)t3079 + (uint32_t)t3084);
    buf3004[t3060] = t3085;
    int32_t t3086 = (int32_t)((uint32_t)tid3005 + (uint32_t)1536);
    int64_t t3087 = t3086;
    uint16_t ld3088 = buf3001[t3087];
    int16_t bitcast3089 = static_cast<int16_t>(ld3088);
    int32_t t3090 = (int32_t)(uint16_t)bitcast3089;
    int32_t t3091 = t3090 % 2048;
    bool cmp3092 = t3091 != 0;
    bool cmp3093 = t3091 < 0;
    bool t3094 = cmp3092 & cmp3093;
    int32_t t3095 = t3090 / 2048;
    int32_t t3096 = (int32_t)(uint8_t)t3094;
    int32_t t3097 = (int32_t)((uint32_t)t3095 - (uint32_t)t3096);
    int32_t t3098 = (int32_t)((uint32_t)arg3002 * (uint32_t)t3097);
    int32_t t3099 = t3098 % 8;
    bool cmp3100 = t3099 != 0;
    bool cmp3101 = t3099 < 0;
    bool t3102 = cmp3100 & cmp3101;
    int32_t t3103 = t3098 / 8;
    int32_t t3104 = (int32_t)(uint8_t)t3102;
    int32_t t3105 = (int32_t)((uint32_t)t3103 - (uint32_t)t3104);
    int32_t t3106 = (int32_t)((uint32_t)t3105 * (uint32_t)16);
    int64_t t3107 = (int64_t)(uint16_t)bitcast3089;
    int64_t t3108 = t3107;
    uint16_t ld3109 = buf3003[t3108];
    int16_t bitcast3110 = static_cast<int16_t>(ld3109);
    int32_t t3111 = (int32_t)(uint16_t)bitcast3110;
    int32_t t3112 = (int32_t)((uint32_t)t3106 + (uint32_t)t3111);
    buf3004[t3087] = t3112;
}

__aicore__ inline void run(__ubuf__ uint8_t* shared_ca, const __gm__ uint64_t* peer_ptrs, uint64_t local_base, int32_t my_rank, KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss gm0_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm1_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm2_arg, KernelArgTensor_uint8_t_3d_Device_sss_sss gm3_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm27_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm28_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm4_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm5_arg, KernelArgTensor_float_2d_Device_ss_ss gm29_arg, KernelArgTensor_float_2d_Device_ss_ss gm30_arg, KernelArgTensor_int64_t_1d_Device_s_s gm31_arg, KernelArgTensor_uint8_t_2d_Device_ds_ss gm32_arg, KernelArgTensor_float_3d_Device_sss_sss gm6_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm7_arg, KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss gm8_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm53_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm54_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm33_arg, int64_t arg59, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm9_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm10_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm11_arg, KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss gm12_arg, KernelArgTensor_float_2d_Device_ss_ss gm13_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm14_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm15_arg, KernelArgTensor_float_2d_Device_ss_ss gm34_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm16_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm17_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm35_arg, KernelArgTensor_float_2d_Device_ss_ss gm36_arg, KernelArgTensor_float_2d_Device_ss_ss gm37_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm18_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm55_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm56_arg, KernelArgTensor_uint32_t_1d_Device_s_s gm57_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm38_arg, KernelArgTensor_int64_t_1d_Device_s_s gm39_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm40_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm41_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm42_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm43_arg, int64_t arg60, int64_t arg61, int64_t arg62, int64_t arg63, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm19_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm20_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm21_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm44_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm22_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm23_arg, KernelArgTensor_int32_t_2d_Device_sd_ds gm24_arg, KernelArgTensor_int64_t_1d_Device_s_s gm45_arg, KernelArgTensor_int32_t_1d_Device_s_s gm25_arg, KernelArgTensor_int32_t_1d_Device_s_s gm26_arg, KernelArgTensor_int32_t_1d_Device_s_s gm58_arg, KernelArgTensor_uint16_t_2d_Device_sd_ds gm46_arg, KernelArgTensor_uint16_t_2d_Device_sd_ds gm47_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm48_arg, KernelArgTensor_int32_t_1d_Device_s_s gm49_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm50_arg, KernelArgTensor_int32_t_1d_Device_s_s gm51_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm52_arg, int64_t arg64, float arg65, float arg66, float arg67, float arg68)
{
    __gm__ fp8_e4m3fn_t* gm0 = gm0_arg.ptr;
    __gm__ uint8_t* gm1 = gm1_arg.ptr;
    __gm__ uint8_t* gm2 = gm2_arg.ptr;
    __gm__ uint8_t* gm3 = gm3_arg.ptr;
    __gm__ bfloat16_t* gm27 = gm27_arg.ptr;
    __gm__ bfloat16_t* gm28 = gm28_arg.ptr;
    __gm__ uint8_t* gm4 = gm4_arg.ptr;
    __gm__ uint8_t* gm5 = gm5_arg.ptr;
    __gm__ float* gm29 = gm29_arg.ptr;
    __gm__ float* gm30 = gm30_arg.ptr;
    __gm__ int64_t* gm31 = gm31_arg.ptr;
    __gm__ uint8_t* gm32 = gm32_arg.ptr;
    __gm__ float* gm6 = gm6_arg.ptr;
    __gm__ uint8_t* gm7 = gm7_arg.ptr;
    __gm__ fp8_e4m3fn_t* gm8 = gm8_arg.ptr;
    __gm__ uint8_t* gm53 = gm53_arg.ptr;
    __gm__ bfloat16_t* gm54 = gm54_arg.ptr;
    __gm__ bfloat16_t* gm33 = gm33_arg.ptr;
    __gm__ bfloat16_t* gm9 = gm9_arg.ptr;
    __gm__ uint8_t* gm10 = gm10_arg.ptr;
    __gm__ uint8_t* gm11 = gm11_arg.ptr;
    __gm__ bfloat16_t* gm12 = gm12_arg.ptr;
    __gm__ float* gm13 = gm13_arg.ptr;
    __gm__ uint8_t* gm14 = gm14_arg.ptr;
    __gm__ uint8_t* gm15 = gm15_arg.ptr;
    __gm__ float* gm34 = gm34_arg.ptr;
    __gm__ bfloat16_t* gm16 = gm16_arg.ptr;
    __gm__ bfloat16_t* gm17 = gm17_arg.ptr;
    __gm__ bfloat16_t* gm35 = gm35_arg.ptr;
    __gm__ float* gm36 = gm36_arg.ptr;
    __gm__ float* gm37 = gm37_arg.ptr;
    __gm__ bfloat16_t* gm18 = gm18_arg.ptr;
    __gm__ bfloat16_t* gm55 = gm55_arg.ptr;
    __gm__ uint8_t* gm56 = gm56_arg.ptr;
    __gm__ uint32_t* gm57 = gm57_arg.ptr;
    __gm__ int32_t* gm38 = gm38_arg.ptr;
    __gm__ int64_t* gm39 = gm39_arg.ptr;
    __gm__ uint8_t* gm40 = gm40_arg.ptr;
    __gm__ uint8_t* gm41 = gm41_arg.ptr;
    __gm__ uint8_t* gm42 = gm42_arg.ptr;
    __gm__ uint8_t* gm43 = gm43_arg.ptr;
    __gm__ bfloat16_t* gm19 = gm19_arg.ptr;
    __gm__ bfloat16_t* gm20 = gm20_arg.ptr;
    __gm__ bfloat16_t* gm21 = gm21_arg.ptr;
    __gm__ bfloat16_t* gm44 = gm44_arg.ptr;
    __gm__ uint8_t* gm22 = gm22_arg.ptr;
    __gm__ uint8_t* gm23 = gm23_arg.ptr;
    __gm__ int32_t* gm24 = gm24_arg.ptr;
    __gm__ int64_t* gm45 = gm45_arg.ptr;
    __gm__ int32_t* gm25 = gm25_arg.ptr;
    __gm__ int32_t* gm26 = gm26_arg.ptr;
    __gm__ int32_t* gm58 = gm58_arg.ptr;
    __gm__ uint16_t* gm46 = gm46_arg.ptr;
    __gm__ uint16_t* gm47 = gm47_arg.ptr;
    __gm__ int32_t* gm48 = gm48_arg.ptr;
    __gm__ int32_t* gm49 = gm49_arg.ptr;
    __gm__ int32_t* gm50 = gm50_arg.ptr;
    __gm__ int32_t* gm51 = gm51_arg.ptr;
    __gm__ uint8_t* gm52 = gm52_arg.ptr;
    asc_init();
    asc_set_ctrl(0x1000000000000008ULL | (asc_get_ctrl() & (1ULL << 48)));  // reset CTRL like AscendC InitSocState
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
    asc_set_l0c2gm_config(0, 0, false);
    asc_set_l0c2gm_nz2nd(0, 0, 0);
    asc_set_l0c_copy_prequant(0);
    asc_set_l0c2gm_quant_post(0);
    asc_set_l0c2gm_relu_alpha(0);
    float ca_lrelu_alpha = 0.0f;
    asc_set_l0c2gm_lrelu_alpha(ca_lrelu_alpha);
    asc_set_l0c2gm_channel_para(0);
    asc_set_copy_pad_val(static_cast<uint32_t>(0));
    asc_set_ndim_pad_value(static_cast<uint32_t>(0));
    asc_set_gm2l1_pad(static_cast<uint32_t>(0));
    asc_set_l13d_padding(static_cast<uint64_t>(0));
    asc_set_l12l0_padding_val(static_cast<uint64_t>(0));

    __ubuf__ uint8_t* ub_storage3299 = shared_ca;
    __ubuf__ bfloat16_t* buf3113 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ bfloat16_t* buf3114 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 4096);
    __ubuf__ bfloat16_t* buf3115 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ bfloat16_t* buf3116 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8192);
    __ubuf__ bfloat16_t* buf3117 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 16384);
    __ubuf__ bfloat16_t* buf3118 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 24576);
    __ubuf__ bfloat16_t* buf3182 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ bfloat16_t* buf3183 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 4096);
    __ubuf__ float* buf3184 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8192);
    __ubuf__ float* buf3185 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 9728 + ca_m::kUbShiftSin);
    __ubuf__ bfloat16_t* buf3186 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 11264 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf3187 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 13824 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3188 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 16384 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3189 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 21504 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf3190 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 26624 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf3191 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 28160 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf3192 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 28416 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf3193 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 28672 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf3194 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 29696 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3195 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 30720 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3196 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 31232 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3197 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 31744 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3198 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 34048 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf3199 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 36096 + ca_m::kUbShiftBody);
    __ubuf__ uint16_t* buf3200 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 36672 + ca_m::kUbShiftBody);
    __ubuf__ uint16_t* buf3201 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 36800 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3202 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 37312 + ca_m::kUbShiftBody);
    __ubuf__ float* buf3203 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 41408 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf3204 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 41664 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf3205 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 42048 + ca_m::kUbShiftSf);
    __ubuf__ uint8_t* buf3206 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 42304 + ca_m::kUbShiftSf);
    __ubuf__ bfloat16_t* buf3207 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ bfloat16_t* buf3208 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 1024);
    __ubuf__ float* buf3209 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2048);
    __ubuf__ bfloat16_t* buf3210 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 4096);
    __ubuf__ bfloat16_t* buf3211 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ float* buf3212 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 1024);
    __ubuf__ float* buf3213 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 1536);
    __ubuf__ float* buf3214 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2048);
    __ubuf__ bfloat16_t* buf3215 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2560);
    __ubuf__ bfloat16_t* buf3216 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2816);
    __ubuf__ float* buf3217 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 3072);
    __ubuf__ float* buf3218 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 3584);
    __ubuf__ float* buf3219 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 4096);
    __ubuf__ float* buf3220 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 4608);
    __ubuf__ bfloat16_t* buf3221 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 5120);
    __ubuf__ uint16_t* buf3222 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 5376);
    __ubuf__ uint8_t* buf3223 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 5408);
    __ubuf__ uint8_t* buf3224 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 5472);
    __ubuf__ bfloat16_t* buf3225 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ bfloat16_t* buf3226 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8192);
    __ubuf__ bfloat16_t* buf3227 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 16384);
    __ubuf__ bfloat16_t* buf3228 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 24576);
    __ubuf__ float* buf3229 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 32768);
    __ubuf__ bfloat16_t* buf3230 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 32896);
    __ubuf__ uint16_t* buf3231 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 32960);
    __ubuf__ uint16_t* buf3232 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 33216);
    __ubuf__ uint16_t* buf3233 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 33472);
    __ubuf__ uint16_t* buf3234 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 33728);
    __ubuf__ uint16_t* buf3235 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 33984);
    __ubuf__ uint16_t* buf3236 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 34240);
    __ubuf__ uint16_t* buf3237 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 34496);
    __ubuf__ uint16_t* buf3238 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 34752);
    __ubuf__ int32_t* buf3239 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ int32_t* buf3240 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2048);
    __ubuf__ int32_t* buf3241 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ int32_t* buf3242 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8192);
    __ubuf__ int32_t* buf3243 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ int32_t* buf3244 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2048);
    __ubuf__ uint16_t* buf3245 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2080);
    __ubuf__ uint16_t* buf3246 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 34848);
    __ubuf__ uint16_t* buf3247 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 67616);
    __ubuf__ uint16_t* buf3248 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 100384);
    __ubuf__ int32_t* buf3249 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ int32_t* buf3250 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8192);
    __ubuf__ uint16_t* buf3251 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8224);
    __ubuf__ uint16_t* buf3252 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 41504);
    __ubuf__ uint16_t* buf3253 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 74784);
    __ubuf__ uint16_t* buf3254 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 108064);
    __ubuf__ uint16_t* buf3255 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ int32_t* buf3256 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 1024);
    __ubuf__ uint16_t* buf3257 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 3072);
    __ubuf__ uint16_t* buf3258 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 3072);
    __ubuf__ uint16_t* buf3259 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 35840);
    __ubuf__ uint16_t* buf3260 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 68608);
    __ubuf__ uint16_t* buf3261 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 101376);
    __ubuf__ uint16_t* buf3262 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 3072);
    __ubuf__ uint16_t* buf3263 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 35840);
    __ubuf__ uint16_t* buf3264 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 68608);
    __ubuf__ uint16_t* buf3265 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 101376);
    __ubuf__ uint16_t* buf3266 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 102400);
    __ubuf__ int32_t* buf3267 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 104448);
    __ubuf__ uint16_t* buf3268 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 108544);
    __ubuf__ uint16_t* buf3269 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ uint16_t* buf3270 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ uint16_t* buf3271 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 33280);
    __ubuf__ uint16_t* buf3272 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 66560);
    __ubuf__ uint16_t* buf3273 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 99840);
    __ubuf__ uint16_t* buf3274 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 103936);
    __ubuf__ uint64_t* buf3275 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 109568);
    __ubuf__ uint64_t* buf3276 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 109632);
    __ubuf__ uint64_t* buf3277 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 110144);
    __ubuf__ int32_t* buf3278 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ int32_t* buf3279 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2048);
    __ubuf__ uint64_t* buf3280 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2080);
    __ubuf__ uint16_t* buf3281 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 2144);
    __ubuf__ int32_t* buf3282 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 10336);
    __ubuf__ uint16_t* buf3283 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 26720);
    __ubuf__ uint16_t* buf3284 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 34912);
    __ubuf__ uint16_t* buf3285 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 43104);
    __ubuf__ int32_t* buf3286 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 0);
    __ubuf__ int32_t* buf3287 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8192);
    __ubuf__ uint64_t* buf3288 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8224);
    __ubuf__ uint16_t* buf3289 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8288);
    __ubuf__ uint16_t* buf3290 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 41568);
    __ubuf__ uint16_t* buf3291 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 74848);
    __ubuf__ uint16_t* buf3292 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 108128);
    __ubuf__ uint16_t* buf3293 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 8288);
    __ubuf__ uint16_t* buf3294 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 41056);
    __ubuf__ uint16_t* buf3295 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 73824);
    __ubuf__ uint16_t* buf3296 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 106592);
    __ubuf__ uint16_t* buf3297 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 139360);
    __ubuf__ uint64_t* buf3298 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage3299) + 143456);
    __ca__ bfloat16_t* buf3119 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(8192);
    __cb__ bfloat16_t* buf3120 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(57344);
    __cc__ float* buf3121 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf3122 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __ca__ bfloat16_t* buf3123 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cb__ bfloat16_t* buf3124 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp4x2_e2m1_t* buf3125 = (__ca__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf3126 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf3127 = (__cc__ float*)(uintptr_t)(uint64_t)(32768);
    __cc__ float* buf3128 = (__cc__ float*)(uintptr_t)(uint64_t)(98304);
    __cc__ float* buf3129 = (__cc__ float*)(uintptr_t)(uint64_t)(65536);
    __cb__ fp4x2_e2m1_t* buf3130 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp4x2_e2m1_t* buf3131 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(8192);
    __cb__ fp4x2_e2m1_t* buf3132 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(24576);
    __cb__ fp4x2_e2m1_t* buf3133 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(16384);
    __cbuf__ fp8_e8m0_t* buf3134 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(37376);
    __cbuf__ fp8_e8m0_t* buf3135 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(37888);
    __cbuf__ fp8_e8m0_t* buf3136 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(38912);
    __cbuf__ fp8_e8m0_t* buf3137 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(38400);
    __cbuf__ fp4x2_e2m1_t* buf3138 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(4096);
    __cbuf__ fp4x2_e2m1_t* buf3139 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(12288);
    __cbuf__ fp4x2_e2m1_t* buf3140 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(28672);
    __cbuf__ fp4x2_e2m1_t* buf3141 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(20480);
    __cbuf__ fp8_e8m0_t* buf3142 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(36864);
    __cbuf__ fp4x2_e2m1_t* buf3143 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ bfloat16_t* buf3144 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(16384);
    __cbuf__ bfloat16_t* buf3145 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cb__ bfloat16_t* buf3146 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(32768);
    __cb__ bfloat16_t* buf3147 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ bfloat16_t* buf3148 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ca__ bfloat16_t* buf3149 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(32768);
    __ca__ bfloat16_t* buf3150 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ bfloat16_t* buf3151 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(163840);
    __cbuf__ bfloat16_t* buf3152 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(229376);
    __cbuf__ bfloat16_t* buf3153 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(196608);
    __cbuf__ fp8_e8m0_t* buf3154 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(185344);
    __cbuf__ fp8_e4m3fn_t* buf3155 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(21504);
    __cbuf__ fp8_e8m0_t* buf3156 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(20480);
    __cbuf__ fp8_e4m3fn_t* buf3157 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf3158 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(32768);
    __cb__ fp8_e4m3fn_t* buf3159 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf3160 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf3161 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf3162 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e8m0_t* buf3163 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(354304);
    __cbuf__ fp8_e4m3fn_t* buf3164 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(190464);
    __cc__ float* buf3165 = (__cc__ float*)(uintptr_t)(uint64_t)(8192);
    __cbuf__ bfloat16_t* buf3166 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(348672);
    __cbuf__ bfloat16_t* buf3167 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(338432);
    __cc__ float* buf3168 = (__cc__ float*)(uintptr_t)(uint64_t)(7168);
    __cbuf__ fp8_e8m0_t* buf3169 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(329216);
    __cbuf__ fp8_e8m0_t* buf3170 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(40960);
    __cbuf__ fp8_e4m3fn_t* buf3171 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf3172 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(28672);
    __cb__ fp8_e4m3fn_t* buf3173 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf3174 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf3175 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e4m3fn_t* buf3176 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(42496);
    __cbuf__ fp8_e4m3fn_t* buf3177 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(99840);
    __cbuf__ fp8_e4m3fn_t* buf3178 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(157184);
    __cbuf__ fp8_e4m3fn_t* buf3179 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(271872);
    __cbuf__ fp8_e4m3fn_t* buf3180 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(214528);
    __cc__ float* buf3181 = (__cc__ float*)(uintptr_t)(uint64_t)(0);

    if ASCEND_IS_AIC {
        int64_t s3300 = static_cast<int64_t>(block_idx);
        int64_t t3301 = s3300 % 2;
        int64_t t3302 = s3300 / 2;
        __cbuf__ fp8_e4m3fn_t* view_root3303 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3171) + 0);
        int64_t t3304 = t3301 * 2560;
        int64_t t3305 = t3304;
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(view_root3303 + 0), (__gm__ int8_t*)(gm0 + t3305), 5120, 0, kResM, 2560, 0, false);
        __cbuf__ fp8_e8m0_t* view_root3306 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3170) + 0);
        int64_t t3307 = t3301 * 10240;
        int64_t t3308 = (int64_t)((uint64_t)t3307 / (uint64_t)8);
        int64_t t3309 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm1) + (uint64_t)t3308);
        __gm__ fp8_e8m0_t* root3310 = (__gm__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(t3309);
        asc_lock(PIPE_MTE2, 1);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(40) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)(view_root3306 + 0), (__gm__ int16_t*)(root3310 + 0), 32, 0, 40, kResM, 0, false);
        asc_unlock(PIPE_MTE2, 1);
        __cbuf__ fp8_e8m0_t* view_root3311 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3169) + 0);
        int64_t t3312 = (int64_t)((uint64_t)s3300 * (uint64_t)71680);
        int64_t t3313 = (int64_t)((uint64_t)t3312 / (uint64_t)8);
        int64_t t3314 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm3) + (uint64_t)t3313);
        __gm__ fp8_e8m0_t* root3315 = (__gm__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(t3314);
        asc_lock(PIPE_MTE2, 7);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(40) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root3311 + 0), (__gm__ int16_t*)(root3315 + 0), 80, 4, 40, 112, 0, false);
        asc_unlock(PIPE_MTE2, 7);
        int64_t iter3316 = 16;
        int64_t iter3317 = 112;
        int64_t iter3318 = 7;
        int64_t iter3319 = 1;
        int64_t iter3320 = 0;
        #pragma unroll 5
        for (int64_t i3321 = 0; i3321 < 5; i3321 = (int64_t)((uint64_t)i3321 + (uint64_t)1)) {
            int64_t t3322 = (int64_t)((uint64_t)s3300 * (uint64_t)5);
            int64_t t3323 = (int64_t)((uint64_t)t3322 + (uint64_t)i3321);
            int64_t t3324 = (int64_t)((uint64_t)t3323 * (uint64_t)57344);
            bool cmp3325 = iter3320 == 3;
            int64_t sel3326 = cmp3325 ? reinterpret_cast<uint64_t>(buf3180) : reinterpret_cast<uint64_t>(buf3179);
            bool cmp3327 = iter3320 == 2;
            int64_t sel3328 = cmp3327 ? reinterpret_cast<uint64_t>(buf3178) : sel3326;
            bool cmp3329 = iter3320 == 1;
            int64_t sel3330 = cmp3329 ? reinterpret_cast<uint64_t>(buf3177) : sel3328;
            bool cmp3331 = iter3320 == 0;
            int64_t sel3332 = cmp3331 ? reinterpret_cast<uint64_t>(buf3176) : sel3330;
            int64_t sel3333 = cmp3325 ? 5 : 6;
            int64_t sel3334 = cmp3327 ? 4 : sel3333;
            int64_t sel3335 = cmp3329 ? 3 : sel3334;
            int64_t sel3336 = cmp3331 ? 2 : sel3335;
            int64_t t3337 = iter3320 + 1;
            int64_t t3338 = (int64_t)((uint64_t)t3337 % (uint64_t)5);
            __cbuf__ fp8_e4m3fn_t* selected_root3339 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel3332);
            asc_lock(PIPE_MTE2, sel3336);
            {
                asc_set_gm2l1_loop_size(1, 1);
                asc_set_gm2l1_loop1_stride(0, 0);
                asc_set_gm2l1_loop2_stride(0, 0);
                uint8_t dma_pad = static_cast<uint8_t>(0);
                asc_set_gm2l1_pad(static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&dma_pad)));
                asc_copy_gm2l1_align((__cbuf__ uint8_t*)((__cbuf__ uint8_t*)selected_root3339 + 0), (__gm__ uint8_t*)((__gm__ uint8_t*)gm2 + t3324), 1, 57344, 0, 0, false, static_cast<uint8_t>(4), (uint64_t)0, 57344);
                asc_set_gm2l1_loop_size(1, 1);
                asc_set_gm2l1_loop1_stride(0, 0);
                asc_set_gm2l1_loop2_stride(0, 0);
                asc_set_gm2l1_pad(static_cast<uint32_t>(0));
            }
            asc_unlock(PIPE_MTE2, sel3336);
            int64_t iter3340 = iter3316;
            int64_t iter3341 = iter3317;
            int64_t iter3342 = iter3318;
            int64_t iter3343 = iter3319;
            int64_t iter3344 = 0;
            #pragma unroll 2
            for (int64_t i3345 = 0; i3345 < 2; i3345 = (int64_t)((uint64_t)i3345 + (uint64_t)1)) {
                int64_t t3346 = i3321 * 2;
                int64_t t3347 = t3346 + i3345;
                bool cmp3348 = iter3344 == 0;
                int64_t sel3349 = cmp3348 ? reinterpret_cast<uint64_t>(buf3175) : reinterpret_cast<uint64_t>(buf3174);
                int64_t sel3350 = cmp3348 ? 8 : 9;
                int64_t t3351 = iter3344 + 1;
                int64_t t3352 = (int64_t)((uint64_t)t3351 % (uint64_t)2);
                int64_t sel3353 = cmp3348 ? reinterpret_cast<uint64_t>(buf3173) : reinterpret_cast<uint64_t>(buf3172);
                int64_t sel3354 = cmp3348 ? 10 : 11;
                __ca__ fp8_e4m3fn_t* selected_root3355 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel3349);
                int64_t t3356 = t3347 * 4096;
                int64_t t3357 = t3356;
                int64_t t3358 = t3347 * 8;
                int64_t t3359 = t3358;
                int64_t t3360 = t3359 * 512;
                int64_t t3361 = t3357 - t3360;
                int64_t t3362 = t3347 * 128;
                int64_t t3363 = (int64_t)((uint64_t)t3359 / (uint64_t)2);
                int64_t t3364 = t3363;
                int64_t t3365 = t3364 * 32;
                int64_t t3366 = t3362 - t3365;
                uint64_t selected_root3367 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root3355)) / 16;
                asc_lock(PIPE_MTE1, sel3350);
                asc_lock(PIPE_MTE1, 1);
                int32_t t3368 = (int32_t)t3358;
                asc_copy_l12l0a(selected_root3355 + 0, view_root3303 + t3361, 0, t3368, 1, 8, 1, 1);
                int64_t t3369 = t3366;
                int32_t t3370 = (int32_t)t3364;
                asc_copy_l12l0a_mx(selected_root3367, (__cbuf__ fp8_e8m0_t*)(view_root3306 + t3369), 0, t3370, 1, 4, 40, 4);
                asc_unlock(PIPE_MTE1, 1);
                asc_unlock(PIPE_MTE1, sel3350);
                __cb__ fp8_e4m3fn_t* selected_root3371 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel3353);
                int64_t t3372 = i3345 * 28672;
                int64_t t3373 = t3372;
                int64_t t3374 = i3345 * 8;
                int64_t t3375 = t3374;
                int64_t t3376 = t3375 * 3584;
                int64_t t3377 = t3373 - t3376;
                uint64_t selected_root3378 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root3371)) / 16;
                asc_lock(PIPE_MTE1, sel3354);
                asc_lock(PIPE_MTE1, sel3336);
                asc_lock(PIPE_MTE1, 7);
                int32_t t3379 = (int32_t)t3374;
                asc_copy_l12l0b(selected_root3371 + 0, selected_root3339 + t3377, 0, t3379, 7, 8, 7, 7);
                asc_copy_l12l0b_mx(selected_root3378, (__cbuf__ fp8_e8m0_t*)(view_root3311 + t3369), 0, t3370, 7, 4, 40, 4);
                asc_unlock(PIPE_MTE1, 7);
                asc_unlock(PIPE_MTE1, sel3336);
                asc_unlock(PIPE_MTE1, sel3354);
                bool cmp3380 = t3347 == 0;
                bool cmp3381 = t3347 == 9;
                int64_t sel3382 = cmp3381 ? 3 : 2;
                int32_t t3383 = (int32_t)sel3382;
                __cc__ float* selected_root3384 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf3181));
                if (cmp3380) {
                    asc_lock(PIPE_M, sel3350);
                    asc_lock(PIPE_M, sel3354);
                    asc_mmad_mx(selected_root3384 + 0, selected_root3355, selected_root3371, 16, 256, 112, t3383, true, false, true);
                    asc_unlock(PIPE_M, sel3354);
                    asc_unlock(PIPE_M, sel3350);
                } else {
                    asc_lock(PIPE_M, sel3350);
                    asc_lock(PIPE_M, sel3354);
                    asc_mmad_mx(selected_root3384 + 0, selected_root3355, selected_root3371, 16, 256, 112, t3383, true, false, false);
                    asc_unlock(PIPE_M, sel3354);
                    asc_unlock(PIPE_M, sel3350);
                }
                iter3340 = 16;
                iter3341 = 112;
                iter3342 = 7;
                iter3343 = 1;
                iter3344 = t3352;
            }
            iter3316 = iter3340;
            iter3317 = iter3341;
            iter3318 = iter3342;
            iter3319 = iter3343;
            iter3320 = t3338;
        }
        int64_t t3385 = t3301 * (ca_m::kM * 1792);
        int64_t t3386 = (int64_t)((uint64_t)t3302 * (uint64_t)112);
        int64_t t3387 = (int64_t)((uint64_t)t3385 + (uint64_t)t3386);
        int64_t t3388 = (int64_t)((uint64_t)t3387 * (uint64_t)4);
        int64_t t3389 = (int64_t)((uint64_t)t3388 / (uint64_t)32);
        int64_t t3390 = (int64_t)((uint64_t)t3389 * (uint64_t)8);
        __cc__ float* selected_root3391 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf3181));
        int32_t t3392 = (int32_t)iter3317;
        int64_t t3393 = t3390;
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2gm(gm6 + t3393, selected_root3391, t3392, kResM, 1792, 16, 0, 0, 3, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
        __cbuf__ bfloat16_t* view_root3394 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3167) + 0);
        int64_t t3395 = (int64_t)((uint64_t)t3302 * (uint64_t)320);
        asc_lock(PIPE_MTE2, 12);
        int64_t t3396 = t3395;
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz(view_root3394 + 0, gm9 + t3396, 10240, 0, kResM, 320, 0, false);
        asc_unlock(PIPE_MTE2, 12);
        __cbuf__ bfloat16_t* view_root3397 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3166) + 0);
        int64_t t3398 = t3301 * 16;
        int64_t t3399 = t3398;
        int64_t t3400 = (int64_t)((uint64_t)t3396 / (uint64_t)16);
        int64_t t3401 = t3400 * 512;
        int64_t t3402 = (int64_t)((uint64_t)t3399 / (uint64_t)16);
        int64_t t3403 = t3402 * 256;
        int64_t t3404 = t3401 + t3403;
        asc_lock(PIPE_MTE2, 13);
        asc_set_gm2l1_pad(static_cast<uint32_t>(0u));
        asc_copy_gm2l1_align(view_root3397 + 0, gm12 + t3404, 20, 512, 0, 0, false, 4, 1024, 512);
        asc_unlock(PIPE_MTE2, 13);
        #pragma unroll 2
        for (int64_t i3405 = 0; i3405 < 2; i3405 = (int64_t)((uint64_t)i3405 + (uint64_t)1)) {
            __ca__ bfloat16_t* view_root3406 = reinterpret_cast<__ca__ bfloat16_t*>(reinterpret_cast<__ca__ uint8_t*>(buf3119) + 0);
            int64_t t3407 = i3405 * 2560;
            int64_t t3408 = t3407;
            int64_t t3409 = i3405 * 10;
            int64_t t3410 = t3409;
            int64_t t3411 = t3410 * 256;
            int64_t t3412 = t3408 - t3411;
            asc_lock(PIPE_MTE1, 14);
            asc_lock(PIPE_MTE1, 12);
            int32_t t3413 = (int32_t)t3409;
            asc_copy_l12l0a(view_root3406 + 0, view_root3394 + t3412, 0, t3413, 1, 10, 1, 1);
            asc_unlock(PIPE_MTE1, 12);
            asc_unlock(PIPE_MTE1, 14);
            __cb__ bfloat16_t* view_root3414 = reinterpret_cast<__cb__ bfloat16_t*>(reinterpret_cast<__cb__ uint8_t*>(buf3120) + 0);
            asc_lock(PIPE_MTE1, 15);
            asc_lock(PIPE_MTE1, 13);
            asc_copy_l12l0b(view_root3414 + 0, view_root3397 + t3412, 0, t3413, 1, 10, 1, 1);
            asc_unlock(PIPE_MTE1, 13);
            asc_unlock(PIPE_MTE1, 15);
            bool cmp3415 = i3405 == 0;
            bool cmp3416 = i3405 == 1;
            int64_t sel3417 = cmp3416 ? 3 : 2;
            int32_t t3418 = (int32_t)sel3417;
            __cc__ float* selected_root3419 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf3168));
            if (cmp3415) {
                asc_lock(PIPE_M, 14);
                asc_lock(PIPE_M, 15);
                asc_mmad(selected_root3419 + 0, view_root3406, view_root3414, 16, 160, 16, t3418, true, false, true);
                asc_unlock(PIPE_M, 15);
                asc_unlock(PIPE_M, 14);
            } else {
                asc_lock(PIPE_M, 14);
                asc_lock(PIPE_M, 15);
                asc_mmad(selected_root3419 + 0, view_root3406, view_root3414, 16, 160, 16, t3418, true, false, false);
                asc_unlock(PIPE_M, 15);
                asc_unlock(PIPE_M, 14);
            }
        }
        int64_t t3420 = (int64_t)((uint64_t)t3302 * (uint64_t)(ca_m::kM * 32));
        int64_t t3421 = t3420;
        int64_t t3422 = t3421 + t3399;
        __cc__ float* selected_root3423 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf3168));
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2gm(gm13 + t3422, selected_root3423, 16, kResM, 32, 16, 0, 0, 3, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(8, 0));
        asc_sync_block_wait(PIPE_FIX, 8);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(8, 2));
        asc_sync();
        int64_t t3424 = (int64_t)((uint64_t)s3300 * (uint64_t)163840);
        {
            asc_set_gm2l1_loop_size(1, 1);
            asc_set_gm2l1_loop1_stride(0, 0);
            asc_set_gm2l1_loop2_stride(0, 0);
            uint8_t dma_pad = static_cast<uint8_t>(0);
            asc_set_gm2l1_pad(static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&dma_pad)));
            asc_copy_gm2l1_align((__cbuf__ uint8_t*)((__cbuf__ uint8_t*)buf3164 + 0), (__gm__ uint8_t*)((__gm__ uint8_t*)gm10 + t3424), 1, 163840, 0, 0, false, static_cast<uint8_t>(4), (uint64_t)0, 163840);
            asc_set_gm2l1_loop_size(1, 1);
            asc_set_gm2l1_loop1_stride(0, 0);
            asc_set_gm2l1_loop2_stride(0, 0);
            asc_set_gm2l1_pad(static_cast<uint32_t>(0));
        }
        int64_t t3425 = (int64_t)((uint64_t)s3300 * (uint64_t)5120);
        __cbuf__ fp8_e8m0_t* view_root3426 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3163) + 0);
        __gm__ fp8_e8m0_t* view_root3427 = reinterpret_cast<__gm__ fp8_e8m0_t*>(reinterpret_cast<__gm__ uint8_t*>(gm11) + 0);
        int64_t t3428 = t3425;
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(20) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root3426 + 0), (__gm__ int16_t*)(view_root3427 + t3428), 40, 4, 20, 128, 0, false);
        asc_sync_block_wait(PIPE_S, 9);
        __cbuf__ fp8_e4m3fn_t* view_root3429 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3157) + 0);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(view_root3429 + 0), (__gm__ int8_t*)(gm8 + 0), 1280, 0, kResM, 1280, 0, false);
        __cbuf__ fp8_e8m0_t* view_root3430 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3156) + 0);
        asc_lock(PIPE_MTE2, 1);
        __gm__ fp8_e8m0_t* view_root3431 = reinterpret_cast<__gm__ fp8_e8m0_t*>(reinterpret_cast<__gm__ uint8_t*>(gm7) + 0);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(20) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root3430 + 0), (__gm__ int16_t*)(view_root3431 + 0), 64, 0, 20, kResM, 0, false);
        asc_unlock(PIPE_MTE2, 1);
        int64_t iter3434 = 0;
        #pragma unroll 5
        for (int64_t i3435 = 0; i3435 < 5; i3435 = (int64_t)((uint64_t)i3435 + (uint64_t)1)) {
            bool cmp3436 = iter3434 == 0;
            int64_t sel3437 = cmp3436 ? reinterpret_cast<uint64_t>(buf3161) : reinterpret_cast<uint64_t>(buf3160);
            int64_t sel3438 = cmp3436 ? 4 : 5;
            int64_t t3439 = iter3434 + 1;
            int64_t t3440 = (int64_t)((uint64_t)t3439 % (uint64_t)2);
            int64_t sel3441 = cmp3436 ? reinterpret_cast<uint64_t>(buf3159) : reinterpret_cast<uint64_t>(buf3158);
            int64_t sel3442 = cmp3436 ? 6 : 7;
            __ca__ fp8_e4m3fn_t* selected_root3443 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel3437);
            int64_t t3444 = i3435 * 4096;
            int64_t t3445 = t3444;
            int64_t t3446 = i3435 * 8;
            int64_t t3447 = t3446;
            int64_t t3448 = t3447 * 512;
            int64_t t3449 = t3445 - t3448;
            int64_t t3450 = i3435 * 128;
            int64_t t3451 = (int64_t)((uint64_t)t3447 / (uint64_t)2);
            int64_t t3452 = t3451;
            int64_t t3453 = t3452 * 32;
            int64_t t3454 = t3450 - t3453;
            uint64_t selected_root3455 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root3443)) / 16;
            asc_lock(PIPE_MTE1, sel3438);
            asc_lock(PIPE_MTE1, 1);
            int32_t t3456 = (int32_t)t3446;
            asc_copy_l12l0a(selected_root3443 + 0, view_root3429 + t3449, 0, t3456, 1, 8, 1, 1);
            int64_t t3457 = t3454;
            int32_t t3458 = (int32_t)t3452;
            asc_copy_l12l0a_mx(selected_root3455, (__cbuf__ fp8_e8m0_t*)(view_root3430 + t3457), 0, t3458, 1, 4, 20, 4);
            asc_unlock(PIPE_MTE1, 1);
            asc_unlock(PIPE_MTE1, sel3438);
            __cb__ fp8_e4m3fn_t* selected_root3459 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel3441);
            __cbuf__ fp8_e4m3fn_t* view_root3460 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3164) + 0);
            int64_t t3461 = i3435 * 32768;
            int64_t t3462 = t3461;
            int64_t t3463 = t3447 * 4096;
            int64_t t3464 = t3462 - t3463;
            uint64_t selected_root3465 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root3459)) / 16;
            asc_lock(PIPE_MTE1, sel3442);
            asc_copy_l12l0b(selected_root3459 + 0, view_root3460 + t3464, 0, t3456, 8, 8, 8, 8);
            asc_copy_l12l0b_mx(selected_root3465, (__cbuf__ fp8_e8m0_t*)(view_root3426 + t3457), 0, t3458, 8, 4, 20, 4);
            asc_unlock(PIPE_MTE1, sel3442);
            bool cmp3466 = i3435 == 0;
            bool cmp3467 = i3435 == 4;
            int64_t sel3468 = cmp3467 ? 3 : 2;
            int32_t t3469 = (int32_t)sel3468;
            __cc__ float* selected_root3470 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf3165));
            if (cmp3466) {
                asc_lock(PIPE_M, sel3438);
                asc_lock(PIPE_M, sel3442);
                asc_mmad_mx(selected_root3470 + 0, selected_root3443, selected_root3459, 16, 256, 128, t3469, true, false, true);
                asc_unlock(PIPE_M, sel3442);
                asc_unlock(PIPE_M, sel3438);
            } else {
                asc_lock(PIPE_M, sel3438);
                asc_lock(PIPE_M, sel3442);
                asc_mmad_mx(selected_root3470 + 0, selected_root3443, selected_root3459, 16, 256, 128, t3469, true, false, false);
                asc_unlock(PIPE_M, sel3442);
                asc_unlock(PIPE_M, sel3438);
            }
            iter3434 = t3440;
        }
        __ubuf__ bfloat16_t* view_root3471 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3113) + 0);
        __cc__ float* selected_root3472 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf3165));
        asc_sync_intra_wait(PIPE_FIX, 0);
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2ub((__ubuf__ bfloat16_t*)view_root3471 + 0, selected_root3472, 128, 16, 128, 16, 0, static_cast<bool>(0), 0, 3, QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
        asc_sync_intra_arrive(PIPE_FIX, 0);
        asc_sync();
        asc_set_mmad_direction_n();
        int64_t t3512 = (int64_t)((uint64_t)s3300 * (uint64_t)16);
        __cbuf__ bfloat16_t* view_root3513 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3148) + 0);
        asc_lock(PIPE_MTE2, 0);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz(view_root3513 + 0, gm19 + 0, 10240, 0, kResM, 5120, 0, false);
        asc_unlock(PIPE_MTE2, 0);
        int64_t iter3514 = 0;
        int64_t iter3515 = 0;
        #pragma unroll 5
        for (int64_t i3516 = 0; i3516 < 5; i3516 = (int64_t)((uint64_t)i3516 + (uint64_t)1)) {
            bool cmp3517 = iter3514 == 1;
            int64_t sel3518 = cmp3517 ? reinterpret_cast<uint64_t>(buf3153) : reinterpret_cast<uint64_t>(buf3152);
            bool cmp3519 = iter3514 == 0;
            int64_t sel3520 = cmp3519 ? reinterpret_cast<uint64_t>(buf3151) : sel3518;
            int64_t sel3521 = cmp3517 ? 2 : 3;
            int64_t sel3522 = cmp3519 ? 1 : sel3521;
            int64_t t3523 = iter3514 + 1;
            int64_t t3524 = (int64_t)((uint64_t)t3523 % (uint64_t)3);
            __cbuf__ bfloat16_t* selected_root3525 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(sel3520);
            int64_t t3526 = i3516 * 64;
            int64_t t3527 = (int64_t)((uint64_t)t3425 + (uint64_t)t3526);
            int64_t t3528 = (int64_t)((uint64_t)t3527 * (uint64_t)16);
            asc_lock(PIPE_MTE2, sel3522);
            int64_t t3529 = t3528;
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(selected_root3525 + 0, gm20 + t3529, 10240, 4, 16, 1024, 0, false);
            asc_unlock(PIPE_MTE2, sel3522);
            bool cmp3530 = iter3515 == 0;
            int64_t sel3531 = cmp3530 ? reinterpret_cast<uint64_t>(buf3150) : reinterpret_cast<uint64_t>(buf3149);
            int64_t sel3532 = cmp3530 ? 4 : 5;
            int64_t t3533 = iter3515 + 1;
            int64_t t3534 = (int64_t)((uint64_t)t3533 % (uint64_t)2);
            __ca__ bfloat16_t* selected_root3535 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(sel3531);
            int64_t t3536 = i3516 * 16384;
            int64_t t3537 = t3536;
            int64_t t3538 = t3526;
            int64_t t3539 = t3538 * 256;
            int64_t t3540 = t3537 - t3539;
            asc_lock(PIPE_MTE1, sel3532);
            asc_lock(PIPE_MTE1, 0);
            int32_t t3541 = (int32_t)t3526;
            asc_copy_l12l0a(selected_root3535 + 0, view_root3513 + t3540, 0, t3541, 1, 64, 1, 1);
            asc_unlock(PIPE_MTE1, 0);
            asc_unlock(PIPE_MTE1, sel3532);
            int64_t sel3542 = cmp3530 ? reinterpret_cast<uint64_t>(buf3147) : reinterpret_cast<uint64_t>(buf3146);
            int64_t sel3543 = cmp3530 ? 6 : 7;
            __cb__ bfloat16_t* selected_root3544 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(sel3542);
            asc_lock(PIPE_MTE1, sel3543);
            asc_lock(PIPE_MTE1, sel3522);
            asc_copy_l12l0b(selected_root3544 + 0, selected_root3525 + 0, 0, 0, 1, 64, 1, 1);
            asc_unlock(PIPE_MTE1, sel3522);
            asc_unlock(PIPE_MTE1, sel3543);
            bool cmp3545 = i3516 == 0;
            bool cmp3546 = i3516 == 4;
            int64_t sel3547 = cmp3546 ? 3 : 2;
            int32_t t3548 = (int32_t)sel3547;
            __cc__ float* view_root3549 = reinterpret_cast<__cc__ float*>(reinterpret_cast<__cc__ uint8_t*>(buf3121) + 0);
            if (cmp3545) {
                asc_lock(PIPE_M, sel3532);
                asc_lock(PIPE_M, sel3543);
                asc_mmad(view_root3549 + 0, selected_root3535, selected_root3544, 16, 1024, 16, t3548, true, false, true);
                asc_unlock(PIPE_M, sel3543);
                asc_unlock(PIPE_M, sel3532);
            } else {
                asc_lock(PIPE_M, sel3532);
                asc_lock(PIPE_M, sel3543);
                asc_mmad(view_root3549 + 0, selected_root3535, selected_root3544, 16, 1024, 16, t3548, true, false, false);
                asc_unlock(PIPE_M, sel3543);
                asc_unlock(PIPE_M, sel3532);
            }
            iter3514 = t3524;
            iter3515 = t3534;
        }
        int64_t t3550 = (int64_t)((uint64_t)t3512 / (uint64_t)16);
        int64_t t3551 = (int64_t)((uint64_t)t3550 * (uint64_t)16);
        __cc__ float* view_root3552 = reinterpret_cast<__cc__ float*>(reinterpret_cast<__cc__ uint8_t*>(buf3121) + 0);
        int64_t t3553 = t3551;
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2gm(gm21 + t3553, view_root3552, 16, kResM, 512, 16, 0, 0, 3, QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(10, 0));
        asc_sync_block_wait(PIPE_FIX, 10);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(10, 2));
        asc_sync();
        bool cmp3554 = s3300 < 2;
        if (cmp3554) {
            asc_set_mmad_direction_n();
            __cbuf__ bfloat16_t* view_root3555 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3144) + 0);
            int64_t t3556 = (int64_t)((uint64_t)s3300 * (uint64_t)32768);
            int64_t t3557 = t3556;
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(64) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(view_root3555 + 0, gm17 + t3557, 1024, 0, 64, 512, 0, false);
            asc_sync_block_wait(PIPE_S, 13);
            __cbuf__ bfloat16_t* view_root3558 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf3145) + 0);
            asc_lock(PIPE_MTE2, 8);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(view_root3558 + 0, gm16 + 0, 1024, 0, kResM, 512, 0, false);
            asc_unlock(PIPE_MTE2, 8);
            __ca__ bfloat16_t* view_root3559 = reinterpret_cast<__ca__ bfloat16_t*>(reinterpret_cast<__ca__ uint8_t*>(buf3123) + 0);
            asc_lock(PIPE_MTE1, 8);
            asc_copy_l12l0a(view_root3559 + 0, view_root3558 + 0, 0, 0, 1, 32, 1, 1);
            asc_unlock(PIPE_MTE1, 8);
            __cb__ bfloat16_t* view_root3560 = reinterpret_cast<__cb__ bfloat16_t*>(reinterpret_cast<__cb__ uint8_t*>(buf3124) + 0);
            asc_lock(PIPE_MTE1, 11);
            asc_copy_l12l0b(view_root3560 + 0, view_root3555 + 0, 0, 0, 4, 32, 4, 4);
            asc_unlock(PIPE_MTE1, 11);
            __cc__ float* view_root3561 = reinterpret_cast<__cc__ float*>(reinterpret_cast<__cc__ uint8_t*>(buf3122) + 0);
            asc_lock(PIPE_M, 11);
            asc_mmad(view_root3561 + 0, view_root3559, view_root3560, 16, 512, 64, 3, true, false, true);
            asc_unlock(PIPE_M, 11);
            int64_t t3562 = (int64_t)((uint64_t)s3300 * (uint64_t)64);
            int64_t t3563 = t3562;
            asc_set_l0c2gm_nz2nd(1, 0, 0);
            ca_prim::asc_copy_l0c2gm(gm18 + t3563, view_root3561, 64, kResM, 128, 16, 0, 0, 3, QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
        } else {
            asc_sync_block_wait(PIPE_S, 13);
        }
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(12, 0));
        asc_sync_block_wait(PIPE_FIX, 12);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(12, 2));
        asc_sync();
        asc_sync_block_wait(PIPE_S, 0);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(1, 0));
        asc_sync_block_wait(PIPE_S, 1);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(2, 2));
        int32_t ld3564 = gm26[0];
        if (ld3564 > 512 && my_rank < kResM) {
            int32_t n_tiles = (ld3564 + 127) / 128;
            ca_tp8::tp8_score_aic_1tok<0>(
                s3300, my_rank, n_tiles, ld3564,
                gm14, gm15, gm22, gm22_arg.stride[0], gm23, gm23_arg.stride[0], gm24,
                buf3143, buf3142,
                buf3138, buf3139, buf3141, buf3140,
                buf3134, buf3135, buf3137, buf3136,
                buf3125,
                buf3130, buf3131, buf3133, buf3132,
                buf3126, buf3127, buf3129, buf3128,
                buf3115, buf3116, buf3117, buf3118);
        }
        asc_sync();
        asc_sync_intra_wait(PIPE_FIX, 0);
        asc_sync_intra_wait(PIPE_FIX, 16);
    }

    if ASCEND_IS_AIV {
        asc_sync_intra_arrive(PIPE_V, 0);
        int64_t s3684 = static_cast<int64_t>(block_idx);
        int64_t s3685 = asc_get_sub_block_id();
        int64_t s3686 = static_cast<int64_t>(asc_get_ctrl());
        int64_t t3687 = s3686 & -1153202979583557633;
        asc_set_ctrl(static_cast<uint64_t>(t3687));
        bool cmp3688 = s3685 == 0;
        int64_t t3689 = s3684 % 4;
        bool cmp3690 = t3689 == 3;
        bool sel3691 = cmp3688 ? true : cmp3690;
        if (sel3691) {
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3184 + 0), (__gm__ float*)((__gm__ uint8_t*)gm29 + 0), 1, static_cast<int64_t>(ca_m::kM * 256), 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3185 + 0), (__gm__ float*)((__gm__ uint8_t*)gm30 + 0), 1, static_cast<int64_t>(ca_m::kM * 256), 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
        }
        bool cmp3692 = s3684 < ca_m::kM;
        bool sel3693 = cmp3688 ? cmp3692 : false;
        int64_t t3694 = (int64_t)(uint8_t)sel3693;
        {
            ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf3187 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm27 + 0), t3694, 2560, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        bool cmp3695 = s3685 == 1;
        bool sel3696 = cmp3695 ? cmp3692 : false;
        if (sel3696) {
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf3194 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm28 + 0), 1, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            int64_t t3697 = (int64_t)((uint64_t)s3684 * (uint64_t)256);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3195 + 0), (__gm__ float*)((__gm__ uint8_t*)gm29 + t3697), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3196 + 0), (__gm__ float*)((__gm__ uint8_t*)gm30 + t3697), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
        }
        asc_sync();
        asc_sync_block_wait(PIPE_S, 8);
        if (sel3693) {
            int64_t t3698 = (int64_t)((uint64_t)s3684 * (uint64_t)7168);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3188 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t3698), 1, 5120, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            int64_t t3699 = (int64_t)((uint64_t)s3684 + (uint64_t)ca_m::kM);
            int64_t t3700 = (int64_t)((uint64_t)t3699 * (uint64_t)7168);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3189 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t3700), 1, 5120, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            asc_sync();
            dsv41_w9_ca_1_v1_kernel_vf0((__ubuf__ float*)buf3188, (__ubuf__ float*)buf3189, arg65, (__ubuf__ bfloat16_t*)buf3187, (__ubuf__ bfloat16_t*)buf3186, (__ubuf__ uint8_t*)buf3192, (__ubuf__ uint8_t*)buf3190, (__ubuf__ uint8_t*)buf3191);
            asc_sync();
            int64_t t3701 = (int64_t)((uint64_t)s3684 * (uint64_t)10240);
            int64_t t3702 = (int64_t)((uint64_t)t3701 / (uint64_t)8);
            int64_t t3703 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm8) + (uint64_t)t3702);
            __gm__ fp8_e4m3fn_t* root3704 = (__gm__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(t3703);
            __ubuf__ fp8_e4m3fn_t* view_root3705 = reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3190) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ fp8_e4m3fn_t*)root3704 + 0, (__ubuf__ fp8_e4m3fn_t*)view_root3705 + 0, 1, 1280, static_cast<uint8_t>(0), (uint64_t)0, 0);
            int64_t t3706 = (int64_t)((uint64_t)s3684 * (uint64_t)512);
            int64_t t3707 = (int64_t)((uint64_t)t3706 / (uint64_t)8);
            int64_t t3708 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm7) + (uint64_t)t3707);
            __gm__ uint8_t* root3709 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t3708);
            __ubuf__ uint8_t* view_root3710 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3191) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root3709 + 0, (__ubuf__ uint8_t*)view_root3710 + 0, 1, 64, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(9, 0));
        asc_sync_block_wait(PIPE_MTE3, 9);
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(9, 2));
        if (sel3696) {
            int64_t t3711 = s3684;
            __gm__ int64_t* ptr3712 = (__gm__ int64_t*)(&gm31[t3711]);
            int64_t load_dev3713 = (int64_t)asc_load_dev((__gm__ uint64_t*)(ptr3712));
            bool cmp3714 = load_dev3713 >= 0;
            if (cmp3714) {
                int64_t t3715 = (int64_t)((uint64_t)s3684 * (uint64_t)1792);
                int64_t t3716 = (int64_t)((uint64_t)t3715 + (uint64_t)1280);
                int64_t t3717 = (int64_t)((uint64_t)t3716 * (uint64_t)4);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3197 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t3717), 1, 2048, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                int64_t t3718 = (int64_t)((uint64_t)s3684 + (uint64_t)ca_m::kM);
                int64_t t3719 = (int64_t)((uint64_t)t3718 * (uint64_t)1792);
                int64_t t3720 = (int64_t)((uint64_t)t3719 + (uint64_t)1280);
                int64_t t3721 = (int64_t)((uint64_t)t3720 * (uint64_t)4);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3198 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t3721), 1, 2048, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                asc_sync();
                __ubuf__ uint16_t* view_root3722 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3199) + 0);
                dsv41_w9_ca_1_v1_kernel_vf1((__ubuf__ float*)buf3197, (__ubuf__ float*)buf3198, arg66, (__ubuf__ bfloat16_t*)buf3194, (__ubuf__ bfloat16_t*)buf3193, (__ubuf__ float*)buf3195, (__ubuf__ float*)buf3196, (__ubuf__ uint16_t*)buf3201, (__ubuf__ uint16_t*)buf3200, (__ubuf__ uint8_t*)buf3199, (__ubuf__ uint16_t*)view_root3722);
                asc_sync();
                int64_t t3723 = (int64_t)((uint64_t)load_dev3713 * (uint64_t)17);
                int64_t t3724 = load_dev3713 / 128;
                int64_t t3725 = (int64_t)((uint64_t)t3724 * (uint64_t)arg59);
                int64_t t3726 = (int64_t)((uint64_t)t3723 + (uint64_t)t3725);
                int64_t t3727 = (int64_t)((uint64_t)t3726 * (uint64_t)256);
                int64_t t3728 = (int64_t)((uint64_t)t3727 / (uint64_t)8);
                int64_t t3729 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm32) + (uint64_t)t3728);
                __gm__ uint8_t* root3730 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t3729);
                __ubuf__ uint8_t* view_root3731 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3199) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root3730 + 0, (__ubuf__ uint8_t*)view_root3731 + 0, 1, 544, static_cast<uint8_t>(0), (uint64_t)0, 0);
                asc_sync_pipe(PIPE_MTE3);
            }
        }
        bool cmp3732 = s3684 >= 8;
        bool cmp3733 = s3684 < 8 + (ca_m::kM / 2);
        bool sel3734 = cmp3732 ? cmp3733 : false;
        bool sel3735 = cmp3695 ? sel3734 : false;
        if (sel3735) {
            int64_t t3736 = (int64_t)((uint64_t)s3684 - (uint64_t)8);
            int64_t t3737 = (int64_t)((uint64_t)t3736 * (uint64_t)256);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3202 + 0), (__gm__ float*)((__gm__ uint8_t*)gm13 + t3737), 16, 256, 0, 0, false, static_cast<uint8_t>(0), static_cast<uint64_t>(ca_m::kM * 128), 256);
            }
            asc_sync();
            dsv41_w9_ca_1_v1_kernel_vf2((__ubuf__ float*)buf3202, (__ubuf__ float*)buf3203);
            asc_sync();
            int64_t t3738 = (int64_t)((uint64_t)t3736 * (uint64_t)2048);
            int64_t t3739 = (int64_t)((uint64_t)t3738 / (uint64_t)8);
            int64_t t3740 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm34) + (uint64_t)t3739);
            __gm__ float* root3741 = (__gm__ float*)(uintptr_t)(uint64_t)(t3740);
            __ubuf__ float* view_root3742 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3203) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ float*)root3741 + 0, (__ubuf__ float*)view_root3742 + 0, 1, 256, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        if (cmp3688) {
            asc_sync_intra_wait(PIPE_V, 0);
            if (my_rank < kResM) {
                ca_tp8::vf_rope_fp4_1tok(
                    (__ubuf__ bfloat16_t*)buf3182, (__ubuf__ float*)buf3185, (__ubuf__ float*)buf3184,
                    (__ubuf__ uint8_t*)buf3204, (__ubuf__ uint8_t*)buf3205, my_rank);
                asc_sync_intra_arrive(PIPE_V, 0);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                ca_prim::ca_copy_ub2gm_align(
                    gm14 + static_cast<int64_t>(my_rank) * 2048 + s3684 * 64,
                    (__ubuf__ uint8_t*)buf3204 + (my_rank & 1) * 64,
                    1, 64, static_cast<uint8_t>(0), 0, 0);
                uint32_t sf_u32 = reinterpret_cast<__ubuf__ uint32_t*>(buf3205)[my_rank & 1];
                reinterpret_cast<__ubuf__ uint32_t*>(buf3206)[0] = sf_u32;
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
                ca_prim::ca_copy_ub2gm_align(
                    gm15 + static_cast<int64_t>(my_rank) * 128 + s3684 * 4,
                    (__ubuf__ uint8_t*)buf3206,
                    1, 4, static_cast<uint8_t>(0), 0, 0);
            } else {
                asc_sync_intra_arrive(PIPE_V, 0);
            }
        }
        asc_set_ctrl(static_cast<uint64_t>(s3686));
        asc_sync();
        int64_t t3759 = (int64_t)((uint64_t)s3684 * (uint64_t)2);
        int64_t t3760 = (int64_t)((uint64_t)t3759 + (uint64_t)s3685);
        bool cmp3761 = t3760 < ca_m::kM;
        int64_t t3762 = (int64_t)(uint8_t)cmp3761;
        {
            ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf3207 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm44 + 0), t3762, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        asc_sync_block_wait(PIPE_S, 10);
        if (cmp3761) {
            int64_t t3763 = (int64_t)((uint64_t)t3760 * (uint64_t)1024);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf3208 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm21 + t3763), 1, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            asc_sync();
            dsv41_w9_ca_1_v1_kernel_vf5((__ubuf__ bfloat16_t*)buf3208, (__ubuf__ float*)buf3209, arg68, (__ubuf__ bfloat16_t*)buf3207, (__ubuf__ bfloat16_t*)buf3210);
            asc_sync();
            int64_t t3764 = (int64_t)((uint64_t)t3760 * (uint64_t)8192);
            int64_t t3765 = (int64_t)((uint64_t)t3764 / (uint64_t)8);
            int64_t t3766 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm16) + (uint64_t)t3765);
            __gm__ bfloat16_t* root3767 = (__gm__ bfloat16_t*)(uintptr_t)(uint64_t)(t3766);
            __ubuf__ bfloat16_t* view_root3768 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3210) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ bfloat16_t*)root3767 + 0, (__ubuf__ bfloat16_t*)view_root3768 + 0, 1, 1024, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(13, 0));
        asc_sync_block_wait(PIPE_MTE3, 13);
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(13, 2));
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(14, 0));
        asc_sync_block_wait(PIPE_S, 14);
        bool sel3769 = cmp3692 ? cmp3695 : false;
        if (sel3769) {
            int64_t t3770 = s3684;
            int64_t ld3771 = gm39[t3770];
            bool cmp3772 = ld3771 >= 0;
            if (cmp3772) {
                int64_t t3773 = (int64_t)((uint64_t)s3684 * (uint64_t)1024);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf3211 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm16 + t3773), 1, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                int64_t t3774 = (int64_t)((uint64_t)s3684 * (uint64_t)256);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3213 + 0), (__gm__ float*)((__gm__ uint8_t*)gm36 + t3774), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3214 + 0), (__gm__ float*)((__gm__ uint8_t*)gm37 + t3774), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                asc_sync();
                dsv41_w9_ca_1_v1_kernel_vf6((__ubuf__ bfloat16_t*)buf3211, (__ubuf__ float*)buf3212, (__ubuf__ float*)buf3213, (__ubuf__ float*)buf3214);
                asc_sync();
                int64_t t3775 = (int64_t)((uint64_t)ld3771 * (uint64_t)8192);
                int64_t t3776 = (int64_t)((uint64_t)t3775 / (uint64_t)8);
                int64_t t3777 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm43) + (uint64_t)t3776);
                __gm__ bfloat16_t* root3778 = (__gm__ bfloat16_t*)(uintptr_t)(uint64_t)(t3777);
                __ubuf__ bfloat16_t* view_root3779 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3211) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ bfloat16_t*)root3778 + 0, (__ubuf__ bfloat16_t*)view_root3779 + 0, 1, 1024, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
        }
        asc_sync_block_wait(PIPE_S, 12);
        bool sel3780 = cmp3692 ? cmp3688 : false;
        if (sel3780) {
            int64_t t3781 = (int64_t)((uint64_t)s3684 * (uint64_t)256);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf3215 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm18 + t3781), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf3216 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm35 + 0), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3219 + 0), (__gm__ float*)((__gm__ uint8_t*)gm36 + t3781), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3220 + 0), (__gm__ float*)((__gm__ uint8_t*)gm37 + t3781), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3219 + 256), (__gm__ float*)((__gm__ uint8_t*)gm36 + t3781), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf3220 + 256), (__gm__ float*)((__gm__ uint8_t*)gm37 + t3781), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            asc_sync();
            dsv41_w9_ca_1_v1_kernel_vf7((__ubuf__ bfloat16_t*)buf3215, (__ubuf__ bfloat16_t*)buf3216, (__ubuf__ float*)buf3217, (__ubuf__ float*)buf3218, arg67, (__ubuf__ float*)buf3219, (__ubuf__ float*)buf3220, (__ubuf__ bfloat16_t*)buf3221);
            asc_sync();
            dsv41_w9_ca_1_v1_kernel_vf8((__ubuf__ bfloat16_t*)buf3221, (__ubuf__ uint16_t*)buf3222, (__ubuf__ uint8_t*)buf3224, (__ubuf__ uint8_t*)buf3223);
            asc_sync();
            int64_t t3782 = s3684;
            int64_t t3783 = t3782 * 2;
            int32_t ld3784 = gm38[t3783];
            int64_t t3785 = (int64_t)ld3784;
            int64_t t3786 = t3783 + 1;
            int32_t ld3787 = gm38[t3786];
            int64_t t3788 = (int64_t)ld3787;
            bool cmp3789 = t3785 >= 0;
            bool cmp3790 = t3788 >= 0;
            bool sel3791 = cmp3789 ? cmp3790 : false;
            if (sel3791) {
                asc_sync();
                int64_t t3792 = (int64_t)((uint64_t)t3785 * (uint64_t)arg60);
                int64_t t3793 = (int64_t)((uint64_t)t3788 * (uint64_t)64);
                int64_t t3794 = (int64_t)((uint64_t)t3792 + (uint64_t)t3793);
                int64_t t3795 = (int64_t)((uint64_t)t3794 * (uint64_t)8);
                int64_t t3796 = (int64_t)((uint64_t)t3795 / (uint64_t)8);
                int64_t t3797 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm40) + (uint64_t)t3796);
                __gm__ uint8_t* root3798 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t3797);
                __ubuf__ uint8_t* view_root3799 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3223) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root3798 + 0, (__ubuf__ uint8_t*)view_root3799 + 0, 1, 64, static_cast<uint8_t>(0), (uint64_t)0, 0);
                int64_t t3800 = (int64_t)((uint64_t)t3785 * (uint64_t)arg61);
                int64_t t3801 = (int64_t)((uint64_t)t3788 * (uint64_t)4);
                int64_t t3802 = (int64_t)((uint64_t)t3800 + (uint64_t)t3801);
                __ubuf__ uint32_t* view_root3803 = reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf3224) + 0);
                uint32_t ld3804 = view_root3803[0];
                int32_t scalar3805 = (int32_t)ld3804;
                __gm__ uint32_t* view_root3806 = reinterpret_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ uint8_t*>(gm41) + 0);
                int64_t t3807 = (int64_t)((uint64_t)t3802 * (uint64_t)8);
                int64_t t3808 = t3807;
                int64_t t3809 = (int64_t)((uint64_t)t3808 / (uint64_t)32);
                __gm__ uint32_t* ptr3810 = (__gm__ uint32_t*)(&view_root3806[t3809]);
                uint32_t scalar3811 = (uint32_t)scalar3805;
                asc_store_dev(ptr3810, scalar3811);
                int64_t t3812 = (int64_t)((uint64_t)t3785 * (uint64_t)arg62);
                int64_t t3813 = t3788 % 8;
                int64_t t3814 = t3788 / 8;
                int64_t t3815 = (int64_t)((uint64_t)t3814 * (uint64_t)544);
                int64_t t3816 = (int64_t)((uint64_t)t3812 + (uint64_t)t3815);
                int64_t t3817 = t3813 * 64;
                int64_t t3818 = (int64_t)((uint64_t)t3816 + (uint64_t)t3817);
                int64_t t3819 = (int64_t)((uint64_t)t3818 * (uint64_t)8);
                int64_t t3820 = (int64_t)((uint64_t)t3819 / (uint64_t)8);
                int64_t t3821 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm42) + (uint64_t)t3820);
                __gm__ uint8_t* root3822 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t3821);
                ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root3822 + 0, (__ubuf__ uint8_t*)view_root3799 + 0, 1, 64, static_cast<uint8_t>(0), (uint64_t)0, 0);
                int64_t t3823 = (int64_t)((uint64_t)t3816 + (uint64_t)512);
                int64_t t3824 = t3813 * 4;
                int64_t t3825 = (int64_t)((uint64_t)t3823 + (uint64_t)t3824);
                __gm__ uint32_t* view_root3826 = reinterpret_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ uint8_t*>(gm42) + 0);
                int64_t t3827 = (int64_t)((uint64_t)t3825 * (uint64_t)8);
                int64_t t3828 = t3827;
                int64_t t3829 = (int64_t)((uint64_t)t3828 / (uint64_t)32);
                __gm__ uint32_t* ptr3830 = (__gm__ uint32_t*)(&view_root3826[t3829]);
                asc_store_dev(ptr3830, scalar3811);
            }
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(0, 2));
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(1, 0));
        asc_sync_block_wait(PIPE_S, 1);
        asc_sync_block_wait(PIPE_S, 2);
        int32_t ld3831 = gm26[0];
        int32_t ld3832 = gm25[1];
        const int64_t wid = s3684 * 2 + s3685;
        if (ld3831 <= 512) {
            if (wid < ca_m::kM) {
                int32_t vis = ca_tp8::vis_ratio1(ld3831, ld3832, gm45, static_cast<int32_t>(wid));
                asc_lock(PIPE_V, 0);
                dsv41_w9_ca_1_v1_kernel_vf11(vis, (__ubuf__ int32_t*)buf3239, (__ubuf__ int32_t*)buf3240);
                asc_unlock(PIPE_V, 0);
                asc_lock(PIPE_MTE3, 0);
                ca_prim::ca_copy_ub2gm_align(gm48 + wid * 512, (__ubuf__ int32_t*)buf3239, 1, 2048, static_cast<uint8_t>(0), 0, 0);
                asc_unlock(PIPE_MTE3, 0);
                ca_prim::ca_copy_ub2gm_align(gm49 + wid, (__ubuf__ int32_t*)buf3240, 1, 4, static_cast<uint8_t>(0), 0, 0);
            } else if (wid < 2 * ca_m::kM) {
                int32_t tok = static_cast<int32_t>(wid - ca_m::kM);
                int32_t vis = ca_tp8::vis_ratio1(ld3831, ld3832, gm45, tok);
                int32_t n_blk = (vis + 7) / 8;
                asc_lock(PIPE_V, 2);
                dsv41_w9_ca_1_v1_kernel_vf12(n_blk, (__ubuf__ int32_t*)buf3241, (__ubuf__ int32_t*)buf3242);
                asc_unlock(PIPE_V, 2);
                asc_lock(PIPE_MTE3, 2);
                ca_prim::ca_copy_ub2gm_align(gm50 + static_cast<int64_t>(tok) * 2048, (__ubuf__ int32_t*)buf3241, 1, 8192, static_cast<uint8_t>(0), 0, 0);
                asc_unlock(PIPE_MTE3, 2);
                ca_prim::ca_copy_ub2gm_align(gm51 + tok, (__ubuf__ int32_t*)buf3242, 1, 4, static_cast<uint8_t>(0), 0, 0);
            }
        } else if (my_rank < kResM) {
            int32_t n_tiles = (ld3831 + 127) / 128;
            int32_t vis = ca_tp8::vis_ratio1(ld3831, ld3832, gm45, my_rank);
            ca_tp8::tp8_score_aiv_1tok<true, true>(
                shared_ca, s3684, s3685, my_rank, n_tiles, vis,
                gm34, gm46, gm47);
            ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(5, 0));
            asc_sync_block_wait(PIPE_MTE2, 5);
            asc_sync();
            ca_tp8::tp8_select_and_exchange<1, true>(
                shared_ca, peer_ptrs, local_base, my_rank, wid,
                ld3831, 0, ld3832, gm45,
                gm46, gm46_arg.stride[0], gm47,
                gm48, gm49, gm50, gm51);
        } else {
            ca_tp8::tp8_recv_worker<1>(
                shared_ca, local_base, my_rank, wid,
                gm48, gm49, ld3831, 0, ld3832, gm45);
        }
    }
}
}

__aicore__ __attribute__((noinline)) void w9_run1(
__ubuf__ uint8_t* shared_ca, const __gm__ uint64_t* packet,
const __gm__ uint64_t* peer_ptrs, uint64_t local_base, int32_t my_rank) {
    ca1::run(shared_ca, peer_ptrs, local_base, my_rank,
        {reinterpret_cast<decltype(ca1::KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss{}.ptr)>(packet[0])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[1])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[2])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_3d_Device_sss_sss{}.ptr)>(packet[3])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[4])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[5])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[6])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[7])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[8])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[9])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[10])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ds_ss{}.ptr)>(packet[11]), {static_cast<int64_t>(packet[12])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_float_3d_Device_sss_sss{}.ptr)>(packet[13])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[14])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss{}.ptr)>(packet[15])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[16])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[17])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[18])},
        static_cast<int64_t>(packet[19]),
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[22])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[23])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[24])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss{}.ptr)>(packet[25])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[26])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[27])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[28])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[29])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[30])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[31])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[32])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[33])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[34])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[35])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[36])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[37])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint32_t_1d_Device_s_s{}.ptr)>(packet[38])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[39])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[40])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[41]), {static_cast<int64_t>(packet[42])}, {static_cast<int64_t>(packet[43])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[44]), {static_cast<int64_t>(packet[45])}, {static_cast<int64_t>(packet[46])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[47]), {static_cast<int64_t>(packet[48])}, {static_cast<int64_t>(packet[49])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[50]), {static_cast<int64_t>(packet[51])}, {static_cast<int64_t>(packet[52])}},
        static_cast<int64_t>(packet[53]),
        static_cast<int64_t>(packet[54]),
        static_cast<int64_t>(packet[55]),
        static_cast<int64_t>(packet[56]),
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[58])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[59])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[60])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[61])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[63]), {static_cast<int64_t>(packet[64])}, {static_cast<int64_t>(packet[65])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[66]), {static_cast<int64_t>(packet[67])}, {static_cast<int64_t>(packet[68])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_2d_Device_sd_ds{}.ptr)>(packet[69]), {static_cast<int64_t>(packet[70])}, {static_cast<int64_t>(packet[71])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[72])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[73])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[74])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[75])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint16_t_2d_Device_sd_ds{}.ptr)>(packet[76]), {static_cast<int64_t>(packet[77])}, {static_cast<int64_t>(packet[78])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint16_t_2d_Device_sd_ds{}.ptr)>(packet[79]), {static_cast<int64_t>(packet[80])}, {static_cast<int64_t>(packet[81])}},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[82])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[83])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[84])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[85])},
        {reinterpret_cast<decltype(ca1::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[86])},
        static_cast<int64_t>(packet[87]),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[20])),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[21])),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[57])),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[62]))
    );
}

namespace ca2 {




__aicore__ inline uint16_t ca_get_ffts_config(uint16_t flagId, uint16_t mode)
{
    constexpr uint16_t SYNC_MODE_SHIFT_VALUE = 4;
    constexpr uint16_t SYNC_FLAG_SHIFT_VALUE = 8;
    return 0x1 + ((mode & 0x3) << SYNC_MODE_SHIFT_VALUE) + ((flagId & 0xf) << SYNC_FLAG_SHIFT_VALUE);
}

struct KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss {
    __gm__ fp8_e4m3fn_t* ptr;
};

struct KernelArgTensor_uint8_t_1d_Device_s_s {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_uint8_t_3d_Device_sss_sss {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_bfloat16_t_1d_Device_s_s {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ss_ss {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_float_2d_Device_ss_ss {
    __gm__ float* ptr;
};

struct KernelArgTensor_int64_t_1d_Device_s_s {
    __gm__ int64_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ds_ss {
    __gm__ uint8_t* ptr;
    int64_t shape[1];
};

struct KernelArgTensor_float_3d_Device_sss_sss {
    __gm__ float* ptr;
};

struct KernelArgTensor_bfloat16_t_2d_Device_ss_ss {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_uint32_t_1d_Device_s_s {
    __gm__ uint32_t* ptr;
};

struct KernelArgTensor_int32_t_2d_Device_ss_ss {
    __gm__ int32_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ds_ds {
    __gm__ uint8_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

struct KernelArgTensor_int32_t_1d_Device_s_s {
    __gm__ int32_t* ptr;
};

struct KernelArgTensor_float_2d_Device_ds_ss {
    __gm__ float* ptr;
    int64_t shape[1];
};

struct KernelArgTensor_int32_t_2d_Device_sd_ds {
    __gm__ int32_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

struct KernelArgTensor_uint16_t_2d_Device_sd_ds {
    __gm__ uint16_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf0(__ubuf__ float* buf71, __ubuf__ float* buf72, float arg73, __ubuf__ bfloat16_t* buf74, __ubuf__ bfloat16_t* buf75, __ubuf__ uint8_t* buf76, __ubuf__ uint8_t* buf77, __ubuf__ uint8_t* buf78)
{
    vector_bool vmask;
    bfloat16_t c79 = __builtin_bit_cast(bfloat16_t, (uint16_t)14546);
    float c80 = 0.5f;
    float c81 = -1.0f;
    float c82 = 1.0f;
    float c83 = 7.81250012E-4f;
    float c84 = 0.0f;
    vector_bool mask85 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask86 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask87 = asc_create_mask_b8(PAT_ALL);
    vector_bool mask88 = asc_create_mask_b16(PAT_VL8);
    vector_float v89;
    asc_duplicate_scalar(v89, c84);
    vector_float iter90 = v89;
    #pragma unroll 5
    for (int32_t i91 = 0; i91 < 1280; i91 = (int32_t)((uint32_t)i91 + (uint32_t)64)) {
        int32_t t92 = i91;
        vector_float v93;
        asc_loadalign(v93, buf71 + t92);
        vector_float v94;
        asc_loadalign(v94, buf72 + t92);
        vector_float v95;
        asc_add(v95, v93, v94, mask85);
        vector_bfloat16_t v96;
        asc_float2bfloat16_rn(v96, v95, mask85, ASC_POSITION_EVEN);
        vector_float v97;
        asc_bfloat162float(v97, *(vector_bfloat16_t*)&v96, mask85
);
        asc_storealign(buf71 + t92, v97, mask85);
        vector_float v98;
        asc_mul(v98, v97, v97, mask85);
        vector_float v99;
        asc_add(v99, iter90, v98, mask85);
        iter90 = v99;
    }
    vector_float v100;
    asc_reduce_sum(v100, iter90, mask85);
    vector_float v101;
    asc_mul_scalar(v101, v100, c83, mask85);
    vector_float v102;
    asc_add_scalar(v102, v101, arg73, mask85);
    vector_float v103;
    asc_duplicate_scalar(v103, c82);
    vector_float v104;
    asc_sqrt(v104, v102, mask85);
    vector_float v105;
    asc_div(v105, v103, v104, mask85);
    vector_float v106;
    asc_mul(v106, v105, v105, mask85);
    vector_float v107;
    asc_mul_scalar(v107, v106, c81, mask85);
    asc_mula(v107, v105, v105, mask85);
    vector_float v108;
    asc_mul_scalar(v108, v102, c81, mask85);
    asc_mula(v103, v108, v106, mask85);
    asc_mula(v103, v108, v107, mask85);
    vector_float v109;
    asc_mul_scalar(v109, v105, c80, mask85);
    asc_mula(v105, v109, v103, mask85);
    vector_float v110;
    asc_duplicate(v110, v105, mask85);
    asc_mem_bar(VST_VLD);
    #pragma unroll 5
    for (int32_t i111 = 0; i111 < 1280; i111 = (int32_t)((uint32_t)i111 + (uint32_t)64)) {
        int32_t t112 = i111;
        vector_float v113;
        asc_loadalign(v113, buf71 + t112);
        vector_float v114;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v114, (__ubuf__ bfloat16_t*) (buf74 + t112));
        vector_float v115;
        asc_bfloat162float(v115, *(vector_bfloat16_t*)&v114, mask85
);
        vector_float v116;
        asc_mul(v116, v113, v110, mask85);
        vector_float v117;
        asc_mul(v117, v116, v115, mask85);
        vector_bfloat16_t v118;
        asc_float2bfloat16_rn(v118, v117, mask85, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf75 + t112), *(vector_uint32_t*)&v118, mask85);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v119;
    asc_duplicate_scalar(v119, 32767, mask86);
    vector_uint16_t v120;
    asc_duplicate_scalar(v120, 31, mask86);
    vector_uint16_t v121;
    asc_duplicate_scalar(v121, 8, mask86);
    vector_uint16_t v122;
    asc_duplicate_scalar(v122, 254, mask86);
    vector_bfloat16_t v123;
    asc_duplicate_scalar(v123, c79, mask86);
    #pragma unroll 5
    for (int32_t i124 = 0; i124 < 5; i124 = (int32_t)((uint32_t)i124 + (uint32_t)1)) {
        int32_t t125 = i124 * 256;
        int32_t t126 = t125;
        vector_bfloat16_t v127;
        vector_bfloat16_t v128;
        asc_loadalign_deintlv(v127, v128, (__ubuf__ bfloat16_t*)(buf75 + t126));
        vector_uint16_t &r129 = (vector_uint16_t &)v127;
        vector_uint16_t v130;
        asc_and(v130, r129, v119, mask86);
        vector_uint16_t &r131 = (vector_uint16_t &)v128;
        vector_uint16_t v132;
        asc_and(v132, r131, v119, mask86);
        vector_uint16_t v133;
        asc_max(v133, v130, v132, mask86);
        vector_uint16_t v134;
        asc_reduce_max_datablock(v134, v133, mask86);
        vector_uint16_t &r135 = (vector_uint16_t &)v123;
        vector_uint16_t v136;
        asc_max(v136, v134, r135, mask86);
        vector_uint16_t v137;
        asc_add(v137, v136, v120, mask86);
        vector_uint16_t v138;
        asc_shiftright_scalar(v138, v137, 7, mask86);
        vector_uint16_t v139;
        asc_sub(v139, v138, v121, mask86);
        vector_uint16_t v140;
        asc_sub(v140, v122, v139, mask86);
        vector_uint16_t v141;
        asc_shiftleft_scalar(v141, v140, 7, mask86);
        int32_t t142 = i124 * 32;
        int32_t t143 = t142;
        asc_storealign_pack((__ubuf__ uint16_t*)(buf76 + t143), *(vector_uint16_t*)&v139, mask88);
        vector_uint16_t v144;
        asc_arange(*(vector_int16_t*)&v144, static_cast<int16_t>(0));
        vector_uint16_t v145;
        asc_shiftright_scalar(v145, v144, 4, mask86);
        vector_uint16_t v146;
        asc_gather(v146, v141, v145);
        vector_bfloat16_t &r147 = (vector_bfloat16_t &)v146;
        vector_bfloat16_t v148;
        asc_mul(v148, v127, r147, mask86);
        vector_bfloat16_t v149;
        asc_mul(v149, v128, r147, mask86);
        vector_float v150;
        asc_bfloat162float(v150, *(vector_bfloat16_t*)&v148, mask86
);
        vector_fp8_e4m3fn_t v151;
        asc_float2e4m3_rn_sat(v151, v150, mask85
);
        vector_float v152;
        asc_bfloat162float(v152, *(vector_bfloat16_t*)&v149, mask86
);
        vector_fp8_e4m3fn_t v153;
        asc_float2e4m3_rn_sat_v2(v153, v152, mask85);
        vector_float v154;
        asc_bfloat162float_v2(v154, v148, mask86
);
        vector_fp8_e4m3fn_t v155;
        asc_float2e4m3_rn_sat_v3(v155, v154, mask85);
        vector_float v156;
        asc_bfloat162float_v2(v156, v149, mask86
);
        vector_fp8_e4m3fn_t v157;
        asc_float2e4m3_rn_sat_v4(v157, v156, mask85);
        vector_uint8_t &r158 = (vector_uint8_t &)v151;
        vector_uint8_t &r159 = (vector_uint8_t &)v153;
        vector_uint8_t v160;
        asc_or(v160, r158, r159, mask87);
        vector_uint8_t &r161 = (vector_uint8_t &)v155;
        vector_uint8_t &r162 = (vector_uint8_t &)v157;
        vector_uint8_t v163;
        asc_or(v163, r161, r162, mask87);
        vector_uint8_t v164;
        asc_or(v164, v160, v163, mask87);
        asc_storealign(buf77 + t126, v164, mask87);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i165 = 0; i165 < 1; i165 = (int32_t)((uint32_t)i165 + (uint32_t)1)) {
        vector_uint8_t v166;
        asc_loadalign(v166, buf76 + 0);
        vector_uint8_t v167;
        asc_arange(*(vector_int8_t*)&v167, static_cast<int8_t>(0));
        vector_uint8_t v168;
        asc_duplicate_scalar(v168, 56, mask87);
        vector_uint8_t v169;
        asc_and(v169, v167, v168, mask87);
        vector_uint8_t v170;
        asc_shiftleft_scalar(v170, v169, 2, mask87);
        vector_uint8_t v171;
        asc_duplicate_scalar(v171, 7, mask87);
        vector_uint8_t v172;
        asc_and(v172, v167, v171, mask87);
        vector_uint8_t v173;
        asc_or(v173, v170, v172, mask87);
        vector_uint8_t v174;
        asc_gather(v174, v166, v173);
        asc_storealign(buf78 + 0, v174, mask87);
    }
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf1(__ubuf__ float* buf175, __ubuf__ float* buf176, float arg177, __ubuf__ bfloat16_t* buf178, __ubuf__ bfloat16_t* buf179, __ubuf__ float* buf180, __ubuf__ float* buf181, __ubuf__ uint16_t* buf182, __ubuf__ uint16_t* buf183, __ubuf__ uint8_t* buf184, __ubuf__ uint16_t* buf185)
{
    vector_bool vmask;
    bfloat16_t c186 = __builtin_bit_cast(bfloat16_t, (uint16_t)14546);
    float c187 = 0.5f;
    float c188 = -1.0f;
    float c189 = 1.0f;
    float c190 = 0.001953125f;
    float c191 = 0.0f;
    vector_bool mask192 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask193 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask194 = asc_create_mask_b16(PAT_VL16);
    vector_bool mask195 = asc_create_mask_b8(PAT_ALL);
    vector_float v196;
    asc_duplicate_scalar(v196, c191);
    vector_float iter197 = v196;
    #pragma unroll 8
    for (int32_t i198 = 0; i198 < 512; i198 = (int32_t)((uint32_t)i198 + (uint32_t)64)) {
        int32_t t199 = i198;
        vector_float v200;
        asc_loadalign(v200, buf175 + t199);
        vector_float v201;
        asc_loadalign(v201, buf176 + t199);
        vector_float v202;
        asc_add(v202, v200, v201, mask192);
        vector_bfloat16_t v203;
        asc_float2bfloat16_rn(v203, v202, mask192, ASC_POSITION_EVEN);
        vector_float v204;
        asc_bfloat162float(v204, *(vector_bfloat16_t*)&v203, mask192
);
        asc_storealign(buf175 + t199, v204, mask192);
        vector_float v205;
        asc_mul(v205, v204, v204, mask192);
        vector_float v206;
        asc_add(v206, iter197, v205, mask192);
        iter197 = v206;
    }
    vector_float v207;
    asc_reduce_sum(v207, iter197, mask192);
    vector_float v208;
    asc_mul_scalar(v208, v207, c190, mask192);
    vector_float v209;
    asc_add_scalar(v209, v208, arg177, mask192);
    vector_float v210;
    asc_duplicate_scalar(v210, c189);
    vector_float v211;
    asc_sqrt(v211, v209, mask192);
    vector_float v212;
    asc_div(v212, v210, v211, mask192);
    vector_float v213;
    asc_mul(v213, v212, v212, mask192);
    vector_float v214;
    asc_mul_scalar(v214, v213, c188, mask192);
    asc_mula(v214, v212, v212, mask192);
    vector_float v215;
    asc_mul_scalar(v215, v209, c188, mask192);
    asc_mula(v210, v215, v213, mask192);
    asc_mula(v210, v215, v214, mask192);
    vector_float v216;
    asc_mul_scalar(v216, v212, c187, mask192);
    asc_mula(v212, v216, v210, mask192);
    vector_float v217;
    asc_duplicate(v217, v212, mask192);
    asc_mem_bar(VST_VLD);
    #pragma unroll 8
    for (int32_t i218 = 0; i218 < 512; i218 = (int32_t)((uint32_t)i218 + (uint32_t)64)) {
        int32_t t219 = i218;
        vector_float v220;
        asc_loadalign(v220, buf175 + t219);
        vector_float v221;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v221, (__ubuf__ bfloat16_t*) (buf178 + t219));
        vector_float v222;
        asc_bfloat162float(v222, *(vector_bfloat16_t*)&v221, mask192
);
        vector_float v223;
        asc_mul(v223, v220, v217, mask192);
        vector_float v224;
        asc_mul(v224, v223, v222, mask192);
        vector_bfloat16_t v225;
        asc_float2bfloat16_rn(v225, v224, mask192, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf179 + t219), *(vector_uint32_t*)&v225, mask192);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i226 = 0; i226 < 1; i226 = (int32_t)((uint32_t)i226 + (uint32_t)1)) {
        vector_float v227;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v227, (__ubuf__ bfloat16_t*) (buf179 + 448));
        vector_float v228;
        asc_bfloat162float(v228, *(vector_bfloat16_t*)&v227, mask192
);
        asc_storealign(buf175 + 448, v228, mask192);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i229 = 0; i229 < 1; i229 = (int32_t)((uint32_t)i229 + (uint32_t)1)) {
        vector_float v230;
        vector_float v231;
        asc_loadalign_deintlv(v230, v231, (__ubuf__ float*)(buf175 + 448));
        vector_float v232;
        vector_float v233;
        asc_loadalign_deintlv(v232, v233, (__ubuf__ float*)(buf180 + 0));
        vector_float v234;
        vector_float v235;
        asc_loadalign_deintlv(v234, v235, (__ubuf__ float*)(buf181 + 0));
        vector_float v236;
        asc_mul(v236, v230, v232, mask192);
        vector_float v237;
        asc_mul(v237, v231, v234, mask192);
        vector_float v238;
        asc_sub(v238, v236, v237, mask192);
        vector_float v239;
        asc_mul(v239, v231, v232, mask192);
        vector_float v240;
        asc_mul(v240, v230, v234, mask192);
        vector_float v241;
        asc_add(v241, v239, v240, mask192);
        vector_float v242;
        vector_float v243;
        asc_intlv(v242, v243, v238, v241);
        vector_bfloat16_t v244;
        asc_float2bfloat16_rn(v244, v242, mask192, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf179 + 448), *(vector_uint32_t*)&v244, mask192);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v245;
    asc_duplicate_scalar(v245, 32767, mask193);
    vector_uint16_t v246;
    asc_duplicate_scalar(v246, 31, mask193);
    vector_uint16_t v247;
    asc_duplicate_scalar(v247, 8, mask193);
    vector_uint16_t v248;
    asc_duplicate_scalar(v248, 254, mask193);
    vector_bfloat16_t v249;
    asc_duplicate_scalar(v249, c186, mask193);
    #pragma unroll 2
    for (int32_t i250 = 0; i250 < 2; i250 = (int32_t)((uint32_t)i250 + (uint32_t)1)) {
        int32_t t251 = i250 * 256;
        int32_t t252 = t251;
        vector_bfloat16_t v253;
        vector_bfloat16_t v254;
        asc_loadalign_deintlv(v253, v254, (__ubuf__ bfloat16_t*)(buf179 + t252));
        vector_uint16_t &r255 = (vector_uint16_t &)v253;
        vector_uint16_t v256;
        asc_and(v256, r255, v245, mask193);
        vector_uint16_t &r257 = (vector_uint16_t &)v254;
        vector_uint16_t v258;
        asc_and(v258, r257, v245, mask193);
        vector_uint16_t v259;
        asc_max(v259, v256, v258, mask193);
        vector_uint16_t v260;
        asc_reduce_max_datablock(v260, v259, mask193);
        vector_uint16_t &r261 = (vector_uint16_t &)v249;
        vector_uint16_t v262;
        asc_max(v262, v260, r261, mask193);
        vector_uint16_t v263;
        asc_add(v263, v262, v246, mask193);
        vector_uint16_t v264;
        asc_shiftright_scalar(v264, v263, 7, mask193);
        vector_uint16_t v265;
        asc_sub(v265, v264, v247, mask193);
        vector_uint16_t v266;
        asc_shiftleft_scalar(v266, v265, 7, mask193);
        vector_uint16_t v267;
        vector_uint16_t v268;
        asc_intlv(v267, v268, v266, v266);
        int32_t t269 = i250 * 16;
        int32_t t270 = t269;
        asc_storealign(buf182 + t270, v267, mask194);
        vector_uint16_t v271;
        asc_sub(v271, v248, v265, mask193);
        vector_uint16_t v272;
        asc_shiftleft_scalar(v272, v271, 7, mask193);
        asc_storealign(buf183 + t270, v272, mask194);
    }
    asc_mem_bar(VST_VLD);
    #pragma unroll 2
    for (int32_t i273 = 0; i273 < 2; i273 = (int32_t)((uint32_t)i273 + (uint32_t)1)) {
        int32_t t274 = i273 * 256;
        int32_t t275 = t274;
        vector_bfloat16_t v276;
        vector_bfloat16_t v277;
        asc_loadalign_deintlv(v276, v277, (__ubuf__ bfloat16_t*)(buf179 + t275));
        int32_t t278 = i273 * 16;
        int32_t t279 = t278;
        vector_uint16_t v280;
        vlds(v280, (__ubuf__ uint16_t*)(buf183 + t279), 0, E2B_B16);
        vector_bfloat16_t &r281 = (vector_bfloat16_t &)v280;
        vector_bfloat16_t v282;
        asc_mul(v282, v276, r281, mask193);
        vector_bfloat16_t v283;
        asc_mul(v283, v277, r281, mask193);
        vector_float v284;
        asc_bfloat162float(v284, *(vector_bfloat16_t*)&v282, mask193
);
        vector_fp8_e4m3fn_t v285;
        asc_float2e4m3_rn_sat(v285, v284, mask192
);
        vector_float v286;
        asc_bfloat162float(v286, *(vector_bfloat16_t*)&v283, mask193
);
        vector_fp8_e4m3fn_t v287;
        asc_float2e4m3_rn_sat_v2(v287, v286, mask192);
        vector_float v288;
        asc_bfloat162float_v2(v288, v282, mask193
);
        vector_fp8_e4m3fn_t v289;
        asc_float2e4m3_rn_sat_v3(v289, v288, mask192);
        vector_float v290;
        asc_bfloat162float_v2(v290, v283, mask193
);
        vector_fp8_e4m3fn_t v291;
        asc_float2e4m3_rn_sat_v4(v291, v290, mask192);
        vector_uint8_t &r292 = (vector_uint8_t &)v285;
        vector_uint8_t &r293 = (vector_uint8_t &)v287;
        vector_uint8_t v294;
        asc_or(v294, r292, r293, mask195);
        vector_uint8_t &r295 = (vector_uint8_t &)v289;
        vector_uint8_t &r296 = (vector_uint8_t &)v291;
        vector_uint8_t v297;
        asc_or(v297, r295, r296, mask195);
        vector_uint8_t v298;
        asc_or(v298, v294, v297, mask195);
        asc_storealign(buf184 + t275, v298, mask195);
    }
    for (int32_t i299 = 0; i299 < 1; i299 = (int32_t)((uint32_t)i299 + (uint32_t)1)) {
        vector_uint16_t v300;
        vector_uint16_t v301;
        asc_loadalign_deintlv(v300, v301, (__ubuf__ uint16_t*)(buf182 + 0));
        asc_storealign(buf185 + 256, v300, mask194);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf2(__ubuf__ float* buf302, __ubuf__ float* buf303)
{
    vector_bool vmask;
    float c304 = 0.015625f;
    for (int32_t i305 = 0; i305 < 1; i305 = (int32_t)((uint32_t)i305 + (uint32_t)1)) {
        vector_bool mask306 = asc_create_mask_b32(PAT_ALL);
        vector_float v307;
        asc_loadalign(v307, buf302 + 0);
        vector_float v308;
        asc_loadalign(v308, buf302 + 64);
        vector_float v309;
        asc_add(v309, v307, v308, mask306);
        vector_float v310;
        asc_loadalign(v310, buf302 + 128);
        vector_float v311;
        asc_add(v311, v309, v310, mask306);
        vector_float v312;
        asc_loadalign(v312, buf302 + 192);
        vector_float v313;
        asc_add(v313, v311, v312, mask306);
        vector_float v314;
        asc_loadalign(v314, buf302 + 256);
        vector_float v315;
        asc_add(v315, v313, v314, mask306);
        vector_float v316;
        asc_loadalign(v316, buf302 + 320);
        vector_float v317;
        asc_add(v317, v315, v316, mask306);
        vector_float v318;
        asc_loadalign(v318, buf302 + 384);
        vector_float v319;
        asc_add(v319, v317, v318, mask306);
        vector_float v320;
        asc_loadalign(v320, buf302 + 448);
        vector_float v321;
        asc_add(v321, v319, v320, mask306);
        vector_float v322;
        asc_loadalign(v322, buf302 + 512);
        vector_float v323;
        asc_add(v323, v321, v322, mask306);
        vector_float v324;
        asc_loadalign(v324, buf302 + 576);
        vector_float v325;
        asc_add(v325, v323, v324, mask306);
        vector_float v326;
        asc_loadalign(v326, buf302 + 640);
        vector_float v327;
        asc_add(v327, v325, v326, mask306);
        vector_float v328;
        asc_loadalign(v328, buf302 + 704);
        vector_float v329;
        asc_add(v329, v327, v328, mask306);
        vector_float v330;
        asc_loadalign(v330, buf302 + 768);
        vector_float v331;
        asc_add(v331, v329, v330, mask306);
        vector_float v332;
        asc_loadalign(v332, buf302 + 832);
        vector_float v333;
        asc_add(v333, v331, v332, mask306);
        vector_float v334;
        asc_loadalign(v334, buf302 + 896);
        vector_float v335;
        asc_add(v335, v333, v334, mask306);
        vector_float v336;
        asc_loadalign(v336, buf302 + 960);
        vector_float v337;
        asc_add(v337, v335, v336, mask306);
        vector_bfloat16_t v338;
        asc_float2bfloat16_rn(v338, v337, mask306, ASC_POSITION_EVEN);
        vector_float v339;
        asc_bfloat162float(v339, *(vector_bfloat16_t*)&v338, mask306
);
        vector_float v340;
        asc_mul_scalar(v340, v339, c304, mask306);
        asc_storealign(buf303 + 0, v340, mask306);
    }
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf3(__ubuf__ bfloat16_t* buf341, __ubuf__ float* buf342, __ubuf__ float* buf343, __ubuf__ uint8_t* buf344, __ubuf__ uint8_t* buf345, __ubuf__ uint8_t* buf346)
{
    vector_bool vmask;
    float c347 = -1.0f;
    float c348 = 1.0f;
    vector_bool mask349 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask350 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask351 = asc_create_mask_b8(PAT_ALL);
    vector_bool mask352 = asc_create_mask_b16(PAT_VL8);
    vector_int32_t v353;
    asc_arange(v353, 0);
    vector_int32_t v354;
    asc_duplicate_scalar(v354, 1, mask349);
    vector_int32_t v355;
    asc_xor(v355, v353, v354, mask349);
    vector_uint32_t &r356 = (vector_uint32_t &)v355;
    vector_int32_t v357;
    asc_and(v357, v353, v354, mask349);
    vector_float v358;
    asc_duplicate_scalar(v358, c348, mask349);
    vector_float v359;
    asc_duplicate_scalar(v359, c347, mask349);
    vector_int32_t v360;
    asc_duplicate_scalar(v360, 0, mask349);
    vector_bool m361;
    asc_ne(m361, v357, v360, mask349);
    vector_float v362;
    asc_select(v362, v358, v359, m361);
    #pragma unroll
    for (int32_t i363 = 0; i363 < kResM; i363 = (int32_t)((uint32_t)i363 + (uint32_t)1)) {
        int32_t t364 = i363 * 128;
        int32_t t365 = t364 + 64;
        int32_t t366 = t365;
        vector_float v367;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v367, (__ubuf__ bfloat16_t*) (buf341 + t366));
        vector_float v368;
        asc_bfloat162float(v368, *(vector_bfloat16_t*)&v367, mask349
);
        vector_int32_t &r369 = (vector_int32_t &)v368;
        vector_int32_t v370;
        asc_gather(v370, r369, r356);
        vector_float &r371 = (vector_float &)v370;
        vector_float v372;
        asc_mul(v372, r371, v362, mask349);
        int32_t t373 = i363 * 64;
        int32_t t374 = t373;
        vector_float v375;
        asc_loadalign(v375, buf342 + t374);
        vector_float v376;
        asc_loadalign(v376, buf343 + t374);
        vector_float v377;
        asc_mul(v377, v368, v376, mask349);
        asc_madd(v372, v375, v377, mask349);
        vector_bfloat16_t v378;
        asc_float2bfloat16_rn(v378, v372, mask349, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf341 + t366), *(vector_uint32_t*)&v378, mask349);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i379 = 0; i379 < 1; i379 = (int32_t)((uint32_t)i379 + (uint32_t)1)) {
        vector_uint16_t v380;
        asc_duplicate_scalar(v380, 32767, mask350);
        vector_bfloat16_t v381;
        vector_bfloat16_t v382;
        asc_loadalign_deintlv(v381, v382, (__ubuf__ bfloat16_t*)(buf341 + 0));
        vector_uint16_t &r383 = (vector_uint16_t &)v381;
        vector_uint16_t v384;
        asc_and(v384, r383, v380, mask350);
        vector_uint16_t &r385 = (vector_uint16_t &)v382;
        vector_uint16_t v386;
        asc_and(v386, r385, v380, mask350);
        vector_uint16_t v387;
        asc_max(v387, v384, v386, mask350);
        vector_uint16_t v388;
        asc_reduce_max_datablock(v388, v387, mask350);
        vector_uint16_t v389;
        asc_duplicate_scalar(v389, 63, mask350);
        vector_uint16_t v390;
        asc_add(v390, v388, v389, mask350);
        vector_uint16_t v391;
        asc_shiftright_scalar(v391, v390, 7, mask350);
        vector_uint16_t v392;
        asc_duplicate_scalar(v392, 3, mask350);
        vector_uint16_t v393;
        asc_max(v393, v391, v392, mask350);
        vector_uint16_t v394;
        asc_duplicate_scalar(v394, 2, mask350);
        vector_uint16_t v395;
        asc_sub(v395, v393, v394, mask350);
        vector_uint16_t v396;
        asc_duplicate_scalar(v396, 254, mask350);
        vector_uint16_t v397;
        asc_sub(v397, v396, v395, mask350);
        vector_uint16_t v398;
        asc_shiftleft_scalar(v398, v397, 7, mask350);
        vector_uint16_t v399;
        asc_arange(*(vector_int16_t*)&v399, static_cast<int16_t>(0));
        vector_uint16_t v400;
        asc_shiftright_scalar(v400, v399, 4, mask350);
        vector_uint16_t v401;
        asc_gather(v401, v398, v400);
        vector_bfloat16_t &r402 = (vector_bfloat16_t &)v401;
        vector_bfloat16_t v403;
        asc_mul(v403, v381, r402, mask350);
        vector_uint16_t &r404 = (vector_uint16_t &)v403;
        vector_uint16_t v405;
        asc_and(v405, r404, v380, mask350);
        vector_uint16_t v406;
        asc_duplicate_scalar(v406, 1, mask350);
        vector_uint16_t v407;
        asc_duplicate_scalar(v407, 0, mask350);
        vector_bool m408;
        asc_gt_scalar(m408, v405, 16000, mask350);
        vector_uint16_t v409;
        asc_select(v409, v406, v407, m408);
        vector_bool m410;
        asc_gt_scalar(m410, v405, 16192, mask350);
        vector_uint16_t v411;
        asc_select(v411, v394, v409, m410);
        vector_uint16_t v412;
        asc_duplicate_scalar(v412, 31, mask350);
        vector_uint16_t v413;
        asc_add(v413, v405, v412, mask350);
        vector_uint16_t v414;
        asc_shiftright_scalar(v414, v413, 6, mask350);
        vector_uint16_t v415;
        asc_duplicate_scalar(v415, 252, mask350);
        vector_uint16_t v416;
        asc_sub(v416, v414, v415, mask350);
        vector_bool m417;
        asc_lt_scalar(m417, v405, 16256, mask350);
        vector_uint16_t v418;
        asc_select(v418, v411, v416, m417);
        vector_bool m419;
        asc_gt_scalar(m419, r383, -32768, mask350);
        vector_uint16_t v420;
        asc_duplicate_scalar(v420, 8, mask350);
        vector_uint16_t v421;
        asc_or(v421, v418, v420, mask350);
        vector_uint16_t v422;
        asc_select(v422, v421, v418, m419);
        vector_bfloat16_t v423;
        asc_mul(v423, v382, r402, mask350);
        vector_uint16_t &r424 = (vector_uint16_t &)v423;
        vector_uint16_t v425;
        asc_and(v425, r424, v380, mask350);
        vector_bool m426;
        asc_gt_scalar(m426, v425, 16000, mask350);
        vector_uint16_t v427;
        asc_select(v427, v406, v407, m426);
        vector_bool m428;
        asc_gt_scalar(m428, v425, 16192, mask350);
        vector_uint16_t v429;
        asc_select(v429, v394, v427, m428);
        vector_uint16_t v430;
        asc_add(v430, v425, v412, mask350);
        vector_uint16_t v431;
        asc_shiftright_scalar(v431, v430, 6, mask350);
        vector_uint16_t v432;
        asc_sub(v432, v431, v415, mask350);
        vector_bool m433;
        asc_lt_scalar(m433, v425, 16256, mask350);
        vector_uint16_t v434;
        asc_select(v434, v429, v432, m433);
        vector_bool m435;
        asc_gt_scalar(m435, r385, -32768, mask350);
        vector_uint16_t v436;
        asc_or(v436, v434, v420, mask350);
        vector_uint16_t v437;
        asc_select(v437, v436, v434, m435);
        vector_uint16_t v438;
        asc_shiftleft_scalar(v438, v437, 4, mask350);
        vector_uint16_t v439;
        asc_or(v439, v422, v438, mask350);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf344 + 0), *(vector_uint16_t*)&v439, mask350);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf345 + 0), *(vector_uint16_t*)&v395, mask352);
        vector_bfloat16_t v440;
        vector_bfloat16_t v441;
        asc_loadalign_deintlv(v440, v441, (__ubuf__ bfloat16_t*)(buf341 + 256));
        vector_uint16_t &r442 = (vector_uint16_t &)v440;
        vector_uint16_t v443;
        asc_and(v443, r442, v380, mask350);
        vector_uint16_t &r444 = (vector_uint16_t &)v441;
        vector_uint16_t v445;
        asc_and(v445, r444, v380, mask350);
        vector_uint16_t v446;
        asc_max(v446, v443, v445, mask350);
        vector_uint16_t v447;
        asc_reduce_max_datablock(v447, v446, mask350);
        vector_uint16_t v448;
        asc_add(v448, v447, v389, mask350);
        vector_uint16_t v449;
        asc_shiftright_scalar(v449, v448, 7, mask350);
        vector_uint16_t v450;
        asc_max(v450, v449, v392, mask350);
        vector_uint16_t v451;
        asc_sub(v451, v450, v394, mask350);
        vector_uint16_t v452;
        asc_sub(v452, v396, v451, mask350);
        vector_uint16_t v453;
        asc_shiftleft_scalar(v453, v452, 7, mask350);
        vector_uint16_t v454;
        asc_gather(v454, v453, v400);
        vector_bfloat16_t &r455 = (vector_bfloat16_t &)v454;
        vector_bfloat16_t v456;
        asc_mul(v456, v440, r455, mask350);
        vector_uint16_t &r457 = (vector_uint16_t &)v456;
        vector_uint16_t v458;
        asc_and(v458, r457, v380, mask350);
        vector_bool m459;
        asc_gt_scalar(m459, v458, 16000, mask350);
        vector_uint16_t v460;
        asc_select(v460, v406, v407, m459);
        vector_bool m461;
        asc_gt_scalar(m461, v458, 16192, mask350);
        vector_uint16_t v462;
        asc_select(v462, v394, v460, m461);
        vector_uint16_t v463;
        asc_add(v463, v458, v412, mask350);
        vector_uint16_t v464;
        asc_shiftright_scalar(v464, v463, 6, mask350);
        vector_uint16_t v465;
        asc_sub(v465, v464, v415, mask350);
        vector_bool m466;
        asc_lt_scalar(m466, v458, 16256, mask350);
        vector_uint16_t v467;
        asc_select(v467, v462, v465, m466);
        vector_bool m468;
        asc_gt_scalar(m468, r442, -32768, mask350);
        vector_uint16_t v469;
        asc_or(v469, v467, v420, mask350);
        vector_uint16_t v470;
        asc_select(v470, v469, v467, m468);
        vector_bfloat16_t v471;
        asc_mul(v471, v441, r455, mask350);
        vector_uint16_t &r472 = (vector_uint16_t &)v471;
        vector_uint16_t v473;
        asc_and(v473, r472, v380, mask350);
        vector_bool m474;
        asc_gt_scalar(m474, v473, 16000, mask350);
        vector_uint16_t v475;
        asc_select(v475, v406, v407, m474);
        vector_bool m476;
        asc_gt_scalar(m476, v473, 16192, mask350);
        vector_uint16_t v477;
        asc_select(v477, v394, v475, m476);
        vector_uint16_t v478;
        asc_add(v478, v473, v412, mask350);
        vector_uint16_t v479;
        asc_shiftright_scalar(v479, v478, 6, mask350);
        vector_uint16_t v480;
        asc_sub(v480, v479, v415, mask350);
        vector_bool m481;
        asc_lt_scalar(m481, v473, 16256, mask350);
        vector_uint16_t v482;
        asc_select(v482, v477, v480, m481);
        vector_bool m483;
        asc_gt_scalar(m483, r444, -32768, mask350);
        vector_uint16_t v484;
        asc_or(v484, v482, v420, mask350);
        vector_uint16_t v485;
        asc_select(v485, v484, v482, m483);
        vector_uint16_t v486;
        asc_shiftleft_scalar(v486, v485, 4, mask350);
        vector_uint16_t v487;
        asc_or(v487, v470, v486, mask350);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf344 + 128), *(vector_uint16_t*)&v487, mask350);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf345 + 32), *(vector_uint16_t*)&v451, mask352);
        vector_bfloat16_t v488;
        vector_bfloat16_t v489;
        asc_loadalign_deintlv(v488, v489, (__ubuf__ bfloat16_t*)(buf341 + 512));
        vector_uint16_t &r490 = (vector_uint16_t &)v488;
        vector_uint16_t v491;
        asc_and(v491, r490, v380, mask350);
        vector_uint16_t &r492 = (vector_uint16_t &)v489;
        vector_uint16_t v493;
        asc_and(v493, r492, v380, mask350);
        vector_uint16_t v494;
        asc_max(v494, v491, v493, mask350);
        vector_uint16_t v495;
        asc_reduce_max_datablock(v495, v494, mask350);
        vector_uint16_t v496;
        asc_add(v496, v495, v389, mask350);
        vector_uint16_t v497;
        asc_shiftright_scalar(v497, v496, 7, mask350);
        vector_uint16_t v498;
        asc_max(v498, v497, v392, mask350);
        vector_uint16_t v499;
        asc_sub(v499, v498, v394, mask350);
        vector_uint16_t v500;
        asc_sub(v500, v396, v499, mask350);
        vector_uint16_t v501;
        asc_shiftleft_scalar(v501, v500, 7, mask350);
        vector_uint16_t v502;
        asc_gather(v502, v501, v400);
        vector_bfloat16_t &r503 = (vector_bfloat16_t &)v502;
        vector_bfloat16_t v504;
        asc_mul(v504, v488, r503, mask350);
        vector_uint16_t &r505 = (vector_uint16_t &)v504;
        vector_uint16_t v506;
        asc_and(v506, r505, v380, mask350);
        vector_bool m507;
        asc_gt_scalar(m507, v506, 16000, mask350);
        vector_uint16_t v508;
        asc_select(v508, v406, v407, m507);
        vector_bool m509;
        asc_gt_scalar(m509, v506, 16192, mask350);
        vector_uint16_t v510;
        asc_select(v510, v394, v508, m509);
        vector_uint16_t v511;
        asc_add(v511, v506, v412, mask350);
        vector_uint16_t v512;
        asc_shiftright_scalar(v512, v511, 6, mask350);
        vector_uint16_t v513;
        asc_sub(v513, v512, v415, mask350);
        vector_bool m514;
        asc_lt_scalar(m514, v506, 16256, mask350);
        vector_uint16_t v515;
        asc_select(v515, v510, v513, m514);
        vector_bool m516;
        asc_gt_scalar(m516, r490, -32768, mask350);
        vector_uint16_t v517;
        asc_or(v517, v515, v420, mask350);
        vector_uint16_t v518;
        asc_select(v518, v517, v515, m516);
        vector_bfloat16_t v519;
        asc_mul(v519, v489, r503, mask350);
        vector_uint16_t &r520 = (vector_uint16_t &)v519;
        vector_uint16_t v521;
        asc_and(v521, r520, v380, mask350);
        vector_bool m522;
        asc_gt_scalar(m522, v521, 16000, mask350);
        vector_uint16_t v523;
        asc_select(v523, v406, v407, m522);
        vector_bool m524;
        asc_gt_scalar(m524, v521, 16192, mask350);
        vector_uint16_t v525;
        asc_select(v525, v394, v523, m524);
        vector_uint16_t v526;
        asc_add(v526, v521, v412, mask350);
        vector_uint16_t v527;
        asc_shiftright_scalar(v527, v526, 6, mask350);
        vector_uint16_t v528;
        asc_sub(v528, v527, v415, mask350);
        vector_bool m529;
        asc_lt_scalar(m529, v521, 16256, mask350);
        vector_uint16_t v530;
        asc_select(v530, v525, v528, m529);
        vector_bool m531;
        asc_gt_scalar(m531, r492, -32768, mask350);
        vector_uint16_t v532;
        asc_or(v532, v530, v420, mask350);
        vector_uint16_t v533;
        asc_select(v533, v532, v530, m531);
        vector_uint16_t v534;
        asc_shiftleft_scalar(v534, v533, 4, mask350);
        vector_uint16_t v535;
        asc_or(v535, v518, v534, mask350);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf344 + 256), *(vector_uint16_t*)&v535, mask350);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf345 + 64), *(vector_uint16_t*)&v499, mask352);
        if constexpr (kResM > 6) {
            vector_bfloat16_t v488_p3;
            vector_bfloat16_t v489_p3;
            asc_loadalign_deintlv(v488_p3, v489_p3, (__ubuf__ bfloat16_t*)(buf341 + 768));
            vector_uint16_t &r490_p3 = (vector_uint16_t &)v488_p3;
            vector_uint16_t v491_p3;
            asc_and(v491_p3, r490_p3, v380, mask350);
            vector_uint16_t &r492_p3 = (vector_uint16_t &)v489_p3;
            vector_uint16_t v493_p3;
            asc_and(v493_p3, r492_p3, v380, mask350);
            vector_uint16_t v494_p3;
            asc_max(v494_p3, v491_p3, v493_p3, mask350);
            vector_uint16_t v495_p3;
            asc_reduce_max_datablock(v495_p3, v494_p3, mask350);
            vector_uint16_t v496_p3;
            asc_add(v496_p3, v495_p3, v389, mask350);
            vector_uint16_t v497_p3;
            asc_shiftright_scalar(v497_p3, v496_p3, 7, mask350);
            vector_uint16_t v498_p3;
            asc_max(v498_p3, v497_p3, v392, mask350);
            vector_uint16_t v499_p3;
            asc_sub(v499_p3, v498_p3, v394, mask350);
            vector_uint16_t v500_p3;
            asc_sub(v500_p3, v396, v499_p3, mask350);
            vector_uint16_t v501_p3;
            asc_shiftleft_scalar(v501_p3, v500_p3, 7, mask350);
            vector_uint16_t v502_p3;
            asc_gather(v502_p3, v501_p3, v400);
            vector_bfloat16_t &r503_p3 = (vector_bfloat16_t &)v502_p3;
            vector_bfloat16_t v504_p3;
            asc_mul(v504_p3, v488_p3, r503_p3, mask350);
            vector_uint16_t &r505_p3 = (vector_uint16_t &)v504_p3;
            vector_uint16_t v506_p3;
            asc_and(v506_p3, r505_p3, v380, mask350);
            vector_bool m507_p3;
            asc_gt_scalar(m507_p3, v506_p3, 16000, mask350);
            vector_uint16_t v508_p3;
            asc_select(v508_p3, v406, v407, m507_p3);
            vector_bool m509_p3;
            asc_gt_scalar(m509_p3, v506_p3, 16192, mask350);
            vector_uint16_t v510_p3;
            asc_select(v510_p3, v394, v508_p3, m509_p3);
            vector_uint16_t v511_p3;
            asc_add(v511_p3, v506_p3, v412, mask350);
            vector_uint16_t v512_p3;
            asc_shiftright_scalar(v512_p3, v511_p3, 6, mask350);
            vector_uint16_t v513_p3;
            asc_sub(v513_p3, v512_p3, v415, mask350);
            vector_bool m514_p3;
            asc_lt_scalar(m514_p3, v506_p3, 16256, mask350);
            vector_uint16_t v515_p3;
            asc_select(v515_p3, v510_p3, v513_p3, m514_p3);
            vector_bool m516_p3;
            asc_gt_scalar(m516_p3, r490_p3, -32768, mask350);
            vector_uint16_t v517_p3;
            asc_or(v517_p3, v515_p3, v420, mask350);
            vector_uint16_t v518_p3;
            asc_select(v518_p3, v517_p3, v515_p3, m516_p3);
            vector_bfloat16_t v519_p3;
            asc_mul(v519_p3, v489_p3, r503_p3, mask350);
            vector_uint16_t &r520_p3 = (vector_uint16_t &)v519_p3;
            vector_uint16_t v521_p3;
            asc_and(v521_p3, r520_p3, v380, mask350);
            vector_bool m522_p3;
            asc_gt_scalar(m522_p3, v521_p3, 16000, mask350);
            vector_uint16_t v523_p3;
            asc_select(v523_p3, v406, v407, m522_p3);
            vector_bool m524_p3;
            asc_gt_scalar(m524_p3, v521_p3, 16192, mask350);
            vector_uint16_t v525_p3;
            asc_select(v525_p3, v394, v523_p3, m524_p3);
            vector_uint16_t v526_p3;
            asc_add(v526_p3, v521_p3, v412, mask350);
            vector_uint16_t v527_p3;
            asc_shiftright_scalar(v527_p3, v526_p3, 6, mask350);
            vector_uint16_t v528_p3;
            asc_sub(v528_p3, v527_p3, v415, mask350);
            vector_bool m529_p3;
            asc_lt_scalar(m529_p3, v521_p3, 16256, mask350);
            vector_uint16_t v530_p3;
            asc_select(v530_p3, v525_p3, v528_p3, m529_p3);
            vector_bool m531_p3;
            asc_gt_scalar(m531_p3, r492_p3, -32768, mask350);
            vector_uint16_t v532_p3;
            asc_or(v532_p3, v530_p3, v420, mask350);
            vector_uint16_t v533_p3;
            asc_select(v533_p3, v532_p3, v530_p3, m531_p3);
            vector_uint16_t v534_p3;
            asc_shiftleft_scalar(v534_p3, v533_p3, 4, mask350);
            vector_uint16_t v535_p3;
            asc_or(v535_p3, v518_p3, v534_p3, mask350);
            asc_storealign_pack((__ubuf__ uint16_t*)(buf344 + 384), *(vector_uint16_t*)&v535_p3, mask350);
            asc_storealign_pack((__ubuf__ uint16_t*)(buf345 + 96), *(vector_uint16_t*)&v499_p3, mask352);
        }
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i536 = 0; i536 < 1; i536 = (int32_t)((uint32_t)i536 + (uint32_t)1)) {
        vector_uint8_t v537;
        asc_arange(*(vector_int8_t*)&v537, static_cast<int8_t>(0));
        vector_uint8_t v538;
        asc_duplicate_scalar(v538, 56, mask351);
        vector_uint8_t v539;
        asc_and(v539, v537, v538, mask351);
        vector_uint8_t v540;
        asc_shiftleft_scalar(v540, v539, 2, mask351);
        vector_uint8_t v541;
        asc_duplicate_scalar(v541, 7, mask351);
        vector_uint8_t v542;
        asc_and(v542, v537, v541, mask351);
        vector_uint8_t v543;
        asc_or(v543, v540, v542, mask351);
        vector_uint8_t v544;
        asc_loadalign(v544, buf345 + 0);
        vector_uint8_t v545;
        asc_gather(v545, v544, v543);
        asc_storealign(buf346 + 0, v545, mask351);
    }
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf5(__ubuf__ float* buf575, __ubuf__ float* buf576, __ubuf__ float* buf577, float arg578, __ubuf__ bfloat16_t* buf579, __ubuf__ bfloat16_t* buf580)
{
    vector_bool vmask;
    float c581 = 0.5f;
    float c582 = -1.0f;
    float c583 = 1.0f;
    float c584 = 0.001953125f;
    vector_bool mask585 = asc_create_mask_b32(PAT_ALL);
    #pragma unroll 8
    for (int32_t i586 = 0; i586 < 512; i586 = (int32_t)((uint32_t)i586 + (uint32_t)64)) {
        int32_t t587 = i586;
        vector_float v588;
        asc_loadalign(v588, buf575 + t587);
        vector_float v589;
        asc_loadalign(v589, buf576 + t587);
        int32_t t590 = i586 + 512;
        int32_t t591 = t590;
        vector_float v592;
        asc_loadalign(v592, buf575 + t591);
        vector_float v593;
        asc_loadalign(v593, buf576 + t591);
        vector_float v594;
        asc_max(v594, v592, v593, mask585);
        vector_float v595;
        asc_sub(v595, v592, v594, mask585);
        vector_float v596;
        asc_exp(v596, v595, mask585);
        vector_float v597;
        asc_sub(v597, v593, v594, mask585);
        vector_float v598;
        asc_exp(v598, v597, mask585);
        vector_float v599;
        asc_add(v599, v596, v598, mask585);
        vector_float v600;
        asc_div(v600, v596, v599, mask585);
        vector_float v601;
        asc_mul(v601, v600, v588, mask585);
        vector_float v602;
        asc_div(v602, v598, v599, mask585);
        vector_float v603;
        asc_mul(v603, v602, v589, mask585);
        vector_float v604;
        asc_add(v604, v601, v603, mask585);
        vector_bfloat16_t v605;
        asc_float2bfloat16_rn(v605, v604, mask585, ASC_POSITION_EVEN);
        vector_float v606;
        asc_bfloat162float(v606, *(vector_bfloat16_t*)&v605, mask585
);
        asc_storealign(buf577 + t587, v606, mask585);
    }
    asc_mem_bar(VST_VLD);
    vector_float v607;
    asc_loadalign(v607, buf577 + 0);
    vector_float v608;
    asc_loadalign(v608, buf577 + 256);
    vector_float v609;
    asc_mul(v609, v607, v607, mask585);
    vector_float v610;
    asc_mul(v610, v608, v608, mask585);
    vector_float v611;
    asc_add(v611, v609, v610, mask585);
    vector_float v612;
    asc_reduce_sum(v612, v611, mask585);
    vector_float v613;
    asc_loadalign(v613, buf577 + 64);
    vector_float v614;
    asc_loadalign(v614, buf577 + 320);
    vector_float v615;
    asc_mul(v615, v613, v613, mask585);
    vector_float v616;
    asc_mul(v616, v614, v614, mask585);
    vector_float v617;
    asc_add(v617, v615, v616, mask585);
    vector_float v618;
    asc_reduce_sum(v618, v617, mask585);
    vector_float v619;
    asc_loadalign(v619, buf577 + 128);
    vector_float v620;
    asc_loadalign(v620, buf577 + 384);
    vector_float v621;
    asc_mul(v621, v619, v619, mask585);
    vector_float v622;
    asc_mul(v622, v620, v620, mask585);
    vector_float v623;
    asc_add(v623, v621, v622, mask585);
    vector_float v624;
    asc_reduce_sum(v624, v623, mask585);
    vector_float v625;
    asc_loadalign(v625, buf577 + 192);
    vector_float v626;
    asc_loadalign(v626, buf577 + 448);
    vector_float v627;
    asc_mul(v627, v625, v625, mask585);
    vector_float v628;
    asc_mul(v628, v626, v626, mask585);
    vector_float v629;
    asc_add(v629, v627, v628, mask585);
    vector_float v630;
    asc_reduce_sum(v630, v629, mask585);
    vector_float v631;
    asc_add(v631, v612, v618, mask585);
    vector_float v632;
    asc_add(v632, v624, v630, mask585);
    vector_float v633;
    asc_add(v633, v631, v632, mask585);
    vector_float v634;
    asc_mul_scalar(v634, v633, c584, mask585);
    vector_float v635;
    asc_add_scalar(v635, v634, arg578, mask585);
    vector_float v636;
    asc_duplicate_scalar(v636, c583);
    vector_float v637;
    asc_sqrt(v637, v635, mask585);
    vector_float v638;
    asc_div(v638, v636, v637, mask585);
    vector_float v639;
    asc_mul(v639, v638, v638, mask585);
    vector_float v640;
    asc_mul_scalar(v640, v639, c582, mask585);
    asc_mula(v640, v638, v638, mask585);
    vector_float v641;
    asc_mul_scalar(v641, v635, c582, mask585);
    asc_mula(v636, v641, v639, mask585);
    asc_mula(v636, v641, v640, mask585);
    vector_float v642;
    asc_mul_scalar(v642, v638, c581, mask585);
    asc_mula(v638, v642, v636, mask585);
    vector_float v643;
    asc_duplicate(v643, v638, mask585);
    asc_mem_bar(VST_VLD);
    #pragma unroll 8
    for (int32_t i644 = 0; i644 < 512; i644 = (int32_t)((uint32_t)i644 + (uint32_t)64)) {
        int32_t t645 = i644;
        vector_float v646;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v646, (__ubuf__ bfloat16_t*) (buf579 + t645));
        vector_float v647;
        asc_bfloat162float(v647, *(vector_bfloat16_t*)&v646, mask585
);
        vector_float v648;
        asc_loadalign(v648, buf577 + t645);
        vector_float v649;
        asc_mul(v649, v648, v643, mask585);
        vector_float v650;
        asc_mul(v650, v649, v647, mask585);
        vector_bfloat16_t v651;
        asc_float2bfloat16_rn(v651, v650, mask585, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf580 + t645), *(vector_uint32_t*)&v651, mask585);
    }
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf6(__ubuf__ bfloat16_t* buf652, __ubuf__ bfloat16_t* buf653)
{
    vector_bool vmask;
    float c654 = 0.0f;
    vector_bool mask655 = asc_create_mask_b32(PAT_ALL);
    vector_float v656;
    asc_duplicate_scalar(v656, c654);
    #pragma unroll 8
    for (int32_t i657 = 0; i657 < 512; i657 = (int32_t)((uint32_t)i657 + (uint32_t)64)) {
        int32_t t658 = i657;
        vector_float v659;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v659, (__ubuf__ bfloat16_t*) (buf652 + t658));
        vector_float v660;
        asc_bfloat162float(v660, *(vector_bfloat16_t*)&v659, mask655
);
        vector_float v661;
        asc_mul(v661, v656, v660, mask655);
        vector_bfloat16_t v662;
        asc_float2bfloat16_rn(v662, v661, mask655, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf653 + t658), *(vector_uint32_t*)&v662, mask655);
    }
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf7(__ubuf__ bfloat16_t* buf663, __ubuf__ float* buf664, __ubuf__ float* buf665, __ubuf__ float* buf666)
{
    vector_bool vmask;
    vector_bool mask667 = asc_create_mask_b32(PAT_ALL);
    uint32_t rem669 = 8;
    vector_bool mask668 = asc_update_mask_b16(rem669);
    uint32_t rem671 = 32;
    vector_bool mask670 = asc_update_mask_b16(rem671);
    uint32_t rem673 = 32;
    vector_bool mask672 = asc_update_mask_b32(rem673);
    vector_float v674;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v674, (__ubuf__ bfloat16_t*) (buf663 + 448));
    vector_float v675;
    asc_bfloat162float(v675, *(vector_bfloat16_t*)&v674, mask667
);
    asc_storealign(buf664 + 0, v675, mask667);
    asc_mem_bar(VST_VLD);
    for (int32_t i676 = 0; i676 < 1; i676 = (int32_t)((uint32_t)i676 + (uint32_t)1)) {
        vector_float v677;
        vector_float v678;
        asc_loadalign_deintlv(v677, v678, (__ubuf__ float*)(buf664 + 0));
        vector_float v679;
        vector_float v680;
        asc_loadalign_deintlv(v679, v680, (__ubuf__ float*)(buf665 + 0));
        vector_float v681;
        vector_float v682;
        asc_loadalign_deintlv(v681, v682, (__ubuf__ float*)(buf666 + 0));
        vector_float v683;
        asc_mul(v683, v677, v679, mask672);
        vector_float v684;
        asc_mul(v684, v678, v681, mask672);
        vector_float v685;
        asc_sub(v685, v683, v684, mask672);
        vector_float v686;
        asc_mul(v686, v678, v679, mask672);
        vector_float v687;
        asc_mul(v687, v677, v681, mask672);
        vector_float v688;
        asc_add(v688, v686, v687, mask672);
        vector_float v689;
        vector_float v690;
        asc_intlv(v689, v690, v685, v688);
        vector_bfloat16_t v691;
        asc_float2bfloat16_rn(v691, v689, mask667, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf663 + 448), *(vector_uint32_t*)&v691, mask667);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf8(__ubuf__ bfloat16_t* buf692, __ubuf__ bfloat16_t* buf693, __ubuf__ float* buf694, __ubuf__ float* buf695, float arg696, __ubuf__ float* buf697, __ubuf__ float* buf698, __ubuf__ bfloat16_t* buf699)
{
    vector_bool vmask;
    float c700 = 1.0f;
    float c701 = 0.0078125f;
    vector_bool mask702 = asc_create_mask_b32(PAT_ALL);
    vector_float v703;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v703, (__ubuf__ bfloat16_t*) (buf692 + 0));
    vector_float v704;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v704, (__ubuf__ bfloat16_t*) (buf693 + 0));
    vector_float v705;
    asc_bfloat162float(v705, *(vector_bfloat16_t*)&v703, mask702
);
    asc_storealign(buf694 + 0, v705, mask702);
    vector_float v706;
    asc_bfloat162float(v706, *(vector_bfloat16_t*)&v704, mask702
);
    asc_storealign(buf695 + 0, v706, mask702);
    vector_float v707;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v707, (__ubuf__ bfloat16_t*) (buf692 + 64));
    vector_float v708;
    asc_loadalign_unpack(*( vector_bfloat16_t*)&v708, (__ubuf__ bfloat16_t*) (buf693 + 64));
    vector_float v709;
    asc_bfloat162float(v709, *(vector_bfloat16_t*)&v707, mask702
);
    asc_storealign(buf694 + 64, v709, mask702);
    vector_float v710;
    asc_bfloat162float(v710, *(vector_bfloat16_t*)&v708, mask702
);
    asc_storealign(buf695 + 64, v710, mask702);
    asc_mem_bar(VST_VLD);
    for (int32_t i711 = 0; i711 < 1; i711 = (int32_t)((uint32_t)i711 + (uint32_t)1)) {
        vector_float v712;
        vector_float v713;
        asc_loadalign_deintlv(v712, v713, (__ubuf__ float*)(buf694 + 0));
        vector_float v714;
        vector_float v715;
        asc_loadalign_deintlv(v714, v715, (__ubuf__ float*)(buf695 + 0));
        vector_float v716;
        asc_mul(v716, v712, v712, mask702);
        vector_float v717;
        asc_mul(v717, v713, v713, mask702);
        vector_float v718;
        asc_add(v718, v716, v717, mask702);
        vector_float v719;
        asc_reduce_sum(v719, v718, mask702);
        vector_float v720;
        asc_duplicate(v720, v719, mask702);
        vector_float v721;
        asc_mul_scalar(v721, v720, c701, mask702);
        vector_float v722;
        asc_add_scalar(v722, v721, arg696, mask702);
        vector_float v723;
        asc_duplicate_scalar(v723, c700);
        vector_float v724;
        asc_sqrt(v724, v722, mask702);
        vector_float v725;
        asc_div(v725, v723, v724, mask702);
        vector_float v726;
        asc_mul(v726, v712, v725, mask702);
        vector_float v727;
        asc_mul(v727, v726, v714, mask702);
        vector_float v728;
        asc_mul(v728, v713, v725, mask702);
        vector_float v729;
        asc_mul(v729, v728, v715, mask702);
        vector_uint32_t &r730 = (vector_uint32_t &)v727;
        vector_uint32_t v731;
        asc_duplicate_scalar(v731, 1);
        vector_uint32_t v732;
        asc_shiftright_scalar(v732, r730, 16, mask702);
        vector_uint32_t v733;
        asc_and(v733, v732, v731, mask702);
        vector_uint32_t v734;
        asc_add_scalar(v734, v733, 32767, mask702);
        vector_uint32_t v735;
        asc_add(v735, r730, v734, mask702);
        vector_uint32_t v736;
        asc_duplicate_scalar(v736, -65536);
        vector_uint32_t v737;
        asc_and(v737, v735, v736, mask702);
        vector_float &r738 = (vector_float &)v737;
        vector_uint32_t &r739 = (vector_uint32_t &)v729;
        vector_uint32_t v740;
        asc_shiftright_scalar(v740, r739, 16, mask702);
        vector_uint32_t v741;
        asc_and(v741, v740, v731, mask702);
        vector_uint32_t v742;
        asc_add_scalar(v742, v741, 32767, mask702);
        vector_uint32_t v743;
        asc_add(v743, r739, v742, mask702);
        vector_uint32_t v744;
        asc_and(v744, v743, v736, mask702);
        vector_float &r745 = (vector_float &)v744;
        vector_float v746;
        vector_float v747;
        asc_loadalign_deintlv(v746, v747, (__ubuf__ float*)(buf697 + 0));
        vector_float v748;
        vector_float v749;
        asc_loadalign_deintlv(v748, v749, (__ubuf__ float*)(buf698 + 0));
        vector_float v750;
        asc_mul(v750, r738, v746, mask702);
        vector_float v751;
        asc_mul(v751, r745, v748, mask702);
        vector_float v752;
        asc_sub(v752, v750, v751, mask702);
        vector_float v753;
        asc_mul(v753, r745, v746, mask702);
        vector_float v754;
        asc_mul(v754, r738, v748, mask702);
        vector_float v755;
        asc_add(v755, v753, v754, mask702);
        vector_float v756;
        vector_float v757;
        asc_intlv(v756, v757, r738, r745);
        vector_float v758;
        vector_float v759;
        asc_intlv(v758, v759, v752, v755);
        vector_bfloat16_t v760;
        asc_float2bfloat16_rn(v760, v756, mask702, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf699 + 0), *(vector_uint32_t*)&v760, mask702);
        vector_bfloat16_t v761;
        asc_float2bfloat16_rn(v761, v759, mask702, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf699 + 64), *(vector_uint32_t*)&v761, mask702);
    }
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf9(__ubuf__ bfloat16_t* buf762, __ubuf__ uint16_t* buf763, __ubuf__ uint8_t* buf764, __ubuf__ uint8_t* buf765)
{
    vector_bool vmask;
    vector_bool mask766 = asc_create_mask_b16(PAT_ALL);
    uint32_t rem768 = 4;
    vector_bool mask767 = asc_update_mask_b16(rem768);
    uint32_t rem770 = 64;
    vector_bool mask769 = asc_update_mask_b16(rem770);
    vector_bfloat16_t v771;
    vector_bfloat16_t v772;
    asc_loadalign_deintlv(v771, v772, (__ubuf__ bfloat16_t*)(buf762 + 0));
    vector_uint16_t v773;
    asc_duplicate_scalar(v773, 32767);
    vector_uint16_t &r774 = (vector_uint16_t &)v771;
    vector_uint16_t v775;
    asc_and(v775, r774, v773, mask766);
    vector_uint16_t &r776 = (vector_uint16_t &)v772;
    vector_uint16_t v777;
    asc_and(v777, r776, v773, mask766);
    vector_uint16_t v778;
    asc_max(v778, v775, v777, mask766);
    vector_uint16_t v779;
    asc_reduce_max_datablock(v779, v778, mask766);
    vector_uint16_t v780;
    asc_shiftright_scalar(v780, v779, 7, mask766);
    vector_uint16_t v781;
    asc_duplicate_scalar(v781, 127);
    vector_uint16_t v782;
    asc_and(v782, v779, v781, mask766);
    vector_uint16_t v783;
    asc_add_scalar(v783, v780, 1, mask766);
    vector_bool m784;
    asc_gt_scalar(m784, v782, 64, mask766);
    vector_uint16_t v785;
    asc_select(v785, v783, v780, m784);
    vector_uint16_t v786;
    asc_max_scalar(v786, v785, 3, mask766);
    vector_uint16_t v787;
    asc_duplicate_scalar(v787, 2);
    vector_uint16_t v788;
    asc_sub(v788, v786, v787, mask766);
    vector_uint16_t v789;
    asc_duplicate_scalar(v789, 254);
    vector_uint16_t v790;
    asc_sub(v790, v789, v788, mask766);
    vector_uint16_t v791;
    asc_shiftleft_scalar(v791, v790, 7, mask766);
    asc_storealign(buf763 + 0, v791, mask767);
    asc_storealign_pack((__ubuf__ uint16_t*)(buf764 + 0), *(vector_uint16_t*)&v788, mask767);
    asc_mem_bar(VST_VLD);
    for (int32_t i792 = 0; i792 < 1; i792 = (int32_t)((uint32_t)i792 + (uint32_t)1)) {
        vector_uint16_t v793;
        vlds(v793, (__ubuf__ uint16_t*)(buf763 + 0), 0, E2B_B16);
        vector_bfloat16_t &r794 = (vector_bfloat16_t &)v793;
        vector_bfloat16_t v795;
        asc_mul(v795, v771, r794, mask766);
        vector_uint16_t &r796 = (vector_uint16_t &)v795;
        vector_uint16_t v797;
        asc_and(v797, r796, v773, mask766);
        vector_uint16_t v798;
        asc_duplicate_scalar(v798, 0);
        vector_uint16_t v799;
        asc_duplicate_scalar(v799, 1);
        vector_uint16_t v800;
        asc_add(v800, v798, v799, mask766);
        vector_bool m801;
        asc_gt_scalar(m801, v797, 16000, mask766);
        vector_uint16_t v802;
        asc_select(v802, v800, v798, m801);
        vector_uint16_t v803;
        asc_add(v803, v802, v799, mask766);
        vector_bool m804;
        asc_gt_scalar(m804, v797, 16192, mask766);
        vector_uint16_t v805;
        asc_select(v805, v803, v802, m804);
        vector_uint16_t v806;
        asc_add(v806, v805, v799, mask766);
        vector_bool m807;
        asc_gt_scalar(m807, v797, 16288, mask766);
        vector_uint16_t v808;
        asc_select(v808, v806, v805, m807);
        vector_uint16_t v809;
        asc_add(v809, v808, v799, mask766);
        vector_bool m810;
        asc_gt_scalar(m810, v797, 16352, mask766);
        vector_uint16_t v811;
        asc_select(v811, v809, v808, m810);
        vector_uint16_t v812;
        asc_add(v812, v811, v799, mask766);
        vector_bool m813;
        asc_gt_scalar(m813, v797, 16416, mask766);
        vector_uint16_t v814;
        asc_select(v814, v812, v811, m813);
        vector_uint16_t v815;
        asc_add(v815, v814, v799, mask766);
        vector_bool m816;
        asc_gt_scalar(m816, v797, 16480, mask766);
        vector_uint16_t v817;
        asc_select(v817, v815, v814, m816);
        vector_uint16_t v818;
        asc_add(v818, v817, v799, mask766);
        vector_bool m819;
        asc_gt_scalar(m819, v797, 16544, mask766);
        vector_uint16_t v820;
        asc_select(v820, v818, v817, m819);
        vector_uint16_t v821;
        asc_shiftright_scalar(v821, r796, 15, mask766);
        vector_uint16_t v822;
        asc_shiftleft_scalar(v822, v821, 3, mask766);
        vector_bool m823;
        asc_gt(m823, v797, v798, mask766);
        vector_uint16_t v824;
        asc_select(v824, v822, v798, m823);
        vector_uint16_t v825;
        asc_or(v825, v820, v824, mask766);
        vector_bfloat16_t v826;
        asc_mul(v826, v772, r794, mask766);
        vector_uint16_t &r827 = (vector_uint16_t &)v826;
        vector_uint16_t v828;
        asc_and(v828, r827, v773, mask766);
        vector_bool m829;
        asc_gt_scalar(m829, v828, 16000, mask766);
        vector_uint16_t v830;
        asc_select(v830, v800, v798, m829);
        vector_uint16_t v831;
        asc_add(v831, v830, v799, mask766);
        vector_bool m832;
        asc_gt_scalar(m832, v828, 16192, mask766);
        vector_uint16_t v833;
        asc_select(v833, v831, v830, m832);
        vector_uint16_t v834;
        asc_add(v834, v833, v799, mask766);
        vector_bool m835;
        asc_gt_scalar(m835, v828, 16288, mask766);
        vector_uint16_t v836;
        asc_select(v836, v834, v833, m835);
        vector_uint16_t v837;
        asc_add(v837, v836, v799, mask766);
        vector_bool m838;
        asc_gt_scalar(m838, v828, 16352, mask766);
        vector_uint16_t v839;
        asc_select(v839, v837, v836, m838);
        vector_uint16_t v840;
        asc_add(v840, v839, v799, mask766);
        vector_bool m841;
        asc_gt_scalar(m841, v828, 16416, mask766);
        vector_uint16_t v842;
        asc_select(v842, v840, v839, m841);
        vector_uint16_t v843;
        asc_add(v843, v842, v799, mask766);
        vector_bool m844;
        asc_gt_scalar(m844, v828, 16480, mask766);
        vector_uint16_t v845;
        asc_select(v845, v843, v842, m844);
        vector_uint16_t v846;
        asc_add(v846, v845, v799, mask766);
        vector_bool m847;
        asc_gt_scalar(m847, v828, 16544, mask766);
        vector_uint16_t v848;
        asc_select(v848, v846, v845, m847);
        vector_uint16_t v849;
        asc_shiftright_scalar(v849, r827, 15, mask766);
        vector_uint16_t v850;
        asc_shiftleft_scalar(v850, v849, 3, mask766);
        vector_bool m851;
        asc_gt(m851, v828, v798, mask766);
        vector_uint16_t v852;
        asc_select(v852, v850, v798, m851);
        vector_uint16_t v853;
        asc_or(v853, v848, v852, mask766);
        vector_uint16_t v854;
        asc_shiftleft_scalar(v854, v853, 4, mask766);
        vector_uint16_t v855;
        asc_or(v855, v825, v854, mask766);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf765 + 0), *(vector_uint16_t*)&v855, mask769);
    }
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf10(__ubuf__ float* buf856, __ubuf__ bfloat16_t* buf857)
{
    vector_bool vmask;
    for (int32_t i858 = 0; i858 < 1; i858 = (int32_t)((uint32_t)i858 + (uint32_t)1)) {
        uint32_t rem860 = 32;
        vector_bool mask859 = asc_update_mask_b32(rem860);
        vector_float v861;
        asc_loadalign(v861, buf856 + 0);
        vector_bfloat16_t v862;
        asc_float2bfloat16_rn(v862, v861, mask859, ASC_POSITION_EVEN);
        vector_uint32_t &r863 = (vector_uint32_t &)v862;
        vector_uint16_t v864;
        asc_pack_to_low(*(vector_uint16_t*)&v864, *(vector_uint32_t*)&r863);
        vector_bfloat16_t &r865 = (vector_bfloat16_t &)v864;
        uint32_t rem867 = 32;
        vector_bool mask866 = asc_update_mask_b16(rem867);
        asc_storealign(buf857 + 0, r865, mask866);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf11(__ubuf__ bfloat16_t* buf868, __ubuf__ bfloat16_t* buf869, int64_t arg870, bool arg871, __ubuf__ uint16_t* buf872)
{
    vector_bool vmask;
    bfloat16_t c873 = __builtin_bit_cast(bfloat16_t, (uint16_t)0);
    vector_bool mask874 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t v875;
    asc_duplicate_scalar(v875, c873, mask874);
    vector_bfloat16_t iter876 = v875;
    #pragma unroll 4
    for (int32_t i877 = 0; i877 < 32; i877 = (int32_t)((uint32_t)i877 + (uint32_t)1)) {
        int32_t t878 = i877 * 128;
        int32_t t879 = t878;
        vector_bfloat16_t v880;
        asc_loadalign(v880, buf868 + t879);
        vector_bfloat16_t v881;
        asc_max_scalar(v881, v880, c873, mask874);
        int32_t t882 = i877;
        vector_bfloat16_t v883;
asc_loadalign_brc(v883, buf869 + t882);
        ca_prim::ca_madd_bfloat16(v881, v883, iter876, mask874);
        iter876 = v881;
    }
    vector_bfloat16_t v884;
    asc_add(v884, iter876, v875, mask874);
    vector_uint16_t &r885 = (vector_uint16_t &)v884;
    vector_uint16_t v886;
    asc_duplicate_scalar(v886, -32768, mask874);
    vector_uint16_t v887;
    asc_xor(v887, r885, v886, mask874);
    vector_uint16_t v888;
    asc_duplicate_scalar(v888, -1, mask874);
    vector_uint16_t v889;
    asc_xor(v889, r885, v888, mask874);
    vector_bool m890;
    asc_lt(m890, r885, v886, mask874);
    vector_uint16_t v891;
    asc_select(v891, v887, v889, m890);
    vector_uint16_t ifr892;
    if (arg871) {
        vector_uint16_t v893;
        asc_duplicate_scalar(v893, 0, mask874);
        ifr892 = v893;
    } else {
        bool cmp894 = arg870 < 128;
        vector_uint16_t ifr895;
        if (cmp894) {
            vector_uint16_t v896;
            asc_duplicate_scalar(v896, 0, mask874);
            vector_uint16_t v897;
            asc_arange(*(vector_int16_t*)&v897, static_cast<int16_t>(0));
            int16_t t898 = (int16_t)arg870;
            vector_bool m899;
            asc_lt_scalar(m899, v897, t898, mask874);
            vector_uint16_t v900;
            asc_select(v900, v891, v896, m899);
            ifr895 = v900;
        } else {
            ifr895 = v891;
        }
        ifr892 = ifr895;
    }
    for (int32_t i901 = 0; i901 < 1; i901 = (int32_t)((uint32_t)i901 + (uint32_t)1)) {
        asc_storealign(buf872 + 0, ifr892, mask874);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf12(int32_t arg902, __ubuf__ int32_t* buf903, __ubuf__ int32_t* buf904)
{
    vector_bool vmask;
    for (int32_t i905 = 0; i905 < 1; i905 = (int32_t)((uint32_t)i905 + (uint32_t)1)) {
        vector_bool mask906 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v907;
        asc_arange(v907, 0);
        vector_int32_t v908;
        asc_duplicate_scalar(v908, -1, mask906);
        vector_bool m909;
        asc_lt_scalar(m909, v907, arg902, mask906);
        vector_int32_t v910;
        asc_select(v910, v907, v908, m909);
        asc_storealign(buf903 + 0, v910, mask906);
        vector_int32_t v911;
        asc_arange(v911, 64);
        vector_bool m912;
        asc_lt_scalar(m912, v911, arg902, mask906);
        vector_int32_t v913;
        asc_select(v913, v911, v908, m912);
        asc_storealign(buf903 + 64, v913, mask906);
        vector_int32_t v914;
        asc_arange(v914, 128);
        vector_bool m915;
        asc_lt_scalar(m915, v914, arg902, mask906);
        vector_int32_t v916;
        asc_select(v916, v914, v908, m915);
        asc_storealign(buf903 + 128, v916, mask906);
        vector_int32_t v917;
        asc_arange(v917, 192);
        vector_bool m918;
        asc_lt_scalar(m918, v917, arg902, mask906);
        vector_int32_t v919;
        asc_select(v919, v917, v908, m918);
        asc_storealign(buf903 + 192, v919, mask906);
        vector_int32_t v920;
        asc_arange(v920, 256);
        vector_bool m921;
        asc_lt_scalar(m921, v920, arg902, mask906);
        vector_int32_t v922;
        asc_select(v922, v920, v908, m921);
        asc_storealign(buf903 + 256, v922, mask906);
        vector_int32_t v923;
        asc_arange(v923, 320);
        vector_bool m924;
        asc_lt_scalar(m924, v923, arg902, mask906);
        vector_int32_t v925;
        asc_select(v925, v923, v908, m924);
        asc_storealign(buf903 + 320, v925, mask906);
        vector_int32_t v926;
        asc_arange(v926, 384);
        vector_bool m927;
        asc_lt_scalar(m927, v926, arg902, mask906);
        vector_int32_t v928;
        asc_select(v928, v926, v908, m927);
        asc_storealign(buf903 + 384, v928, mask906);
        vector_int32_t v929;
        asc_arange(v929, 448);
        vector_bool m930;
        asc_lt_scalar(m930, v929, arg902, mask906);
        vector_int32_t v931;
        asc_select(v931, v929, v908, m930);
        asc_storealign(buf903 + 448, v931, mask906);
        vector_int32_t v932;
        asc_duplicate_scalar(v932, arg902, mask906);
        asc_storealign_1st(buf904 + 0, v932);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf13(int32_t arg933, __ubuf__ int32_t* buf934, __ubuf__ int32_t* buf935)
{
    vector_bool vmask;
    for (int32_t i936 = 0; i936 < 1; i936 = (int32_t)((uint32_t)i936 + (uint32_t)1)) {
        vector_bool mask937 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v938;
        asc_arange(v938, 0);
        vector_int32_t v939;
        asc_duplicate_scalar(v939, -1, mask937);
        vector_bool m940;
        asc_lt_scalar(m940, v938, arg933, mask937);
        vector_int32_t v941;
        asc_select(v941, v938, v939, m940);
        asc_storealign(buf934 + 0, v941, mask937);
        vector_int32_t v942;
        asc_arange(v942, 64);
        vector_bool m943;
        asc_lt_scalar(m943, v942, arg933, mask937);
        vector_int32_t v944;
        asc_select(v944, v942, v939, m943);
        asc_storealign(buf934 + 64, v944, mask937);
        vector_int32_t v945;
        asc_arange(v945, 128);
        vector_bool m946;
        asc_lt_scalar(m946, v945, arg933, mask937);
        vector_int32_t v947;
        asc_select(v947, v945, v939, m946);
        asc_storealign(buf934 + 128, v947, mask937);
        vector_int32_t v948;
        asc_arange(v948, 192);
        vector_bool m949;
        asc_lt_scalar(m949, v948, arg933, mask937);
        vector_int32_t v950;
        asc_select(v950, v948, v939, m949);
        asc_storealign(buf934 + 192, v950, mask937);
        vector_int32_t v951;
        asc_arange(v951, 256);
        vector_bool m952;
        asc_lt_scalar(m952, v951, arg933, mask937);
        vector_int32_t v953;
        asc_select(v953, v951, v939, m952);
        asc_storealign(buf934 + 256, v953, mask937);
        vector_int32_t v954;
        asc_arange(v954, 320);
        vector_bool m955;
        asc_lt_scalar(m955, v954, arg933, mask937);
        vector_int32_t v956;
        asc_select(v956, v954, v939, m955);
        asc_storealign(buf934 + 320, v956, mask937);
        vector_int32_t v957;
        asc_arange(v957, 384);
        vector_bool m958;
        asc_lt_scalar(m958, v957, arg933, mask937);
        vector_int32_t v959;
        asc_select(v959, v957, v939, m958);
        asc_storealign(buf934 + 384, v959, mask937);
        vector_int32_t v960;
        asc_arange(v960, 448);
        vector_bool m961;
        asc_lt_scalar(m961, v960, arg933, mask937);
        vector_int32_t v962;
        asc_select(v962, v960, v939, m961);
        asc_storealign(buf934 + 448, v962, mask937);
        vector_int32_t v963;
        asc_duplicate_scalar(v963, arg933, mask937);
        asc_storealign_1st(buf935 + 0, v963);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf14(__ubuf__ uint16_t* buf964, int32_t arg965)
{
    vector_bool vmask;
    for (int32_t i966 = 0; i966 < 1; i966 = (int32_t)((uint32_t)i966 + (uint32_t)1)) {
        vector_bool mask967 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t v968;
        asc_duplicate_scalar(v968, 0, mask967);
        asc_storealign(buf964 + arg965, v968, mask967);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf15(__ubuf__ uint16_t* buf969, int32_t arg970, int16_t arg971, __ubuf__ uint16_t* buf972, int32_t arg973)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf972;
    vector_bool mask974 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask975 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v976;
    asc_duplicate_scalar(v976, 0, mask974);
    vector_uint16_t v977;
    asc_duplicate_scalar(v977, -1, mask974);
    vector_uint16_t iter978 = v976;
    vector_uint16_t iter979 = v976;
    for (int32_t i980 = 0; i980 < arg970; i980 = (int32_t)((uint32_t)i980 + (uint32_t)1)) {
        int32_t t981 = (int32_t)((uint32_t)i980 * (uint32_t)256);
        int32_t t982 = t981;
        vector_uint16_t v983;
        asc_loadalign(v983, buf969 + t982);
        int32_t t984 = (int32_t)((uint32_t)t981 + (uint32_t)128);
        int32_t t985 = t984;
        vector_uint16_t v986;
        asc_loadalign(v986, buf969 + t985);
        vector_uint8_t &r987 = (vector_uint8_t &)v983;
        vector_uint8_t &r988 = (vector_uint8_t &)v986;
        vector_uint8_t v989;
        vector_uint8_t v990;
        asc_deintlv(v989, v990, r987, r988);
        vector_uint16_t v991 = iter978;
        asc_cumulative_histogram_bin0(v991, v990, mask975);
        vector_uint16_t v992 = iter979;
        asc_cumulative_histogram_bin1(v992, v990, mask975);
        iter978 = v991;
        iter979 = v992;
    }
    vector_uint16_t v993;
    asc_duplicate_scalar(v993, arg971, mask974);
    vector_uint16_t v994;
    asc_arange(*(vector_int16_t*)&v994, static_cast<int16_t>(0));
    vector_bool m995;
    asc_ge(m995, iter978, v993, mask974);
    vector_uint16_t v996;
    asc_select(v996, v994, v977, m995);
    vector_uint16_t v997;
    asc_arange(*(vector_int16_t*)&v997, static_cast<int16_t>(128));
    vector_bool m998;
    asc_ge(m998, iter979, v993, mask974);
    vector_uint16_t v999;
    asc_select(v999, v997, v977, m998);
    vector_uint16_t v1000;
    asc_min(v1000, v996, v999, mask974);
    vector_uint16_t v1001;
    asc_reduce_min(v1001, v1000, mask974);
    vector_uint16_t v1002;
    asc_duplicate(v1002, v1001, mask974);
    vector_uint16_t iter1003 = v976;
    vector_uint16_t iter1004 = v976;
    for (int32_t i1005 = 0; i1005 < arg970; i1005 = (int32_t)((uint32_t)i1005 + (uint32_t)1)) {
        int32_t t1006 = (int32_t)((uint32_t)i1005 * (uint32_t)256);
        int32_t t1007 = t1006;
        vector_uint16_t v1008;
        asc_loadalign(v1008, buf969 + t1007);
        int32_t t1009 = (int32_t)((uint32_t)t1006 + (uint32_t)128);
        int32_t t1010 = t1009;
        vector_uint16_t v1011;
        asc_loadalign(v1011, buf969 + t1010);
        vector_uint16_t v1012;
        asc_shiftright_scalar(v1012, v1008, 8, mask974);
        vector_uint16_t v1013;
        asc_shiftright_scalar(v1013, v1011, 8, mask974);
        vector_bool m1014;
        asc_lt(m1014, v1012, v1002, mask974);
        vector_uint16_t v1015;
        asc_select(v1015, v976, v1008, m1014);
        vector_bool m1016;
        asc_lt(m1016, v1013, v1002, mask974);
        vector_uint16_t v1017;
        asc_select(v1017, v976, v1011, m1016);
        vector_bool m1018;
        asc_gt(m1018, v1012, v1002, mask974);
        vector_uint16_t v1019;
        asc_select(v1019, v977, v1015, m1018);
        vector_bool m1020;
        asc_gt(m1020, v1013, v1002, mask974);
        vector_uint16_t v1021;
        asc_select(v1021, v977, v1017, m1020);
        vector_uint8_t &r1022 = (vector_uint8_t &)v1019;
        vector_uint8_t &r1023 = (vector_uint8_t &)v1021;
        vector_uint8_t v1024;
        vector_uint8_t v1025;
        asc_deintlv(v1024, v1025, r1022, r1023);
        vector_uint16_t v1026 = iter1003;
        asc_cumulative_histogram_bin0(v1026, v1024, mask975);
        vector_uint16_t v1027 = iter1004;
        asc_cumulative_histogram_bin1(v1027, v1024, mask975);
        iter1003 = v1026;
        iter1004 = v1027;
    }
    vector_bool m1028;
    asc_ge(m1028, iter1003, v993, mask974);
    vector_uint16_t v1029;
    asc_select(v1029, v994, v977, m1028);
    vector_bool m1030;
    asc_ge(m1030, iter1004, v993, mask974);
    vector_uint16_t v1031;
    asc_select(v1031, v997, v977, m1030);
    vector_uint16_t v1032;
    asc_min(v1032, v1029, v1031, mask974);
    vector_uint16_t v1033;
    asc_reduce_min(v1033, v1032, mask974);
    vector_uint16_t v1034;
    asc_duplicate(v1034, v1033, mask974);
    vector_uint16_t v1035;
    asc_shiftleft_scalar(v1035, v1002, 8, mask974);
    vector_uint16_t v1036;
    asc_add(v1036, v1035, v1034, mask974);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1037 = 0; i1037 < arg973; i1037 = (int32_t)((uint32_t)i1037 + (uint32_t)1)) {
        int32_t t1038 = (int32_t)((uint32_t)i1037 * (uint32_t)128);
        int16_t t1039 = (int16_t)t1038;
        vector_uint16_t v1040;
        asc_arange(*(vector_int16_t*)&v1040, static_cast<int16_t>(t1039));
        int32_t t1041 = t1038;
        vector_uint16_t v1042;
        asc_loadalign(v1042, buf969 + t1041);
        vector_bool m1043;
        asc_gt(m1043, v1042, v1036, mask974);
        vector_uint16_t squeezed1044;
        ca_prim::ca_squeeze_store(buf972 + 0, squeezed1044, _sua_buf972, v1040, m1043);
    }
    for (int32_t i1045 = 0; i1045 < arg973; i1045 = (int32_t)((uint32_t)i1045 + (uint32_t)1)) {
        int32_t t1046 = (int32_t)((uint32_t)i1045 * (uint32_t)128);
        int16_t t1047 = (int16_t)t1046;
        vector_uint16_t v1048;
        asc_arange(*(vector_int16_t*)&v1048, static_cast<int16_t>(t1047));
        int32_t t1049 = t1046;
        vector_uint16_t v1050;
        asc_loadalign(v1050, buf969 + t1049);
        vector_bool m1051;
        asc_eq(m1051, v1050, v1036, mask974);
        vector_uint16_t squeezed1052;
        ca_prim::ca_squeeze_store(buf972 + 0, squeezed1052, _sua_buf972, v1048, m1051);
    }
    for (int32_t i1053 = 0; i1053 < 1; i1053 = (int32_t)((uint32_t)i1053 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf972 + 0, _sua_buf972);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf16(__ubuf__ uint16_t* buf1054, int32_t arg1055, __ubuf__ uint16_t* buf1056, __ubuf__ uint16_t* buf1057)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1057;
    vector_bool mask1058 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1059;
    asc_duplicate_scalar(v1059, 0, mask1058);
    vector_uint16_t v1060;
    asc_duplicate_scalar(v1060, 1, mask1058);
    for (int32_t i1061 = 0; i1061 < arg1055; i1061 = (int32_t)((uint32_t)i1061 + (uint32_t)1)) {
        int32_t t1062 = (int32_t)((uint32_t)i1061 * (uint32_t)128);
        int32_t t1063 = t1062;
        asc_storealign(buf1054 + t1063, v1059, mask1058);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1064 = 0; i1064 < 1; i1064 = (int32_t)((uint32_t)i1064 + (uint32_t)1)) {
        vector_uint16_t v1065;
        asc_loadalign(v1065, buf1056 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1054 + 0), v1060, v1065, mask1058);
        vector_uint16_t v1066;
        asc_loadalign(v1066, buf1056 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1054 + 0), v1060, v1066, mask1058);
        vector_uint16_t v1067;
        asc_loadalign(v1067, buf1056 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1054 + 0), v1060, v1067, mask1058);
        vector_uint16_t v1068;
        asc_loadalign(v1068, buf1056 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1054 + 0), v1060, v1068, mask1058);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1069 = 0; i1069 < 1; i1069 = (int32_t)((uint32_t)i1069 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1070 = 0; i1070 < arg1055; i1070 = (int32_t)((uint32_t)i1070 + (uint32_t)1)) {
        int32_t t1071 = (int32_t)((uint32_t)i1070 * (uint32_t)128);
        int32_t t1072 = t1071;
        vector_uint16_t v1073;
        asc_loadalign(v1073, buf1054 + t1072);
        int16_t t1074 = (int16_t)t1071;
        vector_uint16_t v1075;
        asc_arange(*(vector_int16_t*)&v1075, static_cast<int16_t>(t1074));
        vector_bool m1076;
        asc_eq_scalar(m1076, v1073, 1, mask1058);
        vector_uint16_t squeezed1077;
        ca_prim::ca_squeeze_store(buf1057 + 0, squeezed1077, _sua_buf1057, v1075, m1076);
    }
    for (int32_t i1078 = 0; i1078 < 1; i1078 = (int32_t)((uint32_t)i1078 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1057 + 0, _sua_buf1057);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf17(__ubuf__ uint16_t* buf1079, __ubuf__ int32_t* buf1080, __ubuf__ int32_t* buf1081)
{
    vector_bool vmask;
    for (int32_t i1082 = 0; i1082 < 1; i1082 = (int32_t)((uint32_t)i1082 + (uint32_t)1)) {
        vector_bool mask1083 = asc_create_mask_b32(PAT_ALL);
        vector_uint32_t v1084;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1084, (__ubuf__ uint16_t*) (buf1079 + 0));
        vector_int32_t &r1085 = (vector_int32_t &)v1084;
        asc_storealign(buf1080 + 0, r1085, mask1083);
        vector_uint32_t v1086;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1086, (__ubuf__ uint16_t*) (buf1079 + 64));
        vector_int32_t &r1087 = (vector_int32_t &)v1086;
        asc_storealign(buf1080 + 64, r1087, mask1083);
        vector_uint32_t v1088;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1088, (__ubuf__ uint16_t*) (buf1079 + 128));
        vector_int32_t &r1089 = (vector_int32_t &)v1088;
        asc_storealign(buf1080 + 128, r1089, mask1083);
        vector_uint32_t v1090;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1090, (__ubuf__ uint16_t*) (buf1079 + 192));
        vector_int32_t &r1091 = (vector_int32_t &)v1090;
        asc_storealign(buf1080 + 192, r1091, mask1083);
        vector_uint32_t v1092;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1092, (__ubuf__ uint16_t*) (buf1079 + 256));
        vector_int32_t &r1093 = (vector_int32_t &)v1092;
        asc_storealign(buf1080 + 256, r1093, mask1083);
        vector_uint32_t v1094;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1094, (__ubuf__ uint16_t*) (buf1079 + 320));
        vector_int32_t &r1095 = (vector_int32_t &)v1094;
        asc_storealign(buf1080 + 320, r1095, mask1083);
        vector_uint32_t v1096;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1096, (__ubuf__ uint16_t*) (buf1079 + 384));
        vector_int32_t &r1097 = (vector_int32_t &)v1096;
        asc_storealign(buf1080 + 384, r1097, mask1083);
        vector_uint32_t v1098;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1098, (__ubuf__ uint16_t*) (buf1079 + 448));
        vector_int32_t &r1099 = (vector_int32_t &)v1098;
        asc_storealign(buf1080 + 448, r1099, mask1083);
        vector_int32_t v1100;
        asc_duplicate_scalar(v1100, 512, mask1083);
        asc_storealign_1st(buf1081 + 0, v1100);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf18(__ubuf__ uint16_t* buf1101, __ubuf__ int32_t* buf1102)
{
    vector_bool vmask;
    for (int32_t i1103 = 0; i1103 < 1; i1103 = (int32_t)((uint32_t)i1103 + (uint32_t)1)) {
        vector_bool mask1104 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1105 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1106;
        asc_duplicate_scalar(v1106, 0, mask1104);
        vector_int32_t v1107;
        asc_duplicate_scalar(v1107, -1, mask1105);
        asc_storealign(buf1101 + 0, v1106, mask1104);
        asc_storealign(buf1101 + 128, v1106, mask1104);
        asc_storealign(buf1101 + 256, v1106, mask1104);
        asc_storealign(buf1101 + 384, v1106, mask1104);
        asc_storealign(buf1102 + 0, v1107, mask1105);
        asc_storealign(buf1102 + 64, v1107, mask1105);
        asc_storealign(buf1102 + 128, v1107, mask1105);
        asc_storealign(buf1102 + 192, v1107, mask1105);
        asc_storealign(buf1102 + 256, v1107, mask1105);
        asc_storealign(buf1102 + 320, v1107, mask1105);
        asc_storealign(buf1102 + 384, v1107, mask1105);
        asc_storealign(buf1102 + 448, v1107, mask1105);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf19(int16_t arg1108, __ubuf__ uint16_t* buf1109, __ubuf__ uint16_t* buf1110, int32_t arg1111, __ubuf__ int32_t* buf1112)
{
    vector_bool vmask;
    for (int32_t i1113 = 0; i1113 < 1; i1113 = (int32_t)((uint32_t)i1113 + (uint32_t)1)) {
        vector_bool mask1114 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1115 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1116;
        asc_duplicate_scalar(v1116, 0, mask1114);
        vector_int32_t v1117;
        asc_duplicate_scalar(v1117, -1, mask1115);
        vector_uint16_t v1118;
        asc_arange(*(vector_int16_t*)&v1118, static_cast<int16_t>(0));
        vector_bool m1119;
        asc_lt_scalar(m1119, v1118, arg1108, mask1114);
        vector_uint16_t v1120;
        asc_loadalign(v1120, buf1109 + 0);
        vector_uint16_t v1121;
        asc_select(v1121, v1120, v1116, m1119);
        asc_storealign(buf1110 + 0, v1121, mask1114);
        vector_uint16_t v1122;
        asc_arange(*(vector_int16_t*)&v1122, static_cast<int16_t>(128));
        vector_bool m1123;
        asc_lt_scalar(m1123, v1122, arg1108, mask1114);
        vector_uint16_t v1124;
        asc_loadalign(v1124, buf1109 + 128);
        vector_uint16_t v1125;
        asc_select(v1125, v1124, v1116, m1123);
        asc_storealign(buf1110 + 128, v1125, mask1114);
        vector_uint16_t v1126;
        asc_arange(*(vector_int16_t*)&v1126, static_cast<int16_t>(256));
        vector_bool m1127;
        asc_lt_scalar(m1127, v1126, arg1108, mask1114);
        vector_uint16_t v1128;
        asc_loadalign(v1128, buf1109 + 256);
        vector_uint16_t v1129;
        asc_select(v1129, v1128, v1116, m1127);
        asc_storealign(buf1110 + 256, v1129, mask1114);
        vector_uint16_t v1130;
        asc_arange(*(vector_int16_t*)&v1130, static_cast<int16_t>(384));
        vector_bool m1131;
        asc_lt_scalar(m1131, v1130, arg1108, mask1114);
        vector_uint16_t v1132;
        asc_loadalign(v1132, buf1109 + 384);
        vector_uint16_t v1133;
        asc_select(v1133, v1132, v1116, m1131);
        asc_storealign(buf1110 + 384, v1133, mask1114);
        vector_int32_t v1134;
        asc_arange(v1134, 0);
        vector_bool m1135;
        asc_lt_scalar(m1135, v1134, arg1111, mask1115);
        vector_int32_t v1136;
        asc_select(v1136, v1134, v1117, m1135);
        asc_storealign(buf1112 + 0, v1136, mask1115);
        vector_int32_t v1137;
        asc_arange(v1137, 64);
        vector_bool m1138;
        asc_lt_scalar(m1138, v1137, arg1111, mask1115);
        vector_int32_t v1139;
        asc_select(v1139, v1137, v1117, m1138);
        asc_storealign(buf1112 + 64, v1139, mask1115);
        vector_int32_t v1140;
        asc_arange(v1140, 128);
        vector_bool m1141;
        asc_lt_scalar(m1141, v1140, arg1111, mask1115);
        vector_int32_t v1142;
        asc_select(v1142, v1140, v1117, m1141);
        asc_storealign(buf1112 + 128, v1142, mask1115);
        vector_int32_t v1143;
        asc_arange(v1143, 192);
        vector_bool m1144;
        asc_lt_scalar(m1144, v1143, arg1111, mask1115);
        vector_int32_t v1145;
        asc_select(v1145, v1143, v1117, m1144);
        asc_storealign(buf1112 + 192, v1145, mask1115);
        vector_int32_t v1146;
        asc_arange(v1146, 256);
        vector_bool m1147;
        asc_lt_scalar(m1147, v1146, arg1111, mask1115);
        vector_int32_t v1148;
        asc_select(v1148, v1146, v1117, m1147);
        asc_storealign(buf1112 + 256, v1148, mask1115);
        vector_int32_t v1149;
        asc_arange(v1149, 320);
        vector_bool m1150;
        asc_lt_scalar(m1150, v1149, arg1111, mask1115);
        vector_int32_t v1151;
        asc_select(v1151, v1149, v1117, m1150);
        asc_storealign(buf1112 + 320, v1151, mask1115);
        vector_int32_t v1152;
        asc_arange(v1152, 384);
        vector_bool m1153;
        asc_lt_scalar(m1153, v1152, arg1111, mask1115);
        vector_int32_t v1154;
        asc_select(v1154, v1152, v1117, m1153);
        asc_storealign(buf1112 + 384, v1154, mask1115);
        vector_int32_t v1155;
        asc_arange(v1155, 448);
        vector_bool m1156;
        asc_lt_scalar(m1156, v1155, arg1111, mask1115);
        vector_int32_t v1157;
        asc_select(v1157, v1155, v1117, m1156);
        asc_storealign(buf1112 + 448, v1157, mask1115);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf20(__ubuf__ uint16_t* buf1158, int32_t arg1159)
{
    vector_bool vmask;
    for (int32_t i1160 = 0; i1160 < 1; i1160 = (int32_t)((uint32_t)i1160 + (uint32_t)1)) {
        vector_bool mask1161 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t v1162;
        asc_duplicate_scalar(v1162, 0, mask1161);
        asc_storealign(buf1158 + arg1159, v1162, mask1161);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf21(__ubuf__ uint16_t* buf1163, int32_t arg1164, int16_t arg1165, __ubuf__ uint16_t* buf1166, int32_t arg1167)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1166;
    vector_bool mask1168 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1169 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1170;
    asc_duplicate_scalar(v1170, 0, mask1168);
    vector_uint16_t v1171;
    asc_duplicate_scalar(v1171, -1, mask1168);
    vector_uint16_t iter1172 = v1170;
    vector_uint16_t iter1173 = v1170;
    for (int32_t i1174 = 0; i1174 < arg1164; i1174 = (int32_t)((uint32_t)i1174 + (uint32_t)1)) {
        int32_t t1175 = (int32_t)((uint32_t)i1174 * (uint32_t)256);
        int32_t t1176 = t1175;
        vector_uint16_t v1177;
        asc_loadalign(v1177, buf1163 + t1176);
        int32_t t1178 = (int32_t)((uint32_t)t1175 + (uint32_t)128);
        int32_t t1179 = t1178;
        vector_uint16_t v1180;
        asc_loadalign(v1180, buf1163 + t1179);
        vector_uint8_t &r1181 = (vector_uint8_t &)v1177;
        vector_uint8_t &r1182 = (vector_uint8_t &)v1180;
        vector_uint8_t v1183;
        vector_uint8_t v1184;
        asc_deintlv(v1183, v1184, r1181, r1182);
        vector_uint16_t v1185 = iter1172;
        asc_cumulative_histogram_bin0(v1185, v1184, mask1169);
        vector_uint16_t v1186 = iter1173;
        asc_cumulative_histogram_bin1(v1186, v1184, mask1169);
        iter1172 = v1185;
        iter1173 = v1186;
    }
    vector_uint16_t v1187;
    asc_duplicate_scalar(v1187, arg1165, mask1168);
    vector_uint16_t v1188;
    asc_arange(*(vector_int16_t*)&v1188, static_cast<int16_t>(0));
    vector_bool m1189;
    asc_ge(m1189, iter1172, v1187, mask1168);
    vector_uint16_t v1190;
    asc_select(v1190, v1188, v1171, m1189);
    vector_uint16_t v1191;
    asc_arange(*(vector_int16_t*)&v1191, static_cast<int16_t>(128));
    vector_bool m1192;
    asc_ge(m1192, iter1173, v1187, mask1168);
    vector_uint16_t v1193;
    asc_select(v1193, v1191, v1171, m1192);
    vector_uint16_t v1194;
    asc_min(v1194, v1190, v1193, mask1168);
    vector_uint16_t v1195;
    asc_reduce_min(v1195, v1194, mask1168);
    vector_uint16_t v1196;
    asc_duplicate(v1196, v1195, mask1168);
    vector_uint16_t iter1197 = v1170;
    vector_uint16_t iter1198 = v1170;
    for (int32_t i1199 = 0; i1199 < arg1164; i1199 = (int32_t)((uint32_t)i1199 + (uint32_t)1)) {
        int32_t t1200 = (int32_t)((uint32_t)i1199 * (uint32_t)256);
        int32_t t1201 = t1200;
        vector_uint16_t v1202;
        asc_loadalign(v1202, buf1163 + t1201);
        int32_t t1203 = (int32_t)((uint32_t)t1200 + (uint32_t)128);
        int32_t t1204 = t1203;
        vector_uint16_t v1205;
        asc_loadalign(v1205, buf1163 + t1204);
        vector_uint16_t v1206;
        asc_shiftright_scalar(v1206, v1202, 8, mask1168);
        vector_uint16_t v1207;
        asc_shiftright_scalar(v1207, v1205, 8, mask1168);
        vector_bool m1208;
        asc_lt(m1208, v1206, v1196, mask1168);
        vector_uint16_t v1209;
        asc_select(v1209, v1170, v1202, m1208);
        vector_bool m1210;
        asc_lt(m1210, v1207, v1196, mask1168);
        vector_uint16_t v1211;
        asc_select(v1211, v1170, v1205, m1210);
        vector_bool m1212;
        asc_gt(m1212, v1206, v1196, mask1168);
        vector_uint16_t v1213;
        asc_select(v1213, v1171, v1209, m1212);
        vector_bool m1214;
        asc_gt(m1214, v1207, v1196, mask1168);
        vector_uint16_t v1215;
        asc_select(v1215, v1171, v1211, m1214);
        vector_uint8_t &r1216 = (vector_uint8_t &)v1213;
        vector_uint8_t &r1217 = (vector_uint8_t &)v1215;
        vector_uint8_t v1218;
        vector_uint8_t v1219;
        asc_deintlv(v1218, v1219, r1216, r1217);
        vector_uint16_t v1220 = iter1197;
        asc_cumulative_histogram_bin0(v1220, v1218, mask1169);
        vector_uint16_t v1221 = iter1198;
        asc_cumulative_histogram_bin1(v1221, v1218, mask1169);
        iter1197 = v1220;
        iter1198 = v1221;
    }
    vector_bool m1222;
    asc_ge(m1222, iter1197, v1187, mask1168);
    vector_uint16_t v1223;
    asc_select(v1223, v1188, v1171, m1222);
    vector_bool m1224;
    asc_ge(m1224, iter1198, v1187, mask1168);
    vector_uint16_t v1225;
    asc_select(v1225, v1191, v1171, m1224);
    vector_uint16_t v1226;
    asc_min(v1226, v1223, v1225, mask1168);
    vector_uint16_t v1227;
    asc_reduce_min(v1227, v1226, mask1168);
    vector_uint16_t v1228;
    asc_duplicate(v1228, v1227, mask1168);
    vector_uint16_t v1229;
    asc_shiftleft_scalar(v1229, v1196, 8, mask1168);
    vector_uint16_t v1230;
    asc_add(v1230, v1229, v1228, mask1168);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1231 = 0; i1231 < arg1167; i1231 = (int32_t)((uint32_t)i1231 + (uint32_t)1)) {
        int32_t t1232 = (int32_t)((uint32_t)i1231 * (uint32_t)128);
        int16_t t1233 = (int16_t)t1232;
        vector_uint16_t v1234;
        asc_arange(*(vector_int16_t*)&v1234, static_cast<int16_t>(t1233));
        int32_t t1235 = t1232;
        vector_uint16_t v1236;
        asc_loadalign(v1236, buf1163 + t1235);
        vector_bool m1237;
        asc_gt(m1237, v1236, v1230, mask1168);
        vector_uint16_t squeezed1238;
        ca_prim::ca_squeeze_store(buf1166 + 0, squeezed1238, _sua_buf1166, v1234, m1237);
    }
    for (int32_t i1239 = 0; i1239 < arg1167; i1239 = (int32_t)((uint32_t)i1239 + (uint32_t)1)) {
        int32_t t1240 = (int32_t)((uint32_t)i1239 * (uint32_t)128);
        int16_t t1241 = (int16_t)t1240;
        vector_uint16_t v1242;
        asc_arange(*(vector_int16_t*)&v1242, static_cast<int16_t>(t1241));
        int32_t t1243 = t1240;
        vector_uint16_t v1244;
        asc_loadalign(v1244, buf1163 + t1243);
        vector_bool m1245;
        asc_eq(m1245, v1244, v1230, mask1168);
        vector_uint16_t squeezed1246;
        ca_prim::ca_squeeze_store(buf1166 + 0, squeezed1246, _sua_buf1166, v1242, m1245);
    }
    for (int32_t i1247 = 0; i1247 < 1; i1247 = (int32_t)((uint32_t)i1247 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1166 + 0, _sua_buf1166);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf22(__ubuf__ uint16_t* buf1248, int32_t arg1249, __ubuf__ uint16_t* buf1250, __ubuf__ uint16_t* buf1251)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1251;
    vector_bool mask1252 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1253;
    asc_duplicate_scalar(v1253, 0, mask1252);
    vector_uint16_t v1254;
    asc_duplicate_scalar(v1254, 1, mask1252);
    for (int32_t i1255 = 0; i1255 < arg1249; i1255 = (int32_t)((uint32_t)i1255 + (uint32_t)1)) {
        int32_t t1256 = (int32_t)((uint32_t)i1255 * (uint32_t)128);
        int32_t t1257 = t1256;
        asc_storealign(buf1248 + t1257, v1253, mask1252);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1258 = 0; i1258 < 1; i1258 = (int32_t)((uint32_t)i1258 + (uint32_t)1)) {
        vector_uint16_t v1259;
        asc_loadalign(v1259, buf1250 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1248 + 0), v1254, v1259, mask1252);
        vector_uint16_t v1260;
        asc_loadalign(v1260, buf1250 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1248 + 0), v1254, v1260, mask1252);
        vector_uint16_t v1261;
        asc_loadalign(v1261, buf1250 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1248 + 0), v1254, v1261, mask1252);
        vector_uint16_t v1262;
        asc_loadalign(v1262, buf1250 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1248 + 0), v1254, v1262, mask1252);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1263 = 0; i1263 < 1; i1263 = (int32_t)((uint32_t)i1263 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1264 = 0; i1264 < arg1249; i1264 = (int32_t)((uint32_t)i1264 + (uint32_t)1)) {
        int32_t t1265 = (int32_t)((uint32_t)i1264 * (uint32_t)128);
        int32_t t1266 = t1265;
        vector_uint16_t v1267;
        asc_loadalign(v1267, buf1248 + t1266);
        int16_t t1268 = (int16_t)t1265;
        vector_uint16_t v1269;
        asc_arange(*(vector_int16_t*)&v1269, static_cast<int16_t>(t1268));
        vector_bool m1270;
        asc_eq_scalar(m1270, v1267, 1, mask1252);
        vector_uint16_t squeezed1271;
        ca_prim::ca_squeeze_store(buf1251 + 0, squeezed1271, _sua_buf1251, v1269, m1270);
    }
    for (int32_t i1272 = 0; i1272 < 1; i1272 = (int32_t)((uint32_t)i1272 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1251 + 0, _sua_buf1251);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(512) inline void dsv41_w9_ca_2_v1_kernel_vf23(__ubuf__ uint16_t* buf1273, __ubuf__ uint16_t* buf1274, __ubuf__ uint16_t* buf1275, __ubuf__ int32_t* buf1276)
{
    uint32_t tid1277 = threadIdx.x;
    int64_t t1278 = tid1277;
    uint16_t ld1279 = buf1273[t1278];
    int16_t bitcast1280 = static_cast<int16_t>(ld1279);
    int32_t t1281 = (int32_t)(uint16_t)bitcast1280;
    int64_t t1282 = (int64_t)(uint16_t)bitcast1280;
    int64_t t1283 = t1282;
    uint16_t ld1284 = buf1274[t1283];
    int16_t bitcast1285 = static_cast<int16_t>(ld1284);
    uint16_t bitcast1286 = static_cast<uint16_t>(bitcast1285);
    buf1275[t1278] = bitcast1286;
    buf1276[t1278] = t1281;
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf24(__ubuf__ uint16_t* buf1287, __ubuf__ uint16_t* buf1288)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1288;
    vector_bool mask1289 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1290 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1291;
    asc_duplicate_scalar(v1291, 0, mask1289);
    vector_uint16_t v1292;
    asc_duplicate_scalar(v1292, -1, mask1289);
    vector_uint16_t iter1293 = v1291;
    vector_uint16_t iter1294 = v1291;
    for (int32_t i1295 = 0; i1295 < 64; i1295 = (int32_t)((uint32_t)i1295 + (uint32_t)1)) {
        int32_t t1296 = i1295 * 256;
        int32_t t1297 = t1296;
        vector_uint16_t v1298;
        asc_loadalign(v1298, buf1287 + t1297);
        int32_t t1299 = t1296 + 128;
        int32_t t1300 = t1299;
        vector_uint16_t v1301;
        asc_loadalign(v1301, buf1287 + t1300);
        vector_uint8_t &r1302 = (vector_uint8_t &)v1298;
        vector_uint8_t &r1303 = (vector_uint8_t &)v1301;
        vector_uint8_t v1304;
        vector_uint8_t v1305;
        asc_deintlv(v1304, v1305, r1302, r1303);
        vector_uint16_t v1306 = iter1293;
        asc_cumulative_histogram_bin0(v1306, v1305, mask1290);
        vector_uint16_t v1307 = iter1294;
        asc_cumulative_histogram_bin1(v1307, v1305, mask1290);
        iter1293 = v1306;
        iter1294 = v1307;
    }
    vector_uint16_t v1308;
    asc_duplicate_scalar(v1308, 15873, mask1289);
    vector_uint16_t v1309;
    asc_arange(*(vector_int16_t*)&v1309, static_cast<int16_t>(0));
    vector_bool m1310;
    asc_ge(m1310, iter1293, v1308, mask1289);
    vector_uint16_t v1311;
    asc_select(v1311, v1309, v1292, m1310);
    vector_uint16_t v1312;
    asc_arange(*(vector_int16_t*)&v1312, static_cast<int16_t>(128));
    vector_bool m1313;
    asc_ge(m1313, iter1294, v1308, mask1289);
    vector_uint16_t v1314;
    asc_select(v1314, v1312, v1292, m1313);
    vector_uint16_t v1315;
    asc_min(v1315, v1311, v1314, mask1289);
    vector_uint16_t v1316;
    asc_reduce_min(v1316, v1315, mask1289);
    vector_uint16_t v1317;
    asc_duplicate(v1317, v1316, mask1289);
    vector_uint16_t iter1318 = v1291;
    vector_uint16_t iter1319 = v1291;
    for (int32_t i1320 = 0; i1320 < 64; i1320 = (int32_t)((uint32_t)i1320 + (uint32_t)1)) {
        int32_t t1321 = i1320 * 256;
        int32_t t1322 = t1321;
        vector_uint16_t v1323;
        asc_loadalign(v1323, buf1287 + t1322);
        int32_t t1324 = t1321 + 128;
        int32_t t1325 = t1324;
        vector_uint16_t v1326;
        asc_loadalign(v1326, buf1287 + t1325);
        vector_uint16_t v1327;
        asc_shiftright_scalar(v1327, v1323, 8, mask1289);
        vector_uint16_t v1328;
        asc_shiftright_scalar(v1328, v1326, 8, mask1289);
        vector_bool m1329;
        asc_lt(m1329, v1327, v1317, mask1289);
        vector_uint16_t v1330;
        asc_select(v1330, v1291, v1323, m1329);
        vector_bool m1331;
        asc_lt(m1331, v1328, v1317, mask1289);
        vector_uint16_t v1332;
        asc_select(v1332, v1291, v1326, m1331);
        vector_bool m1333;
        asc_gt(m1333, v1327, v1317, mask1289);
        vector_uint16_t v1334;
        asc_select(v1334, v1292, v1330, m1333);
        vector_bool m1335;
        asc_gt(m1335, v1328, v1317, mask1289);
        vector_uint16_t v1336;
        asc_select(v1336, v1292, v1332, m1335);
        vector_uint8_t &r1337 = (vector_uint8_t &)v1334;
        vector_uint8_t &r1338 = (vector_uint8_t &)v1336;
        vector_uint8_t v1339;
        vector_uint8_t v1340;
        asc_deintlv(v1339, v1340, r1337, r1338);
        vector_uint16_t v1341 = iter1318;
        asc_cumulative_histogram_bin0(v1341, v1339, mask1290);
        vector_uint16_t v1342 = iter1319;
        asc_cumulative_histogram_bin1(v1342, v1339, mask1290);
        iter1318 = v1341;
        iter1319 = v1342;
    }
    vector_bool m1343;
    asc_ge(m1343, iter1318, v1308, mask1289);
    vector_uint16_t v1344;
    asc_select(v1344, v1309, v1292, m1343);
    vector_bool m1345;
    asc_ge(m1345, iter1319, v1308, mask1289);
    vector_uint16_t v1346;
    asc_select(v1346, v1312, v1292, m1345);
    vector_uint16_t v1347;
    asc_min(v1347, v1344, v1346, mask1289);
    vector_uint16_t v1348;
    asc_reduce_min(v1348, v1347, mask1289);
    vector_uint16_t v1349;
    asc_duplicate(v1349, v1348, mask1289);
    vector_uint16_t v1350;
    asc_shiftleft_scalar(v1350, v1317, 8, mask1289);
    vector_uint16_t v1351;
    asc_add(v1351, v1350, v1349, mask1289);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1352 = 0; i1352 < 128; i1352 = (int32_t)((uint32_t)i1352 + (uint32_t)1)) {
        int32_t t1353 = i1352 * 128;
        int16_t t1354 = (int16_t)t1353;
        vector_uint16_t v1355;
        asc_arange(*(vector_int16_t*)&v1355, static_cast<int16_t>(t1354));
        int32_t t1356 = t1353;
        vector_uint16_t v1357;
        asc_loadalign(v1357, buf1287 + t1356);
        vector_bool m1358;
        asc_gt(m1358, v1357, v1351, mask1289);
        vector_uint16_t squeezed1359;
        ca_prim::ca_squeeze_store(buf1288 + 0, squeezed1359, _sua_buf1288, v1355, m1358);
    }
    for (int32_t i1360 = 0; i1360 < 128; i1360 = (int32_t)((uint32_t)i1360 + (uint32_t)1)) {
        int32_t t1361 = i1360 * 128;
        int16_t t1362 = (int16_t)t1361;
        vector_uint16_t v1363;
        asc_arange(*(vector_int16_t*)&v1363, static_cast<int16_t>(t1362));
        int32_t t1364 = t1361;
        vector_uint16_t v1365;
        asc_loadalign(v1365, buf1287 + t1364);
        vector_bool m1366;
        asc_eq(m1366, v1365, v1351, mask1289);
        vector_uint16_t squeezed1367;
        ca_prim::ca_squeeze_store(buf1288 + 0, squeezed1367, _sua_buf1288, v1363, m1366);
    }
    for (int32_t i1368 = 0; i1368 < 1; i1368 = (int32_t)((uint32_t)i1368 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1288 + 0, _sua_buf1288);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf25(__ubuf__ uint16_t* buf1369, __ubuf__ uint16_t* buf1370, __ubuf__ uint16_t* buf1371)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1371;
    vector_bool mask1372 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1373;
    asc_duplicate_scalar(v1373, 0, mask1372);
    vector_uint16_t v1374;
    asc_duplicate_scalar(v1374, 1, mask1372);
    for (int32_t i1375 = 0; i1375 < 128; i1375 = (int32_t)((uint32_t)i1375 + (uint32_t)1)) {
        int32_t t1376 = i1375 * 128;
        int32_t t1377 = t1376;
        asc_storealign(buf1369 + t1377, v1373, mask1372);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1378 = 0; i1378 < 1; i1378 = (int32_t)((uint32_t)i1378 + (uint32_t)1)) {
        vector_uint16_t v1379;
        asc_loadalign(v1379, buf1370 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1369 + 0), v1374, v1379, mask1372);
        vector_uint16_t v1380;
        asc_loadalign(v1380, buf1370 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1369 + 0), v1374, v1380, mask1372);
        vector_uint16_t v1381;
        asc_loadalign(v1381, buf1370 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1369 + 0), v1374, v1381, mask1372);
        vector_uint16_t v1382;
        asc_loadalign(v1382, buf1370 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1369 + 0), v1374, v1382, mask1372);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1383 = 0; i1383 < 1; i1383 = (int32_t)((uint32_t)i1383 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1384 = 0; i1384 < 128; i1384 = (int32_t)((uint32_t)i1384 + (uint32_t)1)) {
        int32_t t1385 = i1384 * 128;
        int32_t t1386 = t1385;
        vector_uint16_t v1387;
        asc_loadalign(v1387, buf1369 + t1386);
        int16_t t1388 = (int16_t)t1385;
        vector_uint16_t v1389;
        asc_arange(*(vector_int16_t*)&v1389, static_cast<int16_t>(t1388));
        vector_bool m1390;
        asc_eq_scalar(m1390, v1387, 1, mask1372);
        vector_uint16_t squeezed1391;
        ca_prim::ca_squeeze_store(buf1371 + 0, squeezed1391, _sua_buf1371, v1389, m1390);
    }
    for (int32_t i1392 = 0; i1392 < 1; i1392 = (int32_t)((uint32_t)i1392 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1371 + 0, _sua_buf1371);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf26(__ubuf__ uint16_t* buf1393, __ubuf__ uint16_t* buf1394, __ubuf__ uint16_t* buf1395, __ubuf__ int32_t* buf1396)
{
    vector_bool vmask;
    for (int32_t i1397 = 0; i1397 < 1; i1397 = (int32_t)((uint32_t)i1397 + (uint32_t)1)) {
        vector_bool mask1398 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1399 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1400;
        asc_loadalign(v1400, buf1393 + 0);
        vector_uint16_t v1401;
        asc_gather(v1401, (__ubuf__ uint16_t*)(buf1394 + 0), v1400, mask1398);
        asc_storealign(buf1395 + 0, v1401, mask1398);
        vector_uint16_t v1402;
        asc_loadalign(v1402, buf1393 + 128);
        vector_uint16_t v1403;
        asc_gather(v1403, (__ubuf__ uint16_t*)(buf1394 + 0), v1402, mask1398);
        asc_storealign(buf1395 + 128, v1403, mask1398);
        vector_uint16_t v1404;
        asc_loadalign(v1404, buf1393 + 256);
        vector_uint16_t v1405;
        asc_gather(v1405, (__ubuf__ uint16_t*)(buf1394 + 0), v1404, mask1398);
        asc_storealign(buf1395 + 256, v1405, mask1398);
        vector_uint16_t v1406;
        asc_loadalign(v1406, buf1393 + 384);
        vector_uint16_t v1407;
        asc_gather(v1407, (__ubuf__ uint16_t*)(buf1394 + 0), v1406, mask1398);
        asc_storealign(buf1395 + 384, v1407, mask1398);
        vector_uint32_t v1408;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1408, (__ubuf__ uint16_t*) (buf1393 + 0));
        vector_int32_t &r1409 = (vector_int32_t &)v1408;
        asc_storealign(buf1396 + 0, r1409, mask1399);
        vector_uint32_t v1410;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1410, (__ubuf__ uint16_t*) (buf1393 + 64));
        vector_int32_t &r1411 = (vector_int32_t &)v1410;
        asc_storealign(buf1396 + 64, r1411, mask1399);
        vector_uint32_t v1412;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1412, (__ubuf__ uint16_t*) (buf1393 + 128));
        vector_int32_t &r1413 = (vector_int32_t &)v1412;
        asc_storealign(buf1396 + 128, r1413, mask1399);
        vector_uint32_t v1414;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1414, (__ubuf__ uint16_t*) (buf1393 + 192));
        vector_int32_t &r1415 = (vector_int32_t &)v1414;
        asc_storealign(buf1396 + 192, r1415, mask1399);
        vector_uint32_t v1416;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1416, (__ubuf__ uint16_t*) (buf1393 + 256));
        vector_int32_t &r1417 = (vector_int32_t &)v1416;
        asc_storealign(buf1396 + 256, r1417, mask1399);
        vector_uint32_t v1418;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1418, (__ubuf__ uint16_t*) (buf1393 + 320));
        vector_int32_t &r1419 = (vector_int32_t &)v1418;
        asc_storealign(buf1396 + 320, r1419, mask1399);
        vector_uint32_t v1420;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1420, (__ubuf__ uint16_t*) (buf1393 + 384));
        vector_int32_t &r1421 = (vector_int32_t &)v1420;
        asc_storealign(buf1396 + 384, r1421, mask1399);
        vector_uint32_t v1422;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1422, (__ubuf__ uint16_t*) (buf1393 + 448));
        vector_int32_t &r1423 = (vector_int32_t &)v1422;
        asc_storealign(buf1396 + 448, r1423, mask1399);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf27(__ubuf__ uint16_t* buf1424, int32_t arg1425)
{
    vector_bool vmask;
    for (int32_t i1426 = 0; i1426 < 1; i1426 = (int32_t)((uint32_t)i1426 + (uint32_t)1)) {
        vector_bool mask1427 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t v1428;
        asc_duplicate_scalar(v1428, 0, mask1427);
        asc_storealign(buf1424 + arg1425, v1428, mask1427);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf28(__ubuf__ uint16_t* buf1429, __ubuf__ uint16_t* buf1430, __ubuf__ uint16_t* buf1431, int16_t arg1432, __ubuf__ int32_t* buf1433, __ubuf__ int32_t* buf1434, int32_t arg1435, int32_t arg1436)
{
    vector_bool vmask;
    for (int32_t i1437 = 0; i1437 < 1; i1437 = (int32_t)((uint32_t)i1437 + (uint32_t)1)) {
        vector_bool mask1438 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1439 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1440;
        asc_duplicate_scalar(v1440, 0, mask1438);
        vector_int32_t v1441;
        asc_duplicate_scalar(v1441, -1, mask1439);
        vector_uint16_t v1442;
        asc_loadalign(v1442, buf1429 + 0);
        asc_storealign(buf1430 + 0, v1442, mask1438);
        vector_uint16_t v1443;
        asc_arange(*(vector_int16_t*)&v1443, static_cast<int16_t>(0));
        vector_uint16_t v1444;
        asc_loadalign(v1444, buf1431 + 0);
        vector_bool m1445;
        asc_lt_scalar(m1445, v1443, arg1432, mask1438);
        vector_uint16_t v1446;
        asc_select(v1446, v1444, v1440, m1445);
        asc_storealign(buf1430 + 512, v1446, mask1438);
        vector_uint16_t v1447;
        asc_loadalign(v1447, buf1429 + 128);
        asc_storealign(buf1430 + 128, v1447, mask1438);
        vector_uint16_t v1448;
        asc_arange(*(vector_int16_t*)&v1448, static_cast<int16_t>(128));
        vector_uint16_t v1449;
        asc_loadalign(v1449, buf1431 + 128);
        vector_bool m1450;
        asc_lt_scalar(m1450, v1448, arg1432, mask1438);
        vector_uint16_t v1451;
        asc_select(v1451, v1449, v1440, m1450);
        asc_storealign(buf1430 + 640, v1451, mask1438);
        vector_uint16_t v1452;
        asc_loadalign(v1452, buf1429 + 256);
        asc_storealign(buf1430 + 256, v1452, mask1438);
        vector_uint16_t v1453;
        asc_arange(*(vector_int16_t*)&v1453, static_cast<int16_t>(256));
        vector_uint16_t v1454;
        asc_loadalign(v1454, buf1431 + 256);
        vector_bool m1455;
        asc_lt_scalar(m1455, v1453, arg1432, mask1438);
        vector_uint16_t v1456;
        asc_select(v1456, v1454, v1440, m1455);
        asc_storealign(buf1430 + 768, v1456, mask1438);
        vector_uint16_t v1457;
        asc_loadalign(v1457, buf1429 + 384);
        asc_storealign(buf1430 + 384, v1457, mask1438);
        vector_uint16_t v1458;
        asc_arange(*(vector_int16_t*)&v1458, static_cast<int16_t>(384));
        vector_uint16_t v1459;
        asc_loadalign(v1459, buf1431 + 384);
        vector_bool m1460;
        asc_lt_scalar(m1460, v1458, arg1432, mask1438);
        vector_uint16_t v1461;
        asc_select(v1461, v1459, v1440, m1460);
        asc_storealign(buf1430 + 896, v1461, mask1438);
        vector_int32_t v1462;
        asc_loadalign(v1462, buf1433 + 0);
        asc_storealign(buf1434 + 0, v1462, mask1439);
        vector_int32_t v1463;
        asc_arange(v1463, 0);
        vector_int32_t v1464;
        asc_add_scalar(v1464, v1463, arg1435, mask1439);
        vector_bool m1465;
        asc_lt_scalar(m1465, v1463, arg1436, mask1439);
        vector_int32_t v1466;
        asc_select(v1466, v1464, v1441, m1465);
        asc_storealign(buf1434 + 512, v1466, mask1439);
        vector_int32_t v1467;
        asc_loadalign(v1467, buf1433 + 64);
        asc_storealign(buf1434 + 64, v1467, mask1439);
        vector_int32_t v1468;
        asc_arange(v1468, 64);
        vector_int32_t v1469;
        asc_add_scalar(v1469, v1468, arg1435, mask1439);
        vector_bool m1470;
        asc_lt_scalar(m1470, v1468, arg1436, mask1439);
        vector_int32_t v1471;
        asc_select(v1471, v1469, v1441, m1470);
        asc_storealign(buf1434 + 576, v1471, mask1439);
        vector_int32_t v1472;
        asc_loadalign(v1472, buf1433 + 128);
        asc_storealign(buf1434 + 128, v1472, mask1439);
        vector_int32_t v1473;
        asc_arange(v1473, 128);
        vector_int32_t v1474;
        asc_add_scalar(v1474, v1473, arg1435, mask1439);
        vector_bool m1475;
        asc_lt_scalar(m1475, v1473, arg1436, mask1439);
        vector_int32_t v1476;
        asc_select(v1476, v1474, v1441, m1475);
        asc_storealign(buf1434 + 640, v1476, mask1439);
        vector_int32_t v1477;
        asc_loadalign(v1477, buf1433 + 192);
        asc_storealign(buf1434 + 192, v1477, mask1439);
        vector_int32_t v1478;
        asc_arange(v1478, 192);
        vector_int32_t v1479;
        asc_add_scalar(v1479, v1478, arg1435, mask1439);
        vector_bool m1480;
        asc_lt_scalar(m1480, v1478, arg1436, mask1439);
        vector_int32_t v1481;
        asc_select(v1481, v1479, v1441, m1480);
        asc_storealign(buf1434 + 704, v1481, mask1439);
        vector_int32_t v1482;
        asc_loadalign(v1482, buf1433 + 256);
        asc_storealign(buf1434 + 256, v1482, mask1439);
        vector_int32_t v1483;
        asc_arange(v1483, 256);
        vector_int32_t v1484;
        asc_add_scalar(v1484, v1483, arg1435, mask1439);
        vector_bool m1485;
        asc_lt_scalar(m1485, v1483, arg1436, mask1439);
        vector_int32_t v1486;
        asc_select(v1486, v1484, v1441, m1485);
        asc_storealign(buf1434 + 768, v1486, mask1439);
        vector_int32_t v1487;
        asc_loadalign(v1487, buf1433 + 320);
        asc_storealign(buf1434 + 320, v1487, mask1439);
        vector_int32_t v1488;
        asc_arange(v1488, 320);
        vector_int32_t v1489;
        asc_add_scalar(v1489, v1488, arg1435, mask1439);
        vector_bool m1490;
        asc_lt_scalar(m1490, v1488, arg1436, mask1439);
        vector_int32_t v1491;
        asc_select(v1491, v1489, v1441, m1490);
        asc_storealign(buf1434 + 832, v1491, mask1439);
        vector_int32_t v1492;
        asc_loadalign(v1492, buf1433 + 384);
        asc_storealign(buf1434 + 384, v1492, mask1439);
        vector_int32_t v1493;
        asc_arange(v1493, 384);
        vector_int32_t v1494;
        asc_add_scalar(v1494, v1493, arg1435, mask1439);
        vector_bool m1495;
        asc_lt_scalar(m1495, v1493, arg1436, mask1439);
        vector_int32_t v1496;
        asc_select(v1496, v1494, v1441, m1495);
        asc_storealign(buf1434 + 896, v1496, mask1439);
        vector_int32_t v1497;
        asc_loadalign(v1497, buf1433 + 448);
        asc_storealign(buf1434 + 448, v1497, mask1439);
        vector_int32_t v1498;
        asc_arange(v1498, 448);
        vector_int32_t v1499;
        asc_add_scalar(v1499, v1498, arg1435, mask1439);
        vector_bool m1500;
        asc_lt_scalar(m1500, v1498, arg1436, mask1439);
        vector_int32_t v1501;
        asc_select(v1501, v1499, v1441, m1500);
        asc_storealign(buf1434 + 960, v1501, mask1439);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf29(__ubuf__ uint16_t* buf1502, int32_t arg1503, int16_t arg1504, __ubuf__ uint16_t* buf1505, int32_t arg1506)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1505;
    vector_bool mask1507 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1508 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1509;
    asc_duplicate_scalar(v1509, 0, mask1507);
    vector_uint16_t v1510;
    asc_duplicate_scalar(v1510, -1, mask1507);
    vector_uint16_t iter1511 = v1509;
    vector_uint16_t iter1512 = v1509;
    for (int32_t i1513 = 0; i1513 < arg1503; i1513 = (int32_t)((uint32_t)i1513 + (uint32_t)1)) {
        int32_t t1514 = (int32_t)((uint32_t)i1513 * (uint32_t)256);
        int32_t t1515 = t1514;
        vector_uint16_t v1516;
        asc_loadalign(v1516, buf1502 + t1515);
        int32_t t1517 = (int32_t)((uint32_t)t1514 + (uint32_t)128);
        int32_t t1518 = t1517;
        vector_uint16_t v1519;
        asc_loadalign(v1519, buf1502 + t1518);
        vector_uint8_t &r1520 = (vector_uint8_t &)v1516;
        vector_uint8_t &r1521 = (vector_uint8_t &)v1519;
        vector_uint8_t v1522;
        vector_uint8_t v1523;
        asc_deintlv(v1522, v1523, r1520, r1521);
        vector_uint16_t v1524 = iter1511;
        asc_cumulative_histogram_bin0(v1524, v1523, mask1508);
        vector_uint16_t v1525 = iter1512;
        asc_cumulative_histogram_bin1(v1525, v1523, mask1508);
        iter1511 = v1524;
        iter1512 = v1525;
    }
    vector_uint16_t v1526;
    asc_duplicate_scalar(v1526, arg1504, mask1507);
    vector_uint16_t v1527;
    asc_arange(*(vector_int16_t*)&v1527, static_cast<int16_t>(0));
    vector_bool m1528;
    asc_ge(m1528, iter1511, v1526, mask1507);
    vector_uint16_t v1529;
    asc_select(v1529, v1527, v1510, m1528);
    vector_uint16_t v1530;
    asc_arange(*(vector_int16_t*)&v1530, static_cast<int16_t>(128));
    vector_bool m1531;
    asc_ge(m1531, iter1512, v1526, mask1507);
    vector_uint16_t v1532;
    asc_select(v1532, v1530, v1510, m1531);
    vector_uint16_t v1533;
    asc_min(v1533, v1529, v1532, mask1507);
    vector_uint16_t v1534;
    asc_reduce_min(v1534, v1533, mask1507);
    vector_uint16_t v1535;
    asc_duplicate(v1535, v1534, mask1507);
    vector_uint16_t iter1536 = v1509;
    vector_uint16_t iter1537 = v1509;
    for (int32_t i1538 = 0; i1538 < arg1503; i1538 = (int32_t)((uint32_t)i1538 + (uint32_t)1)) {
        int32_t t1539 = (int32_t)((uint32_t)i1538 * (uint32_t)256);
        int32_t t1540 = t1539;
        vector_uint16_t v1541;
        asc_loadalign(v1541, buf1502 + t1540);
        int32_t t1542 = (int32_t)((uint32_t)t1539 + (uint32_t)128);
        int32_t t1543 = t1542;
        vector_uint16_t v1544;
        asc_loadalign(v1544, buf1502 + t1543);
        vector_uint16_t v1545;
        asc_shiftright_scalar(v1545, v1541, 8, mask1507);
        vector_uint16_t v1546;
        asc_shiftright_scalar(v1546, v1544, 8, mask1507);
        vector_bool m1547;
        asc_lt(m1547, v1545, v1535, mask1507);
        vector_uint16_t v1548;
        asc_select(v1548, v1509, v1541, m1547);
        vector_bool m1549;
        asc_lt(m1549, v1546, v1535, mask1507);
        vector_uint16_t v1550;
        asc_select(v1550, v1509, v1544, m1549);
        vector_bool m1551;
        asc_gt(m1551, v1545, v1535, mask1507);
        vector_uint16_t v1552;
        asc_select(v1552, v1510, v1548, m1551);
        vector_bool m1553;
        asc_gt(m1553, v1546, v1535, mask1507);
        vector_uint16_t v1554;
        asc_select(v1554, v1510, v1550, m1553);
        vector_uint8_t &r1555 = (vector_uint8_t &)v1552;
        vector_uint8_t &r1556 = (vector_uint8_t &)v1554;
        vector_uint8_t v1557;
        vector_uint8_t v1558;
        asc_deintlv(v1557, v1558, r1555, r1556);
        vector_uint16_t v1559 = iter1536;
        asc_cumulative_histogram_bin0(v1559, v1557, mask1508);
        vector_uint16_t v1560 = iter1537;
        asc_cumulative_histogram_bin1(v1560, v1557, mask1508);
        iter1536 = v1559;
        iter1537 = v1560;
    }
    vector_bool m1561;
    asc_ge(m1561, iter1536, v1526, mask1507);
    vector_uint16_t v1562;
    asc_select(v1562, v1527, v1510, m1561);
    vector_bool m1563;
    asc_ge(m1563, iter1537, v1526, mask1507);
    vector_uint16_t v1564;
    asc_select(v1564, v1530, v1510, m1563);
    vector_uint16_t v1565;
    asc_min(v1565, v1562, v1564, mask1507);
    vector_uint16_t v1566;
    asc_reduce_min(v1566, v1565, mask1507);
    vector_uint16_t v1567;
    asc_duplicate(v1567, v1566, mask1507);
    vector_uint16_t v1568;
    asc_shiftleft_scalar(v1568, v1535, 8, mask1507);
    vector_uint16_t v1569;
    asc_add(v1569, v1568, v1567, mask1507);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1570 = 0; i1570 < arg1506; i1570 = (int32_t)((uint32_t)i1570 + (uint32_t)1)) {
        int32_t t1571 = (int32_t)((uint32_t)i1570 * (uint32_t)128);
        int16_t t1572 = (int16_t)t1571;
        vector_uint16_t v1573;
        asc_arange(*(vector_int16_t*)&v1573, static_cast<int16_t>(t1572));
        int32_t t1574 = t1571;
        vector_uint16_t v1575;
        asc_loadalign(v1575, buf1502 + t1574);
        vector_bool m1576;
        asc_gt(m1576, v1575, v1569, mask1507);
        vector_uint16_t squeezed1577;
        ca_prim::ca_squeeze_store(buf1505 + 0, squeezed1577, _sua_buf1505, v1573, m1576);
    }
    for (int32_t i1578 = 0; i1578 < arg1506; i1578 = (int32_t)((uint32_t)i1578 + (uint32_t)1)) {
        int32_t t1579 = (int32_t)((uint32_t)i1578 * (uint32_t)128);
        int16_t t1580 = (int16_t)t1579;
        vector_uint16_t v1581;
        asc_arange(*(vector_int16_t*)&v1581, static_cast<int16_t>(t1580));
        int32_t t1582 = t1579;
        vector_uint16_t v1583;
        asc_loadalign(v1583, buf1502 + t1582);
        vector_bool m1584;
        asc_eq(m1584, v1583, v1569, mask1507);
        vector_uint16_t squeezed1585;
        ca_prim::ca_squeeze_store(buf1505 + 0, squeezed1585, _sua_buf1505, v1581, m1584);
    }
    for (int32_t i1586 = 0; i1586 < 1; i1586 = (int32_t)((uint32_t)i1586 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1505 + 0, _sua_buf1505);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf30(__ubuf__ uint16_t* buf1587, int32_t arg1588, __ubuf__ uint16_t* buf1589, __ubuf__ uint16_t* buf1590)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1590;
    vector_bool mask1591 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1592;
    asc_duplicate_scalar(v1592, 0, mask1591);
    vector_uint16_t v1593;
    asc_duplicate_scalar(v1593, 1, mask1591);
    for (int32_t i1594 = 0; i1594 < arg1588; i1594 = (int32_t)((uint32_t)i1594 + (uint32_t)1)) {
        int32_t t1595 = (int32_t)((uint32_t)i1594 * (uint32_t)128);
        int32_t t1596 = t1595;
        asc_storealign(buf1587 + t1596, v1592, mask1591);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1597 = 0; i1597 < 1; i1597 = (int32_t)((uint32_t)i1597 + (uint32_t)1)) {
        vector_uint16_t v1598;
        asc_loadalign(v1598, buf1589 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1587 + 0), v1593, v1598, mask1591);
        vector_uint16_t v1599;
        asc_loadalign(v1599, buf1589 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1587 + 0), v1593, v1599, mask1591);
        vector_uint16_t v1600;
        asc_loadalign(v1600, buf1589 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1587 + 0), v1593, v1600, mask1591);
        vector_uint16_t v1601;
        asc_loadalign(v1601, buf1589 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1587 + 0), v1593, v1601, mask1591);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1602 = 0; i1602 < 1; i1602 = (int32_t)((uint32_t)i1602 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1603 = 0; i1603 < arg1588; i1603 = (int32_t)((uint32_t)i1603 + (uint32_t)1)) {
        int32_t t1604 = (int32_t)((uint32_t)i1603 * (uint32_t)128);
        int32_t t1605 = t1604;
        vector_uint16_t v1606;
        asc_loadalign(v1606, buf1587 + t1605);
        int16_t t1607 = (int16_t)t1604;
        vector_uint16_t v1608;
        asc_arange(*(vector_int16_t*)&v1608, static_cast<int16_t>(t1607));
        vector_bool m1609;
        asc_eq_scalar(m1609, v1606, 1, mask1591);
        vector_uint16_t squeezed1610;
        ca_prim::ca_squeeze_store(buf1590 + 0, squeezed1610, _sua_buf1590, v1608, m1609);
    }
    for (int32_t i1611 = 0; i1611 < 1; i1611 = (int32_t)((uint32_t)i1611 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1590 + 0, _sua_buf1590);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf31(__ubuf__ uint16_t* buf1612, __ubuf__ uint16_t* buf1613, __ubuf__ uint16_t* buf1614, __ubuf__ uint16_t* buf1615, __ubuf__ int32_t* buf1616, __ubuf__ int32_t* buf1617, int32_t arg1618)
{
    vector_bool vmask;
    for (int32_t i1619 = 0; i1619 < 1; i1619 = (int32_t)((uint32_t)i1619 + (uint32_t)1)) {
        vector_bool mask1620 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1621 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1622;
        asc_loadalign(v1622, buf1612 + 0);
        asc_storealign(buf1613 + 0, v1622, mask1620);
        vector_uint16_t v1623;
        asc_loadalign(v1623, buf1614 + 0);
        vector_uint16_t v1624;
        asc_gather(v1624, (__ubuf__ uint16_t*)(buf1615 + 0), v1623, mask1620);
        asc_storealign(buf1613 + 512, v1624, mask1620);
        vector_uint16_t v1625;
        asc_loadalign(v1625, buf1612 + 128);
        asc_storealign(buf1613 + 128, v1625, mask1620);
        vector_uint16_t v1626;
        asc_loadalign(v1626, buf1614 + 128);
        vector_uint16_t v1627;
        asc_gather(v1627, (__ubuf__ uint16_t*)(buf1615 + 0), v1626, mask1620);
        asc_storealign(buf1613 + 640, v1627, mask1620);
        vector_uint16_t v1628;
        asc_loadalign(v1628, buf1612 + 256);
        asc_storealign(buf1613 + 256, v1628, mask1620);
        vector_uint16_t v1629;
        asc_loadalign(v1629, buf1614 + 256);
        vector_uint16_t v1630;
        asc_gather(v1630, (__ubuf__ uint16_t*)(buf1615 + 0), v1629, mask1620);
        asc_storealign(buf1613 + 768, v1630, mask1620);
        vector_uint16_t v1631;
        asc_loadalign(v1631, buf1612 + 384);
        asc_storealign(buf1613 + 384, v1631, mask1620);
        vector_uint16_t v1632;
        asc_loadalign(v1632, buf1614 + 384);
        vector_uint16_t v1633;
        asc_gather(v1633, (__ubuf__ uint16_t*)(buf1615 + 0), v1632, mask1620);
        asc_storealign(buf1613 + 896, v1633, mask1620);
        vector_int32_t v1634;
        asc_loadalign(v1634, buf1616 + 0);
        asc_storealign(buf1617 + 0, v1634, mask1621);
        vector_uint32_t v1635;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1635, (__ubuf__ uint16_t*) (buf1614 + 0));
        vector_int32_t &r1636 = (vector_int32_t &)v1635;
        vector_int32_t v1637;
        asc_add_scalar(v1637, r1636, arg1618, mask1621);
        asc_storealign(buf1617 + 512, v1637, mask1621);
        vector_int32_t v1638;
        asc_loadalign(v1638, buf1616 + 64);
        asc_storealign(buf1617 + 64, v1638, mask1621);
        vector_uint32_t v1639;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1639, (__ubuf__ uint16_t*) (buf1614 + 64));
        vector_int32_t &r1640 = (vector_int32_t &)v1639;
        vector_int32_t v1641;
        asc_add_scalar(v1641, r1640, arg1618, mask1621);
        asc_storealign(buf1617 + 576, v1641, mask1621);
        vector_int32_t v1642;
        asc_loadalign(v1642, buf1616 + 128);
        asc_storealign(buf1617 + 128, v1642, mask1621);
        vector_uint32_t v1643;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1643, (__ubuf__ uint16_t*) (buf1614 + 128));
        vector_int32_t &r1644 = (vector_int32_t &)v1643;
        vector_int32_t v1645;
        asc_add_scalar(v1645, r1644, arg1618, mask1621);
        asc_storealign(buf1617 + 640, v1645, mask1621);
        vector_int32_t v1646;
        asc_loadalign(v1646, buf1616 + 192);
        asc_storealign(buf1617 + 192, v1646, mask1621);
        vector_uint32_t v1647;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1647, (__ubuf__ uint16_t*) (buf1614 + 192));
        vector_int32_t &r1648 = (vector_int32_t &)v1647;
        vector_int32_t v1649;
        asc_add_scalar(v1649, r1648, arg1618, mask1621);
        asc_storealign(buf1617 + 704, v1649, mask1621);
        vector_int32_t v1650;
        asc_loadalign(v1650, buf1616 + 256);
        asc_storealign(buf1617 + 256, v1650, mask1621);
        vector_uint32_t v1651;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1651, (__ubuf__ uint16_t*) (buf1614 + 256));
        vector_int32_t &r1652 = (vector_int32_t &)v1651;
        vector_int32_t v1653;
        asc_add_scalar(v1653, r1652, arg1618, mask1621);
        asc_storealign(buf1617 + 768, v1653, mask1621);
        vector_int32_t v1654;
        asc_loadalign(v1654, buf1616 + 320);
        asc_storealign(buf1617 + 320, v1654, mask1621);
        vector_uint32_t v1655;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1655, (__ubuf__ uint16_t*) (buf1614 + 320));
        vector_int32_t &r1656 = (vector_int32_t &)v1655;
        vector_int32_t v1657;
        asc_add_scalar(v1657, r1656, arg1618, mask1621);
        asc_storealign(buf1617 + 832, v1657, mask1621);
        vector_int32_t v1658;
        asc_loadalign(v1658, buf1616 + 384);
        asc_storealign(buf1617 + 384, v1658, mask1621);
        vector_uint32_t v1659;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1659, (__ubuf__ uint16_t*) (buf1614 + 384));
        vector_int32_t &r1660 = (vector_int32_t &)v1659;
        vector_int32_t v1661;
        asc_add_scalar(v1661, r1660, arg1618, mask1621);
        asc_storealign(buf1617 + 896, v1661, mask1621);
        vector_int32_t v1662;
        asc_loadalign(v1662, buf1616 + 448);
        asc_storealign(buf1617 + 448, v1662, mask1621);
        vector_uint32_t v1663;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1663, (__ubuf__ uint16_t*) (buf1614 + 448));
        vector_int32_t &r1664 = (vector_int32_t &)v1663;
        vector_int32_t v1665;
        asc_add_scalar(v1665, r1664, arg1618, mask1621);
        asc_storealign(buf1617 + 960, v1665, mask1621);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf32(__ubuf__ uint16_t* buf1666, __ubuf__ uint16_t* buf1667)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1667;
    vector_bool mask1668 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1669 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1670;
    asc_duplicate_scalar(v1670, 0, mask1668);
    vector_uint16_t v1671;
    asc_duplicate_scalar(v1671, -1, mask1668);
    vector_uint16_t iter1672 = v1670;
    vector_uint16_t iter1673 = v1670;
    for (int32_t i1674 = 0; i1674 < 4; i1674 = (int32_t)((uint32_t)i1674 + (uint32_t)1)) {
        int32_t t1675 = i1674 * 256;
        int32_t t1676 = t1675;
        vector_uint16_t v1677;
        asc_loadalign(v1677, buf1666 + t1676);
        int32_t t1678 = t1675 + 128;
        int32_t t1679 = t1678;
        vector_uint16_t v1680;
        asc_loadalign(v1680, buf1666 + t1679);
        vector_uint8_t &r1681 = (vector_uint8_t &)v1677;
        vector_uint8_t &r1682 = (vector_uint8_t &)v1680;
        vector_uint8_t v1683;
        vector_uint8_t v1684;
        asc_deintlv(v1683, v1684, r1681, r1682);
        vector_uint16_t v1685 = iter1672;
        asc_cumulative_histogram_bin0(v1685, v1684, mask1669);
        vector_uint16_t v1686 = iter1673;
        asc_cumulative_histogram_bin1(v1686, v1684, mask1669);
        iter1672 = v1685;
        iter1673 = v1686;
    }
    vector_uint16_t v1687;
    asc_duplicate_scalar(v1687, 513, mask1668);
    vector_uint16_t v1688;
    asc_arange(*(vector_int16_t*)&v1688, static_cast<int16_t>(0));
    vector_bool m1689;
    asc_ge(m1689, iter1672, v1687, mask1668);
    vector_uint16_t v1690;
    asc_select(v1690, v1688, v1671, m1689);
    vector_uint16_t v1691;
    asc_arange(*(vector_int16_t*)&v1691, static_cast<int16_t>(128));
    vector_bool m1692;
    asc_ge(m1692, iter1673, v1687, mask1668);
    vector_uint16_t v1693;
    asc_select(v1693, v1691, v1671, m1692);
    vector_uint16_t v1694;
    asc_min(v1694, v1690, v1693, mask1668);
    vector_uint16_t v1695;
    asc_reduce_min(v1695, v1694, mask1668);
    vector_uint16_t v1696;
    asc_duplicate(v1696, v1695, mask1668);
    vector_uint16_t iter1697 = v1670;
    vector_uint16_t iter1698 = v1670;
    for (int32_t i1699 = 0; i1699 < 4; i1699 = (int32_t)((uint32_t)i1699 + (uint32_t)1)) {
        int32_t t1700 = i1699 * 256;
        int32_t t1701 = t1700;
        vector_uint16_t v1702;
        asc_loadalign(v1702, buf1666 + t1701);
        int32_t t1703 = t1700 + 128;
        int32_t t1704 = t1703;
        vector_uint16_t v1705;
        asc_loadalign(v1705, buf1666 + t1704);
        vector_uint16_t v1706;
        asc_shiftright_scalar(v1706, v1702, 8, mask1668);
        vector_uint16_t v1707;
        asc_shiftright_scalar(v1707, v1705, 8, mask1668);
        vector_bool m1708;
        asc_lt(m1708, v1706, v1696, mask1668);
        vector_uint16_t v1709;
        asc_select(v1709, v1670, v1702, m1708);
        vector_bool m1710;
        asc_lt(m1710, v1707, v1696, mask1668);
        vector_uint16_t v1711;
        asc_select(v1711, v1670, v1705, m1710);
        vector_bool m1712;
        asc_gt(m1712, v1706, v1696, mask1668);
        vector_uint16_t v1713;
        asc_select(v1713, v1671, v1709, m1712);
        vector_bool m1714;
        asc_gt(m1714, v1707, v1696, mask1668);
        vector_uint16_t v1715;
        asc_select(v1715, v1671, v1711, m1714);
        vector_uint8_t &r1716 = (vector_uint8_t &)v1713;
        vector_uint8_t &r1717 = (vector_uint8_t &)v1715;
        vector_uint8_t v1718;
        vector_uint8_t v1719;
        asc_deintlv(v1718, v1719, r1716, r1717);
        vector_uint16_t v1720 = iter1697;
        asc_cumulative_histogram_bin0(v1720, v1718, mask1669);
        vector_uint16_t v1721 = iter1698;
        asc_cumulative_histogram_bin1(v1721, v1718, mask1669);
        iter1697 = v1720;
        iter1698 = v1721;
    }
    vector_bool m1722;
    asc_ge(m1722, iter1697, v1687, mask1668);
    vector_uint16_t v1723;
    asc_select(v1723, v1688, v1671, m1722);
    vector_bool m1724;
    asc_ge(m1724, iter1698, v1687, mask1668);
    vector_uint16_t v1725;
    asc_select(v1725, v1691, v1671, m1724);
    vector_uint16_t v1726;
    asc_min(v1726, v1723, v1725, mask1668);
    vector_uint16_t v1727;
    asc_reduce_min(v1727, v1726, mask1668);
    vector_uint16_t v1728;
    asc_duplicate(v1728, v1727, mask1668);
    vector_uint16_t v1729;
    asc_shiftleft_scalar(v1729, v1696, 8, mask1668);
    vector_uint16_t v1730;
    asc_add(v1730, v1729, v1728, mask1668);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1731 = 0; i1731 < 8; i1731 = (int32_t)((uint32_t)i1731 + (uint32_t)1)) {
        int32_t t1732 = i1731 * 128;
        int16_t t1733 = (int16_t)t1732;
        vector_uint16_t v1734;
        asc_arange(*(vector_int16_t*)&v1734, static_cast<int16_t>(t1733));
        int32_t t1735 = t1732;
        vector_uint16_t v1736;
        asc_loadalign(v1736, buf1666 + t1735);
        vector_bool m1737;
        asc_gt(m1737, v1736, v1730, mask1668);
        vector_uint16_t squeezed1738;
        ca_prim::ca_squeeze_store(buf1667 + 0, squeezed1738, _sua_buf1667, v1734, m1737);
    }
    for (int32_t i1739 = 0; i1739 < 8; i1739 = (int32_t)((uint32_t)i1739 + (uint32_t)1)) {
        int32_t t1740 = i1739 * 128;
        int16_t t1741 = (int16_t)t1740;
        vector_uint16_t v1742;
        asc_arange(*(vector_int16_t*)&v1742, static_cast<int16_t>(t1741));
        int32_t t1743 = t1740;
        vector_uint16_t v1744;
        asc_loadalign(v1744, buf1666 + t1743);
        vector_bool m1745;
        asc_eq(m1745, v1744, v1730, mask1668);
        vector_uint16_t squeezed1746;
        ca_prim::ca_squeeze_store(buf1667 + 0, squeezed1746, _sua_buf1667, v1742, m1745);
    }
    for (int32_t i1747 = 0; i1747 < 1; i1747 = (int32_t)((uint32_t)i1747 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1667 + 0, _sua_buf1667);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf33(__ubuf__ uint16_t* buf1748, __ubuf__ uint16_t* buf1749, __ubuf__ uint16_t* buf1750)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1750;
    vector_bool mask1751 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1752;
    asc_duplicate_scalar(v1752, 0, mask1751);
    vector_uint16_t v1753;
    asc_duplicate_scalar(v1753, 1, mask1751);
    for (int32_t i1754 = 0; i1754 < 8; i1754 = (int32_t)((uint32_t)i1754 + (uint32_t)1)) {
        int32_t t1755 = i1754 * 128;
        int32_t t1756 = t1755;
        asc_storealign(buf1748 + t1756, v1752, mask1751);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1757 = 0; i1757 < 1; i1757 = (int32_t)((uint32_t)i1757 + (uint32_t)1)) {
        vector_uint16_t v1758;
        asc_loadalign(v1758, buf1749 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1748 + 0), v1753, v1758, mask1751);
        vector_uint16_t v1759;
        asc_loadalign(v1759, buf1749 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1748 + 0), v1753, v1759, mask1751);
        vector_uint16_t v1760;
        asc_loadalign(v1760, buf1749 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1748 + 0), v1753, v1760, mask1751);
        vector_uint16_t v1761;
        asc_loadalign(v1761, buf1749 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1748 + 0), v1753, v1761, mask1751);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1762 = 0; i1762 < 1; i1762 = (int32_t)((uint32_t)i1762 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1763 = 0; i1763 < 8; i1763 = (int32_t)((uint32_t)i1763 + (uint32_t)1)) {
        int32_t t1764 = i1763 * 128;
        int32_t t1765 = t1764;
        vector_uint16_t v1766;
        asc_loadalign(v1766, buf1748 + t1765);
        int16_t t1767 = (int16_t)t1764;
        vector_uint16_t v1768;
        asc_arange(*(vector_int16_t*)&v1768, static_cast<int16_t>(t1767));
        vector_bool m1769;
        asc_eq_scalar(m1769, v1766, 1, mask1751);
        vector_uint16_t squeezed1770;
        ca_prim::ca_squeeze_store(buf1750 + 0, squeezed1770, _sua_buf1750, v1768, m1769);
    }
    for (int32_t i1771 = 0; i1771 < 1; i1771 = (int32_t)((uint32_t)i1771 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1750 + 0, _sua_buf1750);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf34(__ubuf__ uint16_t* buf1772, __ubuf__ uint16_t* buf1773, __ubuf__ uint16_t* buf1774, __ubuf__ int32_t* buf1775, __ubuf__ int32_t* buf1776)
{
    vector_bool vmask;
    for (int32_t i1777 = 0; i1777 < 1; i1777 = (int32_t)((uint32_t)i1777 + (uint32_t)1)) {
        vector_bool mask1778 = asc_create_mask_b16(PAT_ALL);
        vector_bool mask1779 = asc_create_mask_b32(PAT_ALL);
        vector_uint16_t v1780;
        asc_loadalign(v1780, buf1772 + 0);
        vector_uint16_t v1781;
        asc_gather(v1781, (__ubuf__ uint16_t*)(buf1773 + 0), v1780, mask1778);
        asc_storealign(buf1774 + 0, v1781, mask1778);
        vector_uint16_t v1782;
        asc_loadalign(v1782, buf1772 + 128);
        vector_uint16_t v1783;
        asc_gather(v1783, (__ubuf__ uint16_t*)(buf1773 + 0), v1782, mask1778);
        asc_storealign(buf1774 + 128, v1783, mask1778);
        vector_uint16_t v1784;
        asc_loadalign(v1784, buf1772 + 256);
        vector_uint16_t v1785;
        asc_gather(v1785, (__ubuf__ uint16_t*)(buf1773 + 0), v1784, mask1778);
        asc_storealign(buf1774 + 256, v1785, mask1778);
        vector_uint16_t v1786;
        asc_loadalign(v1786, buf1772 + 384);
        vector_uint16_t v1787;
        asc_gather(v1787, (__ubuf__ uint16_t*)(buf1773 + 0), v1786, mask1778);
        asc_storealign(buf1774 + 384, v1787, mask1778);
        vector_uint32_t v1788;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1788, (__ubuf__ uint16_t*) (buf1772 + 0));
        vector_uint32_t &r1789 = (vector_uint32_t &)v1788;
        vector_int32_t v1790;
        asc_gather(v1790, (__ubuf__ int32_t*)(buf1775 + 0), r1789, mask1779);
        asc_storealign(buf1776 + 0, v1790, mask1779);
        vector_uint32_t v1791;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1791, (__ubuf__ uint16_t*) (buf1772 + 64));
        vector_uint32_t &r1792 = (vector_uint32_t &)v1791;
        vector_int32_t v1793;
        asc_gather(v1793, (__ubuf__ int32_t*)(buf1775 + 0), r1792, mask1779);
        asc_storealign(buf1776 + 64, v1793, mask1779);
        vector_uint32_t v1794;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1794, (__ubuf__ uint16_t*) (buf1772 + 128));
        vector_uint32_t &r1795 = (vector_uint32_t &)v1794;
        vector_int32_t v1796;
        asc_gather(v1796, (__ubuf__ int32_t*)(buf1775 + 0), r1795, mask1779);
        asc_storealign(buf1776 + 128, v1796, mask1779);
        vector_uint32_t v1797;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1797, (__ubuf__ uint16_t*) (buf1772 + 192));
        vector_uint32_t &r1798 = (vector_uint32_t &)v1797;
        vector_int32_t v1799;
        asc_gather(v1799, (__ubuf__ int32_t*)(buf1775 + 0), r1798, mask1779);
        asc_storealign(buf1776 + 192, v1799, mask1779);
        vector_uint32_t v1800;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1800, (__ubuf__ uint16_t*) (buf1772 + 256));
        vector_uint32_t &r1801 = (vector_uint32_t &)v1800;
        vector_int32_t v1802;
        asc_gather(v1802, (__ubuf__ int32_t*)(buf1775 + 0), r1801, mask1779);
        asc_storealign(buf1776 + 256, v1802, mask1779);
        vector_uint32_t v1803;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1803, (__ubuf__ uint16_t*) (buf1772 + 320));
        vector_uint32_t &r1804 = (vector_uint32_t &)v1803;
        vector_int32_t v1805;
        asc_gather(v1805, (__ubuf__ int32_t*)(buf1775 + 0), r1804, mask1779);
        asc_storealign(buf1776 + 320, v1805, mask1779);
        vector_uint32_t v1806;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1806, (__ubuf__ uint16_t*) (buf1772 + 384));
        vector_uint32_t &r1807 = (vector_uint32_t &)v1806;
        vector_int32_t v1808;
        asc_gather(v1808, (__ubuf__ int32_t*)(buf1775 + 0), r1807, mask1779);
        asc_storealign(buf1776 + 384, v1808, mask1779);
        vector_uint32_t v1809;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1809, (__ubuf__ uint16_t*) (buf1772 + 448));
        vector_uint32_t &r1810 = (vector_uint32_t &)v1809;
        vector_int32_t v1811;
        asc_gather(v1811, (__ubuf__ int32_t*)(buf1775 + 0), r1810, mask1779);
        asc_storealign(buf1776 + 448, v1811, mask1779);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf35(int32_t arg1812, __ubuf__ int32_t* buf1813, __ubuf__ int32_t* buf1814)
{
    vector_bool vmask;
    for (int32_t i1815 = 0; i1815 < 1; i1815 = (int32_t)((uint32_t)i1815 + (uint32_t)1)) {
        vector_bool mask1816 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t v1817;
        asc_arange(v1817, 0);
        vector_int32_t v1818;
        asc_duplicate_scalar(v1818, -1, mask1816);
        vector_bool m1819;
        asc_lt_scalar(m1819, v1817, arg1812, mask1816);
        vector_int32_t v1820;
        asc_select(v1820, v1817, v1818, m1819);
        asc_storealign(buf1813 + 0, v1820, mask1816);
        vector_int32_t v1821;
        asc_arange(v1821, 64);
        vector_bool m1822;
        asc_lt_scalar(m1822, v1821, arg1812, mask1816);
        vector_int32_t v1823;
        asc_select(v1823, v1821, v1818, m1822);
        asc_storealign(buf1813 + 64, v1823, mask1816);
        vector_int32_t v1824;
        asc_arange(v1824, 128);
        vector_bool m1825;
        asc_lt_scalar(m1825, v1824, arg1812, mask1816);
        vector_int32_t v1826;
        asc_select(v1826, v1824, v1818, m1825);
        asc_storealign(buf1813 + 128, v1826, mask1816);
        vector_int32_t v1827;
        asc_arange(v1827, 192);
        vector_bool m1828;
        asc_lt_scalar(m1828, v1827, arg1812, mask1816);
        vector_int32_t v1829;
        asc_select(v1829, v1827, v1818, m1828);
        asc_storealign(buf1813 + 192, v1829, mask1816);
        vector_int32_t v1830;
        asc_arange(v1830, 256);
        vector_bool m1831;
        asc_lt_scalar(m1831, v1830, arg1812, mask1816);
        vector_int32_t v1832;
        asc_select(v1832, v1830, v1818, m1831);
        asc_storealign(buf1813 + 256, v1832, mask1816);
        vector_int32_t v1833;
        asc_arange(v1833, 320);
        vector_bool m1834;
        asc_lt_scalar(m1834, v1833, arg1812, mask1816);
        vector_int32_t v1835;
        asc_select(v1835, v1833, v1818, m1834);
        asc_storealign(buf1813 + 320, v1835, mask1816);
        vector_int32_t v1836;
        asc_arange(v1836, 384);
        vector_bool m1837;
        asc_lt_scalar(m1837, v1836, arg1812, mask1816);
        vector_int32_t v1838;
        asc_select(v1838, v1836, v1818, m1837);
        asc_storealign(buf1813 + 384, v1838, mask1816);
        vector_int32_t v1839;
        asc_arange(v1839, 448);
        vector_bool m1840;
        asc_lt_scalar(m1840, v1839, arg1812, mask1816);
        vector_int32_t v1841;
        asc_select(v1841, v1839, v1818, m1840);
        asc_storealign(buf1813 + 448, v1841, mask1816);
        vector_int32_t v1842;
        asc_duplicate_scalar(v1842, arg1812, mask1816);
        asc_storealign_1st(buf1814 + 0, v1842);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf36(__ubuf__ uint16_t* buf1843, __ubuf__ uint16_t* buf1844)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1844;
    vector_bool mask1845 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1846 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1847;
    asc_duplicate_scalar(v1847, 0, mask1845);
    vector_uint16_t v1848;
    asc_duplicate_scalar(v1848, -1, mask1845);
    vector_uint16_t iter1849 = v1847;
    vector_uint16_t iter1850 = v1847;
    for (int32_t i1851 = 0; i1851 < 16; i1851 = (int32_t)((uint32_t)i1851 + (uint32_t)1)) {
        int32_t t1852 = i1851 * 256;
        int32_t t1853 = t1852;
        vector_uint16_t v1854;
        asc_loadalign(v1854, buf1843 + t1853);
        int32_t t1855 = t1852 + 128;
        int32_t t1856 = t1855;
        vector_uint16_t v1857;
        asc_loadalign(v1857, buf1843 + t1856);
        vector_uint8_t &r1858 = (vector_uint8_t &)v1854;
        vector_uint8_t &r1859 = (vector_uint8_t &)v1857;
        vector_uint8_t v1860;
        vector_uint8_t v1861;
        asc_deintlv(v1860, v1861, r1858, r1859);
        vector_uint16_t v1862 = iter1849;
        asc_cumulative_histogram_bin0(v1862, v1861, mask1846);
        vector_uint16_t v1863 = iter1850;
        asc_cumulative_histogram_bin1(v1863, v1861, mask1846);
        iter1849 = v1862;
        iter1850 = v1863;
    }
    vector_uint16_t v1864;
    asc_duplicate_scalar(v1864, 3585, mask1845);
    vector_uint16_t v1865;
    asc_arange(*(vector_int16_t*)&v1865, static_cast<int16_t>(0));
    vector_bool m1866;
    asc_ge(m1866, iter1849, v1864, mask1845);
    vector_uint16_t v1867;
    asc_select(v1867, v1865, v1848, m1866);
    vector_uint16_t v1868;
    asc_arange(*(vector_int16_t*)&v1868, static_cast<int16_t>(128));
    vector_bool m1869;
    asc_ge(m1869, iter1850, v1864, mask1845);
    vector_uint16_t v1870;
    asc_select(v1870, v1868, v1848, m1869);
    vector_uint16_t v1871;
    asc_min(v1871, v1867, v1870, mask1845);
    vector_uint16_t v1872;
    asc_reduce_min(v1872, v1871, mask1845);
    vector_uint16_t v1873;
    asc_duplicate(v1873, v1872, mask1845);
    vector_uint16_t iter1874 = v1847;
    vector_uint16_t iter1875 = v1847;
    for (int32_t i1876 = 0; i1876 < 16; i1876 = (int32_t)((uint32_t)i1876 + (uint32_t)1)) {
        int32_t t1877 = i1876 * 256;
        int32_t t1878 = t1877;
        vector_uint16_t v1879;
        asc_loadalign(v1879, buf1843 + t1878);
        int32_t t1880 = t1877 + 128;
        int32_t t1881 = t1880;
        vector_uint16_t v1882;
        asc_loadalign(v1882, buf1843 + t1881);
        vector_uint16_t v1883;
        asc_shiftright_scalar(v1883, v1879, 8, mask1845);
        vector_uint16_t v1884;
        asc_shiftright_scalar(v1884, v1882, 8, mask1845);
        vector_bool m1885;
        asc_lt(m1885, v1883, v1873, mask1845);
        vector_uint16_t v1886;
        asc_select(v1886, v1847, v1879, m1885);
        vector_bool m1887;
        asc_lt(m1887, v1884, v1873, mask1845);
        vector_uint16_t v1888;
        asc_select(v1888, v1847, v1882, m1887);
        vector_bool m1889;
        asc_gt(m1889, v1883, v1873, mask1845);
        vector_uint16_t v1890;
        asc_select(v1890, v1848, v1886, m1889);
        vector_bool m1891;
        asc_gt(m1891, v1884, v1873, mask1845);
        vector_uint16_t v1892;
        asc_select(v1892, v1848, v1888, m1891);
        vector_uint8_t &r1893 = (vector_uint8_t &)v1890;
        vector_uint8_t &r1894 = (vector_uint8_t &)v1892;
        vector_uint8_t v1895;
        vector_uint8_t v1896;
        asc_deintlv(v1895, v1896, r1893, r1894);
        vector_uint16_t v1897 = iter1874;
        asc_cumulative_histogram_bin0(v1897, v1895, mask1846);
        vector_uint16_t v1898 = iter1875;
        asc_cumulative_histogram_bin1(v1898, v1895, mask1846);
        iter1874 = v1897;
        iter1875 = v1898;
    }
    vector_bool m1899;
    asc_ge(m1899, iter1874, v1864, mask1845);
    vector_uint16_t v1900;
    asc_select(v1900, v1865, v1848, m1899);
    vector_bool m1901;
    asc_ge(m1901, iter1875, v1864, mask1845);
    vector_uint16_t v1902;
    asc_select(v1902, v1868, v1848, m1901);
    vector_uint16_t v1903;
    asc_min(v1903, v1900, v1902, mask1845);
    vector_uint16_t v1904;
    asc_reduce_min(v1904, v1903, mask1845);
    vector_uint16_t v1905;
    asc_duplicate(v1905, v1904, mask1845);
    vector_uint16_t v1906;
    asc_shiftleft_scalar(v1906, v1873, 8, mask1845);
    vector_uint16_t v1907;
    asc_add(v1907, v1906, v1905, mask1845);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1908 = 0; i1908 < 32; i1908 = (int32_t)((uint32_t)i1908 + (uint32_t)1)) {
        int32_t t1909 = i1908 * 128;
        int16_t t1910 = (int16_t)t1909;
        vector_uint16_t v1911;
        asc_arange(*(vector_int16_t*)&v1911, static_cast<int16_t>(t1910));
        int32_t t1912 = t1909;
        vector_uint16_t v1913;
        asc_loadalign(v1913, buf1843 + t1912);
        vector_bool m1914;
        asc_gt(m1914, v1913, v1907, mask1845);
        vector_uint16_t squeezed1915;
        ca_prim::ca_squeeze_store(buf1844 + 0, squeezed1915, _sua_buf1844, v1911, m1914);
    }
    for (int32_t i1916 = 0; i1916 < 32; i1916 = (int32_t)((uint32_t)i1916 + (uint32_t)1)) {
        int32_t t1917 = i1916 * 128;
        int16_t t1918 = (int16_t)t1917;
        vector_uint16_t v1919;
        asc_arange(*(vector_int16_t*)&v1919, static_cast<int16_t>(t1918));
        int32_t t1920 = t1917;
        vector_uint16_t v1921;
        asc_loadalign(v1921, buf1843 + t1920);
        vector_bool m1922;
        asc_eq(m1922, v1921, v1907, mask1845);
        vector_uint16_t squeezed1923;
        ca_prim::ca_squeeze_store(buf1844 + 0, squeezed1923, _sua_buf1844, v1919, m1922);
    }
    for (int32_t i1924 = 0; i1924 < 1; i1924 = (int32_t)((uint32_t)i1924 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1844 + 0, _sua_buf1844);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_2_v1_kernel_vf37(__ubuf__ uint16_t* buf1925, __ubuf__ uint16_t* buf1926, __ubuf__ uint16_t* buf1927)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1927;
    vector_bool mask1928 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t v1929;
    asc_duplicate_scalar(v1929, 0, mask1928);
    vector_uint16_t v1930;
    asc_duplicate_scalar(v1930, 1, mask1928);
    for (int32_t i1931 = 0; i1931 < 32; i1931 = (int32_t)((uint32_t)i1931 + (uint32_t)1)) {
        int32_t t1932 = i1931 * 128;
        int32_t t1933 = t1932;
        asc_storealign(buf1925 + t1933, v1929, mask1928);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1934 = 0; i1934 < 1; i1934 = (int32_t)((uint32_t)i1934 + (uint32_t)1)) {
        vector_uint16_t v1935;
        asc_loadalign(v1935, buf1926 + 0);
        asc_scatter((__ubuf__ uint16_t*)(buf1925 + 0), v1930, v1935, mask1928);
        vector_uint16_t v1936;
        asc_loadalign(v1936, buf1926 + 128);
        asc_scatter((__ubuf__ uint16_t*)(buf1925 + 0), v1930, v1936, mask1928);
        vector_uint16_t v1937;
        asc_loadalign(v1937, buf1926 + 256);
        asc_scatter((__ubuf__ uint16_t*)(buf1925 + 0), v1930, v1937, mask1928);
        vector_uint16_t v1938;
        asc_loadalign(v1938, buf1926 + 384);
        asc_scatter((__ubuf__ uint16_t*)(buf1925 + 0), v1930, v1938, mask1928);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1939 = 0; i1939 < 1; i1939 = (int32_t)((uint32_t)i1939 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_init();
    }
    for (int32_t i1940 = 0; i1940 < 32; i1940 = (int32_t)((uint32_t)i1940 + (uint32_t)1)) {
        int32_t t1941 = i1940 * 128;
        int32_t t1942 = t1941;
        vector_uint16_t v1943;
        asc_loadalign(v1943, buf1925 + t1942);
        int16_t t1944 = (int16_t)t1941;
        vector_uint16_t v1945;
        asc_arange(*(vector_int16_t*)&v1945, static_cast<int16_t>(t1944));
        vector_bool m1946;
        asc_eq_scalar(m1946, v1943, 1, mask1928);
        vector_uint16_t squeezed1947;
        ca_prim::ca_squeeze_store(buf1927 + 0, squeezed1947, _sua_buf1927, v1945, m1946);
    }
    for (int32_t i1948 = 0; i1948 < 1; i1948 = (int32_t)((uint32_t)i1948 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1927 + 0, _sua_buf1927);
    }
    asc_mem_bar(VST_VLD);
}

__simt_vf__ __launch_bounds__(512) inline void dsv41_w9_ca_2_v1_kernel_vf38(__ubuf__ uint16_t* buf1949, int32_t arg1950, __ubuf__ int32_t* buf1951, __ubuf__ int32_t* buf1952)
{
    uint32_t tid1953 = threadIdx.x;
    int64_t t1954 = tid1953;
    uint16_t ld1955 = buf1949[t1954];
    int16_t bitcast1956 = static_cast<int16_t>(ld1955);
    int32_t t1957 = (int32_t)(uint16_t)bitcast1956;
    int32_t t1958 = t1957 % 512;
    bool cmp1959 = t1958 != 0;
    bool cmp1960 = t1958 < 0;
    bool t1961 = cmp1959 & cmp1960;
    int32_t t1962 = t1957 / 512;
    int32_t t1963 = (int32_t)(uint8_t)t1961;
    int32_t t1964 = (int32_t)((uint32_t)t1962 - (uint32_t)t1963);
    int32_t t1965 = (int32_t)((uint32_t)arg1950 * (uint32_t)t1964);
    int32_t t1966 = t1965 % 8;
    bool cmp1967 = t1966 != 0;
    bool cmp1968 = t1966 < 0;
    bool t1969 = cmp1967 & cmp1968;
    int32_t t1970 = t1965 / 8;
    int32_t t1971 = (int32_t)(uint8_t)t1969;
    int32_t t1972 = (int32_t)((uint32_t)t1970 - (uint32_t)t1971);
    int32_t t1973 = (int32_t)((uint32_t)t1972 * (uint32_t)128);
    int64_t t1974 = (int64_t)(uint16_t)bitcast1956;
    int64_t t1975 = t1974;
    int32_t ld1976 = buf1951[t1975];
    int32_t t1977 = (int32_t)((uint32_t)t1973 + (uint32_t)ld1976);
    buf1952[t1954] = t1977;
}

__aicore__ inline void run(__ubuf__ uint8_t* shared_ca, const __gm__ uint64_t* peer_ptrs, uint64_t local_base, int32_t my_rank, KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss gm0_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm1_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm2_arg, KernelArgTensor_uint8_t_3d_Device_sss_sss gm3_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm27_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm28_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm4_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm5_arg, KernelArgTensor_float_2d_Device_ss_ss gm29_arg, KernelArgTensor_float_2d_Device_ss_ss gm30_arg, KernelArgTensor_int64_t_1d_Device_s_s gm31_arg, KernelArgTensor_uint8_t_2d_Device_ds_ss gm32_arg, KernelArgTensor_float_3d_Device_sss_sss gm6_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm7_arg, KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss gm8_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm52_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm53_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm33_arg, int64_t arg61, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm9_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm10_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm11_arg, KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss gm12_arg, KernelArgTensor_float_2d_Device_ss_ss gm13_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm14_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm15_arg, KernelArgTensor_float_2d_Device_ss_ss gm34_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm16_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm17_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm35_arg, KernelArgTensor_float_2d_Device_ss_ss gm36_arg, KernelArgTensor_float_2d_Device_ss_ss gm37_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm18_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm54_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm55_arg, KernelArgTensor_uint32_t_1d_Device_s_s gm56_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm38_arg, KernelArgTensor_int64_t_1d_Device_s_s gm39_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm40_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm41_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm57_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm42_arg, int64_t arg62, int64_t arg63, int64_t arg64, int64_t arg65, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm19_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm20_arg, KernelArgTensor_float_2d_Device_ss_ss gm21_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm43_arg, KernelArgTensor_int32_t_1d_Device_s_s gm44_arg, KernelArgTensor_float_2d_Device_ds_ss gm45_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm22_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm23_arg, KernelArgTensor_int32_t_2d_Device_sd_ds gm24_arg, KernelArgTensor_int64_t_1d_Device_s_s gm46_arg, KernelArgTensor_int32_t_1d_Device_s_s gm25_arg, KernelArgTensor_int32_t_1d_Device_s_s gm26_arg, KernelArgTensor_int32_t_1d_Device_s_s gm47_arg, KernelArgTensor_uint16_t_2d_Device_sd_ds gm48_arg, KernelArgTensor_uint16_t_2d_Device_sd_ds gm58_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm49_arg, KernelArgTensor_int32_t_1d_Device_s_s gm50_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm59_arg, KernelArgTensor_int32_t_1d_Device_s_s gm60_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm51_arg, int64_t arg66, float arg67, float arg68, float arg69, float arg70)
{
    __gm__ fp8_e4m3fn_t* gm0 = gm0_arg.ptr;
    __gm__ uint8_t* gm1 = gm1_arg.ptr;
    __gm__ uint8_t* gm2 = gm2_arg.ptr;
    __gm__ uint8_t* gm3 = gm3_arg.ptr;
    __gm__ bfloat16_t* gm27 = gm27_arg.ptr;
    __gm__ bfloat16_t* gm28 = gm28_arg.ptr;
    __gm__ uint8_t* gm4 = gm4_arg.ptr;
    __gm__ uint8_t* gm5 = gm5_arg.ptr;
    __gm__ float* gm29 = gm29_arg.ptr;
    __gm__ float* gm30 = gm30_arg.ptr;
    __gm__ int64_t* gm31 = gm31_arg.ptr;
    __gm__ uint8_t* gm32 = gm32_arg.ptr;
    __gm__ float* gm6 = gm6_arg.ptr;
    __gm__ uint8_t* gm7 = gm7_arg.ptr;
    __gm__ fp8_e4m3fn_t* gm8 = gm8_arg.ptr;
    __gm__ uint8_t* gm52 = gm52_arg.ptr;
    __gm__ bfloat16_t* gm53 = gm53_arg.ptr;
    __gm__ bfloat16_t* gm33 = gm33_arg.ptr;
    __gm__ bfloat16_t* gm9 = gm9_arg.ptr;
    __gm__ uint8_t* gm10 = gm10_arg.ptr;
    __gm__ uint8_t* gm11 = gm11_arg.ptr;
    __gm__ bfloat16_t* gm12 = gm12_arg.ptr;
    __gm__ float* gm13 = gm13_arg.ptr;
    __gm__ uint8_t* gm14 = gm14_arg.ptr;
    __gm__ uint8_t* gm15 = gm15_arg.ptr;
    __gm__ float* gm34 = gm34_arg.ptr;
    __gm__ bfloat16_t* gm16 = gm16_arg.ptr;
    __gm__ bfloat16_t* gm17 = gm17_arg.ptr;
    __gm__ bfloat16_t* gm35 = gm35_arg.ptr;
    __gm__ float* gm36 = gm36_arg.ptr;
    __gm__ float* gm37 = gm37_arg.ptr;
    __gm__ bfloat16_t* gm18 = gm18_arg.ptr;
    __gm__ bfloat16_t* gm54 = gm54_arg.ptr;
    __gm__ uint8_t* gm55 = gm55_arg.ptr;
    __gm__ uint32_t* gm56 = gm56_arg.ptr;
    __gm__ int32_t* gm38 = gm38_arg.ptr;
    __gm__ int64_t* gm39 = gm39_arg.ptr;
    __gm__ uint8_t* gm40 = gm40_arg.ptr;
    __gm__ uint8_t* gm41 = gm41_arg.ptr;
    __gm__ uint8_t* gm57 = gm57_arg.ptr;
    __gm__ uint8_t* gm42 = gm42_arg.ptr;
    __gm__ bfloat16_t* gm19 = gm19_arg.ptr;
    __gm__ bfloat16_t* gm20 = gm20_arg.ptr;
    __gm__ float* gm21 = gm21_arg.ptr;
    __gm__ bfloat16_t* gm43 = gm43_arg.ptr;
    __gm__ int32_t* gm44 = gm44_arg.ptr;
    __gm__ float* gm45 = gm45_arg.ptr;
    __gm__ uint8_t* gm22 = gm22_arg.ptr;
    __gm__ uint8_t* gm23 = gm23_arg.ptr;
    __gm__ int32_t* gm24 = gm24_arg.ptr;
    __gm__ int64_t* gm46 = gm46_arg.ptr;
    __gm__ int32_t* gm25 = gm25_arg.ptr;
    __gm__ int32_t* gm26 = gm26_arg.ptr;
    __gm__ int32_t* gm47 = gm47_arg.ptr;
    __gm__ uint16_t* gm48 = gm48_arg.ptr;
    __gm__ uint16_t* gm58 = gm58_arg.ptr;
    __gm__ int32_t* gm49 = gm49_arg.ptr;
    __gm__ int32_t* gm50 = gm50_arg.ptr;
    __gm__ int32_t* gm59 = gm59_arg.ptr;
    __gm__ int32_t* gm60 = gm60_arg.ptr;
    __gm__ uint8_t* gm51 = gm51_arg.ptr;
    asc_init();
    asc_set_ctrl(0x1000000000000008ULL | (asc_get_ctrl() & (1ULL << 48)));  // reset CTRL like AscendC InitSocState
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
    asc_set_l0c2gm_config(0, 0, false);
    asc_set_l0c2gm_nz2nd(0, 0, 0);
    asc_set_l0c_copy_prequant(0);
    asc_set_l0c2gm_quant_post(0);
    asc_set_l0c2gm_relu_alpha(0);
    float ca_lrelu_alpha = 0.0f;
    asc_set_l0c2gm_lrelu_alpha(ca_lrelu_alpha);
    asc_set_l0c2gm_channel_para(0);
    asc_set_copy_pad_val(static_cast<uint32_t>(0));
    asc_set_ndim_pad_value(static_cast<uint32_t>(0));
    asc_set_gm2l1_pad(static_cast<uint32_t>(0));
    asc_set_l13d_padding(static_cast<uint64_t>(0));
    asc_set_l12l0_padding_val(static_cast<uint64_t>(0));

    __ubuf__ uint8_t* ub_storage2135 = shared_ca;
    __ubuf__ bfloat16_t* buf1978 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ bfloat16_t* buf1979 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 4096);
    __ubuf__ bfloat16_t* buf1980 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ bfloat16_t* buf1981 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 8192);
    __ubuf__ bfloat16_t* buf1982 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 16384);
    __ubuf__ bfloat16_t* buf1983 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 24576);
    __ubuf__ bfloat16_t* buf2047 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ bfloat16_t* buf2048 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 4096);
    __ubuf__ float* buf2049 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 8192);
    __ubuf__ float* buf2050 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 9728 + ca_m::kUbShiftSin);
    __ubuf__ bfloat16_t* buf2051 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 11264 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf2052 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 13824 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2053 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 16384 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2054 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 21504 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf2055 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 26624 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf2056 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 28160 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf2057 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 28416 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf2058 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 28672 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf2059 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 29696 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2060 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 30720 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2061 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 31232 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2062 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 31744 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2063 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 34048 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf2064 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 36096 + ca_m::kUbShiftBody);
    __ubuf__ uint16_t* buf2065 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 36672 + ca_m::kUbShiftBody);
    __ubuf__ uint16_t* buf2066 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 36800 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2067 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 37312 + ca_m::kUbShiftBody);
    __ubuf__ float* buf2068 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 41408 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf2069 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 41664 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf2070 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 42048 + ca_m::kUbShiftSf);
    __ubuf__ uint8_t* buf2071 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 42304 + ca_m::kUbShiftSf);
    __ubuf__ float* buf2072 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ float* buf2073 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 4096);
    __ubuf__ bfloat16_t* buf2074 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 8192);
    __ubuf__ float* buf2075 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 9216);
    __ubuf__ bfloat16_t* buf2076 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 11264);
    __ubuf__ bfloat16_t* buf2077 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ float* buf2078 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 1024);
    __ubuf__ float* buf2079 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 1536);
    __ubuf__ float* buf2080 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2048);
    __ubuf__ bfloat16_t* buf2081 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2560);
    __ubuf__ bfloat16_t* buf2082 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2816);
    __ubuf__ float* buf2083 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 3072);
    __ubuf__ float* buf2084 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 3584);
    __ubuf__ float* buf2085 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 4096);
    __ubuf__ float* buf2086 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 4608);
    __ubuf__ bfloat16_t* buf2087 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 5120);
    __ubuf__ uint16_t* buf2088 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 5376);
    __ubuf__ uint8_t* buf2089 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 5408);
    __ubuf__ uint8_t* buf2090 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 5472);
    __ubuf__ bfloat16_t* buf2091 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ bfloat16_t* buf2092 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 8192);
    __ubuf__ bfloat16_t* buf2093 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 16384);
    __ubuf__ bfloat16_t* buf2094 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 24576);
    __ubuf__ float* buf2095 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 32768);
    __ubuf__ bfloat16_t* buf2096 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 32896);
    __ubuf__ uint16_t* buf2097 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 32960);
    __ubuf__ uint16_t* buf2098 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 33216);
    __ubuf__ uint16_t* buf2099 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 33472);
    __ubuf__ uint16_t* buf2100 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 33728);
    __ubuf__ int32_t* buf2101 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ int32_t* buf2102 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2048);
    __ubuf__ int32_t* buf2103 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ int32_t* buf2104 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2048);
    __ubuf__ uint16_t* buf2105 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2080);
    __ubuf__ uint16_t* buf2106 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 34848);
    __ubuf__ uint16_t* buf2107 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 67616);
    __ubuf__ uint16_t* buf2108 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 100384);
    __ubuf__ uint16_t* buf2109 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ int32_t* buf2110 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 1024);
    __ubuf__ uint16_t* buf2111 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 3072);
    __ubuf__ uint16_t* buf2112 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 3072);
    __ubuf__ uint16_t* buf2113 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 35840);
    __ubuf__ uint16_t* buf2114 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 68608);
    __ubuf__ uint16_t* buf2115 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 101376);
    __ubuf__ uint16_t* buf2116 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 3072);
    __ubuf__ uint16_t* buf2117 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 35840);
    __ubuf__ uint16_t* buf2118 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 68608);
    __ubuf__ uint16_t* buf2119 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 101376);
    __ubuf__ uint16_t* buf2120 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 102400);
    __ubuf__ int32_t* buf2121 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 104448);
    __ubuf__ uint16_t* buf2122 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 108544);
    __ubuf__ uint64_t* buf2123 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 109568);
    __ubuf__ uint64_t* buf2124 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 109632);
    __ubuf__ uint64_t* buf2125 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 110144);
    __ubuf__ int32_t* buf2126 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 0);
    __ubuf__ int32_t* buf2127 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2048);
    __ubuf__ uint64_t* buf2128 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2080);
    __ubuf__ uint16_t* buf2129 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 2144);
    __ubuf__ int32_t* buf2130 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 10336);
    __ubuf__ uint16_t* buf2131 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 26720);
    __ubuf__ uint16_t* buf2132 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 34912);
    __ubuf__ uint16_t* buf2133 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 43104);
    __ubuf__ uint64_t* buf2134 = reinterpret_cast<__ubuf__ uint64_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub_storage2135) + 44128);
    __ca__ bfloat16_t* buf1984 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(8192);
    __cb__ bfloat16_t* buf1985 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(57344);
    __cc__ float* buf1986 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf1987 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __ca__ bfloat16_t* buf1988 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cb__ bfloat16_t* buf1989 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp4x2_e2m1_t* buf1990 = (__ca__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf1991 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf1992 = (__cc__ float*)(uintptr_t)(uint64_t)(32768);
    __cc__ float* buf1993 = (__cc__ float*)(uintptr_t)(uint64_t)(98304);
    __cc__ float* buf1994 = (__cc__ float*)(uintptr_t)(uint64_t)(65536);
    __cb__ fp4x2_e2m1_t* buf1995 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp4x2_e2m1_t* buf1996 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(8192);
    __cb__ fp4x2_e2m1_t* buf1997 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(24576);
    __cb__ fp4x2_e2m1_t* buf1998 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(16384);
    __cbuf__ fp8_e8m0_t* buf1999 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(37376);
    __cbuf__ fp8_e8m0_t* buf2000 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(37888);
    __cbuf__ fp8_e8m0_t* buf2001 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(38912);
    __cbuf__ fp8_e8m0_t* buf2002 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(38400);
    __cbuf__ fp4x2_e2m1_t* buf2003 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(4096);
    __cbuf__ fp4x2_e2m1_t* buf2004 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(12288);
    __cbuf__ fp4x2_e2m1_t* buf2005 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(28672);
    __cbuf__ fp4x2_e2m1_t* buf2006 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(20480);
    __cbuf__ fp8_e8m0_t* buf2007 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(36864);
    __cbuf__ fp4x2_e2m1_t* buf2008 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ bfloat16_t* buf2009 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(16384);
    __cbuf__ bfloat16_t* buf2010 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cb__ bfloat16_t* buf2011 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(32768);
    __cb__ bfloat16_t* buf2012 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ bfloat16_t* buf2013 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ca__ bfloat16_t* buf2014 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(16384);
    __ca__ bfloat16_t* buf2015 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ bfloat16_t* buf2016 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(163840);
    __cbuf__ bfloat16_t* buf2017 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(294912);
    __cbuf__ bfloat16_t* buf2018 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(229376);
    __cbuf__ fp8_e8m0_t* buf2019 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(185344);
    __cbuf__ fp8_e4m3fn_t* buf2020 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(21504);
    __cbuf__ fp8_e8m0_t* buf2021 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(20480);
    __cbuf__ fp8_e4m3fn_t* buf2022 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf2023 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(32768);
    __cb__ fp8_e4m3fn_t* buf2024 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf2025 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf2026 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf2027 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e8m0_t* buf2028 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(354304);
    __cbuf__ fp8_e4m3fn_t* buf2029 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(190464);
    __cc__ float* buf2030 = (__cc__ float*)(uintptr_t)(uint64_t)(8192);
    __cbuf__ bfloat16_t* buf2031 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(348672);
    __cbuf__ bfloat16_t* buf2032 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(338432);
    __cc__ float* buf2033 = (__cc__ float*)(uintptr_t)(uint64_t)(7168);
    __cbuf__ fp8_e8m0_t* buf2034 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(329216);
    __cbuf__ fp8_e8m0_t* buf2035 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(40960);
    __cbuf__ fp8_e4m3fn_t* buf2036 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf2037 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(28672);
    __cb__ fp8_e4m3fn_t* buf2038 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf2039 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf2040 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e4m3fn_t* buf2041 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(42496);
    __cbuf__ fp8_e4m3fn_t* buf2042 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(99840);
    __cbuf__ fp8_e4m3fn_t* buf2043 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(157184);
    __cbuf__ fp8_e4m3fn_t* buf2044 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(271872);
    __cbuf__ fp8_e4m3fn_t* buf2045 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(214528);
    __cc__ float* buf2046 = (__cc__ float*)(uintptr_t)(uint64_t)(0);

    if ASCEND_IS_AIC {
        int64_t s2136 = static_cast<int64_t>(block_idx);
        int64_t t2137 = s2136 % 2;
        int64_t t2138 = s2136 / 2;
        __cbuf__ fp8_e4m3fn_t* view_root2139 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2036) + 0);
        int64_t t2140 = t2137 * 2560;
        int64_t t2141 = t2140;
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(view_root2139 + 0), (__gm__ int8_t*)(gm0 + t2141), 5120, 0, kResM, 2560, 0, false);
        __cbuf__ fp8_e8m0_t* view_root2142 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2035) + 0);
        int64_t t2143 = t2137 * 10240;
        int64_t t2144 = (int64_t)((uint64_t)t2143 / (uint64_t)8);
        int64_t t2145 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm1) + (uint64_t)t2144);
        __gm__ fp8_e8m0_t* root2146 = (__gm__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(t2145);
        asc_lock(PIPE_MTE2, 1);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(40) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)(view_root2142 + 0), (__gm__ int16_t*)(root2146 + 0), 32, 0, 40, kResM, 0, false);
        asc_unlock(PIPE_MTE2, 1);
        __cbuf__ fp8_e8m0_t* view_root2147 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2034) + 0);
        int64_t t2148 = (int64_t)((uint64_t)s2136 * (uint64_t)71680);
        int64_t t2149 = (int64_t)((uint64_t)t2148 / (uint64_t)8);
        int64_t t2150 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm3) + (uint64_t)t2149);
        __gm__ fp8_e8m0_t* root2151 = (__gm__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(t2150);
        asc_lock(PIPE_MTE2, 7);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(40) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root2147 + 0), (__gm__ int16_t*)(root2151 + 0), 80, 4, 40, 112, 0, false);
        asc_unlock(PIPE_MTE2, 7);
        int64_t iter2152 = 16;
        int64_t iter2153 = 112;
        int64_t iter2154 = 7;
        int64_t iter2155 = 1;
        int64_t iter2156 = 0;
        #pragma unroll 5
        for (int64_t i2157 = 0; i2157 < 5; i2157 = (int64_t)((uint64_t)i2157 + (uint64_t)1)) {
            int64_t t2158 = (int64_t)((uint64_t)s2136 * (uint64_t)5);
            int64_t t2159 = (int64_t)((uint64_t)t2158 + (uint64_t)i2157);
            int64_t t2160 = (int64_t)((uint64_t)t2159 * (uint64_t)57344);
            bool cmp2161 = iter2156 == 3;
            int64_t sel2162 = cmp2161 ? reinterpret_cast<uint64_t>(buf2045) : reinterpret_cast<uint64_t>(buf2044);
            bool cmp2163 = iter2156 == 2;
            int64_t sel2164 = cmp2163 ? reinterpret_cast<uint64_t>(buf2043) : sel2162;
            bool cmp2165 = iter2156 == 1;
            int64_t sel2166 = cmp2165 ? reinterpret_cast<uint64_t>(buf2042) : sel2164;
            bool cmp2167 = iter2156 == 0;
            int64_t sel2168 = cmp2167 ? reinterpret_cast<uint64_t>(buf2041) : sel2166;
            int64_t sel2169 = cmp2161 ? 5 : 6;
            int64_t sel2170 = cmp2163 ? 4 : sel2169;
            int64_t sel2171 = cmp2165 ? 3 : sel2170;
            int64_t sel2172 = cmp2167 ? 2 : sel2171;
            int64_t t2173 = iter2156 + 1;
            int64_t t2174 = (int64_t)((uint64_t)t2173 % (uint64_t)5);
            __cbuf__ fp8_e4m3fn_t* selected_root2175 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel2168);
            asc_lock(PIPE_MTE2, sel2172);
            {
                asc_set_gm2l1_loop_size(1, 1);
                asc_set_gm2l1_loop1_stride(0, 0);
                asc_set_gm2l1_loop2_stride(0, 0);
                uint8_t dma_pad = static_cast<uint8_t>(0);
                asc_set_gm2l1_pad(static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&dma_pad)));
                asc_copy_gm2l1_align((__cbuf__ uint8_t*)((__cbuf__ uint8_t*)selected_root2175 + 0), (__gm__ uint8_t*)((__gm__ uint8_t*)gm2 + t2160), 1, 57344, 0, 0, false, static_cast<uint8_t>(4), (uint64_t)0, 57344);
                asc_set_gm2l1_loop_size(1, 1);
                asc_set_gm2l1_loop1_stride(0, 0);
                asc_set_gm2l1_loop2_stride(0, 0);
                asc_set_gm2l1_pad(static_cast<uint32_t>(0));
            }
            asc_unlock(PIPE_MTE2, sel2172);
            int64_t iter2176 = iter2152;
            int64_t iter2177 = iter2153;
            int64_t iter2178 = iter2154;
            int64_t iter2179 = iter2155;
            int64_t iter2180 = 0;
            #pragma unroll 2
            for (int64_t i2181 = 0; i2181 < 2; i2181 = (int64_t)((uint64_t)i2181 + (uint64_t)1)) {
                int64_t t2182 = i2157 * 2;
                int64_t t2183 = t2182 + i2181;
                bool cmp2184 = iter2180 == 0;
                int64_t sel2185 = cmp2184 ? reinterpret_cast<uint64_t>(buf2040) : reinterpret_cast<uint64_t>(buf2039);
                int64_t sel2186 = cmp2184 ? 8 : 9;
                int64_t t2187 = iter2180 + 1;
                int64_t t2188 = (int64_t)((uint64_t)t2187 % (uint64_t)2);
                int64_t sel2189 = cmp2184 ? reinterpret_cast<uint64_t>(buf2038) : reinterpret_cast<uint64_t>(buf2037);
                int64_t sel2190 = cmp2184 ? 10 : 11;
                __ca__ fp8_e4m3fn_t* selected_root2191 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel2185);
                int64_t t2192 = t2183 * 4096;
                int64_t t2193 = t2192;
                int64_t t2194 = t2183 * 8;
                int64_t t2195 = t2194;
                int64_t t2196 = t2195 * 512;
                int64_t t2197 = t2193 - t2196;
                int64_t t2198 = t2183 * 128;
                int64_t t2199 = (int64_t)((uint64_t)t2195 / (uint64_t)2);
                int64_t t2200 = t2199;
                int64_t t2201 = t2200 * 32;
                int64_t t2202 = t2198 - t2201;
                uint64_t selected_root2203 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root2191)) / 16;
                asc_lock(PIPE_MTE1, sel2186);
                asc_lock(PIPE_MTE1, 1);
                int32_t t2204 = (int32_t)t2194;
                asc_copy_l12l0a(selected_root2191 + 0, view_root2139 + t2197, 0, t2204, 1, 8, 1, 1);
                int64_t t2205 = t2202;
                int32_t t2206 = (int32_t)t2200;
                asc_copy_l12l0a_mx(selected_root2203, (__cbuf__ fp8_e8m0_t*)(view_root2142 + t2205), 0, t2206, 1, 4, 40, 4);
                asc_unlock(PIPE_MTE1, 1);
                asc_unlock(PIPE_MTE1, sel2186);
                __cb__ fp8_e4m3fn_t* selected_root2207 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel2189);
                int64_t t2208 = i2181 * 28672;
                int64_t t2209 = t2208;
                int64_t t2210 = i2181 * 8;
                int64_t t2211 = t2210;
                int64_t t2212 = t2211 * 3584;
                int64_t t2213 = t2209 - t2212;
                uint64_t selected_root2214 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root2207)) / 16;
                asc_lock(PIPE_MTE1, sel2190);
                asc_lock(PIPE_MTE1, sel2172);
                asc_lock(PIPE_MTE1, 7);
                int32_t t2215 = (int32_t)t2210;
                asc_copy_l12l0b(selected_root2207 + 0, selected_root2175 + t2213, 0, t2215, 7, 8, 7, 7);
                asc_copy_l12l0b_mx(selected_root2214, (__cbuf__ fp8_e8m0_t*)(view_root2147 + t2205), 0, t2206, 7, 4, 40, 4);
                asc_unlock(PIPE_MTE1, 7);
                asc_unlock(PIPE_MTE1, sel2172);
                asc_unlock(PIPE_MTE1, sel2190);
                bool cmp2216 = t2183 == 0;
                bool cmp2217 = t2183 == 9;
                int64_t sel2218 = cmp2217 ? 3 : 2;
                int32_t t2219 = (int32_t)sel2218;
                __cc__ float* selected_root2220 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf2046));
                if (cmp2216) {
                    asc_lock(PIPE_M, sel2186);
                    asc_lock(PIPE_M, sel2190);
                    asc_mmad_mx(selected_root2220 + 0, selected_root2191, selected_root2207, 16, 256, 112, t2219, true, false, true);
                    asc_unlock(PIPE_M, sel2190);
                    asc_unlock(PIPE_M, sel2186);
                } else {
                    asc_lock(PIPE_M, sel2186);
                    asc_lock(PIPE_M, sel2190);
                    asc_mmad_mx(selected_root2220 + 0, selected_root2191, selected_root2207, 16, 256, 112, t2219, true, false, false);
                    asc_unlock(PIPE_M, sel2190);
                    asc_unlock(PIPE_M, sel2186);
                }
                iter2176 = 16;
                iter2177 = 112;
                iter2178 = 7;
                iter2179 = 1;
                iter2180 = t2188;
            }
            iter2152 = iter2176;
            iter2153 = iter2177;
            iter2154 = iter2178;
            iter2155 = iter2179;
            iter2156 = t2174;
        }
        int64_t t2221 = t2137 * (ca_m::kM * 1792);
        int64_t t2222 = (int64_t)((uint64_t)t2138 * (uint64_t)112);
        int64_t t2223 = (int64_t)((uint64_t)t2221 + (uint64_t)t2222);
        int64_t t2224 = (int64_t)((uint64_t)t2223 * (uint64_t)4);
        int64_t t2225 = (int64_t)((uint64_t)t2224 / (uint64_t)32);
        int64_t t2226 = (int64_t)((uint64_t)t2225 * (uint64_t)8);
        __cc__ float* selected_root2227 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf2046));
        int32_t t2228 = (int32_t)iter2153;
        int64_t t2229 = t2226;
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2gm(gm6 + t2229, selected_root2227, t2228, kResM, 1792, 16, 0, 0, 3, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
        __cbuf__ bfloat16_t* view_root2230 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2032) + 0);
        int64_t t2231 = (int64_t)((uint64_t)t2138 * (uint64_t)320);
        asc_lock(PIPE_MTE2, 12);
        int64_t t2232 = t2231;
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz(view_root2230 + 0, gm9 + t2232, 10240, 0, kResM, 320, 0, false);
        asc_unlock(PIPE_MTE2, 12);
        __cbuf__ bfloat16_t* view_root2233 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2031) + 0);
        int64_t t2234 = t2137 * 16;
        int64_t t2235 = t2234;
        int64_t t2236 = (int64_t)((uint64_t)t2232 / (uint64_t)16);
        int64_t t2237 = t2236 * 512;
        int64_t t2238 = (int64_t)((uint64_t)t2235 / (uint64_t)16);
        int64_t t2239 = t2238 * 256;
        int64_t t2240 = t2237 + t2239;
        asc_lock(PIPE_MTE2, 13);
        asc_set_gm2l1_pad(static_cast<uint32_t>(0u));
        asc_copy_gm2l1_align(view_root2233 + 0, gm12 + t2240, 20, 512, 0, 0, false, 4, 1024, 512);
        asc_unlock(PIPE_MTE2, 13);
        #pragma unroll 2
        for (int64_t i2241 = 0; i2241 < 2; i2241 = (int64_t)((uint64_t)i2241 + (uint64_t)1)) {
            __ca__ bfloat16_t* view_root2242 = reinterpret_cast<__ca__ bfloat16_t*>(reinterpret_cast<__ca__ uint8_t*>(buf1984) + 0);
            int64_t t2243 = i2241 * 2560;
            int64_t t2244 = t2243;
            int64_t t2245 = i2241 * 10;
            int64_t t2246 = t2245;
            int64_t t2247 = t2246 * 256;
            int64_t t2248 = t2244 - t2247;
            asc_lock(PIPE_MTE1, 14);
            asc_lock(PIPE_MTE1, 12);
            int32_t t2249 = (int32_t)t2245;
            asc_copy_l12l0a(view_root2242 + 0, view_root2230 + t2248, 0, t2249, 1, 10, 1, 1);
            asc_unlock(PIPE_MTE1, 12);
            asc_unlock(PIPE_MTE1, 14);
            __cb__ bfloat16_t* view_root2250 = reinterpret_cast<__cb__ bfloat16_t*>(reinterpret_cast<__cb__ uint8_t*>(buf1985) + 0);
            asc_lock(PIPE_MTE1, 15);
            asc_lock(PIPE_MTE1, 13);
            asc_copy_l12l0b(view_root2250 + 0, view_root2233 + t2248, 0, t2249, 1, 10, 1, 1);
            asc_unlock(PIPE_MTE1, 13);
            asc_unlock(PIPE_MTE1, 15);
            bool cmp2251 = i2241 == 0;
            bool cmp2252 = i2241 == 1;
            int64_t sel2253 = cmp2252 ? 3 : 2;
            int32_t t2254 = (int32_t)sel2253;
            __cc__ float* selected_root2255 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf2033));
            if (cmp2251) {
                asc_lock(PIPE_M, 14);
                asc_lock(PIPE_M, 15);
                asc_mmad(selected_root2255 + 0, view_root2242, view_root2250, 16, 160, 16, t2254, true, false, true);
                asc_unlock(PIPE_M, 15);
                asc_unlock(PIPE_M, 14);
            } else {
                asc_lock(PIPE_M, 14);
                asc_lock(PIPE_M, 15);
                asc_mmad(selected_root2255 + 0, view_root2242, view_root2250, 16, 160, 16, t2254, true, false, false);
                asc_unlock(PIPE_M, 15);
                asc_unlock(PIPE_M, 14);
            }
        }
        int64_t t2256 = (int64_t)((uint64_t)t2138 * (uint64_t)(ca_m::kM * 32));
        int64_t t2257 = t2256;
        int64_t t2258 = t2257 + t2235;
        __cc__ float* selected_root2259 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf2033));
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2gm(gm13 + t2258, selected_root2259, 16, kResM, 32, 16, 0, 0, 3, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(8, 0));
        asc_sync_block_wait(PIPE_FIX, 8);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(8, 2));
        asc_sync();
        int64_t t2260 = (int64_t)((uint64_t)s2136 * (uint64_t)163840);
        {
            asc_set_gm2l1_loop_size(1, 1);
            asc_set_gm2l1_loop1_stride(0, 0);
            asc_set_gm2l1_loop2_stride(0, 0);
            uint8_t dma_pad = static_cast<uint8_t>(0);
            asc_set_gm2l1_pad(static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&dma_pad)));
            asc_copy_gm2l1_align((__cbuf__ uint8_t*)((__cbuf__ uint8_t*)buf2029 + 0), (__gm__ uint8_t*)((__gm__ uint8_t*)gm10 + t2260), 1, 163840, 0, 0, false, static_cast<uint8_t>(4), (uint64_t)0, 163840);
            asc_set_gm2l1_loop_size(1, 1);
            asc_set_gm2l1_loop1_stride(0, 0);
            asc_set_gm2l1_loop2_stride(0, 0);
            asc_set_gm2l1_pad(static_cast<uint32_t>(0));
        }
        int64_t t2261 = (int64_t)((uint64_t)s2136 * (uint64_t)5120);
        __cbuf__ fp8_e8m0_t* view_root2262 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2028) + 0);
        __gm__ fp8_e8m0_t* view_root2263 = reinterpret_cast<__gm__ fp8_e8m0_t*>(reinterpret_cast<__gm__ uint8_t*>(gm11) + 0);
        int64_t t2264 = t2261;
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(20) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root2262 + 0), (__gm__ int16_t*)(view_root2263 + t2264), 40, 4, 20, 128, 0, false);
        asc_sync_block_wait(PIPE_S, 9);
        __cbuf__ fp8_e4m3fn_t* view_root2265 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2022) + 0);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(view_root2265 + 0), (__gm__ int8_t*)(gm8 + 0), 1280, 0, kResM, 1280, 0, false);
        __cbuf__ fp8_e8m0_t* view_root2266 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2021) + 0);
        asc_lock(PIPE_MTE2, 1);
        __gm__ fp8_e8m0_t* view_root2267 = reinterpret_cast<__gm__ fp8_e8m0_t*>(reinterpret_cast<__gm__ uint8_t*>(gm7) + 0);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(20) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root2266 + 0), (__gm__ int16_t*)(view_root2267 + 0), 64, 0, 20, kResM, 0, false);
        asc_unlock(PIPE_MTE2, 1);
        int64_t iter2270 = 0;
        #pragma unroll 5
        for (int64_t i2271 = 0; i2271 < 5; i2271 = (int64_t)((uint64_t)i2271 + (uint64_t)1)) {
            bool cmp2272 = iter2270 == 0;
            int64_t sel2273 = cmp2272 ? reinterpret_cast<uint64_t>(buf2026) : reinterpret_cast<uint64_t>(buf2025);
            int64_t sel2274 = cmp2272 ? 4 : 5;
            int64_t t2275 = iter2270 + 1;
            int64_t t2276 = (int64_t)((uint64_t)t2275 % (uint64_t)2);
            int64_t sel2277 = cmp2272 ? reinterpret_cast<uint64_t>(buf2024) : reinterpret_cast<uint64_t>(buf2023);
            int64_t sel2278 = cmp2272 ? 6 : 7;
            __ca__ fp8_e4m3fn_t* selected_root2279 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel2273);
            int64_t t2280 = i2271 * 4096;
            int64_t t2281 = t2280;
            int64_t t2282 = i2271 * 8;
            int64_t t2283 = t2282;
            int64_t t2284 = t2283 * 512;
            int64_t t2285 = t2281 - t2284;
            int64_t t2286 = i2271 * 128;
            int64_t t2287 = (int64_t)((uint64_t)t2283 / (uint64_t)2);
            int64_t t2288 = t2287;
            int64_t t2289 = t2288 * 32;
            int64_t t2290 = t2286 - t2289;
            uint64_t selected_root2291 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root2279)) / 16;
            asc_lock(PIPE_MTE1, sel2274);
            asc_lock(PIPE_MTE1, 1);
            int32_t t2292 = (int32_t)t2282;
            asc_copy_l12l0a(selected_root2279 + 0, view_root2265 + t2285, 0, t2292, 1, 8, 1, 1);
            int64_t t2293 = t2290;
            int32_t t2294 = (int32_t)t2288;
            asc_copy_l12l0a_mx(selected_root2291, (__cbuf__ fp8_e8m0_t*)(view_root2266 + t2293), 0, t2294, 1, 4, 20, 4);
            asc_unlock(PIPE_MTE1, 1);
            asc_unlock(PIPE_MTE1, sel2274);
            __cb__ fp8_e4m3fn_t* selected_root2295 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel2277);
            __cbuf__ fp8_e4m3fn_t* view_root2296 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2029) + 0);
            int64_t t2297 = i2271 * 32768;
            int64_t t2298 = t2297;
            int64_t t2299 = t2283 * 4096;
            int64_t t2300 = t2298 - t2299;
            uint64_t selected_root2301 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root2295)) / 16;
            asc_lock(PIPE_MTE1, sel2278);
            asc_copy_l12l0b(selected_root2295 + 0, view_root2296 + t2300, 0, t2292, 8, 8, 8, 8);
            asc_copy_l12l0b_mx(selected_root2301, (__cbuf__ fp8_e8m0_t*)(view_root2262 + t2293), 0, t2294, 8, 4, 20, 4);
            asc_unlock(PIPE_MTE1, sel2278);
            bool cmp2302 = i2271 == 0;
            bool cmp2303 = i2271 == 4;
            int64_t sel2304 = cmp2303 ? 3 : 2;
            int32_t t2305 = (int32_t)sel2304;
            __cc__ float* selected_root2306 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf2030));
            if (cmp2302) {
                asc_lock(PIPE_M, sel2274);
                asc_lock(PIPE_M, sel2278);
                asc_mmad_mx(selected_root2306 + 0, selected_root2279, selected_root2295, 16, 256, 128, t2305, true, false, true);
                asc_unlock(PIPE_M, sel2278);
                asc_unlock(PIPE_M, sel2274);
            } else {
                asc_lock(PIPE_M, sel2274);
                asc_lock(PIPE_M, sel2278);
                asc_mmad_mx(selected_root2306 + 0, selected_root2279, selected_root2295, 16, 256, 128, t2305, true, false, false);
                asc_unlock(PIPE_M, sel2278);
                asc_unlock(PIPE_M, sel2274);
            }
            iter2270 = t2276;
        }
        __ubuf__ bfloat16_t* view_root2307 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1978) + 0);
        __cc__ float* selected_root2308 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf2030));
        asc_sync_intra_wait(PIPE_FIX, 0);
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2ub((__ubuf__ bfloat16_t*)view_root2307 + 0, selected_root2308, 128, 16, 128, 16, 0, static_cast<bool>(0), 0, 3, QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
        asc_sync_intra_arrive(PIPE_FIX, 0);
        asc_sync();
        asc_set_mmad_direction_n();
        int64_t t2348 = (int64_t)((uint64_t)s2136 + (uint64_t)16);
        int64_t t2349 = t2348 % 32;
        int64_t t2350 = t2349 * 32;
        __cbuf__ bfloat16_t* view_root2351 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2013) + 0);
        asc_lock(PIPE_MTE2, 0);
        set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
        asc_copy_gm2l1_nd2nz(view_root2351 + 0, gm19 + 0, 10240, 0, kResM, 5120, 0, false);
        asc_unlock(PIPE_MTE2, 0);
        int64_t iter2352 = 0;
        #pragma unroll 5
        for (int64_t i2353 = 0; i2353 < 5; i2353 = (int64_t)((uint64_t)i2353 + (uint64_t)1)) {
            bool cmp2354 = iter2352 == 1;
            int64_t sel2355 = cmp2354 ? reinterpret_cast<uint64_t>(buf2018) : reinterpret_cast<uint64_t>(buf2017);
            bool cmp2356 = iter2352 == 0;
            int64_t sel2357 = cmp2356 ? reinterpret_cast<uint64_t>(buf2016) : sel2355;
            int64_t sel2358 = cmp2354 ? 2 : 3;
            int64_t sel2359 = cmp2356 ? 1 : sel2358;
            int64_t t2360 = iter2352 + 1;
            int64_t t2361 = (int64_t)((uint64_t)t2360 % (uint64_t)3);
            __cbuf__ bfloat16_t* selected_root2362 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(sel2357);
            int64_t t2363 = (int64_t)((uint64_t)s2136 * (uint64_t)10240);
            int64_t t2364 = i2353 * 64;
            int64_t t2365 = (int64_t)((uint64_t)t2363 + (uint64_t)t2364);
            int64_t t2366 = (int64_t)((uint64_t)t2365 * (uint64_t)16);
            asc_lock(PIPE_MTE2, sel2359);
            int64_t t2367 = t2366;
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(32) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(selected_root2362 + 0, gm20 + t2367, 10240, 4, 32, 1024, 0, false);
            asc_unlock(PIPE_MTE2, sel2359);
            int64_t iter2368 = 0;
            #pragma unroll 2
            for (int64_t i2369 = 0; i2369 < 2; i2369 = (int64_t)((uint64_t)i2369 + (uint64_t)1)) {
                int64_t t2370 = i2353 * 2;
                int64_t t2371 = t2370 + i2369;
                bool cmp2372 = iter2368 == 0;
                int64_t sel2373 = cmp2372 ? reinterpret_cast<uint64_t>(buf2015) : reinterpret_cast<uint64_t>(buf2014);
                int64_t sel2374 = cmp2372 ? 4 : 5;
                int64_t t2375 = iter2368 + 1;
                int64_t t2376 = (int64_t)((uint64_t)t2375 % (uint64_t)2);
                __ca__ bfloat16_t* selected_root2377 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(sel2373);
                int64_t t2378 = t2371 * 8192;
                int64_t t2379 = t2378;
                int64_t t2380 = t2371 * 32;
                int64_t t2381 = t2380;
                int64_t t2382 = t2381 * 256;
                int64_t t2383 = t2379 - t2382;
                asc_lock(PIPE_MTE1, sel2374);
                asc_lock(PIPE_MTE1, 0);
                int32_t t2384 = (int32_t)t2380;
                asc_copy_l12l0a(selected_root2377 + 0, view_root2351 + t2383, 0, t2384, 1, 32, 1, 1);
                asc_unlock(PIPE_MTE1, 0);
                asc_unlock(PIPE_MTE1, sel2374);
                int64_t sel2385 = cmp2372 ? reinterpret_cast<uint64_t>(buf2012) : reinterpret_cast<uint64_t>(buf2011);
                int64_t sel2386 = cmp2372 ? 6 : 7;
                __cb__ bfloat16_t* selected_root2387 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(sel2385);
                int64_t t2388 = i2369 * 16384;
                int64_t t2389 = t2388;
                int64_t t2390 = i2369 * 32;
                int64_t t2391 = t2390;
                int64_t t2392 = t2391 * 512;
                int64_t t2393 = t2389 - t2392;
                asc_lock(PIPE_MTE1, sel2386);
                asc_lock(PIPE_MTE1, sel2359);
                int32_t t2394 = (int32_t)t2390;
                asc_copy_l12l0b(selected_root2387 + 0, selected_root2362 + t2393, 0, t2394, 2, 32, 2, 2);
                asc_unlock(PIPE_MTE1, sel2359);
                asc_unlock(PIPE_MTE1, sel2386);
                bool cmp2395 = t2371 == 0;
                bool cmp2396 = t2371 == 9;
                int64_t sel2397 = cmp2396 ? 3 : 2;
                int32_t t2398 = (int32_t)sel2397;
                __cc__ float* view_root2399 = reinterpret_cast<__cc__ float*>(reinterpret_cast<__cc__ uint8_t*>(buf1986) + 0);
                if (cmp2395) {
                    asc_lock(PIPE_M, sel2374);
                    asc_lock(PIPE_M, sel2386);
                    asc_mmad(view_root2399 + 0, selected_root2377, selected_root2387, 16, 512, 32, t2398, true, false, true);
                    asc_unlock(PIPE_M, sel2386);
                    asc_unlock(PIPE_M, sel2374);
                } else {
                    asc_lock(PIPE_M, sel2374);
                    asc_lock(PIPE_M, sel2386);
                    asc_mmad(view_root2399 + 0, selected_root2377, selected_root2387, 16, 512, 32, t2398, true, false, false);
                    asc_unlock(PIPE_M, sel2386);
                    asc_unlock(PIPE_M, sel2374);
                }
                iter2368 = t2376;
            }
            iter2352 = t2361;
        }
        int64_t t2400 = (int64_t)((uint64_t)t2350 / (uint64_t)32);
        int64_t t2401 = (int64_t)((uint64_t)t2400 * (uint64_t)32);
        __cc__ float* view_root2402 = reinterpret_cast<__cc__ float*>(reinterpret_cast<__cc__ uint8_t*>(buf1986) + 0);
        int64_t t2403 = t2401;
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        ca_prim::asc_copy_l0c2gm(gm21 + t2403, view_root2402, 32, kResM, 1024, 16, 0, 0, 3, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(10, 0));
        asc_sync_block_wait(PIPE_FIX, 10);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(10, 2));
        asc_sync();
        bool cmp2404 = s2136 < 2;
        if (cmp2404) {
            asc_set_mmad_direction_n();
            __cbuf__ bfloat16_t* view_root2405 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2009) + 0);
            int64_t t2406 = (int64_t)((uint64_t)s2136 * (uint64_t)32768);
            int64_t t2407 = t2406;
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(64) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(view_root2405 + 0, gm17 + t2407, 1024, 0, 64, 512, 0, false);
            asc_sync_block_wait(PIPE_S, 13);
            __cbuf__ bfloat16_t* view_root2408 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf2010) + 0);
            asc_lock(PIPE_MTE2, 8);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(view_root2408 + 0, gm16 + 0, 1024, 0, kResM, 512, 0, false);
            asc_unlock(PIPE_MTE2, 8);
            __ca__ bfloat16_t* view_root2409 = reinterpret_cast<__ca__ bfloat16_t*>(reinterpret_cast<__ca__ uint8_t*>(buf1988) + 0);
            asc_lock(PIPE_MTE1, 8);
            asc_copy_l12l0a(view_root2409 + 0, view_root2408 + 0, 0, 0, 1, 32, 1, 1);
            asc_unlock(PIPE_MTE1, 8);
            __cb__ bfloat16_t* view_root2410 = reinterpret_cast<__cb__ bfloat16_t*>(reinterpret_cast<__cb__ uint8_t*>(buf1989) + 0);
            asc_lock(PIPE_MTE1, 11);
            asc_copy_l12l0b(view_root2410 + 0, view_root2405 + 0, 0, 0, 4, 32, 4, 4);
            asc_unlock(PIPE_MTE1, 11);
            __cc__ float* view_root2411 = reinterpret_cast<__cc__ float*>(reinterpret_cast<__cc__ uint8_t*>(buf1987) + 0);
            asc_lock(PIPE_M, 11);
            asc_mmad(view_root2411 + 0, view_root2409, view_root2410, 16, 512, 64, 3, true, false, true);
            asc_unlock(PIPE_M, 11);
            int64_t t2412 = (int64_t)((uint64_t)s2136 * (uint64_t)64);
            int64_t t2413 = t2412;
            asc_set_l0c2gm_nz2nd(1, 0, 0);
            ca_prim::asc_copy_l0c2gm(gm18 + t2413, view_root2411, 64, kResM, 128, 16, 0, 0, 3, QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
        } else {
            asc_sync_block_wait(PIPE_S, 13);
        }
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(12, 0));
        asc_sync_block_wait(PIPE_FIX, 12);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(12, 2));
        asc_sync();
        asc_sync_block_wait(PIPE_S, 0);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(1, 0));
        asc_sync_block_wait(PIPE_S, 1);
        ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(2, 2));
        int32_t ld2414 = gm26[0];
        if (ld2414 > 512 && my_rank < kResM) {
            int32_t n_tiles = (ld2414 + 127) / 128;
            ca_tp8::tp8_score_aic_1tok<1>(
                s2136, my_rank, n_tiles, ld2414,
                gm14, gm15, gm22, gm22_arg.stride[0], gm23, gm23_arg.stride[0], gm24,
                buf2008, buf2007,
                buf2003, buf2004, buf2006, buf2005,
                buf1999, buf2000, buf2002, buf2001,
                buf1990,
                buf1995, buf1996, buf1998, buf1997,
                buf1991, buf1992, buf1994, buf1993,
                buf1980, buf1981, buf1982, buf1983);
        }
        asc_sync();
        asc_sync_intra_wait(PIPE_FIX, 0);
        asc_sync_intra_wait(PIPE_FIX, 16);
    }

    if ASCEND_IS_AIV {
        asc_sync_intra_arrive(PIPE_V, 0);
        int64_t s2553 = static_cast<int64_t>(block_idx);
        int64_t s2554 = asc_get_sub_block_id();
        int64_t s2555 = static_cast<int64_t>(asc_get_ctrl());
        int64_t t2556 = s2555 & -1153202979583557633;
        asc_set_ctrl(static_cast<uint64_t>(t2556));
        bool cmp2557 = s2554 == 0;
        int64_t t2558 = s2553 % 4;
        bool cmp2559 = t2558 == 3;
        bool sel2560 = cmp2557 ? true : cmp2559;
        if (sel2560) {
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2049 + 0), (__gm__ float*)((__gm__ uint8_t*)gm29 + 0), 1, static_cast<int64_t>(ca_m::kM * 256), 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2050 + 0), (__gm__ float*)((__gm__ uint8_t*)gm30 + 0), 1, static_cast<int64_t>(ca_m::kM * 256), 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
        }
        bool cmp2561 = s2553 < ca_m::kM;
        bool sel2562 = cmp2557 ? cmp2561 : false;
        int64_t t2563 = (int64_t)(uint8_t)sel2562;
        {
            ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf2052 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm27 + 0), t2563, 2560, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        bool cmp2564 = s2554 == 1;
        bool sel2565 = cmp2564 ? cmp2561 : false;
        if (sel2565) {
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf2059 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm28 + 0), 1, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            int64_t t2566 = (int64_t)((uint64_t)s2553 * (uint64_t)256);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2060 + 0), (__gm__ float*)((__gm__ uint8_t*)gm29 + t2566), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2061 + 0), (__gm__ float*)((__gm__ uint8_t*)gm30 + t2566), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
        }
        asc_sync();
        asc_sync_block_wait(PIPE_S, 8);
        if (sel2562) {
            int64_t t2567 = (int64_t)((uint64_t)s2553 * (uint64_t)7168);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2053 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2567), 1, 5120, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            int64_t t2568 = (int64_t)((uint64_t)s2553 + (uint64_t)ca_m::kM);
            int64_t t2569 = (int64_t)((uint64_t)t2568 * (uint64_t)7168);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2054 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2569), 1, 5120, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            asc_sync();
            dsv41_w9_ca_2_v1_kernel_vf0((__ubuf__ float*)buf2053, (__ubuf__ float*)buf2054, arg67, (__ubuf__ bfloat16_t*)buf2052, (__ubuf__ bfloat16_t*)buf2051, (__ubuf__ uint8_t*)buf2057, (__ubuf__ uint8_t*)buf2055, (__ubuf__ uint8_t*)buf2056);
            asc_sync();
            int64_t t2570 = (int64_t)((uint64_t)s2553 * (uint64_t)10240);
            int64_t t2571 = (int64_t)((uint64_t)t2570 / (uint64_t)8);
            int64_t t2572 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm8) + (uint64_t)t2571);
            __gm__ fp8_e4m3fn_t* root2573 = (__gm__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(t2572);
            __ubuf__ fp8_e4m3fn_t* view_root2574 = reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2055) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ fp8_e4m3fn_t*)root2573 + 0, (__ubuf__ fp8_e4m3fn_t*)view_root2574 + 0, 1, 1280, static_cast<uint8_t>(0), (uint64_t)0, 0);
            int64_t t2575 = (int64_t)((uint64_t)s2553 * (uint64_t)512);
            int64_t t2576 = (int64_t)((uint64_t)t2575 / (uint64_t)8);
            int64_t t2577 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm7) + (uint64_t)t2576);
            __gm__ uint8_t* root2578 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t2577);
            __ubuf__ uint8_t* view_root2579 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2056) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root2578 + 0, (__ubuf__ uint8_t*)view_root2579 + 0, 1, 64, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(9, 0));
        asc_sync_block_wait(PIPE_MTE3, 9);
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(9, 2));
        if (sel2565) {
            int64_t t2580 = s2553;
            __gm__ int64_t* ptr2581 = (__gm__ int64_t*)(&gm31[t2580]);
            int64_t load_dev2582 = (int64_t)asc_load_dev((__gm__ uint64_t*)(ptr2581));
            bool cmp2583 = load_dev2582 >= 0;
            if (cmp2583) {
                int64_t t2584 = (int64_t)((uint64_t)s2553 * (uint64_t)1792);
                int64_t t2585 = (int64_t)((uint64_t)t2584 + (uint64_t)1280);
                int64_t t2586 = (int64_t)((uint64_t)t2585 * (uint64_t)4);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2062 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2586), 1, 2048, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                int64_t t2587 = (int64_t)((uint64_t)s2553 + (uint64_t)ca_m::kM);
                int64_t t2588 = (int64_t)((uint64_t)t2587 * (uint64_t)1792);
                int64_t t2589 = (int64_t)((uint64_t)t2588 + (uint64_t)1280);
                int64_t t2590 = (int64_t)((uint64_t)t2589 * (uint64_t)4);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2063 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2590), 1, 2048, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                asc_sync();
                __ubuf__ uint16_t* view_root2591 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2064) + 0);
                dsv41_w9_ca_2_v1_kernel_vf1((__ubuf__ float*)buf2062, (__ubuf__ float*)buf2063, arg68, (__ubuf__ bfloat16_t*)buf2059, (__ubuf__ bfloat16_t*)buf2058, (__ubuf__ float*)buf2060, (__ubuf__ float*)buf2061, (__ubuf__ uint16_t*)buf2066, (__ubuf__ uint16_t*)buf2065, (__ubuf__ uint8_t*)buf2064, (__ubuf__ uint16_t*)view_root2591);
                asc_sync();
                int64_t t2592 = (int64_t)((uint64_t)load_dev2582 * (uint64_t)17);
                int64_t t2593 = load_dev2582 / 128;
                int64_t t2594 = (int64_t)((uint64_t)t2593 * (uint64_t)arg61);
                int64_t t2595 = (int64_t)((uint64_t)t2592 + (uint64_t)t2594);
                int64_t t2596 = (int64_t)((uint64_t)t2595 * (uint64_t)256);
                int64_t t2597 = (int64_t)((uint64_t)t2596 / (uint64_t)8);
                int64_t t2598 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm32) + (uint64_t)t2597);
                __gm__ uint8_t* root2599 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t2598);
                __ubuf__ uint8_t* view_root2600 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2064) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root2599 + 0, (__ubuf__ uint8_t*)view_root2600 + 0, 1, 544, static_cast<uint8_t>(0), (uint64_t)0, 0);
                asc_sync_pipe(PIPE_MTE3);
            }
        }
        bool cmp2601 = s2553 >= 8;
        bool cmp2602 = s2553 < 8 + (ca_m::kM / 2);
        bool sel2603 = cmp2601 ? cmp2602 : false;
        bool sel2604 = cmp2564 ? sel2603 : false;
        if (sel2604) {
            int64_t t2605 = (int64_t)((uint64_t)s2553 - (uint64_t)8);
            int64_t t2606 = (int64_t)((uint64_t)t2605 * (uint64_t)256);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2067 + 0), (__gm__ float*)((__gm__ uint8_t*)gm13 + t2606), 16, 256, 0, 0, false, static_cast<uint8_t>(0), static_cast<uint64_t>(ca_m::kM * 128), 256);
            }
            asc_sync();
            dsv41_w9_ca_2_v1_kernel_vf2((__ubuf__ float*)buf2067, (__ubuf__ float*)buf2068);
            asc_sync();
            int64_t t2607 = (int64_t)((uint64_t)t2605 * (uint64_t)2048);
            int64_t t2608 = (int64_t)((uint64_t)t2607 / (uint64_t)8);
            int64_t t2609 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm34) + (uint64_t)t2608);
            __gm__ float* root2610 = (__gm__ float*)(uintptr_t)(uint64_t)(t2609);
            __ubuf__ float* view_root2611 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2068) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ float*)root2610 + 0, (__ubuf__ float*)view_root2611 + 0, 1, 256, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        if (cmp2557) {
            asc_sync_intra_wait(PIPE_V, 0);
            if (my_rank < kResM) {
                ca_tp8::vf_rope_fp4_1tok(
                    (__ubuf__ bfloat16_t*)buf2047, (__ubuf__ float*)buf2050, (__ubuf__ float*)buf2049,
                    (__ubuf__ uint8_t*)buf2069, (__ubuf__ uint8_t*)buf2070, my_rank);
                asc_sync_intra_arrive(PIPE_V, 0);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                ca_prim::ca_copy_ub2gm_align(
                    gm14 + static_cast<int64_t>(my_rank) * 2048 + s2553 * 64,
                    (__ubuf__ uint8_t*)buf2069 + (my_rank & 1) * 64,
                    1, 64, static_cast<uint8_t>(0), 0, 0);
                uint32_t sf_u32 = reinterpret_cast<__ubuf__ uint32_t*>(buf2070)[my_rank & 1];
                reinterpret_cast<__ubuf__ uint32_t*>(buf2071)[0] = sf_u32;
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
                ca_prim::ca_copy_ub2gm_align(
                    gm15 + static_cast<int64_t>(my_rank) * 128 + s2553 * 4,
                    (__ubuf__ uint8_t*)buf2071,
                    1, 4, static_cast<uint8_t>(0), 0, 0);
            } else {
                asc_sync_intra_arrive(PIPE_V, 0);
            }
        }
        asc_set_ctrl(static_cast<uint64_t>(s2555));
        asc_sync();
        int64_t t2628 = (int64_t)((uint64_t)s2553 * (uint64_t)2);
        int64_t t2629 = (int64_t)((uint64_t)t2628 + (uint64_t)s2554);
        int64_t t2630 = t2629 % 8;
        __gm__ int32_t* ptr2631 = (__gm__ int32_t*)(&gm44[0]);
        int32_t load_dev2632 = asc_load_dev(ptr2631);
        int64_t t2633 = (int64_t)load_dev2632;
        __gm__ int32_t* ptr2634 = (__gm__ int32_t*)(&gm44[1]);
        int32_t load_dev2635 = asc_load_dev(ptr2634);
        int64_t t2636 = (int64_t)load_dev2635;
        __gm__ int32_t* ptr2637 = (__gm__ int32_t*)(&gm44[3]);
        int32_t load_dev2638 = asc_load_dev(ptr2637);
        int64_t t2639 = (int64_t)load_dev2638;
        __gm__ int32_t* ptr2640 = (__gm__ int32_t*)(&gm44[4]);
        int32_t load_dev2641 = asc_load_dev(ptr2640);
        int64_t t2642 = (int64_t)load_dev2641;
        int64_t t2643 = (int64_t)((uint64_t)t2633 + (uint64_t)t2630);
        int64_t t2644 = (int64_t)((uint64_t)t2643 - (uint64_t)t2639);
        bool cmp2645 = t2642 > 0;
        bool ifr2646;
        if (cmp2645) {
            int64_t dim2647 = gm45_arg.shape[0];
            int64_t t2648 = dim2647 % 32;
            bool cmp2649 = t2648 != 0;
            bool cmp2650 = t2648 < 0;
            bool t2651 = cmp2649 & cmp2650;
            int64_t t2652 = dim2647 / 32;
            int64_t t2653 = (int64_t)(uint8_t)t2651;
            int64_t t2654 = (int64_t)((uint64_t)t2652 - (uint64_t)t2653);
            bool cmp2655 = t2642 < t2654;
            bool cmp2656 = t2630 >= t2639;
            int64_t t2657 = (int64_t)((uint64_t)t2639 + (uint64_t)t2636);
            bool cmp2658 = t2630 < t2657;
            bool sel2659 = cmp2656 ? cmp2658 : false;
            bool sel2660 = cmp2655 ? sel2659 : false;
            ifr2646 = sel2660;
        } else {
            ifr2646 = false;
        }
        bool cmp2661 = t2629 < ca_m::kM;
        if (cmp2661) {
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf2074 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm43 + 0), 1, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            bool ifr2662;
            if (ifr2646) {
                int64_t t2663 = t2644 % 2;
                bool cmp2664 = t2663 != 0;
                bool cmp2665 = t2663 < 0;
                bool t2666 = cmp2664 & cmp2665;
                int64_t sel2667 = t2666 ? 2 : 0;
                int64_t t2668 = t2663 + sel2667;
                bool cmp2669 = t2668 == 1;
                bool cmp2670 = t2630 == t2639;
                bool sel2671 = cmp2669 ? cmp2670 : false;
                ifr2662 = sel2671;
            } else {
                ifr2662 = false;
            }
            if (ifr2662) {
                int64_t t2672 = (int64_t)((uint64_t)t2642 * (uint64_t)32);
                int64_t t2673 = (int64_t)((uint64_t)t2644 - (uint64_t)1);
                int64_t t2674 = t2673 % 32;
                bool cmp2675 = t2674 != 0;
                bool cmp2676 = t2674 < 0;
                bool t2677 = cmp2675 & cmp2676;
                int64_t sel2678 = t2677 ? 32 : 0;
                int64_t t2679 = t2674 + sel2678;
                int64_t t2680 = (int64_t)((uint64_t)t2672 + (uint64_t)t2679);
                int64_t t2681 = (int64_t)((uint64_t)t2680 * (uint64_t)4096);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2073 + 0), (__gm__ float*)((__gm__ uint8_t*)gm45 + t2681), 1, 4096, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
            }
        }
        asc_sync_block_wait(PIPE_S, 10);
        bool cmp2682 = t2629 >= 8;
        bool cmp2683 = t2629 < 8 + ca_m::kM;
        bool sel2684 = cmp2683 ? ifr2646 : false;
        bool sel2685 = cmp2682 ? sel2684 : false;
        if (sel2685) {
            int64_t t2686 = t2630 * 4096;
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2072 + 0), (__gm__ float*)((__gm__ uint8_t*)gm21 + t2686), 1, 4096, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            asc_sync();
            int64_t t2687 = (int64_t)((uint64_t)t2642 * (uint64_t)32);
            int64_t t2688 = t2644 % 32;
            bool cmp2689 = t2688 != 0;
            bool cmp2690 = t2688 < 0;
            bool t2691 = cmp2689 & cmp2690;
            int64_t sel2692 = t2691 ? 32 : 0;
            int64_t t2693 = t2688 + sel2692;
            int64_t t2694 = (int64_t)((uint64_t)t2687 + (uint64_t)t2693);
            int64_t t2695 = (int64_t)((uint64_t)t2694 * (uint64_t)32768);
            int64_t t2696 = (int64_t)((uint64_t)t2695 / (uint64_t)8);
            int64_t t2697 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm45) + (uint64_t)t2696);
            __gm__ float* root2698 = (__gm__ float*)(uintptr_t)(uint64_t)(t2697);
            __ubuf__ float* view_root2699 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2072) + 0);
            asc_lock(PIPE_MTE3, 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ float*)root2698 + 0, (__ubuf__ float*)view_root2699 + 0, 1, 4096, static_cast<uint8_t>(0), (uint64_t)0, 0);
            asc_unlock(PIPE_MTE3, 0);
        }
        if (cmp2661) {
            int64_t t2700 = t2644 % 2;
            bool cmp2701 = t2700 != 0;
            bool cmp2702 = t2700 < 0;
            bool t2703 = cmp2701 & cmp2702;
            int64_t sel2704 = t2703 ? 2 : 0;
            int64_t t2705 = t2700 + sel2704;
            bool cmp2706 = t2705 == 1;
            bool sel2707 = ifr2646 ? cmp2706 : false;
            if (sel2707) {
                int64_t t2708 = t2630 * 4096;
                asc_lock(PIPE_MTE2, 0);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2072 + 0), (__gm__ float*)((__gm__ uint8_t*)gm21 + t2708), 1, 4096, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                asc_unlock(PIPE_MTE2, 0);
                bool cmp2709 = t2630 > t2639;
                int64_t t2710 = t2630 - 1;
                int64_t t2711 = t2710 * 4096;
                int64_t t2712 = (int64_t)(uint8_t)cmp2709;
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2073 + 0), (__gm__ float*)((__gm__ uint8_t*)gm21 + t2711), t2712, 4096, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                asc_sync();
                dsv41_w9_ca_2_v1_kernel_vf5((__ubuf__ float*)buf2073, (__ubuf__ float*)buf2072, (__ubuf__ float*)buf2075, arg70, (__ubuf__ bfloat16_t*)buf2074, (__ubuf__ bfloat16_t*)buf2076);
            } else {
                asc_sync();
                dsv41_w9_ca_2_v1_kernel_vf6((__ubuf__ bfloat16_t*)buf2074, (__ubuf__ bfloat16_t*)buf2076);
            }
            asc_sync();
            int64_t t2713 = t2630 * 8192;
            int64_t t2714 = (int64_t)((uint64_t)t2713 / (uint64_t)8);
            int64_t t2715 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm16) + (uint64_t)t2714);
            __gm__ bfloat16_t* root2716 = (__gm__ bfloat16_t*)(uintptr_t)(uint64_t)(t2715);
            __ubuf__ bfloat16_t* view_root2717 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2076) + 0);
            ca_prim::ca_copy_ub2gm_align((__gm__ bfloat16_t*)root2716 + 0, (__ubuf__ bfloat16_t*)view_root2717 + 0, 1, 1024, static_cast<uint8_t>(0), (uint64_t)0, 0);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(13, 0));
        asc_sync_block_wait(PIPE_MTE3, 13);
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(13, 2));
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(14, 0));
        asc_sync_block_wait(PIPE_S, 14);
        bool sel2718 = cmp2561 ? cmp2564 : false;
        if (sel2718) {
            int64_t t2719 = s2553;
            int64_t ld2720 = gm39[t2719];
            bool cmp2721 = ld2720 >= 0;
            if (cmp2721) {
                int64_t t2722 = (int64_t)((uint64_t)s2553 * (uint64_t)1024);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf2077 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm16 + t2722), 1, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                int64_t t2723 = (int64_t)((uint64_t)s2553 * (uint64_t)256);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2079 + 0), (__gm__ float*)((__gm__ uint8_t*)gm36 + t2723), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2080 + 0), (__gm__ float*)((__gm__ uint8_t*)gm37 + t2723), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                asc_sync();
                dsv41_w9_ca_2_v1_kernel_vf7((__ubuf__ bfloat16_t*)buf2077, (__ubuf__ float*)buf2078, (__ubuf__ float*)buf2079, (__ubuf__ float*)buf2080);
                asc_sync();
                int64_t t2724 = (int64_t)((uint64_t)ld2720 * (uint64_t)8192);
                int64_t t2725 = (int64_t)((uint64_t)t2724 / (uint64_t)8);
                int64_t t2726 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm42) + (uint64_t)t2725);
                __gm__ bfloat16_t* root2727 = (__gm__ bfloat16_t*)(uintptr_t)(uint64_t)(t2726);
                __ubuf__ bfloat16_t* view_root2728 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2077) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ bfloat16_t*)root2727 + 0, (__ubuf__ bfloat16_t*)view_root2728 + 0, 1, 1024, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
        }
        asc_sync_block_wait(PIPE_S, 12);
        bool sel2729 = cmp2561 ? cmp2557 : false;
        if (sel2729) {
            int64_t t2730 = (int64_t)((uint64_t)s2553 * (uint64_t)256);
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf2081 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm18 + t2730), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf2082 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm35 + 0), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2085 + 0), (__gm__ float*)((__gm__ uint8_t*)gm36 + t2730), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2086 + 0), (__gm__ float*)((__gm__ uint8_t*)gm37 + t2730), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2085 + 256), (__gm__ float*)((__gm__ uint8_t*)gm36 + t2730), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf2086 + 256), (__gm__ float*)((__gm__ uint8_t*)gm37 + t2730), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            asc_sync();
            dsv41_w9_ca_2_v1_kernel_vf8((__ubuf__ bfloat16_t*)buf2081, (__ubuf__ bfloat16_t*)buf2082, (__ubuf__ float*)buf2083, (__ubuf__ float*)buf2084, arg69, (__ubuf__ float*)buf2085, (__ubuf__ float*)buf2086, (__ubuf__ bfloat16_t*)buf2087);
            asc_sync();
            dsv41_w9_ca_2_v1_kernel_vf9((__ubuf__ bfloat16_t*)buf2087, (__ubuf__ uint16_t*)buf2088, (__ubuf__ uint8_t*)buf2090, (__ubuf__ uint8_t*)buf2089);
            asc_sync();
            int64_t t2731 = s2553;
            int64_t t2732 = t2731 * 2;
            int32_t ld2733 = gm38[t2732];
            int64_t t2734 = (int64_t)ld2733;
            int64_t t2735 = t2732 + 1;
            int32_t ld2736 = gm38[t2735];
            int64_t t2737 = (int64_t)ld2736;
            bool cmp2738 = t2734 >= 0;
            bool cmp2739 = t2737 >= 0;
            bool sel2740 = cmp2738 ? cmp2739 : false;
            if (sel2740) {
                asc_sync();
                int64_t t2741 = (int64_t)((uint64_t)t2734 * (uint64_t)arg62);
                int64_t t2742 = (int64_t)((uint64_t)t2737 * (uint64_t)64);
                int64_t t2743 = (int64_t)((uint64_t)t2741 + (uint64_t)t2742);
                int64_t t2744 = (int64_t)((uint64_t)t2743 * (uint64_t)8);
                int64_t t2745 = (int64_t)((uint64_t)t2744 / (uint64_t)8);
                int64_t t2746 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm40) + (uint64_t)t2745);
                __gm__ uint8_t* root2747 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t2746);
                __ubuf__ uint8_t* view_root2748 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2089) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root2747 + 0, (__ubuf__ uint8_t*)view_root2748 + 0, 1, 64, static_cast<uint8_t>(0), (uint64_t)0, 0);
                int64_t t2749 = (int64_t)((uint64_t)t2734 * (uint64_t)arg63);
                int64_t t2750 = (int64_t)((uint64_t)t2737 * (uint64_t)4);
                int64_t t2751 = (int64_t)((uint64_t)t2749 + (uint64_t)t2750);
                __ubuf__ uint32_t* view_root2752 = reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf2090) + 0);
                uint32_t ld2753 = view_root2752[0];
                int32_t scalar2754 = (int32_t)ld2753;
                __gm__ uint32_t* view_root2755 = reinterpret_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ uint8_t*>(gm41) + 0);
                int64_t t2756 = (int64_t)((uint64_t)t2751 * (uint64_t)8);
                int64_t t2757 = t2756;
                int64_t t2758 = (int64_t)((uint64_t)t2757 / (uint64_t)32);
                __gm__ uint32_t* ptr2759 = (__gm__ uint32_t*)(&view_root2755[t2758]);
                uint32_t scalar2760 = (uint32_t)scalar2754;
                asc_store_dev(ptr2759, scalar2760);
            }
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(0, 2));
        ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(1, 0));
        asc_sync_block_wait(PIPE_S, 1);
        asc_sync_block_wait(PIPE_S, 2);
        int32_t ld2761 = gm26[0];
        int32_t ld2762 = gm25[1];
        int32_t ca2_res = gm47[0];
        const int64_t wid = s2553 * 2 + s2554;
        if (ld2761 <= 512) {
            if (wid < ca_m::kM) {
                int32_t vis = ca_tp8::vis_ratio2(ld2761, ca2_res, ld2762, gm46, static_cast<int32_t>(wid));
                asc_lock(PIPE_V, 0);
                dsv41_w9_ca_2_v1_kernel_vf12(vis, (__ubuf__ int32_t*)buf2101, (__ubuf__ int32_t*)buf2102);
                asc_unlock(PIPE_V, 0);
                asc_lock(PIPE_MTE3, 0);
                ca_prim::ca_copy_ub2gm_align(gm49 + wid * 512, (__ubuf__ int32_t*)buf2101, 1, 2048, static_cast<uint8_t>(0), 0, 0);
                asc_unlock(PIPE_MTE3, 0);
                ca_prim::ca_copy_ub2gm_align(gm50 + wid, (__ubuf__ int32_t*)buf2102, 1, 4, static_cast<uint8_t>(0), 0, 0);
            }
        } else if (my_rank < kResM) {
            int32_t n_tiles = (ld2761 + 127) / 128;
            int32_t vis = ca_tp8::vis_ratio2(ld2761, ca2_res, ld2762, gm46, my_rank);
            ca_tp8::tp8_score_aiv_1tok<true, false>(
                shared_ca, s2553, s2554, my_rank, n_tiles, vis,
                gm34, gm48, nullptr);
            ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(5, 0));
            asc_sync_block_wait(PIPE_MTE2, 5);
            asc_sync();
            ca_tp8::tp8_select_and_exchange<2, false>(
                shared_ca, peer_ptrs, local_base, my_rank, wid,
                ld2761, ca2_res, ld2762, gm46,
                gm48, gm48_arg.stride[0], nullptr,
                gm49, gm50, nullptr, nullptr);
        } else {
            ca_tp8::tp8_recv_worker<2>(
                shared_ca, local_base, my_rank, wid,
                gm49, gm50, ld2761, ca2_res, ld2762, gm46);
        }
    }
}
}

__aicore__ __attribute__((noinline)) void w9_run2(
__ubuf__ uint8_t* shared_ca, const __gm__ uint64_t* packet,
const __gm__ uint64_t* peer_ptrs, uint64_t local_base, int32_t my_rank) {
    ca2::run(shared_ca, peer_ptrs, local_base, my_rank,
        {reinterpret_cast<decltype(ca2::KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss{}.ptr)>(packet[0])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[1])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[2])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_3d_Device_sss_sss{}.ptr)>(packet[3])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[4])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[5])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[6])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[7])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[8])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[9])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[10])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ds_ss{}.ptr)>(packet[11]), {static_cast<int64_t>(packet[12])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_3d_Device_sss_sss{}.ptr)>(packet[13])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[14])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss{}.ptr)>(packet[15])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[16])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[17])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[18])},
        static_cast<int64_t>(packet[19]),
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[22])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[23])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[24])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss{}.ptr)>(packet[25])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[26])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[27])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[28])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[29])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[30])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[31])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[32])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[33])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[34])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[35])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[36])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[37])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint32_t_1d_Device_s_s{}.ptr)>(packet[38])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[39])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[40])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[41]), {static_cast<int64_t>(packet[42])}, {static_cast<int64_t>(packet[43])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[44]), {static_cast<int64_t>(packet[45])}, {static_cast<int64_t>(packet[46])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[47]), {static_cast<int64_t>(packet[48])}, {static_cast<int64_t>(packet[49])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[50]), {static_cast<int64_t>(packet[51])}, {static_cast<int64_t>(packet[52])}},
        static_cast<int64_t>(packet[53]),
        static_cast<int64_t>(packet[54]),
        static_cast<int64_t>(packet[55]),
        static_cast<int64_t>(packet[56]),
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[58])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[59])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[60])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[61])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[63])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_float_2d_Device_ds_ss{}.ptr)>(packet[64]), {static_cast<int64_t>(packet[65])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[66]), {static_cast<int64_t>(packet[67])}, {static_cast<int64_t>(packet[68])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[69]), {static_cast<int64_t>(packet[70])}, {static_cast<int64_t>(packet[71])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_2d_Device_sd_ds{}.ptr)>(packet[72]), {static_cast<int64_t>(packet[73])}, {static_cast<int64_t>(packet[74])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[75])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[76])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[77])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[78])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint16_t_2d_Device_sd_ds{}.ptr)>(packet[79]), {static_cast<int64_t>(packet[80])}, {static_cast<int64_t>(packet[81])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint16_t_2d_Device_sd_ds{}.ptr)>(packet[82]), {static_cast<int64_t>(packet[83])}, {static_cast<int64_t>(packet[84])}},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[85])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[86])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[87])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[88])},
        {reinterpret_cast<decltype(ca2::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[89])},
        static_cast<int64_t>(packet[90]),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[20])),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[21])),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[57])),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[62]))
    );
}

namespace ca3 {




__aicore__ inline uint16_t ca_get_ffts_config(uint16_t flagId, uint16_t mode)
{
    constexpr uint16_t SYNC_MODE_SHIFT_VALUE = 4;
    constexpr uint16_t SYNC_FLAG_SHIFT_VALUE = 8;
    return 0x1 + ((mode & 0x3) << SYNC_MODE_SHIFT_VALUE) + ((flagId & 0xf) << SYNC_FLAG_SHIFT_VALUE);
}

struct KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss {
    __gm__ fp8_e4m3fn_t* ptr;
};

struct KernelArgTensor_uint8_t_1d_Device_s_s {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_uint8_t_3d_Device_sss_sss {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_bfloat16_t_1d_Device_s_s {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ss_ss {
    __gm__ uint8_t* ptr;
};

struct KernelArgTensor_float_2d_Device_ss_ss {
    __gm__ float* ptr;
};

struct KernelArgTensor_int64_t_1d_Device_s_s {
    __gm__ int64_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ds_ss {
    __gm__ uint8_t* ptr;
    int64_t shape[1];
};

struct KernelArgTensor_float_3d_Device_sss_sss {
    __gm__ float* ptr;
};

struct KernelArgTensor_bfloat16_t_2d_Device_ss_ss {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss {
    __gm__ bfloat16_t* ptr;
};

struct KernelArgTensor_uint8_t_2d_Device_ds_ds {
    __gm__ uint8_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

struct KernelArgTensor_int32_t_2d_Device_sd_ds {
    __gm__ int32_t* ptr;
    int64_t shape[1];
    int64_t stride[1];
};

struct KernelArgTensor_int32_t_1d_Device_s_s {
    __gm__ int32_t* ptr;
};

struct KernelArgTensor_int32_t_2d_Device_ss_ss {
    __gm__ int32_t* ptr;
};

struct KernelArgTensor_uint16_t_2d_Device_ss_ss {
    __gm__ uint16_t* ptr;
};

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf3(int32_t arg312, __ubuf__ int32_t* buf313, __ubuf__ int32_t* buf314)
{
    vector_bool vmask;
    vector_bool mask315 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i316 = 0; i316 < 8; i316 = (int32_t)((uint32_t)i316 + (uint32_t)1)) {
        int32_t t317 = i316 * 64;
        vector_int32_t v318;
        asc_arange(v318, t317);
        vector_int32_t v319;
        asc_duplicate_scalar(v319, -1, mask315);
        vector_bool m320;
        asc_lt_scalar(m320, v318, arg312, mask315);
        vector_int32_t v321;
        asc_select(v321, v318, v319, m320);
        int32_t t322 = t317;
        asc_storealign(buf313 + t322, v321, mask315);
    }
    for (int32_t i323 = 0; i323 < 1; i323 = (int32_t)((uint32_t)i323 + (uint32_t)1)) {
        vector_int32_t v324;
        asc_duplicate_scalar(v324, arg312, mask315);
        asc_storealign_1st(buf314 + 0, v324);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf4(__ubuf__ float* buf325, __ubuf__ float* buf326, float arg327, __ubuf__ bfloat16_t* buf328, __ubuf__ bfloat16_t* buf329, __ubuf__ uint8_t* buf330, __ubuf__ uint8_t* buf331, __ubuf__ uint8_t* buf332)
{
    vector_bool vmask;
    bfloat16_t c333 = __builtin_bit_cast(bfloat16_t, (uint16_t)14546);
    float c334 = 0.5f;
    float c335 = -1.0f;
    float c336 = 1.0f;
    float c337 = 7.81250012E-4f;
    float c338 = 0.0f;
    vector_bool mask339 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask340 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask341 = asc_create_mask_b8(PAT_ALL);
    vector_bool mask342 = asc_create_mask_b16(PAT_VL8);
    vector_float v343;
    asc_duplicate_scalar(v343, c338);
    vector_float iter344 = v343;
    #pragma unroll 5
    for (int32_t i345 = 0; i345 < 1280; i345 = (int32_t)((uint32_t)i345 + (uint32_t)64)) {
        int32_t t346 = i345;
        vector_float v347;
        asc_loadalign(v347, buf325 + t346);
        vector_float v348;
        asc_loadalign(v348, buf326 + t346);
        vector_float v349;
        asc_add(v349, v347, v348, mask339);
        vector_bfloat16_t v350;
        asc_float2bfloat16_rn(v350, v349, mask339, ASC_POSITION_EVEN);
        vector_float v351;
        asc_bfloat162float(v351, *(vector_bfloat16_t*)&v350, mask339
);
        asc_storealign(buf325 + t346, v351, mask339);
        vector_float v352;
        asc_mul(v352, v351, v351, mask339);
        vector_float v353;
        asc_add(v353, iter344, v352, mask339);
        iter344 = v353;
    }
    vector_float v354;
    asc_reduce_sum(v354, iter344, mask339);
    vector_float v355;
    asc_mul_scalar(v355, v354, c337, mask339);
    vector_float v356;
    asc_add_scalar(v356, v355, arg327, mask339);
    vector_float v357;
    asc_duplicate_scalar(v357, c336);
    vector_float v358;
    asc_sqrt(v358, v356, mask339);
    vector_float v359;
    asc_div(v359, v357, v358, mask339);
    vector_float v360;
    asc_mul(v360, v359, v359, mask339);
    vector_float v361;
    asc_mul_scalar(v361, v360, c335, mask339);
    asc_mula(v361, v359, v359, mask339);
    vector_float v362;
    asc_mul_scalar(v362, v356, c335, mask339);
    asc_mula(v357, v362, v360, mask339);
    asc_mula(v357, v362, v361, mask339);
    vector_float v363;
    asc_mul_scalar(v363, v359, c334, mask339);
    asc_mula(v359, v363, v357, mask339);
    vector_float v364;
    asc_duplicate(v364, v359, mask339);
    asc_mem_bar(VST_VLD);
    #pragma unroll 5
    for (int32_t i365 = 0; i365 < 1280; i365 = (int32_t)((uint32_t)i365 + (uint32_t)64)) {
        int32_t t366 = i365;
        vector_float v367;
        asc_loadalign(v367, buf325 + t366);
        vector_float v368;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v368, (__ubuf__ bfloat16_t*) (buf328 + t366));
        vector_float v369;
        asc_bfloat162float(v369, *(vector_bfloat16_t*)&v368, mask339
);
        vector_float v370;
        asc_mul(v370, v367, v364, mask339);
        vector_float v371;
        asc_mul(v371, v370, v369, mask339);
        vector_bfloat16_t v372;
        asc_float2bfloat16_rn(v372, v371, mask339, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf329 + t366), *(vector_uint32_t*)&v372, mask339);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v373;
    asc_duplicate_scalar(v373, 32767, mask340);
    vector_uint16_t v374;
    asc_duplicate_scalar(v374, 31, mask340);
    vector_uint16_t v375;
    asc_duplicate_scalar(v375, 8, mask340);
    vector_uint16_t v376;
    asc_duplicate_scalar(v376, 254, mask340);
    vector_bfloat16_t v377;
    asc_duplicate_scalar(v377, c333, mask340);
    #pragma unroll 5
    for (int32_t i378 = 0; i378 < 5; i378 = (int32_t)((uint32_t)i378 + (uint32_t)1)) {
        int32_t t379 = i378 * 256;
        int32_t t380 = t379;
        vector_bfloat16_t v381;
        vector_bfloat16_t v382;
        asc_loadalign_deintlv(v381, v382, (__ubuf__ bfloat16_t*)(buf329 + t380));
        vector_uint16_t &r383 = (vector_uint16_t &)v381;
        vector_uint16_t v384;
        asc_and(v384, r383, v373, mask340);
        vector_uint16_t &r385 = (vector_uint16_t &)v382;
        vector_uint16_t v386;
        asc_and(v386, r385, v373, mask340);
        vector_uint16_t v387;
        asc_max(v387, v384, v386, mask340);
        vector_uint16_t v388;
        asc_reduce_max_datablock(v388, v387, mask340);
        vector_uint16_t &r389 = (vector_uint16_t &)v377;
        vector_uint16_t v390;
        asc_max(v390, v388, r389, mask340);
        vector_uint16_t v391;
        asc_add(v391, v390, v374, mask340);
        vector_uint16_t v392;
        asc_shiftright_scalar(v392, v391, 7, mask340);
        vector_uint16_t v393;
        asc_sub(v393, v392, v375, mask340);
        vector_uint16_t v394;
        asc_sub(v394, v376, v393, mask340);
        vector_uint16_t v395;
        asc_shiftleft_scalar(v395, v394, 7, mask340);
        int32_t t396 = i378 * 32;
        int32_t t397 = t396;
        asc_storealign_pack((__ubuf__ uint16_t*)(buf330 + t397), *(vector_uint16_t*)&v393, mask342);
        vector_uint16_t v398;
        asc_arange(*(vector_int16_t*)&v398, static_cast<int16_t>(0));
        vector_uint16_t v399;
        asc_shiftright_scalar(v399, v398, 4, mask340);
        vector_uint16_t v400;
        asc_gather(v400, v395, v399);
        vector_bfloat16_t &r401 = (vector_bfloat16_t &)v400;
        vector_bfloat16_t v402;
        asc_mul(v402, v381, r401, mask340);
        vector_bfloat16_t v403;
        asc_mul(v403, v382, r401, mask340);
        vector_float v404;
        asc_bfloat162float(v404, *(vector_bfloat16_t*)&v402, mask340
);
        vector_fp8_e4m3fn_t v405;
        asc_float2e4m3_rn_sat(v405, v404, mask339
);
        vector_float v406;
        asc_bfloat162float(v406, *(vector_bfloat16_t*)&v403, mask340
);
        vector_fp8_e4m3fn_t v407;
        asc_float2e4m3_rn_sat_v2(v407, v406, mask339);
        vector_float v408;
        asc_bfloat162float_v2(v408, v402, mask340
);
        vector_fp8_e4m3fn_t v409;
        asc_float2e4m3_rn_sat_v3(v409, v408, mask339);
        vector_float v410;
        asc_bfloat162float_v2(v410, v403, mask340
);
        vector_fp8_e4m3fn_t v411;
        asc_float2e4m3_rn_sat_v4(v411, v410, mask339);
        vector_uint8_t &r412 = (vector_uint8_t &)v405;
        vector_uint8_t &r413 = (vector_uint8_t &)v407;
        vector_uint8_t v414;
        asc_or(v414, r412, r413, mask341);
        vector_uint8_t &r415 = (vector_uint8_t &)v409;
        vector_uint8_t &r416 = (vector_uint8_t &)v411;
        vector_uint8_t v417;
        asc_or(v417, r415, r416, mask341);
        vector_uint8_t v418;
        asc_or(v418, v414, v417, mask341);
        asc_storealign(buf331 + t380, v418, mask341);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i419 = 0; i419 < 1; i419 = (int32_t)((uint32_t)i419 + (uint32_t)1)) {
        vector_uint8_t v420;
        asc_loadalign(v420, buf330 + 0);
        vector_uint8_t v421;
        asc_arange(*(vector_int8_t*)&v421, static_cast<int8_t>(0));
        vector_uint8_t v422;
        asc_duplicate_scalar(v422, 56, mask341);
        vector_uint8_t v423;
        asc_and(v423, v421, v422, mask341);
        vector_uint8_t v424;
        asc_shiftleft_scalar(v424, v423, 2, mask341);
        vector_uint8_t v425;
        asc_duplicate_scalar(v425, 7, mask341);
        vector_uint8_t v426;
        asc_and(v426, v421, v425, mask341);
        vector_uint8_t v427;
        asc_or(v427, v424, v426, mask341);
        vector_uint8_t v428;
        asc_gather(v428, v420, v427);
        asc_storealign(buf332 + 0, v428, mask341);
    }
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf5(__ubuf__ float* buf429, __ubuf__ float* buf430, float arg431, __ubuf__ bfloat16_t* buf432, __ubuf__ bfloat16_t* buf433, __ubuf__ float* buf434, __ubuf__ float* buf435, __ubuf__ uint16_t* buf436, __ubuf__ uint16_t* buf437, __ubuf__ uint8_t* buf438, __ubuf__ uint16_t* buf439)
{
    vector_bool vmask;
    bfloat16_t c440 = __builtin_bit_cast(bfloat16_t, (uint16_t)14546);
    float c441 = 0.5f;
    float c442 = -1.0f;
    float c443 = 1.0f;
    float c444 = 0.001953125f;
    float c445 = 0.0f;
    vector_bool mask446 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask447 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask448 = asc_create_mask_b16(PAT_VL16);
    vector_bool mask449 = asc_create_mask_b8(PAT_ALL);
    vector_float v450;
    asc_duplicate_scalar(v450, c445);
    vector_float iter451 = v450;
    #pragma unroll 8
    for (int32_t i452 = 0; i452 < 512; i452 = (int32_t)((uint32_t)i452 + (uint32_t)64)) {
        int32_t t453 = i452;
        vector_float v454;
        asc_loadalign(v454, buf429 + t453);
        vector_float v455;
        asc_loadalign(v455, buf430 + t453);
        vector_float v456;
        asc_add(v456, v454, v455, mask446);
        vector_bfloat16_t v457;
        asc_float2bfloat16_rn(v457, v456, mask446, ASC_POSITION_EVEN);
        vector_float v458;
        asc_bfloat162float(v458, *(vector_bfloat16_t*)&v457, mask446
);
        asc_storealign(buf429 + t453, v458, mask446);
        vector_float v459;
        asc_mul(v459, v458, v458, mask446);
        vector_float v460;
        asc_add(v460, iter451, v459, mask446);
        iter451 = v460;
    }
    vector_float v461;
    asc_reduce_sum(v461, iter451, mask446);
    vector_float v462;
    asc_mul_scalar(v462, v461, c444, mask446);
    vector_float v463;
    asc_add_scalar(v463, v462, arg431, mask446);
    vector_float v464;
    asc_duplicate_scalar(v464, c443);
    vector_float v465;
    asc_sqrt(v465, v463, mask446);
    vector_float v466;
    asc_div(v466, v464, v465, mask446);
    vector_float v467;
    asc_mul(v467, v466, v466, mask446);
    vector_float v468;
    asc_mul_scalar(v468, v467, c442, mask446);
    asc_mula(v468, v466, v466, mask446);
    vector_float v469;
    asc_mul_scalar(v469, v463, c442, mask446);
    asc_mula(v464, v469, v467, mask446);
    asc_mula(v464, v469, v468, mask446);
    vector_float v470;
    asc_mul_scalar(v470, v466, c441, mask446);
    asc_mula(v466, v470, v464, mask446);
    vector_float v471;
    asc_duplicate(v471, v466, mask446);
    asc_mem_bar(VST_VLD);
    #pragma unroll 8
    for (int32_t i472 = 0; i472 < 512; i472 = (int32_t)((uint32_t)i472 + (uint32_t)64)) {
        int32_t t473 = i472;
        vector_float v474;
        asc_loadalign(v474, buf429 + t473);
        vector_float v475;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v475, (__ubuf__ bfloat16_t*) (buf432 + t473));
        vector_float v476;
        asc_bfloat162float(v476, *(vector_bfloat16_t*)&v475, mask446
);
        vector_float v477;
        asc_mul(v477, v474, v471, mask446);
        vector_float v478;
        asc_mul(v478, v477, v476, mask446);
        vector_bfloat16_t v479;
        asc_float2bfloat16_rn(v479, v478, mask446, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf433 + t473), *(vector_uint32_t*)&v479, mask446);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i480 = 0; i480 < 1; i480 = (int32_t)((uint32_t)i480 + (uint32_t)1)) {
        vector_float v481;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v481, (__ubuf__ bfloat16_t*) (buf433 + 448));
        vector_float v482;
        asc_bfloat162float(v482, *(vector_bfloat16_t*)&v481, mask446
);
        asc_storealign(buf429 + 448, v482, mask446);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i483 = 0; i483 < 1; i483 = (int32_t)((uint32_t)i483 + (uint32_t)1)) {
        vector_float v484;
        vector_float v485;
        asc_loadalign_deintlv(v484, v485, (__ubuf__ float*)(buf429 + 448));
        vector_float v486;
        vector_float v487;
        asc_loadalign_deintlv(v486, v487, (__ubuf__ float*)(buf434 + 0));
        vector_float v488;
        vector_float v489;
        asc_loadalign_deintlv(v488, v489, (__ubuf__ float*)(buf435 + 0));
        vector_float v490;
        asc_mul(v490, v484, v486, mask446);
        vector_float v491;
        asc_mul(v491, v485, v488, mask446);
        vector_float v492;
        asc_sub(v492, v490, v491, mask446);
        vector_float v493;
        asc_mul(v493, v485, v486, mask446);
        vector_float v494;
        asc_mul(v494, v484, v488, mask446);
        vector_float v495;
        asc_add(v495, v493, v494, mask446);
        vector_float v496;
        vector_float v497;
        asc_intlv(v496, v497, v492, v495);
        vector_bfloat16_t v498;
        asc_float2bfloat16_rn(v498, v496, mask446, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf433 + 448), *(vector_uint32_t*)&v498, mask446);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v499;
    asc_duplicate_scalar(v499, 32767, mask447);
    vector_uint16_t v500;
    asc_duplicate_scalar(v500, 31, mask447);
    vector_uint16_t v501;
    asc_duplicate_scalar(v501, 8, mask447);
    vector_uint16_t v502;
    asc_duplicate_scalar(v502, 254, mask447);
    vector_bfloat16_t v503;
    asc_duplicate_scalar(v503, c440, mask447);
    #pragma unroll 2
    for (int32_t i504 = 0; i504 < 2; i504 = (int32_t)((uint32_t)i504 + (uint32_t)1)) {
        int32_t t505 = i504 * 256;
        int32_t t506 = t505;
        vector_bfloat16_t v507;
        vector_bfloat16_t v508;
        asc_loadalign_deintlv(v507, v508, (__ubuf__ bfloat16_t*)(buf433 + t506));
        vector_uint16_t &r509 = (vector_uint16_t &)v507;
        vector_uint16_t v510;
        asc_and(v510, r509, v499, mask447);
        vector_uint16_t &r511 = (vector_uint16_t &)v508;
        vector_uint16_t v512;
        asc_and(v512, r511, v499, mask447);
        vector_uint16_t v513;
        asc_max(v513, v510, v512, mask447);
        vector_uint16_t v514;
        asc_reduce_max_datablock(v514, v513, mask447);
        vector_uint16_t &r515 = (vector_uint16_t &)v503;
        vector_uint16_t v516;
        asc_max(v516, v514, r515, mask447);
        vector_uint16_t v517;
        asc_add(v517, v516, v500, mask447);
        vector_uint16_t v518;
        asc_shiftright_scalar(v518, v517, 7, mask447);
        vector_uint16_t v519;
        asc_sub(v519, v518, v501, mask447);
        vector_uint16_t v520;
        asc_shiftleft_scalar(v520, v519, 7, mask447);
        vector_uint16_t v521;
        vector_uint16_t v522;
        asc_intlv(v521, v522, v520, v520);
        int32_t t523 = i504 * 16;
        int32_t t524 = t523;
        asc_storealign(buf436 + t524, v521, mask448);
        vector_uint16_t v525;
        asc_sub(v525, v502, v519, mask447);
        vector_uint16_t v526;
        asc_shiftleft_scalar(v526, v525, 7, mask447);
        asc_storealign(buf437 + t524, v526, mask448);
    }
    asc_mem_bar(VST_VLD);
    #pragma unroll 2
    for (int32_t i527 = 0; i527 < 2; i527 = (int32_t)((uint32_t)i527 + (uint32_t)1)) {
        int32_t t528 = i527 * 256;
        int32_t t529 = t528;
        vector_bfloat16_t v530;
        vector_bfloat16_t v531;
        asc_loadalign_deintlv(v530, v531, (__ubuf__ bfloat16_t*)(buf433 + t529));
        int32_t t532 = i527 * 16;
        int32_t t533 = t532;
        vector_uint16_t v534;
        vlds(v534, (__ubuf__ uint16_t*)(buf437 + t533), 0, E2B_B16);
        vector_bfloat16_t &r535 = (vector_bfloat16_t &)v534;
        vector_bfloat16_t v536;
        asc_mul(v536, v530, r535, mask447);
        vector_bfloat16_t v537;
        asc_mul(v537, v531, r535, mask447);
        vector_float v538;
        asc_bfloat162float(v538, *(vector_bfloat16_t*)&v536, mask447
);
        vector_fp8_e4m3fn_t v539;
        asc_float2e4m3_rn_sat(v539, v538, mask446
);
        vector_float v540;
        asc_bfloat162float(v540, *(vector_bfloat16_t*)&v537, mask447
);
        vector_fp8_e4m3fn_t v541;
        asc_float2e4m3_rn_sat_v2(v541, v540, mask446);
        vector_float v542;
        asc_bfloat162float_v2(v542, v536, mask447
);
        vector_fp8_e4m3fn_t v543;
        asc_float2e4m3_rn_sat_v3(v543, v542, mask446);
        vector_float v544;
        asc_bfloat162float_v2(v544, v537, mask447
);
        vector_fp8_e4m3fn_t v545;
        asc_float2e4m3_rn_sat_v4(v545, v544, mask446);
        vector_uint8_t &r546 = (vector_uint8_t &)v539;
        vector_uint8_t &r547 = (vector_uint8_t &)v541;
        vector_uint8_t v548;
        asc_or(v548, r546, r547, mask449);
        vector_uint8_t &r549 = (vector_uint8_t &)v543;
        vector_uint8_t &r550 = (vector_uint8_t &)v545;
        vector_uint8_t v551;
        asc_or(v551, r549, r550, mask449);
        vector_uint8_t v552;
        asc_or(v552, v548, v551, mask449);
        asc_storealign(buf438 + t529, v552, mask449);
    }
    for (int32_t i553 = 0; i553 < 1; i553 = (int32_t)((uint32_t)i553 + (uint32_t)1)) {
        vector_uint16_t v554;
        vector_uint16_t v555;
        asc_loadalign_deintlv(v554, v555, (__ubuf__ uint16_t*)(buf436 + 0));
        asc_storealign(buf439 + 256, v554, mask448);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf6(__ubuf__ float* buf556, __ubuf__ float* buf557)
{
    vector_bool vmask;
    float c558 = 0.015625f;
    for (int32_t i559 = 0; i559 < 1; i559 = (int32_t)((uint32_t)i559 + (uint32_t)1)) {
        vector_bool mask560 = asc_create_mask_b32(PAT_ALL);
        vector_float v561;
        asc_loadalign(v561, buf556 + 0);
        vector_float v562;
        asc_loadalign(v562, buf556 + 64);
        vector_float v563;
        asc_add(v563, v561, v562, mask560);
        vector_float v564;
        asc_loadalign(v564, buf556 + 128);
        vector_float v565;
        asc_add(v565, v563, v564, mask560);
        vector_float v566;
        asc_loadalign(v566, buf556 + 192);
        vector_float v567;
        asc_add(v567, v565, v566, mask560);
        vector_float v568;
        asc_loadalign(v568, buf556 + 256);
        vector_float v569;
        asc_add(v569, v567, v568, mask560);
        vector_float v570;
        asc_loadalign(v570, buf556 + 320);
        vector_float v571;
        asc_add(v571, v569, v570, mask560);
        vector_float v572;
        asc_loadalign(v572, buf556 + 384);
        vector_float v573;
        asc_add(v573, v571, v572, mask560);
        vector_float v574;
        asc_loadalign(v574, buf556 + 448);
        vector_float v575;
        asc_add(v575, v573, v574, mask560);
        vector_float v576;
        asc_loadalign(v576, buf556 + 512);
        vector_float v577;
        asc_add(v577, v575, v576, mask560);
        vector_float v578;
        asc_loadalign(v578, buf556 + 576);
        vector_float v579;
        asc_add(v579, v577, v578, mask560);
        vector_float v580;
        asc_loadalign(v580, buf556 + 640);
        vector_float v581;
        asc_add(v581, v579, v580, mask560);
        vector_float v582;
        asc_loadalign(v582, buf556 + 704);
        vector_float v583;
        asc_add(v583, v581, v582, mask560);
        vector_float v584;
        asc_loadalign(v584, buf556 + 768);
        vector_float v585;
        asc_add(v585, v583, v584, mask560);
        vector_float v586;
        asc_loadalign(v586, buf556 + 832);
        vector_float v587;
        asc_add(v587, v585, v586, mask560);
        vector_float v588;
        asc_loadalign(v588, buf556 + 896);
        vector_float v589;
        asc_add(v589, v587, v588, mask560);
        vector_float v590;
        asc_loadalign(v590, buf556 + 960);
        vector_float v591;
        asc_add(v591, v589, v590, mask560);
        vector_bfloat16_t v592;
        asc_float2bfloat16_rn(v592, v591, mask560, ASC_POSITION_EVEN);
        vector_float v593;
        asc_bfloat162float(v593, *(vector_bfloat16_t*)&v592, mask560
);
        vector_float v594;
        asc_mul_scalar(v594, v593, c558, mask560);
        asc_storealign(buf557 + 0, v594, mask560);
    }
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf7(__ubuf__ bfloat16_t* buf595, __ubuf__ float* buf596, __ubuf__ float* buf597, __ubuf__ uint8_t* buf598, __ubuf__ uint8_t* buf599, __ubuf__ uint8_t* buf600)
{
    vector_bool vmask;
    float c601 = -1.0f;
    float c602 = 1.0f;
    vector_bool mask603 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask604 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask605 = asc_create_mask_b8(PAT_ALL);
    vector_bool mask606 = asc_create_mask_b16(PAT_VL8);
    vector_int32_t v607;
    asc_arange(v607, 0);
    vector_int32_t v608;
    asc_duplicate_scalar(v608, 1, mask603);
    vector_int32_t v609;
    asc_xor(v609, v607, v608, mask603);
    vector_uint32_t &r610 = (vector_uint32_t &)v609;
    vector_int32_t v611;
    asc_and(v611, v607, v608, mask603);
    vector_float v612;
    asc_duplicate_scalar(v612, c602, mask603);
    vector_float v613;
    asc_duplicate_scalar(v613, c601, mask603);
    vector_int32_t v614;
    asc_duplicate_scalar(v614, 0, mask603);
    vector_bool m615;
    asc_ne(m615, v611, v614, mask603);
    vector_float v616;
    asc_select(v616, v612, v613, m615);
    #pragma unroll
    for (int32_t i617 = 0; i617 < kResM; i617 = (int32_t)((uint32_t)i617 + (uint32_t)1)) {
        int32_t t618 = i617 * 128;
        int32_t t619 = t618 + 64;
        int32_t t620 = t619;
        vector_float v621;
        asc_loadalign_unpack(*( vector_bfloat16_t*)&v621, (__ubuf__ bfloat16_t*) (buf595 + t620));
        vector_float v622;
        asc_bfloat162float(v622, *(vector_bfloat16_t*)&v621, mask603
);
        vector_int32_t &r623 = (vector_int32_t &)v622;
        vector_int32_t v624;
        asc_gather(v624, r623, r610);
        vector_float &r625 = (vector_float &)v624;
        vector_float v626;
        asc_mul(v626, r625, v616, mask603);
        int32_t t627 = i617 * 64;
        int32_t t628 = t627;
        vector_float v629;
        asc_loadalign(v629, buf596 + t628);
        vector_float v630;
        asc_loadalign(v630, buf597 + t628);
        vector_float v631;
        asc_mul(v631, v622, v630, mask603);
        asc_madd(v626, v629, v631, mask603);
        vector_bfloat16_t v632;
        asc_float2bfloat16_rn(v632, v626, mask603, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf595 + t620), *(vector_uint32_t*)&v632, mask603);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i633 = 0; i633 < 1; i633 = (int32_t)((uint32_t)i633 + (uint32_t)1)) {
        vector_uint16_t v634;
        asc_duplicate_scalar(v634, 32767, mask604);
        vector_bfloat16_t v635;
        vector_bfloat16_t v636;
        asc_loadalign_deintlv(v635, v636, (__ubuf__ bfloat16_t*)(buf595 + 0));
        vector_uint16_t &r637 = (vector_uint16_t &)v635;
        vector_uint16_t v638;
        asc_and(v638, r637, v634, mask604);
        vector_uint16_t &r639 = (vector_uint16_t &)v636;
        vector_uint16_t v640;
        asc_and(v640, r639, v634, mask604);
        vector_uint16_t v641;
        asc_max(v641, v638, v640, mask604);
        vector_uint16_t v642;
        asc_reduce_max_datablock(v642, v641, mask604);
        vector_uint16_t v643;
        asc_duplicate_scalar(v643, 63, mask604);
        vector_uint16_t v644;
        asc_add(v644, v642, v643, mask604);
        vector_uint16_t v645;
        asc_shiftright_scalar(v645, v644, 7, mask604);
        vector_uint16_t v646;
        asc_duplicate_scalar(v646, 3, mask604);
        vector_uint16_t v647;
        asc_max(v647, v645, v646, mask604);
        vector_uint16_t v648;
        asc_duplicate_scalar(v648, 2, mask604);
        vector_uint16_t v649;
        asc_sub(v649, v647, v648, mask604);
        vector_uint16_t v650;
        asc_duplicate_scalar(v650, 254, mask604);
        vector_uint16_t v651;
        asc_sub(v651, v650, v649, mask604);
        vector_uint16_t v652;
        asc_shiftleft_scalar(v652, v651, 7, mask604);
        vector_uint16_t v653;
        asc_arange(*(vector_int16_t*)&v653, static_cast<int16_t>(0));
        vector_uint16_t v654;
        asc_shiftright_scalar(v654, v653, 4, mask604);
        vector_uint16_t v655;
        asc_gather(v655, v652, v654);
        vector_bfloat16_t &r656 = (vector_bfloat16_t &)v655;
        vector_bfloat16_t v657;
        asc_mul(v657, v635, r656, mask604);
        vector_uint16_t &r658 = (vector_uint16_t &)v657;
        vector_uint16_t v659;
        asc_and(v659, r658, v634, mask604);
        vector_uint16_t v660;
        asc_duplicate_scalar(v660, 1, mask604);
        vector_uint16_t v661;
        asc_duplicate_scalar(v661, 0, mask604);
        vector_bool m662;
        asc_gt_scalar(m662, v659, 16000, mask604);
        vector_uint16_t v663;
        asc_select(v663, v660, v661, m662);
        vector_bool m664;
        asc_gt_scalar(m664, v659, 16192, mask604);
        vector_uint16_t v665;
        asc_select(v665, v648, v663, m664);
        vector_uint16_t v666;
        asc_duplicate_scalar(v666, 31, mask604);
        vector_uint16_t v667;
        asc_add(v667, v659, v666, mask604);
        vector_uint16_t v668;
        asc_shiftright_scalar(v668, v667, 6, mask604);
        vector_uint16_t v669;
        asc_duplicate_scalar(v669, 252, mask604);
        vector_uint16_t v670;
        asc_sub(v670, v668, v669, mask604);
        vector_bool m671;
        asc_lt_scalar(m671, v659, 16256, mask604);
        vector_uint16_t v672;
        asc_select(v672, v665, v670, m671);
        vector_bool m673;
        asc_gt_scalar(m673, r637, -32768, mask604);
        vector_uint16_t v674;
        asc_duplicate_scalar(v674, 8, mask604);
        vector_uint16_t v675;
        asc_or(v675, v672, v674, mask604);
        vector_uint16_t v676;
        asc_select(v676, v675, v672, m673);
        vector_bfloat16_t v677;
        asc_mul(v677, v636, r656, mask604);
        vector_uint16_t &r678 = (vector_uint16_t &)v677;
        vector_uint16_t v679;
        asc_and(v679, r678, v634, mask604);
        vector_bool m680;
        asc_gt_scalar(m680, v679, 16000, mask604);
        vector_uint16_t v681;
        asc_select(v681, v660, v661, m680);
        vector_bool m682;
        asc_gt_scalar(m682, v679, 16192, mask604);
        vector_uint16_t v683;
        asc_select(v683, v648, v681, m682);
        vector_uint16_t v684;
        asc_add(v684, v679, v666, mask604);
        vector_uint16_t v685;
        asc_shiftright_scalar(v685, v684, 6, mask604);
        vector_uint16_t v686;
        asc_sub(v686, v685, v669, mask604);
        vector_bool m687;
        asc_lt_scalar(m687, v679, 16256, mask604);
        vector_uint16_t v688;
        asc_select(v688, v683, v686, m687);
        vector_bool m689;
        asc_gt_scalar(m689, r639, -32768, mask604);
        vector_uint16_t v690;
        asc_or(v690, v688, v674, mask604);
        vector_uint16_t v691;
        asc_select(v691, v690, v688, m689);
        vector_uint16_t v692;
        asc_shiftleft_scalar(v692, v691, 4, mask604);
        vector_uint16_t v693;
        asc_or(v693, v676, v692, mask604);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf598 + 0), *(vector_uint16_t*)&v693, mask604);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf599 + 0), *(vector_uint16_t*)&v649, mask606);
        vector_bfloat16_t v694;
        vector_bfloat16_t v695;
        asc_loadalign_deintlv(v694, v695, (__ubuf__ bfloat16_t*)(buf595 + 256));
        vector_uint16_t &r696 = (vector_uint16_t &)v694;
        vector_uint16_t v697;
        asc_and(v697, r696, v634, mask604);
        vector_uint16_t &r698 = (vector_uint16_t &)v695;
        vector_uint16_t v699;
        asc_and(v699, r698, v634, mask604);
        vector_uint16_t v700;
        asc_max(v700, v697, v699, mask604);
        vector_uint16_t v701;
        asc_reduce_max_datablock(v701, v700, mask604);
        vector_uint16_t v702;
        asc_add(v702, v701, v643, mask604);
        vector_uint16_t v703;
        asc_shiftright_scalar(v703, v702, 7, mask604);
        vector_uint16_t v704;
        asc_max(v704, v703, v646, mask604);
        vector_uint16_t v705;
        asc_sub(v705, v704, v648, mask604);
        vector_uint16_t v706;
        asc_sub(v706, v650, v705, mask604);
        vector_uint16_t v707;
        asc_shiftleft_scalar(v707, v706, 7, mask604);
        vector_uint16_t v708;
        asc_gather(v708, v707, v654);
        vector_bfloat16_t &r709 = (vector_bfloat16_t &)v708;
        vector_bfloat16_t v710;
        asc_mul(v710, v694, r709, mask604);
        vector_uint16_t &r711 = (vector_uint16_t &)v710;
        vector_uint16_t v712;
        asc_and(v712, r711, v634, mask604);
        vector_bool m713;
        asc_gt_scalar(m713, v712, 16000, mask604);
        vector_uint16_t v714;
        asc_select(v714, v660, v661, m713);
        vector_bool m715;
        asc_gt_scalar(m715, v712, 16192, mask604);
        vector_uint16_t v716;
        asc_select(v716, v648, v714, m715);
        vector_uint16_t v717;
        asc_add(v717, v712, v666, mask604);
        vector_uint16_t v718;
        asc_shiftright_scalar(v718, v717, 6, mask604);
        vector_uint16_t v719;
        asc_sub(v719, v718, v669, mask604);
        vector_bool m720;
        asc_lt_scalar(m720, v712, 16256, mask604);
        vector_uint16_t v721;
        asc_select(v721, v716, v719, m720);
        vector_bool m722;
        asc_gt_scalar(m722, r696, -32768, mask604);
        vector_uint16_t v723;
        asc_or(v723, v721, v674, mask604);
        vector_uint16_t v724;
        asc_select(v724, v723, v721, m722);
        vector_bfloat16_t v725;
        asc_mul(v725, v695, r709, mask604);
        vector_uint16_t &r726 = (vector_uint16_t &)v725;
        vector_uint16_t v727;
        asc_and(v727, r726, v634, mask604);
        vector_bool m728;
        asc_gt_scalar(m728, v727, 16000, mask604);
        vector_uint16_t v729;
        asc_select(v729, v660, v661, m728);
        vector_bool m730;
        asc_gt_scalar(m730, v727, 16192, mask604);
        vector_uint16_t v731;
        asc_select(v731, v648, v729, m730);
        vector_uint16_t v732;
        asc_add(v732, v727, v666, mask604);
        vector_uint16_t v733;
        asc_shiftright_scalar(v733, v732, 6, mask604);
        vector_uint16_t v734;
        asc_sub(v734, v733, v669, mask604);
        vector_bool m735;
        asc_lt_scalar(m735, v727, 16256, mask604);
        vector_uint16_t v736;
        asc_select(v736, v731, v734, m735);
        vector_bool m737;
        asc_gt_scalar(m737, r698, -32768, mask604);
        vector_uint16_t v738;
        asc_or(v738, v736, v674, mask604);
        vector_uint16_t v739;
        asc_select(v739, v738, v736, m737);
        vector_uint16_t v740;
        asc_shiftleft_scalar(v740, v739, 4, mask604);
        vector_uint16_t v741;
        asc_or(v741, v724, v740, mask604);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf598 + 128), *(vector_uint16_t*)&v741, mask604);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf599 + 32), *(vector_uint16_t*)&v705, mask606);
        vector_bfloat16_t v742;
        vector_bfloat16_t v743;
        asc_loadalign_deintlv(v742, v743, (__ubuf__ bfloat16_t*)(buf595 + 512));
        vector_uint16_t &r744 = (vector_uint16_t &)v742;
        vector_uint16_t v745;
        asc_and(v745, r744, v634, mask604);
        vector_uint16_t &r746 = (vector_uint16_t &)v743;
        vector_uint16_t v747;
        asc_and(v747, r746, v634, mask604);
        vector_uint16_t v748;
        asc_max(v748, v745, v747, mask604);
        vector_uint16_t v749;
        asc_reduce_max_datablock(v749, v748, mask604);
        vector_uint16_t v750;
        asc_add(v750, v749, v643, mask604);
        vector_uint16_t v751;
        asc_shiftright_scalar(v751, v750, 7, mask604);
        vector_uint16_t v752;
        asc_max(v752, v751, v646, mask604);
        vector_uint16_t v753;
        asc_sub(v753, v752, v648, mask604);
        vector_uint16_t v754;
        asc_sub(v754, v650, v753, mask604);
        vector_uint16_t v755;
        asc_shiftleft_scalar(v755, v754, 7, mask604);
        vector_uint16_t v756;
        asc_gather(v756, v755, v654);
        vector_bfloat16_t &r757 = (vector_bfloat16_t &)v756;
        vector_bfloat16_t v758;
        asc_mul(v758, v742, r757, mask604);
        vector_uint16_t &r759 = (vector_uint16_t &)v758;
        vector_uint16_t v760;
        asc_and(v760, r759, v634, mask604);
        vector_bool m761;
        asc_gt_scalar(m761, v760, 16000, mask604);
        vector_uint16_t v762;
        asc_select(v762, v660, v661, m761);
        vector_bool m763;
        asc_gt_scalar(m763, v760, 16192, mask604);
        vector_uint16_t v764;
        asc_select(v764, v648, v762, m763);
        vector_uint16_t v765;
        asc_add(v765, v760, v666, mask604);
        vector_uint16_t v766;
        asc_shiftright_scalar(v766, v765, 6, mask604);
        vector_uint16_t v767;
        asc_sub(v767, v766, v669, mask604);
        vector_bool m768;
        asc_lt_scalar(m768, v760, 16256, mask604);
        vector_uint16_t v769;
        asc_select(v769, v764, v767, m768);
        vector_bool m770;
        asc_gt_scalar(m770, r744, -32768, mask604);
        vector_uint16_t v771;
        asc_or(v771, v769, v674, mask604);
        vector_uint16_t v772;
        asc_select(v772, v771, v769, m770);
        vector_bfloat16_t v773;
        asc_mul(v773, v743, r757, mask604);
        vector_uint16_t &r774 = (vector_uint16_t &)v773;
        vector_uint16_t v775;
        asc_and(v775, r774, v634, mask604);
        vector_bool m776;
        asc_gt_scalar(m776, v775, 16000, mask604);
        vector_uint16_t v777;
        asc_select(v777, v660, v661, m776);
        vector_bool m778;
        asc_gt_scalar(m778, v775, 16192, mask604);
        vector_uint16_t v779;
        asc_select(v779, v648, v777, m778);
        vector_uint16_t v780;
        asc_add(v780, v775, v666, mask604);
        vector_uint16_t v781;
        asc_shiftright_scalar(v781, v780, 6, mask604);
        vector_uint16_t v782;
        asc_sub(v782, v781, v669, mask604);
        vector_bool m783;
        asc_lt_scalar(m783, v775, 16256, mask604);
        vector_uint16_t v784;
        asc_select(v784, v779, v782, m783);
        vector_bool m785;
        asc_gt_scalar(m785, r746, -32768, mask604);
        vector_uint16_t v786;
        asc_or(v786, v784, v674, mask604);
        vector_uint16_t v787;
        asc_select(v787, v786, v784, m785);
        vector_uint16_t v788;
        asc_shiftleft_scalar(v788, v787, 4, mask604);
        vector_uint16_t v789;
        asc_or(v789, v772, v788, mask604);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf598 + 256), *(vector_uint16_t*)&v789, mask604);
        asc_storealign_pack((__ubuf__ uint16_t*)(buf599 + 64), *(vector_uint16_t*)&v753, mask606);
        if constexpr (kResM > 6) {
            vector_bfloat16_t v742_p3;
            vector_bfloat16_t v743_p3;
            asc_loadalign_deintlv(v742_p3, v743_p3, (__ubuf__ bfloat16_t*)(buf595 + 768));
            vector_uint16_t &r744_p3 = (vector_uint16_t &)v742_p3;
            vector_uint16_t v745_p3;
            asc_and(v745_p3, r744_p3, v634, mask604);
            vector_uint16_t &r746_p3 = (vector_uint16_t &)v743_p3;
            vector_uint16_t v747_p3;
            asc_and(v747_p3, r746_p3, v634, mask604);
            vector_uint16_t v748_p3;
            asc_max(v748_p3, v745_p3, v747_p3, mask604);
            vector_uint16_t v749_p3;
            asc_reduce_max_datablock(v749_p3, v748_p3, mask604);
            vector_uint16_t v750_p3;
            asc_add(v750_p3, v749_p3, v643, mask604);
            vector_uint16_t v751_p3;
            asc_shiftright_scalar(v751_p3, v750_p3, 7, mask604);
            vector_uint16_t v752_p3;
            asc_max(v752_p3, v751_p3, v646, mask604);
            vector_uint16_t v753_p3;
            asc_sub(v753_p3, v752_p3, v648, mask604);
            vector_uint16_t v754_p3;
            asc_sub(v754_p3, v650, v753_p3, mask604);
            vector_uint16_t v755_p3;
            asc_shiftleft_scalar(v755_p3, v754_p3, 7, mask604);
            vector_uint16_t v756_p3;
            asc_gather(v756_p3, v755_p3, v654);
            vector_bfloat16_t &r757_p3 = (vector_bfloat16_t &)v756_p3;
            vector_bfloat16_t v758_p3;
            asc_mul(v758_p3, v742_p3, r757_p3, mask604);
            vector_uint16_t &r759_p3 = (vector_uint16_t &)v758_p3;
            vector_uint16_t v760_p3;
            asc_and(v760_p3, r759_p3, v634, mask604);
            vector_bool m761_p3;
            asc_gt_scalar(m761_p3, v760_p3, 16000, mask604);
            vector_uint16_t v762_p3;
            asc_select(v762_p3, v660, v661, m761_p3);
            vector_bool m763_p3;
            asc_gt_scalar(m763_p3, v760_p3, 16192, mask604);
            vector_uint16_t v764_p3;
            asc_select(v764_p3, v648, v762_p3, m763_p3);
            vector_uint16_t v765_p3;
            asc_add(v765_p3, v760_p3, v666, mask604);
            vector_uint16_t v766_p3;
            asc_shiftright_scalar(v766_p3, v765_p3, 6, mask604);
            vector_uint16_t v767_p3;
            asc_sub(v767_p3, v766_p3, v669, mask604);
            vector_bool m768_p3;
            asc_lt_scalar(m768_p3, v760_p3, 16256, mask604);
            vector_uint16_t v769_p3;
            asc_select(v769_p3, v764_p3, v767_p3, m768_p3);
            vector_bool m770_p3;
            asc_gt_scalar(m770_p3, r744_p3, -32768, mask604);
            vector_uint16_t v771_p3;
            asc_or(v771_p3, v769_p3, v674, mask604);
            vector_uint16_t v772_p3;
            asc_select(v772_p3, v771_p3, v769_p3, m770_p3);
            vector_bfloat16_t v773_p3;
            asc_mul(v773_p3, v743_p3, r757_p3, mask604);
            vector_uint16_t &r774_p3 = (vector_uint16_t &)v773_p3;
            vector_uint16_t v775_p3;
            asc_and(v775_p3, r774_p3, v634, mask604);
            vector_bool m776_p3;
            asc_gt_scalar(m776_p3, v775_p3, 16000, mask604);
            vector_uint16_t v777_p3;
            asc_select(v777_p3, v660, v661, m776_p3);
            vector_bool m778_p3;
            asc_gt_scalar(m778_p3, v775_p3, 16192, mask604);
            vector_uint16_t v779_p3;
            asc_select(v779_p3, v648, v777_p3, m778_p3);
            vector_uint16_t v780_p3;
            asc_add(v780_p3, v775_p3, v666, mask604);
            vector_uint16_t v781_p3;
            asc_shiftright_scalar(v781_p3, v780_p3, 6, mask604);
            vector_uint16_t v782_p3;
            asc_sub(v782_p3, v781_p3, v669, mask604);
            vector_bool m783_p3;
            asc_lt_scalar(m783_p3, v775_p3, 16256, mask604);
            vector_uint16_t v784_p3;
            asc_select(v784_p3, v779_p3, v782_p3, m783_p3);
            vector_bool m785_p3;
            asc_gt_scalar(m785_p3, r746_p3, -32768, mask604);
            vector_uint16_t v786_p3;
            asc_or(v786_p3, v784_p3, v674, mask604);
            vector_uint16_t v787_p3;
            asc_select(v787_p3, v786_p3, v784_p3, m785_p3);
            vector_uint16_t v788_p3;
            asc_shiftleft_scalar(v788_p3, v787_p3, 4, mask604);
            vector_uint16_t v789_p3;
            asc_or(v789_p3, v772_p3, v788_p3, mask604);
            asc_storealign_pack((__ubuf__ uint16_t*)(buf598 + 384), *(vector_uint16_t*)&v789_p3, mask604);
            asc_storealign_pack((__ubuf__ uint16_t*)(buf599 + 96), *(vector_uint16_t*)&v753_p3, mask606);
        }
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i790 = 0; i790 < 1; i790 = (int32_t)((uint32_t)i790 + (uint32_t)1)) {
        vector_uint8_t v791;
        asc_arange(*(vector_int8_t*)&v791, static_cast<int8_t>(0));
        vector_uint8_t v792;
        asc_duplicate_scalar(v792, 56, mask605);
        vector_uint8_t v793;
        asc_and(v793, v791, v792, mask605);
        vector_uint8_t v794;
        asc_shiftleft_scalar(v794, v793, 2, mask605);
        vector_uint8_t v795;
        asc_duplicate_scalar(v795, 7, mask605);
        vector_uint8_t v796;
        asc_and(v796, v791, v795, mask605);
        vector_uint8_t v797;
        asc_or(v797, v794, v796, mask605);
        vector_uint8_t v798;
        asc_loadalign(v798, buf599 + 0);
        vector_uint8_t v799;
        asc_gather(v799, v798, v797);
        asc_storealign(buf600 + 0, v799, mask605);
    }
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf9(__ubuf__ float* buf829, __ubuf__ bfloat16_t* buf830)
{
    vector_bool vmask;
    for (int32_t i831 = 0; i831 < 1; i831 = (int32_t)((uint32_t)i831 + (uint32_t)1)) {
        uint32_t rem833 = 32;
        vector_bool mask832 = asc_update_mask_b32(rem833);
        vector_float v834;
        asc_loadalign(v834, buf829 + 0);
        vector_bfloat16_t v835;
        asc_float2bfloat16_rn(v835, v834, mask832, ASC_POSITION_EVEN);
        vector_uint32_t &r836 = (vector_uint32_t &)v835;
        vector_uint16_t v837;
        asc_pack_to_low(*(vector_uint16_t*)&v837, *(vector_uint32_t*)&r836);
        vector_bfloat16_t &r838 = (vector_bfloat16_t &)v837;
        uint32_t rem840 = 32;
        vector_bool mask839 = asc_update_mask_b16(rem840);
        asc_storealign(buf830 + 0, r838, mask839);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf10(__ubuf__ bfloat16_t* buf841, __ubuf__ bfloat16_t* buf842, __ubuf__ uint16_t* buf843)
{
    vector_bool vmask;
    bfloat16_t c844 = __builtin_bit_cast(bfloat16_t, (uint16_t)0);
    vector_bool mask845 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t v846;
    asc_duplicate_scalar(v846, c844, mask845);
    vector_bfloat16_t iter847 = v846;
    #pragma unroll 4
    for (int32_t i848 = 0; i848 < 32; i848 = (int32_t)((uint32_t)i848 + (uint32_t)1)) {
        int32_t t849 = i848 * 128;
        int32_t t850 = t849;
        vector_bfloat16_t v851;
        asc_loadalign(v851, buf841 + t850);
        vector_bfloat16_t v852;
        asc_max_scalar(v852, v851, c844, mask845);
        int32_t t853 = i848;
        vector_bfloat16_t v854;
asc_loadalign_brc(v854, buf842 + t853);
        ca_prim::ca_madd_bfloat16(v852, v854, iter847, mask845);
        iter847 = v852;
    }
    for (int32_t i855 = 0; i855 < 1; i855 = (int32_t)((uint32_t)i855 + (uint32_t)1)) {
        vector_bfloat16_t v856;
        asc_add(v856, iter847, v846, mask845);
        vector_uint16_t &r857 = (vector_uint16_t &)v856;
        vector_uint16_t v858;
        asc_duplicate_scalar(v858, -32768, mask845);
        vector_uint16_t v859;
        asc_xor(v859, r857, v858, mask845);
        vector_uint16_t v860;
        asc_duplicate_scalar(v860, -1, mask845);
        vector_uint16_t v861;
        asc_xor(v861, r857, v860, mask845);
        vector_bool m862;
        asc_lt(m862, r857, v858, mask845);
        vector_uint16_t v863;
        asc_select(v863, v859, v861, m862);
        asc_storealign(buf843 + 0, v863, mask845);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf11(__ubuf__ float* buf864, __ubuf__ bfloat16_t* buf865)
{
    vector_bool vmask;
    for (int32_t i866 = 0; i866 < 1; i866 = (int32_t)((uint32_t)i866 + (uint32_t)1)) {
        uint32_t rem868 = 32;
        vector_bool mask867 = asc_update_mask_b32(rem868);
        vector_float v869;
        asc_loadalign(v869, buf864 + 0);
        vector_bfloat16_t v870;
        asc_float2bfloat16_rn(v870, v869, mask867, ASC_POSITION_EVEN);
        vector_uint32_t &r871 = (vector_uint32_t &)v870;
        vector_uint16_t v872;
        asc_pack_to_low(*(vector_uint16_t*)&v872, *(vector_uint32_t*)&r871);
        vector_bfloat16_t &r873 = (vector_bfloat16_t &)v872;
        uint32_t rem875 = 32;
        vector_bool mask874 = asc_update_mask_b16(rem875);
        asc_storealign(buf865 + 0, r873, mask874);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf12(__ubuf__ bfloat16_t* buf876, __ubuf__ bfloat16_t* buf877, __ubuf__ uint16_t* buf878)
{
    vector_bool vmask;
    bfloat16_t c879 = __builtin_bit_cast(bfloat16_t, (uint16_t)0);
    vector_bool mask880 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t v881;
    asc_duplicate_scalar(v881, c879, mask880);
    vector_bfloat16_t iter882 = v881;
    #pragma unroll 4
    for (int32_t i883 = 0; i883 < 32; i883 = (int32_t)((uint32_t)i883 + (uint32_t)1)) {
        int32_t t884 = i883 * 128;
        int32_t t885 = t884;
        vector_bfloat16_t v886;
        asc_loadalign(v886, buf876 + t885);
        vector_bfloat16_t v887;
        asc_max_scalar(v887, v886, c879, mask880);
        int32_t t888 = i883;
        vector_bfloat16_t v889;
asc_loadalign_brc(v889, buf877 + t888);
        ca_prim::ca_madd_bfloat16(v887, v889, iter882, mask880);
        iter882 = v887;
    }
    for (int32_t i890 = 0; i890 < 1; i890 = (int32_t)((uint32_t)i890 + (uint32_t)1)) {
        vector_bfloat16_t v891;
        asc_add(v891, iter882, v881, mask880);
        vector_uint16_t &r892 = (vector_uint16_t &)v891;
        vector_uint16_t v893;
        asc_duplicate_scalar(v893, -32768, mask880);
        vector_uint16_t v894;
        asc_xor(v894, r892, v893, mask880);
        vector_uint16_t v895;
        asc_duplicate_scalar(v895, -1, mask880);
        vector_uint16_t v896;
        asc_xor(v896, r892, v895, mask880);
        vector_bool m897;
        asc_lt(m897, r892, v893, mask880);
        vector_uint16_t v898;
        asc_select(v898, v894, v896, m897);
        asc_storealign(buf878 + 0, v898, mask880);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf13(int32_t arg899, __ubuf__ int32_t* buf900, __ubuf__ int32_t* buf901)
{
    vector_bool vmask;
    vector_bool mask902 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i903 = 0; i903 < 8; i903 = (int32_t)((uint32_t)i903 + (uint32_t)1)) {
        int32_t t904 = i903 * 64;
        vector_int32_t v905;
        asc_arange(v905, t904);
        vector_int32_t v906;
        asc_duplicate_scalar(v906, -1, mask902);
        vector_bool m907;
        asc_lt_scalar(m907, v905, arg899, mask902);
        vector_int32_t v908;
        asc_select(v908, v905, v906, m907);
        int32_t t909 = t904;
        asc_storealign(buf900 + t909, v908, mask902);
    }
    for (int32_t i910 = 0; i910 < 1; i910 = (int32_t)((uint32_t)i910 + (uint32_t)1)) {
        vector_int32_t v911;
        asc_duplicate_scalar(v911, arg899, mask902);
        asc_storealign_1st(buf901 + 0, v911);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf14(__ubuf__ int32_t* buf912, __ubuf__ uint16_t* buf913, int32_t arg914, int32_t arg915, int32_t arg916)
{
    vector_bool vmask;
    vector_bool mask917 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t v918;
    asc_duplicate_scalar(v918, 0, mask917);
    for (int32_t i919 = 0; i919 < arg916; i919 = (int32_t)((uint32_t)i919 + (uint32_t)1)) {
        int32_t t920 = (int32_t)((uint32_t)i919 * (uint32_t)64);
        vector_int32_t v921;
        asc_arange(v921, t920);
        vector_uint32_t &r922 = (vector_uint32_t &)v921;
        vector_uint32_t v923;
        asc_shiftright_scalar(v923, r922, 3, mask917);
        vector_int32_t v924;
        asc_duplicate_scalar(v924, 7, mask917);
        vector_int32_t v925;
        asc_and(v925, v921, v924, mask917);
        vector_uint32_t v926;
        asc_duplicate_scalar(v926, 2047, mask917);
        vector_uint32_t v927;
        asc_and(v927, v923, v926, mask917);
        vector_int32_t v928;
        asc_gather(v928, (__ubuf__ int32_t*)(buf912 + 0), v927, mask917);
        vector_int32_t v929;
        asc_shiftleft_scalar(v929, v928, 3, mask917);
        vector_int32_t v930;
        asc_add(v930, v929, v925, mask917);
        int32_t t931 = t920;
        vector_uint32_t v932;
        asc_loadalign_unpack(*( vector_uint16_t*)&v932, (__ubuf__ uint16_t*) (buf913 + t931));
        vector_int32_t &r933 = (vector_int32_t &)v932;
        vector_bool m934;
        asc_lt_scalar(m934, v921, arg914, mask917);
        vector_int32_t v935;
        asc_select(v935, r933, v918, m934);
        vector_bool m936;
        asc_ge_scalar(m936, v930, 0, mask917);
        vector_int32_t v937;
        asc_select(v937, v935, v918, m936);
        vector_bool m938;
        asc_lt_scalar(m938, v930, arg915, mask917);
        vector_int32_t v939;
        asc_select(v939, v937, v918, m938);
        vector_uint16_t &r940 = (vector_uint16_t &)v939;
        asc_storealign_pack((__ubuf__ uint32_t*)(buf913 + t931), *(vector_uint32_t*)&r940, mask917);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf15(__ubuf__ uint16_t* buf941, int32_t arg942, int16_t arg943, __ubuf__ uint16_t* buf944, int32_t arg945)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf944;
    vector_bool mask946 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask947 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v948;
    asc_duplicate_scalar(v948, 0, mask946);
    vector_uint16_t v949;
    asc_duplicate_scalar(v949, -1, mask946);
    vector_uint16_t iter950 = v948;
    vector_uint16_t iter951 = v948;
    for (int32_t i952 = 0; i952 < arg942; i952 = (int32_t)((uint32_t)i952 + (uint32_t)1)) {
        int32_t t953 = (int32_t)((uint32_t)i952 * (uint32_t)256);
        int32_t t954 = t953;
        vector_uint16_t v955;
        asc_loadalign(v955, buf941 + t954);
        int32_t t956 = (int32_t)((uint32_t)t953 + (uint32_t)128);
        int32_t t957 = t956;
        vector_uint16_t v958;
        asc_loadalign(v958, buf941 + t957);
        vector_uint8_t &r959 = (vector_uint8_t &)v955;
        vector_uint8_t &r960 = (vector_uint8_t &)v958;
        vector_uint8_t v961;
        vector_uint8_t v962;
        asc_deintlv(v961, v962, r959, r960);
        vector_uint16_t v963 = iter950;
        asc_cumulative_histogram_bin0(v963, v962, mask947);
        vector_uint16_t v964 = iter951;
        asc_cumulative_histogram_bin1(v964, v962, mask947);
        iter950 = v963;
        iter951 = v964;
    }
    vector_uint16_t v965;
    asc_duplicate_scalar(v965, arg943, mask946);
    vector_uint16_t v966;
    asc_arange(*(vector_int16_t*)&v966, static_cast<int16_t>(0));
    vector_bool m967;
    asc_ge(m967, iter950, v965, mask946);
    vector_uint16_t v968;
    asc_select(v968, v966, v949, m967);
    vector_uint16_t v969;
    asc_arange(*(vector_int16_t*)&v969, static_cast<int16_t>(128));
    vector_bool m970;
    asc_ge(m970, iter951, v965, mask946);
    vector_uint16_t v971;
    asc_select(v971, v969, v949, m970);
    vector_uint16_t v972;
    asc_min(v972, v968, v971, mask946);
    vector_uint16_t v973;
    asc_reduce_min(v973, v972, mask946);
    vector_uint16_t v974;
    asc_duplicate(v974, v973, mask946);
    vector_uint16_t iter975 = v948;
    vector_uint16_t iter976 = v948;
    for (int32_t i977 = 0; i977 < arg942; i977 = (int32_t)((uint32_t)i977 + (uint32_t)1)) {
        int32_t t978 = (int32_t)((uint32_t)i977 * (uint32_t)256);
        int32_t t979 = t978;
        vector_uint16_t v980;
        asc_loadalign(v980, buf941 + t979);
        int32_t t981 = (int32_t)((uint32_t)t978 + (uint32_t)128);
        int32_t t982 = t981;
        vector_uint16_t v983;
        asc_loadalign(v983, buf941 + t982);
        vector_uint16_t v984;
        asc_shiftright_scalar(v984, v980, 8, mask946);
        vector_uint16_t v985;
        asc_shiftright_scalar(v985, v983, 8, mask946);
        vector_bool m986;
        asc_lt(m986, v984, v974, mask946);
        vector_uint16_t v987;
        asc_select(v987, v948, v980, m986);
        vector_bool m988;
        asc_lt(m988, v985, v974, mask946);
        vector_uint16_t v989;
        asc_select(v989, v948, v983, m988);
        vector_bool m990;
        asc_gt(m990, v984, v974, mask946);
        vector_uint16_t v991;
        asc_select(v991, v949, v987, m990);
        vector_bool m992;
        asc_gt(m992, v985, v974, mask946);
        vector_uint16_t v993;
        asc_select(v993, v949, v989, m992);
        vector_uint8_t &r994 = (vector_uint8_t &)v991;
        vector_uint8_t &r995 = (vector_uint8_t &)v993;
        vector_uint8_t v996;
        vector_uint8_t v997;
        asc_deintlv(v996, v997, r994, r995);
        vector_uint16_t v998 = iter975;
        asc_cumulative_histogram_bin0(v998, v996, mask947);
        vector_uint16_t v999 = iter976;
        asc_cumulative_histogram_bin1(v999, v996, mask947);
        iter975 = v998;
        iter976 = v999;
    }
    vector_bool m1000;
    asc_ge(m1000, iter975, v965, mask946);
    vector_uint16_t v1001;
    asc_select(v1001, v966, v949, m1000);
    vector_bool m1002;
    asc_ge(m1002, iter976, v965, mask946);
    vector_uint16_t v1003;
    asc_select(v1003, v969, v949, m1002);
    vector_uint16_t v1004;
    asc_min(v1004, v1001, v1003, mask946);
    vector_uint16_t v1005;
    asc_reduce_min(v1005, v1004, mask946);
    vector_uint16_t v1006;
    asc_duplicate(v1006, v1005, mask946);
    vector_uint16_t v1007;
    asc_shiftleft_scalar(v1007, v974, 8, mask946);
    vector_uint16_t v1008;
    asc_add(v1008, v1007, v1006, mask946);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1009 = 0; i1009 < arg945; i1009 = (int32_t)((uint32_t)i1009 + (uint32_t)1)) {
        int32_t t1010 = (int32_t)((uint32_t)i1009 * (uint32_t)128);
        int16_t t1011 = (int16_t)t1010;
        vector_uint16_t v1012;
        asc_arange(*(vector_int16_t*)&v1012, static_cast<int16_t>(t1011));
        int32_t t1013 = t1010;
        vector_uint16_t v1014;
        asc_loadalign(v1014, buf941 + t1013);
        vector_bool m1015;
        asc_gt(m1015, v1014, v1008, mask946);
        vector_uint16_t squeezed1016;
        ca_prim::ca_squeeze_store(buf944 + 0, squeezed1016, _sua_buf944, v1012, m1015);
    }
    for (int32_t i1017 = 0; i1017 < arg945; i1017 = (int32_t)((uint32_t)i1017 + (uint32_t)1)) {
        int32_t t1018 = (int32_t)((uint32_t)i1017 * (uint32_t)128);
        int16_t t1019 = (int16_t)t1018;
        vector_uint16_t v1020;
        asc_arange(*(vector_int16_t*)&v1020, static_cast<int16_t>(t1019));
        int32_t t1021 = t1018;
        vector_uint16_t v1022;
        asc_loadalign(v1022, buf941 + t1021);
        vector_bool m1023;
        asc_eq(m1023, v1022, v1008, mask946);
        vector_uint16_t squeezed1024;
        ca_prim::ca_squeeze_store(buf944 + 0, squeezed1024, _sua_buf944, v1020, m1023);
    }
    for (int32_t i1025 = 0; i1025 < 1; i1025 = (int32_t)((uint32_t)i1025 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf944 + 0, _sua_buf944);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf16(__ubuf__ uint16_t* buf1026, int32_t arg1027, __ubuf__ uint16_t* buf1028, __ubuf__ uint16_t* buf1029, __ubuf__ int32_t* buf1030, int32_t arg1031, int32_t arg1032, __ubuf__ uint16_t* buf1033, __ubuf__ int32_t* buf1034, __ubuf__ int32_t* buf1035)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1028;
    vector_bool mask1036 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1037 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i1038 = 0; i1038 < arg1027; i1038 = (int32_t)((uint32_t)i1038 + (uint32_t)1)) {
        int32_t t1039 = (int32_t)((uint32_t)i1038 * (uint32_t)128);
        vector_uint16_t v1040;
        asc_duplicate_scalar(v1040, 0, mask1036);
        int32_t t1041 = t1039;
        asc_storealign(buf1026 + t1041, v1040, mask1036);
    }
    for (int32_t i1042 = 0; i1042 < 4; i1042 = (int32_t)((uint32_t)i1042 + (uint32_t)1)) {
        int32_t t1043 = i1042 * 128;
        vector_uint16_t v1044;
        asc_duplicate_scalar(v1044, -1, mask1036);
        int32_t t1045 = t1043;
        asc_storealign(buf1028 + t1045, v1044, mask1036);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v1046;
    asc_duplicate_scalar(v1046, 1, mask1036);
    for (int32_t i1047 = 0; i1047 < 8; i1047 = (int32_t)((uint32_t)i1047 + (uint32_t)1)) {
        int32_t t1048 = i1047 * 64;
        int32_t t1049 = t1048;
        vector_uint32_t v1050;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1050, (__ubuf__ uint16_t*) (buf1029 + t1049));
        vector_int32_t &r1051 = (vector_int32_t &)v1050;
        vector_uint32_t &r1052 = (vector_uint32_t &)r1051;
        vector_uint32_t v1053;
        asc_shiftright_scalar(v1053, r1052, 3, mask1037);
        vector_int32_t v1054;
        asc_duplicate_scalar(v1054, 7, mask1037);
        vector_int32_t v1055;
        asc_and(v1055, r1051, v1054, mask1037);
        vector_uint32_t v1056;
        asc_duplicate_scalar(v1056, 2047, mask1037);
        vector_uint32_t v1057;
        asc_and(v1057, v1053, v1056, mask1037);
        vector_int32_t v1058;
        asc_gather(v1058, (__ubuf__ int32_t*)(buf1030 + 0), v1057, mask1037);
        vector_int32_t v1059;
        asc_shiftleft_scalar(v1059, v1058, 3, mask1037);
        vector_int32_t v1060;
        asc_add(v1060, v1059, v1055, mask1037);
        vector_int32_t v1061;
        asc_duplicate_scalar(v1061, 65535, mask1037);
        vector_bool m1062;
        asc_lt_scalar(m1062, r1051, arg1031, mask1037);
        vector_int32_t v1063;
        asc_select(v1063, r1051, v1061, m1062);
        vector_bool m1064;
        asc_ge_scalar(m1064, v1060, 0, mask1037);
        vector_int32_t v1065;
        asc_select(v1065, v1063, v1061, m1064);
        vector_bool m1066;
        asc_lt_scalar(m1066, v1060, arg1032, mask1037);
        vector_int32_t v1067;
        asc_select(v1067, v1065, v1061, m1066);
        vector_uint16_t &r1068 = (vector_uint16_t &)v1067;
        asc_storealign_pack((__ubuf__ uint32_t*)(buf1029 + t1049), *(vector_uint32_t*)&r1068, mask1037);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1069 = 0; i1069 < 4; i1069 = (int32_t)((uint32_t)i1069 + (uint32_t)1)) {
        int32_t t1070 = i1069 * 128;
        int32_t t1071 = t1070;
        vector_uint16_t v1072;
        asc_loadalign(v1072, buf1029 + t1071);
        vector_bool m1073;
        asc_lt_scalar(m1073, v1072, 16384, mask1036);
        asc_scatter((__ubuf__ uint16_t*)(buf1033 + 0), v1046, v1072, m1073);
    }
    asc_mem_bar(VST_VLD);
    ca_prim::ca_squeeze_store_init();
    vector_uint16_t v1074;
    asc_duplicate_scalar(v1074, 0, mask1036);
    vector_uint16_t iter1075 = v1074;
    for (int32_t i1076 = 0; i1076 < arg1027; i1076 = (int32_t)((uint32_t)i1076 + (uint32_t)1)) {
        int32_t t1077 = (int32_t)((uint32_t)i1076 * (uint32_t)128);
        int32_t t1078 = t1077;
        vector_uint16_t v1079;
        asc_loadalign(v1079, buf1026 + t1078);
        vector_uint16_t v1080;
        asc_add(v1080, iter1075, v1079, mask1036);
        int16_t t1081 = (int16_t)t1077;
        vector_uint16_t v1082;
        asc_arange(*(vector_int16_t*)&v1082, static_cast<int16_t>(t1081));
        vector_bool m1083;
        asc_eq_scalar(m1083, v1079, 1, mask1036);
        vector_uint16_t squeezed1084;
        ca_prim::ca_squeeze_store(buf1028 + 0, squeezed1084, _sua_buf1028, v1082, m1083);
        iter1075 = v1080;
    }
    for (int32_t i1085 = 0; i1085 < 1; i1085 = (int32_t)((uint32_t)i1085 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1028 + 0, _sua_buf1028);
        vector_uint32_t &r1086 = (vector_uint32_t &)iter1075;
        vector_uint32_t v1087;
        asc_duplicate_scalar(v1087, 65535, mask1037);
        vector_uint32_t v1088;
        asc_and(v1088, r1086, v1087, mask1037);
        vector_uint32_t v1089;
        asc_shiftright_scalar(v1089, r1086, 16, mask1037);
        vector_uint32_t v1090;
        asc_add(v1090, v1088, v1089, mask1037);
        vector_uint32_t v1091;
        asc_reduce_sum(v1091, v1090, mask1037);
        vector_int32_t &r1092 = (vector_int32_t &)v1091;
        asc_storealign_1st(buf1034 + 0, r1092);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1093 = 0; i1093 < 8; i1093 = (int32_t)((uint32_t)i1093 + (uint32_t)1)) {
        int32_t t1094 = i1093 * 64;
        int32_t t1095 = t1094;
        vector_uint32_t v1096;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1096, (__ubuf__ uint16_t*) (buf1028 + t1095));
        vector_int32_t &r1097 = (vector_int32_t &)v1096;
        vector_uint32_t &r1098 = (vector_uint32_t &)r1097;
        vector_uint32_t v1099;
        asc_shiftright_scalar(v1099, r1098, 3, mask1037);
        vector_int32_t v1100;
        asc_duplicate_scalar(v1100, 7, mask1037);
        vector_int32_t v1101;
        asc_and(v1101, r1097, v1100, mask1037);
        vector_uint32_t v1102;
        asc_duplicate_scalar(v1102, 2047, mask1037);
        vector_uint32_t v1103;
        asc_and(v1103, v1099, v1102, mask1037);
        vector_int32_t v1104;
        asc_gather(v1104, (__ubuf__ int32_t*)(buf1030 + 0), v1103, mask1037);
        vector_int32_t v1105;
        asc_shiftleft_scalar(v1105, v1104, 3, mask1037);
        vector_int32_t v1106;
        asc_add(v1106, v1105, v1101, mask1037);
        vector_int32_t v1107;
        asc_duplicate_scalar(v1107, -1, mask1037);
        vector_bool m1108;
        asc_eq_scalar(m1108, r1097, 65535, mask1037);
        vector_int32_t v1109;
        asc_select(v1109, v1107, v1106, m1108);
        asc_storealign(buf1035 + t1095, v1109, mask1037);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf17(__ubuf__ int32_t* buf1110, __ubuf__ uint32_t* buf1111, int32_t arg1112, int32_t arg1113, __ubuf__ uint32_t* buf1114, int32_t arg1115)
{
    vector_bool vmask;
    vector_bool mask1116 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t v1117;
    asc_arange(*(vector_int32_t*)&v1117, static_cast<int32_t>(0));
    vector_uint32_t v1118;
    asc_duplicate_scalar(v1118, 3, mask1116);
    vector_uint32_t v1119;
    asc_and(v1119, v1117, v1118, mask1116);
    for (int32_t i1120 = 0; i1120 < arg1115; i1120 = (int32_t)((uint32_t)i1120 + (uint32_t)1)) {
        vector_uint32_t v1121;
        asc_shiftright_scalar(v1121, v1117, 2, mask1116);
        int32_t t1122 = (int32_t)((uint32_t)i1120 * (uint32_t)16);
        vector_uint32_t v1123;
        asc_add_scalar(v1123, v1121, t1122, mask1116);
        vector_int32_t v1124;
        asc_gather(v1124, (__ubuf__ int32_t*)(buf1110 + 0), v1123, mask1116);
        vector_uint32_t &r1125 = (vector_uint32_t &)v1124;
        vector_uint32_t v1126;
        asc_shiftleft_scalar(v1126, r1125, 2, mask1116);
        vector_uint32_t v1127;
        asc_add(v1127, v1126, v1119, mask1116);
        vector_uint32_t v1128;
        asc_duplicate_scalar(v1128, 16383, mask1116);
        vector_uint32_t v1129;
        asc_and(v1129, v1127, v1128, mask1116);
        vector_uint32_t v1130;
        asc_gather(v1130, (__ubuf__ uint32_t*)(buf1111 + 0), v1129, mask1116);
        vector_uint32_t v1131;
        asc_duplicate_scalar(v1131, 0, mask1116);
        vector_bool m1132;
        asc_lt_scalar(m1132, v1123, arg1112, mask1116);
        vector_uint32_t v1133;
        asc_select(v1133, v1130, v1131, m1132);
        int32_t t1134 = (int32_t)((uint32_t)arg1113 + (uint32_t)1);
        int32_t t1135 = t1134 % 2;
        bool cmp1136 = t1135 != 0;
        bool cmp1137 = t1135 < 0;
        bool t1138 = cmp1136 & cmp1137;
        int32_t t1139 = t1134 / 2;
        int32_t t1140 = (int32_t)(uint8_t)t1138;
        int32_t t1141 = (int32_t)((uint32_t)t1139 - (uint32_t)t1140);
        vector_bool m1142;
        asc_lt_scalar(m1142, v1127, t1141, mask1116);
        vector_uint32_t v1143;
        asc_select(v1143, v1133, v1131, m1142);
        vector_uint32_t v1144;
        asc_duplicate_scalar(v1144, 65535, mask1116);
        vector_uint32_t v1145;
        asc_and(v1145, v1143, v1144, mask1116);
        int32_t t1146 = (int32_t)((uint32_t)i1120 * (uint32_t)64);
        int32_t t1147 = arg1113 % 2;
        bool cmp1148 = t1147 != 0;
        bool cmp1149 = t1147 < 0;
        bool t1150 = cmp1148 & cmp1149;
        int32_t t1151 = arg1113 / 2;
        int32_t t1152 = (int32_t)(uint8_t)t1150;
        int32_t t1153 = (int32_t)((uint32_t)t1151 - (uint32_t)t1152);
        vector_bool m1154;
        asc_lt_scalar(m1154, v1127, t1153, mask1116);
        vector_uint32_t v1155;
        asc_select(v1155, v1143, v1145, m1154);
        int32_t t1156 = t1146;
        asc_storealign(buf1114 + t1156, v1155, mask1116);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf18(__ubuf__ uint16_t* buf1157, int32_t arg1158, int16_t arg1159, __ubuf__ uint16_t* buf1160, int32_t arg1161)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1160;
    vector_bool mask1162 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1163 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t v1164;
    asc_duplicate_scalar(v1164, 0, mask1162);
    vector_uint16_t v1165;
    asc_duplicate_scalar(v1165, -1, mask1162);
    vector_uint16_t iter1166 = v1164;
    vector_uint16_t iter1167 = v1164;
    for (int32_t i1168 = 0; i1168 < arg1158; i1168 = (int32_t)((uint32_t)i1168 + (uint32_t)1)) {
        int32_t t1169 = (int32_t)((uint32_t)i1168 * (uint32_t)256);
        int32_t t1170 = t1169;
        vector_uint16_t v1171;
        asc_loadalign(v1171, buf1157 + t1170);
        int32_t t1172 = (int32_t)((uint32_t)t1169 + (uint32_t)128);
        int32_t t1173 = t1172;
        vector_uint16_t v1174;
        asc_loadalign(v1174, buf1157 + t1173);
        vector_uint8_t &r1175 = (vector_uint8_t &)v1171;
        vector_uint8_t &r1176 = (vector_uint8_t &)v1174;
        vector_uint8_t v1177;
        vector_uint8_t v1178;
        asc_deintlv(v1177, v1178, r1175, r1176);
        vector_uint16_t v1179 = iter1166;
        asc_cumulative_histogram_bin0(v1179, v1178, mask1163);
        vector_uint16_t v1180 = iter1167;
        asc_cumulative_histogram_bin1(v1180, v1178, mask1163);
        iter1166 = v1179;
        iter1167 = v1180;
    }
    vector_uint16_t v1181;
    asc_duplicate_scalar(v1181, arg1159, mask1162);
    vector_uint16_t v1182;
    asc_arange(*(vector_int16_t*)&v1182, static_cast<int16_t>(0));
    vector_bool m1183;
    asc_ge(m1183, iter1166, v1181, mask1162);
    vector_uint16_t v1184;
    asc_select(v1184, v1182, v1165, m1183);
    vector_uint16_t v1185;
    asc_arange(*(vector_int16_t*)&v1185, static_cast<int16_t>(128));
    vector_bool m1186;
    asc_ge(m1186, iter1167, v1181, mask1162);
    vector_uint16_t v1187;
    asc_select(v1187, v1185, v1165, m1186);
    vector_uint16_t v1188;
    asc_min(v1188, v1184, v1187, mask1162);
    vector_uint16_t v1189;
    asc_reduce_min(v1189, v1188, mask1162);
    vector_uint16_t v1190;
    asc_duplicate(v1190, v1189, mask1162);
    vector_uint16_t iter1191 = v1164;
    vector_uint16_t iter1192 = v1164;
    for (int32_t i1193 = 0; i1193 < arg1158; i1193 = (int32_t)((uint32_t)i1193 + (uint32_t)1)) {
        int32_t t1194 = (int32_t)((uint32_t)i1193 * (uint32_t)256);
        int32_t t1195 = t1194;
        vector_uint16_t v1196;
        asc_loadalign(v1196, buf1157 + t1195);
        int32_t t1197 = (int32_t)((uint32_t)t1194 + (uint32_t)128);
        int32_t t1198 = t1197;
        vector_uint16_t v1199;
        asc_loadalign(v1199, buf1157 + t1198);
        vector_uint16_t v1200;
        asc_shiftright_scalar(v1200, v1196, 8, mask1162);
        vector_uint16_t v1201;
        asc_shiftright_scalar(v1201, v1199, 8, mask1162);
        vector_bool m1202;
        asc_lt(m1202, v1200, v1190, mask1162);
        vector_uint16_t v1203;
        asc_select(v1203, v1164, v1196, m1202);
        vector_bool m1204;
        asc_lt(m1204, v1201, v1190, mask1162);
        vector_uint16_t v1205;
        asc_select(v1205, v1164, v1199, m1204);
        vector_bool m1206;
        asc_gt(m1206, v1200, v1190, mask1162);
        vector_uint16_t v1207;
        asc_select(v1207, v1165, v1203, m1206);
        vector_bool m1208;
        asc_gt(m1208, v1201, v1190, mask1162);
        vector_uint16_t v1209;
        asc_select(v1209, v1165, v1205, m1208);
        vector_uint8_t &r1210 = (vector_uint8_t &)v1207;
        vector_uint8_t &r1211 = (vector_uint8_t &)v1209;
        vector_uint8_t v1212;
        vector_uint8_t v1213;
        asc_deintlv(v1212, v1213, r1210, r1211);
        vector_uint16_t v1214 = iter1191;
        asc_cumulative_histogram_bin0(v1214, v1212, mask1163);
        vector_uint16_t v1215 = iter1192;
        asc_cumulative_histogram_bin1(v1215, v1212, mask1163);
        iter1191 = v1214;
        iter1192 = v1215;
    }
    vector_bool m1216;
    asc_ge(m1216, iter1191, v1181, mask1162);
    vector_uint16_t v1217;
    asc_select(v1217, v1182, v1165, m1216);
    vector_bool m1218;
    asc_ge(m1218, iter1192, v1181, mask1162);
    vector_uint16_t v1219;
    asc_select(v1219, v1185, v1165, m1218);
    vector_uint16_t v1220;
    asc_min(v1220, v1217, v1219, mask1162);
    vector_uint16_t v1221;
    asc_reduce_min(v1221, v1220, mask1162);
    vector_uint16_t v1222;
    asc_duplicate(v1222, v1221, mask1162);
    vector_uint16_t v1223;
    asc_shiftleft_scalar(v1223, v1190, 8, mask1162);
    vector_uint16_t v1224;
    asc_add(v1224, v1223, v1222, mask1162);
    ca_prim::ca_squeeze_store_init();
    for (int32_t i1225 = 0; i1225 < arg1161; i1225 = (int32_t)((uint32_t)i1225 + (uint32_t)1)) {
        int32_t t1226 = (int32_t)((uint32_t)i1225 * (uint32_t)128);
        int16_t t1227 = (int16_t)t1226;
        vector_uint16_t v1228;
        asc_arange(*(vector_int16_t*)&v1228, static_cast<int16_t>(t1227));
        int32_t t1229 = t1226;
        vector_uint16_t v1230;
        asc_loadalign(v1230, buf1157 + t1229);
        vector_bool m1231;
        asc_gt(m1231, v1230, v1224, mask1162);
        vector_uint16_t squeezed1232;
        ca_prim::ca_squeeze_store(buf1160 + 0, squeezed1232, _sua_buf1160, v1228, m1231);
    }
    for (int32_t i1233 = 0; i1233 < arg1161; i1233 = (int32_t)((uint32_t)i1233 + (uint32_t)1)) {
        int32_t t1234 = (int32_t)((uint32_t)i1233 * (uint32_t)128);
        int16_t t1235 = (int16_t)t1234;
        vector_uint16_t v1236;
        asc_arange(*(vector_int16_t*)&v1236, static_cast<int16_t>(t1235));
        int32_t t1237 = t1234;
        vector_uint16_t v1238;
        asc_loadalign(v1238, buf1157 + t1237);
        vector_bool m1239;
        asc_eq(m1239, v1238, v1224, mask1162);
        vector_uint16_t squeezed1240;
        ca_prim::ca_squeeze_store(buf1160 + 0, squeezed1240, _sua_buf1160, v1236, m1239);
    }
    for (int32_t i1241 = 0; i1241 < 1; i1241 = (int32_t)((uint32_t)i1241 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1160 + 0, _sua_buf1160);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void dsv41_w9_ca_3_v1_kernel_vf19(__ubuf__ uint16_t* buf1242, int32_t arg1243, __ubuf__ uint16_t* buf1244, __ubuf__ uint16_t* buf1245, __ubuf__ int32_t* buf1246, int32_t arg1247, int32_t arg1248, __ubuf__ uint16_t* buf1249, __ubuf__ int32_t* buf1250, __ubuf__ int32_t* buf1251)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf1244;
    vector_bool mask1252 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask1253 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i1254 = 0; i1254 < arg1243; i1254 = (int32_t)((uint32_t)i1254 + (uint32_t)1)) {
        int32_t t1255 = (int32_t)((uint32_t)i1254 * (uint32_t)128);
        vector_uint16_t v1256;
        asc_duplicate_scalar(v1256, 0, mask1252);
        int32_t t1257 = t1255;
        asc_storealign(buf1242 + t1257, v1256, mask1252);
    }
    for (int32_t i1258 = 0; i1258 < 4; i1258 = (int32_t)((uint32_t)i1258 + (uint32_t)1)) {
        int32_t t1259 = i1258 * 128;
        vector_uint16_t v1260;
        asc_duplicate_scalar(v1260, -1, mask1252);
        int32_t t1261 = t1259;
        asc_storealign(buf1244 + t1261, v1260, mask1252);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t v1262;
    asc_duplicate_scalar(v1262, 1, mask1252);
    for (int32_t i1263 = 0; i1263 < 8; i1263 = (int32_t)((uint32_t)i1263 + (uint32_t)1)) {
        int32_t t1264 = i1263 * 64;
        int32_t t1265 = t1264;
        vector_uint32_t v1266;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1266, (__ubuf__ uint16_t*) (buf1245 + t1265));
        vector_int32_t &r1267 = (vector_int32_t &)v1266;
        vector_uint32_t &r1268 = (vector_uint32_t &)r1267;
        vector_uint32_t v1269;
        asc_shiftright_scalar(v1269, r1268, 3, mask1253);
        vector_int32_t v1270;
        asc_duplicate_scalar(v1270, 7, mask1253);
        vector_int32_t v1271;
        asc_and(v1271, r1267, v1270, mask1253);
        vector_uint32_t v1272;
        asc_duplicate_scalar(v1272, 2047, mask1253);
        vector_uint32_t v1273;
        asc_and(v1273, v1269, v1272, mask1253);
        vector_int32_t v1274;
        asc_gather(v1274, (__ubuf__ int32_t*)(buf1246 + 0), v1273, mask1253);
        vector_int32_t v1275;
        asc_shiftleft_scalar(v1275, v1274, 3, mask1253);
        vector_int32_t v1276;
        asc_add(v1276, v1275, v1271, mask1253);
        int32_t t1277 = (int32_t)((uint32_t)arg1247 * (uint32_t)8);
        vector_bool m1278;
        asc_lt_scalar(m1278, r1267, t1277, mask1253);
        vector_bool m1279;
        asc_ge_scalar(m1279, v1276, 0, mask1253);
        vector_bool m1280;
        asc_lt_scalar(m1280, v1276, arg1248, mask1253);
        vector_int32_t v1281;
        asc_duplicate_scalar(v1281, 65535, mask1253);
        vector_int32_t v1282;
        asc_select(v1282, v1276, v1281, m1278);
        vector_int32_t v1283;
        asc_select(v1283, v1282, v1281, m1279);
        vector_int32_t v1284;
        asc_select(v1284, v1283, v1281, m1280);
        vector_uint16_t &r1285 = (vector_uint16_t &)v1284;
        asc_storealign_pack((__ubuf__ uint32_t*)(buf1245 + t1265), *(vector_uint32_t*)&r1285, mask1253);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1286 = 0; i1286 < 4; i1286 = (int32_t)((uint32_t)i1286 + (uint32_t)1)) {
        int32_t t1287 = i1286 * 128;
        int32_t t1288 = t1287;
        vector_uint16_t v1289;
        asc_loadalign(v1289, buf1245 + t1288);
        vector_bool m1290;
        asc_lt_scalar(m1290, v1289, -32768, mask1252);
        asc_scatter((__ubuf__ uint16_t*)(buf1249 + 0), v1262, v1289, m1290);
    }
    asc_mem_bar(VST_VLD);
    ca_prim::ca_squeeze_store_init();
    vector_uint16_t v1291;
    asc_duplicate_scalar(v1291, 0, mask1252);
    vector_uint16_t iter1292 = v1291;
    for (int32_t i1293 = 0; i1293 < arg1243; i1293 = (int32_t)((uint32_t)i1293 + (uint32_t)1)) {
        int32_t t1294 = (int32_t)((uint32_t)i1293 * (uint32_t)128);
        int32_t t1295 = t1294;
        vector_uint16_t v1296;
        asc_loadalign(v1296, buf1242 + t1295);
        vector_uint16_t v1297;
        asc_add(v1297, iter1292, v1296, mask1252);
        int16_t t1298 = (int16_t)t1294;
        vector_uint16_t v1299;
        asc_arange(*(vector_int16_t*)&v1299, static_cast<int16_t>(t1298));
        vector_bool m1300;
        asc_eq_scalar(m1300, v1296, 1, mask1252);
        vector_uint16_t squeezed1301;
        ca_prim::ca_squeeze_store(buf1244 + 0, squeezed1301, _sua_buf1244, v1299, m1300);
        iter1292 = v1297;
    }
    for (int32_t i1302 = 0; i1302 < 1; i1302 = (int32_t)((uint32_t)i1302 + (uint32_t)1)) {
        ca_prim::ca_squeeze_store_finalize(buf1244 + 0, _sua_buf1244);
        vector_uint32_t &r1303 = (vector_uint32_t &)iter1292;
        vector_uint32_t v1304;
        asc_duplicate_scalar(v1304, 65535, mask1253);
        vector_uint32_t v1305;
        asc_and(v1305, r1303, v1304, mask1253);
        vector_uint32_t v1306;
        asc_shiftright_scalar(v1306, r1303, 16, mask1253);
        vector_uint32_t v1307;
        asc_add(v1307, v1305, v1306, mask1253);
        vector_uint32_t v1308;
        asc_reduce_sum(v1308, v1307, mask1253);
        vector_int32_t &r1309 = (vector_int32_t &)v1308;
        asc_storealign_1st(buf1250 + 0, r1309);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i1310 = 0; i1310 < 8; i1310 = (int32_t)((uint32_t)i1310 + (uint32_t)1)) {
        int32_t t1311 = i1310 * 64;
        int32_t t1312 = t1311;
        vector_uint32_t v1313;
        asc_loadalign_unpack(*( vector_uint16_t*)&v1313, (__ubuf__ uint16_t*) (buf1244 + t1312));
        vector_int32_t &r1314 = (vector_int32_t &)v1313;
        vector_int32_t v1315;
        asc_duplicate_scalar(v1315, -1, mask1253);
        vector_bool m1316;
        asc_eq_scalar(m1316, r1314, 65535, mask1253);
        vector_int32_t v1317;
        asc_select(v1317, v1315, r1314, m1316);
        asc_storealign(buf1251 + t1312, v1317, mask1253);
    }
    asc_mem_bar(VST_VLD);
}

__aicore__ inline void run(__ubuf__ uint8_t* shared_ca, const __gm__ uint64_t* peer_ptrs, uint64_t local_base, int32_t my_rank, KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss gm0_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm1_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm2_arg, KernelArgTensor_uint8_t_3d_Device_sss_sss gm3_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm23_arg, KernelArgTensor_bfloat16_t_1d_Device_s_s gm24_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm4_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm5_arg, KernelArgTensor_float_2d_Device_ss_ss gm25_arg, KernelArgTensor_float_2d_Device_ss_ss gm26_arg, KernelArgTensor_int64_t_1d_Device_s_s gm27_arg, KernelArgTensor_uint8_t_2d_Device_ds_ss gm28_arg, KernelArgTensor_float_3d_Device_sss_sss gm6_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm7_arg, KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss gm8_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm29_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm40_arg, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm30_arg, int64_t arg41, KernelArgTensor_bfloat16_t_2d_Device_ss_ss gm9_arg, KernelArgTensor_uint8_t_1d_Device_s_s gm10_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm11_arg, KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss gm12_arg, KernelArgTensor_float_2d_Device_ss_ss gm13_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm31_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm32_arg, KernelArgTensor_float_2d_Device_ss_ss gm33_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm14_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm15_arg, KernelArgTensor_float_2d_Device_ss_ss gm34_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm16_arg, KernelArgTensor_uint8_t_2d_Device_ds_ds gm17_arg, KernelArgTensor_int32_t_2d_Device_sd_ds gm18_arg, KernelArgTensor_int64_t_1d_Device_s_s gm35_arg, KernelArgTensor_int32_t_1d_Device_s_s gm19_arg, KernelArgTensor_int32_t_1d_Device_s_s gm20_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm36_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm21_arg, KernelArgTensor_uint16_t_2d_Device_ss_ss gm37_arg, KernelArgTensor_int32_t_2d_Device_ss_ss gm38_arg, KernelArgTensor_int32_t_1d_Device_s_s gm39_arg, KernelArgTensor_uint8_t_2d_Device_ss_ss gm22_arg, float arg42, float arg43)
{
    __gm__ fp8_e4m3fn_t* gm0 = gm0_arg.ptr;
    __gm__ uint8_t* gm1 = gm1_arg.ptr;
    __gm__ uint8_t* gm2 = gm2_arg.ptr;
    __gm__ uint8_t* gm3 = gm3_arg.ptr;
    __gm__ bfloat16_t* gm23 = gm23_arg.ptr;
    __gm__ bfloat16_t* gm24 = gm24_arg.ptr;
    __gm__ uint8_t* gm4 = gm4_arg.ptr;
    __gm__ uint8_t* gm5 = gm5_arg.ptr;
    __gm__ float* gm25 = gm25_arg.ptr;
    __gm__ float* gm26 = gm26_arg.ptr;
    __gm__ int64_t* gm27 = gm27_arg.ptr;
    __gm__ uint8_t* gm28 = gm28_arg.ptr;
    __gm__ float* gm6 = gm6_arg.ptr;
    __gm__ uint8_t* gm7 = gm7_arg.ptr;
    __gm__ fp8_e4m3fn_t* gm8 = gm8_arg.ptr;
    __gm__ uint8_t* gm29 = gm29_arg.ptr;
    __gm__ bfloat16_t* gm40 = gm40_arg.ptr;
    __gm__ bfloat16_t* gm30 = gm30_arg.ptr;
    __gm__ bfloat16_t* gm9 = gm9_arg.ptr;
    __gm__ uint8_t* gm10 = gm10_arg.ptr;
    __gm__ uint8_t* gm11 = gm11_arg.ptr;
    __gm__ bfloat16_t* gm12 = gm12_arg.ptr;
    __gm__ float* gm13 = gm13_arg.ptr;
    __gm__ uint8_t* gm31 = gm31_arg.ptr;
    __gm__ uint8_t* gm32 = gm32_arg.ptr;
    __gm__ float* gm33 = gm33_arg.ptr;
    __gm__ uint8_t* gm14 = gm14_arg.ptr;
    __gm__ uint8_t* gm15 = gm15_arg.ptr;
    __gm__ float* gm34 = gm34_arg.ptr;
    __gm__ uint8_t* gm16 = gm16_arg.ptr;
    __gm__ uint8_t* gm17 = gm17_arg.ptr;
    __gm__ int32_t* gm18 = gm18_arg.ptr;
    __gm__ int64_t* gm35 = gm35_arg.ptr;
    __gm__ int32_t* gm19 = gm19_arg.ptr;
    __gm__ int32_t* gm20 = gm20_arg.ptr;
    __gm__ int32_t* gm36 = gm36_arg.ptr;
    __gm__ int32_t* gm21 = gm21_arg.ptr;
    __gm__ uint16_t* gm37 = gm37_arg.ptr;
    __gm__ int32_t* gm38 = gm38_arg.ptr;
    __gm__ int32_t* gm39 = gm39_arg.ptr;
    __gm__ uint8_t* gm22 = gm22_arg.ptr;
    asc_init();
    asc_set_ctrl(0x1000000000000008ULL | (asc_get_ctrl() & (1ULL << 48)));  // reset CTRL like AscendC InitSocState
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
    asc_set_l0c2gm_config(0, 0, false);
    asc_set_l0c2gm_nz2nd(0, 0, 0);
    asc_set_l0c_copy_prequant(0);
    asc_set_l0c2gm_quant_post(0);
    asc_set_l0c2gm_relu_alpha(0);
    float ca_lrelu_alpha = 0.0f;
    asc_set_l0c2gm_lrelu_alpha(ca_lrelu_alpha);
    asc_set_l0c2gm_channel_para(0);
    asc_set_copy_pad_val(static_cast<uint32_t>(0));
    asc_set_ndim_pad_value(static_cast<uint32_t>(0));
    asc_set_gm2l1_pad(static_cast<uint32_t>(0));
    asc_set_l13d_padding(static_cast<uint64_t>(0));
    asc_set_l12l0_padding_val(static_cast<uint64_t>(0));

    __ubuf__ bfloat16_t* buf1318 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ubuf__ bfloat16_t* buf1319 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ubuf__ bfloat16_t* buf1320 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(4096);
    __ubuf__ bfloat16_t* buf1321 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(8704);
    __ubuf__ bfloat16_t* buf1322 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(16896);
    __ubuf__ bfloat16_t* buf1323 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(25088);
    __ubuf__ bfloat16_t* buf1324 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(33280);
    __ca__ bfloat16_t* buf1325 = (__ca__ bfloat16_t*)(uintptr_t)(uint64_t)(8192);
    __cb__ bfloat16_t* buf1326 = (__cb__ bfloat16_t*)(uintptr_t)(uint64_t)(57344);
    __ca__ fp4x2_e2m1_t* buf1327 = (__ca__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf1328 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf1329 = (__cc__ float*)(uintptr_t)(uint64_t)(32768);
    __cc__ float* buf1330 = (__cc__ float*)(uintptr_t)(uint64_t)(98304);
    __cc__ float* buf1331 = (__cc__ float*)(uintptr_t)(uint64_t)(65536);
    __cb__ fp4x2_e2m1_t* buf1332 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp4x2_e2m1_t* buf1333 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(8192);
    __cb__ fp4x2_e2m1_t* buf1334 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(24576);
    __cb__ fp4x2_e2m1_t* buf1335 = (__cb__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(16384);
    __cbuf__ fp8_e8m0_t* buf1336 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(37376);
    __cbuf__ fp8_e8m0_t* buf1337 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(37888);
    __cbuf__ fp8_e8m0_t* buf1338 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(38912);
    __cbuf__ fp8_e8m0_t* buf1339 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(38400);
    __cbuf__ fp4x2_e2m1_t* buf1340 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(4096);
    __cbuf__ fp4x2_e2m1_t* buf1341 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(12288);
    __cbuf__ fp4x2_e2m1_t* buf1342 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(28672);
    __cbuf__ fp4x2_e2m1_t* buf1343 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(20480);
    __cbuf__ fp8_e8m0_t* buf1344 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(36864);
    __cbuf__ fp4x2_e2m1_t* buf1345 = (__cbuf__ fp4x2_e2m1_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e8m0_t* buf1346 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(185344);
    __cbuf__ fp8_e4m3fn_t* buf1347 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(21504);
    __cbuf__ fp8_e8m0_t* buf1348 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(20480);
    __cbuf__ fp8_e4m3fn_t* buf1349 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf1350 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(32768);
    __cb__ fp8_e4m3fn_t* buf1351 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf1352 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf1353 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf1354 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e8m0_t* buf1355 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(354304);
    __cbuf__ fp8_e4m3fn_t* buf1356 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(190464);
    __cc__ float* buf1357 = (__cc__ float*)(uintptr_t)(uint64_t)(8192);
    __cbuf__ bfloat16_t* buf1358 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(348672);
    __cbuf__ bfloat16_t* buf1359 = (__cbuf__ bfloat16_t*)(uintptr_t)(uint64_t)(338432);
    __cc__ float* buf1360 = (__cc__ float*)(uintptr_t)(uint64_t)(7168);
    __cbuf__ fp8_e8m0_t* buf1361 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(329216);
    __cbuf__ fp8_e8m0_t* buf1362 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(40960);
    __cbuf__ fp8_e4m3fn_t* buf1363 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf1364 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(28672);
    __cb__ fp8_e4m3fn_t* buf1365 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf1366 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf1367 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e4m3fn_t* buf1368 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(42496);
    __cbuf__ fp8_e4m3fn_t* buf1369 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(99840);
    __cbuf__ fp8_e4m3fn_t* buf1370 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(157184);
    __cbuf__ fp8_e4m3fn_t* buf1371 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(271872);
    __cbuf__ fp8_e4m3fn_t* buf1372 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(214528);
    __cc__ float* buf1373 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e8m0_t* buf1374 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(185344);
    __cbuf__ fp8_e4m3fn_t* buf1375 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(21504);
    __cbuf__ fp8_e8m0_t* buf1376 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(20480);
    __cbuf__ fp8_e4m3fn_t* buf1377 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf1378 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(32768);
    __cb__ fp8_e4m3fn_t* buf1379 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf1380 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf1381 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cc__ float* buf1382 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e8m0_t* buf1383 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(329216);
    __cbuf__ fp8_e8m0_t* buf1384 = (__cbuf__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(40960);
    __cbuf__ fp8_e4m3fn_t* buf1385 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cb__ fp8_e4m3fn_t* buf1386 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(28672);
    __cb__ fp8_e4m3fn_t* buf1387 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __ca__ fp8_e4m3fn_t* buf1388 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(4096);
    __ca__ fp8_e4m3fn_t* buf1389 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(0);
    __cbuf__ fp8_e4m3fn_t* buf1390 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(42496);
    __cbuf__ fp8_e4m3fn_t* buf1391 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(99840);
    __cbuf__ fp8_e4m3fn_t* buf1392 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(157184);
    __cbuf__ fp8_e4m3fn_t* buf1393 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(271872);
    __cbuf__ fp8_e4m3fn_t* buf1394 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(214528);
    __cc__ float* buf1395 = (__cc__ float*)(uintptr_t)(uint64_t)(0);
    __ubuf__ bfloat16_t* buf1396 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ubuf__ float* buf1397 = (__ubuf__ float*)(uintptr_t)(uint64_t)(4096);
    __ubuf__ float* buf1398 = (__ubuf__ float*)(uintptr_t)(uint64_t)(5632);
    __ubuf__ bfloat16_t* buf1399 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(7168);
    __ubuf__ bfloat16_t* buf1400 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(9728);
    __ubuf__ float* buf1401 = (__ubuf__ float*)(uintptr_t)(uint64_t)(12288);
    __ubuf__ float* buf1402 = (__ubuf__ float*)(uintptr_t)(uint64_t)(17408);
    __ubuf__ uint8_t* buf1403 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(22528);
    __ubuf__ uint16_t* buf1404 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(23808);
    __ubuf__ uint8_t* buf1405 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(24064);
    __ubuf__ uint8_t* buf1406 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(24320);
    __ubuf__ bfloat16_t* buf1407 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(24576);
    __ubuf__ bfloat16_t* buf1408 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(25600);
    __ubuf__ float* buf1409 = (__ubuf__ float*)(uintptr_t)(uint64_t)(26624);
    __ubuf__ float* buf1410 = (__ubuf__ float*)(uintptr_t)(uint64_t)(27136);
    __ubuf__ float* buf1411 = (__ubuf__ float*)(uintptr_t)(uint64_t)(27648);
    __ubuf__ float* buf1412 = (__ubuf__ float*)(uintptr_t)(uint64_t)(29952);
    __ubuf__ uint8_t* buf1413 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(32000);
    __ubuf__ uint16_t* buf1414 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(32576);
    __ubuf__ uint16_t* buf1415 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(32704);
    __ubuf__ int32_t* buf1416 = (__ubuf__ int32_t*)(uintptr_t)(uint64_t)(33216);
    __ubuf__ int32_t* buf1417 = (__ubuf__ int32_t*)(uintptr_t)(uint64_t)(35264);
    __ubuf__ bfloat16_t* buf1418 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(0);
    __ubuf__ bfloat16_t* buf1419 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(4096);
    __ubuf__ float* buf1420 = (__ubuf__ float*)(uintptr_t)(uint64_t)(8192);
    __ubuf__ float* buf1421 = (__ubuf__ float*)(uintptr_t)(uint64_t)(9728 + ca_m::kUbShiftSin);
    __ubuf__ bfloat16_t* buf1422 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(11264 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf1423 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(13824 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1424 = (__ubuf__ float*)(uintptr_t)(uint64_t)(16384 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1425 = (__ubuf__ float*)(uintptr_t)(uint64_t)(21504 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf1426 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(26624 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf1427 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(28160 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf1428 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(28416 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf1429 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(28672 + ca_m::kUbShiftBody);
    __ubuf__ bfloat16_t* buf1430 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(29696 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1431 = (__ubuf__ float*)(uintptr_t)(uint64_t)(30720 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1432 = (__ubuf__ float*)(uintptr_t)(uint64_t)(31232 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1433 = (__ubuf__ float*)(uintptr_t)(uint64_t)(31744 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1434 = (__ubuf__ float*)(uintptr_t)(uint64_t)(34048 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf1435 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(36096 + ca_m::kUbShiftBody);
    __ubuf__ uint16_t* buf1436 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(36672 + ca_m::kUbShiftBody);
    __ubuf__ uint16_t* buf1437 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(36800 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1438 = (__ubuf__ float*)(uintptr_t)(uint64_t)(37312 + ca_m::kUbShiftBody);
    __ubuf__ float* buf1439 = (__ubuf__ float*)(uintptr_t)(uint64_t)(41408 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf1440 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(41664 + ca_m::kUbShiftBody);
    __ubuf__ uint8_t* buf1441 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(42048 + ca_m::kUbShiftSf);
    __ubuf__ uint8_t* buf1442 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(42304 + ca_m::kUbShiftSf);
    __ubuf__ uint8_t* buf1443 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(0);
    __ubuf__ uint8_t* buf1444 = (__ubuf__ uint8_t*)(uintptr_t)(uint64_t)(8192);
    __ubuf__ bfloat16_t* buf1445 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(8704);
    __ubuf__ bfloat16_t* buf1446 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(16896);
    __ubuf__ bfloat16_t* buf1447 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(25088);
    __ubuf__ bfloat16_t* buf1448 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(33280);
    __ubuf__ float* buf1449 = (__ubuf__ float*)(uintptr_t)(uint64_t)(41472);
    __ubuf__ bfloat16_t* buf1450 = (__ubuf__ bfloat16_t*)(uintptr_t)(uint64_t)(41600);
    __ubuf__ uint16_t* buf1451 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(41664);
    __ubuf__ uint16_t* buf1452 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(41920);
    __ubuf__ uint16_t* buf1453 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(42176);
    __ubuf__ uint16_t* buf1454 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(42432);
    __ubuf__ int32_t* buf1455 = (__ubuf__ int32_t*)(uintptr_t)(uint64_t)(42688);
    __ubuf__ int32_t* buf1456 = (__ubuf__ int32_t*)(uintptr_t)(uint64_t)(44736);
    __ubuf__ uint16_t* buf1457 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(44768);
    __ubuf__ int32_t* buf1458 = (__ubuf__ int32_t*)(uintptr_t)(uint64_t)(110304);
    __ubuf__ uint16_t* buf1459 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(118496);
    __ubuf__ uint16_t* buf1460 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(151264);
    __ubuf__ uint16_t* buf1461 = (__ubuf__ uint16_t*)(uintptr_t)(uint64_t)(152288);

    if ASCEND_IS_AIC {
        int32_t ld1462 = gm20[0];
        bool cmp1463 = ld1462 <= 512;
        if (cmp1463) {
        } else if (my_rank >= kResM) {
        } else {
            int64_t s1605 = static_cast<int64_t>(block_idx);
            int64_t t1606 = s1605 % 2;
            int64_t t1607 = s1605 / 2;
            if (t1607 < 12) {
            __cbuf__ fp8_e4m3fn_t* view_root1608 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1363) + 0);
            int64_t t1609 = t1606 * 2560;
            int64_t t1610 = t1609;
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(view_root1608 + 0), (__gm__ int8_t*)(gm0 + t1610), 5120, 0, kResM, 2560, 0, false);
            __cbuf__ fp8_e8m0_t* view_root1611 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1362) + 0);
            int64_t t1612 = t1606 * 10240;
            int64_t t1613 = (int64_t)((uint64_t)t1612 / (uint64_t)8);
            int64_t t1614 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm1) + (uint64_t)t1613);
            __gm__ fp8_e8m0_t* root1615 = (__gm__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(t1614);
            asc_lock(PIPE_MTE2, 1);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(40) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)(view_root1611 + 0), (__gm__ int16_t*)(root1615 + 0), 32, 0, 40, kResM, 0, false);
            asc_unlock(PIPE_MTE2, 1);
            __cbuf__ fp8_e8m0_t* view_root1616 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1361) + 0);
            int64_t t1617 = (int64_t)((uint64_t)s1605 * (uint64_t)71680);
            int64_t t1618 = (int64_t)((uint64_t)t1617 / (uint64_t)8);
            int64_t t1619 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm3) + (uint64_t)t1618);
            __gm__ fp8_e8m0_t* root1620 = (__gm__ fp8_e8m0_t*)(uintptr_t)(uint64_t)(t1619);
            asc_lock(PIPE_MTE2, 7);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(40) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root1616 + 0), (__gm__ int16_t*)(root1620 + 0), 80, 4, 40, 112, 0, false);
            asc_unlock(PIPE_MTE2, 7);
            int64_t iter1621 = 16;
            int64_t iter1622 = 112;
            int64_t iter1623 = 7;
            int64_t iter1624 = 1;
            int64_t iter1625 = 0;
            #pragma unroll 5
            for (int64_t i1626 = 0; i1626 < 5; i1626 = (int64_t)((uint64_t)i1626 + (uint64_t)1)) {
                int64_t t1627 = (int64_t)((uint64_t)s1605 * (uint64_t)5);
                int64_t t1628 = (int64_t)((uint64_t)t1627 + (uint64_t)i1626);
                int64_t t1629 = (int64_t)((uint64_t)t1628 * (uint64_t)57344);
                bool cmp1630 = iter1625 == 3;
                int64_t sel1631 = cmp1630 ? reinterpret_cast<uint64_t>(buf1372) : reinterpret_cast<uint64_t>(buf1371);
                bool cmp1632 = iter1625 == 2;
                int64_t sel1633 = cmp1632 ? reinterpret_cast<uint64_t>(buf1370) : sel1631;
                bool cmp1634 = iter1625 == 1;
                int64_t sel1635 = cmp1634 ? reinterpret_cast<uint64_t>(buf1369) : sel1633;
                bool cmp1636 = iter1625 == 0;
                int64_t sel1637 = cmp1636 ? reinterpret_cast<uint64_t>(buf1368) : sel1635;
                int64_t sel1638 = cmp1630 ? 5 : 6;
                int64_t sel1639 = cmp1632 ? 4 : sel1638;
                int64_t sel1640 = cmp1634 ? 3 : sel1639;
                int64_t sel1641 = cmp1636 ? 2 : sel1640;
                int64_t t1642 = iter1625 + 1;
                int64_t t1643 = (int64_t)((uint64_t)t1642 % (uint64_t)5);
                __cbuf__ fp8_e4m3fn_t* selected_root1644 = (__cbuf__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel1637);
                asc_lock(PIPE_MTE2, sel1641);
                {
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_set_gm2l1_loop1_stride(0, 0);
                    asc_set_gm2l1_loop2_stride(0, 0);
                    uint8_t dma_pad = static_cast<uint8_t>(0);
                    asc_set_gm2l1_pad(static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&dma_pad)));
                    asc_copy_gm2l1_align((__cbuf__ uint8_t*)((__cbuf__ uint8_t*)selected_root1644 + 0), (__gm__ uint8_t*)((__gm__ uint8_t*)gm2 + t1629), 1, 57344, 0, 0, false, static_cast<uint8_t>(4), (uint64_t)0, 57344);
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_set_gm2l1_loop1_stride(0, 0);
                    asc_set_gm2l1_loop2_stride(0, 0);
                    asc_set_gm2l1_pad(static_cast<uint32_t>(0));
                }
                asc_unlock(PIPE_MTE2, sel1641);
                int64_t iter1645 = iter1621;
                int64_t iter1646 = iter1622;
                int64_t iter1647 = iter1623;
                int64_t iter1648 = iter1624;
                int64_t iter1649 = 0;
                #pragma unroll 2
                for (int64_t i1650 = 0; i1650 < 2; i1650 = (int64_t)((uint64_t)i1650 + (uint64_t)1)) {
                    int64_t t1651 = i1626 * 2;
                    int64_t t1652 = t1651 + i1650;
                    bool cmp1653 = iter1649 == 0;
                    int64_t sel1654 = cmp1653 ? reinterpret_cast<uint64_t>(buf1367) : reinterpret_cast<uint64_t>(buf1366);
                    int64_t sel1655 = cmp1653 ? 8 : 9;
                    int64_t t1656 = iter1649 + 1;
                    int64_t t1657 = (int64_t)((uint64_t)t1656 % (uint64_t)2);
                    int64_t sel1658 = cmp1653 ? reinterpret_cast<uint64_t>(buf1365) : reinterpret_cast<uint64_t>(buf1364);
                    int64_t sel1659 = cmp1653 ? 10 : 11;
                    __ca__ fp8_e4m3fn_t* selected_root1660 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel1654);
                    int64_t t1661 = t1652 * 4096;
                    int64_t t1662 = t1661;
                    int64_t t1663 = t1652 * 8;
                    int64_t t1664 = t1663;
                    int64_t t1665 = t1664 * 512;
                    int64_t t1666 = t1662 - t1665;
                    int64_t t1667 = t1652 * 128;
                    int64_t t1668 = (int64_t)((uint64_t)t1664 / (uint64_t)2);
                    int64_t t1669 = t1668;
                    int64_t t1670 = t1669 * 32;
                    int64_t t1671 = t1667 - t1670;
                    uint64_t selected_root1672 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root1660)) / 16;
                    asc_lock(PIPE_MTE1, sel1655);
                    asc_lock(PIPE_MTE1, 1);
                    int32_t t1673 = (int32_t)t1663;
                    asc_copy_l12l0a(selected_root1660 + 0, view_root1608 + t1666, 0, t1673, 1, 8, 1, 1);
                    int64_t t1674 = t1671;
                    int32_t t1675 = (int32_t)t1669;
                    asc_copy_l12l0a_mx(selected_root1672, (__cbuf__ fp8_e8m0_t*)(view_root1611 + t1674), 0, t1675, 1, 4, 40, 4);
                    asc_unlock(PIPE_MTE1, 1);
                    asc_unlock(PIPE_MTE1, sel1655);
                    __cb__ fp8_e4m3fn_t* selected_root1676 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel1658);
                    int64_t t1677 = i1650 * 28672;
                    int64_t t1678 = t1677;
                    int64_t t1679 = i1650 * 8;
                    int64_t t1680 = t1679;
                    int64_t t1681 = t1680 * 3584;
                    int64_t t1682 = t1678 - t1681;
                    uint64_t selected_root1683 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root1676)) / 16;
                    asc_lock(PIPE_MTE1, sel1659);
                    asc_lock(PIPE_MTE1, sel1641);
                    asc_lock(PIPE_MTE1, 7);
                    int32_t t1684 = (int32_t)t1679;
                    asc_copy_l12l0b(selected_root1676 + 0, selected_root1644 + t1682, 0, t1684, 7, 8, 7, 7);
                    asc_copy_l12l0b_mx(selected_root1683, (__cbuf__ fp8_e8m0_t*)(view_root1616 + t1674), 0, t1675, 7, 4, 40, 4);
                    asc_unlock(PIPE_MTE1, 7);
                    asc_unlock(PIPE_MTE1, sel1641);
                    asc_unlock(PIPE_MTE1, sel1659);
                    bool cmp1685 = t1652 == 0;
                    bool cmp1686 = t1652 == 9;
                    int64_t sel1687 = cmp1686 ? 3 : 2;
                    int32_t t1688 = (int32_t)sel1687;
                    __cc__ float* selected_root1689 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf1373));
                    if (cmp1685) {
                        asc_lock(PIPE_M, sel1655);
                        asc_lock(PIPE_M, sel1659);
                        asc_mmad_mx(selected_root1689 + 0, selected_root1660, selected_root1676, 16, 256, 112, t1688, true, false, true);
                        asc_unlock(PIPE_M, sel1659);
                        asc_unlock(PIPE_M, sel1655);
                    } else {
                        asc_lock(PIPE_M, sel1655);
                        asc_lock(PIPE_M, sel1659);
                        asc_mmad_mx(selected_root1689 + 0, selected_root1660, selected_root1676, 16, 256, 112, t1688, true, false, false);
                        asc_unlock(PIPE_M, sel1659);
                        asc_unlock(PIPE_M, sel1655);
                    }
                    iter1645 = 16;
                    iter1646 = 112;
                    iter1647 = 7;
                    iter1648 = 1;
                    iter1649 = t1657;
                }
                iter1621 = iter1645;
                iter1622 = iter1646;
                iter1623 = iter1647;
                iter1624 = iter1648;
                iter1625 = t1643;
            }
            int64_t t1690 = t1606 * (ca_m::kM * 1792);
            int64_t t1691 = (int64_t)((uint64_t)t1607 * (uint64_t)112);
            int64_t t1692 = (int64_t)((uint64_t)t1690 + (uint64_t)t1691);
            int64_t t1693 = (int64_t)((uint64_t)t1692 * (uint64_t)4);
            int64_t t1694 = (int64_t)((uint64_t)t1693 / (uint64_t)32);
            int64_t t1695 = (int64_t)((uint64_t)t1694 * (uint64_t)8);
            __cc__ float* selected_root1696 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf1373));
            int32_t t1697 = (int32_t)iter1622;
            int64_t t1698 = t1695;
            asc_set_l0c2gm_nz2nd(1, 0, 0);
            ca_prim::asc_copy_l0c2gm(gm6 + t1698, selected_root1696, t1697, kResM, 1792, 16, 0, 0, 3, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
            }
            __cbuf__ bfloat16_t* view_root1699 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1359) + 0);
            int64_t t1700 = (int64_t)((uint64_t)t1607 * (uint64_t)320);
            asc_lock(PIPE_MTE2, 12);
            int64_t t1701 = t1700;
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz(view_root1699 + 0, gm9 + t1701, 10240, 0, kResM, 320, 0, false);
            asc_unlock(PIPE_MTE2, 12);
            __cbuf__ bfloat16_t* view_root1702 = reinterpret_cast<__cbuf__ bfloat16_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1358) + 0);
            int64_t t1703 = t1606 * 16;
            int64_t t1704 = t1703;
            int64_t t1705 = (int64_t)((uint64_t)t1701 / (uint64_t)16);
            int64_t t1706 = t1705 * 512;
            int64_t t1707 = (int64_t)((uint64_t)t1704 / (uint64_t)16);
            int64_t t1708 = t1707 * 256;
            int64_t t1709 = t1706 + t1708;
            asc_lock(PIPE_MTE2, 13);
            asc_set_gm2l1_pad(static_cast<uint32_t>(0u));
            asc_copy_gm2l1_align(view_root1702 + 0, gm12 + t1709, 20, 512, 0, 0, false, 4, 1024, 512);
            asc_unlock(PIPE_MTE2, 13);
            #pragma unroll 2
            for (int64_t i1710 = 0; i1710 < 2; i1710 = (int64_t)((uint64_t)i1710 + (uint64_t)1)) {
                __ca__ bfloat16_t* view_root1711 = reinterpret_cast<__ca__ bfloat16_t*>(reinterpret_cast<__ca__ uint8_t*>(buf1325) + 0);
                int64_t t1712 = i1710 * 2560;
                int64_t t1713 = t1712;
                int64_t t1714 = i1710 * 10;
                int64_t t1715 = t1714;
                int64_t t1716 = t1715 * 256;
                int64_t t1717 = t1713 - t1716;
                asc_lock(PIPE_MTE1, 14);
                asc_lock(PIPE_MTE1, 12);
                int32_t t1718 = (int32_t)t1714;
                asc_copy_l12l0a(view_root1711 + 0, view_root1699 + t1717, 0, t1718, 1, 10, 1, 1);
                asc_unlock(PIPE_MTE1, 12);
                asc_unlock(PIPE_MTE1, 14);
                __cb__ bfloat16_t* view_root1719 = reinterpret_cast<__cb__ bfloat16_t*>(reinterpret_cast<__cb__ uint8_t*>(buf1326) + 0);
                asc_lock(PIPE_MTE1, 15);
                asc_lock(PIPE_MTE1, 13);
                asc_copy_l12l0b(view_root1719 + 0, view_root1702 + t1717, 0, t1718, 1, 10, 1, 1);
                asc_unlock(PIPE_MTE1, 13);
                asc_unlock(PIPE_MTE1, 15);
                bool cmp1720 = i1710 == 0;
                bool cmp1721 = i1710 == 1;
                int64_t sel1722 = cmp1721 ? 3 : 2;
                int32_t t1723 = (int32_t)sel1722;
                __cc__ float* selected_root1724 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf1360));
                if (cmp1720) {
                    asc_lock(PIPE_M, 14);
                    asc_lock(PIPE_M, 15);
                    asc_mmad(selected_root1724 + 0, view_root1711, view_root1719, 16, 160, 16, t1723, true, false, true);
                    asc_unlock(PIPE_M, 15);
                    asc_unlock(PIPE_M, 14);
                } else {
                    asc_lock(PIPE_M, 14);
                    asc_lock(PIPE_M, 15);
                    asc_mmad(selected_root1724 + 0, view_root1711, view_root1719, 16, 160, 16, t1723, true, false, false);
                    asc_unlock(PIPE_M, 15);
                    asc_unlock(PIPE_M, 14);
                }
            }
            int64_t t1725 = (int64_t)((uint64_t)t1607 * (uint64_t)(ca_m::kM * 32));
            int64_t t1726 = t1725;
            int64_t t1727 = t1726 + t1704;
            __cc__ float* selected_root1728 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf1360));
            asc_set_l0c2gm_nz2nd(1, 0, 0);
            ca_prim::asc_copy_l0c2gm(gm13 + t1727, selected_root1728, 16, kResM, 32, 16, 0, 0, 3, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
            ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(8, 0));
            asc_sync_block_wait(PIPE_FIX, 8);
            ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(8, 2));
            asc_sync();
            int64_t t1729 = (int64_t)((uint64_t)s1605 * (uint64_t)163840);
            {
                asc_set_gm2l1_loop_size(1, 1);
                asc_set_gm2l1_loop1_stride(0, 0);
                asc_set_gm2l1_loop2_stride(0, 0);
                uint8_t dma_pad = static_cast<uint8_t>(0);
                asc_set_gm2l1_pad(static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&dma_pad)));
                asc_copy_gm2l1_align((__cbuf__ uint8_t*)((__cbuf__ uint8_t*)buf1356 + 0), (__gm__ uint8_t*)((__gm__ uint8_t*)gm10 + t1729), 1, 163840, 0, 0, false, static_cast<uint8_t>(4), (uint64_t)0, 163840);
                asc_set_gm2l1_loop_size(1, 1);
                asc_set_gm2l1_loop1_stride(0, 0);
                asc_set_gm2l1_loop2_stride(0, 0);
                asc_set_gm2l1_pad(static_cast<uint32_t>(0));
            }
            int64_t t1730 = (int64_t)((uint64_t)s1605 * (uint64_t)5120);
            __cbuf__ fp8_e8m0_t* view_root1731 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1355) + 0);
            __gm__ fp8_e8m0_t* view_root1732 = reinterpret_cast<__gm__ fp8_e8m0_t*>(reinterpret_cast<__gm__ uint8_t*>(gm11) + 0);
            int64_t t1733 = t1730;
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(20) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root1731 + 0), (__gm__ int16_t*)(view_root1732 + t1733), 40, 4, 20, 128, 0, false);
            asc_sync_block_wait(PIPE_S, 9);
            __cbuf__ fp8_e4m3fn_t* view_root1734 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1349) + 0);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(16) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(view_root1734 + 0), (__gm__ int8_t*)(gm8 + 0), 1280, 0, kResM, 1280, 0, false);
            __cbuf__ fp8_e8m0_t* view_root1735 = reinterpret_cast<__cbuf__ fp8_e8m0_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1348) + 0);
            asc_lock(PIPE_MTE2, 1);
            __gm__ fp8_e8m0_t* view_root1736 = reinterpret_cast<__gm__ fp8_e8m0_t*>(reinterpret_cast<__gm__ uint8_t*>(gm7) + 0);
            set_mte2_nz_para(((uint64_t)(0) << 48) | ((uint64_t)(20) << 32) | ((uint64_t)(1) << 16) | (uint64_t)(1));
            asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)(view_root1735 + 0), (__gm__ int16_t*)(view_root1736 + 0), 64, 0, 20, kResM, 0, false);
            asc_unlock(PIPE_MTE2, 1);
            int64_t iter1739 = 0;
            #pragma unroll 5
            for (int64_t i1740 = 0; i1740 < 5; i1740 = (int64_t)((uint64_t)i1740 + (uint64_t)1)) {
                bool cmp1741 = iter1739 == 0;
                int64_t sel1742 = cmp1741 ? reinterpret_cast<uint64_t>(buf1353) : reinterpret_cast<uint64_t>(buf1352);
                int64_t sel1743 = cmp1741 ? 4 : 5;
                int64_t t1744 = iter1739 + 1;
                int64_t t1745 = (int64_t)((uint64_t)t1744 % (uint64_t)2);
                int64_t sel1746 = cmp1741 ? reinterpret_cast<uint64_t>(buf1351) : reinterpret_cast<uint64_t>(buf1350);
                int64_t sel1747 = cmp1741 ? 6 : 7;
                __ca__ fp8_e4m3fn_t* selected_root1748 = (__ca__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel1742);
                int64_t t1749 = i1740 * 4096;
                int64_t t1750 = t1749;
                int64_t t1751 = i1740 * 8;
                int64_t t1752 = t1751;
                int64_t t1753 = t1752 * 512;
                int64_t t1754 = t1750 - t1753;
                int64_t t1755 = i1740 * 128;
                int64_t t1756 = (int64_t)((uint64_t)t1752 / (uint64_t)2);
                int64_t t1757 = t1756;
                int64_t t1758 = t1757 * 32;
                int64_t t1759 = t1755 - t1758;
                uint64_t selected_root1760 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root1748)) / 16;
                asc_lock(PIPE_MTE1, sel1743);
                asc_lock(PIPE_MTE1, 1);
                int32_t t1761 = (int32_t)t1751;
                asc_copy_l12l0a(selected_root1748 + 0, view_root1734 + t1754, 0, t1761, 1, 8, 1, 1);
                int64_t t1762 = t1759;
                int32_t t1763 = (int32_t)t1757;
                asc_copy_l12l0a_mx(selected_root1760, (__cbuf__ fp8_e8m0_t*)(view_root1735 + t1762), 0, t1763, 1, 4, 20, 4);
                asc_unlock(PIPE_MTE1, 1);
                asc_unlock(PIPE_MTE1, sel1743);
                __cb__ fp8_e4m3fn_t* selected_root1764 = (__cb__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(sel1746);
                __cbuf__ fp8_e4m3fn_t* view_root1765 = reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(reinterpret_cast<__cbuf__ uint8_t*>(buf1356) + 0);
                int64_t t1766 = i1740 * 32768;
                int64_t t1767 = t1766;
                int64_t t1768 = t1752 * 4096;
                int64_t t1769 = t1767 - t1768;
                uint64_t selected_root1770 = static_cast<uint64_t>(reinterpret_cast<uint64_t>(selected_root1764)) / 16;
                asc_lock(PIPE_MTE1, sel1747);
                asc_copy_l12l0b(selected_root1764 + 0, view_root1765 + t1769, 0, t1761, 8, 8, 8, 8);
                asc_copy_l12l0b_mx(selected_root1770, (__cbuf__ fp8_e8m0_t*)(view_root1731 + t1762), 0, t1763, 8, 4, 20, 4);
                asc_unlock(PIPE_MTE1, sel1747);
                bool cmp1771 = i1740 == 0;
                bool cmp1772 = i1740 == 4;
                int64_t sel1773 = cmp1772 ? 3 : 2;
                int32_t t1774 = (int32_t)sel1773;
                __cc__ float* selected_root1775 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf1357));
                if (cmp1771) {
                    asc_lock(PIPE_M, sel1743);
                    asc_lock(PIPE_M, sel1747);
                    asc_mmad_mx(selected_root1775 + 0, selected_root1748, selected_root1764, 16, 256, 128, t1774, true, false, true);
                    asc_unlock(PIPE_M, sel1747);
                    asc_unlock(PIPE_M, sel1743);
                } else {
                    asc_lock(PIPE_M, sel1743);
                    asc_lock(PIPE_M, sel1747);
                    asc_mmad_mx(selected_root1775 + 0, selected_root1748, selected_root1764, 16, 256, 128, t1774, true, false, false);
                    asc_unlock(PIPE_M, sel1747);
                    asc_unlock(PIPE_M, sel1743);
                }
                iter1739 = t1745;
            }
            __ubuf__ bfloat16_t* view_root1776 = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1319) + 0);
            __cc__ float* selected_root1777 = (__cc__ float*)(uintptr_t)(uint64_t)(reinterpret_cast<uint64_t>(buf1357));
            asc_sync_intra_wait(PIPE_FIX, 0);
            asc_set_l0c2gm_nz2nd(1, 0, 0);
            ca_prim::asc_copy_l0c2ub((__ubuf__ bfloat16_t*)view_root1776 + 0, selected_root1777, 128, 16, 128, 16, 0, static_cast<bool>(0), 0, 3, QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
            asc_sync_intra_arrive(PIPE_FIX, 0);
            asc_sync();
            asc_sync_block_wait(PIPE_S, 0);
            ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(1, 0));
            asc_sync_block_wait(PIPE_S, 1);
            ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(2, 2));
            int32_t ld1817 = gm20[0];
            if (ld1817 > 512) {
                const int32_t tok = my_rank;
                if (ld1817 > 32768) {
                    asc_sync();
                    asc_sync_block_wait(PIPE_S, 0);
                    ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(1, 0));
                    asc_sync_block_wait(PIPE_S, 1);
                    ffts_cross_core_sync(PIPE_FIX, ca_get_ffts_config(2, 2));
                    int32_t clen = gm21[tok];
                    int32_t n_cand_pages = (clen + 15) / 16;
                    ca_tp8::tp8_score_aic_1tok<2>(
                        s1605, tok, n_cand_pages, ld1817,
                        gm14, gm15, gm22, 8704, gm22, 8704, nullptr,
                        buf1345, buf1344,
                        buf1340, buf1341, buf1343, buf1342,
                        buf1336, buf1337, buf1339, buf1338,
                        buf1327,
                        buf1332, buf1333, buf1335, buf1334,
                        buf1328, buf1329, buf1331, buf1330,
                        reinterpret_cast<__ubuf__ bfloat16_t*>(0),
                        reinterpret_cast<__ubuf__ bfloat16_t*>(8192),
                        reinterpret_cast<__ubuf__ bfloat16_t*>(16384),
                        reinterpret_cast<__ubuf__ bfloat16_t*>(24576));
                } else {
                    int32_t n_tiles = (ld1817 + 127) / 128;
                    ca_tp8::tp8_score_aic_1tok<0>(
                        s1605, tok, n_tiles, ld1817,
                        gm14, gm15, gm16, gm16_arg.stride[0], gm17, gm17_arg.stride[0], gm18,
                        buf1345, buf1344,
                        buf1340, buf1341, buf1343, buf1342,
                        buf1336, buf1337, buf1339, buf1338,
                        buf1327,
                        buf1332, buf1333, buf1335, buf1334,
                        buf1328, buf1329, buf1331, buf1330,
                        reinterpret_cast<__ubuf__ bfloat16_t*>(0),
                        reinterpret_cast<__ubuf__ bfloat16_t*>(8192),
                        reinterpret_cast<__ubuf__ bfloat16_t*>(16384),
                        reinterpret_cast<__ubuf__ bfloat16_t*>(24576));
                }
            }
            asc_sync_intra_wait(PIPE_FIX, 0);
            asc_sync_intra_wait(PIPE_FIX, 16);
        }
    }

    if ASCEND_IS_AIV {
        int32_t ld2000 = gm20[0];
        bool cmp2001 = ld2000 <= 512;
        if (cmp2001) {
            int64_t s2002 = static_cast<int64_t>(block_idx);
            int64_t s2003 = asc_get_sub_block_id();
            int32_t ld2064 = gm20[0];
            int64_t t2065 = (int64_t)((uint64_t)s2002 * (uint64_t)2);
            int64_t t2066 = (int64_t)((uint64_t)t2065 + (uint64_t)s2003);
            bool cmp2067 = t2066 < ca_m::kM;
            if (cmp2067) {
                int32_t ld2068 = gm19[1];
                int64_t t2069 = (int64_t)ld2068;
                bool cmp2070 = t2066 < t2069;
                int32_t ifr2071;
                if (cmp2070) {
                    int64_t t2072 = t2066;
                    int64_t ld2073 = gm35[t2072];
                    int32_t t2074 = (int32_t)ld2073;
                    int32_t t2075 = (int32_t)((uint32_t)t2074 + (uint32_t)1);
                    int32_t t2076 = (int32_t)((uint32_t)ld2064 - (uint32_t)ld2068);
                    int32_t t2077 = (int32_t)t2066;
                    int32_t t2078 = (int32_t)((uint32_t)t2076 + (uint32_t)t2077);
                    int32_t t2079 = (int32_t)((uint32_t)t2078 + (uint32_t)1);
                    int32_t t2080 = (t2075 < t2079 ? t2075 : t2079);
                    int32_t t2081 = (t2080 > 0 ? t2080 : 0);
                    ifr2071 = t2081;
                } else {
                    ifr2071 = 0;
                }
                asc_lock(PIPE_V, 15);
                dsv41_w9_ca_3_v1_kernel_vf3(ifr2071, (__ubuf__ int32_t*)buf1416, (__ubuf__ int32_t*)buf1417);
                asc_unlock(PIPE_V, 15);
                int64_t t2082 = (int64_t)((uint64_t)t2066 * (uint64_t)16384);
                int64_t t2083 = (int64_t)((uint64_t)t2082 / (uint64_t)8);
                int64_t t2084 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm38) + (uint64_t)t2083);
                __gm__ int32_t* root2085 = (__gm__ int32_t*)(uintptr_t)(uint64_t)(t2084);
                __ubuf__ int32_t* view_root2086 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1416) + 0);
                asc_lock(PIPE_MTE3, 15);
                ca_prim::ca_copy_ub2gm_align((__gm__ int32_t*)root2085 + 0, (__ubuf__ int32_t*)view_root2086 + 0, 1, 2048, static_cast<uint8_t>(0), (uint64_t)0, 0);
                asc_unlock(PIPE_MTE3, 15);
                int64_t t2087 = (int64_t)((uint64_t)t2066 * (uint64_t)32);
                int64_t t2088 = (int64_t)((uint64_t)t2087 / (uint64_t)8);
                int64_t t2089 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm39) + (uint64_t)t2088);
                __gm__ int32_t* root2090 = (__gm__ int32_t*)(uintptr_t)(uint64_t)(t2089);
                __ubuf__ int32_t* view_root2091 = reinterpret_cast<__ubuf__ int32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1417) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ int32_t*)root2090 + 0, (__ubuf__ int32_t*)view_root2091 + 0, 1, 4, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
        } else if (my_rank >= kResM) {
            const int64_t wid = static_cast<int64_t>(block_idx) * 2 + asc_get_sub_block_id();
            ca_tp8::tp8_recv_worker<1>(
                shared_ca, local_base, my_rank, wid,
                gm38, gm39, ld2000, 0, gm19[1], gm35);
        } else {
            asc_sync_intra_arrive(PIPE_V, 0);
            int64_t s2092 = static_cast<int64_t>(block_idx);
            int64_t s2093 = asc_get_sub_block_id();
            int64_t s2094 = static_cast<int64_t>(asc_get_ctrl());
            int64_t t2095 = s2094 & -1153202979583557633;
            asc_set_ctrl(static_cast<uint64_t>(t2095));
            bool cmp2096 = s2093 == 0;
            int64_t t2097 = s2092 % 4;
            bool cmp2098 = t2097 == 3;
            bool sel2099 = cmp2096 ? true : cmp2098;
            if (sel2099) {
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1420 + 0), (__gm__ float*)((__gm__ uint8_t*)gm25 + 0), 1, static_cast<int64_t>(ca_m::kM * 256), 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1421 + 0), (__gm__ float*)((__gm__ uint8_t*)gm26 + 0), 1, static_cast<int64_t>(ca_m::kM * 256), 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
            }
            bool cmp2100 = s2092 < ca_m::kM;
            bool sel2101 = cmp2096 ? cmp2100 : false;
            int64_t t2102 = (int64_t)(uint8_t)sel2101;
            {
                ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf1423 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm23 + 0), t2102, 2560, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            bool cmp2103 = s2093 == 1;
            bool sel2104 = cmp2103 ? cmp2100 : false;
            if (sel2104) {
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)buf1430 + 0), (__gm__ bfloat16_t*)((__gm__ uint8_t*)gm24 + 0), 1, 1024, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                int64_t t2105 = (int64_t)((uint64_t)s2092 * (uint64_t)256);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1431 + 0), (__gm__ float*)((__gm__ uint8_t*)gm25 + t2105), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1432 + 0), (__gm__ float*)((__gm__ uint8_t*)gm26 + t2105), 1, 256, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
            }
            asc_sync();
            asc_sync_block_wait(PIPE_S, 8);
            if (sel2101) {
                int64_t t2106 = (int64_t)((uint64_t)s2092 * (uint64_t)7168);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1424 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2106), 1, 5120, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                int64_t t2107 = (int64_t)((uint64_t)s2092 + (uint64_t)ca_m::kM);
                int64_t t2108 = (int64_t)((uint64_t)t2107 * (uint64_t)7168);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1425 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2108), 1, 5120, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                }
                asc_sync();
                dsv41_w9_ca_3_v1_kernel_vf4((__ubuf__ float*)buf1424, (__ubuf__ float*)buf1425, arg42, (__ubuf__ bfloat16_t*)buf1423, (__ubuf__ bfloat16_t*)buf1422, (__ubuf__ uint8_t*)buf1428, (__ubuf__ uint8_t*)buf1426, (__ubuf__ uint8_t*)buf1427);
                asc_sync();
                int64_t t2109 = (int64_t)((uint64_t)s2092 * (uint64_t)10240);
                int64_t t2110 = (int64_t)((uint64_t)t2109 / (uint64_t)8);
                int64_t t2111 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm8) + (uint64_t)t2110);
                __gm__ fp8_e4m3fn_t* root2112 = (__gm__ fp8_e4m3fn_t*)(uintptr_t)(uint64_t)(t2111);
                __ubuf__ fp8_e4m3fn_t* view_root2113 = reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1426) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ fp8_e4m3fn_t*)root2112 + 0, (__ubuf__ fp8_e4m3fn_t*)view_root2113 + 0, 1, 1280, static_cast<uint8_t>(0), (uint64_t)0, 0);
                int64_t t2114 = (int64_t)((uint64_t)s2092 * (uint64_t)512);
                int64_t t2115 = (int64_t)((uint64_t)t2114 / (uint64_t)8);
                int64_t t2116 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm7) + (uint64_t)t2115);
                __gm__ uint8_t* root2117 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t2116);
                __ubuf__ uint8_t* view_root2118 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1427) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root2117 + 0, (__ubuf__ uint8_t*)view_root2118 + 0, 1, 64, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            asc_sync();
            ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(9, 0));
            asc_sync_block_wait(PIPE_MTE3, 9);
            ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(9, 2));
            if (sel2104) {
                int64_t t2119 = s2092;
                __gm__ int64_t* ptr2120 = (__gm__ int64_t*)(&gm27[t2119]);
                int64_t load_dev2121 = (int64_t)asc_load_dev((__gm__ uint64_t*)(ptr2120));
                bool cmp2122 = load_dev2121 >= 0;
                if (cmp2122) {
                    int64_t t2123 = (int64_t)((uint64_t)s2092 * (uint64_t)1792);
                    int64_t t2124 = (int64_t)((uint64_t)t2123 + (uint64_t)1280);
                    int64_t t2125 = (int64_t)((uint64_t)t2124 * (uint64_t)4);
                    {
                        ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1433 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2125), 1, 2048, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                    }
                    int64_t t2126 = (int64_t)((uint64_t)s2092 + (uint64_t)ca_m::kM);
                    int64_t t2127 = (int64_t)((uint64_t)t2126 * (uint64_t)1792);
                    int64_t t2128 = (int64_t)((uint64_t)t2127 + (uint64_t)1280);
                    int64_t t2129 = (int64_t)((uint64_t)t2128 * (uint64_t)4);
                    {
                        ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1434 + 0), (__gm__ float*)((__gm__ uint8_t*)gm6 + t2129), 1, 2048, 0, 0, false, static_cast<uint8_t>(0), (uint64_t)0, 0);
                    }
                    asc_sync();
                    __ubuf__ uint16_t* view_root2130 = reinterpret_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1435) + 0);
                    dsv41_w9_ca_3_v1_kernel_vf5((__ubuf__ float*)buf1433, (__ubuf__ float*)buf1434, arg43, (__ubuf__ bfloat16_t*)buf1430, (__ubuf__ bfloat16_t*)buf1429, (__ubuf__ float*)buf1431, (__ubuf__ float*)buf1432, (__ubuf__ uint16_t*)buf1437, (__ubuf__ uint16_t*)buf1436, (__ubuf__ uint8_t*)buf1435, (__ubuf__ uint16_t*)view_root2130);
                    asc_sync();
                    int64_t t2131 = (int64_t)((uint64_t)load_dev2121 * (uint64_t)17);
                    int64_t t2132 = load_dev2121 / 128;
                    int64_t t2133 = (int64_t)((uint64_t)t2132 * (uint64_t)arg41);
                    int64_t t2134 = (int64_t)((uint64_t)t2131 + (uint64_t)t2133);
                    int64_t t2135 = (int64_t)((uint64_t)t2134 * (uint64_t)256);
                    int64_t t2136 = (int64_t)((uint64_t)t2135 / (uint64_t)8);
                    int64_t t2137 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm28) + (uint64_t)t2136);
                    __gm__ uint8_t* root2138 = (__gm__ uint8_t*)(uintptr_t)(uint64_t)(t2137);
                    __ubuf__ uint8_t* view_root2139 = reinterpret_cast<__ubuf__ uint8_t*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1435) + 0);
                    ca_prim::ca_copy_ub2gm_align((__gm__ uint8_t*)root2138 + 0, (__ubuf__ uint8_t*)view_root2139 + 0, 1, 544, static_cast<uint8_t>(0), (uint64_t)0, 0);
                    asc_sync_pipe(PIPE_MTE3);
                }
            }
            bool cmp2140 = s2092 >= 8;
            bool cmp2141 = s2092 < 8 + (ca_m::kM / 2);
            bool sel2142 = cmp2140 ? cmp2141 : false;
            bool sel2143 = cmp2103 ? sel2142 : false;
            if (sel2143) {
                int64_t t2144 = (int64_t)((uint64_t)s2092 - (uint64_t)8);
                int64_t t2145 = (int64_t)((uint64_t)t2144 * (uint64_t)256);
                {
                    ca_prim::ca_copy_gm2ub_align((__ubuf__ float*)((__ubuf__ uint8_t*)buf1438 + 0), (__gm__ float*)((__gm__ uint8_t*)gm13 + t2145), 16, 256, 0, 0, false, static_cast<uint8_t>(0), static_cast<uint64_t>(ca_m::kM * 128), 256);
                }
                asc_sync();
                dsv41_w9_ca_3_v1_kernel_vf6((__ubuf__ float*)buf1438, (__ubuf__ float*)buf1439);
                asc_sync();
                int64_t t2146 = (int64_t)((uint64_t)t2144 * (uint64_t)2048);
                int64_t t2147 = (int64_t)((uint64_t)t2146 / (uint64_t)8);
                int64_t t2148 = (int64_t)((uint64_t)reinterpret_cast<uint64_t>(gm33) + (uint64_t)t2147);
                __gm__ float* root2149 = (__gm__ float*)(uintptr_t)(uint64_t)(t2148);
                __ubuf__ float* view_root2150 = reinterpret_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ uint8_t*>(buf1439) + 0);
                ca_prim::ca_copy_ub2gm_align((__gm__ float*)root2149 + 0, (__ubuf__ float*)view_root2150 + 0, 1, 256, static_cast<uint8_t>(0), (uint64_t)0, 0);
            }
            if (cmp2096) {
                asc_sync_intra_wait(PIPE_V, 0);
                ca_tp8::vf_rope_fp4_1tok(
                    (__ubuf__ bfloat16_t*)buf1418, (__ubuf__ float*)buf1421, (__ubuf__ float*)buf1420,
                    (__ubuf__ uint8_t*)buf1440, (__ubuf__ uint8_t*)buf1441, my_rank);
                asc_sync_intra_arrive(PIPE_V, 0);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                ca_prim::ca_copy_ub2gm_align(
                    gm31 + static_cast<int64_t>(my_rank) * 2048 + s2092 * 64,
                    (__ubuf__ uint8_t*)buf1440 + (my_rank & 1) * 64,
                    1, 64, static_cast<uint8_t>(0), 0, 0);
                uint32_t sf_u32 = reinterpret_cast<__ubuf__ uint32_t*>(buf1441)[my_rank & 1];
                reinterpret_cast<__ubuf__ uint32_t*>(buf1442)[0] = sf_u32;
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
                ca_prim::ca_copy_ub2gm_align(
                    gm32 + static_cast<int64_t>(my_rank) * 128 + s2092 * 4,
                    (__ubuf__ uint8_t*)buf1442,
                    1, 4, static_cast<uint8_t>(0), 0, 0);
            }
            asc_set_ctrl(static_cast<uint64_t>(s2094));
            asc_sync();
            ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(0, 2));
            ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(1, 0));
            asc_sync_block_wait(PIPE_S, 1);
            asc_sync_block_wait(PIPE_S, 2);
            int32_t ld2167 = gm20[0];
            int32_t ld2168 = gm19[1];
            if (ld2167 > 512) {
                const int64_t wid = s2092 * 2 + s2093;
                const int32_t tok = my_rank;
                int32_t n_tiles = (ld2167 + 127) / 128;
                if (ld2167 > 32768) {
                    int32_t clen = gm21[tok];
                    int32_t n_cand_pages = (clen + 15) / 16;
                    int32_t last_blk = (clen > 0) ? (clen - 1) : 0;
                    #pragma unroll 1
                    for (int64_t p = wid; p < static_cast<int64_t>(n_cand_pages); p += 64) {
                        for (int64_t b = 0; b < 16; ++b) {
                            int64_t bi = p * 16 + b;
                            if (bi > last_blk) bi = last_blk;
                            int32_t blk_id = gm36[static_cast<int64_t>(tok) * 2048 + bi];
                            if (blk_id < 0) blk_id = 0;
                            int32_t pg_idx = blk_id >> 4;
                            int32_t sub_blk = blk_id & 15;
                            int64_t phys = static_cast<int64_t>(gm18[pg_idx]);
                            ca_prim::ca_copy_gm2ub_align(
                                reinterpret_cast<__ubuf__ uint8_t*>(shared_ca + b * 512),
                                gm16 + phys * gm16_arg.stride[0] + static_cast<int64_t>(sub_blk) * 512,
                                1, 512, 0, 0, false, static_cast<uint8_t>(0), 0, 0);
                            ca_prim::ca_copy_gm2ub_align(
                                reinterpret_cast<__ubuf__ uint8_t*>(shared_ca + 8192 + b * 32),
                                gm17 + phys * gm17_arg.stride[0] + static_cast<int64_t>(sub_blk) * 32,
                                1, 32, 0, 0, false, static_cast<uint8_t>(0), 0, 0);
                        }
                        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                        ca_prim::ca_copy_ub2gm_align(
                            gm22 + p * 8704, shared_ca, 1, 8192, static_cast<uint8_t>(0), 0, 0);
                        ca_prim::ca_copy_ub2gm_align(
                            gm22 + p * 8704 + 8192, shared_ca + 8192, 1, 512, static_cast<uint8_t>(0), 0, 0);
                        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    }
                    asc_sync();
                    ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(0, 2));
                    ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(1, 0));
                    asc_sync_block_wait(PIPE_S, 1);
                    asc_sync_block_wait(PIPE_S, 2);
                    n_tiles = n_cand_pages;
                }
                ca_tp8::tp8_score_aiv_1tok<false, false>(
                    shared_ca, s2092, s2093, tok, n_tiles, 0,
                    gm34, gm37, nullptr);
                ffts_cross_core_sync(PIPE_MTE3, ca_get_ffts_config(5, 0));
                asc_sync_block_wait(PIPE_MTE2, 5);
                asc_sync();

                if (wid == 0) {
                    int32_t vis = ca_tp8::vis_ratio1(ld2167, ld2168, gm35, tok);
                    if (tok >= ld2168 || vis <= 512) {
                        asc_lock(PIPE_V, 7);
                        dsv41_w9_ca_3_v1_kernel_vf13(vis, (__ubuf__ int32_t*)buf1455, (__ubuf__ int32_t*)buf1456);
                        asc_unlock(PIPE_V, 7);
                    } else if (ld2167 > 32768) {
                        int32_t clen = gm21[tok];
                        int32_t n_pad256 = ((clen + 31) / 32) * 256;
                        if (n_pad256 < 512) n_pad256 = 512;
                        int32_t n_sc128 = ((clen + 15) / 16) * 128;
                        int32_t n_copy = (n_pad256 < n_sc128) ? n_pad256 : n_sc128;
                        int32_t causal_lim = ld2167 - ld2168 + tok + 1;
                        if (n_copy > 0) {
                            ca_prim::ca_copy_gm2ub_align(
                                (__ubuf__ uint16_t*)buf1459, gm37, 1,
                                static_cast<uint32_t>(n_copy * 2), 0, 0, false, static_cast<uint8_t>(0), 0, 0);
                        }
                        ca_prim::ca_copy_gm2ub_align(
                            (__ubuf__ int32_t*)buf1458, gm36 + static_cast<int64_t>(tok) * 2048,
                            1, 8192, 0, 0, false, static_cast<uint8_t>(0), 0, 0);
                        asc_sync();
                        dsv41_w9_ca_3_v1_kernel_vf14(
                            (__ubuf__ int32_t*)buf1458, (__ubuf__ uint16_t*)buf1459,
                            clen * 8, causal_lim, n_pad256 / 64);
                        dsv41_w9_ca_3_v1_kernel_vf15(
                            (__ubuf__ uint16_t*)buf1459, n_pad256 / 256,
                            static_cast<int16_t>(n_pad256 - 511),
                            (__ubuf__ uint16_t*)buf1461, n_pad256 / 128);
                        asc_lock(PIPE_V, 7);
                        dsv41_w9_ca_3_v1_kernel_vf16(
                            (__ubuf__ uint16_t*)buf1457, n_pad256 / 128,
                            (__ubuf__ uint16_t*)buf1460, (__ubuf__ uint16_t*)buf1461,
                            (__ubuf__ int32_t*)buf1458, clen * 8, vis,
                            (__ubuf__ uint16_t*)buf1457, (__ubuf__ int32_t*)buf1456,
                            (__ubuf__ int32_t*)buf1455);
                        asc_unlock(PIPE_V, 7);
                    } else {
                        int32_t clen = gm21[tok];
                        int32_t n_sc = ((ld2167 + 127) / 128) * 128;
                        int32_t n_pad256 = ((clen + 31) / 32) * 256;
                        if (n_pad256 < 512) n_pad256 = 512;
                        int32_t causal_lim = ld2167 - ld2168 + tok + 1;
                        ca_prim::ca_copy_gm2ub_align(
                            (__ubuf__ uint16_t*)buf1457, gm37, 1,
                            static_cast<uint32_t>(n_sc * 2), 0, 0, false, static_cast<uint8_t>(0), 0, 0);
                        ca_prim::ca_copy_gm2ub_align(
                            (__ubuf__ int32_t*)buf1458, gm36 + static_cast<int64_t>(tok) * 2048,
                            1, 8192, 0, 0, false, static_cast<uint8_t>(0), 0, 0);
                        asc_sync();
                        dsv41_w9_ca_3_v1_kernel_vf17(
                            (__ubuf__ int32_t*)buf1458, reinterpret_cast<__ubuf__ uint32_t*>(buf1457),
                            clen, causal_lim, reinterpret_cast<__ubuf__ uint32_t*>(buf1459), n_pad256 / 128);
                        dsv41_w9_ca_3_v1_kernel_vf18(
                            (__ubuf__ uint16_t*)buf1459, n_pad256 / 256,
                            static_cast<int16_t>(n_pad256 - 511),
                            (__ubuf__ uint16_t*)buf1461, n_pad256 / 128);
                        asc_lock(PIPE_V, 7);
                        dsv41_w9_ca_3_v1_kernel_vf19(
                            (__ubuf__ uint16_t*)buf1457, n_sc / 128,
                            (__ubuf__ uint16_t*)buf1460, (__ubuf__ uint16_t*)buf1461,
                            (__ubuf__ int32_t*)buf1458, clen, vis,
                            (__ubuf__ uint16_t*)buf1457, (__ubuf__ int32_t*)buf1456,
                            (__ubuf__ int32_t*)buf1455);
                        asc_unlock(PIPE_V, 7);
                    }
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                    int32_t my_len = buf1456[0];
                    bool use_1k = (ld2167 <= 16384) && (vis >= 512);
                    ca_tp8::tp8_owner_push_and_store(
                        shared_ca, peer_ptrs, local_base, my_rank,
                        (__ubuf__ int32_t*)buf1455, gm38, gm39, my_len, use_1k);
                }
                ca_tp8::tp8_recv_worker<1>(
                    shared_ca, local_base, my_rank, wid,
                    gm38, gm39, ld2167, 0, ld2168, gm35);
            }
        }
    }
}
}

__aicore__ __attribute__((noinline)) void w9_run3(
__ubuf__ uint8_t* shared_ca, const __gm__ uint64_t* packet,
const __gm__ uint64_t* peer_ptrs, uint64_t local_base, int32_t my_rank) {
    ca3::run(shared_ca, peer_ptrs, local_base, my_rank,
        {reinterpret_cast<decltype(ca3::KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss{}.ptr)>(packet[0])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[1])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[2])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_3d_Device_sss_sss{}.ptr)>(packet[3])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[4])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_bfloat16_t_1d_Device_s_s{}.ptr)>(packet[5])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[6])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[7])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[8])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[9])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[10])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ds_ss{}.ptr)>(packet[11]), {static_cast<int64_t>(packet[12])}},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_float_3d_Device_sss_sss{}.ptr)>(packet[13])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[14])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_fp8_e4m3fn_t_2d_Device_ss_ss{}.ptr)>(packet[15])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[16])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[17])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[18])},
        static_cast<int64_t>(packet[19]),
        {reinterpret_cast<decltype(ca3::KernelArgTensor_bfloat16_t_2d_Device_ss_ss{}.ptr)>(packet[22])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_1d_Device_s_s{}.ptr)>(packet[23])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[24])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_bfloat16_t_2d_nz4d_Device_ss_ss_ssss_ssss{}.ptr)>(packet[25])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[26])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[27])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[28])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[29])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[30])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[31])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_float_2d_Device_ss_ss{}.ptr)>(packet[32])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[33]), {static_cast<int64_t>(packet[34])}, {static_cast<int64_t>(packet[35])}},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ds_ds{}.ptr)>(packet[36]), {static_cast<int64_t>(packet[37])}, {static_cast<int64_t>(packet[38])}},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int32_t_2d_Device_sd_ds{}.ptr)>(packet[39]), {static_cast<int64_t>(packet[40])}, {static_cast<int64_t>(packet[41])}},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int64_t_1d_Device_s_s{}.ptr)>(packet[42])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[43])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[44])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[45])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[46])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint16_t_2d_Device_ss_ss{}.ptr)>(packet[47])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int32_t_2d_Device_ss_ss{}.ptr)>(packet[48])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_int32_t_1d_Device_s_s{}.ptr)>(packet[49])},
        {reinterpret_cast<decltype(ca3::KernelArgTensor_uint8_t_2d_Device_ss_ss{}.ptr)>(packet[50])},
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[20])),
        __builtin_bit_cast(float, static_cast<uint32_t>(packet[21]))
    );
}

__aicore__ __attribute__((noinline)) void w9_run_phase(
int32_t phase, __ubuf__ uint8_t* shared_ca, const __gm__ uint64_t* packet,
const __gm__ uint64_t* peer_ptrs, uint64_t local_base, int32_t my_rank) {
    if (phase < 4) w9_run2(shared_ca, packet, peer_ptrs, local_base, my_rank);
    else if (phase == 4) w9_run1(shared_ca, packet, peer_ptrs, local_base, my_rank);
    else w9_run3(shared_ca, packet, peer_ptrs, local_base, my_rank);
}
