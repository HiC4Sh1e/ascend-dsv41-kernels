#pragma once
#include <cstdint>
#include <deep_gemm/ascend.hpp>
#include "res_nz_fp8.hpp"

// Wave 7 Zero-GPQA-Degradation Native Precision Helpers for 32x Ascend 950DT (EP32, dav-3510):
//   - Direct-UB Slots 28..31 (completely disjoint from Slots 0..27; 0 changes to ResidentArgs / R6Launch!)
//   - W6_BF16_GATE_TP8 : 100% Native BF16 Router Gate [384, 5120], TP8 sharded [48, 5120] (18.75 MiB L2-pinned across 40L!)
//   - W6_W8_SHARED     : 100% Native W8A8 Shared Expert [2304, 5120] on the 18 SHARED_OWNERS_32 ranks
//   - W6_W4A8_MOE      : 100% Native W4A8 Routed Experts (MXFP8 act x MXFP4 weight via Dual-AIV UB->L1 streaming unpack)

// Helper for EP8_XSTRIPE_ALL: loads 8 contiguous [Rows, 128] stripes (FP4=64B, FP8=128B, BF16=256B) into one K1024 NZ16 L1 panel!
template<uint32_t Rows, typename T>
__aicore__ __forceinline__ void ep8_load_stripes(
    deep_gemm::l1_ptr<T, deep_gemm::Major::K> dst, __gm__ uint8_t* src, uint32_t kb) {
    constexpr uint32_t bytes = deep_gemm::is_fp4<T>() ? 64u : (sizeof(T) == 2u ? 256u : 128u);
    constexpr uint32_t stride_elems = deep_gemm::is_fp4<T>() ? 64u : 128u;
    constexpr uint32_t pitch = Rows * bytes;
    const deep_gemm::gm_ptr<T, deep_gemm::Major::K> stripe(stride_elems, reinterpret_cast<uintptr_t>(src + kb * 8u * pitch));
    deep_gemm::copy_gm_to_l1(dst, stripe, Rows, 128u, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             8u, 16u * bytes / 32u, pitch);
}

#ifndef RESIDENT_VERIFY_KRESM_DEFINED
#define RESIDENT_VERIFY_KRESM_DEFINED
#ifndef RESIDENT_VERIFY_M
#define RESIDENT_VERIFY_M 6
#endif
static constexpr int32_t kResM = RESIDENT_VERIFY_M;
static_assert(kResM == 6 || kResM == 8, "Resident Verify supports M in {6, 8}");
#endif

// Direct-UB dedicated slots (verified disjoint from Slots 0..27 & 41..45):
//   M=6: 28=XBf16 (64 KiB, 61,440 B), 29=GateTp8, 30=XFp8, 31=MoeMid8, 32..33=W8WoCrossData, 34..35=W8WoCrossFlags
//   M=8: 28..29=XBf16 (128 KiB, 81,920 B), 30=GateTp8, 31=XFp8, 32=MoeMid8, 33..36=W8WoCrossData, 37..38=W8WoCrossFlags
static constexpr uint64_t kW7SlotXBf16      = 28ull * 65536ull;
static constexpr uint64_t kW7SlotGateTp8    = ((kResM > 6) ? 30ull : 29ull) * 65536ull;
static constexpr uint64_t kW7GatePeerFlags  = kW7SlotGateTp8 + 32768ull; // 8 x 64B Intra8 peer flags
static constexpr uint64_t kW7GateLocalFlags = kW7SlotGateTp8 + 33280ull; // up to 4 x 64B local AIC flags
static constexpr uint64_t kW7GateSeq        = kW7SlotGateTp8 + 33536ull; // persistent monotonic int32
static constexpr uint64_t kW7SlotXFp8       = ((kResM > 6) ? 31ull : 30ull) * 65536ull;
static constexpr uint64_t kW7XFp8SfOff      = (kResM > 6) ? 40960ull : 32768ull; // [M,5120] FP8 = 30720 / 40960 B
static constexpr uint64_t kW7ShMidQOff      = (kResM > 6) ? 49152ull : 36864ull; // [M,320] FP8 = 1920 / 2560 B
static constexpr uint64_t kW7ShMidSfOff     = (kResM > 6) ? 53248ull : 38912ull; // [5,16] i16 = 160 B
static constexpr uint64_t kW7SlotMoeMid8    = ((kResM > 6) ? 32ull : 31ull) * 65536ull; // M=6: 1 slot (31); M=8: 2 slots (32..33, 128 KiB)
static constexpr uint64_t kW7MoeMid8SfOff   = (kResM > 6) ? 20480ull : 16384ull; // [M,2304] FP8 = 13824 / 18432 B
static constexpr uint64_t kW8WoCrossData    = ((kResM > 6) ? 34ull : 32ull) * 65536ull; // 2x (64 or 128 KiB) ping-pong
static constexpr uint64_t kW8WoCrossFlags   = ((kResM > 6) ? 38ull : 34ull) * 65536ull; // 2x 64 KiB readiness flags
static_assert(kW8WoCrossFlags + 2ull * 65536ull <= 41ull * 65536ull, "W7/W8 slots must stay below kTp8RouteMail (slot 41)");
static_assert(kW7XFp8SfOff >= static_cast<uint64_t>(kResM) * 5120ull);
static_assert(kW7ShMidSfOff + 256ull <= 65536ull);
static_assert(kW7MoeMid8SfOff >= static_cast<uint64_t>(kResM) * 2304ull && kW7MoeMid8SfOff + 1152ull <= 65536ull);

static constexpr uint32_t kUbNormWOff       = (kResM > 6) ? 31744u : 30720u; // ub_y_f32 [M,128] f32 ends at 27648 + M*512
static constexpr uint32_t kUbQ8Off          = (kResM > 6) ? 44032u : 43520u; // ub_bf [M,128] bf16 ends at 41984 + M*256
static constexpr uint32_t kUbSf8Off         = (kResM > 6) ? 45056u : 44544u; // ub_q8 [M,128] u8 ends at kUbQ8Off + M*128

static constexpr uint32_t kW7SF8Offset   = 0x03E00001u;
static constexpr uint32_t kW7SF8MinPlus  = 0x00800000u + kW7SF8Offset;

// Single-pass fused RMSNorm + BF16 + MXFP4 + MXFP8 emission on [M, 128] (used on SHARED_OWNERS_32 in Arm 2!):
// Computes normalized BF16 (41984u) and block-32 abs maxima ONCE in vector registers, emitting both:
//   - MXFP4 -> ub_y_q (32768u) + ub_sf_out (40448u)
//   - MXFP8 -> ub_q8  (43520u) + ub_sf8    (44544u)
__simd_vf__ __forceinline__ void vf_w7_rmsnorm_fp4_and_fp8_128(int32_t M) {
    __ubuf__ float* ub_y_f32     = reinterpret_cast<__ubuf__ float*>(27648u);
    __ubuf__ bfloat16_t* ub_nw   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbNormWOff);
    __ubuf__ uint8_t* ub_y_q     = reinterpret_cast<__ubuf__ uint8_t*>(32768u);
    __ubuf__ uint16_t* ub_sf_out = reinterpret_cast<__ubuf__ uint16_t*>(40448u);
    __ubuf__ bfloat16_t* ub_bf   = reinterpret_cast<__ubuf__ bfloat16_t*>(41984u);
    __ubuf__ uint8_t* ub_q8      = reinterpret_cast<__ubuf__ uint8_t*>(kUbQ8Off);
    __ubuf__ uint16_t* ub_sf8    = reinterpret_cast<__ubuf__ uint16_t*>(kUbSf8Off);

    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi; asc_not(m_hi, m_lo, m32);
    vector_bool bytes64  = asc_create_mask_b8(PAT_VL64);
    vector_bool bytes128 = asc_create_mask_b8(PAT_VL128);

    // Exact left-fold sum-of-squares matching res_inv_rms<10> (or r5_sum_sq under W6_SQ32!)
    __ubuf__ float* sq_src = reinterpret_cast<__ubuf__ float*>(37632u);
    vector_int32_t lane; asc_arange(lane, 0);
    vector_float inv, one;
    vector_float s_sq; asc_loadalign(s_sq, sq_src);
    #pragma unroll
    for (int i = 1; i < 10; ++i) {
        vector_float t_sq; asc_loadalign(t_sq, sq_src + i * 64);
        asc_add(s_sq, s_sq, t_sq, m32);
    }
    vector_int32_t sh32, sh16;
    asc_add_scalar(sh32, lane, 32, m32); asc_add_scalar(sh16, lane, 16, m32);
    vector_float hi_sq;
    asc_gather(hi_sq, s_sq, reinterpret_cast<vector_uint32_t&>(sh32)); asc_add(s_sq, s_sq, hi_sq, m32);
    asc_gather(hi_sq, s_sq, reinterpret_cast<vector_uint32_t&>(sh16)); asc_add(s_sq, s_sq, hi_sq, m32);
    asc_mul_scalar(s_sq, s_sq, 1.0f / 5120.0f, m32);
    asc_add_scalar(s_sq, s_sq, 1e-20f, m32);
    asc_sqrt(s_sq, s_sq, m32);
    asc_duplicate_scalar(one, 1.0f, m32);
    asc_div(inv, one, s_sq, m32);

    vector_bfloat16_t z_bf, vw; asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    vector_float w0, w1; asc_loadalign(vw, ub_nw);
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(w0), reinterpret_cast<vector_bfloat16_t&>(w1), z_bf, vw);
    vector_uint32_t z_u32, v_254, v_32, v_sf4_u32, v_sf8_u32;
    asc_duplicate_scalar(z_u32, 0u, m32); asc_duplicate_scalar(v_254, 254u, m32);
    asc_duplicate_scalar(v_32, 32u, m32);
    asc_duplicate_scalar(v_sf4_u32, 0u, m32); asc_duplicate_scalar(v_sf8_u32, 0u, m32);
    constexpr uint32_t kSF4Off = 0x00C00001u, kSF4Min = 0x00800000u + kSF4Off;

    #pragma unroll
    for (int32_t m = 0; m < kResM; ++m) {
        if (m < M) {
            vector_float v_inv, y0, y1;
            vector_uint32_t row;
            asc_duplicate_scalar(row, static_cast<uint32_t>(m), m32);
            asc_gather(v_inv, inv, row);
            asc_loadalign(y0, ub_y_f32 + m * 128); asc_loadalign(y1, ub_y_f32 + m * 128 + 64);
            asc_mul(y0, y0, v_inv, m32); asc_mul(y1, y1, v_inv, m32);
            asc_mul(y0, y0, w0, m32); asc_mul(y1, y1, w1, m32);
            vector_bfloat16_t rb0, rb1;
            asc_float2bfloat16_rn(rb0, y0, m32, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(rb1, y1, m32, ASC_POSITION_EVEN);
            asc_deintlv(rb0, rb1, rb0, rb1);
            asc_storealign(ub_bf + m * 128, rb0, m16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(y0), reinterpret_cast<vector_bfloat16_t&>(y1), z_bf, rb0);

            vector_float a0, a1, r0, r1, r2, r3, am0, am1;
            asc_abs(a0, y0, m32); asc_abs(a1, y1, m32);
            asc_reduce_max(r0, a0, m_lo); asc_gather(r0, r0, z_u32);
            asc_reduce_max(r1, a0, m_hi); asc_gather(r1, r1, z_u32);
            asc_reduce_max(r2, a1, m_lo); asc_gather(r2, r2, z_u32);
            asc_reduce_max(r3, a1, m_hi); asc_gather(r3, r3, z_u32);
            asc_select(am0, r0, r1, m_lo); asc_select(am1, r2, r3, m_lo);

            vector_bool ms0, ms1;
            asc_eq_scalar(ms0, lane, m, m32);
            asc_eq_scalar(ms1, lane, 16 + m, m32);

            // 1. Emit MXFP8 from shared (y0, y1, am0, am1) first (leaves y0, y1 untouched!)
            {
                vector_uint32_t u0 = reinterpret_cast<vector_uint32_t&>(am0);
                vector_uint32_t u1 = reinterpret_cast<vector_uint32_t&>(am1);
                vector_uint32_t e0, e1, l0, h0, l1, h1, p0, p1, iu0, iu1;
                asc_max_scalar(e0, u0, kW7SF8MinPlus, m32); asc_max_scalar(e1, u1, kW7SF8MinPlus, m32);
                asc_add_scalar(e0, e0, static_cast<uint32_t>(-kW7SF8Offset), m32);
                asc_add_scalar(e1, e1, static_cast<uint32_t>(-kW7SF8Offset), m32);
                asc_shiftright_scalar(e0, e0, 23u, m32); asc_shiftright_scalar(e1, e1, 23u, m32);
                asc_min(e0, e0, v_254, m32); asc_min(e1, e1, v_254, m32);
                asc_gather(l0, e0, z_u32); asc_gather(h0, e0, v_32);
                asc_shiftleft_scalar(h0, h0, 8u, m32); asc_or(p0, l0, h0, m32);
                asc_gather(l1, e1, z_u32); asc_gather(h1, e1, v_32);
                asc_shiftleft_scalar(h1, h1, 8u, m32); asc_or(p1, l1, h1, m32);
                asc_select(v_sf8_u32, p0, v_sf8_u32, ms0);
                asc_select(v_sf8_u32, p1, v_sf8_u32, ms1);
                asc_sub(iu0, v_254, e0, m32); asc_shiftleft_scalar(iu0, iu0, 23u, m32);
                asc_sub(iu1, v_254, e1, m32); asc_shiftleft_scalar(iu1, iu1, 23u, m32);
                vector_float z0, z1;
                asc_mul(z0, y0, reinterpret_cast<vector_float&>(iu0), m32);
                asc_mul(z1, y1, reinterpret_cast<vector_float&>(iu1), m32);
                vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(z0, m32, ASC_DISPERSE_FIRST_QUARTER);
                vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(z1, m32, ASC_DISPERSE_FIRST_QUARTER);
                vector_uint8_t e01, out8, tmp8;
                asc_deintlv(e01, tmp8, reinterpret_cast<vector_uint8_t&>(f0), reinterpret_cast<vector_uint8_t&>(f1));
                asc_deintlv(out8, tmp8, e01, e01);
                asc_storealign(ub_q8 + m * 128, out8, bytes128);
            }

            // 2. Emit MXFP4 from shared (y0, y1, am0, am1)
            {
                vector_uint32_t u0 = reinterpret_cast<vector_uint32_t&>(am0);
                vector_uint32_t u1 = reinterpret_cast<vector_uint32_t&>(am1);
                vector_uint32_t e0, e1, l0, h0, l1, h1, p0, p1, iu0, iu1;
                asc_max_scalar(e0, u0, kSF4Min, m32); asc_max_scalar(e1, u1, kSF4Min, m32);
                asc_add_scalar(e0, e0, static_cast<uint32_t>(-kSF4Off), m32);
                asc_add_scalar(e1, e1, static_cast<uint32_t>(-kSF4Off), m32);
                asc_shiftright_scalar(e0, e0, 23u, m32); asc_shiftright_scalar(e1, e1, 23u, m32);
                asc_min(e0, e0, v_254, m32); asc_min(e1, e1, v_254, m32);
                asc_gather(l0, e0, z_u32); asc_gather(h0, e0, v_32);
                asc_shiftleft_scalar(h0, h0, 8u, m32); asc_or(p0, l0, h0, m32);
                asc_gather(l1, e1, z_u32); asc_gather(h1, e1, v_32);
                asc_shiftleft_scalar(h1, h1, 8u, m32); asc_or(p1, l1, h1, m32);
                asc_select(v_sf4_u32, p0, v_sf4_u32, ms0);
                asc_select(v_sf4_u32, p1, v_sf4_u32, ms1);
                asc_sub(iu0, v_254, e0, m32); asc_shiftleft_scalar(iu0, iu0, 23u, m32);
                asc_sub(iu1, v_254, e1, m32); asc_shiftleft_scalar(iu1, iu1, 23u, m32);
                asc_mul(y0, y0, reinterpret_cast<vector_float&>(iu0), m32);
                asc_mul(y1, y1, reinterpret_cast<vector_float&>(iu1), m32);
                vector_bfloat16_t s0, s1;
                asc_float2bfloat16_rn(s0, y0, m32, ASC_POSITION_EVEN);
                asc_float2bfloat16_rn(s1, y1, m32, ASC_POSITION_EVEN);
                asc_deintlv(s0, s1, s0, s1);
                vector_fp4x2_e2m1_t fp4_v = asc_bfloat162e2m1x2_rn(s0, m16, ASC_DISPERSE_FIRST_QUARTER);
                vector_uint8_t t1, out4, tmp4;
                asc_deintlv(t1, tmp4, reinterpret_cast<vector_uint8_t&>(fp4_v), reinterpret_cast<vector_uint8_t&>(fp4_v));
                asc_deintlv(out4, tmp4, t1, t1);
                asc_storealign(ub_y_q + m * 64, out4, bytes64);
            }
        }
    }
    vector_uint16_t sf4_ev, sf4_od, sf8_ev, sf8_od;
    asc_deintlv(sf4_ev, sf4_od, reinterpret_cast<vector_uint16_t&>(v_sf4_u32), reinterpret_cast<vector_uint16_t&>(v_sf4_u32));
    asc_deintlv(sf8_ev, sf8_od, reinterpret_cast<vector_uint16_t&>(v_sf8_u32), reinterpret_cast<vector_uint16_t&>(v_sf8_u32));
    asc_storealign(ub_sf_out, sf4_ev, m16);
    asc_storealign(ub_sf8,    sf8_ev, m16);
}

template<uint16_t kOff16, uint16_t kMin16>
__simd_callee__ __forceinline__ void ep8_bf16_b32_scales(
    vector_bfloat16_t rb0, vector_bfloat16_t z_bf,
    vector_uint16_t v_7fff, vector_uint16_t v254_16, vector_uint16_t idx_b32,
    vector_bool m16,
    vector_uint16_t& p16_out, vector_float& iu0, vector_float& iu1) {
    vector_uint16_t mag, dbmax, db_ev, db_od, b32, e16, inv16, e_ev, e_od;
    asc_and(mag, reinterpret_cast<vector_uint16_t&>(rb0), v_7fff, m16);
    asc_reduce_max_datablock(dbmax, mag, m16); // dbmax[0..7] = max of 8 x 16-elem blocks
    asc_deintlv(db_ev, db_od, dbmax, dbmax);
    asc_max(b32, db_ev, db_od, m16);           // b32[0..3] = 4 x 32-elem block maxima
    asc_max_scalar(e16, b32, kMin16, m16);
    asc_add_scalar(e16, e16, static_cast<uint16_t>(0u - kOff16), m16);
    e16 = asc_shiftright_scalar(e16, static_cast<uint16_t>(7u), m16);
    asc_min_scalar(e16, e16, static_cast<uint16_t>(254u), m16);
    asc_sub(inv16, v254_16, e16, m16);
    inv16 = asc_shiftleft_scalar(inv16, static_cast<uint16_t>(7u), m16);
    asc_gather(inv16, inv16, idx_b32);
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(iu0), reinterpret_cast<vector_bfloat16_t&>(iu1),
              z_bf, reinterpret_cast<vector_bfloat16_t&>(inv16));
    asc_deintlv(e_ev, e_od, e16, e16);         // e_ev[0..1]={e0,e2}, e_od[0..1]={e1,e3}
    e_od = asc_shiftleft_scalar(e_od, static_cast<uint16_t>(8u), m16);
    asc_or(p16_out, e_ev, e_od, m16);          // p16_out[0]=e0|(e1<<8), p16_out[1]=e2|(e3<<8)
}

// EXACT <kOff16, kMin16> parameter order matching ep8_bf16_b32_scales!
template<uint16_t kOff16, uint16_t kMin16>
__simd_callee__ __forceinline__ void ep8_bf16_b32_scales_from_b32(
    vector_uint16_t b32, vector_bfloat16_t z_bf,
    vector_uint16_t v254_16, vector_uint16_t idx_b32,
    vector_bool m16,
    vector_uint16_t& p16_out, vector_float& iu0, vector_float& iu1) {
    static_assert(kMin16 > kOff16, "kMin16 must exceed kOff16 (kMin16 = kOff16 + 0x0080)");
    vector_uint16_t e16, inv16, e_ev, e_od;
    asc_max_scalar(e16, b32, kMin16, m16);
    asc_add_scalar(e16, e16, static_cast<uint16_t>(0u - kOff16), m16);
    e16 = asc_shiftright_scalar(e16, static_cast<uint16_t>(7u), m16);
    asc_min_scalar(e16, e16, static_cast<uint16_t>(254u), m16);
    asc_sub(inv16, v254_16, e16, m16);
    inv16 = asc_shiftleft_scalar(inv16, static_cast<uint16_t>(7u), m16);
    asc_gather(inv16, inv16, idx_b32);
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(iu0), reinterpret_cast<vector_bfloat16_t&>(iu1),
              z_bf, reinterpret_cast<vector_bfloat16_t&>(inv16));
    asc_deintlv(e_ev, e_od, e16, e16);
    e_od = asc_shiftleft_scalar(e_od, static_cast<uint16_t>(8u), m16);
    asc_or(p16_out, e_ev, e_od, m16);
}

// EP8_EARLY_GATE_FP8_BF16 Part 1 (BEFORE bar 10): emit BF16 (SlotXBf16) + MXFP8 (kW7SlotXFp8) so BOTH Gate AND Shared W13 launch immediately!
// MXFP4 quantization & GM store (x_q, x_sf) runs AFTER bar 10 completely hidden behind Gate + Top-6 + Shared W13!
__simd_vf__ __forceinline__ void vf_ep8_rmsnorm_bf16_fp8_128(int32_t M) {
    __ubuf__ float* ub_y_f32     = reinterpret_cast<__ubuf__ float*>(27648u);
    __ubuf__ bfloat16_t* ub_nw   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbNormWOff);
    __ubuf__ bfloat16_t* ub_bf   = reinterpret_cast<__ubuf__ bfloat16_t*>(41984u);
    __ubuf__ uint8_t* ub_q8      = reinterpret_cast<__ubuf__ uint8_t*>(kUbQ8Off);
    __ubuf__ uint16_t* ub_sf8    = reinterpret_cast<__ubuf__ uint16_t*>(kUbSf8Off);
    __ubuf__ float* sq_src       = reinterpret_cast<__ubuf__ float*>(37632u);

    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m_lo = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi; asc_not(m_hi, m_lo, m32);
    vector_bool bytes128 = asc_create_mask_b8(PAT_VL128);

    vector_int32_t lane; asc_arange(lane, 0);
    vector_float inv, one;
    vector_float s_sq; asc_loadalign(s_sq, sq_src);
    #pragma unroll
    for (int i = 1; i < 10; ++i) {
        vector_float t_sq; asc_loadalign(t_sq, sq_src + i * 64);
        asc_add(s_sq, s_sq, t_sq, m32);
    }
    vector_int32_t sh32, sh16;
    asc_add_scalar(sh32, lane, 32, m32); asc_add_scalar(sh16, lane, 16, m32);
    vector_float hi_sq;
    asc_gather(hi_sq, s_sq, reinterpret_cast<vector_uint32_t&>(sh32)); asc_add(s_sq, s_sq, hi_sq, m32);
    asc_gather(hi_sq, s_sq, reinterpret_cast<vector_uint32_t&>(sh16)); asc_add(s_sq, s_sq, hi_sq, m32);
    asc_mul_scalar(s_sq, s_sq, 1.0f / 5120.0f, m32);
    asc_add_scalar(s_sq, s_sq, 1e-20f, m32);
    asc_sqrt(s_sq, s_sq, m32);
    asc_duplicate_scalar(one, 1.0f, m32);
    asc_div(inv, one, s_sq, m32);

    vector_bfloat16_t z_bf, vw; asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    vector_float w0, w1; asc_loadalign(vw, ub_nw);
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(w0), reinterpret_cast<vector_bfloat16_t&>(w1), z_bf, vw);
    vector_int16_t lane_i16; asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t&>(lane_i16);
    vector_uint16_t v_7fff, v254_16, v_15, lane_mod16, v_sf8_16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m16);
    asc_duplicate_scalar(v_15, static_cast<uint16_t>(15u), m16);
    asc_duplicate_scalar(v_sf8_16, static_cast<uint16_t>(0u), m16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m16);
    vector_uint16_t idx_01  = asc_shiftright_scalar(lane16, static_cast<uint16_t>(4u), m16);
    asc_and(lane_mod16, lane16, v_15, m16);
    vector_bool m32_b16 = asc_create_mask_b16(PAT_VL32);

    #pragma unroll
    for (int32_t m = 0; m < kResM; ++m) {
        if (m < M) {
            vector_float v_inv, y0, y1;
            vector_uint32_t row;
            asc_duplicate_scalar(row, static_cast<uint32_t>(m), m32);
            asc_gather(v_inv, inv, row);
            asc_loadalign(y0, ub_y_f32 + m * 128); asc_loadalign(y1, ub_y_f32 + m * 128 + 64);
            asc_mul(y0, y0, v_inv, m32); asc_mul(y1, y1, v_inv, m32);
            asc_mul(y0, y0, w0, m32); asc_mul(y1, y1, w1, m32);
            vector_bfloat16_t rb0, rb1;
            asc_float2bfloat16_rn(rb0, y0, m32, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(rb1, y1, m32, ASC_POSITION_EVEN);
            asc_deintlv(rb0, rb1, rb0, rb1);
            asc_storealign(ub_bf + m * 128, rb0, m16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(y0), reinterpret_cast<vector_bfloat16_t&>(y1), z_bf, rb0);

            vector_uint16_t p16, p16_brc;
            vector_float iu0, iu1;
#ifdef DSV41_ROUTED_W4A8
            // CANN dynamic MX uses floor(log2(amax)) - 8 for E4M3.
            ep8_bf16_b32_scales<0x0400u, 0x0400u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
#else
            ep8_bf16_b32_scales<0x03E1u, 0x0461u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
#endif
            asc_gather(p16_brc, p16, idx_01);
            vector_bool ms;
            asc_eq_scalar(ms, lane_mod16, static_cast<uint16_t>(m), m16);
            asc_and(ms, ms, m32_b16, m16);
            asc_select(v_sf8_16, p16_brc, v_sf8_16, ms);
            asc_mul(y0, y0, iu0, m32);
            asc_mul(y1, y1, iu1, m32);
#ifdef DSV41_ROUTED_W4A8
            asc_min_scalar(y0, y0, 448.0f, m32);
            asc_max_scalar(y0, y0, -448.0f, m32);
            asc_min_scalar(y1, y1, 448.0f, m32);
            asc_max_scalar(y1, y1, -448.0f, m32);
#endif
            vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(y0, m32, ASC_DISPERSE_FIRST_QUARTER);
            vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(y1, m32, ASC_DISPERSE_FIRST_QUARTER);
            vector_uint8_t e01, out8, tmp8;
            asc_deintlv(e01, tmp8, reinterpret_cast<vector_uint8_t&>(f0), reinterpret_cast<vector_uint8_t&>(f1));
            asc_deintlv(out8, tmp8, e01, e01);
            asc_storealign(ub_q8 + m * 128, out8, bytes128);
        }
    }
    asc_storealign(ub_sf8, v_sf8_16, m16);
}

// EP8_EARLY_GATE_FP8_BF16 Part 2 (AFTER bar 10, overlapped with Gate + Top-6 + Shared W13!):
// Exact 0-ULP MXFP4 quantization directly from UB-resident ub_bf (41984u)!
__simd_vf__ __forceinline__ void vf_ep8_quant_fp4_only_128(int32_t M) {
    __ubuf__ uint8_t* ub_y_q     = reinterpret_cast<__ubuf__ uint8_t*>(32768u);
    __ubuf__ uint16_t* ub_sf_out = reinterpret_cast<__ubuf__ uint16_t*>(40448u);
    __ubuf__ bfloat16_t* ub_bf   = reinterpret_cast<__ubuf__ bfloat16_t*>(41984u);

    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bool bytes64 = asc_create_mask_b8(PAT_VL64);

    vector_bfloat16_t z_bf; asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m16);
    vector_int16_t lane_i16; asc_arange(lane_i16, 0);
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t&>(lane_i16);
    vector_uint16_t v_7fff, v254_16, v_15, lane_mod16, v_sf4_16;
    asc_duplicate_scalar(v_7fff, static_cast<uint16_t>(0x7FFFu), m16);
    asc_duplicate_scalar(v254_16, static_cast<uint16_t>(254u), m16);
    asc_duplicate_scalar(v_15, static_cast<uint16_t>(15u), m16);
    asc_duplicate_scalar(v_sf4_16, static_cast<uint16_t>(0u), m16);
    vector_uint16_t idx_b32 = asc_shiftright_scalar(lane16, static_cast<uint16_t>(5u), m16);
    vector_uint16_t idx_01  = asc_shiftright_scalar(lane16, static_cast<uint16_t>(4u), m16);
    asc_and(lane_mod16, lane16, v_15, m16);
    vector_bool m32_b16 = asc_create_mask_b16(PAT_VL32);

    #pragma unroll
    for (int32_t m = 0; m < kResM; ++m) {
        if (m < M) {
            vector_bfloat16_t rb0;
            asc_loadalign(rb0, ub_bf + m * 128);
            vector_float y0, y1;
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(y0), reinterpret_cast<vector_bfloat16_t&>(y1), z_bf, rb0);

            vector_uint16_t p16, p16_brc;
            vector_float iu0, iu1;
            ep8_bf16_b32_scales<0x00C1u, 0x0141u>(rb0, z_bf, v_7fff, v254_16, idx_b32, m16, p16, iu0, iu1);
            asc_gather(p16_brc, p16, idx_01);
            vector_bool ms;
            asc_eq_scalar(ms, lane_mod16, static_cast<uint16_t>(m), m16);
            asc_and(ms, ms, m32_b16, m16);
            asc_select(v_sf4_16, p16_brc, v_sf4_16, ms);
            asc_mul(y0, y0, iu0, m32);
            asc_mul(y1, y1, iu1, m32);
            vector_bfloat16_t s0, s1;
            asc_float2bfloat16_rn(s0, y0, m32, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(s1, y1, m32, ASC_POSITION_EVEN);
            asc_deintlv(s0, s1, s0, s1);
            vector_fp4x2_e2m1_t fp4_v = asc_bfloat162e2m1x2_rn(s0, m16, ASC_DISPERSE_FIRST_QUARTER);
            vector_uint8_t t1, out4, tmp4;
            asc_deintlv(t1, tmp4, reinterpret_cast<vector_uint8_t&>(fp4_v), reinterpret_cast<vector_uint8_t&>(fp4_v));
            asc_deintlv(out4, tmp4, t1, t1);
            asc_storealign(ub_y_q + m * 64, out4, bytes64);
        }
    }
    asc_storealign(ub_sf_out, v_sf4_16, m16);
}


// Lossless E2M1 -> E4M3FN unpack (512 nibbles = 256 packed bytes -> 512 FP8 bytes in 6 ALU ops/iter!):
// E4M3FN(q8) == 2^-6 * E2M1(n) for all 16 nibble values (including +-0 and subnormal +-0.5),
// compensated losslessly by +6 on the host UE8M0 weight scale.
__simd_vf__ __forceinline__ void vf_w7_unpack_fp4_to_fp8(
    __ubuf__ uint8_t* ub_in, __ubuf__ uint8_t* ub_out, int32_t n_vec256) {
    vector_bool m8 = asc_create_mask_b8(PAT_ALL);
    vector_int8_t m_9c;
    asc_duplicate_scalar(m_9c, static_cast<int8_t>(0x9Cu), m8);
    __ubuf__ int8_t* in_s8  = reinterpret_cast<__ubuf__ int8_t*>(ub_in);
    __ubuf__ int8_t* out_s8 = reinterpret_cast<__ubuf__ int8_t*>(ub_out);
    #pragma unroll 1
    for (int32_t i = 0; i < n_vec256; ++i) {
        vector_int8_t w, ev, od, out0, out1;
        asc_loadalign(w, in_s8 + i * 256);
        ev = asc_shiftleft_scalar(w, 4, m8);
        ev = asc_shiftright_scalar(ev, 2, m8);
        asc_and(ev, ev, m_9c, m8);

        od = asc_shiftright_scalar(w, 2, m8);
        asc_and(od, od, m_9c, m8);

        asc_intlv(out0, out1, ev, od);
        asc_storealign(out_s8 + i * 512,       out0, m8);
        asc_storealign(out_s8 + i * 512 + 256, out1, m8);
    }
}

#ifdef DSV41_W4A8_DIGITS
#include "w4a8_digits.hpp"
#endif
template <bool Routed, int Rows, bool Digits = false>
__simd_callee__ __forceinline__ void w7_swiglu_quant_impl(
    __ubuf__ float* ub_w13, __ubuf__ float* ub_w,
    __ubuf__ uint8_t* ub_q, __ubuf__ int16_t* ub_sf, int32_t M) {
    // Shared experts use the original paired-row stride and exponent policy.
    // Routed experts match BF16 QuantMatmul + default DynamicMxQuant (E4M3).
    constexpr uint32_t offset = Routed ? (8u << 23) : kW7SF8Offset;
    constexpr uint32_t minimum = Routed ? offset : (1u << 23) + offset;
    vector_bool m_all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_b16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m_b8  = asc_create_mask_b8(PAT_ALL);
    vector_bool m_lo  = asc_create_mask_b32(PAT_VL32);
    vector_bool m_hi; asc_not(m_hi, m_lo, m_all);
    vector_bfloat16_t z_bf; asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0), m_b16);
    vector_float v_zero, v_one, v_cmax, v_cmin;
    asc_duplicate_scalar(v_zero, 0.0f, m_all); asc_duplicate_scalar(v_one, 1.0f, m_all);
    asc_duplicate_scalar(v_cmax, 10.0f, m_all); asc_duplicate_scalar(v_cmin, -10.0f, m_all);
    vector_uint32_t z_u32, v_254, v_32, v_sf_u32;
    vector_int32_t lane; asc_arange(lane, 0);
    asc_duplicate_scalar(z_u32, 0u, m_all); asc_duplicate_scalar(v_254, 254u, m_all);
    asc_duplicate_scalar(v_32, 32u, m_all); asc_duplicate_scalar(v_sf_u32, 0u, m_all);
    #pragma unroll
    for (int32_t m = 0; m < Rows; m += 2) {
        if (m >= M) continue;
        int32_t m1 = (m + 1 < M) ? (m + 1) : m;
        vector_float g0, u0, e0, y0, w0, g1, u1, e1, y1, w1;
        if constexpr (Digits) {
            vector_float g, u;
            auto row = ub_w13 + m * 256;
            asc_loadalign(g0, row); asc_loadalign(u0, row + 64);
            asc_loadalign(g, row + 128); asc_loadalign(u, row + 192);
            asc_add(g0, g0, g, m_all); asc_add(u0, u0, u, m_all);
            asc_mul_scalar(g0, g0, 0.00390625f, m_all);
            asc_mul_scalar(u0, u0, 0.00390625f, m_all);
        } else {
            asc_loadalign(g0, ub_w13 + m * 128); asc_loadalign(u0, ub_w13 + m * 128 + 64);
        }
        if constexpr (Routed) {
            vector_bfloat16_t bg0;
            asc_float2bfloat16_rn(bg0, g0, m_all, ASC_POSITION_EVEN);
            asc_bfloat162float(g0, bg0, m_b16, ASC_POSITION_EVEN);
        }
        asc_min(g0, g0, v_cmax, m_all);
        if constexpr (Routed) {
            vector_bfloat16_t bu0;
            asc_float2bfloat16_rn(bu0, u0, m_all, ASC_POSITION_EVEN);
            asc_bfloat162float(u0, bu0, m_b16, ASC_POSITION_EVEN);
        }
        asc_min(u0, u0, v_cmax, m_all); asc_max(u0, u0, v_cmin, m_all);
        asc_exp_sub(e0, v_zero, g0, m_all); asc_add(e0, e0, v_one, m_all);
        asc_div(y0, g0, e0, m_all); asc_mul(y0, y0, u0, m_all);
        asc_loadalign_brc_elem(w0, ub_w + m);
        if constexpr (Digits) asc_mul_scalar(w0, w0, 0.00390625f, m_all);
        asc_mul(y0, y0, w0, m_all);

        if constexpr (Digits) {
            vector_float g, u;
            auto row = ub_w13 + m1 * 256;
            asc_loadalign(g1, row); asc_loadalign(u1, row + 64);
            asc_loadalign(g, row + 128); asc_loadalign(u, row + 192);
            asc_add(g1, g1, g, m_all); asc_add(u1, u1, u, m_all);
            asc_mul_scalar(g1, g1, 0.00390625f, m_all);
            asc_mul_scalar(u1, u1, 0.00390625f, m_all);
        } else {
            asc_loadalign(g1, ub_w13 + m1 * 128); asc_loadalign(u1, ub_w13 + m1 * 128 + 64);
        }
        if constexpr (Routed) {
            vector_bfloat16_t bg1;
            asc_float2bfloat16_rn(bg1, g1, m_all, ASC_POSITION_EVEN);
            asc_bfloat162float(g1, bg1, m_b16, ASC_POSITION_EVEN);
        }
        asc_min(g1, g1, v_cmax, m_all);
        if constexpr (Routed) {
            vector_bfloat16_t bu1;
            asc_float2bfloat16_rn(bu1, u1, m_all, ASC_POSITION_EVEN);
            asc_bfloat162float(u1, bu1, m_b16, ASC_POSITION_EVEN);
        }
        asc_min(u1, u1, v_cmax, m_all); asc_max(u1, u1, v_cmin, m_all);
        asc_exp_sub(e1, v_zero, g1, m_all); asc_add(e1, e1, v_one, m_all);
        asc_div(y1, g1, e1, m_all); asc_mul(y1, y1, u1, m_all);
        asc_loadalign_brc_elem(w1, ub_w + m1);
        if constexpr (Digits) asc_mul_scalar(w1, w1, 0.00390625f, m_all);
        asc_mul(y1, y1, w1, m_all);

        vector_bfloat16_t rb0, rb1;
        asc_float2bfloat16_rn(rb0, y0, m_all, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(rb1, y1, m_all, ASC_POSITION_EVEN);
        asc_deintlv(rb0, rb1, rb0, rb1);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(y0), reinterpret_cast<vector_bfloat16_t&>(y1), z_bf, rb0);

        vector_float a0, a1, r0, r1, r2, r3, am0, am1;
        asc_abs(a0, y0, m_all); asc_abs(a1, y1, m_all);
        asc_reduce_max(r0, a0, m_lo); asc_gather(r0, r0, z_u32);
        asc_reduce_max(r1, a0, m_hi); asc_gather(r1, r1, z_u32);
        asc_reduce_max(r2, a1, m_lo); asc_gather(r2, r2, z_u32);
        asc_reduce_max(r3, a1, m_hi); asc_gather(r3, r3, z_u32);
        asc_select(am0, r0, r1, m_lo); asc_select(am1, r2, r3, m_lo);
        vector_uint32_t eu0 = reinterpret_cast<vector_uint32_t&>(am0);
        vector_uint32_t eu1 = reinterpret_cast<vector_uint32_t&>(am1);
        asc_max_scalar(eu0, eu0, minimum, m_all); asc_max_scalar(eu1, eu1, minimum, m_all);
        asc_add_scalar(eu0, eu0, static_cast<uint32_t>(-offset), m_all);
        asc_add_scalar(eu1, eu1, static_cast<uint32_t>(-offset), m_all);
        asc_shiftright_scalar(eu0, eu0, 23u, m_all); asc_shiftright_scalar(eu1, eu1, 23u, m_all);
        asc_min(eu0, eu0, v_254, m_all); asc_min(eu1, eu1, v_254, m_all);
        vector_uint32_t l0, h0, l1, h1, p0, p1;
        asc_gather(l0, eu0, z_u32); asc_gather(h0, eu0, v_32);
        asc_shiftleft_scalar(h0, h0, 8u, m_all); asc_or(p0, l0, h0, m_all);
        asc_gather(l1, eu1, z_u32); asc_gather(h1, eu1, v_32);
        asc_shiftleft_scalar(h1, h1, 8u, m_all); asc_or(p1, l1, h1, m_all);
        vector_bool ms;
        asc_eq_scalar(ms, lane, m, m_all); asc_select(v_sf_u32, p0, v_sf_u32, ms);
        if (m + 1 < M) { asc_eq_scalar(ms, lane, m1, m_all); asc_select(v_sf_u32, p1, v_sf_u32, ms); }
        vector_uint32_t iu0, iu1;
        asc_sub(iu0, v_254, eu0, m_all); asc_shiftleft_scalar(iu0, iu0, 23u, m_all);
        asc_sub(iu1, v_254, eu1, m_all); asc_shiftleft_scalar(iu1, iu1, 23u, m_all);
        asc_mul(y0, y0, reinterpret_cast<vector_float&>(iu0), m_all);
        asc_mul(y1, y1, reinterpret_cast<vector_float&>(iu1), m_all);
        if constexpr (Routed) {
            // Saturate before conversion. Values above 448 otherwise produced NaNs on P036.
            asc_min_scalar(y0, y0, 448.0f, m_all);
            asc_max_scalar(y0, y0, -448.0f, m_all);
            asc_min_scalar(y1, y1, 448.0f, m_all);
            asc_max_scalar(y1, y1, -448.0f, m_all);
        }
        vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(y0, m_all, ASC_DISPERSE_FIRST_QUARTER);
        vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(y1, m_all, ASC_DISPERSE_FIRST_QUARTER);
        vector_uint8_t e01, out_u8, tmp;
        asc_deintlv(e01, tmp, reinterpret_cast<vector_uint8_t&>(f0), reinterpret_cast<vector_uint8_t&>(f1));
        asc_deintlv(out_u8, tmp, e01, e01);
#ifdef DSV41_W4A8_DIGITS
        if constexpr (Digits) {
            digit_pack(out_u8, ub_q + m * 64, 512, 64);
            vector_uint8_t second;
            vector_uint32_t idx;
            vector_int32_t order;
            asc_arange(order, 16);
            idx = reinterpret_cast<vector_uint32_t&>(order);
            asc_gather(reinterpret_cast<vector_uint32_t&>(second), reinterpret_cast<vector_uint32_t&>(out_u8), idx);
            digit_pack(second, ub_q + m * 64 + 64, 512, 64);
        } else
#endif
        if constexpr (Routed)
            asc_storealign(ub_q + m * 64, out_u8, asc_create_mask_b8(PAT_VL128));
        else
            asc_storealign(ub_q + (m >> 1) * 256, out_u8, m_b8);
    }
    vector_uint16_t sf_ev, sf_od;
    asc_deintlv(sf_ev, sf_od, reinterpret_cast<vector_uint16_t&>(v_sf_u32), reinterpret_cast<vector_uint16_t&>(v_sf_u32));
#ifdef DSV41_W4A8_DIGITS
    if constexpr (Digits)
        digit_scales(sf_ev, reinterpret_cast<__ubuf__ uint16_t*>(ub_sf), 16);
    else
#endif
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(ub_sf), sf_ev, m_b16);
}

__simd_vf__ __forceinline__ void vf_w7_swiglu_quant_fp8_mx64(
    __ubuf__ float* ub_w13, __ubuf__ float* ub_w,
    __ubuf__ uint8_t* ub_q, __ubuf__ int16_t* ub_sf, int32_t M) {
    w7_swiglu_quant_impl<false, kResM>(ub_w13, ub_w, ub_q, ub_sf, M);
}

template <int Rows>
__simd_vf__ __forceinline__ void vf_w7_routed_swiglu(
    __ubuf__ float* ub_w13, __ubuf__ float* ub_w,
    __ubuf__ uint8_t* ub_q, __ubuf__ int16_t* ub_sf, int32_t M) {
    static_assert(Rows == 6 || Rows == 8 || Rows == 16);
    w7_swiglu_quant_impl<true, Rows>(ub_w13, ub_w, ub_q, ub_sf, M);
}

#ifdef DSV41_W4A8_DIGITS
template<int Rows>
__simd_vf__ __forceinline__ void vf_w4a8_routed_swiglu_digits(
    __ubuf__ float* acc, __ubuf__ float* weight, __ubuf__ uint8_t* q, __ubuf__ int16_t* sf, int M) {
    w7_swiglu_quant_impl<true, Rows, true>(acc, weight, q, sf, M);
}
#endif

// Dual-AIV streaming producer: GM (packed FP4) -> UB (80..112 KiB) -> Vector unpack (112..176 KiB) -> L1
__aicore__ __forceinline__ void w7_aiv_stream_unpack_b(
    __gm__ const uint8_t* w_base, uint32_t sub,
    uint32_t l1b_addr, uint32_t panel_unpacked_bytes, uint32_t n_panels,
    asc_load_l2_cache_mode l2_mode) {
    const uint32_t half_unpacked = panel_unpacked_bytes >> 1u;
    const uint32_t half_packed   = half_unpacked >> 1u;
    const int32_t n_vec256       = static_cast<int32_t>(half_packed >> 8u);
    __ubuf__ uint8_t* ub_in_base  = reinterpret_cast<__ubuf__ uint8_t*>(81920u);  // 80..112 KiB
    __ubuf__ uint8_t* ub_out_base = reinterpret_cast<__ubuf__ uint8_t*>(114688u); // 112..176 KiB

    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID5);

    for (uint32_t p = 0; p < n_panels; ++p) {
        const uint32_t s = p & 1u;
        const event_t ev_mte2_v = static_cast<event_t>(EVENT_ID0 + s);
        const event_t ev_v_mte3 = static_cast<event_t>(EVENT_ID4 + s);
        __ubuf__ uint8_t* ub_in  = ub_in_base  + s * 16384u;
        __ubuf__ uint8_t* ub_out = ub_out_base + s * 32768u;
        const __gm__ uint8_t* src = w_base + static_cast<uint64_t>(p * 2u + sub) * half_packed;

        asc_sync_wait(PIPE_V, PIPE_MTE2, ev_mte2_v);
        asc_copy_gm2ub_align(ub_in, const_cast<__gm__ uint8_t*>(src), 1u, half_packed, 0, 0, false, l2_mode, 0u, 0u);
        asc_sync_notify(PIPE_MTE2, PIPE_V, ev_mte2_v);

        asc_sync_wait(PIPE_MTE2, PIPE_V, ev_mte2_v);
        asc_sync_wait(PIPE_MTE3, PIPE_V, ev_v_mte3);
        asc_vf_call<vf_w7_unpack_fp4_to_fp8>(ub_in, ub_out, n_vec256);
        asc_sync_notify(PIPE_V, PIPE_MTE2, ev_mte2_v);
        asc_sync_notify(PIPE_V, PIPE_MTE3, ev_v_mte3);

        asc_sync_wait(PIPE_V, PIPE_MTE3, ev_v_mte3);
        deep_gemm::wait_intra_block(PIPE_MTE3, sub, (s == 0u) ? 7u : 11u);
        auto* l1_dst = reinterpret_cast<__cbuf__ uint8_t*>(l1b_addr + s * panel_unpacked_bytes + sub * half_unpacked);
        asc_copy_ub2l1(l1_dst, ub_out, half_unpacked);
        pipe_barrier(PIPE_MTE3);
        deep_gemm::set_intra_block(PIPE_MTE3, sub, 8u + s);
        asc_sync_notify(PIPE_MTE3, PIPE_V, ev_v_mte3);
    }
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID5);
}

// Early Stage-3 prefetch of 320 KiB BF16 Gate B slice into [160, 480) KiB (disjoint from idx_k [0, 36) KiB!)
__aicore__ __forceinline__ void w7_preload_bf16_gate_b_aic(
    uint32_t bid, __gm__ const uint8_t* w_gate_bf16_nz, asc_load_l2_cache_mode gate_l2) {
    using namespace deep_gemm;
    constexpr l1_ptr<bfloat16_t, Major::K> l1b(32u, 5120u, 160u * 1024u);
    static_assert(l1b.offset(1) <= 512u * 1024u);
    res_nz_copy(l1b.ptr<uint8_t>(), const_cast<__gm__ uint8_t*>(w_gate_bf16_nz) + bid * 327680u,
                1u, 327680u, 327680u, gate_l2);
}

// 100% Native Replicated Local BF16 Router Gate AIC:
//   kRouterSk2=false (M<=6): 12 AICs (bid 0..11, BN=32, K=5120, 320 KiB/AIC)
//   kRouterSk2=true  (M>=8): 24 AICs (bid 0..23, BN=32, K=2560, 160 KiB/AIC, 3-burst 512+1024+1024 A load, zero WS13 overlap)
template <bool kRouterSk2 = false>
__aicore__ __attribute__((noinline)) void w7_run_bf16_gate_local_aic(
    uint32_t bid, int32_t M, uint32_t E, bool fast_gate, int32_t g_gen, uint64_t local_base,
    __gm__ const uint8_t* w_gate_bf16_nz, __gm__ float* gate_logits,
    uint64_t gate_flags_off, asc_load_l2_cache_mode gate_l2, bool b_preloaded = false) {
    using namespace deep_gemm;
    if ASCEND_IS_AIC {
    if constexpr (kRouterSk2) {
        constexpr uint32_t BM = 16, BN = 32, MK = 512, BK = 1024, kL0S = 2;
        constexpr l1_ptr<bfloat16_t, Major::K> l1a0(BM, MK, 0u);             // [0, 16) KiB
        constexpr l1_ptr<bfloat16_t, Major::K> l1a1(BM, BK, 16u * 1024u);    // [16, 80) KiB (2 x 32 KiB)
        constexpr l1_ptr<bfloat16_t, Major::K> l1b(BN, 2560u, 80u * 1024u);  // [80, 240) KiB (160 KiB)
        static_assert(l1b.offset(1) <= 352u * 1024u);
        constexpr l0a_ptr<bfloat16_t> l0a(BM, MK);
        constexpr l0b_ptr<bfloat16_t> l0b(BN, MK);
        constexpr l0c_ptr<float> l0c(BM, BN);

        const uint32_t n32_cnt = E / 32u;
        const uint32_t sk      = bid / n32_cnt;
        const uint32_t n32     = bid - sk * n32_cnt;

        if (!b_preloaded) {
            res_nz_copy(l1b.ptr<uint8_t>(),
                        const_cast<__gm__ uint8_t*>(w_gate_bf16_nz) + static_cast<uint64_t>(n32) * 327680ull + static_cast<uint64_t>(sk) * 163840ull,
                        1u, 163840u, 163840u, gate_l2);
        }
        {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            auto b0_pre = l0b[0].as_mad_aligned(BN, MK);
            auto b1_pre = l0b[1].as_mad_aligned(BN, MK);
            copy_l1_to_l0b(b0_pre, l1b[0], 0, 0u);
            copy_l1_to_l0b(b1_pre, l1b[0], 0, MK);
        }
        wait_intra_block(PIPE_MTE2, 0, 10);

        const gm_ptr<bfloat16_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(local_base + kW7SlotXBf16));
        const uint32_t k0 = sk * 2560u;
        copy_gm_to_l1(l1a0[0], gm_a.index(0, k0),         static_cast<uint32_t>(M), MK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        copy_gm_to_l1(l1a1[0], gm_a.index(0, k0 + 512u),  static_cast<uint32_t>(M), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        copy_gm_to_l1(l1a1[1], gm_a.index(0, k0 + 1536u), static_cast<uint32_t>(M), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), BN);
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        #pragma unroll
        for (uint32_t step = 0; step < 5u; ++step) {
            if (step == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            if (step == 1u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            if (step == 3u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            const uint32_t l0_s = step & 1u;
            auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto b_t = l0b[l0_s].as_mad_aligned(BN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            if (step == 0u)      copy_l1_to_l0a(a_t, l1a0[0], 0, 0u);
            else if (step == 1u) copy_l1_to_l0a(a_t, l1a1[0], 0, 0u);
            else if (step == 2u) copy_l1_to_l0a(a_t, l1a1[0], 0, MK);
            else if (step == 3u) copy_l1_to_l0a(a_t, l1a1[1], 0, 0u);
            else                 copy_l1_to_l0a(a_t, l1a1[1], 0, MK);
            if (step >= 2u) copy_l1_to_l0b(b_t, l1b[0], 0, step * MK);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), BN, MK,
                (step == 4u) ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, (step == 0u));
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
        }
        copy_l0c_to_gm(gate_logits + static_cast<uint64_t>(sk * E + n32 * BN), l0c_tile,
                       static_cast<uint32_t>(M), BN, 2ull * static_cast<uint64_t>(E));
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        if (fast_gate) {
            asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID6);
            asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID6);
            asc_store_dev(reinterpret_cast<__gm__ int32_t*>(local_base + gate_flags_off + bid * 64u), g_gen);
        } else {
            pipe_barrier(PIPE_FIX);
        }
        return;
    }
    constexpr uint32_t MK = 512;
    constexpr uint32_t BM = 16, BN = 32, BK = 1024, kL0S = 2;
    static_assert(2u * BM * MK * 2u <= 65536u && 2u * BN * MK * 2u <= 65536u);
    constexpr l1_ptr<bfloat16_t, Major::K> l1a(BM, BK, 0);              // 5 x 32 KiB = 160 KiB
    constexpr l1_ptr<bfloat16_t, Major::K> l1b(BN, 5120u, l1a.offset(5)); // 320 KiB (160..480 KiB)
    static_assert(l1b.offset(1) <= 512u * 1024u);
    constexpr l0a_ptr<bfloat16_t> l0a(BM, MK);
    constexpr l0b_ptr<bfloat16_t> l0b(BN, MK);
    constexpr l0c_ptr<float> l0c(BM, BN);

    // Prefetch 320 KiB BF16 Gate slice DURING Stage 3 Intra8 + Attn mHC (unless already preloaded in Stage 3 WO_a)!
    if (!b_preloaded) {
        res_nz_copy(l1b.ptr<uint8_t>(), const_cast<__gm__ uint8_t*>(w_gate_bf16_nz) + bid * 327680u,
                    1u, 327680u, 327680u, gate_l2);
    }

    {
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        auto b0_pre = l0b[0].as_mad_aligned(BN, MK);
        auto b1_pre = l0b[1].as_mad_aligned(BN, MK);
        copy_l1_to_l0b(b0_pre, l1b[0], 0, 0u);
        copy_l1_to_l0b(b1_pre, l1b[0], 0, MK);
    }
    wait_intra_block(PIPE_MTE2, 0, 10); // Y_READY (x_bf16 committed to Slot 28!)

    const gm_ptr<bfloat16_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(local_base + kW7SlotXBf16));
    for (uint32_t kb = 0; kb < 5u; ++kb) {
        copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
    }

    auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), BN);
    set_flags<PIPE_M, PIPE_MTE1, kL0S>();
    uint32_t l0_s = 0;
    for (uint32_t kb = 0; kb < 5u; ++kb) {
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
        for (uint32_t km = 0; km < BK; km += MK) {
            const bool is_first = (kb == 0u && km == 0u);
            const bool is_last  = (kb == 4u && km + MK >= BK);
            auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto b_t = l0b[l0_s].as_mad_aligned(BN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(a_t, l1a[kb], 0, km);
            if (kb > 0u) copy_l1_to_l0b(b_t, l1b[0], 0, kb * BK + km);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), BN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
    }
    copy_l0c_to_gm(gate_logits + static_cast<uint64_t>(bid * BN), l0c_tile,
                   static_cast<uint32_t>(M), BN, E);
    wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    // Fence PIPE_MTE1 -> PIPE_MTE2 so Stage-5 MTE2 preloads ([0..40) l1a & [448..469) sh2_b) cannot overwrite Gate L1!
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    if (fast_gate) {
        asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID6);
        asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID6);
        asc_store_dev(reinterpret_cast<__gm__ int32_t*>(local_base + gate_flags_off + bid * 64u), g_gen);
    } else {
        pipe_barrier(PIPE_FIX);
    }
    }
}

// 100% Native BF16 TP8 Sharded + L2-Pinned Router Gate AIC (bid 0..2, BN=16 -> 48 rows/rank = 18.75 MiB across 40L!)
__aicore__ __forceinline__ void w7_run_bf16_gate_tp8_aic(
    uint32_t bid, int32_t M, int32_t my_rank, int32_t g_gen, uint64_t local_base,
    __gm__ const uint8_t* w_gate_bf16_nz, uint64_t gate_flags_off) {
    using namespace deep_gemm;
    constexpr uint32_t BM = 16, BN = 16, BK = 1024, MK = 256, kL0S = 2;
    constexpr l1_ptr<bfloat16_t, Major::K> l1a(BM, BK, 0);              // 5 x 32 KiB = 160 KiB
    constexpr l1_ptr<bfloat16_t, Major::K> l1b(BN, 5120u, l1a.offset(5)); // 160 KiB
    static_assert(l1b.offset(1) <= 352u * 1024u);
    constexpr l0a_ptr<bfloat16_t> l0a(BM, MK);
    constexpr l0b_ptr<bfloat16_t> l0b(BN, MK);
    constexpr l0c_ptr<float> l0c(BM, BN);

    // Prefetch 160 KiB BF16 Gate slice from on-chip 128 MiB L2 cache DURING Stage 3 Intra8 + Attn mHC!
    res_nz_copy(l1b.ptr<uint8_t>(), const_cast<__gm__ uint8_t*>(w_gate_bf16_nz) + bid * 163840u,
                1u, 163840u, 163840u, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);

    wait_intra_block(PIPE_MTE2, 0, 10); // Y_READY (x_bf16 committed to Slot 28!)

    const gm_ptr<bfloat16_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(local_base + kW7SlotXBf16));
    for (uint32_t kb = 0; kb < 5u; ++kb) {
        copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
    }

    auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), BN);
    set_flags<PIPE_M, PIPE_MTE1, kL0S>();
    uint32_t l0_s = 0;
    for (uint32_t kb = 0; kb < 5u; ++kb) {
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kb));
        for (uint32_t km = 0; km < BK; km += MK) {
            const bool is_first = (kb == 0u && km == 0u);
            const bool is_last  = (kb == 4u && km + MK >= BK);
            auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto b_t = l0b[l0_s].as_mad_aligned(BN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(a_t, l1a[kb], 0, km);
            copy_l1_to_l0b(b_t, l1b[0], 0, kb * BK + km);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), BN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
    }
    const uint32_t lr = static_cast<uint32_t>(my_rank & 7);
    const uint64_t page_off = static_cast<uint64_t>(g_gen & 1) * 16384ull;
    auto* dst = reinterpret_cast<__gm__ float*>(local_base + kW7SlotGateTp8 + page_off + lr * (static_cast<uint64_t>(kResM) * 192ull)) + bid * 16u;
    copy_l0c_to_gm(dst, l0c_tile, static_cast<uint32_t>(M), BN, 48u);
    wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID6);
    asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID6);
    asc_store_dev(reinterpret_cast<__gm__ int32_t*>(local_base + gate_flags_off + bid * 64u), g_gen);
}

// Preload 3 panels (384 KiB) + SFB (20 KiB) of W8A8 Shared WS13 on bid 32..33 around Attn HC B [128,192) & HC A [352,384) KiB!
__aicore__ __forceinline__ void w7_preload_shared_ws13_b3_aic(
    uint32_t bid, int32_t shared_inter, bool nz_weights,
    __gm__ uint8_t* ws13_q, __gm__ int16_t* ws13_sf, asc_load_l2_cache_mode sh_l2, uint32_t sh_b0 = 32u) {
    using namespace deep_gemm;
    constexpr uint32_t BN = 128, BK = 1024, kSFPairs = 80;
    constexpr l1_ptr<float8_e4m3_t, Major::K> b0(BN, BK,   0u * 1024u); // [0, 128) KiB
    constexpr l1_ptr<float8_e4m3_t, Major::K> b1(BN, BK, 192u * 1024u); // [192, 320) KiB
    constexpr l1_ptr<float8_e4m3_t, Major::K> b2(BN, BK, 384u * 1024u); // [384, 512) KiB
    constexpr l1_ptr<int16_t> sfb(BN, kSFPairs, 320u * 1024u);          // [320, 340) KiB
    static_assert(b0.offset(1) <= 128u * 1024u && sfb.offset(1) <= 352u * 1024u && b2.offset(1) <= 512u * 1024u);

    const uint32_t n_off = (bid - sh_b0) * BN;
    const uint64_t sn = static_cast<uint64_t>(shared_inter) * 2u;
    const gm_ptr<float8_e4m3_t, Major::K> gm_b(5120u, reinterpret_cast<uintptr_t>(ws13_q));
    const gm_ptr<int16_t, Major::MN> gm_sfb(sn, reinterpret_cast<uintptr_t>(ws13_sf));
    res_load_sf_b(nz_weights, sfb[0], gm_sfb, n_off, 0, BN, kSFPairs, 1u, sh_l2);
    res_load_w_b(nz_weights, b0[0], gm_b, n_off, 0u * BK, BN, BK, sh_l2);
    res_load_w_b(nz_weights, b1[0], gm_b, n_off, 1u * BK, BN, BK, sh_l2);
    res_load_w_b(nz_weights, b2[0], gm_b, n_off, 2u * BK, BN, BK, sh_l2);
}

// 100% Native W8A8 Shared Expert W13 AIC (bid 32..33 on SHARED_OWNERS_32, 3-stage streamed B, drains cleanly!)
__aicore__ __attribute__((noinline)) void w7_run_shared_ws13_w8_aic(
    uint32_t bid, int32_t M, int32_t shared_inter, bool nz_weights,
    uint64_t local_base, __gm__ uint8_t* ws13_q, __gm__ int16_t* ws13_sf,
    asc_load_l2_cache_mode sh_l2, uint32_t my_shared_tiles = 1u, uint32_t sh_b0 = 32u) {
    using namespace deep_gemm;
    if ASCEND_IS_AIC {
    constexpr uint32_t BM = 16, BN = 128, BK = 1024, MM = 16, MN = 128, MK = 256;
    constexpr uint32_t kL1AS = 5, kL1BS = 3, kL0S = 2, kSFPairs = 80;
    constexpr uint32_t kL1Ev = 0, kSFEv = 5;
    constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
    constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
    constexpr l0c_ptr<float> l0c(MM, MN);
    constexpr ub_ptr<float> ub_w13(MM, MN, 0);

    const uint64_t sn = static_cast<uint64_t>(shared_inter) * 2u;
    const gm_ptr<float8_e4m3_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(local_base + kW7SlotXFp8));
    const gm_ptr<int16_t, Major::MN> gm_sfa(16u, static_cast<uintptr_t>(local_base + kW7SlotXFp8 + kW7XFp8SfOff));
    const gm_ptr<float8_e4m3_t, Major::K> gm_b(5120u, reinterpret_cast<uintptr_t>(ws13_q));
    const gm_ptr<int16_t, Major::MN> gm_sfb(sn, reinterpret_cast<uintptr_t>(ws13_sf));

    set_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kL1Ev>();
    set_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
    set_flags<PIPE_M, PIPE_MTE1, kL0S>();

    constexpr l1_ptr<float8_e4m3_t, Major::K> b0(BN, BK,   0u * 1024u);
    constexpr l1_ptr<float8_e4m3_t, Major::K> b1(BN, BK, 192u * 1024u);
    constexpr l1_ptr<float8_e4m3_t, Major::K> b2(BN, BK, 384u * 1024u);
    constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, 320u * 1024u);
    constexpr l1_ptr<float8_e4m3_t, Major::K> a_lo(BM, BK, 128u * 1024u);
    constexpr l1_ptr<float8_e4m3_t, Major::K> a_hi(BM, BK, 352u * 1024u);
    constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, 368u * 1024u);
    static_assert(a_lo.offset(4) == 192u * 1024u && l1_sfa.offset(1) <= 384u * 1024u);

    uint32_t l0_s = 0;
    for (uint32_t sh_i = 0; sh_i < my_shared_tiles; ++sh_i) {
        const uint32_t tile_j = (bid - sh_b0) + sh_i * 4u;
        const uint32_t n_off = tile_j * BN;
        const uint32_t aiv_id = sh_i & 1u;
        const uint32_t epi_stage = (sh_i >> 1u) & 1u;

        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
        if (sh_i == 0u) {
            copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
            for (uint32_t kb = 0; kb < 4u; ++kb) {
                copy_gm_to_l1(a_lo[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
            }
            copy_gm_to_l1(a_hi[0], gm_a.index(0, 4u * BK), static_cast<uint32_t>(M), BK);
        } else {
            res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n_off, 0, BN, kSFPairs, 1u, sh_l2);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));

        for (uint32_t kb = 0; kb < kL1BS; ++kb) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
            if (sh_i > 0u) {
                const auto cur_b = (kb == 0u) ? b0[0] : ((kb == 1u) ? b1[0] : b2[0]);
                res_load_w_b(nz_weights, cur_b, gm_b, n_off, kb * BK, BN, BK, sh_l2);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
        }

        wait_intra_block(PIPE_FIX, aiv_id, epi_stage);
        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        for (uint32_t kb = 0; kb < 5u; ++kb) {
            const uint32_t bs = kb % kL1BS;
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
            if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
            const auto cur_a = (kb < 4u) ? a_lo[kb] : a_hi[0];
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
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
            if (kb + kL1BS < 5u) {
                const uint32_t nkb = kb + kL1BS;
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
                res_load_w_b(nz_weights, cur_b, gm_b, n_off, nkb * BK, BN, BK, sh_l2);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
            }
        }
        copy_l0c_to_ub(ub_w13[epi_stage], l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, aiv_id);
        set_intra_block(PIPE_FIX, aiv_id, epi_stage);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
    }
    wait_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kL1Ev>();
    wait_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
    wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    pipe_barrier(PIPE_ALL);
    }
}

// 100% Native W4A8 Routed W13 AIC (bid 0..35, 10 panels of BN=128, BK=512 streamed from Dual-AIV UB->L1!)
template <uint64_t ScaleOffset = kW7XFp8SfOff, bool NativeTile = false, bool Prefill = false>
__aicore__ __forceinline__ void w7_run_routed_w13_w4a8_aic(
    uint32_t bid, int32_t M, uint32_t my_shared_tiles, bool nz_weights,
    uint64_t local_base, int32_t eid_i32, __gm__ int16_t* w13_sf,
    asc_load_l2_cache_mode routed_l2, uint64_t sx = 0) {
    using namespace deep_gemm;
    constexpr uint32_t BM = 16, BN = 128, BK_A = 1024, BK_B = 512;
    constexpr uint32_t MM = 16, MN = 128, MK = 256;
    constexpr uint32_t kL1AS = 5, kL1BS = 2, kL0S = 2, kSFPairs = 80;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK_A, 0);           // 0..80 KiB
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK_B, l1a.offset(kL1AS)); // 80..208 KiB (81920 B)
    constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1BS));
    constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
    static_assert(l1b.addr == 81920u && l1_sfb.offset(1) <= 524288u);
    constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
    constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
    constexpr l0c_ptr<float> l0c(MM, MN);
    constexpr ub_ptr<float> ub_w13(MM, MN, 0);

    // Release both L1B slots (flags 7 & 11) now that Stage 4 hc_fn / Shared ws13 have drained!
    set_intra_block(PIPE_MTE1, 0, 7u); set_intra_block(PIPE_MTE1, 1, 7u);
    set_intra_block(PIPE_MTE1, 0, 11u); set_intra_block(PIPE_MTE1, 1, 11u);

    const uint64_t eid = static_cast<uint64_t>(eid_i32);
    const gm_ptr<float8_e4m3_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(Prefill ? local_base : local_base + kW7SlotXFp8));
    const gm_ptr<int16_t, Major::MN> gm_sfa(16u, static_cast<uintptr_t>(local_base + kW7SlotXFp8 + ScaleOffset));
    const gm_ptr<int16_t, Major::MN> gm_sfb(4608u, reinterpret_cast<uintptr_t>(w13_sf) + eid * 80u * 4608u * sizeof(int16_t));

    if constexpr (Prefill)
        copy_gm_to_l1_mx(l1_sfa[0], gm_ptr<int16_t, Major::K>(80, sx), M, kSFPairs);
    else
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
    if constexpr (NativeTile)
        res_nz_copy(l1_sfb[0].ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(w13_sf),
                    1, 20480, 20480, routed_l2);
    else
        res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, bid * BN, 0, BN, kSFPairs, 1u, routed_l2);
    for (uint32_t kb = 0; kb < 5u; ++kb)
        copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK_A), static_cast<uint32_t>(M), BK_A);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    const uint32_t aiv_id = my_shared_tiles & 1u;
    const uint32_t epi_stage = (my_shared_tiles >> 1u) & 1u;
    wait_intra_block(PIPE_FIX, aiv_id, epi_stage);
    auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
    set_flags<PIPE_M, PIPE_MTE1, kL0S>();
    uint32_t l0_s = 0;

    for (uint32_t p = 0; p < 10u; ++p) {
        const uint32_t s = p & 1u;
        const uint32_t kb_a = p >> 1u;
        const uint32_t km_a_base = (p & 1u) * BK_B;
        wait_intra_block(PIPE_MTE1, 0, 8u + s);
        wait_intra_block(PIPE_MTE1, 1, 8u + s);
        for (uint32_t km = 0; km < BK_B; km += MK) {
            const bool is_first = (p == 0u && km == 0u);
            const bool is_last  = (p == 9u && km + MK >= BK_B);
            const uint16_t sf_y = static_cast<uint16_t>(p * 8u + km / MX_SF_DIVISOR);
            auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(a_t, l1a[kb_a], 0, km_a_base + km);
            copy_l1_to_l0b(b_t, l1b[s], 0, km);
            copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
            copy_l1_to_l0b_mx(b_t, l1_sfb[0], 0, sf_y, MK);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            if (km + MK >= BK_B && p + 2u < 10u) {
                const uint32_t free_flag = (s == 0u) ? 7u : 11u;
                set_intra_block(PIPE_MTE1, 0, free_flag);
                set_intra_block(PIPE_MTE1, 1, free_flag);
            }
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
    }
    copy_l0c_to_ub(ub_w13[epi_stage], l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, aiv_id);
    set_intra_block(PIPE_FIX, aiv_id, epi_stage);
    wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    pipe_barrier(PIPE_ALL);
}

// 100% Native W4A8 Routed W2 AIC (bid 0..31, 6 panels of BN=160, BK=384, MN=80 streamed from Dual-AIV UB->L1!)
template <uint64_t ScaleOffset = kW7MoeMid8SfOff>
__aicore__ __forceinline__ void w7_run_routed_w2_w4a8_aic(
    uint32_t bid, int32_t M, bool nz_weights,
    uint64_t local_base, int32_t eid_i32, __gm__ int16_t* w2_sf,
    asc_load_l2_cache_mode routed_l2) {
    using namespace deep_gemm;
    if (bid < 32u) {
        constexpr uint32_t BM = 16, BN = 160, BK = 384, MM = 16, MN = 80, MK = 384;
        constexpr uint32_t kL1AS = 6, kL1BS = 2, kL0S = 2, kSFPairs = 36;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, 0);               // 0..36 KiB (36864 B)
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1AS)); // 36..156 KiB (61440 B/slot)
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1BS));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1b.addr == 36864u && l1_sfb.offset(1) <= 524288u);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_w2(MM, MN, 0);

        const uint64_t eid = static_cast<uint64_t>(eid_i32);
        const gm_ptr<int16_t, Major::MN> gm_sfb(5120u, reinterpret_cast<uintptr_t>(w2_sf) + eid * 36u * 5120u * sizeof(int16_t));
        res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, bid * BN, 0, BN, kSFPairs, 1u, routed_l2);

        wait_intra_block(PIPE_MTE2, 0, 14); // W13 SwiGLU moe_mid8 ready!
        set_intra_block(PIPE_MTE1, 0, 7u); set_intra_block(PIPE_MTE1, 1, 7u);
        set_intra_block(PIPE_MTE1, 0, 11u); set_intra_block(PIPE_MTE1, 1, 11u);

        const gm_ptr<float8_e4m3_t, Major::K> gm_a(2304u, static_cast<uintptr_t>(local_base + kW7SlotMoeMid8));
        const gm_ptr<int16_t, Major::MN> gm_sfa(16u, static_cast<uintptr_t>(local_base + kW7SlotMoeMid8 + ScaleOffset));
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        for (uint32_t p = 0; p < 6u; ++p)
            copy_gm_to_l1(l1a[p], gm_a.index(0, p * BK), static_cast<uint32_t>(M), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        for (uint32_t p = 0; p < 6u; ++p) {
            const uint32_t s = p & 1u;
            const uint16_t sf_y = static_cast<uint16_t>(p * 6u);
            wait_intra_block(PIPE_MTE1, 0, 8u + s);
            wait_intra_block(PIPE_MTE1, 1, 8u + s);
            for (uint32_t s_cd = 0; s_cd < 2u; ++s_cd) {
                const uint32_t n_mad = s_cd * MN;
                auto l0c_tile = l0c[s_cd].as_mad_aligned(static_cast<uint32_t>(M), MN);
                if (p == 0u) wait_intra_block(PIPE_FIX, s_cd, 4u);
                auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                copy_l1_to_l0a(a_t, l1a[p], 0, 0);
                copy_l1_to_l0b(b_t, l1b[s], n_mad, 0);
                copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
                copy_l1_to_l0b_mx(b_t, l1_sfb[0], n_mad, sf_y, MK);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                if (s_cd == 1u && p + 2u < 6u) {
                    const uint32_t free_flag = (s == 0u) ? 7u : 11u;
                    set_intra_block(PIPE_MTE1, 0, free_flag);
                    set_intra_block(PIPE_MTE1, 1, free_flag);
                }
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                    (p == 5u) ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, (p == 0u));
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
                if (p == 5u) {
                    copy_l0c_to_ub(ub_w2[0], l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, s_cd);
                    set_intra_block(PIPE_FIX, s_cd, 4u);
                }
            }
        }
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_FIX);
    } else {
        wait_intra_block(PIPE_MTE2, 0, 14);
    }
}

// Dedicated upper-L1 [448, 473) KiB W8A8 Shared WS2 B/A prestaging helpers (completely above routed W13/W2 424.75 KiB!)
__aicore__ __forceinline__ void w7_preload_shared_ws2_b_aic(
    uint32_t bid, bool nz_weights, __gm__ uint8_t* ws2_q, __gm__ int16_t* ws2_sf,
    asc_load_l2_cache_mode sh_l2, int32_t shared_inter = 128) {
    using namespace deep_gemm;
    if (bid < 32u) {
        constexpr uint32_t BN = 160;
        const uint32_t k_sh = static_cast<uint32_t>(shared_inter);
        const uint32_t sfp = k_sh / 64u;
        const l1_ptr<float8_e4m3_t, Major::K> sh2_b(BN, k_sh, 448u * 1024u);
        const l1_ptr<int16_t> sh2_sfb(BN, sfp, 498u * 1024u);
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(k_sh, reinterpret_cast<uintptr_t>(ws2_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(5120u, reinterpret_cast<uintptr_t>(ws2_sf));
        res_load_w_b(nz_weights, sh2_b[0], gm_b, bid * BN, 0, BN, k_sh, sh_l2);
        res_load_sf_b(nz_weights, sh2_sfb[0], gm_sfb, bid * BN, 0, BN, sfp, 1u, sh_l2);
    }
}

__aicore__ __forceinline__ void w7_preload_shared_ws2_a_aic(
    uint32_t bid, int32_t M, uint64_t local_base, int32_t shared_inter = 128) {
    using namespace deep_gemm;
    if (bid < 32u) {
        constexpr uint32_t BM = 16;
        const uint32_t k_sh = static_cast<uint32_t>(shared_inter);
        const uint32_t sfp = k_sh / 64u;
        const l1_ptr<float8_e4m3_t, Major::K> sh2_a(BM, k_sh, 500u * 1024u);
        const l1_ptr<int16_t> sh2_sfa(BM, sfp, 506u * 1024u);
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(k_sh, static_cast<uintptr_t>(local_base + kW7SlotXFp8 + kW7ShMidQOff));
        const gm_ptr<int16_t, Major::MN> gm_sfa(16u, static_cast<uintptr_t>(local_base + kW7SlotXFp8 + kW7ShMidSfOff));
        copy_gm_to_l1(sh2_a[0], gm_a.index(0, 0), static_cast<uint32_t>(M), k_sh);
        copy_gm_to_l1_mx(sh2_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), sfp);
    }
}

// 100% Native W8A8 Shared Expert W2 AIC (bid 0..31, supports shared_inter in {128, 192, 256, 320}!)
__aicore__ __attribute__((noinline)) void w7_run_shared_ws2_w8_aic(
    uint32_t bid, int32_t M, uint32_t es, bool nz_weights,
    uint64_t local_base, __gm__ uint8_t* ws2_q, __gm__ int16_t* ws2_sf,
    asc_load_l2_cache_mode sh_l2, int32_t shared_inter = 128) {
    using namespace deep_gemm;
    if ASCEND_IS_AIC {
    if (bid < 32u) {
        constexpr uint32_t BM = 16, BN = 160, MM = 16, MN = 80, kL0S = 2;
        const uint32_t k_sh = static_cast<uint32_t>(shared_inter);
        const uint32_t sfp = k_sh / 64u;
        const l1_ptr<float8_e4m3_t, Major::K> l1b(BN, k_sh, 448u * 1024u);
        const l1_ptr<int16_t> l1_sfb(BN, sfp, 498u * 1024u);
        const l1_ptr<float8_e4m3_t, Major::K> l1a(BM, k_sh, 500u * 1024u);
        const l1_ptr<int16_t> l1_sfa(BM, sfp, 506u * 1024u);
        constexpr uint32_t MK_MAX = 128u;
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK_MAX);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK_MAX);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_w2(MM, MN, 0);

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
                const bool is_first = (km == 0u);
                const bool is_last  = (km + emk >= k_sh);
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
            copy_l0c_to_ub(ub_w2[es], l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, s_cd);
            set_intra_block(PIPE_FIX, s_cd, 4u + es);
        }
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_FIX);
    }
    }
}

// 100% Native Load-Time Losslessly Expanded W8A8 Routed W13 AIC (bid 0..35, 3-stage MTE2 GM->L1, ZERO runtime AIV unpack!)
__aicore__ __forceinline__ void w7_run_routed_w13_w8_aic(
    uint32_t bid, int32_t M, uint32_t my_shared_tiles, bool nz_weights,
    uint64_t local_base, int32_t eid_i32, __gm__ uint8_t* w13_q, __gm__ int16_t* w13_sf,
    asc_load_l2_cache_mode routed_l2) {
    using namespace deep_gemm;
    constexpr uint32_t BM = 16, BN = 128, BK = 1024, MM = 16, MN = 128, MK = 256;
    constexpr uint32_t kL1AS = 5, kL1BS = 3, kL0S = 2, kSFPairs = 80;
    constexpr uint32_t kL1Ev = 0, kSFEv = 5;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1AS));
    constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1BS));
    constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
    static_assert(l1_sfb.offset(1) <= 524288u);
    constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
    constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
    constexpr l0c_ptr<float> l0c(MM, MN);
    constexpr ub_ptr<float> ub_w13(MM, MN, 0);

    const uint64_t eid = static_cast<uint64_t>(eid_i32);
    const uint32_t n_off = bid * BN;
    const gm_ptr<float8_e4m3_t, Major::K> gm_a(5120u, static_cast<uintptr_t>(local_base + kW7SlotXFp8));
    const gm_ptr<int16_t, Major::MN> gm_sfa(16u, static_cast<uintptr_t>(local_base + kW7SlotXFp8 + kW7XFp8SfOff));
    const gm_ptr<float8_e4m3_t, Major::K> gm_b(5120u, reinterpret_cast<uintptr_t>(w13_q) + eid * 4608ull * 5120ull);
    const gm_ptr<int16_t, Major::MN> gm_sfb(4608u, reinterpret_cast<uintptr_t>(w13_sf) + eid * 80ull * 4608ull * sizeof(int16_t));

    set_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kL1Ev>();
    set_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
    set_flags<PIPE_M, PIPE_MTE1, kL0S>();

    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
    copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
    res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n_off, 0, BN, kSFPairs, 1u, routed_l2);
    for (uint32_t kb = 0; kb < 5u; ++kb)
        copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));

    for (uint32_t kb = 0; kb < kL1BS; ++kb) {
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
        res_load_w_b(nz_weights, l1b[kb], gm_b, n_off, kb * BK, BN, BK, routed_l2);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
    }

    const uint32_t aiv_id = my_shared_tiles & 1u;
    const uint32_t epi_stage = (my_shared_tiles >> 1u) & 1u;
    wait_intra_block(PIPE_FIX, aiv_id, epi_stage);
    auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
    uint32_t l0_s = 0;
    for (uint32_t kb = 0; kb < 5u; ++kb) {
        const uint32_t bs = kb % kL1BS;
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
        if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv));
        for (uint32_t km = 0; km < BK; km += MK) {
            const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 4u && km + MK >= BK);
            const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
            auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(a_t, l1a[kb], 0, km); copy_l1_to_l0b(b_t, l1b[bs], 0, km);
            copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK); copy_l1_to_l0b_mx(b_t, l1_sfb[0], 0, sf_y, MK);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
        if (kb + kL1BS < 5u) {
            const uint32_t nkb = kb + kL1BS;
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
            res_load_w_b(nz_weights, l1b[bs], gm_b, n_off, nkb * BK, BN, BK, routed_l2);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
        }
    }
    copy_l0c_to_ub(ub_w13[epi_stage], l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, aiv_id);
    set_intra_block(PIPE_FIX, aiv_id, epi_stage);
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv));
    wait_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kL1Ev>();
    wait_flags<PIPE_MTE1, PIPE_MTE2, 1, kSFEv>();
    wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    pipe_barrier(PIPE_ALL);
}

// 100% Native Load-Time Losslessly Expanded W8A8 Routed W2 AIC (bid 0..31, ALL 3x120KiB B panels preloaded during W13 SwiGLU!)
__aicore__ __forceinline__ void w7_run_routed_w2_w8_aic(
    uint32_t bid, int32_t M, bool nz_weights,
    uint64_t local_base, int32_t eid_i32, __gm__ uint8_t* w2_q, __gm__ int16_t* w2_sf,
    asc_load_l2_cache_mode routed_l2) {
    using namespace deep_gemm;
    if (bid < 32u) {
        constexpr uint32_t BM = 16, BN = 160, BK = 768, MM = 16, MN = 80, MK = 384;
        constexpr uint32_t kL1S = 3, kL0S = 2, kSFPairs = 36;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, 0);               // 36 KiB
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1S)); // 360 KiB (36..396 KiB)
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1S));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(1) <= 524288u);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_w2(MM, MN, 0);

        const uint64_t eid = static_cast<uint64_t>(eid_i32);
        const uint32_t n_off = bid * BN;
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(2304u, reinterpret_cast<uintptr_t>(w2_q) + eid * 5120ull * 2304ull);
        const gm_ptr<int16_t, Major::MN> gm_sfb(5120u, reinterpret_cast<uintptr_t>(w2_sf) + eid * 36ull * 5120ull * sizeof(int16_t));

        // Preload ALL 360 KiB of W2 B + SFB DURING W13 SwiGLU epilogue + bar 7!
        res_load_sf_b(nz_weights, l1_sfb[0], gm_sfb, n_off, 0, BN, kSFPairs, 1u, routed_l2);
        for (uint32_t kb = 0; kb < 3u; ++kb)
            res_load_w_b(nz_weights, l1b[kb], gm_b, n_off, kb * BK, BN, BK, routed_l2);

        wait_intra_block(PIPE_MTE2, 0, 14); // W13 SwiGLU moe_mid8 ready!
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(2304u, static_cast<uintptr_t>(local_base + kW7SlotMoeMid8));
        const gm_ptr<int16_t, Major::MN> gm_sfa(16u, static_cast<uintptr_t>(local_base + kW7SlotMoeMid8 + kW7MoeMid8SfOff));
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        for (uint32_t kb = 0; kb < 3u; ++kb)
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        for (uint32_t kb = 0; kb < 3u; ++kb) {
            for (uint32_t s_cd = 0; s_cd < 2u; ++s_cd) {
                const uint32_t n_mad = s_cd * MN;
                auto l0c_tile = l0c[s_cd].as_mad_aligned(static_cast<uint32_t>(M), MN);
                if (kb == 0u) wait_intra_block(PIPE_FIX, s_cd, 4u);
                for (uint32_t km = 0; km < BK; km += MK) {
                    const bool is_first = (kb == 0u && km == 0u);
                    const bool is_last  = (kb == 2u && km + MK >= BK);
                    const uint16_t sf_y = static_cast<uint16_t>(kb * 12u + km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                    auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, l1a[kb], 0, km); copy_l1_to_l0b(b_t, l1b[kb], n_mad, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK); copy_l1_to_l0b_mx(b_t, l1_sfb[0], n_mad, sf_y, MK);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                if (kb == 2u) {
                    copy_l0c_to_ub(ub_w2[0], l0c_tile, static_cast<uint32_t>(M), MN, asc_dual_dst_mode::DUAL_DST_DISABLE, s_cd);
                    set_intra_block(PIPE_FIX, s_cd, 4u);
                }
            }
        }
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_FIX);
    } else {
        wait_intra_block(PIPE_MTE2, 0, 14);
    }
}
