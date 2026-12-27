#pragma once
#include <deep_gemm/ascend.hpp>

namespace deep_gemm {
// All current ND and MX format conversions use MTE2_NZ_PARA only.
// Restore these settings if a future batched NZ transfer changes them.
__aicore__ inline void res_init_nz_copy() {
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2l1_loop1_stride(0, 0);
    asc_set_gm2l1_loop2_stride(0, 0);
}

// No padding in GM. MTE2 strides here are byte pitches, including the payload.
__aicore__ inline void res_nz_copy(
    __cbuf__ uint8_t* dst, __gm__ uint8_t* src,
    uint32_t rows, uint32_t bytes, uint32_t pitch,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    const bool flat = bytes == pitch;
    asc_copy_gm2l1_align(dst, src, flat ? 1u : rows, flat ? rows * bytes : bytes, 0, 0, false,
                         l2_mode, flat ? 0u : bytes, flat ? 0u : pitch);
}

__aicore__ inline void res_load_w_b(
    bool nz, l1_ptr<float4_e2m1x2_t> dst,
    gm_ptr<float4_e2m1x2_t, Major::K> src,
    uint32_t n, uint32_t k, uint32_t bn, uint32_t ak,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    if (!nz) return copy_gm_to_l1(dst, src.index(n, k), bn, ak, l2_mode);
    auto* p = src.ptr<uint8_t>() + n * src.stride_outer + k / 2u * bn;
    res_nz_copy(dst.ptr<uint8_t>(), p, ak / 64u, bn * 32u, dst.shape_mn * 32u, l2_mode);
}

// Only replicated MAIN_PROJ splits the scale tile along K (15 chunks).
__aicore__ inline void res_load_sf_b(
    bool nz, l1_ptr<int16_t> dst, gm_ptr<int16_t, Major::MN> src,
    uint32_t n, uint32_t pair, uint32_t bn, uint32_t pairs,
    uint32_t chunks = 1u,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    if (!nz) return copy_gm_to_l1_mx(dst, src.index(n, pair), bn, pairs, l2_mode);
    auto* p = src.ptr<uint8_t>() + (n * pairs * chunks + pair * bn) * 2u;
    res_nz_copy(dst.ptr<uint8_t>(), p, (bn + 15u) / 16u, pairs * 32u, dst.shape_k * 32u, l2_mode);
}
} // namespace deep_gemm
