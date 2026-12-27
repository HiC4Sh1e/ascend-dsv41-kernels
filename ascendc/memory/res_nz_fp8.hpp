#pragma once
#include "res_nz.hpp"

namespace deep_gemm {

// Overload of res_load_w_b for 8-bit MXFP8 (float8_e4m3_t, FRAC_K = 32, 1 byte/elem).
// Scale factor loading uses the existing `res_load_sf_b` unchanged (MX_SF_DIVISOR = 64 for both FP4 & FP8).
__aicore__ inline void res_load_w_b(
    bool nz, l1_ptr<float8_e4m3_t> dst,
    gm_ptr<float8_e4m3_t, Major::K> src,
    uint32_t n, uint32_t k, uint32_t bn, uint32_t ak,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    if (!nz) return copy_gm_to_l1(dst, src.index(n, k), bn, ak, l2_mode);
    auto* p = src.ptr<uint8_t>() + n * src.stride_outer + k * bn;
    res_nz_copy(dst.ptr<uint8_t>(), p, ak / 32u, bn * 32u, dst.shape_mn * 32u, l2_mode);
}

} // namespace deep_gemm
