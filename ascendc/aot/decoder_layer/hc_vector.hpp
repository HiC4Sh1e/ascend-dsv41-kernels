// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"

namespace dsv41::aot::layer::hc {
using Bf = bfloat16_t;
using V = vector_float;
using F = __ubuf__ float*;
using B = __ubuf__ Bf*;
__simd_callee__ inline auto full() { return asc_create_mask_b32(PAT_ALL); }
__simd_callee__ inline V scalar(float x) { V v; asc_duplicate_scalar(v, x); return v; }
__simd_callee__ inline V splat(F x) { V v; asc_loadalign_brc(v, x); return v; }
__simd_callee__ inline V load(F x) { V v; asc_loadalign(v, x); return v; }
__simd_callee__ inline V load(B x) {
    vector_bfloat16_t p; V v; asc_loadalign_unpack(p, x); asc_bfloat162float(v, p, full()); return v;
}
__simd_callee__ inline V pack(B dst, V x, vector_bool mask) {
    vector_bfloat16_t p;
    asc_float2bfloat16_rn(p, x, mask, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)dst, (vector_uint32_t&)p, mask);
    asc_bfloat162float(x, p, mask);
    return x;
}
__simd_callee__ inline V mul(V a, V b) { V v; asc_mul(v, a, b, full()); return v; }
__simd_callee__ inline V add(V a, V b) { V v; asc_add(v, a, b, full()); return v; }
__simd_callee__ inline V mac(V a, V b, V c) { asc_mula(a, b, c, full()); return a; }
__simd_callee__ inline V sum(V a) { V v; asc_reduce_sum(v, a, full()); return v; }
__simd_callee__ inline V tail(V a) { asc_select(a, a, scalar(0), asc_create_mask_b32(PAT_VL32)); return a; }
} // namespace dsv41::aot::layer::hc
