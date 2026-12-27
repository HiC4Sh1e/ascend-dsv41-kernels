#pragma once
#include "hc_vector.hpp"
namespace dsv41::aot::layer::hc {
using Index = vector_uint32_t;
__simd_callee__ inline Index constant(unsigned n) { Index x; asc_duplicate_scalar(x, n); return x; }
__simd_callee__ inline Index flip(Index x, unsigned n) { asc_xor(x, x, constant(n), full()); return x; }
__simd_callee__ inline V gather(V x, Index i) { V y; asc_gather(y, x, i); return y; }
__simd_callee__ inline V divide(V x, V y) { V z; asc_div(z, x, y, full()); return z; }
__simd_callee__ inline V sigmoid(V x) {
    V exp; asc_exp_sub(exp, scalar(0), x, full());
    return divide(scalar(1), add(exp, scalar(1)));
}
__simd_callee__ inline V balance(V x, Index adjacent, Index across, float eps) {
    V pair = add(x, gather(x, adjacent));
    return divide(x, add(add(pair, gather(pair, across)), scalar(eps)));
}

// Two tokens per worker. In each half, lanes 0..7 hold gate logits,
// 8..23 the 4x4 matrix and 24 the squared norm.
template<int Owners>
__simd_vf__ inline void resolveMix(F partials, float normEps, F scale, F bias, float eps, F pre, F post, F comb) {
    auto all = full(), gates = asc_create_mask_b32(PAT_VL8), matrices = asc_create_mask_b32(PAT_VL32);
    Index lane, inner, upper, norm, head, token, offsets, indices;
    asc_arange((vector_int32_t&)lane, 0);
    asc_and(inner, lane, constant(31), all);
    asc_add_scalar(upper, inner, 32, all);
    F second = partials + Owners * 32;
    V a = load(partials), b = load(second);
    for (int part = 1; part < Owners / 2; ++part) {
        a = add(a, load(partials + part * 64));
        b = add(b, load(second + part * 64));
    }
    vector_bool first, isPre, isGate;
    asc_lt_scalar(first, lane, 32, all);
    V logits, rms, multiplier;
    asc_select(logits, add(a, gather(a, upper)), add(gather(b, inner), gather(b, upper)), first);
    asc_select(norm, constant(24), constant(56), first);
    asc_sqrt(rms, add(mul(gather(logits, norm), scalar(1.f / 20480)), scalar(normEps)), all);
    asc_lt_scalar(isGate, inner, 8, all); asc_lt_scalar(isPre, inner, 4, all);
    asc_select(multiplier, splat(scale + 1), splat(scale + 2), isGate);
    asc_select(multiplier, splat(scale), multiplier, isPre);
    V affine = mac(gather(load(bias), inner), mul(logits, divide(scalar(1), rms)), multiplier);
    asc_and(head, lane, constant(3), gates); asc_and(token, lane, constant(4), gates);
    asc_shiftleft_scalar(token, token, 3, gates); asc_add(indices, token, head, gates);
    asc_storealign(pre, add(sigmoid(gather(affine, indices)), scalar(eps)), gates);
    asc_add_scalar(indices, indices, 4, gates);
    asc_storealign(post, mul(sigmoid(gather(affine, indices)), scalar(2)), gates);
    asc_and(offsets, lane, constant(16), matrices); asc_add(indices, lane, offsets, matrices);
    asc_add_scalar(indices, indices, 8, matrices);
    Index right = flip(lane, 1), across = flip(lane, 2), down = flip(lane, 4), opposite = flip(lane, 8);
    V matrix = gather(affine, indices), peak;
    asc_max(peak, matrix, gather(matrix, right), matrices);
    asc_max(peak, peak, gather(peak, across), matrices);
    asc_exp_sub(matrix, matrix, peak, matrices);
    matrix = add(balance(matrix, right, across, 0), scalar(eps));
    matrix = balance(matrix, down, opposite, eps);
    for (int step = 1; step < 20; ++step)
        matrix = balance(balance(matrix, right, across, eps), down, opposite, eps);
    asc_storealign(comb, matrix, matrices);
    asc_mem_bar(VST_VLD);
}
} // namespace dsv41::aot::layer::hc
