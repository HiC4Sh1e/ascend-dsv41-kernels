// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_reduce.hpp"

namespace dsv41::aot::layer::experts {
// Group the four split-K partials into pairs before crossing the BF16 or scoring boundary.
__simd_callee__ inline Float fold(__ubuf__ float *p, int pitch) {
    return add(add(load(p), load(p + pitch)), add(load(p + 2 * pitch), load(p + 3 * pitch)));
}

__simd_callee__ inline void horner(Float &p, Float x, float coefficient) {
    asc_madd(p, x, scalar(coefficient), full());
}

__simd_callee__ inline void mergePair(Float &left, Int &index, Float right, Int candidate) {
    vector_bool keep;
    asc_ge(keep, left, right, full());
    asc_select(left, left, right, keep);
    asc_select(index, index, candidate, keep);
}

__simd_callee__ inline void excludeWinner(Float &value, Int index, Int winner, Float excluded) {
    vector_bool hit;
    asc_eq(hit, index, winner, full());
    asc_select(value, excluded, value, hit);
}

// One token per vector worker. Bias is used only for ranking; probabilities
// come from the unmodified scores. The polynomial uses the trained gate's rounding.
__simd_vf__ inline void topSix(__ubuf__ float *logits, __ubuf__ float *bias, __ubuf__ float *scores,
                              __ubuf__ float *ranks, __ubuf__ int32_t *ids, __ubuf__ float *weights) {
    auto all = full();
    Float one = scalar(1.f), excluded = scalar(-3.e38f);
#pragma unroll 6
    for (int col = 0; col < 384; col += 64) {
        Float z = fold(logits + col, 384), decay, square, x, p, negative, positive, score;
        asc_abs(decay, z, all); asc_mul_scalar(decay, decay, -0.5f, all); asc_exp(decay, decay, all);
        asc_mul(square, decay, decay, all); asc_sub(x, one, square, all);
        asc_duplicate_scalar(p, 4.71802574e-4f);
        horner(p, x, -4.22692392e-4f); horner(p, x, -8.5364285e-5f);
        horner(p, x, 0.00219207606f); horner(p, x, 2.9290095e-4f);
        horner(p, x, 0.00498603983f); horner(p, x, 0.0111446101f);
        horner(p, x, 0.0328707919f); horner(p, x, 0.115995184f); horner(p, x, 0.832554638f);
        asc_mul(negative, decay, p, all); asc_max_scalar(positive, z, 0.f, all);
        asc_mula(positive, negative, negative, all); asc_sqrt(positive, positive, all);
        vector_bool above;
        asc_gt_scalar(above, z, 0.f, all); asc_select(score, positive, negative, above);
        asc_storealign(scores + col, score, all);
        asc_storealign(ranks + col, add(score, load(bias + col)), all);
    }
    asc_mem_bar(VST_VLD);
    Int lane, zero, sentinel, chosen, second, third, fourth, fifth, sixth;
    asc_arange(lane, 0); asc_duplicate_scalar(zero, 0); asc_duplicate_scalar(sentinel, 383);
    asc_add_scalar(second, lane, 64, all); asc_add_scalar(third, lane, 128, all);
    asc_add_scalar(fourth, lane, 192, all); asc_add_scalar(fifth, lane, 256, all); asc_add_scalar(sixth, lane, 320, all);
    Float a = load(ranks), b = load(ranks + 64), c = load(ranks + 128);
    Float d = load(ranks + 192), e = load(ranks + 256), f = load(ranks + 320);
    chosen = zero;
#pragma unroll 6
    for (int k = 0; k < 6; ++k) {
        Float ab = a, cd = c, ef = e, peak;
        Int left = lane, middle = third, right = fifth, winner;
        mergePair(ab, left, b, second); mergePair(cd, middle, d, fourth); mergePair(ef, right, f, sixth);
        mergePair(ab, left, cd, middle); mergePair(ab, left, ef, right);
        asc_reduce_max(peak, ab, all); asc_duplicate(peak, peak, all);
        vector_bool hit;
        asc_eq(hit, ab, peak, all); asc_select(left, left, sentinel, hit);
        asc_reduce_min(winner, left, all); asc_duplicate(winner, winner, all);
        asc_eq_scalar(hit, lane, k, all); asc_select(chosen, winner, chosen, hit);
        excludeWinner(a, lane, winner, excluded); excludeWinner(b, second, winner, excluded);
        excludeWinner(c, third, winner, excluded); excludeWinner(d, fourth, winner, excluded);
        excludeWinner(e, fifth, winner, excluded); excludeWinner(f, sixth, winner, excluded);
    }
    uint32_t count = 6;
    auto take = asc_update_mask_b32(count);
    Float selected, sum;
    asc_gather(selected, scores, (Bits &)chosen, take);
    asc_reduce_sum(sum, selected, take); asc_duplicate(sum, sum, all); asc_add_scalar(sum, sum, 1.e-20f, all);
    asc_div(selected, selected, sum, take);
    asc_storealign(weights, selected, take); asc_storealign_intlv(ids, chosen, zero);
    asc_mem_bar(VST_VLD);
}

template<class Args> __aicore__ inline void route(const Args &a, int worker) {
    auto stripe = (__ubuf__ bfloat16_t *)69760;
    auto scratch = (__ubuf__ float *)62592;
    int token = worker - 30;
    if (worker < 30) {
        auto payload = (__ubuf__ uint8_t *)80000;
        auto scales = payload + 2048;
        quantizeStripe(stripe, (__ubuf__ bfloat16_t *)scratch, payload, scales);
        asc_sync();
        int stripeIndex = worker / 5 * 20 + worker % 5;
        write(a.n1_xfp4 + stripeIndex * 512, payload, 512, 0, 4, 2560, 512);
        write(a.n1_sxfp4 + stripeIndex * 32, scales, 32, 0, 4, 160, 32);
    } else if (token < Tokens) {
        read(scratch + 1536, asc_load_dev(a.n1_img + token) ? a.n1_visual : a.n1_text, 1536);
    }
    publish<PIPE_MTE3, 4>();
    asc_sync_block_wait(PIPE_S, 1);
    if (token >= 0 && token < Tokens) {
        read(scratch, a.n1_logits + token * 3072, 6144);
        asc_sync();
        auto ids = (__ubuf__ int32_t *)(scratch + 2688);
        auto weights = scratch + 2816;
        topSix(scratch, scratch + 1536, scratch + 1920, scratch + 2304, ids, weights);
        asc_sync();
        write(a.n1_prob + token * 6, weights, 24);
        write(a.n1_ids + token * 6, ids, 48);
    }
    ffts_cross_core_sync(PIPE_MTE3, ffts(9));
    asc_sync_block_wait(PIPE_S, 9);
    if (token == 0) {
        auto raw = (__ubuf__ int32_t *)scratch;
        read(raw, a.n1_ids, Routes * 8); read(scratch + 128, a.n1_prob, Routes * 4);
        asc_sync();
        deduplicate(raw, scratch + 128, raw + 192, raw + 320, raw + 256);
        asc_sync();
        write(a.n1_meta, raw + 320, 512);
    }
    publish<PIPE_MTE3, 6>();
}
} // namespace dsv41::aot::layer::experts
