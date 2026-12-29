// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_reduce.hpp"

namespace dsv41::aot::track_f::experts {
// Group the four split-K partials into pairs before crossing the BF16 or scoring boundary.
__simd_callee__ inline void fold(Float &result, __ubuf__ float *p, int pitch) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Float lo, hi, other;
    asc_loadalign(lo, p); asc_loadalign(other, p + pitch);
    asc_add(lo, lo, other, all);
    asc_loadalign(hi, p + 2 * pitch); asc_loadalign(other, p + 3 * pitch);
    asc_add(hi, hi, other, all);
    asc_add(result, lo, hi, all);
}

__simd_callee__ inline void horner(Float &p, Float x, float coefficient) {
    Float term;
    asc_duplicate_scalar(term, coefficient);
    asc_madd(p, x, term, asc_create_mask_b32(PAT_ALL));
}

__simd_callee__ inline void mergePair(Float &left, Int &index, Float right, Int candidate) {
    vector_bool keep;
    asc_ge(keep, left, right, asc_create_mask_b32(PAT_ALL));
    asc_select(left, left, right, keep);
    asc_select(index, index, candidate, keep);
}

__simd_callee__ inline void excludeWinner(Float &value, Int index, Int winner, Float excluded) {
    vector_bool hit;
    asc_eq(hit, index, winner, asc_create_mask_b32(PAT_ALL));
    asc_select(value, excluded, value, hit);
}

// One token per vector worker. Bias is used only for ranking; probabilities
// come from the unmodified scores. The polynomial uses the trained gate's rounding.
template<int Experts, int Top>
__simd_vf__ inline void topK(__ubuf__ float *logits, __ubuf__ float *bias, __ubuf__ float *scores,
                              __ubuf__ float *ranks, __ubuf__ int32_t *ids, __ubuf__ float *weights) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Float one, excluded;
    asc_duplicate_scalar(one, 1.f); asc_duplicate_scalar(excluded, -3.e38f);
#pragma unroll
    for (int col = 0; col < Experts; col += 64) {
        Float z, decay, square, x, p, negative, positive, score, correction;
        fold(z, logits + col, Experts);
        if constexpr (Experts == 128) {
            Float high;
            fold(high, logits + col + 4 * Experts, Experts);
            asc_add(z, z, high, all);
        }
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
        asc_loadalign(correction, bias + col); asc_add(score, score, correction, all);
        asc_storealign(ranks + col, score, all);
    }
    asc_mem_bar(VST_VLD);
    Int lane, zero, sentinel, chosen, second, third, fourth, fifth, sixth;
    asc_arange(lane, 0); asc_duplicate_scalar(zero, 0); asc_duplicate_scalar(sentinel, Experts - 1);
    asc_add_scalar(second, lane, 64, all); asc_add_scalar(third, lane, 128, all);
    asc_add_scalar(fourth, lane, 192, all); asc_add_scalar(fifth, lane, 256, all); asc_add_scalar(sixth, lane, 320, all);
    Float a, b, c, d, e, f;
    asc_loadalign(a, ranks); asc_loadalign(b, ranks + 64);
    if constexpr (Experts == 384) {
        asc_loadalign(c, ranks + 128);
        asc_loadalign(d, ranks + 192); asc_loadalign(e, ranks + 256); asc_loadalign(f, ranks + 320);
    } else { c = d = e = f = excluded; }
    chosen = zero;
#pragma unroll
    for (int k = 0; k < Top; ++k) {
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
    uint32_t count = Top;
    auto take = asc_update_mask_b32(count);
    Float selected, sum;
    asc_gather(selected, scores, (Bits &)chosen, take);
    asc_reduce_sum(sum, selected, take); asc_duplicate(sum, sum, all); asc_add_scalar(sum, sum, 1.e-20f, all);
    asc_div(selected, selected, sum, take);
    asc_storealign(weights, selected, take); asc_storealign_intlv(ids, chosen, zero);
    asc_mem_bar(VST_VLD);
}

template<bool W4A8 = false, class Args> __aicore__ inline void route(const Args &a, int worker) {
    auto stripe = (__ubuf__ bfloat16_t *)69760;
    auto scratch = (__ubuf__ float *)62592;
    constexpr int Tokens = Args::rows, Routes = Args::routes, Experts = Args::experts;
    constexpr int Top = Routes / Tokens;
    int token = worker - Tokens * 5;
    if (!W4A8 && worker < Tokens * 5) {
        auto payload = (__ubuf__ uint8_t *)80000;
        auto scales = payload + 2048;
        quantizeStripe(stripe, (__ubuf__ bfloat16_t *)scratch, payload, scales);
        asc_sync();
        int stripeIndex = worker / 5 * 20 + worker % 5;
        write(a.n1_xfp4 + stripeIndex * 512, payload, 512, 0, 4, 2560, 512);
        write(a.n1_sxfp4 + stripeIndex * 32, scales, 32, 0, 4, 160, 32);
    } else if (token >= 0 && token < Tokens) {
        read(scratch + 1536, asc_load_dev(a.n1_img + token) ? a.n1_visual : a.n1_text, Experts * 4);
    }
    if constexpr (!W4A8) releaseVector<4>();
    asc_sync_block_wait(PIPE_S, 1);
    if (token >= 0 && token < Tokens) {
        read(scratch, a.n1_logits + token * Experts * 8, Experts == 128 ? 4096 : 6144);
        asc_sync();
        auto ids = (__ubuf__ int32_t *)(scratch + 2688);
        auto weights = scratch + 2816;
        topK<Experts, Top>(scratch, scratch + 1536, scratch + 1920, scratch + 2304, ids, weights);
        asc_sync();
        write(a.n1_prob + token * Top, weights, Top * 4);
        write(a.n1_ids + token * Top, ids, Top * 8);
    }
    if constexpr (W4A8) {
        releaseVector<6>();
        return;
    }
    ffts_cross_core_sync(PIPE_MTE3, ffts(9));
    asc_sync_block_wait(PIPE_S, 9);
    if (token == 0) {
        auto raw = (__ubuf__ int32_t *)scratch;
        read(raw, a.n1_ids, Routes * 8); read(scratch + 128, a.n1_prob, Routes * 4);
        asc_sync();
        deduplicate<Tokens, Routes>(raw, scratch + 128, raw + 192, raw + 320, raw + 256);
        asc_sync();
        write(a.n1_meta, raw + 320, 512);
    }
    releaseVector<6>();
}
} // namespace dsv41::aot::track_f::experts
