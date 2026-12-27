// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arguments.hpp"
#include "device.hpp"

namespace dsv41::aot::track_f {
template<class T = void> __aicore__ inline __gm__ T* gm(Address address) {
    return reinterpret_cast<__gm__ T*>(address);
}

template<class P> struct Bound : P {
    static constexpr bool mla = !P::draft;
    static constexpr int localWidth = P::draft ? 256 : 128;
    __gm__ bfloat16_t *o_gm, *mid, *res, *gamma, *nres, *ybf;
    __gm__ bfloat16_t *n1_gw, *gu4, *part24, *shared, *moe_out, *gamma2;
    __gm__ bfloat16_t *next_res, *next_y, *query;
    __gm__ float *cos_gm, *sin_gm, *pre, *post, *comb, *fn;
    __gm__ float *sc, *bs, *mhc_scr, *npre, *npost, *ncomb;
    __gm__ float *n1_text, *n1_visual, *n1_logits, *n1_prob, *n1_gu_s, *fn2;
    __gm__ float *sc2, *bs2, *next_pre, *next_post, *next_comb, *sinks;
    __gm__ fp8_e4m3fn_t *wa, *wb, *xf, *mf, *yfp8, *next_fp8;
    __gm__ uint8_t *sa, *sb, *xs, *ms, *win, *ysf;
    __gm__ uint8_t *n1_img, *n1_a, *n1_sa, *n1_xfp4, *n1_sxfp4, *w13;
    __gm__ uint8_t *s13, *q4, *sf4, *w2, *s2, *q_s;
    __gm__ uint8_t *sf_s, *z, *sz, *next_gsf, *ori, *workspace;
    __gm__ uint8_t *cmp, *address;
    __gm__ int64_t *n1_ids;
    __gm__ int32_t *n1_meta, *ori_idx, *ori_table, *ori_lengths, *cu, *metadata;
    __gm__ int32_t *cmp_table, *cmp_idx, *cmp_lengths;
    int64_t rank, ori_shape1, ori_stride0, ori_table_shape1, workspace_shape0;
    int64_t cmp_shape1, cmp_stride0, cmp_table_shape1;
    float neps, heps, n1_mult, neps2, heps2, attn_scale;
};

template<class P>
__aicore__ inline Bound<P> bind(const Arguments& args, const __gm__ Layer& l, const Step& s) {
    const auto& p = args.projection;
    const auto& h = args.connection;
    const auto& e = args.experts;
    const auto& f = args.front;
    const auto& t = args.attention;
    const auto& c = args.compressed;
    return { {},
        gm<bfloat16_t>(p.attention), // o_gm
        gm<bfloat16_t>(p.scaleScratch), // mid
        gm<bfloat16_t>(s.input), // res
        gm<bfloat16_t>(l.attentionGamma), // gamma
        gm<bfloat16_t>(h.residual), // nres
        gm<bfloat16_t>(h.hidden), // ybf
        gm<bfloat16_t>(l.gate), // n1_gw
        gm<bfloat16_t>(e.gateUp), // gu4
        gm<bfloat16_t>(e.down), // part24
        gm<bfloat16_t>(e.sharedOutput), // shared
        gm<bfloat16_t>(e.output), // moe_out
        gm<bfloat16_t>(l.expertGamma), // gamma2
        gm<bfloat16_t>(s.output), // next_res
        gm<bfloat16_t>(f.nextHidden), // next_y
        gm<bfloat16_t>(s.query), // query
        gm<float>(p.cosine), // cos_gm
        gm<float>(p.sine), // sin_gm
        gm<float>(h.pre), // pre
        gm<float>(h.post), // post
        gm<float>(h.mix), // comb
        gm<float>(l.attentionProjection), // fn
        gm<float>(l.attentionScale), // sc
        gm<float>(l.attentionBias), // bs
        gm<float>(h.scratch), // mhc_scr
        gm<float>(h.nextPre), // npre
        gm<float>(h.nextPost), // npost
        gm<float>(h.nextMix), // ncomb
        gm<float>(l.textBias), // n1_text
        gm<float>(l.visualBias), // n1_visual
        gm<float>(e.logits), // n1_logits
        gm<float>(e.probability), // n1_prob
        gm<float>(e.sharedGate), // n1_gu_s
        gm<float>(l.expertProjection), // fn2
        gm<float>(l.expertScale), // sc2
        gm<float>(l.expertBias), // bs2
        gm<float>(h.pre), // next_pre
        gm<float>(h.post), // next_post
        gm<float>(h.mix), // next_comb
        gm<float>(l.sinks), // sinks
        gm<fp8_e4m3fn_t>(l.outputA), // wa
        gm<fp8_e4m3fn_t>(l.outputB), // wb
        gm<fp8_e4m3fn_t>(p.rotated), // xf
        gm<fp8_e4m3fn_t>(p.intermediate), // mf
        gm<fp8_e4m3fn_t>(h.quantized), // yfp8
        gm<fp8_e4m3fn_t>(f.input), // next_fp8
        gm<uint8_t>(l.outputAScale), // sa
        gm<uint8_t>(l.outputBScale), // sb
        gm<uint8_t>(p.rotatedScale), // xs
        gm<uint8_t>(p.intermediateScale), // ms
        gm<uint8_t>(h.window), // win
        gm<uint8_t>(h.scale), // ysf
        gm<uint8_t>(e.imageMask), // n1_img
        gm<uint8_t>(l.sharedUp), // n1_a
        gm<uint8_t>(l.sharedUpScale), // n1_sa
        gm<uint8_t>(e.input), // n1_xfp4
        gm<uint8_t>(e.inputScale), // n1_sxfp4
        gm<uint8_t>(l.routedUp), // w13
        gm<uint8_t>(l.routedUpScale), // s13
        gm<uint8_t>(e.activated), // q4
        gm<uint8_t>(e.activatedScale), // sf4
        gm<uint8_t>(l.routedDown), // w2
        gm<uint8_t>(l.routedDownScale), // s2
        gm<uint8_t>(e.sharedInput), // q_s
        gm<uint8_t>(e.sharedScale), // sf_s
        gm<uint8_t>(l.sharedDown), // z
        gm<uint8_t>(l.sharedDownScale), // sz
        gm<uint8_t>(f.inputScale), // next_gsf
        gm<uint8_t>(l.localCache), // ori
        gm<uint8_t>(t.scratch), // workspace
        gm<uint8_t>(c.cache), // cmp
        gm<uint8_t>(t.addressTable), // address
        gm<int64_t>(e.ids), // n1_ids
        gm<int32_t>(e.routes), // n1_meta
        gm<int32_t>(t.indices), // ori_idx
        gm<int32_t>(l.blockTable), // ori_table
        gm<int32_t>(t.lengths), // ori_lengths
        gm<int32_t>(t.sequence), // cu
        gm<int32_t>(t.plan), // metadata
        gm<int32_t>(c.table), // cmp_table
        gm<int32_t>(c.indices), // cmp_idx
        gm<int32_t>(c.lengths), // cmp_lengths
        h.rank, t.pageRows, l.pageStride, t.tableWidth, t.workspaceBytes,
        c.pageRows, c.pageStride, c.tableWidth,
        h.normEpsilon, h.mixEpsilon, e.multiplier, f.normEpsilon, f.mixEpsilon, t.scale
    };
}
} // namespace dsv41::aot::track_f
