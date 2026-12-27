#pragma once

// Reduce residual taps for the Engram gate, then rebuild the live HC inputs after reload.
__simd_vf__ __forceinline__ void rsi_tap_mean_128(__ubuf__ bfloat16_t *residual, __ubuf__ bfloat16_t *out, int32_t M) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, static_cast<bfloat16_t>(0), m16);
#pragma unroll 1
    for (int m = 0; m < M; ++m) {
        vector_float a, b, c, d, e, f, g, h;
        vector_bfloat16_t x0, x1, x2, x3;
        asc_loadalign(x0, residual + (m * 4 + 0) * 128);
        asc_loadalign(x1, residual + (m * 4 + 1) * 128);
        asc_loadalign(x2, residual + (m * 4 + 2) * 128);
        asc_loadalign(x3, residual + (m * 4 + 3) * 128);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(a), reinterpret_cast<vector_bfloat16_t &>(b), zero, x0);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(c), reinterpret_cast<vector_bfloat16_t &>(d), zero, x1);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(e), reinterpret_cast<vector_bfloat16_t &>(f), zero, x2);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(g), reinterpret_cast<vector_bfloat16_t &>(h), zero, x3);
        asc_add(a, a, e, m32);
        asc_add(b, b, f, m32);
        asc_add(c, c, g, m32);
        asc_add(d, d, h, m32);
        asc_add(a, a, c, m32);
        asc_add(b, b, d, m32);
        asc_mul_scalar(a, a, 0.25f, m32);
        asc_mul_scalar(b, b, 0.25f, m32);
        asc_float2bfloat16_rn(x0, a, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(x1, b, m32, ASC_POSITION_EVEN);
        asc_deintlv(x0, x1, x0, x1);
        asc_storealign(out + m * 128, x0, m16);
    }
}
__simd_vf__ __forceinline__ void vf_res_engram_gate_stats_5120(__ubuf__ bfloat16_t *ub_h, __ubuf__ bfloat16_t *ub_k,
                                                               __ubuf__ float *ub_w, __ubuf__ float *ub_out) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_float sh0, sh1, sk0, sk1, sd0, sd1;
    asc_duplicate_scalar(sh0, 0.0f, m32);
    asc_duplicate_scalar(sh1, 0.0f, m32);
    asc_duplicate_scalar(sk0, 0.0f, m32);
    asc_duplicate_scalar(sk1, 0.0f, m32);
    asc_duplicate_scalar(sd0, 0.0f, m32);
    asc_duplicate_scalar(sd1, 0.0f, m32);
#pragma unroll 1
    for (int32_t off = 0; off < 5120; off += 128) {
        vector_bfloat16_t hb, kb;
        vector_float h0, h1, k0, k1, w0, w1, t0, t1;
        asc_loadalign(hb, ub_h + off);
        asc_loadalign(kb, ub_k + off);
        asc_loadalign(w0, ub_w + off);
        asc_loadalign(w1, ub_w + off + 64);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(h0), reinterpret_cast<vector_bfloat16_t &>(h1), z_bf, hb);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(k0), reinterpret_cast<vector_bfloat16_t &>(k1), z_bf, kb);
        asc_mula(sh0, h0, h0, m32);
        asc_mula(sh1, h1, h1, m32);
        asc_mula(sk0, k0, k0, m32);
        asc_mula(sk1, k1, k1, m32);
        asc_mul(t0, h0, w0, m32);
        asc_mul(t1, h1, w1, m32);
        asc_mula(sd0, t0, k0, m32);
        asc_mula(sd1, t1, k1, m32);
    }
    asc_add(sh0, sh0, sh1, m32);
    asc_reduce_sum(sh0, sh0, m32);
    asc_add(sk0, sk0, sk1, m32);
    asc_reduce_sum(sk0, sk0, m32);
    asc_add(sd0, sd0, sd1, m32);
    asc_reduce_sum(sd0, sd0, m32);
    asc_storealign_1st(ub_out + 0, sh0);
    asc_storealign_1st(ub_out + 1, sk0);
    asc_storealign_1st(ub_out + 2, sd0);
}

__simd_vf__ __forceinline__ void vf_res_engram_gate_apply_5120(__ubuf__ bfloat16_t *ub_h, __ubuf__ bfloat16_t *ub_v,
                                                               float sg) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_float zero, one, vsg, vexp, vgate;
    asc_duplicate_scalar(zero, 0.0f, m32);
    asc_duplicate_scalar(one, 1.0f, m32);
    asc_duplicate_scalar(vsg, sg, m32);
    asc_exp_sub(vexp, zero, vsg, m32);
    asc_add(vexp, vexp, one, m32);
    asc_div(vgate, one, vexp, m32);
#pragma unroll 1
    for (int32_t off = 0; off < 5120; off += 128) {
        vector_bfloat16_t hb, vb, o0, o1;
        vector_float h0, h1, v0, v1;
        asc_loadalign(hb, ub_h + off);
        asc_loadalign(vb, ub_v + off);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(h0), reinterpret_cast<vector_bfloat16_t &>(h1), z_bf, hb);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(v0), reinterpret_cast<vector_bfloat16_t &>(v1), z_bf, vb);
        asc_mula(h0, vgate, v0, m32);
        asc_mula(h1, vgate, v1, m32);
        asc_float2bfloat16_rn(o0, h0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(o1, h1, m32, ASC_POSITION_EVEN);
        asc_deintlv(o0, o1, o0, o1);
        asc_storealign(ub_h + off, o0, m16);
    }
}

__aicore__ __attribute__((noinline)) void
res_engram_gate_inplace_aiv(int32_t g, __gm__ bfloat16_t *kv_gm, __gm__ bfloat16_t *res_gm, __gm__ float *qk_w_gm) {
    const int32_t m = g >> 2;
    const int32_t s = g & 3;
    __ubuf__ bfloat16_t *ub_h = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Engram::hidden.offset);
    __ubuf__ bfloat16_t *ub_k = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Engram::key.offset);
    __ubuf__ bfloat16_t *ub_v = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Engram::value.offset);
    __ubuf__ float *ub_w = reinterpret_cast<__ubuf__ float *>(Scratch::Engram::weights.offset);
    __ubuf__ float *ub_st = reinterpret_cast<__ubuf__ float *>(Scratch::Engram::stats.offset);
    __gm__ bfloat16_t *h_ptr = res_gm + static_cast<int64_t>(m * 4 + s) * 5120;
    __gm__ bfloat16_t *k_ptr = kv_gm + static_cast<int64_t>(m * 5 + s) * 5120;
    __gm__ bfloat16_t *v_ptr = kv_gm + static_cast<int64_t>(m * 5 + 4) * 5120;
    asc_copy_gm2ub_align(ub_h, h_ptr, 10240u);
    asc_copy_gm2ub_align(ub_k, k_ptr, 10240u);
    asc_copy_gm2ub_align(ub_v, v_ptr, 10240u);
    asc_copy_gm2ub_align(ub_w, qk_w_gm + static_cast<int64_t>(s) * 5120, 20480u);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<vf_res_engram_gate_stats_5120>(ub_h, ub_k, ub_w, ub_st);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
    float sh = ub_st[0], sk = ub_st[1], sd = ub_st[2];
    float mh = sh * (1.0f / 5120.0f) + 1e-20f;
    float mk = sk * (1.0f / 5120.0f) + 1e-20f;
    float rstd = 1.0f / (sqrt(mh) * sqrt(mk));
    float d = sd * rstd * 0.013975424859373685f;
    float ad = (d < 0.0f) ? -d : d;
    if (ad < 1e-6f) ad = 1e-6f;
    float sg = (d < 0.0f) ? -sqrt(ad) : sqrt(ad);
    asc_vf_call<vf_res_engram_gate_apply_5120>(ub_h, ub_v, sg);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(h_ptr, ub_h, 10240u);
}

__simd_vf__ __forceinline__ void vf_res_mhc_128_recompute_y_sq(int32_t M) {
    __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
    __ubuf__ float *ub_y_f32 = reinterpret_cast<__ubuf__ float *>(Ub::y.offset);
    __ubuf__ float *ub_sq_out = reinterpret_cast<__ubuf__ float *>(Ub::sq.offset);
    __ubuf__ float *ub_coeff = reinterpret_cast<__ubuf__ float *>(Ub::coeff.offset);
    vector_bfloat16_t z_bf;
    asc_duplicate_scalar(z_bf, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane;
    asc_arange(lane, 0);
    vector_float v_sq_pack;
    asc_duplicate_scalar(v_sq_pack, 0.0f, m32);
#pragma unroll 1
    for (int32_t m = 0; m < M; ++m) {
        __ubuf__ float *cm = ub_coeff + m * 32;
        vector_bfloat16_t b0;
        vector_float r0a, r0b, sq_hc_acc, y0, y1, c0;
        asc_loadalign(b0, ub_res_live + (m * 4 + 0) * 128);
        asc_storealign(reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::dense_hc.offset) + m * 16, b0,
                       static_cast<uint16_t>(Cfg::rows), 0, asc_create_mask_b16(PAT_ALL));
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(r0a), reinterpret_cast<vector_bfloat16_t &>(r0b), z_bf, b0);
        asc_mul(sq_hc_acc, r0a, r0a, m32);
        asc_mula(sq_hc_acc, r0b, r0b, m32);
        asc_loadalign_brc_elem_postupdate(c0, cm, 1);
        asc_mul(y0, c0, r0a, m32);
        asc_mul(y1, c0, r0b, m32);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
            asc_loadalign(b0, ub_res_live + (m * 4 + s) * 128);
            asc_storealign(reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::dense_hc.offset) +
                               s * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)) + m * 16,
                           b0, static_cast<uint16_t>(Cfg::rows), 0, asc_create_mask_b16(PAT_ALL));
            asc_intlv(reinterpret_cast<vector_bfloat16_t &>(r0a), reinterpret_cast<vector_bfloat16_t &>(r0b), z_bf, b0);
            asc_mula(sq_hc_acc, r0a, r0a, m32);
            asc_mula(sq_hc_acc, r0b, r0b, m32);
            asc_loadalign_brc_elem_postupdate(c0, cm, 1);
            asc_mula(y0, c0, r0a, m32);
            asc_mula(y1, c0, r0b, m32);
        }
        asc_storealign(ub_y_f32 + m * 128, y0, m32);
        asc_storealign(ub_y_f32 + m * 128 + 64, y1, m32);
        vector_float sq_y_acc, red_y, red_hc;
        asc_mul(sq_y_acc, y0, y0, m32);
        asc_mula(sq_y_acc, y1, y1, m32);
        asc_reduce_sum(red_y, sq_y_acc, m32);
        asc_duplicate(red_y, red_y, m32);
        asc_reduce_sum(red_hc, sq_hc_acc, m32);
        asc_duplicate(red_hc, red_hc, m32);
        vector_bool ms;
        asc_eq_scalar(ms, lane, m, m32);
        asc_select(v_sq_pack, red_y, v_sq_pack, ms);
        asc_eq_scalar(ms, lane, 32 + m, m32);
        asc_select(v_sq_pack, red_hc, v_sq_pack, ms);
    }
    asc_storealign(ub_sq_out, v_sq_pack, m32);
}

__aicore__ __attribute__((noinline)) void res_live_eng_reload_recompute_aiv(__gm__ bfloat16_t *res_gm, int32_t col0,
                                                                            int32_t M) {
    __ubuf__ bfloat16_t *ub_res_live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
    asc_copy_gm2ub_align(ub_res_live, res_gm + col0, static_cast<uint16_t>(M * 4), 256u, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 10240u, 256u);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
    asc_vf_call<vf_res_mhc_128_recompute_y_sq>(M);
}
