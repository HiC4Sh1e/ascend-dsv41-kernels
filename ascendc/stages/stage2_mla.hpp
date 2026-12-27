#pragma once

#include "verify_layer.hpp"

__aicore__ __forceinline__ void VerifyLayer::mla_cube() {
    if constexpr (Cfg::prefetch_ca_qk) {
        if (prefetch_ca) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            const l1_ptr<bfloat16_t, Major::K> l1_kv_pre(128, 512, kv_hi);
            constexpr l0b_ptr<bfloat16_t> l0b_qk_pre(128, 128);
            copy_l1_to_l0b(l0b_qk_pre[0].as_mad_aligned(128u, 128u), l1_kv_pre[0], 0, 0u);
            copy_l1_to_l0b(l0b_qk_pre[1].as_mad_aligned(128u, 128u), l1_kv_pre[0], 0, 128u);
        }
    }
    // Wait for run.q_out ready (flag 14 from AIV)
    wait_intra_block(PIPE_MTE2, 0, 14);
    attention_tiles();

    pipe_barrier(PIPE_FIX);
    asc_sync_inter_arrive(PIPE_FIX, 13);
    asc_sync_inter_wait(PIPE_FIX, 13);
    if (run.bid < 16u) {
        set_intra_block(PIPE_FIX, 0, 13);
        set_intra_block(PIPE_FIX, 1, 13);
    }
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
}

__aicore__ __forceinline__ void VerifyLayer::mla_vector() {
    softmax_tiles();

    if (li > 0 && run.bid >= 24u && run.bid < 30u && sub == 1u) {
        for (int32_t row = static_cast<int32_t>(run.bid - 24u); row < M; row += 6) {
            res_run_sinkhorn_aiv(row, M, 20, run.scratch_fn_b, run.scratch_sq_b, run.prev_ffn_scale, run.prev_ffn_base,
                                 run.coeff_a);
            if (row + 6 < M) pipe_barrier(PIPE_ALL);
        }
    }

    // Phase 2 Merge + Direct MXFP4 on run.bid 0..15 (32 AIVs = 8 heads x 4 groups of 128 dims)
    merge_attention();

    asc_sync_inter_arrive(PIPE_MTE3, 7);
    asc_sync_inter_wait(PIPE_S, 7);
    if (sub == 0u)
        set_intra_block(PIPE_S, 0, 14); // Wake WO-A after the previous FFN Sinkhorn coefficients are visible.
}

__aicore__ __forceinline__ void VerifyLayer::attention_tiles() {
    if (run.bid < n_mla_blocks) {
        for (uint32_t mla_id = run.bid; mla_id < n_mla_blocks; mla_id += Cfg::cores) {
            const int32_t tok = static_cast<int32_t>(mla_id) / n_splits;
            const int32_t sp = static_cast<int32_t>(mla_id) - tok * n_splits;
            const uint32_t req = static_cast<uint32_t>(tok) / 6u;
            const uint32_t ltok = static_cast<uint32_t>(tok) - req * 6u;
            const bool is_swa = (sp == 0);
            const bool is_req_lin = req_linear(req);
            const bool cur_pre_ca = prefetch_ca && (mla_id == run.bid);

            constexpr l1_ptr<bfloat16_t, Major::K> l1_q(16, 512, L1Map::mla_q.offset);
            constexpr uint32_t kv_addr = kv_hi;
            const l1_ptr<bfloat16_t, Major::K> l1_kv_k(128, 512, kv_addr);
            const l1_ptr<bfloat16_t, Major::MN> l1_kv_v(512, 128, kv_addr);
            constexpr l1_ptr<bfloat16_t, Major::K> l1_p(16, 128, L1Map::mla_p.offset);
            constexpr l0a_ptr<bfloat16_t> l0a_qk(16, 128);
            constexpr l0b_ptr<bfloat16_t> l0b_qk(128, 128);
            constexpr l0c_ptr<float> l0c_s(16, 128);
            constexpr l0a_ptr<bfloat16_t> l0a_pv(16, 128);
            constexpr l0b_ptr<bfloat16_t> l0b_pv(128, 128);
            constexpr l0c_ptr<float> l0c_o(16, 128);
            constexpr ub_ptr<float> ub_s(16, 128, Scratch::Mla::scores.offset);

            const gm_ptr<bfloat16_t, Major::K> gm_q(
                kResHeadDim,
                reinterpret_cast<uintptr_t>(run.q_out + static_cast<int64_t>(tok) * kResHeads * kResHeadDim));
            const __gm__ bfloat16_t *kv_ptr =
                is_swa ? bs4_req_ring_ptr(run.bs4_req_desc, kv_swa, run.seq_ring_stride_b, req, run.base_layer + li)
                       : (is_req_lin ? bs4_req_ca_kv_ptr(run.bs4_req_desc, li_kv_ca_src, req, run.base_layer + li) +
                                           (sp - 1) * 128 * kResHeadDim
                                     : kv_ca_packed + (tok * 512 + (sp - 1) * 128) * kResHeadDim);
            const gm_ptr<bfloat16_t, Major::K> gm_kv(kResHeadDim, reinterpret_cast<uintptr_t>(kv_ptr));

            copy_gm_to_l1(l1_q[0], gm_q.index(0, 0), kResHeads, kResHeadDim);
            if (!is_swa) {
                if (!cur_pre_ca) copy_gm_to_l1(l1_kv_k[0], gm_kv.index(0, 0), 128u, kResHeadDim, kv_l2);
            } else {
                const uint32_t stage = ltok + 1u;
                const uint32_t hist = 128u - stage;
                const gm_ptr<bfloat16_t, Major::K> current(kResHeadDim,
                                                           reinterpret_cast<uintptr_t>(kv_ptr + 128u * kResHeadDim));
                const uint32_t first = (static_cast<uint32_t>(asc_load_dev(run.positions + req * 6u)) + stage) & 127u;
                const uint32_t a = (128u - first) < hist ? (128u - first) : hist;
                copy_gm_to_l1(l1_kv_k[0], gm_kv.index(first, 0), a, kResHeadDim, kv_l2);
                if (hist > a)
                    copy_gm_to_l1(l1_kv_k.offset_bytes(a * 32u), gm_kv.index(0, 0), hist - a, kResHeadDim, kv_l2);
                copy_gm_to_l1(l1_kv_k.offset_bytes(hist * 32u), current.index(0, 0), stage, kResHeadDim, kv_l2);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

            if (run.bid < 16u && mla_id == run.bid) {
                const gm_ptr<float8_e4m3_t, Major::K> b(kResAttnDim, reinterpret_cast<uintptr_t>(woa_q));
                const gm_ptr<int16_t, Major::MN> sf(kResWoMid, reinterpret_cast<uintptr_t>(woa_sf));
                res_load_sf_b(true, oa_sf[0], sf, run.bid * 64u, 0, 64u, 64u, 1u, dense_l2);
                res_load_w_b(true, oa_b_lo[0], b, run.bid * 64u, 0u, 64u, 2048u, dense_l2);
                res_load_w_b(true, oa_b_hi[0], b, run.bid * 64u, 2048u, 64u, 2048u, dense_l2);
            }
            wait_intra_block(PIPE_FIX, 0, 6);
            auto l0c_s_t = l0c_s.as_mad_aligned(kResHeads, 128u);
            set_flags<PIPE_M, PIPE_MTE1, 2>();
            uint32_t l0_s = 0;
            for (uint32_t km = 0; km < kResHeadDim; km += 128u) {
                const bool is_first = (km == 0u), is_last = (km + 128u >= kResHeadDim);
                auto a_t = l0a_qk[l0_s].as_mad_aligned(kResHeads, 128u);
                auto b_t = l0b_qk[l0_s].as_mad_aligned(128u, 128u);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                copy_l1_to_l0a(a_t, l1_q[0], 0, km);
                if (!Cfg::prefetch_ca_qk || !cur_pre_ca || km >= 256u) copy_l1_to_l0b(b_t, l1_kv_k[0], 0, km);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_s_t, a_t, b_t, kResHeads, 128u, 128u,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
            }
            copy_l0c_to_ub(ub_s, l0c_s_t, kResHeads, 128u, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
            set_intra_block(PIPE_FIX, 0, 3);
            wait_flags<PIPE_M, PIPE_MTE1, 2>();

            // PV drains before FIX join 13 and the next QK flag 3.
            static_assert(l1_p.addr == L1Map::mla_p.offset);
            copy_l1_to_l0b(l0b_pv[0].as_mad_aligned(128u, 128u), l1_kv_v[0], 0u, 0);
            copy_l1_to_l0b(l0b_pv[1].as_mad_aligned(128u, 128u), l1_kv_v[0], 128u, 0);
            if (Ca::fast_mla) {
                wait_intra_block(PIPE_MTE1, 0, 8);
            } else {
                // Wait for AIV softmax P ready (flag 8)
                wait_intra_block(PIPE_MTE2, 0, 8);
                const gm_ptr<bfloat16_t, Major::K> gm_p(
                    128u,
                    reinterpret_cast<uintptr_t>(run.mla_p_stage + static_cast<int64_t>(mla_id) * kResHeads * 128));
                copy_gm_to_l1(l1_p[0], gm_p.index(0, 0), kResHeads, 128u);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            }

            set_flags<PIPE_M, PIPE_MTE1, 2>();
            l0_s = 0;
            auto a_p = l0a_pv[0].as_mad_aligned(kResHeads, 128u);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
            copy_l1_to_l0a(a_p, l1_p[0], 0, 0);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
            // 4-slot L0C (32 KiB << 256 KiB): eliminates ALL PIPE_FIX -> PIPE_M stalls across nb=0..3.
            for (uint32_t nb = 0; nb < 4u; ++nb) {
                const uint32_t d0 = nb * 128u;
                auto b_v = l0b_pv[l0_s].as_mad_aligned(128u, 128u);
                auto o_t = l0c_o[nb].as_mad_aligned(kResHeads, 128u);
                if (nb > 0u) asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                if (nb >= 2u) copy_l1_to_l0b(b_v, l1_kv_v[0], d0, 0);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(o_t, a_p, b_v, kResHeads, 128u, 128u, asc_unit_flag_mode::ENABLE_UPDATE, true);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                // Hardware FixPipe FP32 -> BF16 store: halves run.mla_part_o GM traffic (491.5 KB -> 245.8 KB).
                copy_l0c_to_gm(reinterpret_cast<__gm__ bfloat16_t *>(run.mla_part_o) +
                                   (static_cast<int64_t>(nb) * n_mla_blocks + mla_id) * 128,
                               o_t, kResHeads, 128u, static_cast<uint64_t>(4u * n_mla_blocks * 128u));
                l0_s ^= 1u;
            }
            wait_flags<PIPE_M, PIPE_MTE1, 2>();
            if (mla_id + Cfg::cores < n_mla_blocks) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID7);
                asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID7);
            }
        }
    } else if (run.bid < 16u) {
        // Idle SWA blocks 6..15 also preload W8A8 WO_a DURING SWA MLA.
        const gm_ptr<float8_e4m3_t, Major::K> b(kResAttnDim, reinterpret_cast<uintptr_t>(woa_q));
        const gm_ptr<int16_t, Major::MN> sf(kResWoMid, reinterpret_cast<uintptr_t>(woa_sf));
        res_load_sf_b(true, oa_sf[0], sf, run.bid * 64u, 0, 64u, 64u, 1u, dense_l2);
        res_load_w_b(true, oa_b_lo[0], b, run.bid * 64u, 0u, 64u, 2048u, dense_l2);
        res_load_w_b(true, oa_b_hi[0], b, run.bid * 64u, 2048u, 64u, 2048u, dense_l2);
    }
}

__aicore__ __forceinline__ void VerifyLayer::softmax_tiles() {
    if (run.bid < n_mla_blocks && sub == 0u) {
        __ubuf__ float *ub_s = reinterpret_cast<__ubuf__ float *>(Scratch::Mla::scores.offset);
        __ubuf__ bfloat16_t *ub_p = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Mla::probabilities.offset);
        __ubuf__ float *ub_ml_tmp = reinterpret_cast<__ubuf__ float *>(Scratch::Mla::stats.offset);
        for (uint32_t mla_id = run.bid; mla_id < n_mla_blocks; mla_id += Cfg::cores) {
            wait_intra_block(PIPE_V, 0, 3);
            const int32_t mask_row = static_cast<int32_t>(mla_id) / n_splits;
            const int32_t mask_part = static_cast<int32_t>(mla_id) - mask_row * n_splits;
            const int32_t mask_n = asc_load_dev(run.positions + mask_row) + 1;
            const int32_t mask_ca = (run.base_layer + li < 20 ? mask_n / 2 : mask_n);
            const int32_t mask_lo = mask_part == 0 ? 128 - mask_n : 0;
            const int32_t mask_hi = mask_part == 0 ? 128 : mask_ca - 128 * (mask_part - 1);
            if (mask_lo > 0 || mask_hi < 128)
                asc_vf_call<vf_masked_softmax>(ub_s, ub_p, ub_ml_tmp, mask_lo, mask_hi);
            else if (Ca::fast_mla)
                asc_vf_call<vf_res_mla_softmax_8x128_nz>(ub_s, ub_p, ub_ml_tmp);
            else
                asc_vf_call<vf_res_mla_softmax_8x128>(ub_s, ub_p, ub_ml_tmp, 128);
            set_intra_block(PIPE_V, 0, 6);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(run.mla_part_ml + static_cast<int64_t>(mla_id) * kResHeads * 2, ub_ml_tmp, 64u);
            {
                constexpr uint64_t kMlRepSlot = Arena::ml.offset;
#pragma unroll
                for (uint64_t c = 0; c < 3ull; ++c) {
                    asc_copy_ub2gm_align(
                        reinterpret_cast<__gm__ float *>(run.local_base + kMlRepSlot + c * Arena::large_replica) +
                            static_cast<int64_t>(mla_id) * kResHeads * 2,
                        ub_ml_tmp, 64u);
                }
            }
            if (Ca::fast_mla) {
                // L1 [8,16,16] BF16, transfer the first eight heads only.
                auto *dst = reinterpret_cast<__cbuf__ uint8_t *>(L1Map::mla_p.offset);
                asc_copy_ub2l1(dst, ub_p, 8, 8, 0, 8);
            } else
                asc_copy_ub2gm_align(run.mla_p_stage + static_cast<int64_t>(mla_id) * kResHeads * 128, ub_p, 2048u);
            pipe_barrier(PIPE_MTE3);
            set_intra_block(PIPE_MTE3, 0, 8); // Publish P and m/l together.
        }
    }
}

__aicore__ __forceinline__ void VerifyLayer::merge_attention() {
    if (run.bid < 16u) {
        wait_intra_block(PIPE_MTE2, sub, 13); // MLA PV done.
        const uint32_t wid = run.bid * 2u + sub;
        const int32_t h = static_cast<int32_t>(wid >> 2u);
        const int32_t g = static_cast<int32_t>(wid & 3u);
        const int32_t d0 = g * 128;

        __ubuf__ bfloat16_t *ub_o_base = reinterpret_cast<__ubuf__ bfloat16_t *>(Scratch::Mla::output.offset);
        __ubuf__ float *ub_ml_base = reinterpret_cast<__ubuf__ float *>(Scratch::Mla::partials.offset);
        __ubuf__ float *ub_cs_base = reinterpret_cast<__ubuf__ float *>(Scratch::Mla::trig.offset);
        __ubuf__ uint8_t *ub_q_base_m = reinterpret_cast<__ubuf__ uint8_t *>(Scratch::Mla::quant.offset);
        __ubuf__ int16_t *ub_sfo_base = reinterpret_cast<__ubuf__ int16_t *>(Scratch::Mla::scales.offset);
        __ubuf__ int16_t *ub_sfo_all = reinterpret_cast<__ubuf__ int16_t *>(Scratch::Mla::packed.offset);
        const float sink_v = attn_sink[h];
        const int32_t col0 = h * 512 + d0;
        const uint32_t pl = wid & 3u;
        __gm__ float *ml_src_base =
            (pl == 0u) ? run.mla_part_ml
                       : reinterpret_cast<__gm__ float *>(run.local_base + Arena::ml.offset +
                                                          static_cast<uint64_t>(pl - 1u) * Arena::large_replica);
        for (uint32_t i = 0u; i < 2u * Cfg::bm; ++i) ub_sfo_all[i] = 0;
        const uint32_t req_blocks = 6u * static_cast<uint32_t>(n_splits);
        set_flags<PIPE_V, PIPE_MTE2, 2, 0>();
        set_flags<PIPE_MTE3, PIPE_V, 2, 2>();
        set_flags<PIPE_S, PIPE_V, 2, 4>();
        {
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_copy_gm2ub_align(ub_ml_base, ml_src_base, req_blocks * 16u * sizeof(float));
            if (n_splits == 5) {
                asc_copy_gm2ub_align(ub_o_base,
                                     reinterpret_cast<__gm__ bfloat16_t *>(run.mla_part_o) +
                                         (static_cast<int64_t>(h) * 4 + g) * n_mla_blocks * 128,
                                     req_blocks * 256u);
            } else {
                asc_copy_gm2ub_align(ub_o_base,
                                     reinterpret_cast<__gm__ bfloat16_t *>(run.mla_part_o) +
                                         (static_cast<int64_t>(h) * 4 + g) * n_mla_blocks * 128,
                                     static_cast<uint16_t>(req_blocks), 256u, 0, 0, false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 256u, 1280u);
            }
            if (g == 3) asc_copy_gm2ub_align(ub_cs_base, cos_sin_half, 6u * 256u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        for (uint32_t req = 0u; req < Cfg::batch; ++req) {
            const uint32_t p = req & 1u;
            if (req + 1u < Cfg::batch) {
                const uint32_t np = p ^ 1u, nreq = req + 1u, nrb0 = nreq * req_blocks;
                asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(np));
                asc_copy_gm2ub_align(ub_ml_base + np * 512u, ml_src_base + static_cast<int64_t>(nrb0) * 16,
                                     req_blocks * 16u * sizeof(float));
                if (n_splits == 5) {
                    asc_copy_gm2ub_align(ub_o_base + np * 4096u,
                                         reinterpret_cast<__gm__ bfloat16_t *>(run.mla_part_o) +
                                             ((static_cast<int64_t>(h) * 4 + g) * n_mla_blocks + nrb0) * 128,
                                         req_blocks * 256u);
                } else {
                    asc_copy_gm2ub_align(ub_o_base + np * 4096u,
                                         reinterpret_cast<__gm__ bfloat16_t *>(run.mla_part_o) +
                                             ((static_cast<int64_t>(h) * 4 + g) * n_mla_blocks + nrb0) * 128,
                                         static_cast<uint16_t>(req_blocks), 256u, 0, 0, false,
                                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 256u, 1280u);
                }
                if (g == 3)
                    asc_copy_gm2ub_align(ub_cs_base + np * 512u, cos_sin_half + static_cast<int64_t>(nreq * 6u) * 64,
                                         6u * 256u);
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(np));
            }
            __ubuf__ bfloat16_t *ub_o_in = ub_o_base + p * 4096u;
            __ubuf__ float *ub_ml_raw = ub_ml_base + p * 512u;
            __ubuf__ float *ub_cs_in = ub_cs_base + p * 512u;
            __ubuf__ uint8_t *ub_q = ub_q_base_m + p * 2048u;
            __ubuf__ int16_t *ub_sfo = ub_sfo_base + p * 128u;
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2u + p));
            asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(4u + p));
            if (Ca::fast_mla)
                asc_vf_call<vf_res_mla_merge_fp8<true>>(ub_o_in, ub_ml_raw, h, sink_v, ub_cs_in, ub_q, ub_sfo, 6,
                                                        n_splits, (g == 3) ? 1 : 0);
            else
                asc_vf_call<vf_res_mla_merge_fp8<false>>(ub_o_in, ub_ml_raw, h, sink_v, ub_cs_in, ub_q, ub_sfo, 6,
                                                         n_splits, (g == 3) ? 1 : 0);
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(p));
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2u + p));
            asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(4u + p));
            asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(4u + p));
            for (uint32_t lm = 0u; lm < 6u; ++lm) {
                ub_sfo_all[req * 6u + lm] = ub_sfo[lm];
                ub_sfo_all[Cfg::bm + req * 6u + lm] = ub_sfo[Cfg::bm + lm];
            }
            asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(4u + p));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2u + p));
            asc_copy_ub2gm_align(run.mla_out_q + static_cast<int64_t>(req * 6u) * 4096 + col0, ub_q,
                                 static_cast<uint16_t>(6), 128u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 4096u,
                                 256u);
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2u + p));
        }
        wait_flags<PIPE_V, PIPE_MTE2, 2, 0>();
        wait_flags<PIPE_MTE3, PIPE_V, 2, 2>();
        wait_flags<PIPE_S, PIPE_V, 2, 4>();
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID6);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID6);
        asc_copy_ub2gm_align(run.mla_out_sf + static_cast<int64_t>(wid * 2) * Cfg::bm, ub_sfo_all, Cfg::bm * 4u);
    }
}
