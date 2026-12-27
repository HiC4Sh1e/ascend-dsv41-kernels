#pragma once

template <uint32_t Base = 0u>
__aicore__ __forceinline__ void
res_run_sinkhorn_aiv(int32_t row, int32_t M, int32_t num_sinkhorn_iters, __gm__ float *scratch_fn,
                     __gm__ float *scratch_sq, __gm__ float *hc_scale, __gm__ float *hc_base, __gm__ float *coeff_out) {
    if (row >= M) return;
    __ubuf__ float *ub_partials = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::partials.offset);
    __ubuf__ float *ub_all_sq = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::squares.offset);
    __ubuf__ float *ub_scale = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::scale.offset);
    __ubuf__ float *ub_base = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::base.offset);
    __ubuf__ float *ub_params = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::parameters.offset);
    __ubuf__ float *ub_pack_out = reinterpret_cast<__ubuf__ float *>(Base + Scratch::Sinkhorn::output.offset);

    asc_copy_gm2ub_align(ub_partials, scratch_fn + static_cast<int64_t>(row) * 20 * 32, 20u * 32u * sizeof(float));
    asc_copy_gm2ub_align(ub_all_sq, scratch_sq, 40u * 64u * sizeof(float));
    asc_copy_gm2ub_align(ub_scale, hc_scale, 32u);
    asc_copy_gm2ub_align(ub_base, hc_base, 96u);
    ub_params[0] = 1e-6f;
    ub_params[1] = 1e-6f;
    ub_params[2] = 2.0f;
    ub_params[3] = 1e-6f;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID6);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID6);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);

    asc_vf_call<vf_res_sinkhorn_pack_row<Base>>(row, num_sinkhorn_iters);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_copy_ub2gm_align(coeff_out + static_cast<int64_t>(row) * 32, ub_pack_out, 32u * sizeof(float));
}

__aicore__ __attribute__((noinline)) void
res_run_hc_fn_aic(bool nz, bool ub2l1_hc, uint32_t bid, uint32_t sk_base_bid, bool do_barrier_wake,
                  __gm__ bfloat16_t *fn_bf16_pack, __gm__ bfloat16_t *r_packed, __gm__ float *scratch_fn, int32_t M,
                  asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    if (bid >= kStripeBegin) {
        const uint32_t c = bid - kStripeBegin;
        constexpr uint32_t BM = Cfg::bm, BN = 32, BK = 1024;
        constexpr uint32_t MM = Cfg::bm, MN = 32, MK = 256;
        constexpr uint32_t kL0S = 2;
        // HC A stays live across the QKV weight prefetch.
        constexpr l1_ptr<bfloat16_t, Major::K> l1a(BM, BK, L1Map::hc_a.offset);
        // FFN reuses the low bank after QKV-A drains. Attention uses a separate B panel.
        const l1_ptr<bfloat16_t, Major::K> l1b(
            BN, BK,
            (sk_base_bid == kFfnBegin || sk_base_bid == kSinkhornBegin) ? L1Map::ffn_hc_b.offset : L1Map::hc_b.offset);
        static_assert(320u * 1024u <= l1a.addr);
        constexpr l0a_ptr<bfloat16_t> l0a(MM, MK);
        constexpr l0b_ptr<bfloat16_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);

        const gm_ptr<bfloat16_t, Major::K> gm_a(BK, reinterpret_cast<uintptr_t>(r_packed) +
                                                        static_cast<uint64_t>(c) * M * BK * sizeof(bfloat16_t));
        const gm_ptr<bfloat16_t, Major::K> gm_b(BK, reinterpret_cast<uintptr_t>(fn_bf16_pack) +
                                                        static_cast<uint64_t>(c) * BN * BK * sizeof(bfloat16_t));

        if (nz)
            res_nz_copy(l1b.ptr<uint8_t>(), gm_b.ptr<uint8_t>(), 1, 65536, 65536, l2_mode);
        else
            copy_gm_to_l1(l1b[0], gm_b.index(0, 0), BN, BK, l2_mode);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        {
            auto b0_pre = l0b[0].as_mad_aligned(MN, MK);
            auto b1_pre = l0b[1].as_mad_aligned(MN, MK);
            copy_l1_to_l0b(b0_pre, l1b[0], 0, 0u);
            copy_l1_to_l0b(b1_pre, l1b[0], 0, MK);
        }
        wait_intra_block(PIPE_MTE2, 0, 15);
        wait_intra_block(PIPE_MTE2, 1, 15);

        if (!ub2l1_hc) {
            copy_gm_to_l1(l1a[0], gm_a.index(0, 0), static_cast<uint32_t>(M), BK);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l0_s = 0;
        for (uint32_t km = 0; km < BK; km += MK) {
            const bool is_first = (km == 0u);
            const bool is_last = (km + MK >= BK);
            auto l0a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
            auto l0b_t = l0b[l0_s].as_mad_aligned(MN, MK);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(l0a_t, l1a[0], 0, km);
            if (km >= 2u * MK) copy_l1_to_l0b(l0b_t, l1b[0], 0, km);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, l0a_t, l0b_t, static_cast<uint32_t>(M), MN, MK,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
        copy_l0c_to_gm(scratch_fn + static_cast<uint64_t>(c) * 32u, l0c_tile, static_cast<uint32_t>(M), 32u, 20u * 32u);
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    }
    if (do_barrier_wake) {
        if ASCEND_IS_AIC {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            pipe_barrier(PIPE_FIX);
        }
        asc_sync_inter_arrive(PIPE_FIX, 13);
        asc_sync_inter_wait(PIPE_FIX, 13);
        const uint32_t sk_end = (sk_base_bid + 3u > Cfg::cores) ? Cfg::cores : (sk_base_bid + 3u);
        if (bid >= sk_base_bid && bid < sk_end) {
            set_intra_block(PIPE_FIX, 0, 13);
            set_intra_block(PIPE_FIX, 1, 13);
        }
    }
}

__aicore__ __forceinline__ void res_publish_ffn(bool ub2l1_hc, uint32_t bid, uint32_t sub, int32_t M,
                                                __gm__ bfloat16_t *r_packed) {
    auto *live = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::residual.offset);
    if (ub2l1_hc) {
        auto *dst = reinterpret_cast<__cbuf__ uint8_t *>(L1Map::hc_a.offset + sub * (Cfg::bm * 1024u));
        auto *dense_hc = reinterpret_cast<__ubuf__ bfloat16_t *>(Ub::dense_hc.offset);
        asc_copy_ub2l1(dst, dense_hc, 32, static_cast<uint16_t>(M), static_cast<uint16_t>(Cfg::rows - M),
                       static_cast<uint16_t>(Cfg::bm - M));
    } else {
        asc_copy_ub2gm_align(r_packed + (bid - kStripeBegin) * M * 1024u + sub * 512u, live, static_cast<uint16_t>(M),
                             1024u, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 2048u, 1024u);
    }
    pipe_barrier(PIPE_MTE3);
    set_intra_block(PIPE_MTE3, sub, 15);
}

// Helper: Stage 5B MoE W2 on 32 AICs (bid 0..31, BN=160, MN=80 -> supports routed_inter=2304 or 1152)
