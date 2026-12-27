#pragma once

#include "layer.hpp"
#include "detail/attention.hpp"
#include "detail/hyperconnection.hpp"

namespace dsv41::draft {

// Each token has two jobs: cached history and the five proposed rows. Merge after both softmaxes.
__aicore__ __forceinline__ void Layer::mla_cube() {
    wait_intra_block(PIPE_MTE2, 0, 14);
    for (uint32_t mb = run.bid; mb < n_mla_blocks; mb += Shape::cores) {
        if (mb != run.bid) pipe_barrier(PIPE_ALL);
        const int32_t tok = static_cast<int32_t>(mb / 2u);
        constexpr l1_ptr<bfloat16_t, Major::K> l1_q(16, 512, L1Map::bank.offset);
        constexpr l1_ptr<bfloat16_t, Major::K> l1_kv_k(128, 512, l1_q.offset(1));
        constexpr l1_ptr<bfloat16_t, Major::MN> l1_kv_v(512, 128, l1_q.offset(1));
        constexpr l1_ptr<bfloat16_t, Major::K> l1_p(16, 128, l1_kv_k.offset(1));
        constexpr l0a_ptr<bfloat16_t> l0a_qk(16, 128);
        constexpr l0b_ptr<bfloat16_t> l0b_qk(128, 128);
        constexpr l0c_ptr<float> l0c_s(16, 128);
        constexpr l0a_ptr<bfloat16_t> l0a_pv(16, 128);
        constexpr l0b_ptr<bfloat16_t> l0b_pv(128, 128);
        constexpr l0c_ptr<float> l0c_o(16, 128);
        constexpr ub_ptr<float> ub_s(16, 128, Softmax::scores.offset);
        const gm_ptr<bfloat16_t, Major::K> gm_q(
            kHeadDim, reinterpret_cast<uintptr_t>(run.q_out + static_cast<int64_t>(tok) * kHeads * kHeadDim));
        const uint32_t mla_sb = static_cast<uint32_t>(tok) / 5u;
        const uint64_t kv_swa_b_addr =
            (run.bs_rings_base[mla_sb] != 0ull)
                ? (run.bs_rings_base[mla_sb] + static_cast<uint64_t>(40 + li) * 134ull * 512ull * 2ull)
                : reinterpret_cast<uintptr_t>(kv_swa);
        const gm_ptr<bfloat16_t, Major::K> gm_kv(kHeadDim, kv_swa_b_addr);
        copy_gm_to_l1(l1_q[0], gm_q.index(0, 0), kHeads, kHeadDim);
        if ((mb & 1u) == 0u) {
            copy_gm_to_l1(l1_kv_k[0], gm_kv.index(0, 0), 128u, kHeadDim);
        } else {
            copy_gm_to_l1(l1_kv_k[0], gm_kv.index(128, 0), 5u, kHeadDim);
            fill_l1(l1_kv_k.offset_bytes(5u * 32u).ptr<int16_t>(), static_cast<int16_t>(0), 32u, 123u, 5u);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_intra_block(PIPE_FIX, 0, 6);
        auto l0c_s_t = l0c_s.as_mad_aligned(kHeads, 128u);
        set_flags<PIPE_M, PIPE_MTE1, 2>();
        uint32_t l0_s = 0;
        for (uint32_t km = 0; km < kHeadDim; km += 128u) {
            const bool is_first = (km == 0u), is_last = (km + 128u >= kHeadDim);
            auto a_t = l0a_qk[l0_s].as_mad_aligned(kHeads, 128u);
            auto b_t = l0b_qk[l0_s].as_mad_aligned(128u, 128u);
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0a(a_t, l1_q[0], 0, km);
            copy_l1_to_l0b(b_t, l1_kv_k[0], 0, km);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_s_t, a_t, b_t, kHeads, 128u, 128u,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;
        }
        copy_l0c_to_ub(ub_s, l0c_s_t, kHeads, 128u, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
        set_intra_block(PIPE_FIX, 0, 3);
        wait_flags<PIPE_M, PIPE_MTE1, 2>();
        static_assert(l1_p.addr == L1Map::mla_p.offset);
        wait_intra_block(PIPE_MTE1, 0, 8);
        set_flags<PIPE_M, PIPE_MTE1, 2>();
        l0_s = 0;
        auto a_p = l0a_pv[0].as_mad_aligned(kHeads, 128u);
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
        copy_l1_to_l0a(a_p, l1_p[0], 0, 0);
        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        for (uint32_t nb = 0; nb < 4u; ++nb) {
            const uint32_t d0 = nb * 128u;
            auto b_v = l0b_pv[l0_s].as_mad_aligned(128u, 128u);
            auto o_t = l0c_o[nb].as_mad_aligned(kHeads, 128u);
            if (nb > 0u) asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l1_to_l0b(b_v, l1_kv_v[0], d0, 0);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(o_t, a_p, b_v, kHeads, 128u, 128u, asc_unit_flag_mode::ENABLE_UPDATE, true);
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            copy_l0c_to_gm(reinterpret_cast<__gm__ bfloat16_t *>(run.mla_part_o) +
                               static_cast<int64_t>(mb) * kHeads * kHeadDim + d0,
                           o_t, kHeads, 128u, kHeadDim);
            l0_s ^= 1u;
        }
        wait_flags<PIPE_M, PIPE_MTE1, 2>();
    }
    pipe_barrier(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_FIX, 13);
    asc_sync_inter_wait(PIPE_FIX, 13);
    if (run.bid < 16u) {
        set_intra_block(PIPE_FIX, 0, 13);
        set_intra_block(PIPE_FIX, 1, 13);
    }
}

__aicore__ __forceinline__ void Layer::mla_vector() {
    const uint32_t sub = asc_get_sub_block_id();
    if (sub == 0u)
        for (uint32_t mb = run.bid; mb < n_mla_blocks; mb += Shape::cores) {
            if (mb != run.bid) pipe_barrier(PIPE_ALL);
            __ubuf__ float *ub_s = reinterpret_cast<__ubuf__ float *>(Softmax::scores.offset);
            __ubuf__ bfloat16_t *ub_p = reinterpret_cast<__ubuf__ bfloat16_t *>(Softmax::probabilities.offset);
            __ubuf__ float *ub_ml_tmp = reinterpret_cast<__ubuf__ float *>(Softmax::stats.offset);
            wait_intra_block(PIPE_V, 0, 3);
            const uint32_t sm_sb = (mb / 2u) / 5u;
            const int32_t sm_valid_len = run.bs_valid[sm_sb] ? ((mb & 1u) ? 5 : (run.bs_first_prop[sm_sb] - 1)) : 1;
            asc_vf_call<vf_mla_softmax_8x128_nz>(ub_s, ub_p, ub_ml_tmp, sm_valid_len);
            set_intra_block(PIPE_V, 0, 6);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(run.mla_part_ml + static_cast<int64_t>(mb) * kHeads * 2, ub_ml_tmp, 64u);
            auto *dst = reinterpret_cast<__cbuf__ uint8_t *>(L1Map::mla_p.offset);
#pragma unroll
            for (int h = 0; h < 8; ++h) asc_copy_ub2l1(dst + h * 32, ub_p + h * 128, 8, 1, 0, 15);
            pipe_barrier(PIPE_MTE3);
            set_intra_block(PIPE_MTE3, 0, 8);
        }
    if (li > 0 && run.bid >= 30u && run.bid < kSinkhornEnd) {
        pipe_barrier(PIPE_ALL);
        const int32_t row = static_cast<int32_t>((run.bid - 30u) * 2u + sub);
        for (int32_t r = row; r < M; r += 4) {
            if (r > row) pipe_barrier(PIPE_ALL);
            run_sinkhorn_aiv(r, M, 20, run.scratch_fn_b, run.scratch_sq_b, run.prev_ffn_scale, run.prev_ffn_base,
                             run.coeff_a);
        }
    }
    if (run.bid < 16u) {
        wait_intra_block(PIPE_MTE2, sub, 13);
        const uint32_t wid = run.bid * 2u + sub;
        const int32_t h = static_cast<int32_t>(wid >> 2u);
        const int32_t g = static_cast<int32_t>(wid & 3u);
        const int32_t d0 = g * 128;
        __ubuf__ bfloat16_t *ub_o_in = reinterpret_cast<__ubuf__ bfloat16_t *>(Merge::output.offset);
        __ubuf__ float *ub_cs_in = reinterpret_cast<__ubuf__ float *>(Merge::trig.offset);
        __ubuf__ float *ub_ml_raw = reinterpret_cast<__ubuf__ float *>(Merge::stats.offset);
        __ubuf__ uint8_t *ub_q = reinterpret_cast<__ubuf__ uint8_t *>(Merge::quant.offset);
        __ubuf__ int16_t *ub_sfo = reinterpret_cast<__ubuf__ int16_t *>(Merge::scales.offset);
        asc_copy_gm2ub_align(ub_ml_raw, run.mla_part_ml, static_cast<uint32_t>(n_mla_blocks * 16u * sizeof(float)));
        asc_copy_gm2ub_align(ub_o_in,
                             reinterpret_cast<__gm__ bfloat16_t *>(run.mla_part_o) + static_cast<int64_t>(h) * 512 + d0,
                             static_cast<uint16_t>(n_mla_blocks), 256u, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 8192u, 256u);
        if (g == 3) {
            asc_copy_gm2ub_align(ub_cs_in, run.cos_sin_half, static_cast<uint32_t>(M) * 256u);
        }
        const float sink_v = attn_sink[h];
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
        asc_vf_call<vf_mla_merge_fp8>(ub_o_in, ub_ml_raw, h, sink_v, ub_cs_in, ub_q, ub_sfo, M, (g == 3) ? 1 : 0);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        const int32_t col0 = h * 512 + d0;
        asc_copy_ub2gm_align(run.mla_out_q + col0, ub_q, static_cast<uint16_t>(M), 128u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 4096u, 256u);
        asc_copy_ub2gm_align(run.mla_out_sf + static_cast<int64_t>(wid * 2) * Shape::bm, ub_sfo, Shape::bm * 4u);
    }
    asc_sync_inter_arrive(PIPE_MTE3, 7);
    asc_sync_inter_wait(PIPE_S, 7);
    if (sub == 0u) set_intra_block(PIPE_S, 0, 14);
}

} // namespace dsv41::draft
