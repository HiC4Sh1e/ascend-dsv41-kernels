#pragma once

#include "../device.hpp"

namespace dsv41::draft {

// Two adjacent TP ranks divide nine tiles. Expert parity selects which rank gets the fifth.
__aicore__ __forceinline__ uint32_t n0_for_rank(uint32_t lr) {
    const uint32_t pair = lr >> 1u;
    const uint32_t side = lr & 1u;
    const uint32_t left0 = 5u - (pair & 1u);
    return side ? (9u - left0) : left0;
}

__aicore__ __forceinline__ uint32_t ns_for_slot(uint32_t e, int32_t eid, uint32_t n0_r) {
    return (static_cast<uint32_t>(eid) & 1u) ? (9u - n0_r) : n0_r;
}

__aicore__ __forceinline__ void load_b(int32_t e, uint32_t bid, uint32_t side, uint32_t n0_r, int32_t routed_slots,
                                       int32_t shared_inter, const int32_t *rep_eids, __gm__ uint8_t *w2_q,
                                       __gm__ int16_t *w2_sf, __gm__ uint8_t *ws2_q, __gm__ int16_t *ws2_sf,
                                       asc_load_l2_cache_mode dense_l2, asc_load_l2_cache_mode routed_l2) {
    using namespace deep_gemm;
    const uint32_t es = static_cast<uint32_t>(e) & (RoutedL1::slots - 1u);
    const bool is_sh = (e == routed_slots);
    const uint32_t n_s =
        is_sh ? (static_cast<uint32_t>(shared_inter) / 64u) : ns_for_slot(static_cast<uint32_t>(e), rep_eids[e], n0_r);
    const uint32_t d_off = (!is_sh && side && n_s == 4u) ? 1u : 0u;
    const auto w2_l2 = is_sh ? dense_l2 : routed_l2;
    __cbuf__ uint8_t *dst_b = reinterpret_cast<__cbuf__ uint8_t *>(RoutedL1::b.offset + es * RoutedL1::b_stride);
    __cbuf__ uint8_t *dst_sf = reinterpret_cast<__cbuf__ uint8_t *>(RoutedL1::sb.offset + es * RoutedL1::sb_stride);
    if (!is_sh) {
        const uint64_t eid = static_cast<uint64_t>(rep_eids[e]);
        __gm__ uint8_t *src_b = w2_q + eid * 1638400ull + (static_cast<uint64_t>(bid) * 5ull + d_off) * 10240ull;
        res_nz_copy(dst_b, src_b, 1u, n_s * 10240u, n_s * 10240u, w2_l2);
        __gm__ uint8_t *src_sf =
            reinterpret_cast<__gm__ uint8_t *>(w2_sf) + eid * 51200ull + static_cast<uint64_t>(bid) * 1600ull;
        asc_copy_gm2l1_align(dst_sf, src_sf, 1u, 1600u, 0, 0, false, w2_l2, 0u, 0u);
    } else {
        __gm__ uint8_t *src_b = ws2_q + static_cast<uint64_t>(bid) * n_s * 10240ull;
        res_nz_copy(dst_b, src_b, 1u, n_s * 10240u, n_s * 10240u, w2_l2);
        __gm__ uint8_t *src_sf = reinterpret_cast<__gm__ uint8_t *>(ws2_sf) + static_cast<uint64_t>(bid) * n_s * 320ull;
        asc_copy_gm2l1_align(dst_sf, src_sf, 1u, n_s * 320u, 0, 0, false, w2_l2, 0u, 0u);
    }
}

__aicore__ __forceinline__ void load_a(int32_t e, int32_t M, uint32_t n0_r, int32_t routed_slots, int32_t shared_inter,
                                       const uint16_t *tp8_ts, __gm__ uint8_t *moe_mid_q, __gm__ int16_t *moe_mid_sf,
                                       uint64_t mid_q_routed_bytes, uint64_t mid_sf_routed_elems) {
    using namespace deep_gemm;
    const uint32_t es = static_cast<uint32_t>(e) & (RoutedL1::slots - 1u);
    const bool is_sh = (e == routed_slots);
    const uint32_t n_s =
        is_sh ? (static_cast<uint32_t>(shared_inter) / 64u) : static_cast<uint32_t>(tp8_ts[e + 1] - tp8_ts[e]);
    const uint32_t eff_k = n_s * 64u;
    const uint32_t a_off = RoutedL1::a.offset + es * RoutedL1::a_stride;
    const uint32_t sfa_off = RoutedL1::sa.offset + es * RoutedL1::sa_stride;
    if (!is_sh) {
        const uint32_t T_s = static_cast<uint32_t>(tp8_ts[e]);
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(eff_k, reinterpret_cast<uintptr_t>(moe_mid_q) +
                                                              static_cast<uint64_t>(M) * T_s * 64ull);
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm,
                                                reinterpret_cast<uintptr_t>(moe_mid_sf) +
                                                    static_cast<uint64_t>(T_s) * Shape::bm * sizeof(int16_t));
        copy_gm_to_l1(l1_ptr<float8_e4m3_t, Major::K>(Shape::bm, eff_k, a_off)[0], gm_a.index(0, 0),
                      static_cast<uint32_t>(M), eff_k);
        copy_gm_to_l1_mx(l1_ptr<int16_t>(Shape::bm, n_s, sfa_off)[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M),
                         n_s);
    } else {
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(eff_k, reinterpret_cast<uintptr_t>(moe_mid_q) + mid_q_routed_bytes);
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(moe_mid_sf) +
                                                               mid_sf_routed_elems * sizeof(int16_t));
        copy_gm_to_l1(l1_ptr<float8_e4m3_t, Major::K>(Shape::bm, eff_k, a_off)[0], gm_a.index(0, 0),
                      static_cast<uint32_t>(M), eff_k);
        copy_gm_to_l1_mx(l1_ptr<int16_t>(Shape::bm, n_s, sfa_off)[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M),
                         n_s);
    }
}

__aicore__ __forceinline__ void run_moe_w2_fp8_aic(uint32_t bid, int32_t my_rank, int32_t M, int32_t routed_slots,
                                                   int32_t has_shared, int32_t shared_inter, const int32_t *rep_eids,
                                                   __gm__ uint8_t *moe_mid_q, __gm__ int16_t *moe_mid_sf,
                                                   __gm__ uint8_t *w2_q, __gm__ int16_t *w2_sf, __gm__ uint8_t *ws2_q,
                                                   __gm__ int16_t *ws2_sf, uint64_t mid_q_routed_bytes,
                                                   uint64_t mid_sf_routed_elems, asc_load_l2_cache_mode dense_l2,
                                                   asc_load_l2_cache_mode routed_l2) {
    if (bid < 32u) {
        using namespace deep_gemm;
        const uint32_t lr = static_cast<uint32_t>(my_rank) & 7u;
        const uint32_t side = lr & 1u;
        const uint32_t n0_r = n0_for_rank(lr);
        const int32_t total_exps = routed_slots + has_shared;
        uint16_t tp8_ts[Shape::max_active + 1];
        tp8_ts[0] = 0u;
        for (int32_t te = 0; te < routed_slots; ++te) {
            tp8_ts[te + 1] =
                static_cast<uint16_t>(tp8_ts[te] + ns_for_slot(static_cast<uint32_t>(te), rep_eids[te], n0_r));
        }
        if (total_exps <= 0) return;
        constexpr uint32_t kL0S = 2u;
        constexpr l0c_ptr<float> l0c(Shape::bm, 80u);
        constexpr ub_ptr<float> ub_w2(Shape::bm, 80u, W2::tile.offset);
        set_flags<PIPE_MTE1, PIPE_MTE2, RoutedL1::slots, 0>();
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        const int32_t pre_b = (total_exps < RoutedL1::ahead) ? total_exps : RoutedL1::ahead;
        for (int32_t p = 0; p < pre_b; ++p) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(p));
            load_b(p, bid, side, n0_r, routed_slots, shared_inter, rep_eids, w2_q, w2_sf, ws2_q, ws2_sf, dense_l2,
                   routed_l2);
        }
        wait_intra_block(PIPE_MTE2, 0, 14);
        for (int32_t p = 0; p < pre_b; ++p) {
            load_a(p, M, n0_r, routed_slots, shared_inter, tp8_ts, moe_mid_q, moe_mid_sf, mid_q_routed_bytes,
                   mid_sf_routed_elems);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(p));
        }
        uint32_t l0_s = 0u;
        for (int32_t e = 0; e < total_exps; ++e) {
            if (e + RoutedL1::ahead < total_exps) {
                const int32_t ne = e + RoutedL1::ahead;
                const uint32_t nes = static_cast<uint32_t>(ne) & (RoutedL1::slots - 1u);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(nes));
                load_b(ne, bid, side, n0_r, routed_slots, shared_inter, rep_eids, w2_q, w2_sf, ws2_q, ws2_sf, dense_l2,
                       routed_l2);
                load_a(ne, M, n0_r, routed_slots, shared_inter, tp8_ts, moe_mid_q, moe_mid_sf, mid_q_routed_bytes,
                       mid_sf_routed_elems);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(nes));
            }
            const uint32_t es = static_cast<uint32_t>(e) & (RoutedL1::slots - 1u);
            const bool is_sh = (e == routed_slots);
            const uint32_t n_s =
                is_sh ? (static_cast<uint32_t>(shared_inter) / 64u) : static_cast<uint32_t>(tp8_ts[e + 1] - tp8_ts[e]);
            const uint32_t d_off = (!is_sh && side && n_s == 4u) ? 1u : 0u;
            const uint32_t sf_pitch_b = is_sh ? n_s : 5u;
            const uint32_t eff_k = n_s * 64u;
            const uint32_t a_off = RoutedL1::a.offset + es * RoutedL1::a_stride;
            const uint32_t b_off = RoutedL1::b.offset + es * RoutedL1::b_stride;
            const uint32_t sfa_off = RoutedL1::sa.offset + es * RoutedL1::sa_stride;
            const uint32_t sfb_off = RoutedL1::sb.offset + es * RoutedL1::sb_stride;
            const bool is_first = (e == 0);
            const bool is_last = (e + 1 == total_exps);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(es));
            for (uint32_t s_cd = 0; s_cd < 2u; ++s_cd) {
                const uint32_t n_mad = s_cd * 80u;
                auto l0c_tile = l0c[s_cd].as_mad_aligned(static_cast<uint32_t>(M), 80u);
                if (is_last) wait_intra_block(PIPE_FIX, s_cd, 4u);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                const l1_ptr<float8_e4m3_t, Major::K> l1a_t(Shape::bm, eff_k, a_off);
                const l1_ptr<float8_e4m3_t, Major::K> l1b_t(160u, eff_k, b_off);
                const l1_ptr<int16_t> l1_sfa_t(Shape::bm, n_s, sfa_off);
                const l1_ptr<int16_t> l1_sfb_t(160u, sf_pitch_b, sfb_off);
                auto a_t = l0a_ptr<float8_e4m3_t>(Shape::bm, eff_k, l0_s * (16384u))[0].as_mad_aligned(
                    static_cast<uint32_t>(M), eff_k);
                auto b_t = l0b_ptr<float8_e4m3_t>(80u, eff_k, l0_s * 32768u)[0].as_mad_aligned(80u, eff_k);
                copy_l1_to_l0a(a_t, l1a_t[0], 0, 0);
                copy_l1_to_l0b(b_t, l1b_t[0], n_mad, 0);
                copy_l1_to_l0a_mx(a_t, l1_sfa_t[0], 0, 0, eff_k);
                copy_l1_to_l0b_mx(b_t, l1_sfb_t[0], n_mad, static_cast<uint16_t>(d_off), eff_k);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), 80u, eff_k,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::DISABLE, is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                l0_s ^= 1u;
                if (is_last) {
                    copy_l0c_to_ub(ub_w2[0], l0c_tile, static_cast<uint32_t>(M), 80u,
                                   asc_dual_dst_mode::DUAL_DST_DISABLE, s_cd);
                    set_intra_block(PIPE_FIX, s_cd, 4u);
                }
            }
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(es));
        }
        wait_flags<PIPE_MTE1, PIPE_MTE2, RoutedL1::slots, 0>();
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_ALL);
    }
}

} // namespace dsv41::draft
