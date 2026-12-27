#pragma once

#include <cstdint>
#include <deep_gemm/ascend.hpp>
#include "res_nz.hpp"
#include "config/verify.hpp"

// Rotate A, B and their scale panels together. The slot count and byte
// strides must agree with the W2 live set in L1Layout.
static constexpr uint32_t kTp8Bs4Slots = L1Map::slots;
static constexpr uint32_t kTp8Bs4Mask = kTp8Bs4Slots - 1;
static constexpr uint32_t kTp8Bs4ASlotB = L1Map::w2_a.bytes / kTp8Bs4Slots;
static constexpr uint32_t kTp8Bs4SfASlotB = L1Map::w2_sfa.bytes / kTp8Bs4Slots;
static constexpr uint32_t kTp8Bs4B = L1Map::w2_b.offset;
static constexpr uint32_t kTp8Bs4SfA = L1Map::w2_sfa.offset;
static constexpr uint32_t kTp8Bs4SfB = L1Map::w2_sfb.offset;

__aicore__ __forceinline__ uint32_t tp8_bs4_n0_for_rank(uint32_t lr) {
    const uint32_t pair = lr >> 1u;
    const uint32_t side = lr & 1u;
    const uint32_t left0 = 5u - (pair & 1u);
    return side ? (9u - left0) : left0;
}

__aicore__ __forceinline__ void tp8_bs4_load_b_slot(int32_t s, uint32_t bid, uint32_t side, uint32_t n0,
                                                    const uint16_t *tp8_eids, __gm__ uint8_t *w2_q,
                                                    __gm__ int16_t *w2_sf, asc_load_l2_cache_mode routed_l2) {
    using namespace deep_gemm;
    const uint32_t es = static_cast<uint32_t>(s) & kTp8Bs4Mask;
    const uint64_t eid = static_cast<uint64_t>(tp8_eids[s]);
    const uint32_t n_s = (eid & 1ull) ? (9u - n0) : n0;
    const uint32_t d_off = (side && n_s == 4u) ? 1u : 0u;
    __gm__ uint8_t *src_b = w2_q + eid * 819200ull + (static_cast<uint64_t>(bid) * 5ull + d_off) * 5120ull;
    __cbuf__ uint8_t *dst_b = reinterpret_cast<__cbuf__ uint8_t *>(kTp8Bs4B + es * (L1Map::w2_b.bytes / kTp8Bs4Slots));
    res_nz_copy(dst_b, src_b, 1u, n_s * 5120u, n_s * 5120u, routed_l2);
    __gm__ uint8_t *src_sf =
        reinterpret_cast<__gm__ uint8_t *>(w2_sf) + eid * 51200ull + static_cast<uint64_t>(bid) * 1600ull;
    __cbuf__ uint8_t *dst_sf =
        reinterpret_cast<__cbuf__ uint8_t *>(kTp8Bs4SfB + es * (L1Map::w2_sfb.bytes / kTp8Bs4Slots));
    asc_copy_gm2l1_align(dst_sf, src_sf, 1u, 1600u, 0, 0, false, routed_l2, 0u, 0u);
}

__aicore__ __forceinline__ void tp8_bs4_load_a_slot(int32_t s, int32_t M, uint32_t T_s, uint32_t n_s,
                                                    __gm__ uint8_t *moe_mid_q, __gm__ int16_t *moe_mid_sf) {
    using namespace deep_gemm;
    const uint32_t es = static_cast<uint32_t>(s) & kTp8Bs4Mask;
    const uint32_t a_off = es * kTp8Bs4ASlotB;
    const uint32_t sfa_off = kTp8Bs4SfA + es * kTp8Bs4SfASlotB;
    const gm_ptr<float4_e2m1x2_t, Major::K> gm_a(n_s * 32u, reinterpret_cast<uintptr_t>(moe_mid_q) +
                                                                static_cast<uint64_t>(M) * T_s * 32ull);
    const gm_ptr<int16_t, Major::MN> gm_sfa(Cfg::bm, reinterpret_cast<uintptr_t>(moe_mid_sf) +
                                                         static_cast<uint64_t>(T_s) * Cfg::bm * 2ull);
    if (n_s == 5u) {
        copy_gm_to_l1(l1_ptr<float4_e2m1x2_t, Major::K>(Cfg::bm, 320u, a_off)[0], gm_a.index(0, 0),
                      static_cast<uint32_t>(M), 320u);
        copy_gm_to_l1_mx(l1_ptr<int16_t>(Cfg::bm, 5u, sfa_off)[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), 5u);
    } else {
        copy_gm_to_l1(l1_ptr<float4_e2m1x2_t, Major::K>(Cfg::bm, 256u, a_off)[0], gm_a.index(0, 0),
                      static_cast<uint32_t>(M), 256u);
        copy_gm_to_l1_mx(l1_ptr<int16_t>(Cfg::bm, 4u, sfa_off)[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), 4u);
    }
}

__aicore__ __forceinline__ void tp8_bs4_run_moe_w2_aic(uint32_t bid, int32_t M, int32_t U, uint32_t lr,
                                                       const uint16_t *tp8_eids, __gm__ uint8_t *moe_mid_q,
                                                       __gm__ int16_t *moe_mid_sf, __gm__ uint8_t *w2_q,
                                                       __gm__ int16_t *w2_sf, asc_load_l2_cache_mode routed_l2) {
    using namespace deep_gemm;
    if (bid >= 32u) {
        wait_intra_block(PIPE_MTE2, 0, 14);
        return;
    }
    if (U <= 0) {
        wait_intra_block(PIPE_MTE2, 0, 14);
        wait_intra_block(PIPE_FIX, 0, 4u);
        wait_intra_block(PIPE_FIX, 1, 4u);
        set_intra_block(PIPE_FIX, 0, 4u);
        set_intra_block(PIPE_FIX, 1, 4u);
        return;
    }
    const uint32_t side = lr & 1u;
    const uint32_t n0 = tp8_bs4_n0_for_rank(lr);
    uint32_t load_T = 0u;
    constexpr uint32_t kSlots = kTp8Bs4Slots;
    constexpr int32_t kAhead = 8;
    constexpr uint32_t kL0S = 2u;
    constexpr l0c_ptr<float> l0c_full(Cfg::bm, 160, 0);
    constexpr ub_ptr<float> ub_w2(Cfg::bm, 80, Scratch::W2::tile.offset);
    set_flags<PIPE_MTE1, PIPE_MTE2, kSlots, 0>();
    set_flags<PIPE_M, PIPE_MTE1, kL0S>();
    const int32_t pre_b = (U < kAhead) ? U : kAhead;
    for (int32_t s = 0; s < pre_b; ++s) {
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s & kTp8Bs4Mask));
        tp8_bs4_load_b_slot(s, bid, side, n0, tp8_eids, w2_q, w2_sf, routed_l2);
    }
    wait_intra_block(PIPE_MTE2, 0, 14);
    for (int32_t s = 0; s < pre_b; ++s) {
        const uint32_t ns_a = (tp8_eids[s] & 1u) ? (9u - n0) : n0;
        tp8_bs4_load_a_slot(s, M, load_T, ns_a, moe_mid_q, moe_mid_sf);
        load_T += ns_a;
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s & kTp8Bs4Mask));
    }
    uint32_t l0_s = 0u;
    for (int32_t s = 0; s < U; ++s) {
        if (s + pre_b < U) {
            const int32_t ns = s + pre_b;
            const uint32_t nes = static_cast<uint32_t>(ns) & kTp8Bs4Mask;
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(nes));
            tp8_bs4_load_b_slot(ns, bid, side, n0, tp8_eids, w2_q, w2_sf, routed_l2);
            const uint32_t ns_na = (tp8_eids[ns] & 1u) ? (9u - n0) : n0;
            tp8_bs4_load_a_slot(ns, M, load_T, ns_na, moe_mid_q, moe_mid_sf);
            load_T += ns_na;
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(nes));
        }
        const uint32_t es = static_cast<uint32_t>(s) & kTp8Bs4Mask;
        const uint32_t n_s = (tp8_eids[s] & 1u) ? (9u - n0) : n0;
        const uint32_t d_off = (side && n_s == 4u) ? 1u : 0u;
        const uint32_t a_off = es * kTp8Bs4ASlotB;
        const uint32_t sfa_off = kTp8Bs4SfA + es * kTp8Bs4SfASlotB;
        const uint32_t b_off = kTp8Bs4B + es * (L1Map::w2_b.bytes / kTp8Bs4Slots);
        const uint32_t sfb_off = kTp8Bs4SfB + es * (L1Map::w2_sfb.bytes / kTp8Bs4Slots);
        const bool is_first = (s == 0);
        const bool is_last = (s + 1 == U);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(es));
        auto l0c_tile = l0c_full.as_mad_aligned(static_cast<uint32_t>(M), 160u);
        if (is_last) {
            wait_intra_block(PIPE_FIX, 0, 4u);
            wait_intra_block(PIPE_FIX, 1, 4u);
        }
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
        if (n_s == 5u) {
            const l1_ptr<float4_e2m1x2_t, Major::K> l1a_t(Cfg::bm, 320u, a_off);
            const l1_ptr<float4_e2m1x2_t, Major::K> l1b_t(160u, 320u, b_off);
            const l1_ptr<int16_t> l1_sfa_t(Cfg::bm, 5u, sfa_off);
            const l1_ptr<int16_t> l1_sfb_t(160u, 5u, sfb_off);
            auto a_t = l0a_ptr<float4_e2m1x2_t>(Cfg::bm, 320u, l0_s * kTp8Bs4ASlotB)[0].as_mad_aligned(
                static_cast<uint32_t>(M), 320u);
            auto b_t = l0b_ptr<float4_e2m1x2_t>(160u, 320u, l0_s * 32768u)[0].as_mad_aligned(160u, 320u);
            copy_l1_to_l0a(a_t, l1a_t[0], 0, 0);
            copy_l1_to_l0b(b_t, l1b_t[0], 0, 0);
            copy_l1_to_l0a_mx(a_t, l1_sfa_t[0], 0, 0u, 320u);
            copy_l1_to_l0b_mx(b_t, l1_sfb_t[0], 0, 0u, 320u);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), 160u, 320u,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::DISABLE, is_first);
        } else {
            const l1_ptr<float4_e2m1x2_t, Major::K> l1a_t(Cfg::bm, 256u, a_off);
            const l1_ptr<float4_e2m1x2_t, Major::K> l1b_t(160u, 256u, b_off);
            const l1_ptr<int16_t> l1_sfa_t(Cfg::bm, 4u, sfa_off);
            const l1_ptr<int16_t> l1_sfb_t(160u, 5u, sfb_off);
            auto a_t = l0a_ptr<float4_e2m1x2_t>(Cfg::bm, 256u, l0_s * kTp8Bs4ASlotB)[0].as_mad_aligned(
                static_cast<uint32_t>(M), 256u);
            auto b_t = l0b_ptr<float4_e2m1x2_t>(160u, 256u, l0_s * 32768u)[0].as_mad_aligned(160u, 256u);
            copy_l1_to_l0a(a_t, l1a_t[0], 0, 0);
            copy_l1_to_l0b(b_t, l1b_t[0], 0, 0);
            copy_l1_to_l0a_mx(a_t, l1_sfa_t[0], 0, 0u, 256u);
            copy_l1_to_l0b_mx(b_t, l1_sfb_t[0], 0, static_cast<uint16_t>(d_off), 256u);
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
            mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), 160u, 256u,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::DISABLE, is_first);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
        l0_s ^= 1u;
        if (is_last) {
            copy_l0c_to_ub(ub_w2[0], l0c_tile, static_cast<uint32_t>(M), 160u, asc_dual_dst_mode::DUAL_DST_SPLIT_N, 0);
            set_intra_block(PIPE_FIX, 0, 4u);
            set_intra_block(PIPE_FIX, 1, 4u);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(es));
    }
    wait_flags<PIPE_MTE1, PIPE_MTE2, kSlots, 0>();
    wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID7);
    asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID7);
}
