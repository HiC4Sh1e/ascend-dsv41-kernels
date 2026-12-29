#pragma once
#include <cstdint>
#include <deep_gemm/ascend.hpp>
#include "res_nz.hpp"

// ============================================================================
// TP8-MoE (320 / 256 Dynamic Rotation) W2 AIC Helper with L0C FP32 Cross-Expert Accumulation!
//
// Per-rank dynamic rotation (zero arithmetic padding, exact K64 NZ alignment):
//   pair = lr >> 1, side = lr & 1
//   n0 = side ? (4 + (pair & 1)) : (5 - (pair & 1))
//   For active slot s in [0, U):
//     n_s = (s & 1) ? (9 - n0) : n0        // alternates 5 (K=320) and 4 (K=256)
//     d_off = (side && n_s == 4) ? 1 : 0   // right rank skips middle tile 0 when short
//     T_s = 9 * (s >> 1) + ((s & 1) ? n0 : 0)
//
// Accumulates ALL U active experts directly inside persistent L0C[0..1] FP32 accumulators,
// emitting ONLY ONE FIX -> UB transfer per MN=80 half (instead of U transfers)!
// ============================================================================

static constexpr uint64_t kTp8RouteMail = 41ull * 65536ull; // 36 x 128 B = 4,608 B per-block route mailbox

__aicore__ __forceinline__ uint32_t tp8_n0_for_rank(uint32_t lr) {
    const uint32_t pair = lr >> 1u;
    const uint32_t side = lr & 1u;
    const uint32_t left0 = 5u - (pair & 1u);
    return side ? (9u - left0) : left0;
}

// A, B, A scales and B scales occupy disjoint rings below the shared W2 panels.
static constexpr uint32_t kTp8Slots = 8u;
static constexpr uint32_t kTp8Mask = kTp8Slots - 1u;
static constexpr uint32_t kTp8B = 0u;
static constexpr uint32_t kTp8SfB = kTp8B + 32768u * kTp8Slots;
static constexpr uint32_t kTp8SfA = kTp8SfB;
static constexpr uint32_t kTp8AllA = kTp8SfB + 2048u * kTp8Slots;
static constexpr uint32_t kTp8AllSfA = kTp8AllA + 88u * 1024u;
static_assert(kTp8AllSfA + 8u * 1024u <= 448u * 1024u);

__aicore__ __forceinline__ void tp8_load_b_slot(
    int32_t s, uint32_t bid, uint32_t side, uint32_t n0,
    const uint16_t* tp8_eids, __gm__ uint8_t* w2_q, __gm__ int16_t* w2_sf,
    asc_load_l2_cache_mode routed_l2) {
    using namespace deep_gemm;
    const uint32_t es = static_cast<uint32_t>(s) & kTp8Mask;
    const uint32_t n_s = (s & 1) ? (9u - n0) : n0;
    const uint32_t d_off = (side && n_s == 4u) ? 1u : 0u;
    const uint64_t eid = static_cast<uint64_t>(tp8_eids[s]);
    // w2_q layout: [384, 32, 5, 160, 32] uint8 -> 819,200 B/expert, 25,600 B/bid, 5,120 B/tile
    __gm__ uint8_t* src_b = w2_q + eid * 819200ull + (static_cast<uint64_t>(bid) * 5ull + d_off) * 5120ull;
    __cbuf__ uint8_t* dst_b = reinterpret_cast<__cbuf__ uint8_t*>(kTp8B + es * 32768u);
    res_nz_copy(dst_b, src_b, 1u, n_s * 5120u, n_s * 5120u, routed_l2);
    // w2_sf layout [384, 32, 10, 5, 16], int16.
    __gm__ uint8_t* src_sf = reinterpret_cast<__gm__ uint8_t*>(w2_sf) + eid * 51200ull + static_cast<uint64_t>(bid) * 1600ull;
    __cbuf__ uint8_t* dst_sf = reinterpret_cast<__cbuf__ uint8_t*>(kTp8SfB + es * 2048u);
    asc_copy_gm2l1_align(dst_sf, src_sf, 1u, 1600u, 0, 0, false, routed_l2, 0u, 0u);
}

__aicore__ __forceinline__ void tp8_load_a_slot(
    int32_t s, int32_t M, uint32_t n0,
    __gm__ uint8_t* moe_mid_q, __gm__ int16_t* moe_mid_sf) {
    using namespace deep_gemm;
    constexpr uint32_t kAOffBase   = 0u;
    const uint32_t es = static_cast<uint32_t>(s) & kTp8Mask;
    const uint32_t n_s = (s & 1) ? (9u - n0) : n0;
    const uint32_t T_s = 9u * (static_cast<uint32_t>(s) >> 1u) + ((s & 1) ? n0 : 0u);
    const uint32_t a_off = kAOffBase + es * 4096u;
    const uint32_t sfa_off = kTp8SfA + es * 512u;
    const gm_ptr<float4_e2m1x2_t, Major::K> gm_a(n_s * 32u, reinterpret_cast<uintptr_t>(moe_mid_q) + static_cast<uint64_t>(M) * T_s * 32ull);
    const gm_ptr<int16_t, Major::MN> gm_sfa(16u, reinterpret_cast<uintptr_t>(moe_mid_sf) + static_cast<uint64_t>(T_s) * 32ull);
    if (n_s == 5u) {
        copy_gm_to_l1(l1_ptr<float4_e2m1x2_t, Major::K>(16u, 320u, a_off)[0], gm_a.index(0, 0), static_cast<uint32_t>(M), 320u);
        copy_gm_to_l1_mx(l1_ptr<int16_t>(16u, 5u, sfa_off)[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), 5u);
    } else {
        copy_gm_to_l1(l1_ptr<float4_e2m1x2_t, Major::K>(16u, 256u, a_off)[0], gm_a.index(0, 0), static_cast<uint32_t>(M), 256u);
        copy_gm_to_l1_mx(l1_ptr<int16_t>(16u, 4u, sfa_off)[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), 4u);
    }
}

__aicore__ __forceinline__ void tp8_receive_w2_ids(
    uint64_t local_base, uint32_t bid, int32_t tp8_U, uint16_t* tp8_eids) {
    using namespace deep_gemm;
    // The producer publishes all ceil(U/7) words before signaling flag 3.
    wait_intra_block(PIPE_S, 0, 3);
    auto* mb64 = reinterpret_cast<__gm__ uint64_t*>(local_base + kTp8RouteMail + static_cast<uint64_t>(bid) * 128ull);
    int32_t idx = 0;
    for (int32_t wi = 1; idx < tp8_U; ++wi) {
        const uint64_t wv = asc_load_dev(mb64 + wi);
        for (int32_t k = 0; k < 7 && idx < tp8_U; ++k, ++idx)
            tp8_eids[idx] = static_cast<uint16_t>((wv >> (static_cast<uint32_t>(k) * 9u)) & 0x1FFu);
    }
}


__aicore__ __forceinline__ void tp8_run_moe_w2_aic(
    uint32_t bid, int32_t M, int32_t U, uint32_t lr,
    const uint16_t* tp8_eids,
    __gm__ uint8_t* moe_mid_q, __gm__ int16_t* moe_mid_sf,
    __gm__ uint8_t* w2_q, __gm__ int16_t* w2_sf,
    asc_load_l2_cache_mode routed_l2,
    bool preload_w8_sh2, uint64_t local_base, int32_t shared_inter
    ) {
    using namespace deep_gemm;
    if (bid >= 32u) {
        // Sub 0 publishes flag 14 on all 36 blocks, including idle W2 AICs 32..35!
        wait_intra_block(PIPE_MTE2, 0, 14);
        const uint32_t T_tot_idle = 9u * (static_cast<uint32_t>(U) >> 1u) + ((U & 1) ? tp8_n0_for_rank(lr) : 0u);
        if (T_tot_idle > static_cast<uint32_t>(W26_W13_W2_TWO_RELEASE) * 32u) {
            wait_intra_block(PIPE_MTE2, 0, 11);
        }
        return;
    }

    const uint32_t side = lr & 1u;
    const uint32_t n0 = tp8_n0_for_rank(lr);

    constexpr uint32_t kSlots = kTp8Slots;
    constexpr uint32_t kAOffBase = 0u;
    constexpr int32_t kAhead = TP8_W2_AHEAD;
    // The loop issues s+ahead before releasing s. Never wrap into a live slot.
    static_assert(kAhead >= 1 && kAhead < static_cast<int32_t>(kSlots));
    constexpr uint32_t kL0S = 2u;

    constexpr l0c_ptr<float> l0c(16, 80); // l0c[0] and l0c[1], 5 KiB each
    constexpr l0c_ptr<float> l0c_full(16, 160, 0); // single 10 KiB accumulator, split via DUAL_DST_SPLIT_N!
    constexpr ub_ptr<float> ub_w2(16, 80, 0);

    // One MTE1 -> MTE2 credit per slot.
    set_flags<PIPE_MTE1, PIPE_MTE2, kSlots, 0>();
    set_flags<PIPE_M, PIPE_MTE1, kL0S>();

    // Issue B before flag 14, defer A until the W13 join.
    const int32_t pre_b = (U < kAhead) ? U : kAhead;
    for (int32_t s = 0; s < pre_b; ++s) {
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s & kTp8Mask));
        tp8_load_b_slot(s, bid, side, n0, tp8_eids, w2_q, w2_sf, routed_l2);
        if (s < 2) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));
            const uint32_t n_s_pre = (s & 1) ? (9u - n0) : n0;
            const uint32_t d_off_pre = (side && n_s_pre == 4u) ? 1u : 0u;
            constexpr uint32_t kPreSfPitch = 5u;
            const uint32_t b_off_pre = kTp8B + static_cast<uint32_t>(s) * 32768u;
            const uint32_t sfb_off_pre = kTp8SfB + static_cast<uint32_t>(s) * 2048u;
            if (n_s_pre == 5u) {
                const l1_ptr<float4_e2m1x2_t, Major::K> l1b_t(160u, 320u, b_off_pre);
                const l1_ptr<int16_t> l1_sfb_t(160u, 5u, sfb_off_pre);
                auto b_t = l0b_ptr<float4_e2m1x2_t>(160u, 320u, static_cast<uint32_t>(s) * 32768u)[0].as_mad_aligned(160u, 320u);
                copy_l1_to_l0b(b_t, l1b_t[0], 0, 0);
                copy_l1_to_l0b_mx(b_t, l1_sfb_t[0], 0, 0, 320u);
            } else {
                const l1_ptr<float4_e2m1x2_t, Major::K> l1b_t(160u, 256u, b_off_pre);
                const l1_ptr<int16_t> l1_sfb_t(160u, kPreSfPitch, sfb_off_pre);
                auto b_t = l0b_ptr<float4_e2m1x2_t>(160u, 256u, static_cast<uint32_t>(s) * 32768u)[0].as_mad_aligned(160u, 256u);
                copy_l1_to_l0b(b_t, l1b_t[0], 0, 0);
                copy_l1_to_l0b_mx(b_t, l1_sfb_t[0], 0, static_cast<uint16_t>(d_off_pre), 256u);
            }
        }
    }

    wait_intra_block(PIPE_MTE2, 0, 14); // All W13 routed + shared intermediates committed!

    const uint32_t T_tot = 9u * (static_cast<uint32_t>(U) >> 1u) + ((U & 1) ? n0 : 0u);
    static_assert(W26_W13_W2_TWO_RELEASE >= 1 && W26_W13_W2_TWO_RELEASE <= 4);
    constexpr uint32_t kW26RelTiles   = static_cast<uint32_t>(W26_W13_W2_TWO_RELEASE) * 32u;
    constexpr uint32_t kW26RelP1Pairs = kW26RelTiles / 9u;
    constexpr uint32_t kW26RelP1Tiles = kW26RelP1Pairs * 9u;
    constexpr int32_t  kW26RelP1Exp   = static_cast<int32_t>(kW26RelP1Pairs * 2u);
    const bool w26_two_rel = (T_tot > kW26RelTiles);
    const uint32_t T_p1 = w26_two_rel ? kW26RelP1Tiles : T_tot;
    if (T_p1 > 0u) {
        const uint32_t tile_bytes = static_cast<uint32_t>(M) * 32u;
        asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(kTp8AllA), moe_mid_q,
                             T_p1, tile_bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, tile_bytes, 512u);
        asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(kTp8AllSfA),
                             reinterpret_cast<__gm__ uint8_t*>(moe_mid_sf),
                             1u, T_p1 * 32u, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0u, 0u);
    }
    for (int32_t s = 0; s < pre_b; ++s) {
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s & kTp8Mask));
    }

    uint32_t l0_s = 0;
    for (int32_t s = 0; s < U; ++s) {
        // Keep two ring positions free while the current slot feeds Cube.
        if (s + pre_b < U) {
            const int32_t ns = s + pre_b;
            const uint32_t nes = static_cast<uint32_t>(ns) & kTp8Mask;
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(nes));
            if (w26_two_rel && ns == kW26RelP1Exp) {
                wait_intra_block(PIPE_MTE2, 0, 11);
                const uint32_t T_p2 = T_tot - kW26RelP1Tiles;
                const uint32_t tile_bytes = static_cast<uint32_t>(M) * 32u;
                asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(kTp8AllA + kW26RelP1Tiles * 512u),
                                     moe_mid_q + static_cast<uint64_t>(kW26RelP1Tiles) * tile_bytes,
                                     T_p2, tile_bytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, tile_bytes, 512u);
                asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(kTp8AllSfA + kW26RelP1Tiles * 32u),
                                     reinterpret_cast<__gm__ uint8_t*>(moe_mid_sf) + static_cast<uint64_t>(kW26RelP1Tiles) * 32ull,
                                     1u, T_p2 * 32u, 0, 0, false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0u, 0u);
            }
            tp8_load_b_slot(ns, bid, side, n0, tp8_eids, w2_q, w2_sf, routed_l2);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(nes));
        }

        const uint32_t es = static_cast<uint32_t>(s) & kTp8Mask;
        const uint32_t n_s = (s & 1) ? (9u - n0) : n0;
        const uint32_t d_off = (side && n_s == 4u) ? 1u : 0u;
    constexpr uint32_t kSfPitch256 = 5u;
        const uint32_t T_s     = 9u * (static_cast<uint32_t>(s) >> 1u) + ((s & 1) ? n0 : 0u);
        const uint32_t a_off   = kTp8AllA + T_s * 512u;
        const uint32_t sfa_off = kTp8AllSfA;
        const uint32_t sfa_k   = T_tot;
        const uint16_t sfa_y   = static_cast<uint16_t>(T_s);
        const uint32_t b_off   = kTp8B   + es * 32768u;
        const uint32_t sfb_off = kTp8SfB + es * 2048u;
        const bool is_first = (s == 0);
        const bool is_last  = (s + 1 == U);

        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(es));

        // Single MN=160 MAD per expert (HALVES W2 MAD count: 64 -> 32 at U=32! 2x 25 KiB L0B <= 64 KiB!)
        {
            auto l0c_tile = l0c_full.as_mad_aligned(static_cast<uint32_t>(M), 160u);
            if (is_last) {
                wait_intra_block(PIPE_FIX, 0, 4u);
                wait_intra_block(PIPE_FIX, 1, 4u);
            }
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            if (n_s == 5u) {
                const l1_ptr<float4_e2m1x2_t, Major::K> l1a_t(16u, 320u, a_off);
                const l1_ptr<float4_e2m1x2_t, Major::K> l1b_t(160u, 320u, b_off);
                const l1_ptr<int16_t> l1_sfa_t(16u, sfa_k, sfa_off);
                const l1_ptr<int16_t> l1_sfb_t(160u, 5u, sfb_off);
                auto a_t = l0a_ptr<float4_e2m1x2_t>(16u, 320u, l0_s * 4096u)[0].as_mad_aligned(static_cast<uint32_t>(M), 320u);
                auto b_t = l0b_ptr<float4_e2m1x2_t>(160u, 320u, l0_s * 32768u)[0].as_mad_aligned(160u, 320u);
                copy_l1_to_l0a(a_t, l1a_t[0], 0, 0);
                if (s >= 2) copy_l1_to_l0b(b_t, l1b_t[0], 0, 0);
                copy_l1_to_l0a_mx(a_t, l1_sfa_t[0], 0, sfa_y, 320u);
                if (s >= 2) copy_l1_to_l0b_mx(b_t, l1_sfb_t[0], 0, 0, 320u);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), 160u, 320u,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::DISABLE, is_first);
            } else {
                const l1_ptr<float4_e2m1x2_t, Major::K> l1a_t(16u, 256u, a_off);
                const l1_ptr<float4_e2m1x2_t, Major::K> l1b_t(160u, 256u, b_off);
                const l1_ptr<int16_t> l1_sfa_t(16u, sfa_k, sfa_off);
                const l1_ptr<int16_t> l1_sfb_t(160u, kSfPitch256, sfb_off);
                auto a_t = l0a_ptr<float4_e2m1x2_t>(16u, 256u, l0_s * 4096u)[0].as_mad_aligned(static_cast<uint32_t>(M), 256u);
                auto b_t = l0b_ptr<float4_e2m1x2_t>(160u, 256u, l0_s * 32768u)[0].as_mad_aligned(160u, 256u);
                copy_l1_to_l0a(a_t, l1a_t[0], 0, 0);
                if (s >= 2) copy_l1_to_l0b(b_t, l1b_t[0], 0, 0);
                copy_l1_to_l0a_mx(a_t, l1_sfa_t[0], 0, sfa_y, 256u);
                if (s >= 2) copy_l1_to_l0b_mx(b_t, l1_sfb_t[0], 0, static_cast<uint16_t>(d_off), 256u);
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
        }
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(es));
    }

    if (preload_w8_sh2) {
        w7_preload_shared_ws2_a_aic(bid, M, local_base, shared_inter);
    }
    wait_flags<PIPE_MTE1, PIPE_MTE2, kSlots, 0>();
    wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID7);
    asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID7);
}
