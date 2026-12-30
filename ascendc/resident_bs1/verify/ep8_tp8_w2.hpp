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
static constexpr uint32_t kTp8AllSfA = kTp8AllA + ((kResM > 6) ? 112u : 88u) * 1024u;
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
    constexpr int32_t kW2ListWordStart = (kResM > 6) ? 2 : 1;
    for (int32_t wi = kW2ListWordStart; idx < tp8_U; ++wi) {
        const uint64_t wv = asc_load_dev(mb64 + wi);
        for (int32_t k = 0; k < 7 && idx < tp8_U; ++k, ++idx)
            tp8_eids[idx] = static_cast<uint16_t>((wv >> (static_cast<uint32_t>(k) * 9u)) & 0x1FFu);
    }
}


#ifdef DSV41_W4A8_DIGITS
// Per-slot NZ layout [pair, K/64, 16, 32]. A and its scales follow the B ring.
constexpr unsigned kDigitRingSf = kTp8AllA + kTp8Slots * 7680;
static_assert(kDigitRingSf + kTp8Slots * 512 <= 448 * 1024);
__aicore__ __forceinline__ void tp8_digit_slot(unsigned s, unsigned n0,
        __gm__ uint8_t* q, __gm__ int16_t* sf) {
    const unsigned n = (s & 1) ? 9 - n0 : n0;
    const unsigned t = 9*(s/2) + ((s & 1) ? n0 : 0);
    const unsigned slot = s & kTp8Mask;
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(kTp8AllA + slot*7680),
        q + t*512, 3, n*512, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        kDigitTiles*512, n*512);
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(kDigitRingSf + slot*512),
        reinterpret_cast<__gm__ uint8_t*>(sf + t*16), 3, n*32, 0, 0, false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, kDigitTiles*32, n*32);
}
#endif

#ifdef DSV41_W4A8_DIGITS
__aicore__ __attribute__((noinline))
#else
__aicore__ __forceinline__
#endif
void tp8_run_moe_w2_aic(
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
#ifdef DSV41_W4A8_DIGITS
    for (int s = 0; s < pre_b; ++s)
        tp8_digit_slot(s, n0, moe_mid_q, moe_mid_sf);
#else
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
#endif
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
#ifndef DSV41_W4A8_DIGITS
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
#endif
            }
#ifdef DSV41_W4A8_DIGITS
            tp8_digit_slot(ns, n0, moe_mid_q, moe_mid_sf);
#endif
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
#ifdef DSV41_W4A8_DIGITS
            constexpr unsigned rows = 2*kResM;
            auto l0c_tile = l0c_full.as_mad_aligned(rows, 160u);
            if (is_last) {
                wait_intra_block(PIPE_FIX, 0, 4u);
                wait_intra_block(PIPE_FIX, 1, 4u);
            }
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            const unsigned k = n_s*64;
            auto b = l0b_ptr<float4_e2m1x2_t>(160, k, l0_s*32768)[0].as_mad_aligned(160, k);
            if (s >= 2) {
                copy_l1_to_l0b(b, l1_ptr<float4_e2m1x2_t, Major::K>(160, k, b_off)[0], 0, 0);
                copy_l1_to_l0b_mx(b, l1_ptr<int16_t>(160, 5, sfb_off)[0], 0, d_off, k);
            }
            const l1_ptr<float4_e2m1x2_t, Major::K> data(16, k, kTp8AllA + es*7680);
            const l1_ptr<int16_t> scale(16, 3*n_s, kDigitRingSf + es*512);
            #pragma unroll
            for (unsigned p = 0; p < 3; ++p) {
                auto a = l0a_ptr<float4_e2m1x2_t>(16, k, (l0_s + 2*p)*4096)[0].as_mad_aligned(rows, k);
                copy_l1_to_l0a(a, data[p], 0, 0);
                copy_l1_to_l0a_mx(a, scale[0], 0, p*n_s, k);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                mad(l0c_tile, a, b, rows, 160u, k,
                    is_last && p == 2 ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::DISABLE,
                    is_first && p == 0);
            }
#else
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
#endif
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
            l0_s ^= 1u;

            if (is_last) {
#ifdef DSV41_W4A8_DIGITS
                copy_l0c_to_ub(ub_w2[0], l0c_tile, rows, 160u, asc_dual_dst_mode::DUAL_DST_SPLIT_N, 0);
#else
                copy_l0c_to_ub(ub_w2[0], l0c_tile, static_cast<uint32_t>(M), 160u, asc_dual_dst_mode::DUAL_DST_SPLIT_N, 0);
#endif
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

#if defined(DSV41_ROUTED_W4A8) && !defined(DSV41_W4A8_DIGITS)
// M=6 (U<=36, 162 tiles): data fits in 1-slot kW7SlotMoeMid8 (62,208 B), scales at kW7SlotXFp8+40960 (5,184 B).
// M=8 (U<=48, 216 tiles): kW7SlotMoeMid8 is 2-slot (128 KiB): data 110,592 B + scales 6,912 B at +114,688 B.
constexpr uint32_t kTp8MaxMidTiles = 9u * (static_cast<uint32_t>(kResM) * 3u);
constexpr uint64_t kTp8MidSf8 = (kResM > 6) ? (kW7SlotMoeMid8 + 114688ull) : (kW7SlotXFp8 + 40960ull);
static_assert(static_cast<uint64_t>(kTp8MaxMidTiles) * static_cast<uint64_t>(kResM) * 64ull <= ((kResM > 6) ? 114688ull : 65536ull));
static_assert(kTp8MidSf8 + static_cast<uint64_t>(kTp8MaxMidTiles) * 32ull <= ((kResM > 6) ? (kW7SlotMoeMid8 + 131072ull) : kW7SlotMoeMid8));

// One vector holds eight NZ rows of 64 nibbles. Group their low/high
// 32-channel halves first, then expand each half into one FP8 NZ vector.
template<int HalfN>
__simd_vf__ __forceinline__ void vf_tp8_unpack(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, int pairs) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    auto bytes = asc_create_mask_b8(PAT_ALL);
    vector_int32_t lane, low, row, high, index, bits;
    asc_arange(lane, 0);
    asc_duplicate_scalar(bits, 3, mask);
    asc_and(low, lane, bits, mask);
    asc_duplicate_scalar(bits, 28, mask);
    asc_and(row, lane, bits, mask);
    asc_shiftleft_scalar(row, row, 1, mask);
    asc_shiftright_scalar(high, lane, 5, mask);
    asc_shiftleft_scalar(high, high, 2, mask);
    asc_or(index, low, row, mask);
    asc_or(index, index, high, mask);
    // Low 16 bytes map all signed E2M1 codes to exact E4M3 encodings.
    vector_uint32_t lut, word;
    vector_uint8_t nibble;
    asc_duplicate_scalar(nibble, static_cast<uint8_t>(15), bytes);
    asc_duplicate_scalar(lut, 0xccc8c4c0u, mask);
    asc_duplicate_scalar(word, 0xbcb8b080u, mask);
    asc_select(lut, word, lut, asc_create_mask_b32(PAT_VL3));
    asc_duplicate_scalar(word, 0x4c484440u, mask);
    asc_select(lut, word, lut, asc_create_mask_b32(PAT_VL2));
    asc_duplicate_scalar(word, 0x3c383000u, mask);
    asc_select(lut, word, lut, asc_create_mask_b32(PAT_VL1));
    auto table = reinterpret_cast<vector_uint8_t&>(lut);
    #pragma unroll 1
    for (int pair = 0; pair < pairs; ++pair)
    #pragma unroll 2
    for (int row8 = 0; row8 < HalfN / 8; ++row8) {
        int i = pair * (HalfN / 8) + row8;
        vector_uint32_t packed, ordered;
        asc_loadalign(packed, reinterpret_cast<__ubuf__ uint32_t*>(src) + i * 64);
        asc_gather(ordered, packed, reinterpret_cast<vector_uint32_t&>(index));
        auto v = reinterpret_cast<vector_uint8_t&>(ordered);
        vector_uint8_t lo, hi, a, b, il, ih;
        asc_and(il, v, nibble, bytes);
        ih = asc_shiftright_scalar(v, static_cast<uint8_t>(4), bytes);
        asc_gather(lo, table, il);
        asc_gather(hi, table, ih);
        asc_intlv(a, b, lo, hi);
        auto out = reinterpret_cast<__ubuf__ uint8_t*>(dst) + i * 256 + pair * HalfN * 32;
        asc_storealign(out, a, bytes);
        asc_storealign(out + HalfN * 32, b, bytes);
    }
}


// Independent MTE2/V and V/MTE3 credits for two UB banks. Each subblock owns half
// of N. The strided UB-to-L1 DMA publishes all K32 slices in one command.
__aicore__ __forceinline__ void tp8_begin_stream() {
    for (int slot = 0; slot < 2; ++slot) {
        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot + 4));
    }
}
__aicore__ __forceinline__ void tp8_end_stream() {
    for (int slot = 0; slot < 2; ++slot) {
        asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
        asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot + 4));
    }
}
template<int N>
__aicore__ __forceinline__ void tp8_panel(__gm__ uint8_t* src, unsigned sub, unsigned pairs,
                                asc_load_l2_cache_mode hint, unsigned slot) {
    using namespace deep_gemm;
    auto in = reinterpret_cast<__ubuf__ uint8_t*>(81920u + slot * 16384u);
    auto out = reinterpret_cast<__ubuf__ uint8_t*>(114688u + slot * 32768u);
    auto dst = reinterpret_cast<__cbuf__ uint8_t*>(81920u + slot * 65536u + sub * N * 16);
    auto load = static_cast<event_t>(slot);
    auto copy = static_cast<event_t>(slot + 4);
    asc_sync_wait(PIPE_V, PIPE_MTE2, load);
    asc_copy_gm2ub_align(in, src + sub * N * 16, pairs, N * 16, 0, 0, false, hint, N * 32, N * 16);
    asc_sync_notify(PIPE_MTE2, PIPE_V, load);
    asc_sync_wait(PIPE_MTE2, PIPE_V, load);
    asc_sync_wait(PIPE_MTE3, PIPE_V, copy);
    asc_vf_call<vf_tp8_unpack<N / 2>>(in, out, static_cast<int>(pairs));
    asc_sync_notify(PIPE_V, PIPE_MTE2, load);
    asc_sync_notify(PIPE_V, PIPE_MTE3, copy);
    asc_sync_wait(PIPE_V, PIPE_MTE3, copy);
    wait_intra_block(PIPE_MTE3, sub, slot ? 11u : 7u);
    asc_copy_ub2l1(dst, out, 2 * pairs, N / 2, 0, N / 2);
    pipe_barrier(PIPE_MTE3);
    set_intra_block(PIPE_MTE3, sub, 8u + slot);
    asc_sync_notify(PIPE_MTE3, PIPE_V, copy);
}
template<int N>
__aicore__ __forceinline__ void tp8_stream_b(__gm__ uint8_t* src, unsigned sub, unsigned pairs,
                                   asc_load_l2_cache_mode hint) {
    static_assert(N == 128 || N == 160);
    if constexpr (N == 128) {
        using namespace deep_gemm;
        // One W13 tile is ten K512 panels. Read the next panel while V
        // expands this one. Drain the previous L1 store before issuing both.
        constexpr unsigned halfBytes = N * 16;
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(81920u);
        auto out = reinterpret_cast<__ubuf__ uint8_t*>(114688u);
        src += sub * halfBytes;
        asc_copy_gm2ub_align(in, src, 8, halfBytes, 0, 0, false, hint, 2 * halfBytes, halfBytes);
        pipe_barrier(PIPE_ALL);
        #pragma unroll 1
        for (unsigned p = 0; p < 10; ++p) {
            unsigned slot = p & 1;
            auto buf = in + slot * 16384;
            auto expanded = out + slot * 32768;
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);
            if (p < 9)
                asc_copy_gm2ub_align(in + (slot ^ 1) * 16384, src + (p + 1) * 32768,
                                     8, halfBytes, 0, 0, false, hint, 2 * halfBytes, halfBytes);
            asc_vf_call<vf_tp8_unpack<64>>(buf, expanded, 8);
            pipe_barrier(PIPE_ALL);
            wait_intra_block(PIPE_MTE3, sub, slot ? 11u : 7u);
            auto dst = reinterpret_cast<__cbuf__ uint8_t*>(81920u + slot * 65536u + sub * halfBytes);
            asc_copy_ub2l1(dst, expanded, 16, 64, 0, 64);
            pipe_barrier(PIPE_MTE3);
            set_intra_block(PIPE_MTE3, sub, 8u + slot);
        }
    } else {
        tp8_begin_stream();
        tp8_panel<160>(src, sub, pairs, hint, 0);
        tp8_end_stream();
    }
}

template<bool Prefill = false>
__aicore__ __forceinline__ void tp8_w2_fp8(unsigned bid, int M, int U, unsigned lr, const uint16_t* ids,
    __gm__ int16_t* scales, uint64_t base, asc_load_l2_cache_mode hint, uint64_t sf = 0) {
    using namespace deep_gemm;
    wait_intra_block(PIPE_MTE2, 0, 14);
    if (bid >= 32 || !U) return;
    const unsigned n0 = tp8_n0_for_rank(lr);
    constexpr l0c_ptr<float> c(16, 160);
    constexpr ub_ptr<float> output(16, 80, 0);
    auto acc = c[0].as_mad_aligned(M, 160);
    wait_intra_block(PIPE_FIX, 0, 4);
    wait_intra_block(PIPE_FIX, 1, 4);
    set_intra_block(PIPE_MTE1, 0, 7);
    set_intra_block(PIPE_MTE1, 1, 7);
    if (U > 1) {
        set_intra_block(PIPE_MTE1, 0, 11);
        set_intra_block(PIPE_MTE1, 1, 11);
    }
    if constexpr (!Prefill) {
        // Mid scales are already contiguous in rotated K64 tile order.
        const unsigned tiles = 9 * (U >> 1) + ((U & 1) ? n0 : 0);
        res_nz_copy(reinterpret_cast<__cbuf__ uint8_t*>(32768),
                    reinterpret_cast<__gm__ uint8_t*>(base + kTp8MidSf8),
                    1, tiles * 32, tiles * 32, hint);
    }
    // One L0B tile fits at full width. Ping-pong A, B and B scales in L1.
    asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
    for (int s = 0; s < U; ++s) {
        unsigned slot = s & 1;
        auto ev = static_cast<event_t>(slot);
        if (s >= 2) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev);
        unsigned pairs = (s & 1) ? 9 - n0 : n0;
        unsigned first = 9 * (s >> 1) + ((s & 1) ? n0 : 0);
        unsigned k = pairs * 64;
        unsigned skip = (lr & 1) && pairs == 4;

        const gm_ptr<float8_e4m3_t, Major::K> x(Prefill ? 320 : k, Prefill ? base : base + kW7SlotMoeMid8 + first * M * 64);
        const l1_ptr<float8_e4m3_t, Major::K> a(16, k, slot * 16384), b(160, k, 81920 + slot * 65536);
        const l1_ptr<int16_t> sa(16, pairs, Prefill ? 8192 : 32768 + first * 32), sb(160, 5, 9216 + slot * 16384);
        copy_gm_to_l1(a[0], x.index(0, 0), M, k);
        if constexpr (Prefill) res_nz_copy(sa[0].ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(sf),
                    1, pairs * 32, pairs * 32, hint);
        res_nz_copy(sb[0].ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(scales) + (ids[s] * 32 + bid) * 1600,
                    1, 1600, 1600, hint);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_intra_block(PIPE_MTE1, 0, 8 + slot);
        wait_intra_block(PIPE_MTE1, 1, 8 + slot);
        auto at = l0a_ptr<float8_e4m3_t>(16, k)[0].as_mad_aligned(M, k);
        auto bt = l0b_ptr<float8_e4m3_t>(160, k)[0].as_mad_aligned(160, k);
        copy_l1_to_l0a(at, a[0], 0, 0);
        copy_l1_to_l0b(bt, b[0], 0, 0);
        copy_l1_to_l0a_mx(at, sa[0], 0, 0, k);
        copy_l1_to_l0b_mx(bt, sb[0], 0, skip, k);
        if (s + 2 < U) {
            set_intra_block(PIPE_MTE1, 0, slot ? 11u : 7u);
            set_intra_block(PIPE_MTE1, 1, slot ? 11u : 7u);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
        asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
        mad(acc, at, bt, M, 160, k, s + 1 == U ? asc_unit_flag_mode::ENABLE_UPDATE :
            asc_unit_flag_mode::DISABLE, s == 0);
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
    }
    asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
    copy_l0c_to_ub(output[0], acc, M, 160, asc_dual_dst_mode::DUAL_DST_SPLIT_N, 0);
    set_intra_block(PIPE_FIX, 0, 4);
    set_intra_block(PIPE_FIX, 1, 4);
    pipe_barrier(PIPE_ALL);
}
#endif
