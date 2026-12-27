#pragma once

#include "../device.hpp"

namespace dsv41::draft {

__aicore__ __forceinline__ void head_join() {
    if ASCEND_IS_AIC {
        set_intra_block(PIPE_FIX, 0, 11);
        set_intra_block(PIPE_FIX, 1, 11);
        wait_intra_block(PIPE_MTE2, 0, 12);
    } else {
        wait_intra_block(PIPE_S, asc_get_sub_block_id(), 11);
        pipe_barrier(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, 6);
        asc_sync_inter_wait(PIPE_S, 6);
        if (asc_get_sub_block_id() == 0u) set_intra_block(PIPE_S, 0, 12);
    }
}

// Draft v4 saves raw logits. The caller runs token selection after this kernel.
// Preserve the original header and first logits plane before our output.
__aicore__ __attribute__((noinline)) void project_logits(__gm__ uint8_t *x_fp8, __gm__ int16_t *x_sf,
                                                         __gm__ uint8_t *w_head_q, __gm__ int16_t *w_head_sf,
                                                         __gm__ int32_t *out_tokens, int32_t n_steps) {
    constexpr uint32_t kMkTiles = 32 / Shape::ranks;
    constexpr uint32_t kMkVPad = kMkTiles * 4096u;
    const uint32_t bid = get_block_idx();
    constexpr bool nz_head = true;
    if ASCEND_IS_AIC {
        if (bid >= 32u) return;
        asc_set_mmad_direction_n();
        constexpr uint32_t BM = Shape::bm, BN = 128, BK = 1024;
        constexpr uint32_t MM = Shape::bm, MN = 128, MK = 256;
        constexpr uint32_t kL1AS = 5, kL1BS = 2u, kL0S = 2, kSFPairs = 80;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, L1Map::bank.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1AS));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1BS));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(1));
        static_assert(l1_sfb.offset(1) <= L1Map::bank.bytes);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, MK);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(kHiddenSize, reinterpret_cast<uintptr_t>(x_fp8));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(x_sf));
        const gm_ptr<float8_e4m3_t, Major::K> gm_b(kHiddenSize, reinterpret_cast<uintptr_t>(w_head_q));
        const gm_ptr<int16_t, Major::MN> gm_sfb(kMkVPad, reinterpret_cast<uintptr_t>(w_head_sf));
        set_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, 0>();
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(n_steps), kSFPairs);
        for (uint32_t kb = 0; kb < 5u; ++kb)
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(n_steps), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        static_assert(kMkTiles == 4u && (kL1BS == 2u) && kL1AS == 5u);
        static_assert(l1_sfb.offset(2) <= L1Map::bank.bytes);
        // Register B readiness only after posting its scale bank.
        res_load_sf_b(nz_head, l1_sfb[0], gm_sfb, bid * kMkTiles * BN, 0, BN, kSFPairs, 1u, dense_l2);
        for (uint32_t bs = 0; bs < kL1BS; ++bs) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bs));
            res_load_w_b(nz_head, l1b[bs], gm_b, bid * kMkTiles * BN, bs * BK, BN, BK, dense_l2);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(bs));
        }
        uint32_t l0_s = 0;
        for (uint32_t ti = 0; ti < kMkTiles; ++ti) {
            auto l0c_tile = l0c[ti & 1u].as_mad_aligned(static_cast<uint32_t>(n_steps), MN);
            for (uint32_t kb = 0; kb < 5u; ++kb) {
                const uint32_t bs = (ti * 5u + kb) % kL1BS;
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(bs));
                for (uint32_t km = 0; km < BK; km += MK) {
                    const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 4u && km + MK >= BK);
                    const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(n_steps), MK);
                    auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, l1a[kb], 0, km);
                    copy_l1_to_l0b(b_t, l1b[bs], 0, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
                    copy_l1_to_l0b_mx(b_t, l1_sfb[ti & 1u], 0, sf_y, MK);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(n_steps), MN, MK,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bs));
                const uint32_t next_panel = ti * 5u + kb + kL1BS;
                if (next_panel < 5u * kMkTiles) {
                    const uint32_t nt = next_panel / 5u;
                    const uint32_t off = next_panel % 5u;
                    const uint32_t next_n = (bid * kMkTiles + nt) * BN;
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bs));
                    if (off == 0u) {
                        // At this point MTE1 has retired K2 of tile t.
                        // The bank of t-1 is available for t+1.
                        res_load_sf_b(nz_head, l1_sfb[nt & 1u], gm_sfb, next_n, 0, BN, kSFPairs, 1u, dense_l2);
                    }
                    res_load_w_b(nz_head, l1b[bs], gm_b, next_n, off * BK, BN, BK, dense_l2);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(bs));
                }
            }
            auto *raw = reinterpret_cast<__gm__ float *>(out_tokens + 8 + Shape::rows * kMkVPad);
            copy_l0c_to_gm(raw + bid * 512u + ti * 128u, l0c_tile, static_cast<uint32_t>(n_steps), 128u, kMkVPad);
        }
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, 0>();
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
    }
}

} // namespace dsv41::draft
