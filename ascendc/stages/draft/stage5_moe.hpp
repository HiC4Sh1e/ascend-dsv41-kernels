#pragma once

#include "layer.hpp"
#include "detail/quantize.hpp"
#include "detail/routed_w2.hpp"
#include "detail/hyperconnection.hpp"

namespace dsv41::draft {

// The cube reads packed IDs from the mailbox. The vector path reuses Stage 4 order for tile offsets.
__aicore__ __forceinline__ void Layer::moe_cube() {
    int32_t rep_eids[Shape::max_active];
    int32_t routed_slots = max_act;
    {
        constexpr uint32_t BM = Shape::bm, BN = 128, BK = 1024;
        constexpr uint32_t MM = Shape::bm, MN = 128, MK = 256;
        constexpr uint32_t kL1AS = 5, kL1BS = 2u, kL0S = 2, kL1SFS = 2, kSFPairs = 80;
        constexpr uint32_t kL1Ev = 0, kSFEv = 5;
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BM, BK, L1Map::bank.offset);
        constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BN, BK, l1a.offset(kL1AS));
        constexpr l1_ptr<int16_t> l1_sfa(BM, kSFPairs, l1b.offset(kL1BS));
        constexpr l1_ptr<int16_t> l1_sfb(BN, kSFPairs, l1_sfa.offset(kL1SFS));
        static_assert(l1_sfb.offset(kL1SFS) <= L1Map::bank.bytes);
        constexpr l0a_ptr<float8_e4m3_t> l0a(MM, 512u);
        constexpr l0b_ptr<float8_e4m3_t> l0b(MN, MK);
        constexpr l0c_ptr<float> l0c(MM, MN);
        constexpr ub_ptr<float> ub_w13(MM, MN, W13::tile.offset);
        const gm_ptr<float8_e4m3_t, Major::K> gm_a(kHiddenSize, reinterpret_cast<uintptr_t>(run.x_q));
        const gm_ptr<int16_t, Major::MN> gm_sfa(Shape::bm, reinterpret_cast<uintptr_t>(run.x_sf));
        set_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kL1Ev>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kL1SFS, kSFEv>();
        set_flags<PIPE_M, PIPE_MTE1, kL0S>();
        uint32_t l1_sf_ev = 0, l0_s = 0;
        copy_gm_to_l1_mx(l1_sfa[0], gm_sfa.index(0, 0), static_cast<uint32_t>(M), kSFPairs);
        for (uint32_t kb = 0; kb < 5u; ++kb)
            copy_gm_to_l1(l1a[kb], gm_a.index(0, kb * BK), static_cast<uint32_t>(M), BK);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        for (uint32_t sh_i = 0; sh_i < run.my_shared_tiles; ++sh_i) {
            const uint32_t tile_j = (run.bid - kFirstSharedBlock) + sh_i * 4u;
            const uint32_t n_off = tile_j * BN;
            const uint32_t aiv_id = sh_i & 1u;
            const uint32_t epi_stage = (sh_i >> 1u) & 1u;
            const uint64_t sn = static_cast<uint64_t>(run.shared_inter) * 2u;
            const gm_ptr<float8_e4m3_t, Major::K> gm_b(kHiddenSize, reinterpret_cast<uintptr_t>(ws13_q));
            const gm_ptr<int16_t, Major::MN> gm_sfb(sn, reinterpret_cast<uintptr_t>(ws13_sf));
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + l1_sf_ev));
            res_load_sf_b(nz_weights, l1_sfb[l1_sf_ev], gm_sfb, n_off, 0, BN, kSFPairs, 1u, dense_l2);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + l1_sf_ev));
            for (uint32_t kb = 0; kb < kL1BS; ++kb) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + kb));
                res_load_w_b(nz_weights, l1b[kb], gm_b, n_off, kb * BK, BN, BK, dense_l2);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + kb));
            }
            wait_intra_block(PIPE_FIX, aiv_id, epi_stage);
            auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), MN);
            for (uint32_t kb = 0; kb < 5u; ++kb) {
                const uint32_t bs = kb % kL1BS;
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
                if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + l1_sf_ev));
                for (uint32_t km = 0; km < BK; km += MK) {
                    const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 4u && km + MK >= BK);
                    const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), MK);
                    auto b_t = l0b[l0_s].as_mad_aligned(MN, MK);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, l1a[kb], 0, km);
                    copy_l1_to_l0b(b_t, l1b[bs], 0, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, MK);
                    copy_l1_to_l0b_mx(b_t, l1_sfb[l1_sf_ev], 0, sf_y, MK);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), MN, MK,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
                if (kb + kL1BS < 5u) {
                    const uint32_t nkb = kb + kL1BS;
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
                    res_load_w_b(nz_weights, l1b[bs], gm_b, n_off, nkb * BK, BN, BK, dense_l2);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
                }
            }
            copy_l0c_to_ub(ub_w13[epi_stage], l0c_tile, static_cast<uint32_t>(M), MN,
                           asc_dual_dst_mode::DUAL_DST_DISABLE, aiv_id);
            set_intra_block(PIPE_FIX, aiv_id, epi_stage);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + l1_sf_ev));
            l1_sf_ev ^= 1u;
        }
        wait_intra_block(PIPE_S, 0, 2);
        routed_slots = asc_load_dev(route_mail);
        const int32_t ng = (routed_slots + 3) >> 2;
        for (int32_t g = 0; g < ng; ++g) {
            const uint32_t pk = static_cast<uint32_t>(asc_load_dev(route_mail + 1 + g));
            if (g * 4 + 0 < routed_slots) rep_eids[g * 4 + 0] = static_cast<int32_t>(pk & 0xFFu);
            if (g * 4 + 1 < routed_slots) rep_eids[g * 4 + 1] = static_cast<int32_t>((pk >> 8) & 0xFFu);
            if (g * 4 + 2 < routed_slots) rep_eids[g * 4 + 2] = static_cast<int32_t>((pk >> 16) & 0xFFu);
            if (g * 4 + 3 < routed_slots) rep_eids[g * 4 + 3] = static_cast<int32_t>((pk >> 24) & 0xFFu);
        }
        const uint32_t tp8_lr = static_cast<uint32_t>(run.my_rank) & 7u;
        const uint32_t tp8_side = tp8_lr & 1u;
        const uint32_t tp8_n0 = n0_for_rank(tp8_lr);
        uint16_t tp8_ts_a[Shape::max_active + 1];
        tp8_ts_a[0] = 0u;
        for (int32_t te = 0; te < routed_slots; ++te)
            tp8_ts_a[te + 1] =
                static_cast<uint16_t>(tp8_ts_a[te] + ns_for_slot(static_cast<uint32_t>(te), rep_eids[te], tp8_n0));
        const uint32_t tp8_tot_tiles = static_cast<uint32_t>(tp8_ts_a[routed_slots]);
        const uint32_t routed_jobs =
            (tp8_tot_tiles > run.bid) ? ((tp8_tot_tiles - 1u - run.bid) / Shape::cores + 1u) : 0u;
        constexpr uint32_t eff_w13_n = 640u;
        for (uint32_t r_idx = 0; r_idx < routed_jobs; ++r_idx) {
            const uint32_t linear = run.bid + Shape::cores * r_idx;
            uint32_t e_slot = 0u;
            while (e_slot + 1u < static_cast<uint32_t>(routed_slots) &&
                   static_cast<uint32_t>(tp8_ts_a[e_slot + 1u]) <= linear)
                ++e_slot;
            const uint32_t local_t = linear - static_cast<uint32_t>(tp8_ts_a[e_slot]);
            const uint32_t n_s = static_cast<uint32_t>(tp8_ts_a[e_slot + 1u] - tp8_ts_a[e_slot]);
            const uint32_t r_tile = ((tp8_side && n_s == 4u) ? 1u : 0u) + local_t;
            const uint32_t job_iter = run.my_shared_tiles + r_idx;
            const uint32_t n_off = r_tile * BN;
            const uint32_t rn = MN;
            const uint32_t rk = MK;
            const uint64_t eid = static_cast<uint64_t>(rep_eids[e_slot]);
            const gm_ptr<float8_e4m3_t, Major::K> gm_b(kHiddenSize, reinterpret_cast<uintptr_t>(w13_q) +
                                                                        eid * eff_w13_n * kHiddenSize);
            const gm_ptr<int16_t, Major::MN> gm_sfb(eff_w13_n, reinterpret_cast<uintptr_t>(w13_sf) +
                                                                   eid * 80u * eff_w13_n * sizeof(int16_t));
            const uint32_t aiv_id = job_iter & 1u;
            const uint32_t epi_stage = (job_iter >> 1u) & 1u;
            static_assert(nz_weights && (kL1BS == 2) && Shape::cores == 32);
            constexpr uint32_t routed_pitch = BN;
            if (r_idx == 0) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + l1_sf_ev));
                res_load_sf_b(true, l1_sfb[l1_sf_ev], gm_sfb, r_tile * BN, 0, BN, kSFPairs, 1u, dense_l2);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + l1_sf_ev));
                for (uint32_t b = 0; b < kL1BS; ++b)
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + b));
                res_load_w_b(true, l1b[0], gm_b, r_tile * BN, 0, BN, kL1BS * BK, dense_l2);
                for (uint32_t b = 0; b < kL1BS; ++b)
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + b));
            }
            wait_intra_block(PIPE_FIX, aiv_id, epi_stage);
            auto l0c_tile = l0c.as_mad_aligned(static_cast<uint32_t>(M), rn);
            for (uint32_t kb = 0; kb < 5u; ++kb) {
                const uint32_t bs = (r_idx * 5u + kb) % kL1BS;
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
                if (kb == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + l1_sf_ev));
                for (uint32_t km = 0; km < BK; km += rk) {
                    const bool is_first = (kb == 0u && km == 0u), is_last = (kb == 4u && km + rk >= BK);
                    const uint16_t sf_y = static_cast<uint16_t>(kb * 16u + km / MX_SF_DIVISOR);
                    auto a_t = l0a[l0_s].as_mad_aligned(static_cast<uint32_t>(M), rk);
                    auto b_t = l0b[l0_s].as_mad_aligned(rn, rk);
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    copy_l1_to_l0a(a_t, l1a[kb], 0, km);
                    copy_l1_to_l0b(b_t, l1_ptr<float8_e4m3_t>(routed_pitch, BK, l1b.offset(bs)), 0, km);
                    copy_l1_to_l0a_mx(a_t, l1_sfa[0], 0, sf_y, rk);
                    copy_l1_to_l0b_mx(b_t, l1_sfb[l1_sf_ev], 0, sf_y, rk);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(l0_s));
                    mad(l0c_tile, a_t, b_t, static_cast<uint32_t>(M), rn, rk,
                        is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(l0_s));
                    l0_s ^= 1u;
                }
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
                const uint32_t panel = kb + kL1BS;
                if (panel < 5u || r_idx + 1u < routed_jobs) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1Ev + bs));
                    if (panel < 5u) {
                        res_load_w_b(true, l1b[bs], gm_b, r_tile * BN, panel * BK, BN, BK, dense_l2);
                    } else {
                        const uint32_t ni = run.bid + (r_idx + 1u) * Shape::cores;
                        uint32_t ne = e_slot;
                        while (ne + 1u < static_cast<uint32_t>(routed_slots) &&
                               static_cast<uint32_t>(tp8_ts_a[ne + 1u]) <= ni)
                            ++ne;
                        const uint32_t nloc = ni - static_cast<uint32_t>(tp8_ts_a[ne]);
                        const uint32_t n_ns = static_cast<uint32_t>(tp8_ts_a[ne + 1u] - tp8_ts_a[ne]);
                        const uint32_t nt = ((tp8_side && n_ns == 4u) ? 1u : 0u) + nloc;
                        const uint64_t id = static_cast<uint64_t>(rep_eids[ne]);
                        const gm_ptr<float8_e4m3_t, Major::K> nb(kHiddenSize, reinterpret_cast<uintptr_t>(w13_q) +
                                                                                  id * eff_w13_n * kHiddenSize);
                        if (panel == 5u) {
                            const uint32_t next_sf = l1_sf_ev ^ 1u;
                            const gm_ptr<int16_t, Major::MN> ns(eff_w13_n, reinterpret_cast<uintptr_t>(w13_sf) +
                                                                               id * 80u * eff_w13_n * sizeof(int16_t));
                            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + next_sf));
                            res_load_sf_b(true, l1_sfb[next_sf], ns, nt * BN, 0, BN, kSFPairs, 1u, dense_l2);
                            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kSFEv + next_sf));
                        }
                        res_load_w_b(true, l1b[bs], nb, nt * BN, (panel - 5u) * BK, BN, BK, dense_l2);
                    }
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Ev + bs));
                }
            }
            copy_l0c_to_ub(ub_w13[epi_stage], l0c_tile, static_cast<uint32_t>(M), rn,
                           asc_dual_dst_mode::DUAL_DST_DISABLE, aiv_id);
            set_intra_block(PIPE_FIX, aiv_id, epi_stage);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kSFEv + l1_sf_ev));
            l1_sf_ev ^= 1u;
        }
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1BS, kL1Ev>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, kL1SFS, kSFEv>();
        wait_flags<PIPE_M, PIPE_MTE1, kL0S>();
        pipe_barrier(PIPE_ALL);
    }
    run_moe_w2_fp8_aic(run.bid, run.my_rank, M, routed_slots, run.has_shared, run.shared_inter, rep_eids, run.moe_mid_q,
                       run.moe_mid_sf, w2_q, w2_sf, ws2_q, ws2_sf, run.mid_q_routed_bytes, run.mid_sf_routed_elems,
                       dense_l2, dense_l2);
}

__aicore__ __forceinline__ void Layer::moe_vector(const Route &route) {
    const uint32_t sub = asc_get_sub_block_id();
    {
        const int32_t routed_slots = route.count;
        __ubuf__ float *ub_w13_base = reinterpret_cast<__ubuf__ float *>(W13::tile.offset);
        __ubuf__ uint8_t *ub_q_base = reinterpret_cast<__ubuf__ uint8_t *>(W13::quant.offset);
        __ubuf__ int16_t *ub_sf_base = reinterpret_cast<__ubuf__ int16_t *>(W13::scales.offset);
        __ubuf__ float *ub_w_all = reinterpret_cast<__ubuf__ float *>(Ub::weights.offset);
        // Stage 4 wrote the routed weights on PIPE_S.
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID7);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID7);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID3);
        const uint32_t tp8_lr_v = static_cast<uint32_t>(run.my_rank) & 7u;
        const uint32_t tp8_n0_v = n0_for_rank(tp8_lr_v);
        uint16_t tp8_ts_v[Shape::max_active + 1];
        tp8_ts_v[0] = 0u;
        for (int32_t te = 0; te < routed_slots; ++te) {
            const int32_t te_eid = route.ids[te];
            tp8_ts_v[te + 1] =
                static_cast<uint16_t>(tp8_ts_v[te] + ns_for_slot(static_cast<uint32_t>(te), te_eid, tp8_n0_v));
        }
        const uint32_t tp8_tot_v = static_cast<uint32_t>(tp8_ts_v[routed_slots]);
        const uint32_t w13_jobs =
            run.my_shared_tiles + ((tp8_tot_v > run.bid) ? ((tp8_tot_v - 1u - run.bid) / Shape::cores + 1u) : 0u);
        for (uint32_t job_iter = 0; job_iter < w13_jobs; ++job_iter) {
            if ((job_iter & 1u) != sub) continue;
            const uint32_t epi_stage = (job_iter >> 1u) & 1u;
            const bool is_shared = (job_iter < run.my_shared_tiles);
            const uint32_t r_idx = is_shared ? 0u : (job_iter - run.my_shared_tiles);
            const uint32_t linear = run.bid + Shape::cores * r_idx;
            uint32_t r_es = 0u;
            if (!is_shared) {
                while (r_es + 1u < static_cast<uint32_t>(routed_slots) &&
                       static_cast<uint32_t>(tp8_ts_v[r_es + 1u]) <= linear)
                    ++r_es;
            }
            const uint32_t e_slot = is_shared ? static_cast<uint32_t>(max_act) : r_es;
            const uint32_t tile_j = is_shared ? ((run.bid - kFirstSharedBlock) + job_iter * 4u)
                                              : (linear - static_cast<uint32_t>(tp8_ts_v[r_es]));
            const uint32_t tp8_ns_v = is_shared ? 0u : static_cast<uint32_t>(tp8_ts_v[r_es + 1u] - tp8_ts_v[r_es]);
            const uint32_t tp8_Ts_v = is_shared ? 0u : static_cast<uint32_t>(tp8_ts_v[r_es]);
            __ubuf__ uint8_t *ub_q = ub_q_base + epi_stage * (3072u);
            __ubuf__ int16_t *ub_sf_pack = ub_sf_base + epi_stage * 128u;
            wait_intra_block(PIPE_V, sub, epi_stage);
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(EVENT_ID2 + epi_stage));
            asc_vf_call<vf_swiglu_quant_fp8_mx64>(ub_w13_base + epi_stage * (Shape::bm * 128u), ub_w_all + e_slot * 64u,
                                                  ub_q, ub_sf_pack, M);
            set_intra_block(PIPE_V, sub, epi_stage);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + epi_stage));
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + epi_stage));
            const uint64_t q_row_bytes =
                is_shared ? static_cast<uint64_t>(run.shared_inter) : static_cast<uint64_t>(tp8_ns_v * Policy::tile_columns);
            const uint64_t q_base = is_shared ? run.mid_q_routed_bytes : (static_cast<uint64_t>(M) * tp8_Ts_v * 64ull);
            const uint64_t sf_base =
                is_shared ? run.mid_sf_routed_elems : (static_cast<uint64_t>(tp8_Ts_v) * Shape::bm);
            const uint16_t n_even = static_cast<uint16_t>((M + 1) >> 1);
            const uint16_t n_odd = static_cast<uint16_t>(M >> 1);
            asc_copy_ub2gm_align(run.moe_mid_q + q_base + tile_j * 64u, ub_q, n_even, 64u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, static_cast<uint32_t>(2u * q_row_bytes),
                                 256u);
            if (n_odd > 0u) {
                asc_copy_ub2gm_align(run.moe_mid_q + q_base + q_row_bytes + tile_j * 64u, ub_q + 64u, n_odd, 64u,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     static_cast<uint32_t>(2u * q_row_bytes), 256u);
            }
            asc_copy_ub2gm_align(run.moe_mid_sf + sf_base + static_cast<uint64_t>(tile_j) * Shape::bm, ub_sf_pack,
                                 Shape::bm * 2u);
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(EVENT_ID2 + epi_stage));
        }
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID2);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID3);
        asc_sync_inter_arrive(PIPE_MTE3, 7);
        asc_sync_inter_wait(PIPE_S, 7);
        if (sub == 0u) set_intra_block(PIPE_S, 0, 14);
        static_assert(Shape::rows * Owner::row_bytes <= W2::bf16.bytes);
        if (run.bid < static_cast<uint32_t>((M + 1) / 2)) {
            pipe_barrier(PIPE_ALL);
            const int32_t row = static_cast<int32_t>(run.bid * 2u + sub);
            run_sinkhorn_aiv<W2::sinkhorn.offset>(row, M, 20, run.scratch_fn_a, run.scratch_sq_a, attn_hc_scale,
                                                  attn_hc_base, run.coeff_b);
        }
        if (run.bid < 32u) {
            __ubuf__ float *ub_w2_base = reinterpret_cast<__ubuf__ float *>(W2::tile.offset);
            __ubuf__ float *ub_acc = reinterpret_cast<__ubuf__ float *>(W2::accumulator.offset);
            __ubuf__ bfloat16_t *ub_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(W2::bf16.offset);
            if (routed_slots + run.has_shared > 0) {
                wait_intra_block(PIPE_V, sub, 4u);
                asc_vf_call<vf_acc_6x80<true>>(ub_w2_base, ub_acc, M, 1, ub_bf);
                set_intra_block(PIPE_V, sub, 4u);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
            const uint32_t out_n0 = run.bid * 160u + sub * 80u;
            const uint32_t s0 = out_n0 >> 7u;
            const uint32_t off0 = out_n0 & 127u;
            const uint32_t len0 = (off0 + 80u <= 128u) ? 80u : (128u - off0);
            const uint32_t len1 = 80u - len0;
            asc_copy_ub2gm_align(moe_slot_ptr + static_cast<uint64_t>(s0) * static_cast<uint64_t>(M) * 128u + off0,
                                 ub_bf, static_cast<uint16_t>(M), len0 * 2u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 256u, 256u);
            if (len1 > 0u) {
                asc_copy_ub2gm_align(moe_slot_ptr + static_cast<uint64_t>(s0 + 1u) * static_cast<uint64_t>(M) * 128u,
                                     ub_bf + len0, static_cast<uint16_t>(M), len1 * 2u,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 256u, 256u);
            }
        }
    }
    asc_sync_inter_arrive(PIPE_MTE3, 8);
    asc_sync_inter_wait(PIPE_S, 8);
}

} // namespace dsv41::draft
