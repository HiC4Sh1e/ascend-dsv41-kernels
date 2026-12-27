#pragma once

#include "config/verify.hpp"

// Stage the final layer's weight panels once. All live rows reuse them
// before the 32 cores advance to the next group of vocabulary tiles.
namespace head_projection {
using namespace deep_gemm;
constexpr uint32_t kBM = Cfg::bm;
constexpr uint32_t kTilesPerCore = 128u / Cfg::cores;
static_assert(Cfg::cores == 32 && Cfg::rows <= kBM);
constexpr l1_ptr<float8_e4m3_t, Major::K> a(kBM, 512, L1Map::bank.offset);
constexpr l1_ptr<float8_e4m3_t, Major::K> b(128, 512, a.offset(10));
constexpr l1_ptr<int16_t> sa(kBM, 80, b.offset(3));
constexpr l1_ptr<int16_t> sb(128, 80, sa.offset(1));
static_assert(sb.offset(5) <= L1Map::bank.bytes, "head_projection L1 budget overflow");

__aicore__ __forceinline__ uint32_t tile(uint32_t bid, uint32_t t) {
    return bid + t * Cfg::cores;
}

__aicore__ __attribute__((noinline)) void start(uint32_t bid, uint64_t q, uint64_t sf) {
    const gm_ptr<float8_e4m3_t, Major::K> w(5120u, q);
    const gm_ptr<int16_t, Major::MN> scale(16384u, sf);
    for (uint32_t t = 0; t < kTilesPerCore; ++t)
        res_load_sf_b(true, sb[t], scale, tile(bid, t) * 128u, 0, 128u, 80u, 1u, kHeadLoadPolicy);
    for (uint32_t t = 0; t < 3u; ++t)
        res_load_w_b(true, b[t], w, tile(bid, t) * 128u, 0, 128u, 512u, kHeadLoadPolicy);
}
} // namespace head_projection

// Delay instantiation until the AIC branch selects this NZ projection.
template <uint32_t Rows>
__aicore__ __attribute__((noinline)) void project_logits(__gm__ uint8_t *x, __gm__ int16_t *xs, uint64_t q,
                                                         __gm__ float *out) {
    using namespace head_projection;
    const uint32_t id = get_block_idx();
    const gm_ptr<float8_e4m3_t, Major::K> activation(5120u, reinterpret_cast<uintptr_t>(x));
    const gm_ptr<int16_t, Major::MN> scale(kBM, reinterpret_cast<uintptr_t>(xs));
    const gm_ptr<float8_e4m3_t, Major::K> weight(5120u, q);
    constexpr uint32_t N = 64u;
    constexpr uint32_t K = 512u;
    constexpr l0a_ptr<float8_e4m3_t> la(kBM, K);
    constexpr l0b_ptr<float8_e4m3_t> lb(N, K);
    constexpr l0c_ptr<float> lc(kBM, N);
    asc_set_mmad_direction_n();
    res_init_nz_copy();
    asc_set_gm2l1_pad(0u);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    copy_gm_to_l1_mx(sa[0], scale.index(0, 0), Rows, 80u);
    set_mte2_nz_para((static_cast<uint64_t>(kBM) << 32) | (1ull << 16) | 1ull);
    for (uint32_t k = 0; k < 10u; ++k) copy_gm_to_l1(a[k], activation.index(0, k * 512u), Rows, 512u);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    {
        auto bv0 = lb[0].as_mad_aligned(N, K);
        auto bv1 = lb[1].as_mad_aligned(N, K);
        copy_l1_to_l0b(bv0, b[0], 0u, 0u);
        copy_l1_to_l0b_mx(bv0, sb[0], 0u, 0u, K);
        copy_l1_to_l0b(bv1, b[0], N, 0u);
        copy_l1_to_l0b_mx(bv1, sb[0], N, 0u, K);
    }
    set_flags<PIPE_M, PIPE_MTE1, 2>();
    set_flags<PIPE_MTE2, PIPE_MTE1, 3>();
    uint32_t s = 0;
    for (uint32_t k = 0; k < 10u; ++k) {
        for (uint32_t t = 0; t < kTilesPerCore; ++t) {
            const uint32_t step = k * kTilesPerCore + t;
            const uint32_t slot = step % 3u;
            const auto ev = static_cast<event_t>(slot);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev);
#pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                auto c = lc[t * 2u + j].as_mad_aligned(Rows, N);
                const uint16_t y = static_cast<uint16_t>(k * 8u);
                auto av = la[s].as_mad_aligned(Rows, K);
                auto bv = lb[s].as_mad_aligned(N, K);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(s));
                copy_l1_to_l0a(av, a[k], 0, 0);
                copy_l1_to_l0a_mx(av, sa[0], 0, y, K);
                if (step != 0u) {
                    copy_l1_to_l0b(bv, b[slot], j * N, 0);
                    copy_l1_to_l0b_mx(bv, sb[t], j * N, y, K);
                }
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(s));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(s));
                mad(c, av, bv, Rows, N, K,
                    k == 9u ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, k == 0u);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(s));
                s ^= 1u;
                if (k == 9u) {
                    copy_l0c_to_gm(out + tile(id, t) * 128u + j * N, c, Rows, N, 16384u);
                }
            }
            const uint32_t next = step + 3u;
            if (next < kTilesPerCore * 10u) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev);
                const uint32_t nt = next % kTilesPerCore;
                const uint32_t kk = next / kTilesPerCore;
                res_load_w_b(true, b[slot], weight, tile(id, nt) * 128u, kk * 512u, 128u, 512u, kHeadLoadPolicy);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev);
            }
        }
    }
    wait_flags<PIPE_M, PIPE_MTE1, 2>();
    pipe_barrier(PIPE_ALL);
}
