#pragma once

#include <cstdint>
#include "config/verify.hpp"

// Poll ready peers without blocking on a single rank. Always land data in
// canonical peer order so that arrival order cannot change the FP32 sum.
namespace dsv41::memory::peer_pull {

__aicore__ __forceinline__ void signal(__gm__ const uint64_t *peers, int rank, uint32_t peer, uint64_t flags,
                                       int epoch) {
    const uint32_t lr = rank & 7;
    if (peer != lr) {
        const uint64_t addr = peers[(rank & ~7) + peer] + flags + lr * 64u;
        asc_store_dev(reinterpret_cast<__gm__ int32_t *>(addr), epoch);
    }
}

__aicore__ __forceinline__ void acquire() {
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID6);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID6);
}

__aicore__ __forceinline__ void pull_split44(__ubuf__ bfloat16_t *dst, __gm__ const uint64_t *peers, uint64_t flags,
                                             int rank, int stripe, uint64_t offset, int epoch, uint32_t bytes) {
    const int node_base = rank & ~7;
    const int own = ((rank & 7) + 40 - stripe) & 7;

    // Half 0: p = 0..3 (skip own, already preloaded into canonical slot own)
    uint32_t pend0 = 0xFu & ~(1u << own);
    while (pend0 != 0u) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t bit = 1u << p;
            if (!(pend0 & bit)) continue;
            const int pr = (stripe + p) & 7;
            auto *ready = reinterpret_cast<__gm__ int32_t *>(flags + pr * 64u);
            if (asc_load_dev(ready) < epoch) continue;
            acquire();
            const uint64_t src = peers[node_base + pr] + offset;
            asc_copy_gm2ub_align(dst + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)),
                                 reinterpret_cast<__gm__ bfloat16_t *>(src), bytes);
            pend0 ^= bit;
        }
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // Half 1: p = 4..7 (overlapped under vf_res_sum4_part on PIPE_V)
    uint32_t pend1 = 0xF0u & ~(1u << own);
    while (pend1 != 0u) {
#pragma unroll 1
        for (int p = 4; p < 8; ++p) {
            const uint32_t bit = 1u << p;
            if (!(pend1 & bit)) continue;
            const int pr = (stripe + p) & 7;
            auto *ready = reinterpret_cast<__gm__ int32_t *>(flags + pr * 64u);
            if (asc_load_dev(ready) < epoch) continue;
            acquire();
            const uint64_t src = peers[node_base + pr] + offset;
            asc_copy_gm2ub_align(dst + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)),
                                 reinterpret_cast<__gm__ bfloat16_t *>(src), bytes);
            pend1 ^= bit;
        }
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
}

__aicore__ __forceinline__ void pull_7_scan(__ubuf__ bfloat16_t *dst, __gm__ const uint64_t *peers, uint64_t flags,
                                            int rank, int stripe, uint64_t offset, int epoch, uint32_t bytes) {
    const int node_base = rank & ~7;
    const int own = ((rank & 7) + 40 - stripe) & 7;
    uint32_t pend = 0xFFu & ~(1u << own);
    while (pend != 0u) {
#pragma unroll 1
        for (int p = 0; p < 8; ++p) {
            const uint32_t bit = 1u << p;
            if (!(pend & bit)) continue;
            const int pr = (stripe + p) & 7;
            auto *ready = reinterpret_cast<__gm__ int32_t *>(flags + pr * 64u);
            if (asc_load_dev(ready) < epoch) continue;
            acquire();
            const uint64_t src = peers[node_base + pr] + offset;
            asc_copy_gm2ub_align(dst + p * static_cast<int32_t>((Cfg::rows * Cfg::stripe_columns)),
                                 reinterpret_cast<__gm__ bfloat16_t *>(src), bytes);
            pend ^= bit;
        }
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ __forceinline__ void pull_owner_q4(__ubuf__ float *dst, uint64_t src_base, uint64_t flags_base, int32_t M,
                                              int epoch) {
    uint32_t pend = 0xFu;
    while (pend != 0u) {
#pragma unroll 1
        for (int32_t q = 0; q < 4; ++q) {
            const uint32_t bit = 1u << q;
            if (!(pend & bit)) continue;
            auto *ready = reinterpret_cast<__gm__ int32_t *>(flags_base + static_cast<uint64_t>(q) * 64u);
            if (asc_load_dev(ready) < epoch) continue;
            acquire();
            const int32_t m0 = (q * M) >> 2;
            const int32_t m_cnt = (((q + 1) * M) >> 2) - m0;
            asc_copy_gm2ub_align(dst + m0 * 128,
                                 reinterpret_cast<__gm__ float *>(src_base + static_cast<uint64_t>(m0) * 512u),
                                 static_cast<uint32_t>(m_cnt) * 512u);
            pend ^= bit;
        }
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

} // namespace dsv41::memory::peer_pull
