#pragma once

#include "draft_owner.hpp"
#include <deep_gemm/ascend.hpp>

namespace dsv41::memory::draft {

__simd_callee__ __forceinline__ void sum_peers(__ubuf__ bfloat16_t *ub_in, int32_t m, vector_float &x0,
                                               vector_float &x1, vector_bfloat16_t z_bf, vector_bool m32) {
    int32_t off = m * DraftOwner::Shape::stripe_columns;
    vector_bfloat16_t vp;
    asc_loadalign(vp, ub_in + off);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(x0), reinterpret_cast<vector_bfloat16_t &>(x1), z_bf, vp);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
        vector_float f0, f1;
        asc_loadalign(vp, ub_in + p * DraftOwner::Ub::peer_elements + off);
        asc_intlv(reinterpret_cast<vector_bfloat16_t &>(f0), reinterpret_cast<vector_bfloat16_t &>(f1), z_bf, vp);
        asc_add(x0, x0, f0, m32);
        asc_add(x1, x1, f1, m32);
    }
}
__simd_vf__ __forceinline__ void reduce_quarter(__ubuf__ bfloat16_t *in, __ubuf__ bfloat16_t *out, int32_t rows) {
    vector_bfloat16_t z;
    asc_duplicate_scalar(z, static_cast<bfloat16_t>(0));
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    for (int32_t m = 0; m < rows; ++m) {
        vector_float x0, x1;
        vector_bfloat16_t lo, hi;
        sum_peers(in, m, x0, x1, z, m32);
        // Match the BF16 conversion before the residual update.
        asc_float2bfloat16_rn(lo, x0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(hi, x1, m32, ASC_POSITION_EVEN);
        asc_deintlv(lo, hi, lo, hi);
        asc_storealign(out + m * DraftOwner::Shape::stripe_columns, lo, m16);
    }
}
__aicore__ __forceinline__ void acquire_flag() {
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID6);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID6);
}
// Start ready transfers first, always landing in the canonical sum_peers slot.
__aicore__ __forceinline__ void pull_peers(__ubuf__ bfloat16_t *dst, __gm__ const uint64_t *peers, uint64_t local,
                                           int rank, int w, uint64_t offset, int epoch, uint32_t bytes) {
    const int own = (rank + 40 - w) & 7;
    asc_copy_gm2ub_align(dst + own * DraftOwner::Ub::peer_elements,
                         reinterpret_cast<__gm__ bfloat16_t *>(local + offset), bytes);
    uint32_t pending = 255u ^ (1u << own);
    while (pending) {
#pragma unroll 1
        for (int t = 0; t < 8; ++t) {
            // The four quarters of one stripe start with different remote ranks.
            const int p = (rank + t + ((offset >> 8) & 3)) & 7;
            if (!(pending & (1u << p))) continue;
            const int pr = (w + p) & 7;
            if (asc_load_dev(reinterpret_cast<__gm__ int32_t *>(local + DraftOwner::Arena::local_flags.offset +
                                                                pr * DraftOwner::Arena::line)) < epoch)
                continue;
            acquire_flag();
            asc_copy_gm2ub_align(dst + p * DraftOwner::Ub::peer_elements,
                                 reinterpret_cast<__gm__ bfloat16_t *>(peers[pr] + offset), bytes);
            pending ^= 1u << p;
        }
    }
}
__aicore__ __forceinline__ void publish(__gm__ const uint64_t *peers, uint64_t local, int rank, int idx,
                                        uint64_t page_base, int epoch) {
    constexpr int M = DraftOwner::Shape::rows;
    const int j = idx >> 2, q = idx & 3, w = rank * 5 + j;
    const int first = q * M / 4, rows = (q + 1) * M / 4 - first;
    auto *in = reinterpret_cast<__ubuf__ bfloat16_t *>(DraftOwner::Ub::peers.offset);
    auto *out = reinterpret_cast<__ubuf__ bfloat16_t *>(DraftOwner::output.offset);
    pull_peers(in, peers, local, rank, w, page_base + (w * M + first) * DraftOwner::row_bytes, epoch,
               rows * DraftOwner::row_bytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<reduce_quarter>(in, out, rows);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    const uint64_t dest = local + page_base + DraftOwner::reduced.offset + (j * M + first) * DraftOwner::row_bytes;
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t *>(dest), out, rows * DraftOwner::row_bytes);
    pipe_barrier(PIPE_MTE3);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID4);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID4);
    const uint64_t flag = DraftOwner::ready.offset + (w * 4 + q) * DraftOwner::Arena::line;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int target = (rank + t + idx) & 7;
        asc_store_dev(reinterpret_cast<__gm__ int32_t *>(peers[target] + flag), epoch);
    }
}
__aicore__ __forceinline__ void collect(__ubuf__ bfloat16_t *dst, __gm__ const uint64_t *peers, uint64_t local, int w,
                                        uint64_t page_base, int epoch) {
    constexpr int M = DraftOwner::Shape::rows;
    const uint64_t src = peers[w / 5] + page_base + DraftOwner::reduced.offset + (w % 5) * M * DraftOwner::row_bytes;
    uint32_t pending = 15u;
    while (pending) {
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            if (!(pending & (1u << q))) continue;
            const uint64_t ready = local + DraftOwner::ready.offset + (w * 4 + q) * DraftOwner::Arena::line;
            if (asc_load_dev(reinterpret_cast<__gm__ int32_t *>(ready)) < epoch) continue;
            acquire_flag();
            const int first = q * M / 4, rows = (q + 1) * M / 4 - first;
            asc_copy_gm2ub_align(dst + first * DraftOwner::Shape::stripe_columns,
                                 reinterpret_cast<__gm__ bfloat16_t *>(src + first * DraftOwner::row_bytes),
                                 rows * DraftOwner::row_bytes);
            pending ^= 1u << q;
        }
    }
}

} // namespace dsv41::memory::draft
