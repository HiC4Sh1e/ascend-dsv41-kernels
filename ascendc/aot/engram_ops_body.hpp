// SPDX-License-Identifier: Apache-2.0

using namespace mx;

__vector__ __global__ __aicore__ void quantizeRows(__gm__ bfloat16_t *x, __gm__ Data *q, __gm__ uint8_t *sf) {
    // Vector-only contiguous transfers do not touch Cube or FIXPIPE state.
    asc_init();
    asc_set_ctrl(0x1000000000000008ULL | (asc_get_ctrl() & (1ULL << 48)));
    asc_set_gm2ub_loop_size(1, 1);
    asc_set_ub2gm_loop_size(1, 1);
    quantize<1024>(x, q, sf, block_idx);
}

// The M10 projection consumes row-major weights. Packed WKV streams
// consecutive NZ panels instead. Both paths retire 24 K slices per cube.
template <bool RowMajor>
__cube__ __global__ __aicore__ __schedmode__(1) void project(__gm__ Data *q, __gm__ uint8_t *sf,
                                                             __gm__ uint8_t *weights, __gm__ uint8_t *ws,
                                                             __gm__ bfloat16_t *y) {
    reset_pipes();
    constexpr uint64_t matrixLayout = 1ULL << 51;
    asc_set_ctrl(asc_get_ctrl() | matrixLayout);
    constexpr int K = 6144, N = 128, slice = 256, steps = RowMajor ? 3 : 2, slots = RowMajor ? 4 : 5;
    constexpr int panel = slice * steps, panelBytes = N * panel, scaleBase = 16 * K + slots * panelBytes;
    auto a = (__cbuf__ Data *)0;
    auto sa = (__cbuf__ Scale *)scaleBase;
    auto sb = (__cbuf__ Scale *)(scaleBase + 16 * K / 32);
    constexpr int inputLock = slots + 1, scaleLock = slots + 2;
    auto base = weights + block_idx * N * K;
// Issue one panel ahead before computing. MTE1 releases
// each slot before MTE2 overwrites it on the next turn.
#pragma unroll
    for (int issue = 0; issue < K / panel + 1; ++issue) {
        if (issue < K / panel) {
            int group = issue, slot = group % slots;
            auto b = (__cbuf__ Data *)(uintptr_t)(16 * K + slot * panelBytes);
            asc_lock(PIPE_MTE2, slot + 1);
            if constexpr (RowMajor) {
                nz(N);
                asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)b, (__gm__ int8_t *)(base + group * panel), K, 4, N, panel,
                                     0, false);
            } else {
                asc_copy_gm2l1_align((__cbuf__ uint8_t *)b, base + group * panelBytes, 1, panelBytes, 0, 0, false,
                                     4, 0, panelBytes);
            }
            asc_unlock(PIPE_MTE2, slot + 1);
        }
        if (issue == 0) {
            loadInput<K, Rows>(q, sf, a, sa, inputLock);
            asc_lock(PIPE_MTE2, scaleLock);
            nz(K / 64);
            asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)sb, (__gm__ int16_t *)(ws + block_idx * N * (K / 32)), K / 32,
                                 4, K / 64, N, 0, false);
            asc_unlock(PIPE_MTE2, scaleLock);
        }
        if (issue >= 1) {
            int group = issue - 1, slot = group % slots;
            auto b = (__cbuf__ Data *)(uintptr_t)(16 * K + slot * panelBytes);
#pragma unroll
            for (int i = 0; i < steps; ++i)
                multiply<K, slice, N, slots>(a, sa, b, sb, group * steps + i, i, inputLock, slot + 1, scaleLock);
        }
    }
    store<N, 3200, Rows>(y);
    asc_set_ctrl(asc_get_ctrl() & ~matrixLayout);
}

constexpr int stripe = 1280;
__simd_callee__ inline void readStripe(vector_float &value, __ubuf__ bfloat16_t *ptr, vector_bool mask) {
    vector_bfloat16_t raw;
    asc_loadalign_unpack(raw, ptr);
    asc_bfloat162float(value, raw, mask
#if __NPU_ARCH__ == 9201
                       ,
                       ASC_POSITION_EVEN
#endif
    );
}

// Preserve the trained residual combination order (0,3,1,2,post).
__simd_vf__ inline void mix(__ubuf__ bfloat16_t *residual, __ubuf__ bfloat16_t *x, __ubuf__ float *comb,
                            __ubuf__ float *post, __ubuf__ bfloat16_t *hidden) {
    auto mask = asc_create_mask_b32(PAT_ALL);
#pragma unroll 2
    for (int col = 0; col < stripe; col += 64) {
        vector_float first, second, third, fourth, current;
        readStripe(first, residual + col, mask);
        readStripe(second, residual + stripe + col, mask);
        readStripe(third, residual + 2 * stripe + col, mask);
        readStripe(fourth, residual + 3 * stripe + col, mask);
        readStripe(current, x + col, mask);
#pragma unroll 4
        for (int dst = 0; dst < 4; ++dst) {
            vector_float weight, sum;
            asc_loadalign_brc(weight, comb + dst);
            asc_mul(sum, first, weight, mask);
            asc_loadalign_brc(weight, comb + 12 + dst);
            asc_mula(sum, fourth, weight, mask);
            asc_loadalign_brc(weight, comb + 4 + dst);
            asc_mula(sum, second, weight, mask);
            asc_loadalign_brc(weight, comb + 8 + dst);
            asc_mula(sum, third, weight, mask);
            asc_loadalign_brc(weight, post + dst);
            asc_mula(sum, current, weight, mask);
            vector_bfloat16_t rounded;
            asc_float2bfloat16_rn(rounded, sum, mask, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t *)(hidden + dst * stripe + col), (vector_uint32_t &)rounded,
                                mask);
        }
    }
    asc_mem_bar(VST_VLD);
}

__vector__ __global__ __aicore__ void postAndQuantize(__gm__ bfloat16_t *x, __gm__ bfloat16_t *res,
                                                                       __gm__ float *post, __gm__ float *comb,
                                                                       __gm__ bfloat16_t *rows,
                                                                       __gm__ bfloat16_t *hidden, __gm__ Data *q,
                                                                       __gm__ uint8_t *sf) {
    reset_pipes();
    constexpr int width = 4 * stripe, stripeBytes = 2 * stripe;
    if (block_idx < Rows * 4) {
        int row = block_idx / 4, col = block_idx % 4 * stripe;
        int offset = row * 4 * width + col;
        auto residual = (__ubuf__ bfloat16_t *)0;
        auto current = (__ubuf__ bfloat16_t *)(4 * stripeBytes);
        auto result = (__ubuf__ bfloat16_t *)(5 * stripeBytes);
        auto weights = (__ubuf__ float *)(9 * stripeBytes);
        auto gate = weights + 16;
        copy_gm2ub_align(residual, res + offset, 4, stripeBytes, 0, 0, false, 0, width * 2, stripeBytes);
        copy_gm2ub_align(current, x + row * width + col, 1, stripeBytes, 0, 0, false, 0, 0, 0);
        copy_gm2ub_align(weights, comb + row * 16, 1, 64, 0, 0, false, 0, 0, 0);
        copy_gm2ub_align(gate, post + row * 4, 1, 16, 0, 0, false, 0, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        mix(residual, current, weights, gate, result);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ub2gm_align(hidden + offset, result, 4, stripeBytes, 0, width * 2, stripeBytes);
        asc_sync_pipe(PIPE_MTE3);
    } else {
        quantize<1024>(rows, q, sf, block_idx - Rows * 4);
    }
}
} // namespace dsv41::aot::engram
