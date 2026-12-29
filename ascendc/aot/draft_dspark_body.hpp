// SPDX-License-Identifier: Apache-2.0


template <typename T> inline __gm__ T *device(void *ptr) {
    return reinterpret_cast<__gm__ T *>(reinterpret_cast<uintptr_t>(ptr));
}

template <typename T> __aicore__ inline __ubuf__ T *tile(uintptr_t offset) {
    return reinterpret_cast<__ubuf__ T *>(offset);
}

template <typename T>
__aicore__ inline void loadTile(__ubuf__ T *dst, __gm__ T *src, int bytes, int rows = 1, int stride = 0,
                                uint8_t cache = 0) {
    copy_gm2ub_align(dst, src, rows, bytes, 0, 0, false, cache, stride, rows == 1 ? 0 : bytes);
}

template <typename T>
__aicore__ inline void storeTile(__gm__ T *dst, __ubuf__ T *src, int bytes, int rows = 1, int stride = 0) {
    copy_ub2gm_align(dst, src, rows, bytes, 0, stride, rows == 1 ? 0 : bytes);
}
__simd_vf__ inline void normalizeDraft(__ubuf__ bfloat16_t *hidden, __ubuf__ float *partial, float epsilon,
                                       int64_t firstColumn, __ubuf__ bfloat16_t *gamma,
                                       __ubuf__ bfloat16_t *normalized) {
    vector_bool active = asc_create_mask_b32(PAT_ALL);
#pragma unroll 2
    for (int32_t pair = 0; pair < 16; pair += 1) {
        vector_float headBits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&headBits, (__ubuf__ bfloat16_t *)(hidden + ((pair * 64))));
        vector_float head;
        asc_bfloat162float(head, *(vector_bfloat16_t *)&headBits, active);
        vector_float headSquare;
        asc_mul(headSquare, head, head, active);
        vector_float tailBits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&tailBits,
                             (__ubuf__ bfloat16_t *)(hidden + (((pair * 64) + 4096))));
        vector_float tail;
        asc_bfloat162float(tail, *(vector_bfloat16_t *)&tailBits, active);
        vector_float tailSquare;
        asc_mul(tailSquare, tail, tail, active);
        vector_float pairSquare;
        asc_add(pairSquare, headSquare, tailSquare, active);
        vector_float pairSum;
        asc_reduce_sum(pairSum, pairSquare, active);
        asc_storealign_1st(partial + pair, pairSum);
    }
#pragma unroll 2
    for (int32_t row = 16; row < 64; row += 1) {
        vector_float bodyBits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&bodyBits, (__ubuf__ bfloat16_t *)(hidden + ((row * 64))));
        vector_float body;
        asc_bfloat162float(body, *(vector_bfloat16_t *)&bodyBits, active);
        vector_float bodySquare;
        asc_mul(bodySquare, body, body, active);
        vector_float bodySum;
        asc_reduce_sum(bodySum, bodySquare, active);
        asc_storealign_1st(partial + row, bodySum);
    }
    asc_mem_bar(VST_VLD);
    vector_float parts;
    asc_loadalign(parts, partial);
    vector_float sum;
    asc_reduce_sum(sum, parts, active);
    vector_float total;
    asc_duplicate(total, sum, active);
    vector_float meanSquare;
    asc_mul_scalar(meanSquare, total, 1.95312503E-4f, active);
    vector_float variance;
    asc_add_scalar(variance, meanSquare, epsilon, active);
    vector_float reciprocalResidual;
    asc_duplicate_scalar(reciprocalResidual, 1.0f);
    vector_float reciprocal;
    asc_div(reciprocal, reciprocalResidual, variance, active);
    vector_float estimate;
    asc_sqrt(estimate, reciprocal, active);
    vector_float negHalfProduct;
    asc_mul_scalar(negHalfProduct, variance, -0.5f, active);
    vector_float correctionProduct;
    asc_mul(correctionProduct, negHalfProduct, estimate, active);
    vector_float correction;
    asc_duplicate_scalar(correction, 1.5f);
    asc_mula(correction, correctionProduct, estimate, active);
    vector_float refined;
    asc_mul(refined, estimate, correction, active);
    vector_float negVariance;
    asc_mul_scalar(negVariance, variance, -1.0f, active);
    asc_mula(reciprocalResidual, negVariance, reciprocal, active);
    vector_float negRefined;
    asc_mul_scalar(negRefined, refined, -1.0f, active);
    asc_mula(reciprocal, negRefined, refined, active);
    asc_mula(reciprocalResidual, variance, reciprocal, active);
    vector_float error;
    asc_mul(error, reciprocalResidual, refined, active);
    vector_float halfFactor;
    asc_duplicate_scalar(halfFactor, 0.5f);
    asc_mula(refined, error, halfFactor, active);
    vector_float zeros;
    asc_duplicate_scalar(zeros, 0.0f);
    vector_bool overflow;
    asc_gt_scalar(overflow, variance, 3.40282347E+38f, active);
    vector_float inverse;
    asc_select(inverse, zeros, refined, overflow);
#pragma unroll 4
    for (int32_t column = 0; column < 1024; column += 64) {
        vector_float inputBits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&inputBits,
                             (__ubuf__ bfloat16_t *)(hidden + (((firstColumn + ((int64_t)column))))));
        vector_float inputValue;
        asc_bfloat162float(inputValue, *(vector_bfloat16_t *)&inputBits, active);
        vector_float weightBits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&weightBits, (__ubuf__ bfloat16_t *)(gamma + column));
        vector_float weight;
        asc_bfloat162float(weight, *(vector_bfloat16_t *)&weightBits, active);
        vector_float scaled;
        asc_mul(scaled, inputValue, inverse, active);
        vector_float result;
        asc_mul(result, scaled, weight, active);
        vector_bfloat16_t rounded;
        asc_float2bfloat16_rn(rounded, result, active, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(normalized + column), *(vector_uint32_t *)&rounded, active);
    }
    asc_mem_bar(VST_VLD);
}

using mx::Data;
using mx::Scale;

// The TP8 mailbox carries a 16-bit generation tag alongside each BF16.
// Publish all five vectors and accept a row only when every tag matches.
__simd_vf__ inline void stampPayload(int16_t tag, __ubuf__ uint16_t *input, __ubuf__ uint16_t *output) {
    auto active = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t stamp;
    asc_duplicate_scalar(stamp, tag);
#pragma unroll 5
    for (int segment = 0; segment < 5; ++segment) {
        vector_uint16_t values, lo, hi;
        asc_loadalign(values, input + 128 * segment);
        asc_intlv(lo, hi, values, stamp);
        asc_storealign(output + 256 * segment, lo, active);
        asc_storealign(output + 256 * segment + 128, hi, active);
    }
}
__simd_vf__ inline void checkPayload(int16_t tag, __ubuf__ uint16_t *input, __ubuf__ uint16_t *output,
                                     __ubuf__ uint16_t *status) {
    auto active = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t stamp, mismatch, error;
    asc_duplicate_scalar(stamp, tag);
    asc_duplicate_scalar(mismatch, 0);
#pragma unroll 5
    for (int segment = 0; segment < 5; ++segment) {
        vector_uint16_t lo, hi, values, tags, delta, next;
        asc_loadalign(lo, input + 256 * segment);
        asc_loadalign(hi, input + 256 * segment + 128);
        asc_deintlv(values, tags, lo, hi);
        asc_xor(delta, tags, stamp, active);
        asc_or(next, mismatch, delta, active);
        asc_storealign(output + 128 * segment, values, active);
        mismatch = next;
    }
    asc_reduce_max(error, mismatch, active);
    asc_storealign_1st(status, error);
}

__aicore__ inline void exchange(int lane, int64_t rank, __gm__ bfloat16_t *out, __gm__ bfloat16_t *dst,
                                __gm__ uint8_t *inbox) {
    constexpr int Ranks = 8, Columns = 640;
    constexpr int RowBytes = Columns * sizeof(bfloat16_t);
    constexpr int MessageBytes = 2 * RowBytes;
    // OPT62 primes the 6x640 bank during window registration. Keep FC independent.
    constexpr int EpochBase = 3 * 1024 * 1024, MailboxBase = EpochBase + 4096, CacheLine = 64;
    // Index epochs and packets by physical slot so 6- and 8-row calls can alternate.
    constexpr int Capacity = 8;
    constexpr int RoundBytes = Ranks * Capacity * MessageBytes;
    static_assert(MailboxBase + 2 * RoundBytes <= 4 * 1024 * 1024);
    const int token = lane % Tokens;
    const int peer = (lane / Tokens + rank) & (Ranks - 1);
    auto send = tile<bfloat16_t>(0);
    auto recv = tile<bfloat16_t>(RowBytes);
    auto stamped = tile<uint16_t>(MessageBytes);
    auto incoming = tile<uint16_t>(2 * MessageBytes);
    auto status = tile<uint16_t>(3 * MessageBytes);
    auto destination = dst + (token * Ranks + peer) * Columns;
    asc_lock(PIPE_MTE2, 0);
    loadTile(send, out + token * Columns, RowBytes);
    asc_unlock(PIPE_MTE2, 0);
    if (peer == rank) {
        asc_lock(PIPE_MTE3, 0);
        storeTile(destination, send, RowBytes);
        asc_unlock(PIPE_MTE3, 0);
    } else {
        auto counter = (__gm__ uint64_t *)(inbox + EpochBase + (token * Ranks + lane / Tokens) * CacheLine);
        uint64_t epoch = asc_load_dev(counter);
        uint64_t remote = asc_load_dev((__gm__ uint64_t *)inbox + peer);
        const uint64_t roundBase = MailboxBase + (epoch & 1) * RoundBytes;
        const int16_t tag = (epoch >> 1) + 1;
        auto target = (__gm__ uint32_t *)(remote + roundBase + (rank * Capacity + token) * MessageBytes);
        auto source = (__gm__ uint32_t *)(inbox + roundBase + (peer * Capacity + token) * MessageBytes);
        asc_lock(PIPE_V, 0);
        asc_lock(PIPE_V, 2);
        stampPayload(tag, (__ubuf__ uint16_t *)send, stamped);
        asc_unlock(PIPE_V, 2);
        asc_unlock(PIPE_V, 0);
        asc_lock(PIPE_MTE3, 2);
        copy_ub2gm_align(target, (__ubuf__ uint32_t *)stamped, 1, MessageBytes, 4, 0, 0);
        asc_unlock(PIPE_MTE3, 2);
        uint16_t mismatch;
        do {
            asc_lock(PIPE_MTE2, 3);
            loadTile((__ubuf__ uint32_t *)incoming, source, MessageBytes, 1, 0, 4);
            asc_unlock(PIPE_MTE2, 3);
            asc_lock(PIPE_V, 3);
            asc_lock(PIPE_V, 1);
            asc_lock(PIPE_V, 4);
            checkPayload(tag, incoming, (__ubuf__ uint16_t *)recv, status);
            asc_unlock(PIPE_V, 4);
            asc_unlock(PIPE_V, 1);
            asc_unlock(PIPE_V, 3);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID3);
            asc_sync_data_barrier(mem_dsb_t::DSB_UB);
            asc_lock(PIPE_S, 4);
            mismatch = status[0];
            asc_unlock(PIPE_S, 4);
        } while (mismatch != 0);
        asc_lock(PIPE_MTE3, 1);
        storeTile(destination, recv, RowBytes);
        asc_unlock(PIPE_MTE3, 1);
        asc_store_dev(counter, epoch + 1);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }
    asc_sync_pipe(PIPE_MTE3);
}

// FC streams four circular L1 panels through double-buffered L0.
__aicore__ inline void fullyConnected(__gm__ Data *q, __gm__ uint8_t *scales, __gm__ uint8_t *w,
                                      __gm__ uint8_t *ws, __gm__ bfloat16_t *out) {
    constexpr int K = 15360, N = 32, Slice = 640, Panel = Slice * N, Slots = 4;
    constexpr int ScaleBase = K * 16 + Slots * Panel;
    auto a = (__cbuf__ Data *)0;
    auto sa = (__cbuf__ Scale *)ScaleBase;
    auto sb = (__cbuf__ Scale *)(ScaleBase + 16 * K / 32);
    mx::loadInput<K, Tokens>(q, scales, a, sa, 5);
    asc_lock(PIPE_MTE2, 6);
    mx::nz(K / 64);
    asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)sb, (__gm__ int16_t *)(ws + block_idx * N * K / 32), K / 32, 0,
                         K / 64, N, 0, false);
    asc_unlock(PIPE_MTE2, 6);
    for (int step = 0; step < K / Slice; ++step) {
        int slot = step % Slots;
        auto b = (__cbuf__ Data *)(uintptr_t)(K * 16 + slot * Panel);
        asc_lock(PIPE_MTE2, slot + 1);
        asc_set_gm2l1_loop_size(1, 1);
        asc_set_gm2l1_loop1_stride(0, 0);
        asc_set_gm2l1_loop2_stride(0, 0);
        asc_set_gm2l1_pad(0);
        asc_copy_gm2l1_align((__cbuf__ uint8_t *)b, w + (block_idx * (K / Slice) + step) * Panel, 1, Panel, 0, 0,
                             false, 4, 0, Panel);
        asc_set_gm2l1_loop_size(1, 1);
        asc_set_gm2l1_loop1_stride(0, 0);
        asc_set_gm2l1_loop2_stride(0, 0);
        asc_set_gm2l1_pad(0);
        asc_unlock(PIPE_MTE2, slot + 1);
        mx::multiply<K, Slice, N, Slots>(a, sa, b, sb, step, 0, 5, slot + 1, 6);
    }
    mx::store<N, 640, Tokens>(out);
}

// FC overlaps the KV weight DMA with the all-gather. M10 starts with
// a complete input and needs only the quantized activation barrier.
template <int N, bool WithFC>
__aicore__ __forceinline__ void
context(__gm__ fp8_e4m3fn_t *q, __gm__ uint8_t *scales, __gm__ uint8_t *w, __gm__ uint8_t *ws,
        __gm__ bfloat16_t *out, __gm__ bfloat16_t *dst, __gm__ uint8_t *inbox, int64_t rank,
        __gm__ bfloat16_t *gamma, __gm__ bfloat16_t *norm, __gm__ fp8_e4m3fn_t *cq, __gm__ uint8_t *cs,
        __gm__ uint8_t *cw, __gm__ uint8_t *cws, __gm__ bfloat16_t *kv, float eps) {

    reset_pipes();
    constexpr int K = 5120, Slice = 640, Columns = 1536;
    if ASCEND_IS_AIC {
        if constexpr (WithFC) {
            if (block_idx < 20)
                fullyConnected(q, scales, w, ws, out);
            ffts_cross_core_sync(PIPE_FIX, get_ffts_config(7, 0));
            asc_sync_block_wait(PIPE_FIX, 7);
            ffts_cross_core_sync(PIPE_FIX, get_ffts_config(7, 2));
            asc_sync();
        }
        constexpr int WeightBase = WithFC ? 0 : 16 * (K + K / 32);
        constexpr int InputBase = WithFC ? N * (K + K / 32) : 0;
        constexpr int InputLock = WithFC ? 3 : 1;
        auto a = (__cbuf__ Data *)InputBase;
        auto sa = (__cbuf__ Scale *)(InputBase + 16 * K);
        auto b = (__cbuf__ Data *)WeightBase;
        auto sb = (__cbuf__ Scale *)(WeightBase + N * K);
        mx::nz(N);
        asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)b, (__gm__ int8_t *)cw + block_idx * N * K, K, 4, N, K, 0, false);
        mx::nz(K / 64);
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)sb, (__gm__ int16_t *)(cws + block_idx * N * (K / 32)), K / 32, 4,
                             K / 64, N, 0, false);
        if constexpr (WithFC) {
            asc_sync();
            asc_sync_block_wait(PIPE_S, 0);
            ffts_cross_core_sync(PIPE_FIX, get_ffts_config(1, 0));
            asc_sync_block_wait(PIPE_S, 1);
            ffts_cross_core_sync(PIPE_FIX, get_ffts_config(2, 2));
        }
        asc_sync_block_wait(PIPE_MTE2, 8);
        mx::loadInput<K, Tokens>(cq, cs, a, sa, InputLock);
#pragma unroll 8
        for (int step = 0; step < K / Slice; ++step)
            mx::multiply<K, Slice, N, 0>(a, sa, b, sb, step, step, InputLock, 0, 0);
        mx::store<N, Columns, Tokens>(kv);
    }
    if ASCEND_IS_AIV {
        if constexpr (WithFC)
            asc_sync_block_wait(PIPE_MTE2, 7);
        int lane = block_idx * 2 + asc_get_sub_block_id();
        if constexpr (WithFC) {
            // Visit peers in the same token order on both ends, including the 24-cube grid.
            constexpr int Lanes = 2 * (Columns / N);
            for (int task = lane; task < Tokens * 8; task += Lanes)
                exchange((task % 8) * Tokens + task / 8, rank, out, dst, inbox);
            asc_sync();
            asc_sync();
            ffts_cross_core_sync(PIPE_MTE3, get_ffts_config(0, 2));
            ffts_cross_core_sync(PIPE_MTE3, get_ffts_config(1, 0));
            asc_sync_block_wait(PIPE_S, 1);
            asc_sync_block_wait(PIPE_S, 2);
        }
        constexpr int Chunk = 1024, Chunks = K / Chunk;
        if (lane < Chunks * Tokens) {
            auto ctrl = asc_get_ctrl();
            asc_set_ctrl(ctrl & ~((1ULL << 60) | (1ULL << 48)));
            auto hidden = tile<bfloat16_t>(0);
            auto normalized = tile<bfloat16_t>(K * 2);
            auto weights = tile<bfloat16_t>((K + Chunk) * 2);
            constexpr int PartialBase = (K + 2 * Chunk) * 2;
            auto partial = tile<float>(PartialBase);
            auto quantized = tile<Data>(PartialBase + 256);
            auto scale = tile<uint8_t>(PartialBase + 256 + Chunk);
            int offset = lane % Chunks * Chunk;
            loadTile(hidden, dst + lane / Chunks * K, K * 2);
            loadTile(weights, gamma + offset, Chunk * 2);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            normalizeDraft(hidden, partial, eps, offset, weights, normalized);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            storeTile(norm + lane * Chunk, normalized, Chunk * 2);
            mx::encode<Chunk>(normalized, quantized, scale);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            storeTile(cq + lane * Chunk, quantized, Chunk);
            storeTile(cs + lane * (Chunk / 32), scale, Chunk / 32);
            asc_sync_pipe(PIPE_MTE3);
            asc_set_ctrl(ctrl);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, get_ffts_config(8, 0));
        asc_sync_block_wait(PIPE_MTE3, 8);
        ffts_cross_core_sync(PIPE_MTE3, get_ffts_config(8, 2));
    }
}

template <int Head>
__simd_callee__ __forceinline__ void collapseOne(vector_float head0, vector_float head1, vector_float head2,
                                                 vector_float head3, vector_float update, __ubuf__ float *comb,
                                                 __ubuf__ float *post, __ubuf__ float *pre, vector_bool active,
                                                 vector_float &weighted) {
    vector_float weightA;
    asc_loadalign_brc(weightA, comb + Head);
    vector_float mix;
    asc_mul(mix, head0, weightA, active);
    vector_float weightD;
    asc_loadalign_brc(weightD, comb + 12 + Head);
    asc_mula(mix, head3, weightD, active);
    vector_float weightB;
    asc_loadalign_brc(weightB, comb + 4 + Head);
    asc_mula(mix, head1, weightB, active);
    vector_float weightC;
    asc_loadalign_brc(weightC, comb + 8 + Head);
    asc_mula(mix, head2, weightC, active);
    vector_float postScale;
    asc_loadalign_brc(postScale, post + Head);
    asc_mula(mix, update, postScale, active);
    vector_bfloat16_t rounded;
    asc_float2bfloat16_rn(rounded, mix, active, ASC_POSITION_EVEN);
    vector_float restored;
    asc_bfloat162float(restored, *(vector_bfloat16_t *)&rounded, active);
    vector_float preScale;
    asc_loadalign_brc(preScale, pre + Head);

    asc_mul(weighted, restored, preScale, active);
}

__simd_vf__ inline void collapsePost(__ubuf__ bfloat16_t *residual, __ubuf__ bfloat16_t *hidden,
                                     __ubuf__ float *comb, __ubuf__ float *post, __ubuf__ float *pre,
                                     __ubuf__ bfloat16_t *output) {
    vector_bool active = asc_create_mask_b32(PAT_ALL);
#pragma unroll 2
    for (int32_t column = 0; column < 512; column += 64) {
        vector_float head0Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head0Bits, (__ubuf__ bfloat16_t *)(residual + column));
        vector_float head0;
        asc_bfloat162float(head0, *(vector_bfloat16_t *)&head0Bits, active);
        vector_float head1Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head1Bits,
                             (__ubuf__ bfloat16_t *)(residual + ((column + 512))));
        vector_float head1;
        asc_bfloat162float(head1, *(vector_bfloat16_t *)&head1Bits, active);
        vector_float head2Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head2Bits,
                             (__ubuf__ bfloat16_t *)(residual + ((column + 1024))));
        vector_float head2;
        asc_bfloat162float(head2, *(vector_bfloat16_t *)&head2Bits, active);
        vector_float head3Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head3Bits,
                             (__ubuf__ bfloat16_t *)(residual + ((column + 1536))));
        vector_float head3;
        asc_bfloat162float(head3, *(vector_bfloat16_t *)&head3Bits, active);
        vector_float hiddenBits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&hiddenBits, (__ubuf__ bfloat16_t *)(hidden + column));
        vector_float update;
        asc_bfloat162float(update, *(vector_bfloat16_t *)&hiddenBits, active);
        vector_float weighted0;
        collapseOne<0>(head0, head1, head2, head3, update, comb, post, pre, active, weighted0);
        vector_float weighted1;
        collapseOne<1>(head0, head1, head2, head3, update, comb, post, pre, active, weighted1);
        vector_float weighted2;
        collapseOne<2>(head0, head1, head2, head3, update, comb, post, pre, active, weighted2);
        vector_float weighted3;
        collapseOne<3>(head0, head1, head2, head3, update, comb, post, pre, active, weighted3);
        vector_float even;
        asc_add(even, weighted0, weighted2, active);
        vector_float odd;
        asc_add(odd, weighted1, weighted3, active);
        vector_float sum;
        asc_add(sum, even, odd, active);
        vector_uint32_t &sumBits = (vector_uint32_t &)sum;
        vector_bool negativeZero;
        asc_eq_scalar(negativeZero, sumBits, -2147483648, active);
        vector_float zero;
        asc_duplicate_scalar(zero, 0.0f);
        vector_float canonical;
        asc_select(canonical, zero, sum, negativeZero);
        vector_bfloat16_t roundedSum;
        asc_float2bfloat16_rn(roundedSum, canonical, active, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(output + column), *(vector_uint32_t *)&roundedSum, active);
    }
    asc_mem_bar(VST_VLD);
}
__simd_vf__ inline void averageHeads(__ubuf__ bfloat16_t *residual, __ubuf__ bfloat16_t *output) {
    vector_bool active = asc_create_mask_b32(PAT_ALL);
#pragma unroll 2
    for (int32_t column = 0; column < 512; column += 64) {
        vector_float head0Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head0Bits, (__ubuf__ bfloat16_t *)(residual + column));
        vector_float head0;
        asc_bfloat162float(head0, *(vector_bfloat16_t *)&head0Bits, active);
        vector_float head1Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head1Bits,
                             (__ubuf__ bfloat16_t *)(residual + ((column + 512))));
        vector_float head1;
        asc_bfloat162float(head1, *(vector_bfloat16_t *)&head1Bits, active);
        vector_float head2Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head2Bits,
                             (__ubuf__ bfloat16_t *)(residual + ((column + 1024))));
        vector_float head2;
        asc_bfloat162float(head2, *(vector_bfloat16_t *)&head2Bits, active);
        vector_float head3Bits;
        asc_loadalign_unpack(*(vector_bfloat16_t *)&head3Bits,
                             (__ubuf__ bfloat16_t *)(residual + ((column + 1536))));
        vector_float head3;
        asc_bfloat162float(head3, *(vector_bfloat16_t *)&head3Bits, active);
        vector_float even;
        asc_add(even, head0, head2, active);
        vector_float odd;
        asc_add(odd, head1, head3, active);
        vector_float sum;
        asc_add(sum, even, odd, active);
        vector_float zero;
        asc_duplicate_scalar(zero, 0.0f);
        vector_float canonical;
        asc_add(canonical, sum, zero, active);
        vector_float mean;
        asc_mul_scalar(mean, canonical, 0.25f, active);
        vector_bfloat16_t rounded;
        asc_float2bfloat16_rn(rounded, mean, active, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(output + column), *(vector_uint32_t *)&rounded, active);
    }
}

// Ten workers per token. M9 also collapses three four-head side inputs.
template <bool WithMeans>
__aicore__ __forceinline__ void tail(__gm__ bfloat16_t *x, __gm__ bfloat16_t *res, __gm__ float *post,
                                     __gm__ float *comb, __gm__ float *pre, __gm__ bfloat16_t *output,
                                     __gm__ bfloat16_t *a, __gm__ bfloat16_t *b, __gm__ bfloat16_t *c0,
                                     __gm__ bfloat16_t *u, __gm__ bfloat16_t *v, __gm__ bfloat16_t *w) {
    reset_pipes();
    constexpr int Width = 5120, Stripe = 512, Workers = Width / Stripe, Bytes = 2 * Stripe;
    int token = block_idx / Workers;
    int column = block_idx % Workers * Stripe;
    int src = token * 4 * Width + column;
    int dst = token * Width + column;
    auto residual = tile<bfloat16_t>(0);
    auto hidden = tile<bfloat16_t>(4 * Bytes);
    auto result = tile<bfloat16_t>(5 * Bytes);
    auto matrix = tile<float>(6 * Bytes);
    auto postWeight = tile<float>(6 * Bytes + 64);
    auto preWeight = tile<float>(6 * Bytes + 96);
    constexpr int SideBase = 6 * Bytes + 128;
    auto sideA = tile<bfloat16_t>(SideBase);
    auto sideB = tile<bfloat16_t>(SideBase + 4 * Bytes);
    auto sideC = tile<bfloat16_t>(SideBase + 8 * Bytes);
    if constexpr (WithMeans) {
        loadTile(sideA, a + src, Bytes, 4, 2 * Width);
        loadTile(sideB, b + src, Bytes, 4, 2 * Width);
        loadTile(sideC, c0 + src, Bytes, 4, 2 * Width);
    }
    loadTile(residual, res + src, Bytes, 4, 2 * Width);
    loadTile(hidden, x + dst, Bytes);
    loadTile(matrix, comb + token * 16, 64);
    loadTile(postWeight, post + token * 4, 16);
    loadTile(preWeight, pre + token * 4, 16);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    collapsePost(residual, hidden, matrix, postWeight, preWeight, result);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    storeTile(output + dst, result, Bytes);
    if constexpr (WithMeans) {
        auto meanA = tile<bfloat16_t>(SideBase + 12 * Bytes);
        auto meanB = tile<bfloat16_t>(SideBase + 13 * Bytes);
        auto meanC = tile<bfloat16_t>(SideBase + 14 * Bytes);
        averageHeads(sideA, meanA);
        averageHeads(sideB, meanB);
        averageHeads(sideC, meanC);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        storeTile(u + dst, meanA, Bytes);
        storeTile(v + dst, meanB, Bytes);
        storeTile(w + dst, meanC, Bytes);
    }
    asc_sync_pipe(PIPE_MTE3);
}

template <int N>
__global__ __aicore__ __schedmode__(1) void fcContext(
    __gm__ fp8_e4m3fn_t *q, __gm__ uint8_t *scales, __gm__ uint8_t *w, __gm__ uint8_t *ws, __gm__ bfloat16_t *out,
    __gm__ bfloat16_t *dst, __gm__ uint8_t *inbox, int64_t rank, __gm__ bfloat16_t *gamma, __gm__ bfloat16_t *norm,
    __gm__ fp8_e4m3fn_t *cq, __gm__ uint8_t *cs, __gm__ uint8_t *cw, __gm__ uint8_t *cws, __gm__ bfloat16_t *kv,
    float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    context<N, true>(q, scales, w, ws, out, dst, inbox, rank, gamma, norm, cq, cs, cw, cws, kv, eps);
}
