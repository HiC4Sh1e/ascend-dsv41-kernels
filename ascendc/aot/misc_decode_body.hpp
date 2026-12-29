#include "decode_vectors.hpp"
#include "mx.hpp"

namespace dsv41::aot::decode {
using namespace mx;
#ifdef DSV41_VERIFY_EIGHT_ROWS
constexpr int Tokens = 8;
#else
constexpr int Tokens = 6;
#endif
constexpr int blocksPerPage = 128, unitsPerRecord = 17, bytesPerUnit = 32;

template <class T> __aicore__ inline int64_t slotAt(__gm__ T *slots, int row) {
    if constexpr (sizeof(T) == 8)
        return (int64_t)asc_load_dev((__gm__ uint64_t *)(slots + row));
    else
        return asc_load_dev(slots + row);
}
// Order only the producer and consumer of the current stripe.
// The two inter-core rendezvous below still cover the whole grid.
__aicore__ inline void waitForInput() {
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
__aicore__ inline void waitForVector() {
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
}
template <class T> __aicore__ inline void fetch(__ubuf__ T *dst, __gm__ T *src, int bytes) {
    copy_gm2ub_align(dst, src, 1, bytes, 0, 0, false, 0, 0, 0);
}
__aicore__ inline void publish(__gm__ uint8_t *cache, int64_t slot, int64_t gap, __ubuf__ uint8_t *record) {
    int64_t unit = slot * unitsPerRecord + slot / blocksPerPage * gap;
    copy_ub2gm_align(cache + unit * bytesPerUnit, record, 1, unitsPerRecord * bytesPerUnit, 0, 0, 0);
}

// Each token fans out to three independent layer caches. A negative position
// indexes from the end of the trig table, while a negative slot disables writes.
template <class Index>
__vector__ __global__ __aicore__ void
cacheThree(__gm__ BF *kv, __gm__ BF *gammaA, __gm__ BF *gammaB, __gm__ BF *gammaC, __gm__ float *cosine,
           int64_t positionsCount, __gm__ float *sine, int64_t sineCount, __gm__ int64_t *positions,
           __gm__ Index *slotsA, __gm__ Index *slotsB, __gm__ Index *slotsC, __gm__ uint8_t *cacheA, int64_t countA,
           __gm__ uint8_t *cacheB, int64_t countB, __gm__ uint8_t *cacheC, int64_t countC, int64_t gapA,
           int64_t gapB, int64_t gapC, float eps) {
    reset_pipes();
    auto ctrl = asc_get_ctrl();
    asc_set_ctrl(ctrl & ~(1ULL << 48));
    int row = block_idx / 3, layer = block_idx % 3;
    auto gamma = (__ubuf__ BF *)1024;
    int64_t slot, count, gap;
    __gm__ uint8_t *cache;
    if (layer == 0) {
        slot = slotAt(slotsA, row);
        count = countA;
        gap = gapA;
        cache = cacheA;
        fetch(gamma, gammaA, 1024);
    } else if (layer == 1) {
        slot = slotAt(slotsB, row);
        count = countB;
        gap = gapB;
        cache = cacheB;
        fetch(gamma, gammaB, 1024);
    } else {
        slot = slotAt(slotsC, row);
        count = countC;
        gap = gapC;
        cache = cacheC;
        fetch(gamma, gammaC, 1024);
    }
    int64_t pages = (count + gap) / (blocksPerPage * unitsPerRecord + gap);
    if (slot >= 0 && slot < pages * blocksPerPage) {
        auto pos = slotAt(positions, row);
        if (pos < 0)
            pos += positionsCount;
        if (pos < 0 || pos >= positionsCount)
            pos = 0;
        auto input = (__ubuf__ BF *)0;
        auto cosRow = (__ubuf__ float *)2048;
        auto sinRow = (__ubuf__ float *)2560;
        auto scratch = (__ubuf__ float *)3072;
        auto record = (__ubuf__ uint8_t *)5376;
        auto inverse = (__ubuf__ uint16_t *)5952;
        auto scales = (__ubuf__ uint16_t *)6080;
        auto partials = (__ubuf__ float *)6592;
        fetch(input, kv + block_idx * 512, 1024);
        fetch(cosRow, cosine + pos * 64, 256);
        asc_lock(PIPE_MTE2, 3);
        fetch(sinRow, sine + pos * 64, 256);
        asc_unlock(PIPE_MTE2, 3);
        asc_lock(PIPE_V, 3);
        asc_lock(PIPE_V, 4);
        swaRow(input, partials, eps, gamma, scratch, cosRow, sinRow, scales, inverse, record,
               (__ubuf__ uint16_t *)record);
        asc_unlock(PIPE_V, 4);
        asc_unlock(PIPE_V, 3);
        asc_lock(PIPE_MTE3, 4);
        publish(cache, slot, gap, record);
        asc_unlock(PIPE_MTE3, 4);
        asc_sync_pipe(PIPE_MTE3);
    }
    asc_set_ctrl(ctrl);
}

// Split K across two adjacent cubes. Each consumes a 2560-wide half
// and publishes six 112-column partials into a separate scratch plane.
template <int ScaleRows>
__aicore__ inline void splitProjection(__gm__ Data *x, __gm__ uint8_t *sf, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                                       __gm__ float *scratch) {
    constexpr int K = 2560, N = 112, panelBytes = N * 512, slots = 5;
    int split = block_idx % 2, column = block_idx / 2 * N;
    auto a = (__cbuf__ Data *)0;
    auto sa = (__cbuf__ Scale *)(16 * K);
    auto sb = (__cbuf__ Scale *)(42496 + slots * panelBytes);
    nz(16);
    asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)a, (__gm__ int8_t *)(x + split * K), 5120, 0, Tokens, K, 0, false);
    asc_lock(PIPE_MTE2, 1);
    nz(40);
    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t *)sa, (__gm__ int16_t *)(sf + split * ScaleRows * 80), 2 * ScaleRows, 0,
                         40, Tokens, 0, false);
    asc_unlock(PIPE_MTE2, 1);
    asc_lock(PIPE_MTE2, 7);
    nz(40);
    asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)sb, (__gm__ int16_t *)(ws + block_idx * N * 80), 80, 4, 40, N, 0,
                         false);
    asc_unlock(PIPE_MTE2, 7);
#pragma unroll 5
    for (int panel = 0; panel < slots; ++panel) {
        auto b = (__cbuf__ Data *)(uintptr_t)(42496 + panel * panelBytes);
        asc_lock(PIPE_MTE2, 2 + panel);
        asc_copy_gm2l1_align((__cbuf__ uint8_t *)b, w + (block_idx * slots + panel) * panelBytes, 1, panelBytes, 0,
                             0, false, 4, 0, panelBytes);
        asc_unlock(PIPE_MTE2, 2 + panel);
#pragma unroll 2
        for (int part = 0; part < 2; ++part)
            multiply<K, 256, N, slots>(a, sa, b, sb, 2 * panel + part, part, 1, panel + 2, 7);
    }
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    dsv41::aot::asc_copy_l0c2gm(scratch + split * Tokens * 1792 + column, (__cc__ float *)0, N, Tokens, 1792, 16, 0, 0, 3,
                               QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
}

__aicore__ inline void indexWeights(__gm__ BF *hidden, __gm__ BF *weight, __gm__ float *partial) {
    int row = block_idx / 2, halfTile = block_idx % 2;
    auto a = (__cbuf__ BF *)338432;
    auto b = (__cbuf__ BF *)348672;
    auto left = (__ca__ BF *)8192;
    auto right = (__cb__ BF *)57344;
    auto acc = (__cc__ float *)7168;
    asc_lock(PIPE_MTE2, 12);
    nz(16);
    asc_copy_gm2l1_nd2nz(a, hidden + row * 320, 10240, 0, Tokens, 320, 0, false);
    asc_unlock(PIPE_MTE2, 12);
    asc_lock(PIPE_MTE2, 13);
    asc_copy_gm2l1_align(b, weight + row * 10240 + halfTile * 256, 20, 512, 0, 0, false, 4, 1024, 512);
    asc_unlock(PIPE_MTE2, 13);
#pragma unroll 2
    for (int part = 0; part < 2; ++part) {
        asc_lock(PIPE_MTE1, 14);
        asc_lock(PIPE_MTE1, 12);
        asc_copy_l12l0a(left, a, 0, part * 10, 1, 10, 1, 1);
        asc_unlock(PIPE_MTE1, 12);
        asc_unlock(PIPE_MTE1, 14);
        asc_lock(PIPE_MTE1, 15);
        asc_lock(PIPE_MTE1, 13);
        asc_copy_l12l0b(right, b, 0, part * 10, 1, 10, 1, 1);
        asc_unlock(PIPE_MTE1, 13);
        asc_unlock(PIPE_MTE1, 15);
        asc_lock(PIPE_M, 14);
        asc_lock(PIPE_M, 15);
        asc_mmad(acc, left, right, 16, 160, 16, part ? 3 : 2, true, false, part == 0);
        asc_unlock(PIPE_M, 15);
        asc_unlock(PIPE_M, 14);
    }
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    dsv41::aot::asc_copy_l0c2gm(partial + row * Tokens * 32 + halfTile * 16, acc, 16, Tokens, 32, 16, 0, 0, 3,
                               QuantMode_t::NoQuant, 0, false, true, 0, 0, false, 0, false, false, false, false);
}

template <bool Query>
__aicore__ inline void projectHead(__cbuf__ Data *a, __cbuf__ Scale *sa, __cbuf__ Data *b, __cbuf__ Scale *sb) {
    constexpr int event = Query ? 17 : 0, accBase = Query ? 0 : 8192;
#pragma unroll 5
    for (int step = 0; step < 5; ++step)
        multiply<1280, 256, 128, 0, accBase, Query>(a, sa, b, sb, step, step, 1, 0, Query ? 3 : 0);
    asc_sync_intra_wait(PIPE_FIX, event);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    dsv41::aot::asc_copy_l0c2ub((__ubuf__ BF *)(Query ? 4096 : 0), (__cc__ float *)accBase, 128, 16, 128, 16, 0,
                               Query, 0, 3, QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false,
                               false, false);
    asc_sync_intra_arrive(PIPE_FIX, event);
}

__aicore__ inline void loadHead(__cbuf__ Data *b, __cbuf__ Scale *sb, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                                bool lock) {
    constexpr int bytes = 128 * 1280;
    asc_copy_gm2l1_align((__cbuf__ uint8_t *)b, w + block_idx * bytes, 1, bytes, 0, 0, false, 4, 0, bytes);
    if (lock)
        asc_lock(PIPE_MTE2, 3);
    nz(20);
    asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)sb, (__gm__ int16_t *)(ws + block_idx * 5120), 40, 4, 20, 128, 0,
                         false);
    if (lock)
        asc_unlock(PIPE_MTE2, 3);
}

__aicore__ inline void finishHeads(__gm__ Data *q, __gm__ uint8_t *pad, __gm__ uint8_t *iq, __gm__ uint8_t *is,
                                   __gm__ uint8_t *qb, __gm__ uint8_t *qs) {
    auto a = (__cbuf__ Data *)0;
    auto sa = (__cbuf__ Scale *)20480;
    auto b = (__cbuf__ Data *)21504;
    auto sb = (__cbuf__ Scale *)185344;
    auto index = (__cbuf__ Data *)190464;
    auto indexScale = (__cbuf__ Scale *)354304;
    loadHead(index, indexScale, iq, is, false);
    asc_sync_block_wait(PIPE_S, 9);
    nz(16);
    asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)a, (__gm__ int8_t *)q, 1280, 0, Tokens, 1280, 0, false);
    asc_lock(PIPE_MTE2, 1);
    nz(20);
    asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)sa, (__gm__ int16_t *)pad, 64, 0, 20, Tokens, 0, false);
    asc_unlock(PIPE_MTE2, 1);
    loadHead(b, sb, qb, qs, true);
    projectHead<false>(a, sa, index, indexScale);
    projectHead<true>(a, sa, b, sb);
    asc_sync_intra_wait(PIPE_FIX, 0);
    asc_sync_intra_wait(PIPE_FIX, 16);
    asc_sync_intra_wait(PIPE_FIX, 1);
    asc_sync_intra_wait(PIPE_FIX, 17);
}

template <int Rows>
__global__ __aicore__ __schedmode__(1) void prelude(
    __gm__ Data *x, __gm__ uint8_t *sf, __gm__ uint8_t *projection, __gm__ uint8_t *projectionScale,
    __gm__ BF *qGamma, __gm__ BF *kvGamma, __gm__ uint8_t *qb, __gm__ uint8_t *qbScale, __gm__ float *cosine,
    __gm__ float *sine, __gm__ int64_t *slots, __gm__ uint8_t *cache, int64_t capacity, __gm__ float *scratch,
    __gm__ uint8_t *padded, __gm__ Data *query, __gm__ uint8_t *qScale, __gm__ BF *qNorm, __gm__ BF *out,
    int64_t gap, float qEps, float kvEps, __gm__ BF *hidden, __gm__ uint8_t *iq, __gm__ uint8_t *iqScale,
    __gm__ BF *iw, __gm__ float *partial, __gm__ uint8_t *keys, __gm__ uint8_t *keyScale, __gm__ float *scores) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    reset_pipes();
    if ASCEND_IS_AIC {
        splitProjection<Rows>(x, sf, projection, projectionScale, scratch);
        indexWeights(hidden, iw, partial);
        ffts_cross_core_sync(PIPE_FIX, get_ffts_config(8, 0));
        asc_sync_block_wait(PIPE_FIX, 8);
        ffts_cross_core_sync(PIPE_FIX, get_ffts_config(8, 2));
        asc_sync();
        finishHeads(query, padded, iq, iqScale, qb, qbScale);
    }
    if ASCEND_IS_AIV {
        asc_sync_intra_arrive(PIPE_V, 1);
        asc_sync_intra_arrive(PIPE_V, 0);
        int row = block_idx;
        bool first = asc_get_sub_block_id() == 0, rotate = row % 4 == 3;
        auto ctrl = asc_get_ctrl();
        asc_set_ctrl(ctrl & ~((1ULL << 60) | (1ULL << 48)));
        auto cosRows = (__ubuf__ float *)8192;
        auto sinRows = (__ubuf__ float *)10240;
        auto gammaQ = (__ubuf__ BF *)14848;
        auto gammaKV = (__ubuf__ BF *)29696;
        auto cosKV = (__ubuf__ float *)30720;
        auto sinKV = (__ubuf__ float *)31232;
        if (first || rotate) {
            fetch(cosRows, cosine, Tokens * 256);
            fetch(sinRows, sine, Tokens * 256);
        }
        if (first && row < Tokens)
            fetch(gammaQ, qGamma, 2560);
        if (!first && row < Tokens) {
            fetch(gammaKV, kvGamma, 1024);
            fetch(cosKV, cosine + row * 64, 256);
            fetch(sinKV, sine + row * 64, 256);
        }
        asc_sync();
        asc_sync_block_wait(PIPE_S, 8);
        auto left = scratch + row * 1792;
        auto right = left + Tokens * 1792;
        if (first && row < Tokens) {
            auto lhs = (__ubuf__ float *)17408;
            auto rhs = (__ubuf__ float *)22528;
            auto bytes = (__ubuf__ uint8_t *)27648;
            auto scales = (__ubuf__ uint8_t *)29312;
            fetch(lhs, left, 5120);
            fetch(rhs, right, 5120);
            waitForInput();
            queryRow(lhs, rhs, qEps, gammaQ, (__ubuf__ BF *)12288, (__ubuf__ uint8_t *)29440, bytes, scales);
            waitForVector();
            copy_ub2gm_align(query + row * 1280, (__ubuf__ Data *)bytes, 1, 1280, 0, 0, 0);
            copy_ub2gm_align(padded + row * 64, scales, 1, 64, 0, 0, 0);
        }
        asc_sync();
        ffts_cross_core_sync(PIPE_MTE3, get_ffts_config(9, 0));
        asc_sync_block_wait(PIPE_MTE3, 9);
        ffts_cross_core_sync(PIPE_MTE3, get_ffts_config(9, 2));
        if (!first && row < Tokens) {
            auto slot = slotAt(slots, row);
            if (slot >= 0) {
                auto lhs = (__ubuf__ float *)31744;
                auto rhs = (__ubuf__ float *)34048;
                auto record = (__ubuf__ uint8_t *)36096;
                fetch(lhs, left + 1280, 2048);
                fetch(rhs, right + 1280, 2048);
                waitForInput();
                kvRow(lhs, rhs, kvEps, gammaKV, (__ubuf__ BF *)28672, cosKV, sinKV, (__ubuf__ uint16_t *)36800,
                      (__ubuf__ uint16_t *)36672, record);
                waitForVector();
                publish(cache, slot, gap, record);
                asc_sync_pipe(PIPE_MTE3);
            }
        }
        if (!first && row >= 8 && row < 8 + Tokens / 2) {
            auto parts = (__ubuf__ float *)37312;
            auto sum = (__ubuf__ float *)41408;
            copy_gm2ub_align(parts, partial + (row - 8) * 64, 16, 256, 0, 0, false, 0, Tokens * 128, 256);
            waitForInput();
            sumHeads(parts, sum);
            waitForVector();
            copy_ub2gm_align(scores + (row - 8) * 64, sum, 1, 256, 0, 0, 0);
        }
        if (first) {
            auto packed = (__ubuf__ uint8_t *)41664;
            auto scales = (__ubuf__ uint8_t *)42688;
            asc_sync_intra_wait(PIPE_V, 0);
            indexKeys<Tokens>((__ubuf__ BF *)0, sinRows, cosRows, packed, (__ubuf__ uint8_t *)42176, scales);
            asc_sync_intra_arrive(PIPE_V, 0);
            waitForVector();
            copy_ub2gm_align(keys + row * 64, packed, Tokens, 64, 0, 2048, 64);
            copy_ub2gm_align(keyScale + row * 4, scales, Tokens, 4, 0, 128, 4);
        } else {
            auto head = (__ubuf__ BF *)4096;
            if (rotate) {
                asc_lock(PIPE_V, 0);
                asc_sync_intra_wait(PIPE_V, 1);
                asc_unlock(PIPE_V, 0);
                rotateQuery<Tokens>(head, cosRows, sinRows);
                waitForVector();
            } else {
                asc_lock(PIPE_MTE3, 0);
                asc_sync_intra_wait(PIPE_MTE3, 1);
                asc_unlock(PIPE_MTE3, 0);
            }
            copy_ub2gm_align(out + row * 128, head, Tokens, 256, 0, 8192, 256);
            asc_sync_intra_arrive(PIPE_MTE3, 1);
            asc_sync_pipe(PIPE_MTE3);
        }
        asc_set_ctrl(ctrl);
    }
}
} // namespace dsv41::aot::decode
