// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"

namespace dsv41::aot::track_f::experts {

using Int = vector_int32_t;
using Fp4 = fp4x2_e2m1_t;
using Scale = fp8_e8m0_t;
constexpr int Hidden = 5120, GateWidth = 576, Packed = 160, DownTile = 320;
constexpr int UniqueMask = 1023, LaneMask = 63;
constexpr int Descriptor = 1, OrderedRoute = 40, ExpertToken = 80;
constexpr int OutputPlane = 16 * Packed;
constexpr uint64_t VectorControl = (1ULL << 60) | (1ULL << 48);

template<int Tokens> __aicore__ inline int splitWave(int unique) {
    if constexpr (Tokens == 5 || Tokens == 7) return unique >= 10 ? 5 : unique / 2;
    int split = unique >= 28 ? 16 : unique >= 22 ? 10 : unique >= 11 ? unique * 6 / 32 * 32 / 6 : unique / 2;
    return split < unique ? split : unique / 2;
}

// At most 16 rows per expert. For five routes allocate 4+3+3+3+3,
// for six allocate 3+3+3+3+2+2. The consumer uses the identical rule.
__aicore__ inline int planes(int count, int rank) {
    return count == 5 ? (rank == 0 ? 4 : 3) : count == 6 ? (rank < 4 ? 3 : 2) : count >= 7 ? (rank < 2 ? 3 : 2) : 4;
}
__aicore__ inline int rowOffset(int count, int rank) {
    return count == 5   ? (rank == 0 ? 0 : rank * 3 + 1)
           : count == 6 ? (rank < 4 ? rank * 3 : rank * 2 + 4)
           : count >= 7 ? (rank < 2 ? rank * 3 : rank * 2 + 2)
                        : rank * 4;
}

__aicore__ inline void nzRows(uint64_t rows) {
    set_mte2_nz_para((rows << 32) | (1ULL << 16) | 1ULL);
}

template <int Flag> __aicore__ inline void releaseCube() {
    ffts_cross_core_sync(PIPE_FIX, ffts(Flag, 0));
    asc_sync_block_wait(PIPE_FIX, Flag);
    ffts_cross_core_sync(PIPE_FIX, ffts(Flag, 2));
}
template <int Flag> __aicore__ inline void releaseVector() {
    ffts_cross_core_sync(PIPE_MTE3, ffts(Flag, 0));
    asc_sync_block_wait(PIPE_MTE3, Flag);
    ffts_cross_core_sync(PIPE_MTE3, ffts(Flag, 2));
}

template<class T> __aicore__ inline void storeTile(__gm__ T *dst, __cc__ float *src,
                                                   int width, int rows, int stride) {
    constexpr auto mode = __is_same(T, float) ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_gm(dst, src, 0, width, rows, stride, 16, 0, 0, 3, mode, 0, false, true,
                         static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false, false, false, false);
}
// The two projections reuse L1. Up has three 96x1280 weight panels
// followed by two E8M0 panels. Down reuses the space for 320x320 panels.
constexpr int UpChunk = 96 * 1280 / 2;
constexpr int UpWeight = 32 * Hidden / 2 + 32 * Hidden / 32;
constexpr int UpScale = UpWeight + 3 * UpChunk;
constexpr int DownChunk = DownTile * DownTile / 2;
constexpr int DownWeight = 160 * Packed + 2048;
constexpr int DownScale = DownWeight + 3 * DownChunk;
constexpr int ScalePanel = 3584;

template <int Bytes, int Bursts, int Stride>
__aicore__ inline void fetchWeight(int lock, __cbuf__ Fp4 *panel, __gm__ uint8_t *source) {
    asc_lock(PIPE_MTE2, lock);
    asc_copy_gm2l1_align((__cbuf__ uint8_t *)panel, source, Bursts, Bytes, 0, 0, false, 4, Stride, Bytes);
    asc_unlock(PIPE_MTE2, lock);
}

template <int Width> __aicore__ inline void fetchUp(int slot, __gm__ uint8_t *source) {
    auto panel = (__cbuf__ Fp4 *)(uintptr_t)(UpWeight + slot * UpChunk);
    if constexpr (Width == 96) fetchWeight<UpChunk, 1, 0>(2 + slot, panel, source);
    else fetchWeight<Width * 32, 20, 3072>(2 + slot, panel, source);
}
template <int Width, int Half> __aicore__ inline void upStep(int step, int aSlot, int bSlot, __cb__ Fp4 *b) {
    auto a = (__ca__ Fp4 *)(uintptr_t)(aSlot * 16 * 640 / 2);
    auto x = (__cbuf__ Fp4 *)0;
    auto sx = (__cbuf__ Scale *)(32 * Hidden / 2);
    auto acc = (__cc__ float *)(Half * 16 * 96 * sizeof(float));
    asc_lock(PIPE_MTE1, 7 + aSlot); asc_lock(PIPE_MTE1, 1);
    asc_copy_l12l0a(a, x, Half, step * 10, 1, 10, 2, 1);
    asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(a) / 16, sx, Half, step * 10, 1, 10, 80, 10);
    asc_unlock(PIPE_MTE1, 1); asc_unlock(PIPE_MTE1, 7 + aSlot);
    asc_lock(PIPE_M, 7 + aSlot); asc_lock(PIPE_M, 9 + bSlot);
    if (step == 0) asc_mmad_mx(acc, a, b, 16, 640, Width, 2, true, false, true);
    else asc_mmad_mx(acc, a, b, 16, 640, Width, step == 7 ? 3 : 2, true, false, false);
    asc_unlock(PIPE_M, 9 + bSlot); asc_unlock(PIPE_M, 7 + aSlot);
}
template <int Tokens, int Width>
__aicore__ inline void upTile(int work, int sub, int &weightSlot, int &scaleSlot, __gm__ int32_t *meta,
                              __gm__ uint8_t *weights, __gm__ uint8_t *scales, __gm__ bfloat16_t *output) {
    const int expertIndex = work / 6, column = work % 6;
    const int desc = asc_load_dev(meta + Descriptor + expertIndex);
    const int mask = (desc >> 10) & 127;
    const int panel = (desc & UniqueMask) * 6 + column;
    auto src = weights + panel * 4 * UpChunk + sub * Width * 32;
    auto sw = (__cbuf__ Scale *)(uintptr_t)(UpScale + scaleSlot * 96 * 160);
    asc_lock(PIPE_MTE2, 5 + scaleSlot);
    nzRows(80);
    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t *)sw, (__gm__ int16_t *)(scales + panel * 96 * 160 + sub * Width * 2),
                         192, 4, 80, Width, 0, false);
    asc_unlock(PIPE_MTE2, 5 + scaleSlot);

    // Stage the first three chunks before issuing MMAD. The MTE1 lock
    // on the first slot retires before MTE2 refills it with chunk four.
#pragma unroll 3
    for (int chunk = 0; chunk < 3; ++chunk)
        fetchUp<Width>((weightSlot + chunk) % 3, src + chunk * UpChunk);
    int aSlot = 0;
    for (int chunk = 0; chunk < 4; ++chunk) {
        auto w = (__cbuf__ Fp4 *)(uintptr_t)(UpWeight + weightSlot * UpChunk);
        for (int phase = 0; phase < 2; ++phase) {
            int step = chunk * 2 + phase;
            auto b = (__cb__ Fp4 *)(uintptr_t)(phase * 96 * 640 / 2);
            constexpr int Blocks = Width / 16;
            asc_lock(PIPE_MTE1, 9 + phase); asc_lock(PIPE_MTE1, 2 + weightSlot);
            asc_lock(PIPE_MTE1, 5 + scaleSlot);
            asc_copy_l12l0b(b, w, 0, phase * 10, Blocks, 10, Blocks, Blocks);
            asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(b) / 16, sw, 0, step * 10, Blocks, 10, 80, 10);
            asc_unlock(PIPE_MTE1, 5 + scaleSlot); asc_unlock(PIPE_MTE1, 2 + weightSlot);
            asc_unlock(PIPE_MTE1, 9 + phase);
            if (mask & 15) {
                upStep<Width, 0>(step, aSlot, phase, b);
                aSlot ^= 1;
            }
            if (mask & 112) {
                upStep<Width, 1>(step, aSlot, phase, b);
                aSlot ^= 1;
            }
        }
        if (chunk == 0)
            fetchUp<Width>(weightSlot, src + 3 * UpChunk);
        weightSlot = (weightSlot + 1) % 3;
    }
    auto dst = output + expertIndex * Tokens * 4 * GateWidth + column * 96 + sub * Width;
    if (mask & 15) storeTile(dst, (__cc__ float *)0, Width, 16, GateWidth);
    if (mask & 112) storeTile(dst + 16 * GateWidth, (__cc__ float *)(16 * 96 * sizeof(float)), Width, (Tokens - 4) * 4, GateWidth);
    scaleSlot ^= 1;
}

template<int Tokens, int Cores>
__aicore__ inline void upProjection(__gm__ uint8_t *x, __gm__ uint8_t *sx, __gm__ uint8_t *weights,
                                    __gm__ uint8_t *scales, __gm__ bfloat16_t *output, __gm__ int32_t *meta) {
    asc_sync_block_wait(PIPE_MTE2, 4);
    asc_set_mmad_direction_n();
    asc_set_fp32_mode();
    asc_enable_fp8();
    asc_set_gm2l1_loop1_stride(0, 0);
    asc_set_gm2l1_loop2_stride(0, 0);
    nzRows(32);
    asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)0, (__gm__ int8_t *)x, 2560, 0, Tokens * 4, 2560, 0, false);
    asc_lock(PIPE_MTE2, 1);
    nzRows(80);
    asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)(32 * Hidden / 2), (__gm__ int16_t *)sx, 160, 0, 80, Tokens * 4, 0,
                         false);
    asc_unlock(PIPE_MTE2, 1);
    asc_sync_block_wait(PIPE_S, 6);
    int unique = asc_load_dev(meta);
    int split = splitWave<Tokens>(unique);
    int weightSlot = 0, scaleSlot = 0;
    for (int wave = 0; wave < 2; ++wave) {
        int begin = wave ? split * 6 : 0, end = wave ? unique * 6 : split * 6;
        int tail = (end - begin) % 32;
        int whole = tail <= 16 ? end - tail : end;
        for (int work = begin + block_idx; work < whole; work += Cores)
            upTile<Tokens, 96>(work, 0, weightSlot, scaleSlot, meta, weights, scales, output);
        if (tail > 0 && tail <= 10) {
            for (int owner = block_idx; owner < tail * 3; owner += Cores)
                upTile<Tokens, 32>(whole + owner / 3, owner % 3, weightSlot, scaleSlot, meta, weights, scales, output);
        } else if (tail > 10 && tail <= 16) {
            for (int owner = block_idx; owner < tail * 2; owner += Cores)
                upTile<Tokens, 48>(whole + owner / 2, owner % 2, weightSlot, scaleSlot, meta, weights, scales, output);
        }
        asc_sync();
        if (wave == 0) releaseCube<1>();
        else releaseCube<5>();
    }
}

__aicore__ inline void fetchDown(int index, int expertIndex, int column, __gm__ int32_t *meta,
                                 __gm__ uint8_t *weights, __gm__ uint8_t *scales) {
    int panel = (asc_load_dev(meta + Descriptor + expertIndex) & UniqueMask) * 16 + column;
    auto w = (__cbuf__ Fp4 *)(uintptr_t)(DownWeight + index % 3 * DownChunk);
    auto sw = (__cbuf__ Scale *)(uintptr_t)(DownScale + index % 2 * ScalePanel);
    fetchWeight<DownChunk, 1, 0>(13 + index % 3, w, weights + panel * DownChunk);
    asc_lock(PIPE_MTE2, 16 + index % 2);
    nzRows(5);
    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t *)sw, (__gm__ int16_t *)(scales + panel * 3200), 640, 4, 5, 320, 0,
                         false);
    asc_unlock(PIPE_MTE2, 16 + index % 2);
}
__aicore__ inline void downStep(int index, int side) {
    auto a = (__ca__ Fp4 *)0;
    auto w = (__cbuf__ Fp4 *)(uintptr_t)(DownWeight + index % 3 * DownChunk);
    auto sw = (__cbuf__ Scale *)(uintptr_t)(DownScale + index % 2 * ScalePanel);
    auto b = (__cb__ Fp4 *)(uintptr_t)(side * DownChunk / 2);
    auto acc = (__cc__ float *)(uintptr_t)(side * OutputPlane * sizeof(float));
    asc_lock(PIPE_MTE1, 19 + side); asc_lock(PIPE_MTE1, 13 + index % 3);
    asc_lock(PIPE_MTE1, 16 + index % 2);
    asc_copy_l12l0b(b, w, side * 10, 0, 10, 5, 20, 10);
    asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(b) / 16, sw, side * 10, 0, 10, 5, 5, 5);
    asc_unlock(PIPE_MTE1, 16 + index % 2); asc_unlock(PIPE_MTE1, 13 + index % 3);
    asc_unlock(PIPE_MTE1, 19 + side);
    asc_lock(PIPE_M, 18); asc_lock(PIPE_M, 19 + side);
    asc_mmad_mx(acc, a, b, 16, 320, 160, 3, true, false, true);
    asc_unlock(PIPE_M, 19 + side); asc_unlock(PIPE_M, 18);
    asc_sync_intra_wait(PIPE_FIX, 13 + side);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    auto dst = (__ubuf__ float *)(uintptr_t)(side * OutputPlane * sizeof(float));
    copy_matrix_cc_to_ub(dst, acc, 0, 160, 16, 160, 16, 0, false, 0, 3, QuantMode_t::NoQuant,
                         0, false, true, static_cast<QuantMode_post>(0), 0, false, false, 0,
                         false, false, false, false, false, false);
    asc_sync_intra_arrive(PIPE_FIX, 13 + side);
}

template<int Tokens, int Cores>
__aicore__ inline void downProjection(__gm__ uint8_t *q, __gm__ uint8_t *sf, __gm__ uint8_t *weights,
                                      __gm__ uint8_t *scales, __gm__ int32_t *meta) {
    asc_set_mmad_direction_n();
    asc_set_fp32_mode();
    asc_enable_fp8();
    fence<PIPE_MTE1, PIPE_MTE2, EVENT_ID1>();
    int unique = asc_load_dev(meta), split = splitWave<Tokens>(unique);
    int span = block_idx % 4;
    int first = (split - span + 3) / 4, count = (unique - span + 3) / 4;
    auto activation = (__cbuf__ Fp4 *)0;
    auto exponent = (__cbuf__ Scale *)(160 * Packed);
    // W2 is independent of gate quantization. Prime the first column
    // before the activation rendezvous, using the just-retired W13 storage.
    const int lead = count < 2 ? count : 2;
    for (int i = 0; i < lead; ++i)
        fetchDown(i, span + 4 * i, block_idx / 4, meta, weights, scales);
    for (int wave = 0; wave < 2; ++wave) {
        if (wave == 0) asc_sync_block_wait(PIPE_S, 3);
        else asc_sync_block_wait(PIPE_S, 4);
        for (int i = wave ? first : 0; i < (wave ? count : first); ++i) {
            int expert = span + i * 4;
            nzRows(160);
            asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)activation + i * 512,
                                 (__gm__ int8_t *)(q + expert * OutputPlane), 160, 0, 16, 160, 0, false);
            asc_lock(PIPE_MTE2, 12);
            nzRows(5);
            asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)(exponent + i * 160), (__gm__ int16_t *)(sf + expert * 512),
                                 32, 0, 5, 16, 0, false);
            asc_unlock(PIPE_MTE2, 12);
        }
    }
    // Each span owns both 160-column halves, with one FIXPIPE channel per half.
    int index = 0;
    for (int job = block_idx; job < 64; job += Cores) {
        for (int i = 0; i < count; ++i, ++index) {
            asc_lock(PIPE_MTE1, 18); asc_lock(PIPE_MTE1, 12);
            asc_copy_l12l0a((__ca__ Fp4 *)0, activation, i, 0, 1, 5, 10, 1);
            asc_copy_l12l0a_mx(uint64_t(0), exponent, i, 0, 1, 5, 5, 5);
            asc_unlock(PIPE_MTE1, 12); asc_unlock(PIPE_MTE1, 18);
            for (int side = 0; side < 2; ++side) downStep(index, side);
            // MTE1 has released both sides, including the scale slot.
            // Keep the prefetch distance across adjacent output columns.
            if (i + 2 < count)
                fetchDown(index + 2, span + (i + 2) * 4, job / 4, meta, weights, scales);
            else if (job + Cores < 64)
                fetchDown(index + lead, span + (i + lead - count) * 4, (job + Cores) / 4, meta, weights, scales);
        }
    }
    asc_sync();
}
} // namespace dsv41::aot::track_f::experts
