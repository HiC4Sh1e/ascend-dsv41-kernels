// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"
namespace dsv41::aot::layer {
namespace qkv {
using Bf = bfloat16_t;
using Fp = fp8_e4m3fn_t;
using Scale = fp8_e8m0_t;
constexpr int Rows = 6, Cores = 32, Hidden = 5120, Query = 1280, Key = 512, Head = 128, M = 16;
constexpr int Width = Query + Key, Tile = Width / (Cores / 2);
constexpr int SplitReady = 8, QuantReady = 9, Stream = 4, Last = 3, More = 2;
template<class T = uint8_t>
__aicore__ inline __gm__ T* global(__gm__ void* p) { return (__gm__ T*)p; }
template<pipe_t Pipe, int Id>
__aicore__ inline void publish() {
    ffts_cross_core_sync(Pipe, ffts(Id));
    asc_sync_block_wait(Pipe, Id);
    ffts_cross_core_sync(Pipe, ffts(Id, 2));
}
template<class T = uint8_t>
__aicore__ inline __cbuf__ T* l1(int bytes) { return (__cbuf__ T*)(uintptr_t)bytes; }
__aicore__ inline void nz(int rows) {
    set_mte2_nz_para((uint64_t(rows) << 32) | (1ULL << 16) | 1);
}

// The five 512-column panels occupy consecutive locks. Activation and
// weight operands have independent L0 lifetimes and separate scale planes.
enum BufferId : int {
    ActivationScales = 1, FirstPanel = 2, WeightScales = 7,
    LeftBank = 8, RightBank = 10
};
template<int N, int K>
struct Mx {
    static constexpr int Group = 32;
    static constexpr int Pairs = K / (2 * Group);
    static constexpr int Slice = 256;
    static constexpr int Steps = K / Slice;
    static constexpr int XScale = M * K;
    static constexpr int Block = 512;  // L1 fractal alignment for the MX data and scale planes.
    static constexpr int Weights = (XScale + M * K / Group + Block - 1) / Block * Block;
    static_assert(K % Slice == 0 && 2 * Slice * N <= 64 * 1024);

    __aicore__ static inline void input(__gm__ void* data, int offset, int pitch) {
        nz(M);
        asc_copy_gm2l1_nd2nz(l1<int8_t>(0), global<int8_t>(data) + offset, pitch, 0, Rows, K, 0, false);
    }

    __aicore__ static inline void scales(int dst, __gm__ uint8_t* src, int rows, int pitch, int policy) {
        nz(Pairs);
        asc_copy_gm2l1_dn2nz(l1<int16_t>(dst), (__gm__ int16_t*)src, pitch, policy, Pairs, rows, 0, false);
    }

    __aicore__ static inline void panel(__gm__ void* data, __gm__ void* scale, int core, int base) {
        asc_lock(PIPE_MTE2, WeightScales);
        scales(base + N * K, global(scale) + core * N * K / Group, N, K / Group, Stream);
        asc_unlock(PIPE_MTE2, WeightScales);
        constexpr int chunks = K == Query ? 1 : 5;
        constexpr int bytes = N * K / chunks;
        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            asc_lock(PIPE_MTE2, FirstPanel + chunk);
            asc_copy_gm2l1_align(l1(base + chunk * bytes), global(data) + core * N * K + chunk * bytes,
                                 1, bytes, 0, 0, false, Stream, 0, bytes);
            asc_unlock(PIPE_MTE2, FirstPanel + chunk);
        }
    }

    // One L0 bank holds a K=256 fragment and its four E8M0 scale pairs.
    // The MX address is in units of 16 data bytes.
    __aicore__ static inline void multiply(int base, __cc__ float* result) {
        constexpr int blocks = N / M;
        constexpr int fragments = Slice / Group;
        constexpr int pairs = fragments / 2;
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            int bank = step % 2;
            int left = bank * M * Slice;
            int right = bank * N * Slice;
            auto a = (__ca__ Fp*)(uintptr_t)left;
            auto b = (__cb__ Fp*)(uintptr_t)right;
            asc_lock(PIPE_MTE1, LeftBank + bank);
            asc_lock(PIPE_MTE1, ActivationScales);
            asc_copy_l12l0a(a, l1<Fp>(0), 0, step * fragments, 1, fragments, 1, 1);
            asc_copy_l12l0a_mx(left / M, l1<Scale>(XScale), 0, step * pairs, 1, pairs, Pairs, pairs);
            asc_unlock(PIPE_MTE1, ActivationScales);
            asc_unlock(PIPE_MTE1, LeftBank + bank);
            asc_lock(PIPE_MTE1, RightBank + bank);
            constexpr int stepsPerChunk = K == Query ? Steps : 2;
            int chunk = step / stepsPerChunk;
            asc_lock(PIPE_MTE1, FirstPanel + chunk);
            asc_lock(PIPE_MTE1, WeightScales);
            auto panel = l1<Fp>(base + chunk * N * Slice * stepsPerChunk);
            asc_copy_l12l0b(b, panel, 0, step % stepsPerChunk * fragments, blocks, fragments, blocks, blocks);
            asc_copy_l12l0b_mx(right / M, l1<Scale>(base + N * K), 0, step * pairs, blocks, pairs, Pairs, pairs);
            asc_unlock(PIPE_MTE1, WeightScales);
            asc_unlock(PIPE_MTE1, FirstPanel + chunk);
            asc_unlock(PIPE_MTE1, RightBank + bank);
            asc_lock(PIPE_M, LeftBank + bank);
            asc_lock(PIPE_M, RightBank + bank);
            asc_mmad_mx(result, a, b, M, Slice, N, step + 1 == Steps ? Last : More, true, false, step == 0);
            asc_unlock(PIPE_M, RightBank + bank);
            asc_unlock(PIPE_M, LeftBank + bank);
        }
    }
};
template<int N, int Pitch>
__aicore__ inline void storeSplit(__gm__ float* out, __cc__ float* result) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_gm(out, result, 0, N, Rows, Pitch, M, 0, 0, Last, QuantMode_t::NoQuant,
                         0, false, true, static_cast<QuantMode_post>(0), 0, false, false, 0, false,
                         false, false, false, false, false);
}

using Split = Mx<Tile, Hidden / 2>;
using Heads = Mx<Head, Query>;
__aicore__ inline void projectHead() {
    auto result = (__cc__ float*)0;
    Heads::multiply(Heads::Weights, result);
    asc_sync_intra_wait(PIPE_FIX, 0);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_ub((__ubuf__ Bf*)(0), result, 0, Head, M, Head, M, 0, false,
                         0, Last, QuantMode_t::F322BF16, 0, false, true, static_cast<QuantMode_post>(0),
                         0, false, false, 0, false, false, false, false, false, false);
    asc_sync_intra_arrive(PIPE_FIX, 0);
}
template<int Stride, class Args>
__aicore__ inline void cube(const Args& q) {
    int core = block_idx;
    int split = core % 2;
    Split::input(q.px, split * (Hidden / 2), Hidden);
    asc_lock(PIPE_MTE2, ActivationScales);
    nz(Split::Pairs);
    asc_copy_gm2l1_nd2nz(l1<int16_t>(Split::XScale), global<int16_t>(q.px_sf) + split * Split::Pairs * Stride,
                         Stride * 2, 0, Split::Pairs, Rows, 0, false);
    asc_unlock(PIPE_MTE2, ActivationScales);
    Split::panel(q.wqkv, q.wqkv_sf, core, Split::Weights);
    Split::multiply(Split::Weights, (__cc__ float*)0);
    storeSplit<Tile, Width>(q.p_combined + split * Rows * Width + core / 2 * Tile, (__cc__ float*)0);
    publish<PIPE_FIX, SplitReady>();
    asc_sync();

    // Overlap WO-independent query weight DMA with RMSNorm.
    Heads::panel(q.wqb, q.wqb_sf, core, Heads::Weights);
    asc_sync_block_wait(PIPE_S, QuantReady);
    Heads::input(q.p_q_quant, 0, Query);
    Heads::scales(Heads::XScale, q.p_scale_staging, Rows, 64, 0);
    fence<PIPE_MTE2, PIPE_MTE1>();
    projectHead();
    // Each vector subblock grants its own credit, even on unused lanes.
    asc_sync_intra_wait(PIPE_FIX, 0);
    asc_sync_intra_wait(PIPE_FIX, 16);
}
}  // namespace qkv
}  // namespace dsv41::aot::layer
