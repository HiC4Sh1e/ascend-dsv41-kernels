// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"

namespace dsv41::aot::track_f {
// Flattened QKV prefix. Dynamic SWA capacity is host metadata, not a device stride.
struct Qkv {
    __gm__ void *x, *xs, *wa, *was, *qg, *kg, *wb, *wbs, *c, *s, *sws, *swc;
    __gm__ void *cs, *qsp, *qq, *qs, *qn, *qo;
    int64_t gap;
    float qe, ke;
    __gm__ void *h, *iqw, *iqws, *iww, *wp, *iq, *isf, *iw;
};

namespace qkv {
using Bf = bfloat16_t;
using Fp = fp8_e4m3fn_t;
using Scale = fp8_e8m0_t;
constexpr int Rows = 6;
constexpr int Cores = 32;
constexpr int Hidden = 5120;
constexpr int Query = 1280;
constexpr int Key = 512;
constexpr int Width = Query + Key;
constexpr int Tile = Width / (Cores / 2);
constexpr int Head = 128;
constexpr int M = 16;
constexpr int Bridge = M * Head * sizeof(Bf);
constexpr int SplitReady = 8;
constexpr int QuantReady = 9;
constexpr int Stream = 4;  // Bypass L2 on one-pass weights.
constexpr int Last = 3;
constexpr int More = 2;

template<class T = uint8_t>
__aicore__ inline __gm__ T* global(__gm__ void* p) { return (__gm__ T*)p; }

template<pipe_t Pipe, int Id>
__aicore__ inline void publish() {
    constexpr int flag = 1 | (Id << 8);
    constexpr int crossEngine = 2 << 4;
    ffts_cross_core_sync(Pipe, flag);
    asc_sync_block_wait(Pipe, Id);
    ffts_cross_core_sync(Pipe, flag | crossEngine);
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
    LeftBank = 8, RightBank = 10, IndexBank = 12, IndexScales = 13, IndexPanel = 14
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
    static constexpr int Panel = (N * K + N * K / Group + Block - 1) / Block * Block;
    static_assert(K % Slice == 0 && 2 * Slice * N <= 64 * 1024);

    __aicore__ static inline void input(__gm__ void* data, int offset, int pitch, int tokens) {
        nz(M);
        asc_copy_gm2l1_nd2nz(l1<int8_t>(0), global<int8_t>(data) + offset, pitch, 0, tokens, K, 0, false);
    }

    __aicore__ static inline void scales(int dst, __gm__ uint8_t* src, int rows, int pitch, int policy) {
        nz(Pairs);
        asc_copy_gm2l1_dn2nz(l1<int16_t>(dst), (__gm__ int16_t*)src, pitch, policy, Pairs, rows, 0, false);
    }

    __aicore__ static inline void panel(__gm__ void* data, __gm__ void* scale, int core, int base) {
        const int scalesLock = base == Weights ? WeightScales : IndexScales;
        asc_lock(PIPE_MTE2, scalesLock);
        scales(base + N * K, global(scale) + core * N * K / Group, N, K / Group, Stream);
        asc_unlock(PIPE_MTE2, scalesLock);
        constexpr int chunks = K == Query ? 1 : 5;
        constexpr int bytes = N * K / chunks;
        #pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            asc_lock(PIPE_MTE2, base == Weights ? FirstPanel + chunk : IndexPanel);
            asc_copy_gm2l1_align(l1(base + chunk * bytes), global(data) + core * N * K + chunk * bytes,
                                 1, bytes, 0, 0, false, Stream, 0, bytes);
            asc_unlock(PIPE_MTE2, base == Weights ? FirstPanel + chunk : IndexPanel);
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
            asc_lock(PIPE_MTE1, base == Weights ? FirstPanel + chunk : IndexPanel);
            asc_lock(PIPE_MTE1, base == Weights ? WeightScales : IndexScales);
            auto panel = l1<Fp>(base + chunk * N * Slice * stepsPerChunk);
            asc_copy_l12l0b(b, panel, 0, step % stepsPerChunk * fragments, blocks, fragments, blocks, blocks);
            asc_copy_l12l0b_mx(right / M, l1<Scale>(base + N * K), 0, step * pairs, blocks, pairs, Pairs, pairs);
            asc_unlock(PIPE_MTE1, base == Weights ? WeightScales : IndexScales);
            asc_unlock(PIPE_MTE1, base == Weights ? FirstPanel + chunk : IndexPanel);
            asc_unlock(PIPE_MTE1, RightBank + bank);
            asc_lock(PIPE_M, LeftBank + bank);
            asc_lock(PIPE_M, RightBank + bank);
            asc_mmad_mx(result, a, b, M, Slice, N, step + 1 == Steps ? Last : More, true, false, step == 0);
            asc_unlock(PIPE_M, RightBank + bank);
            asc_unlock(PIPE_M, LeftBank + bank);
        }
    }
};

template<int N, int Pitch, int Tokens = Rows>
__aicore__ inline void storeSplit(__gm__ float* out, __cc__ float* result) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_gm(out, result, 0, N, Tokens, Pitch, M, 0, 0, Last, QuantMode_t::NoQuant,
                         0, false, true, static_cast<QuantMode_post>(0), 0, false, false, 0, false,
                         false, false, false, false, false);
}

using Split = Mx<Tile, Hidden / 2>;
using Heads = Mx<Head, Query>;

__aicore__ inline void indexWeights(const Qkv& q, int core) {
    constexpr int chunk = Hidden / (Cores / 2);
    constexpr int base = Split::Weights + Split::Panel;
    constexpr int bytes = M * chunk * sizeof(Bf);
    static_assert(base + 2 * bytes <= 512 * 1024);
    int part = core / 2, halfTile = core % 2;
    auto x = l1<Bf>(base);
    auto w = l1<Bf>(base + bytes);
    nz(M);
    asc_copy_gm2l1_nd2nz(x, global<Bf>(q.h) + part * chunk, Hidden * sizeof(Bf), 0, Rows, chunk, 0, false);
    auto src = global<Bf>(q.iww) + part * chunk * Cores + halfTile * M * M;
    asc_copy_gm2l1_align(w, src, chunk / M, M * M * sizeof(Bf), 0, 0, false, Stream,
                         Cores * M * sizeof(Bf), M * M * sizeof(Bf));
    fence<PIPE_MTE2, PIPE_MTE1>();
    auto result = (__cc__ float*)(M * Tile * sizeof(float));
    constexpr int k = chunk / 2;
    // Keep the BF16 projection outside both live MX fragments. This
    // lets the final MX multiply run concurrently with the BF16 loads.
    constexpr int aOffset = 2 * M * Split::Slice;
    constexpr int bOffset = 2 * Tile * Split::Slice;
    static_assert(bOffset + M * k * sizeof(Bf) <= 64 * 1024);
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        auto a = (__ca__ Bf*)aOffset;
        auto b = (__cb__ Bf*)bOffset;
        asc_lock(PIPE_MTE1, IndexBank);
        asc_copy_l12l0a(a, x, 0, step * k / M, 1, k / M, 1, 1);
        asc_copy_l12l0b(b, w, 0, step * k / M, 1, k / M, 1, 1);
        asc_unlock(PIPE_MTE1, IndexBank);
        asc_lock(PIPE_M, IndexBank);
        asc_mmad(result, a, b, M, k, M, step ? Last : More, true, false, step == 0);
        asc_unlock(PIPE_M, IndexBank);
    }
    storeSplit<M, Cores>(global<float>(q.wp) + part * Rows * Cores + halfTile * M, result);
}

template<int Lane>
__aicore__ inline void projectHead(int base) {
    constexpr int peerOffset = 16;
    constexpr int credit = Lane * (peerOffset + 1);
    auto result = (__cc__ float*)(Lane * M * Head * sizeof(float));
    Heads::multiply(base, result);
    asc_sync_intra_wait(PIPE_FIX, credit);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_ub((__ubuf__ Bf*)(Lane * Bridge), result, 0, Head, M, Head, M, 0, bool(Lane),
                         0, Last, QuantMode_t::F322BF16, 0, false, true, static_cast<QuantMode_post>(0),
                         0, false, false, 0, false, false, false, false, false, false);
    asc_sync_intra_arrive(PIPE_FIX, credit);
}

// One split per logical core. The first panel can be loaded while the
// previous layer's vector side is publishing the next activation.
template<int Grid>
__aicore__ inline void prefetch(__gm__ void* weights, __gm__ void* scales) {
    if (block_idx < Cores) Split::panel(weights, scales, block_idx, Split::Weights);
}

template<int Tokens, int Grid, bool Indexed>
__aicore__ inline void cube(const Qkv& q) {
    static_assert(!Indexed || (Grid == Cores && Tokens == Rows));
    constexpr int stride = (Tokens == 5 || Tokens == 7) ? 32 : Tokens;
    const int core = block_idx;
    for (int part = core; part < Cores; part += Grid) {
        if (part != core) {
            asc_sync();
            Split::panel(q.wa, q.was, part, Split::Weights);
        }
        const int split = part % 2;
        Split::input(q.x, split * (Hidden / 2), Hidden, Tokens);
        asc_lock(PIPE_MTE2, ActivationScales);
        nz(Split::Pairs);
        asc_copy_gm2l1_nd2nz(l1<int16_t>(Split::XScale), global<int16_t>(q.xs) + split * Split::Pairs * stride,
                             stride * 2, 0, Split::Pairs, Tokens, 0, false);
        asc_unlock(PIPE_MTE2, ActivationScales);
        Split::multiply(Split::Weights, (__cc__ float*)0);
        storeSplit<Tile, Width, Tokens>(global<float>(q.cs) + split * Tokens * Width + part / 2 * Tile,
                                        (__cc__ float*)0);
    }
    if constexpr (Indexed) indexWeights(q, core);
    publish<PIPE_FIX, SplitReady>();
    asc_sync();

    constexpr int main = Heads::Weights;
    constexpr int second = main + Heads::Panel;
    static_assert(second + Heads::Panel <= 512 * 1024);
    if constexpr (Indexed) Heads::panel(q.iqw, q.iqws, core, second);
    else if (core < Cores) Heads::panel(q.wb, q.wbs, core, main);
    asc_sync_block_wait(PIPE_S, QuantReady);
    if (core >= Cores) return;

    Heads::input(q.qq, 0, Query, Tokens);
    Heads::scales(Heads::XScale, global(q.qsp), Tokens, 64, 0);
    fence<PIPE_MTE2, PIPE_MTE1>();
    if constexpr (Indexed) {
        Heads::panel(q.wb, q.wbs, core, main);
        projectHead<0>(second);
        projectHead<1>(main);
    } else {
        if (core + Grid < Cores) Heads::panel(q.wb, q.wbs, core + Grid, second);
        projectHead<0>(main);
        if (core + Grid < Cores) projectHead<1>(second);
    }
    asc_sync_intra_wait(PIPE_FIX, 0);
    asc_sync_intra_wait(PIPE_FIX, 16);
    if (Indexed || core + Grid < Cores) {
        asc_sync_intra_wait(PIPE_FIX, 1);
        asc_sync_intra_wait(PIPE_FIX, 17);
    }
}
} // namespace qkv
} // namespace dsv41::aot::track_f
