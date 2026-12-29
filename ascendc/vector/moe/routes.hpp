// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../launch.hpp"

namespace dsv41::vector::moe {
constexpr int TopK = 6, Routes = 6 * TopK, Hidden = 5120, Slices = 4;
constexpr int RowScale = 16, Tile = 1024;

struct Pad {
    Address tail;
    int32_t live, routes;
    bool draft;

    __aicore__ __forceinline__ void run(int) const {
        auto ids = gm<int64_t>(tail);
        // Original lane + 1 spans 1..32. At most 30 target or 12 draft
        // routes are live, so at least one candidate is always free.
        constexpr int Candidates = 32;
        int limit = draft ? 16 : 48;
        uint64_t occupied = 0;
        bool hasZero = false;
        #pragma unroll 6
        for (int i = 0; i < live; ++i) {
            uint64_t id = ids[i];
            if (id / 8 <= Candidates) occupied |= uint64_t(1) << (id / 8);
            hasZero |= id == 0;
        }
        int block = 1;
        while (block <= Candidates && block < limit && (occupied & (uint64_t(1) << block))) ++block;
        if (block > Candidates) block = limit;
        #pragma unroll 6
        for (int i = 0; i < routes - live; ++i) {
            int offset = draft ? i % 8 : i % 4 + (i / TopK % 2) * 4;
            bool zero = !draft && !hasZero && (live == Routes - TopK || !i);
            ids[live + i] = zero ? 0 : block * 8 + offset;
        }
    }
};

struct Plan {
    Address ids, probabilities, inverse, counts, ordered, plan;

    int groups;
    static constexpr int Batch = 6;

    __aicore__ __forceinline__ void run(int block) const {
#ifdef DSV41_HOST_TEST
        int scratch[4 * Routes];
        for (int g = block * Batch; g < (block + 1) * Batch && g < groups; ++g)
            for (int stage = 0; stage < 3; ++stage)
                for (int i = 0; i < Routes; ++i) route(g, i, stage, scratch);
#else
        columns<64 * Batch>(*this, block);
#endif
    }

#ifndef DSV41_HOST_TEST
    __simt_callee__ __forceinline__ void column(int block, int tid) const {
        int group = block * Batch + tid / 64;
        auto scratch = reinterpret_cast<__ubuf__ int*>(0) + tid / 64 * 4 * Routes;
        for (int stage = 0; stage < 3; ++stage) {
            if (group < groups && tid % 64 < Routes) route(group, tid % 64, stage, scratch);
            asc_syncthreads();
        }
    }
#endif

    template<class Ptr>
    __simt_callee__ __forceinline__ void route(int group, int i, int stage, Ptr expert) const {
        int base = group * Routes;
        auto priority = expert + Routes, rank = priority + Routes, size = rank + Routes;
        // Rank only within the original six-token group. Global ordering
        // determines the physical GEMM row, never the reduction lane.
        if (stage == 0) {
            expert[i] = lanes<int64_t>(ids)[base + i];
            float p = lanes<float>(probabilities)[base + i];
            uint32_t key = p > 0 ? __builtin_bit_cast(uint32_t, p) >> 15 : 0;
            priority[i] = (65535 - int(key > 65535 ? 65535 : key)) * 64 + i;
        }
        if (stage == 1) {
            int earlier = 0, same = 0;
            #pragma unroll 6
            for (int j = 0; j < Routes; ++j) {
                bool match = expert[j] == expert[i];
                same += match;
                earlier += match & (priority[j] < priority[i]);
            }
            rank[i] = earlier;
            size[i] = same;
        }
        if (stage == 2) {
            int unique = 0, slot = 0;
            #pragma unroll 6
            for (int j = 0; j < Routes; ++j) {
                bool smaller = expert[j] < expert[i];
                unique += smaller & !rank[j];
                slot += (j / TopK == i / TopK) & (smaller | ((expert[j] == expert[i]) & (rank[j] < rank[i])));
            }
            int slices = size[i] < 5 ? 4 : size[i] == 5 ? (rank[i] ? 3 : 4) : (rank[i] < 4 ? 3 : 2);
            int row = lanes<int32_t>(inverse)[base + i];
            lanes<int32_t>(counts)[row] = slices;
            lanes<float>(ordered)[row] = lanes<float>(probabilities)[base + i];
            lanes<int32_t>(plan)[base + i / TopK * TopK + slot] =
                row * RowScale + (unique % 4) * 4 + slices - 2;
        }
    }
};

#ifndef DSV41_HOST_TEST
template<int Tile>
__simd_vf__ inline void clearLanes(__ubuf__ float* acc) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_float zero;
    asc_duplicate_scalar(zero, 0.f);
    for (uint16_t i = 0; i < 4 * Tile / 64; ++i) asc_storealign(acc + i * 64, zero, mask);
}

template<int Count, int Tile>
__simd_vf__ inline void addRoute(__ubuf__ float* acc, __ubuf__ float* x) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < Tile / 64; ++i) {
        int col = i * 64;
        vector_float a, b, c, d, old;
        asc_loadalign(a, x + col);
        asc_loadalign(b, x + Tile + col);
        asc_add(a, a, b, mask);
        if constexpr (Count >= 3) {
            asc_loadalign(c, x + 2 * Tile + col);
            if constexpr (Count == 4) {
                asc_loadalign(d, x + 3 * Tile + col);
                asc_add(c, c, d, mask);
            }
            asc_add(a, a, c, mask);
        }
        asc_loadalign(old, acc + col);
        asc_add(a, old, a, mask);
        asc_storealign(acc + col, a, mask);
    }
}

template<int Tile>
__simd_vf__ inline void finishTile(__ubuf__ BFloat* out, __ubuf__ float* acc) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < Tile / 64; ++i) {
        vector_float sum, v;
        vector_bfloat16_t rounded;
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            asc_loadalign(v, acc + lane * Tile + i * 64);
            asc_float2bfloat16_rn(rounded, v, mask, ASC_POSITION_EVEN);
            asc_bfloat162float(v, rounded, mask, ASC_POSITION_EVEN);
            if (!lane) sum = v;
            else asc_add(sum, sum, v, mask);
        }
        asc_float2bfloat16_rn(rounded, sum, mask, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(out + i * 64), *(vector_uint32_t*)&rounded, mask);
    }
}
#endif

template<int Width, int Tile>
struct CombineColumns {
    Address down, plan, result;
    int tiles;
    constexpr int blocks() const { return tiles < 64 ? tiles : 64; }

    __aicore__ __forceinline__ void run(int block) const {
#ifndef DSV41_HOST_TEST
        auto ping = reinterpret_cast<__ubuf__ float*>(0);
        auto acc = ping + 2 * Slices * Tile;
        auto out = reinterpret_cast<__ubuf__ BFloat*>(acc + 4 * Tile);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
#endif
        for (int tile = block; tile < tiles; tile += 64) {
            int token = tile / (Width / Tile), col = tile % (Width / Tile) * Tile;
#ifdef DSV41_HOST_TEST
            for (int j = 0; j < Tile; ++j) {
                float acc[4]{};
                for (int i = 0; i < TopK; ++i) {
                    int code = gm<int32_t>(plan)[token * TopK + i];
                    auto x = gm<float>(down) + (code / RowScale) * Slices * Width + col + j;
                    float sum = x[0] + x[Width];
                    if ((code & 3) == 2) sum += x[2 * Width] + x[3 * Width];
                    if ((code & 3) == 1) sum += x[2 * Width];
                    acc[(code >> 2) & 3] += sum;
                }
                float y = widen(bf16(acc[0])) + widen(bf16(acc[1]));
                y += widen(bf16(acc[2]));
                gm<BFloat>(result)[token * Hidden + col + j] = bf16(y + widen(bf16(acc[3])));
            }
#else
            clearLanes<Tile>(acc);
            #pragma unroll
            for (int i = 0; i < TopK; ++i) {
                unsigned code = gm<int32_t>(plan)[token * TopK + i];
                auto x = gm<float>(down) + (code / RowScale) * Slices * Width + col;
                auto buf = ping + (i & 1) * Slices * Tile;
                auto dst = acc + ((code >> 2) & 3) * Tile;
                auto event = (i & 1) ? EVENT_ID1 : EVENT_ID0;
                int count = 2 + (code & 3);
                wait_flag(PIPE_V, PIPE_MTE2, event);
                copy_gm_to_ubuf_align_v2(buf, x, 0, count, Tile * 4, 0, 0, false, 0, Width * 4, Tile * 4);
                set_flag(PIPE_MTE2, PIPE_V, event);
                wait_flag(PIPE_MTE2, PIPE_V, event);
                if (count == 2) addRoute<2, Tile>(dst, buf);
                else if (count == 3) addRoute<3, Tile>(dst, buf);
                else addRoute<4, Tile>(dst, buf);
                set_flag(PIPE_V, PIPE_MTE2, event);
            }
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            finishTile<Tile>(out, acc);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm_align_v2((__gm__ void*)(gm<BFloat>(result) + token * Hidden + col),
                                     (__ubuf__ void*)out, 0, 1, Tile * 2, 0, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
#endif
        }
#ifndef DSV41_HOST_TEST
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
#endif
    }
};
using Combine = CombineColumns<Hidden, Tile>;
} // namespace dsv41::vector::moe
