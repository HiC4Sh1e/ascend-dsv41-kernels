// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qkv_vector.hpp"

namespace dsv41::attention::detail::qkv {
// Keep both FIX destinations live through the split reduction. Subblocks
// have private UB, so query and key can share one workspace layout.
struct Workspace {
    Bf bridge[2][M * Head];
    float cosine[Rows * Rotary], sine[Rows * Rotary];
    Bf gamma[Query], values[Query];
    float first[Query], second[Query];
    uint8_t data[Query], groups[Chunk], scales[Chunk];
};
static_assert(sizeof(Workspace) <= 192 * 1024);

template<bool Indexed>
__aicore__ inline void vector(const Qkv& q) {
    int core = block_idx;
    int lane = asc_get_sub_block_id();
    if constexpr (Indexed) asc_sync_intra_arrive(PIPE_V, 1);
    asc_sync_intra_arrive(PIPE_V, 0);
    uint64_t ctrl = asc_get_ctrl();
    constexpr uint64_t flushModes = (1ULL << 60) | (1ULL << 48);
    asc_set_ctrl(ctrl & ~flushModes);
    auto u = (__ubuf__ Workspace*)0;
    bool main = lane == int(Indexed);
    bool rotateHead = core % 4 == 3;
    if ((Indexed && !main) || (main && rotateHead) || (lane == 1 && core < Rows)) {
        read(u->cosine, global(q.c), sizeof(u->cosine));
        read(u->sine, global(q.s), sizeof(u->sine));
    }
    if (core < Rows) read(u->gamma, global(lane ? q.kg : q.qg), (lane ? Key : Query) * sizeof(Bf));
    asc_sync_block_wait(PIPE_S, SplitReady);
    auto src = global<float>(q.cs) + core * Width;
    if (lane == 0 && core < Rows) {
        read(u->first, src, Query * sizeof(float));
        read(u->second, src + Rows * Width, Query * sizeof(float));
        fence<PIPE_MTE2, PIPE_V>();
        queryRow(u->first, u->second, u->gamma, u->values, q.qe, u->data, u->groups, u->scales);
        fence<PIPE_V, PIPE_MTE3>();
        write(global(q.qq) + core * Query, u->data, Query);
        write(global(q.qsp) + core * Lanes, u->scales, Lanes);
        // The direct consumer exports an unpadded copy in addition to the
        // aligned Cube input. Indexed calls leave this optional output alone.
        if constexpr (!Indexed) {
            constexpr int groups = Query / Group;
            write(global(q.qs) + core * groups, u->scales, groups);
        }
    }
    publish<PIPE_MTE3, QuantReady>();
    if (lane == 1 && core < Rows) {
        int64_t slot = asc_load_dev(global<uint64_t>(q.sws) + core);
        if (slot >= 0) {
            read(u->first, src + Query, Key * sizeof(float));
            read(u->second, src + Query + Rows * Width, Key * sizeof(float));
            fence<PIPE_MTE2, PIPE_V>();
            keyRow(u->first, u->second, u->gamma, u->values, q.ke, u->data,
                   u->cosine + core * Rotary, u->sine + core * Rotary);
            fence<PIPE_V, PIPE_MTE3>();
            constexpr int page = 128;
            constexpr int rowBytes = Key + Key / Group * sizeof(Bf);
            write(global(q.swc) + slot * rowBytes + slot / page * q.gap * 32, u->data, rowBytes);
        }
    }
    if constexpr (Indexed) {
        // Three otherwise idle lanes reduce two consecutive rows each.
        constexpr int firstOwner = 8;
        if (lane == 1 && core >= firstOwner && core < firstOwner + Rows / 2) {
            int band = core - firstOwner;
            read(u->first, global<float>(q.wp) + band * Lanes, Lanes * sizeof(float), 0,
                 Cores / 2, Rows * Cores * sizeof(float), Lanes * sizeof(float));
            fence<PIPE_MTE2, PIPE_V>();
            indexSum(u->first, u->second);
            fence<PIPE_V, PIPE_MTE3>();
            write(global<float>(q.iw) + band * Lanes, u->second, Lanes * sizeof(float));
        }
        if (!main) {
            asc_sync_intra_wait(PIPE_V, 0);
            fence<PIPE_MTE2, PIPE_V>();
            fence<PIPE_MTE3, PIPE_V>();
            indexHead(u->bridge[0], u->cosine, u->sine, u->data, u->groups, u->scales);
            asc_sync_intra_arrive(PIPE_V, 0);
            fence<PIPE_V, PIPE_MTE3>();
            write(global(q.iq) + core * Head / 2, u->data, Head / 2, 0, Rows, Cores * Head / 2, Head / 2);
            write(global(q.isf) + core * Head / Group, u->scales, Head / Group, 0,
                  Rows, Cores * Head / Group, Head / Group);
        }
    }
    if (main) {
        constexpr int channel = int(Indexed);
        auto tile = u->bridge[channel];
        if (rotateHead) {
            asc_sync_intra_wait(PIPE_V, channel);
            fence<PIPE_MTE2, PIPE_V>();
            mainHead(tile, u->cosine, u->sine);
            fence<PIPE_V, PIPE_MTE3>();
        } else {
            asc_sync_intra_wait(PIPE_MTE3, channel);
        }
        write(global<Bf>(q.qo) + core * Head, tile, Head * sizeof(Bf), 0, Rows,
              Cores * Head * sizeof(Bf), Head * sizeof(Bf));
        asc_sync_intra_arrive(PIPE_MTE3, channel);
    }
    asc_sync();
    asc_set_ctrl(ctrl);
}
}  // namespace dsv41::attention::detail::qkv

namespace dsv41::attention::detail {
template<int Stride, bool Indexed>
__aicore__ inline void project(const Qkv& args) {
    static_assert(Stride == ProjectionRows || Stride == 32);
    constexpr uint64_t defaultControl = (1ULL << 60) | (1ULL << 3);
    asc_set_ctrl(defaultControl | (asc_get_ctrl() & (1ULL << 48)));
    if ASCEND_IS_AIC { qkv::cube<Stride, Indexed>(args); }
    if ASCEND_IS_AIV { qkv::vector<Indexed>(args); }
}
}  // namespace dsv41::attention::detail
