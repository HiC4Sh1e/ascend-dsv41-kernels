// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qkv_vector.hpp"
namespace dsv41::aot::layer::qkv {
// Keep the FIX destination live through the split reduction. Subblocks
// have private UB, so query and key can share one workspace layout.
struct Workspace {
    Bf bridge[M * Head];
    float cosine[Rows * Rotary], sine[Rows * Rotary];
    Bf gamma[Query], values[Query];
    float first[Query], second[Query];
    uint8_t data[Query], groups[Chunk], scales[Chunk];
};
static_assert(sizeof(Workspace) <= 192 * 1024);
template<bool Short, class Args>
__aicore__ inline void vector(const Args& q) {
    int core = block_idx;
    int lane = asc_get_sub_block_id();
    asc_sync_intra_arrive(PIPE_V, 0);
    uint64_t ctrl = asc_get_ctrl();
    constexpr uint64_t flushModes = (1ULL << 60) | (1ULL << 48);
    asc_set_ctrl(ctrl & ~flushModes);
    auto u = (__ubuf__ Workspace*)0;
    bool main = lane == 0;
    bool rotateHead = core % 4 == 3;
    if ((main && rotateHead) || (lane == 1 && core < Rows)) {
        read(u->cosine, q.p_cos, sizeof(u->cosine));
        read(u->sine, q.p_sin, sizeof(u->sine));
    }
    if (core < Rows) read(u->gamma, global(lane ? q.kv_gamma : q.q_gamma), (lane ? Key : Query) * sizeof(Bf));
    asc_sync_block_wait(PIPE_S, SplitReady);
    auto src = q.p_combined + core * Width;
    if (lane == 0 && core < Rows) {
        read(u->first, src, Query * sizeof(float));
        read(u->second, src + Rows * Width, Query * sizeof(float));
        fence<PIPE_MTE2, PIPE_V>();
        queryRow(u->first, u->second, u->gamma, u->values, q.p_q_eps, u->data, u->groups, u->scales);
        fence<PIPE_V, PIPE_MTE3>();
        write(q.p_q_quant + core * Query, u->data, Query);
        write(q.p_scale_staging + core * Lanes, u->scales, Lanes);
        // C1 also exposes a compact scale copy.
        if constexpr (Short) {
            constexpr int groups = Query / Group;
            write(q.p_q_scale + core * groups, u->scales, groups);
        }
    }
    publish<PIPE_MTE3, QuantReady>();
    if (lane == 1 && core < Rows) {
        int64_t slot = asc_load_dev(global<uint64_t>(q.p_slots) + core);
        if (slot >= 0) {
            read(u->first, src + Query, Key * sizeof(float));
            read(u->second, src + Query + Rows * Width, Key * sizeof(float));
            fence<PIPE_MTE2, PIPE_V>();
            keyRow(u->first, u->second, u->gamma, u->values, q.p_kv_eps, u->data,
                   u->cosine + core * Rotary, u->sine + core * Rotary);
            fence<PIPE_V, PIPE_MTE3>();
            constexpr int page = 128;
            constexpr int rowBytes = Key + Key / Group * sizeof(Bf);
            write(q.p_cache + slot * rowBytes + slot / page * q.p_gap * 32, u->data, rowBytes);
        }
    }
    if (main) {
        constexpr int channel = 0;
        auto tile = u->bridge;
        if (rotateHead) {
            asc_sync_intra_wait(PIPE_V, channel);
            fence<PIPE_MTE2, PIPE_V>();
            mainHead(tile, u->cosine, u->sine);
            fence<PIPE_V, PIPE_MTE3>();
        } else {
            asc_sync_intra_wait(PIPE_MTE3, channel);
        }
        write(q.p_query + core * Head, tile, Head * sizeof(Bf), 0, Rows,
              Cores * Head * sizeof(Bf), Head * sizeof(Bf));
        asc_sync_intra_arrive(PIPE_MTE3, channel);
    }
    asc_sync();
    asc_set_ctrl(ctrl);
}
}  // namespace dsv41::aot::layer::qkv
