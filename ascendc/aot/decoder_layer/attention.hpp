// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_cube.hpp"
#include "attention_softmax.hpp"

namespace dsv41::aot::layer::attn {
template<class Args> __aicore__ inline __gm__ float* statistics(const Args& a) {
    return (__gm__ float*)a.workspace + a.workspace_shape0 / 65792 * 16384;
}

template<bool Compressed>
__aicore__ inline void loadPanel(__gm__ uint8_t* pool, __ubuf__ int* offsets, int lane) {
    // Overlap DMA of the next 16 tokens with unpack and NZ publication.
    #pragma unroll
    for (int face = 0; face < 4; ++face) {
        auto raw = ub<uint8_t>(face * 8704);
        auto nz = ub<Bf>(Faces + face * 17408);
        asc_lock(PIPE_MTE2, face);
        gather<Compressed ? 320 : 544>(raw, pool, offsets + face * 16);
        asc_unlock(PIPE_MTE2, face);
        asc_lock(PIPE_V, face);
        unpack<Compressed>(raw, nz);
        asc_unlock(PIPE_V, face);
        asc_lock(PIPE_MTE3, face);
        auto panel = l1(face < 2 ? Keys : Values);
        asc_copy_ub2l1(panel + (lane * 2 + face % 2) * 256, nz, 32, 16, 1, 48);
        asc_unlock(PIPE_MTE3, face);
    }
    asc_sync_intra_arrive(PIPE_MTE3, BothPanels);
}

template<class Args>
__aicore__ inline void query(const Args& a, int lane, int row, bool continuation) {
    auto source = Args::c1 ? a.p_query : a.query;
    read(ub<Bf>(Query), source + row * 4096 + lane * 256, 512, 4, 8, 1024, 512);
    fence<PIPE_MTE2, PIPE_V>();
    packQuery(ub<Bf>(Query), ub<Bf>(QueryNz));
    fence<PIPE_V, PIPE_MTE3>();
    asc_copy_ub2l1(l1(QueryPanel) + lane * 4096, ub<Bf>(QueryNz), 16, 16, 1, 0);
    if (lane == 0) startRow(ub<float>(State), ub<float>(Sinks), 1.f / a.attn_scale, int(continuation));
}

template<bool First>
__aicore__ inline void consume(bool last, bool split) {
    auto state = ub<float>(State), acc = ub<float>(Result);
    auto out = ub<Bf>(Output);
    if (!last) {
        if constexpr (!First) update<false, false, false>(state, acc, out);
    } else if (split) update<First, true, true>(state, acc, out);
    else update<First, true, false>(state, acc, out);
}

template<class Args>
__aicore__ inline void publish(const Args& a, int row, int lane, int slot) {
    if (lane == 0) {
        fence<PIPE_V, PIPE_MTE3>();
        if (slot < 0) write(a.o_gm + row * 4096, ub<Bf>(Output), 8192);
        else {
            write((__gm__ float*)a.workspace + slot * 8192, ub<float>(Result), 16384);
            write(statistics(a) + slot * 32, ub<float>(State), 32, 0, 2, 64, 64);
        }
        fence<PIPE_MTE3, PIPE_V>();
    }
    if (slot >= 0 && (slot & 1) && a.metadata[950] == 1) {
        asc_sync();
        asc_store_dev(a.metadata + 901 + slot - 1 + lane, 1);
    }
}

template<class Args>
__aicore__ inline void reduce(const Args& a, int worker) {
    constexpr bool compact = Args::compressed;
    // Compact records describe pairs of physical half rows. In ordinary
    // SWA mode each worker consumes its own record and optional ready word.
    auto record = a.metadata + 324 + (compact ? worker / 8 * 16 : worker * 8);
    if (!record[0]) return;
    int first = record[3], parts = record[4], row = record[2];
    if constexpr (!compact) {
        row += a.cu[record[1]];
        if (a.metadata[950] == 1) {
            auto word = a.metadata + 901 + (first & ~1) + (worker & 1);
            while (asc_load_dev(word) != 1) {}
            asc_store_dev(word, 0);
        }
        if (record[5] || (worker & 1)) return;
    }
    auto stats = ub<float>(0), values = ub<float>(4096);
    auto dst = ub<Bf>(Output);
    read(stats, statistics(a) + first * 32, 32, 0, parts * 2, 64, 64);
    int begin = compact ? worker % 8 : 0;
    for (int head = begin; head < begin + (compact ? 1 : 8); ++head) {
        read(values, (__gm__ float*)a.workspace + first * 8192 + head * 512, 2048, 0, parts, 32768, 2048);
        fence<PIPE_MTE2, PIPE_V>();
        mergeHead(stats, values, dst, head, parts);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.o_gm + row * 4096 + head * 512, dst, 1024);
        if constexpr (!compact) asc_sync();
    }
}
}  // namespace dsv41::aot::layer::attn

namespace dsv41::aot::layer {
template<class Args>
__aicore__ inline void attention(const Args& a, int core, int lane) {
    using namespace attn;
    constexpr bool compact = Args::compressed;
    if constexpr (Args::c1) shortIndex(a, core * 2 + lane);
    if ASCEND_IS_AIC { preload(a, core); }
    auto plan = a.metadata + core * 9;
    int first = a.cu[plan[1]] + plan[2], end = a.cu[plan[4]] + plan[5];
    int leading = plan[3], trailing = plan[6], count = end - first + int(trailing > 0);
    if ASCEND_IS_AIV {
        resolve(a, core, lane, first, count);
        if constexpr (!Args::mla && !Args::c1) asc_sync_block_wait(PIPE_S, 10);
        if (lane == 0 && count > 0) read(ub<float>(Sinks), a.sinks, 32);
    }
    for (int seq = 0; seq < count; ++seq) {
        int row = first + seq;
        int original = smaller(a.ori_lengths[row], 128);
        int compressed = 0;
        if constexpr (compact) compressed = smaller((Args::c1 ? a.short_lengths : a.cmp_lengths)[row], 512);
        int prefix = int(original > 0), tiles = prefix + (compressed + 127) / 128;
        int begin = seq == 0 ? leading : 0;
        int stop = seq == count - 1 && trailing > 0 ? trailing : tiles;
        bool split = begin > 0 || (seq == count - 1 && trailing > 0);
        if ASCEND_IS_AIV {
            // A packed worker may own the preceding row's tail. Do not let
            // MTE2 overwrite that query while the pack VF still reads it.
            if (seq) asc_sync();
            if (tiles == 0 && lane == 0) {
                zeroRow(ub<Bf>(Output));
                publish(a, row, lane, -1);
            }
            if (stop > begin) query(a, lane, row, begin > 0);
        }
        for (int tile = begin; tile < stop; ++tile) {
            if ASCEND_IS_AIC { multiply(tile == begin); }
            if ASCEND_IS_AIV {
                auto offsets = ub<int>(Addresses) + seq * 320;
                int valid = original;
                if (compact && tile >= prefix) {
                    int part = tile - prefix;
                    valid = smaller(128, compressed - part * 128);
                    loadPanel<true>(a.cmp, offsets + 64 + part * 64, lane);
                } else loadPanel<false>(a.ori, offsets, lane);
                asc_sync_intra_wait(PIPE_V, ScoresReady);
                if (lane == 0) {
                    softmax(ub<float>(Score), ub<Bf>(Prob), ub<float>(State), valid, a.attn_scale);
                    fence<PIPE_V, PIPE_MTE3>();
                    asc_copy_ub2l1(l1(P), ub<Bf>(Prob), 8, 8, 1, 8);
                    asc_sync_intra_arrive(PIPE_MTE3, ProbabilityReady);
                }
                asc_sync_intra_wait(PIPE_V, ProductReady);
                if (lane == 0) {
                    if (tile == begin) consume<true>(tile + 1 == stop, split);
                    else consume<false>(tile + 1 == stop, split);
                }
                // Both lanes may recycle L1 only after PV has consumed the full panel.
                fence<PIPE_V, PIPE_MTE3>();
                if (tile + 1 == stop) publish(a, row, lane, split ? plan[7] + int(seq > 0 && leading > 0) : -1);
            }
        }
    }
    if ASCEND_IS_AIC { asc_sync(); }
    if ASCEND_IS_AIV {
        if (a.metadata[900]) {
            if (compact || a.metadata[950] != 1) {
                ffts_cross_core_sync(PIPE_MTE3, ffts(12));
                asc_sync_block_wait(PIPE_S, 12);
            }
            asc_sync();
            reduce(a, core * 2 + lane);
        }
        ffts_cross_core_sync(PIPE_MTE3, ffts(14));
        asc_sync_block_wait(PIPE_S, 14);
        asc_sync();
    }
}
}  // namespace dsv41::aot::layer
