// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rank.hpp"
#include "index_score.hpp"

namespace dsv41::attention::detail {
struct Reindex {
    __gm__ void *query, *queryScale, *weight, *key, *keyScale, *table;
    __gm__ void *position, *cu, *used, *candidate, *count, *scores, *output, *length, *gather;
    int64_t keyStride, scaleStride;
};

// All producers here are vector stores (queries, weights, cache pages
// and gathered tiles). Publish once to the AIV group, then release each
// paired Cube. No Cube-to-Cube or return acknowledgement is required.
__aicore__ inline void gridBarrier() {
    constexpr int ready = 1;
    constexpr int broadcast = 1 | (ready << 8);
    constexpr int cross = broadcast | (2 << 4);
    if ASCEND_IS_AIC {
        asc_sync();
        asc_sync_block_wait(PIPE_S, ready);
    }
    if ASCEND_IS_AIV {
        ffts_cross_core_sync(PIPE_MTE3, broadcast);
        asc_sync_block_wait(PIPE_MTE3, ready);
        ffts_cross_core_sync(PIPE_MTE3, cross);
        fence<PIPE_MTE3, PIPE_MTE2>();
    }
}

namespace consumer {
using namespace index_score;
constexpr int Rows = ProjectionRows;
constexpr int Workers = 32;
constexpr int Top = 512;
constexpr int Candidates = 2048;
constexpr int TokensPerBlock = 8;
constexpr int ScoreStride = 32768;
constexpr int MaxKeys = Candidates * TokensPerBlock;
constexpr int BlocksPerTile = Tile / TokensPerBlock;
constexpr int TilesPerRow = MaxKeys / Tile;
constexpr int PageBytes = Tile * (KeyBytes + ScaleBytes);
constexpr int FirstCredit = 2;
constexpr int ScoreReady = 5;

template<class T = int>
__aicore__ inline __gm__ T* global(__gm__ void * p) { return (__gm__ T*)p; }

template<class T>
__aicore__ inline __ubuf__ T* local(int offset) { return (__ubuf__ T*)(uintptr_t)offset; }

__aicore__ inline int smaller(int x, int y) { return x < y ? x : y; }
__aicore__ inline int positive(int x) { return x < 0 ? 0 : x; }
__aicore__ inline int ceilDiv(int x, int y) { return (x + y - 1) / y; }

// Very long requests are pruned to at most 2048 blocks by the producer.
// Pack one tile per worker, repeating the final block to complete the DMA.
__aicore__ inline void gatherKeys(const Reindex& a, int live) {
    int worker = block_idx * 2 + asc_get_sub_block_id();
    auto tile = local<uint8_t>(0);
    for (int i = worker; i < live * TilesPerRow; i += Workers * 2) {
        int row = i / TilesPerRow;
        int start = i % TilesPerRow * BlocksPerTile;
        int count = global(a.count)[row];
        if (start >= count) continue;
        auto ids = global(a.candidate) + row * Candidates;
        for (int j = 0; j < BlocksPerTile; ++j) {
            int id = positive(ids[smaller(start + j, count - 1)]);
            int64_t page = global(a.table)[id / BlocksPerTile];
            int sub = id % BlocksPerTile;
            constexpr int blockBytes = TokensPerBlock * KeyBytes;
            constexpr int blockScaleBytes = TokensPerBlock * ScaleBytes;
            read(tile + j * blockBytes, global<uint8_t>(a.key) + page * a.keyStride + sub * blockBytes, blockBytes);
            read(tile + Tile * KeyBytes + j * blockScaleBytes,
                 global<uint8_t>(a.keyScale) + page * a.scaleStride + sub * blockScaleBytes, blockScaleBytes);
        }
        fence<PIPE_MTE2, PIPE_MTE3>();
        write(global<uint8_t>(a.gather) + i * PageBytes, tile, PageBytes);
        fence<PIPE_MTE3, PIPE_MTE2>();
    }
}

struct Workspace {
    static constexpr int Output = 0;
    static constexpr int Total = Output + Top * sizeof(int);
    static constexpr int Flags = Total + 32;
    static constexpr int Ids = Flags + ScoreStride * sizeof(uint16_t);
    static constexpr int Keys = Ids + Candidates * sizeof(int);
    static constexpr int Winners = Keys + MaxKeys * sizeof(uint16_t);
    static constexpr int Sorted = Winners + MaxKeys * sizeof(uint16_t);
    static_assert(Sorted + Top * sizeof(uint16_t) <= 192 * 1024);
};

__simd_vf__ inline void storeScore(__ubuf__ bfloat16_t* dot, __ubuf__ bfloat16_t* weight,
                                  __ubuf__ uint16_t* result) {
    asc_storealign(result, weightedScore(dot, weight), asc_create_mask_b16(PAT_ALL));
    asc_mem_bar(VST_VLD);
}

template<int Ratio, bool Gathered>
__aicore__ inline void score(const Reindex& a, int size, int live) {
    // Sparse rows use five independent workers each. In the direct path
    // two adjacent rows share the same keys, doubling key-page reuse.
    constexpr int groups = Gathered ? Rows : Rows / 2;
    constexpr int team = Workers / groups;
    constexpr int depth = Ratio == 1 ? MaxDepth : 2;
    int group = block_idx / team;
    int start = block_idx % team;
    int first = Gathered ? smaller(group, Rows - 2) : group * 2;
    bool active = group < groups && (Gathered ? group : first) < live;
    int tiles = ceilDiv(size, Tile);
    if constexpr (Gathered) {
        if (active) tiles = ceilDiv(global(a.count)[group], BlocksPerTile);
    }
    active = active && start < tiles;
    if ASCEND_IS_AIC {
        if (active) {
            loadPair(global<uint8_t>(a.query), global<uint8_t>(a.queryScale), first);
            Pages pages{global<uint8_t>(a.key), global<uint8_t>(a.keyScale), global(a.table), a.keyStride};
            __gm__ uint8_t* packed = nullptr;
            if constexpr (Gathered) packed = global<uint8_t>(a.gather) + group * TilesPerRow * PageBytes;
            int slot = 0;
            for (int t = start; t < tiles; t += team) {
                multiply<Ratio, Gathered, FirstCredit>(pages, size, t, slot, packed);
                slot = (slot + 1) % depth;
            }
            #pragma unroll
            for (int i = 0; i < depth; ++i) {
                asc_sync_intra_wait(PIPE_FIX, FirstCredit + i);
                asc_sync_intra_wait(PIPE_FIX, FirstCredit + i + PeerOffset);
            }
        }
    }
    if ASCEND_IS_AIV {
        if (active) {
            #pragma unroll
            for (int i = 0; i < depth; ++i) asc_sync_intra_arrive(PIPE_V, FirstCredit + i);
            int lane = asc_get_sub_block_id();
            int row = Gathered ? group : first + lane;
            constexpr int rawOffset = depth * BridgeBytes;
            constexpr int weightOffset = rawOffset + 256;
            constexpr int resultOffset = weightOffset + 256;
            auto raw = local<float>(rawOffset);
            auto head = local<bfloat16_t>(weightOffset);
            read(raw, global<float>(a.weight) + row * Heads, Heads * sizeof(float));
            fence<PIPE_MTE2, PIPE_V>();
            weights(raw, head);
            int slot = 0;
            for (int t = start; t < tiles; t += team) {
                int credit = FirstCredit + slot;
                auto result = local<uint16_t>(resultOffset) + slot * Tile;
                asc_sync_intra_wait(PIPE_V, credit);
                asc_lock(PIPE_V, slot);
                storeScore(bridge(slot), head, result);
                asc_unlock(PIPE_V, slot);
                asc_sync_intra_arrive(PIPE_V, credit);
                if (!Gathered || lane == group - first) {
                    asc_lock(PIPE_MTE3, slot);
                    write(global<uint16_t>(a.scores) + row * ScoreStride + t * Tile, result, Tile * sizeof(uint16_t));
                    asc_unlock(PIPE_MTE3, slot);
                }
                slot = (slot + 1) % depth;
            }
        }
        if constexpr (Ratio == 1) {
            // Candidate DMA is independent of the score exchange. Issue it
            // while the last matmul and the score stores drain.
            static_assert(Workspace::Ids >= MaxDepth * (BridgeBytes + Tile * sizeof(uint16_t)) + 512);
            int owner = 2 * block_idx + asc_get_sub_block_id();
            if (owner < live)
                read(local<int>(Workspace::Ids), global(a.candidate) + owner * Candidates,
                     Candidates * sizeof(int));
        }
        ffts_cross_core_sync(PIPE_MTE3, 1 | (ScoreReady << 8));
        asc_sync_block_wait(PIPE_MTE2, ScoreReady);
    }
}

__simd_vf__ inline void sequence(__ubuf__ int* dst, int start, int limit) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t invalid;
    asc_duplicate_scalar(invalid, -1, all);
    for (int i = 0; i < Top; i += 64) {
        vector_int32_t ids;
        vector_bool valid;
        asc_arange(ids, start + i);
        asc_lt_scalar(valid, ids, limit, all);
        asc_select(ids, ids, invalid, valid);
        asc_storealign(dst + i, ids, all);
    }
}

// The direct C1 tensor carries all scores. Gather adjacent scores in one
// word and mask each half independently at the causal boundary.
__simd_vf__ inline void selectPairs(__ubuf__ int* ids, __ubuf__ uint32_t* data, __ubuf__ uint32_t* keys,
                                   int count, int seen, int length) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t lane, pair, mask, zero, low;
    asc_arange((vector_int32_t&)lane, 0);
    asc_duplicate_scalar(pair, 3, all);
    asc_and(pair, lane, pair, all);
    asc_duplicate_scalar(mask, ScoreStride / 2 - 1, all);
    asc_duplicate_scalar(zero, 0, all);
    asc_duplicate_scalar(low, 65535, all);
    for (int i = 0; i < length; i += Tile) {
        vector_uint32_t block, index, address, value, tail;
        vector_bool valid;
        asc_shiftright_scalar(block, lane, 2, all);
        asc_add_scalar(block, block, i / TokensPerBlock, all);
        asc_gather((vector_int32_t&)index, ids, block, all);
        asc_shiftleft_scalar(index, index, 2, all);
        asc_add(index, index, pair, all);
        asc_and(address, index, mask, all);
        asc_gather(value, data, address, all);
        asc_lt_scalar(valid, block, count, all);
        asc_select(value, value, zero, valid);
        asc_lt_scalar(valid, index, (seen + 1) / 2, all);
        asc_select(value, value, zero, valid);
        asc_and(tail, value, low, all);
        asc_lt_scalar(valid, index, seen / 2, all);
        asc_select(value, value, tail, valid);
        asc_storealign(keys + i / 2, value, all);
    }
    asc_mem_bar(VST_VLD);
}

__simd_callee__ inline vector_int32_t tokenOf(__ubuf__ int* ids, vector_int32_t index, vector_bool all) {
    vector_uint32_t block, mask;
    vector_int32_t offset, token;
    asc_shiftright_scalar(block, (vector_uint32_t&)index, 3, all);
    asc_duplicate_scalar(mask, Candidates - 1, all);
    asc_and(block, block, mask, all);
    asc_gather(token, ids, block, all);
    asc_duplicate_scalar(offset, TokensPerBlock - 1, all);
    asc_and(offset, index, offset, all);
    asc_shiftleft_scalar(token, token, 3, all);
    asc_add(token, token, offset, all);
    return token;
}

__simd_callee__ inline vector_int32_t clip(vector_int32_t value, vector_int32_t index, vector_int32_t token,
                                           int count, int limit, int invalid, vector_bool all) {
    vector_int32_t pad;
    vector_bool valid;
    asc_duplicate_scalar(pad, invalid, all);
    asc_lt_scalar(valid, index, count * TokensPerBlock, all);
    asc_select(value, value, pad, valid);
    asc_ge_scalar(valid, token, 0, all);
    asc_select(value, value, pad, valid);
    asc_lt_scalar(valid, token, limit, all);
    asc_select(value, value, pad, valid);
    return value;
}

__simd_vf__ inline void maskGather(__ubuf__ int* ids, __ubuf__ uint16_t* keys, int count, int seen, int length) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (int i = 0; i < length; i += 64) {
        vector_int32_t index, score;
        asc_arange(index, i);
        asc_loadalign_unpack((vector_uint16_t&)score, keys + i);
        score = clip(score, index, tokenOf(ids, index, all), count, seen, 0, all);
        asc_storealign_pack((__ubuf__ uint32_t*)(keys + i), (vector_uint32_t&)score, all);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void maskTail(__ubuf__ uint16_t* keys, int seen, int length) {
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, 0, all);
    for (int i = length - 3 * Tile; i < length; i += Tile) {
        vector_bool valid;
        vector_uint16_t index, value;
        asc_arange((vector_int16_t&)index, (int16_t)i);
        asc_lt_scalar(valid, index, (uint16_t)seen, all);
        asc_loadalign(value, keys + i);
        asc_select(value, value, zero, valid);
        asc_storealign(keys + i, value, all);
    }
    asc_mem_bar(VST_VLD);
}

// Scatter the winners into a bitmap to deduplicate and restore chronological
// order. The gathered path stays in candidate space until final expansion:
// its physical token numbers may exceed the uint16 range.
template<int Ratio, bool Gathered>
__simd_vf__ inline void publishTop(__ubuf__ uint16_t* flags, __ubuf__ uint16_t* sorted,
                                  __ubuf__ uint16_t* winners, __ubuf__ int* ids, __ubuf__ int* total,
                                  __ubuf__ int* output, int extent, int count, int limit) {
    vector_bool words = asc_create_mask_b16(PAT_ALL);
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero, one, empty;
    asc_duplicate_scalar(zero, 0, words);
    asc_duplicate_scalar(one, 1, words);
    asc_duplicate_scalar(empty, -1, words);
    for (int i = 0; i < extent; i += Tile) asc_storealign(flags + i, zero, words);
    for (int i = 0; i < Top; i += Tile) asc_storealign(sorted + i, empty, words);
    if constexpr (Ratio == 1) {
        for (int i = 0; i < Top; i += 64) {
            vector_int32_t index;
            asc_loadalign_unpack((vector_uint16_t&)index, winners + i);
            auto token = tokenOf(ids, index, all);
            auto valid = clip(Gathered ? index : token, index, token, count, limit, 65535, all);
            asc_storealign_pack((__ubuf__ uint32_t*)(winners + i), (vector_uint32_t&)valid, all);
        }
    }
    asc_mem_bar(VST_VLD);
    int bound = Ratio == 2 ? limit : (Gathered ? MaxKeys : ScoreStride);
    for (int i = 0; i < Top; i += Tile) {
        vector_uint16_t index;
        vector_bool valid;
        asc_loadalign(index, winners + i);
        asc_lt_scalar(valid, index, (uint16_t)bound, words);
        asc_scatter(flags, one, index, valid);
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t counts = zero;
    vector_store_unalign cursor;
    sprclr(SPR_AR);
    for (int i = 0; i < extent; i += Tile) {
        vector_uint16_t bits, token, packed;
        vector_bool valid;
        asc_loadalign(bits, flags + i);
        asc_add(counts, counts, bits, words);
        asc_arange((vector_int16_t&)token, (int16_t)i);
        asc_eq_scalar(valid, bits, 1, words);
        vsqz(packed, token, valid, MODE_STORED);
        vstur(cursor, packed, sorted, POST_UPDATE);
    }
    vstar(cursor, sorted);
    vector_uint32_t mask, lo, hi, sum;
    asc_duplicate_scalar(mask, 65535, all);
    asc_and(lo, (vector_uint32_t&)counts, mask, all);
    asc_shiftright_scalar(hi, (vector_uint32_t&)counts, 16, all);
    asc_add(lo, lo, hi, all);
    asc_reduce_sum(sum, lo, all);
    asc_storealign_1st(total, (vector_int32_t&)sum);
    asc_mem_bar(VST_VLD);
    for (int i = 0; i < Top; i += 64) {
        vector_bool missing;
        vector_int32_t index, pad, value;
        asc_loadalign_unpack((vector_uint16_t&)index, sorted + i);
        asc_eq_scalar(missing, index, 65535, all);
        asc_duplicate_scalar(pad, -1, all);
        if constexpr (Gathered) index = tokenOf(ids, index, all);
        asc_select(value, pad, index, missing);
        asc_storealign(output + i, value, all);
    }
    asc_mem_bar(VST_VLD);
}

template<int Ratio, bool Gathered>
__aicore__ inline void select(const Reindex& a, int row, int size, int live, int limit) {
    auto flags = local<uint16_t>(Workspace::Flags);
    auto ids = local<int>(Workspace::Ids);
    auto keys = local<uint16_t>(Workspace::Keys);
    auto winners = local<uint16_t>(Workspace::Winners);
    auto sorted = local<uint16_t>(Workspace::Sorted);
    auto total = local<int>(Workspace::Total);
    auto out = local<int>(Workspace::Output);
    auto scores = global<uint16_t>(a.scores) + row * ScoreStride;
    int count = 0, extent, length;
    if constexpr (Ratio == 2) {
        length = extent = ceilDiv(size, 2 * Tile) * (2 * Tile);
        int seen = (2 * size + global(a.count)[0] - live + row + 1) / 2;
        read(keys, scores, length * sizeof(uint16_t));
        fence<PIPE_MTE2, PIPE_V>();
        maskTail(keys, seen, length);
        limit = positive(smaller(limit, seen));
    } else {
        count = global(a.count)[row];
        int seen = size - live + row + 1;
        length = ceilDiv(count, 2 * BlocksPerTile) * (2 * Tile);
        if (length < Top) length = Top;
        if constexpr (Gathered) {
            extent = length;
            if (count) read(keys, scores, ceilDiv(count, BlocksPerTile) * Tile * sizeof(uint16_t));
            fence<PIPE_MTE2, PIPE_V>();
            maskGather(ids, keys, count, seen, length);
        } else {
            extent = ceilDiv(size, Tile) * Tile;
            read(flags, scores, extent * sizeof(uint16_t));
            fence<PIPE_MTE2, PIPE_V>();
            selectPairs(ids, (__ubuf__ uint32_t*)flags, (__ubuf__ uint32_t*)keys, count, seen, length);
        }
    }
    rank<Top>(keys, length, winners);
    publishTop<Ratio, Gathered>(flags, sorted, winners, ids, total, out, extent, count, limit);
    fence<PIPE_V, PIPE_MTE3>();
    write(global(a.output) + row * Top, out, Top * sizeof(int));
    write(global(a.length) + row, total, sizeof(int));
}

__aicore__ inline void publishSequence(__gm__ void * out, int row, int start, int limit) {
    auto ids = local<int>(Workspace::Output);
    sequence(ids, start, limit);
    fence<PIPE_V, PIPE_MTE3>();
    write(global(out) + row * Top, ids, Top * sizeof(int));
}
}  // namespace consumer

template<int Ratio>
__aicore__ inline void reindex(const Reindex& a) {
    using namespace consumer;
    int size = global(a.used)[0];
    int live = global(a.cu)[1];
    bool gathered = Ratio == 1 && size > ScoreStride;
    if (size > Top) {
        if (gathered) {
            if ASCEND_IS_AIV { gatherKeys(a, live); }
            gridBarrier();
            score<Ratio, true>(a, size, live);
        } else {
            score<Ratio, false>(a, size, live);
        }
    }
    if ASCEND_IS_AIV {
        int row = block_idx * 2 + asc_get_sub_block_id();
        if (row < Rows) {
            int limit = 0;
            if (row < live) {
                int position = int(global<int64_t>(a.position)[row] + 1);
                limit = positive(smaller(position / Ratio, Ratio == 1 ? size - live + row + 1 : size));
            }
            if (size <= Top || row >= live) {
                publishSequence(a.output, row, 0, limit);
                asc_store_dev((__gm__ uint32_t*)(global(a.length) + row), (uint32_t)limit);
            } else if (gathered) {
                select<Ratio, true>(a, row, size, live, limit);
            } else {
                select<Ratio, false>(a, row, size, live, limit);
            }
        }
    }
    asc_sync();
}
}  // namespace dsv41::attention::detail
