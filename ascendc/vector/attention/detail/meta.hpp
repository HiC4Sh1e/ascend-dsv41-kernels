// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "c_api/asc_simd.h"
#include <cstdint>

namespace dsv41::vector::meta {

constexpr int kTokens = 6;
constexpr int kChannels = 64;
constexpr int kWindowTile = 1024;
constexpr int kHistoryTile = 128;
constexpr int kGraphTile = 8;
constexpr int kSlotTile = 2;
constexpr int kSlotWorkers = kTokens / kSlotTile;
static_assert(kTokens % kSlotTile == 0);
constexpr int kDmaAlign = 32;
constexpr int kChannelsPerVector = 64;
static_assert(kWindowTile % kChannelsPerVector == 0);
static_assert(kWindowTile * sizeof(int32_t) + kDmaAlign <= 192 * 1024);

// This is a by-value launch parameter. No host descriptor survives the launch.
struct Replay {
    uint64_t active, destination, quotient, remainder, query, positions;
    uint64_t table, fullCos, fullSin, ring, complete, previous, outputCos, outputSin;
    uint64_t rope[4], rows[4];
    uint64_t indices, lengths, descriptors;
    uint64_t lookback, mapping, computed, history;
    int64_t historyStride;
    uint64_t graphQuery, validCount;
    int32_t requests, depth, graph;
    int64_t queryStride, positionStride, sourceRow, sourceDim, ringStride;
    int64_t completeStride, previousStride, outputRow, outputDim;
    int32_t packedRows, splitLengths, useRing, ropeCapacity, window, slots32, position32;
};

struct SlotDescriptor {
    uint64_t slots, coordinates, flat, control;
    static constexpr int kHalfPage = 1;
    static constexpr int kRatioTwo = 2;
    static constexpr int kSkipUpdate = 4;
    static constexpr int kStrideShift = 3;
};
static_assert(sizeof(SlotDescriptor) == 4 * sizeof(int64_t));

template<class T = int32_t>
__aicore__ __forceinline__ __gm__ T* global(uint64_t address)
{
    return reinterpret_cast<__gm__ T*>(address);
}

// Each worker owns its UB. Small results occupy separate DMA-aligned records
// so adjacent graph views may safely share a GM cache line.
template<class T = int32_t>
__aicore__ __forceinline__ __ubuf__ T* local(int record = 0)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(record * kDmaAlign));
}

template<class T>
__aicore__ __forceinline__ void publish(__gm__ T* out, __ubuf__ T* data, int count = 1)
{
    copy_ubuf_to_gm_align_v2(out, data, 0, 1, count * sizeof(T), 0, 0, 0);
}

__aicore__ __forceinline__ int64_t position(const Replay& a, int token)
{
    const int64_t i = token * a.positionStride;
    return a.position32 ? global(a.positions)[i] : global<int64_t>(a.positions)[i];
}

__aicore__ __forceinline__ int endQuery(const Replay& a)
{
    return global(a.query)[a.queryStride];
}

__aicore__ __forceinline__ int positive(int x) { return x > 0 ? x : 0; }

template<int Tokens = kTokens>
__aicore__ __forceinline__ void control(const Replay& a)
{
    const int seq = *global(a.active);
    *local(0) = seq;
    *local(1) = seq >> 1;
    *local(2) = seq & 1;
    constexpr int ringBase = 3;
    if (a.useRing) {
        const int start = *global(a.query);
        const int end = endQuery(a);
        const int block = *global(a.table);
        const int used = block > 0 ? positive((end < Tokens ? end : Tokens) - start) : 0;
        *local(ringBase) = positive(seq - (end - start));
        *local(ringBase + 1) = used;
        *local(ringBase + 2) = start;
        *local(ringBase + 3) = start;
        *local(ringBase + 4) = used ? block : 0;
    }
    asc_sync();
    publish(global(a.destination), local(0));
    if (a.splitLengths) {
        publish(global(a.quotient), local(1));
        publish(global(a.remainder), local(2));
    }
    if (a.useRing) {
        copy_ubuf_to_gm_align_v2(global(a.ring), local(ringBase), 0, 5, sizeof(int32_t),
                                 0, a.ringStride * sizeof(int32_t), kDmaAlign);
    }
}

// Contiguous C2 and ordinary RoPE use a single 256-byte transfer per plane.
// For a strided C2 view, stage one channel per DMA block on both sides.
__aicore__ __forceinline__ void transfer(__gm__ float* src, __gm__ float* dst, int64_t srcDim, int64_t dstDim)
{
    const bool dense = srcDim == 1 && dstDim == 1;
    const int bursts = dense ? 1 : kChannels;
    const int bytes = dense ? kChannels * sizeof(float) : sizeof(float);
    auto tmp = local<float>();
    copy_gm_to_ubuf_align_v2(tmp, src, 0, bursts, bytes, 0, 0, false, 0, srcDim * sizeof(float), kDmaAlign);
    asc_sync();
    copy_ubuf_to_gm_align_v2(dst, tmp, 0, bursts, bytes, 0, dstDim * sizeof(float), kDmaAlign);
}

struct C2Source {
    bool complete;
    int previous;
};

__aicore__ __forceinline__ C2Source sourcePosition(const Replay& a, int row)
{
    const int p = static_cast<int>(position(a, row));
    const bool done = row < endQuery(a) && p % 2 == 1 && *global(a.table) > 0;
    return {done, done ? p - 1 : 0};
}

__aicore__ __forceinline__ void ringRow(const Replay& a, int row)
{
    const auto source = sourcePosition(a, row);
    *local<uint8_t>() = source.complete;
    *local<int64_t>(1) = source.previous;
    asc_sync();
    publish(global<uint8_t>(a.complete) + row * a.completeStride, local<uint8_t>());
    publish(global<int64_t>(a.previous) + row * a.previousStride, local<int64_t>(1));
}

template<int Tokens = kTokens>
__aicore__ __forceinline__ void sourceRow(const Replay& a, int worker)
{
    const int row = worker % Tokens;
    const int prev = sourcePosition(a, row).previous;
    const bool cosine = worker < Tokens;
    transfer(global<float>(cosine ? a.fullCos : a.fullSin) + prev * a.sourceRow,
             global<float>(cosine ? a.outputCos : a.outputSin) + row * a.outputRow, a.sourceDim, a.outputDim);
}

__aicore__ __forceinline__ void ropeRow(const Replay& a, int worker)
{
    constexpr int planes = 4;
    constexpr int records = kChannels * sizeof(float) / kDmaAlign;
    const int64_t p = position(a, worker);
    const int src = p >= 0 && p < a.ropeCapacity ? static_cast<int>(p) : 0;
    // Queue all four reads before the MTE2 -> MTE3 handoff. Keeping plane
    // indices constant also avoids spilling the launch descriptor to the stack.
    #pragma unroll
    for (int i = 0; i < planes; ++i) {
        auto from = global<float>(a.rope[i]) + src * kChannels;
        copy_gm_to_ubuf_align_v2(local<float>(i * records), from, 0, 1, kChannels * sizeof(float),
                                 0, 0, false, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    #pragma unroll
    for (int i = 0; i < planes; ++i) {
        publish(global<float>(a.rows[i]) + worker * kChannels, local<float>(i * records), kChannels);
    }
}

__simd_vf__ inline void fillWindow(__ubuf__ int32_t* dst, int start, int end, int count)
{
    const vector_bool lanes = asc_create_mask_b32(PAT_ALL);
    vector_int32_t invalid;
    asc_duplicate_scalar(invalid, -1);
    for (int i = 0; i < count; i += kChannelsPerVector) {
        vector_int32_t index, value;
        vector_bool valid;
        asc_arange(index, start + i);
        asc_lt_scalar(valid, index, end, lanes);
        asc_select(value, index, invalid, valid);
        asc_storealign(dst + i, value, lanes);
    }
}

__aicore__ __forceinline__ void windowRow(const Replay& a, int row)
{
    const int end = static_cast<int>(position(a, row)) + 1;
    const int length = end < a.window ? end : a.window;
    auto size = local(kWindowTile * sizeof(int32_t) / kDmaAlign);
    *size = length;
    auto dst = global(a.indices) + row * a.window;
    for (int offset = 0; offset < a.window; offset += kWindowTile) {
        if (offset) asc_sync();
        const int left = a.window - offset;
        const int count = left < kWindowTile ? left : kWindowTile;
        fillWindow(local(), end - length + offset, end, count);
        asc_sync();
        publish(dst + offset, local(), count);
    }
    publish(global(a.lengths) + row, size);
}

// Graph offsets do not depend on the mapping -> computed -> token chain.
// Publish a contiguous block including the terminal offset in one DMA.
template<int Tokens = kTokens>
__aicore__ __forceinline__ void graphOffsets(const Replay& a, int worker)
{
    const int begin = worker * kGraphTile;
    const int remaining = a.requests + 1 - begin;
    const int count = remaining < kGraphTile ? remaining : kGraphTile;
    #pragma unroll
    for (int i = 0; i < kGraphTile; ++i) {
        local()[i] = begin + i < 2 ? global(a.query)[i * a.queryStride] : Tokens;
    }
    *local(1) = Tokens;
    asc_sync();
    publish(global(a.graphQuery) + begin, local(), count);
    if (!worker) publish(global(a.validCount), local(1));
}

__aicore__ __forceinline__ void historyRow(const Replay& a, int row)
{
    const int request = row ? -1 : *global(a.mapping);
    const int n = request < 0 ? 0 : global(a.computed)[request];
    // Engram's three-token history fits in one DMA record.
    if (a.depth == 3) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            local()[i] = n > i ? global(a.history)[request * a.historyStride + n - 1 - i] : -1;
        }
        asc_sync();
        return publish(global(a.lookback) + row * 3, local(), 3);
    }
    for (int offset = 0; offset < a.depth; offset += kHistoryTile) {
        if (offset) asc_sync();
        const int left = a.depth - offset;
        const int count = left < kHistoryTile ? left : kHistoryTile;
        for (int i = 0; i < count; ++i) {
            const int at = n - 1 - offset - i;
            local()[i] = at < 0 ? -1 : global(a.history)[request * a.historyStride + at];
        }
        asc_sync();
        publish(global(a.lookback) + row * a.depth + offset, local(), count);
    }
}

template<int Tokens = kTokens>
__aicore__ __forceinline__ void packedRow(const Replay& a, int worker)
{
    constexpr int slotWorkers = Tokens / kSlotTile;
    static_assert(Tokens % kSlotTile == 0);
    const int row = worker / slotWorkers;
    const int begin = (worker % slotWorkers) * kSlotTile;
    const auto& d = global<SlotDescriptor>(a.descriptors)[row];
    const int control = static_cast<int>(d.control);
    const int stride = control >> SlotDescriptor::kStrideShift;
    const bool compress = control & SlotDescriptor::kRatioTwo;
    const bool skip = control & SlotDescriptor::kSkipUpdate;
    const int shift = (control & SlotDescriptor::kHalfPage) ? 6 : 7;
    const int end = endQuery(a);
    auto flat = local<int64_t>();
    constexpr int coordinateBase = (kSlotTile * sizeof(int64_t) + kDmaAlign - 1) / kDmaAlign;
    auto coordinates = local(coordinateBase);
    #pragma unroll
    for (int lane = 0; lane < kSlotTile; ++lane) {
        const int i = begin + lane;
        const int64_t slot = a.slots32 ? global(d.slots)[i * stride] : global<int64_t>(d.slots)[i * stride];
        const bool complete = !skip && (slot & 1) && static_cast<int>(position(a, i)) % 2 == 1;
        const bool valid = i < end && slot >= 0 && (!compress || complete);
        const int64_t physical = compress ? slot >> 1 : slot;
        flat[lane] = valid ? physical : -1;
        coordinates[2 * lane] = valid ? static_cast<int>(physical >> shift) : -1;
        coordinates[2 * lane + 1] = valid ? static_cast<int>(physical & ((1 << shift) - 1)) : -1;
    }
    asc_sync();
    publish(global<int64_t>(d.flat) + begin, flat, kSlotTile);
    publish(global(d.coordinates) + 2 * begin, coordinates, kSlotTile * 2);
}

}  // namespace dsv41::vector::meta
