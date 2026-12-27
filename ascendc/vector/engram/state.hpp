// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../launch.hpp"

namespace dsv41::vector::engram {
struct Replay {
    Index slots, groups, query, positions, starts;
    int64_t stride, count, window, pad, requests;

    __aicore__ __forceinline__ void run(int req) const {
        if (requests <= 8 && count <= 8 && stride <= 32) {
            for (int r = 0; r < requests; ++r) {
                auto start = starts.scalar(r);
                if (start <= 0) continue;
                auto end = query.scalar(r + 1);
                for (int64_t t = query.scalar(r); t < end; ++t) {
                    auto pos = positions.scalar(t);
                    if (pos < start || pos - start >= window) continue;
                    for (int g = 0; g < count; ++g) slots.put(groups.scalar(g) * stride + t, pad);
                }
            }
        } else columns<32>(*this, req);
    }

    __simt_callee__ __forceinline__ void column(int req, int tid) const {
        int64_t start = starts[req], begin = query[req];
        if (start <= 0) return;
        int64_t end = query[req + 1];
        for (int64_t t = begin + tid; t < end; t += 32) {
            int64_t pos = positions[t];
            if (pos < start || pos - start >= window) continue;
            for (int64_t g = 0; g < count; ++g) slots.store(groups[g] * stride + t, pad);
        }
    }
};

struct Lookback {
    Address dst;
    Index mapping, computed, ids, query, graph, valid;
    int64_t stride, requests, capacity, depth, tokens;

    __aicore__ __forceinline__ void run(int row) const {
        if (capacity <= 8 && depth <= 4) {
            for (int r = 0; r < capacity; ++r) {
                int64_t state = r < requests ? mapping.scalar(r) : 0;
                int64_t n = r < requests ? computed.scalar(state) : 0;
                for (int i = 0; i < depth; ++i)
                    gm<int32_t>(dst)[r * depth + i] = i < n ? ids.scalar(state * stride + n - 1 - i) : -1;
            }
            if (graph.address) {
                for (int i = 0; i <= capacity; ++i) graph.put(i, i <= requests ? query.scalar(i) : tokens);
                valid.put(0, tokens);
            }
        } else columns<32>(*this, row);
    }

    __simt_callee__ __forceinline__ void column(int row, int tid) const {
        int64_t state = row < requests ? mapping[row] : 0;
        int64_t n = row < requests ? computed[state] : 0;
        if (!tid && graph.address) {
            graph.store(row, row <= requests ? query[row] : tokens);
            if (!row) {
                graph.store(capacity, capacity == requests ? query[requests] : tokens);
                valid.store(0, tokens);
            }
        }
        for (int64_t i = tid; i < depth; i += 32) {
            lanes<int32_t>(dst)[row * depth + i] = i < n ? ids[state * stride + n - 1 - i] : -1;
        }
    }
};
} // namespace dsv41::vector::engram
