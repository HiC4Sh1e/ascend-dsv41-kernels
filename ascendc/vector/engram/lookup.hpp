// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../launch.hpp"

namespace dsv41::vector::engram {
constexpr int Heads = 24, LocalHeads = 3, Width = 256;


template<int Tokens>
struct History {
    static constexpr int LayerRows = Tokens * LocalHeads;
    Address ids, positions, query, valid, prior;
    Index map, mult, prime, offset;
    Address active;
    int32_t pad, image, imagePad, rows;

    __simt_callee__ __forceinline__ bool dead(int id) const {
        return id == image || id == imagePad;
    }

    __simt_callee__ __forceinline__ int request(int token) const {
        auto ends = lanes<int32_t>(query);
        int lo = 0, hi = rows - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (ends[mid + 1] <= token) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    __simt_callee__ __forceinline__ int64_t startPos(int req) const {
        int index = lanes<int32_t>(query)[req];
        return lanes<int64_t>(positions)[index < Tokens ? index : Tokens - 1];
    }

    // One warp owns the adjacent mask bytes for both entry points.
    __simt_callee__ __forceinline__ void writeMask(int token, bool invert) const {
        int id = lanes<int64_t>(positions)[token] >= startPos(request(token)) ? lanes<int32_t>(ids)[token] : 0;
        bool keep = token < lanes<int32_t>(valid)[0] && !dead(id);
        lanes<uint8_t>(active)[token] = keep != invert;
    }

    __simt_callee__ __forceinline__ int64_t roll(int token, int layer, int order) const {
#ifndef DSV41_HOST_TEST
        // Lanes 0..3 compute independent shifts. Broadcast the first stop
        // before forming the ordered prefix XOR, including unknown history.
        int lane = threadIdx.x % 32;
        int s = lane % 4;
        int lo;
        int64_t first;
        if (rows <= 32) {
            int end = lanes<int32_t>(query)[lane < rows ? lane + 1 : rows];
            lo = __builtin_popcount(asc_ballot(lane < rows - 1 && end <= token));
            int index = lanes<int32_t>(query)[lane < rows ? lane : 0];
            auto p = lanes<int64_t>(positions)[index < Tokens ? index : Tokens - 1];
            first = asc_shfl(p, lo);
        } else {
            lo = request(token);
            first = startPos(lo);
        }
        auto pos = lanes<int64_t>(positions);
        int64_t prev = pos[token] - s;
        int64_t col = first - 1 - prev;
        int h = lanes<int32_t>(prior)[lo * 3 + (col >= 0 && col < 3 ? col : 0)];
        int raw = col < 0 ? lanes<int32_t>(ids)[token >= s ? token - s : 0] : col < 3 ? h : -1;
        bool known = col < 0 || raw >= 0;
        bool validToken = token < lanes<int32_t>(valid)[0];
        int64_t v = map[validToken && known && !dead(raw) ? raw : 0];
        bool stop = !validToken || prev < 0 || (known && (dead(raw) || v == -1));
        bool blocked = (asc_ballot(stop) & ((2U << s) - 1)) != 0;
        uint64_t term = uint64_t(blocked || !known ? pad : v) * uint64_t(mult[layer * 4 + s]);
        if (s >= order) term = 0;
        return int64_t(asc_shfl(term, 0) ^ asc_shfl(term, 1) ^ asc_shfl(term, 2) ^ asc_shfl(term, 3));
#else
        int lo = request(token);
        auto pos = lanes<int64_t>(positions);
        int64_t start = startPos(lo);
        auto batch = lanes<int32_t>(ids);
        bool blocked = token >= lanes<int32_t>(valid)[0];
        uint64_t rolling = 0;
        for (int s = 0; s < order; ++s) {
            int64_t prev = pos[token] - s;
            int64_t col = start - 1 - prev;
            int raw = prev >= start ? batch[token >= s ? token - s : 0]
                      : col < 3 ? lanes<int32_t>(prior)[lo * 3 + col] : -1;
            bool known = prev >= start || raw >= 0;
            blocked |= prev < 0 || (known && dead(raw));
            int64_t value = pad;
            if (!blocked && known) {
                int64_t compressed = map[raw];
                blocked = compressed == -1;
                if (!blocked) value = compressed;
            }
            // Wrap multiply before XOR, then use signed remainder like tl.int64.
            rolling ^= uint64_t(value) * uint64_t(mult[layer * 4 + s]);
        }
        return static_cast<int64_t>(rolling);
#endif
    }

    __simt_callee__ __forceinline__ int32_t bucket(int64_t rolling, int layer, int head) const {
        int i = layer * Heads + head;
        return static_cast<int32_t>(rolling % prime[i] + offset[i]);
    }
};

template<int Tokens>
struct Hash {
    static constexpr int LayerRows = Tokens * LocalHeads;
    History<Tokens> inputs;
    Address dst;
    bool invert;

    __aicore__ __forceinline__ void run(int block) const {
        columns<32>(*this, block);
    }

    __simt_callee__ __forceinline__ void column(int block, int tid) const {
        if (block == 2 * LayerRows) {
            if (tid < Tokens) inputs.writeMask(tid, invert);
            return;
        }
        int token = block / 6, layer = block / 3 % 2;
        int first = block % 3 * 8;
        int64_t rolling = inputs.roll(token, layer, 2 + block % 3);
        if (tid >= 8) return;
        int head = first + tid;
        lanes<int32_t>(dst)[(token * 2 + layer) * Heads + head] = inputs.bucket(rolling, layer, head);
    }
};

__simt_callee__ __forceinline__ float e8m0(uint8_t code) {
    return as_float(!code ? 0x00400000U : code == 255 ? 0x7fc00000U : uint32_t(code) << 23);
}

__simt_callee__ __forceinline__ float e4m3(uint8_t code) {
    uint32_t magnitude = code & 127;
    uint32_t sign = uint32_t(code >> 7) << 31;
    uint32_t small = __builtin_bit_cast(uint32_t, float(magnitude) * 0x1p-9f);
    uint32_t normal = (magnitude + (120 << 3)) << 20;
    return as_float(sign | (magnitude < 8 ? small : magnitude == 127 ? 0x7fc00000U : normal));
}

template<bool MX>
struct TableRow {
    Address codes, scales, output;
    int64_t local;
    bool owned;

    __simt_callee__ __forceinline__ void column(int row, int col) const {
        auto dst = lanes<BFloat>(output) + row * Width;
        if (!owned) {
            dst[col] = bf16(0.f);
            return;
        }
        int64_t i = local * Width + col;
        int64_t scale = i >> 5;
        float factor = MX ? e8m0(lanes<uint8_t>(scales)[scale]) : lanes<float>(scales)[scale];
        float value = MX ? e4m3(lanes<uint8_t>(codes)[i]) : float(lanes<int8_t>(codes)[i]);
        dst[col] = bf16(value * factor);
    }
};

struct Table {
    Address codes, scales;
    int64_t lower, upper;
};

template<int Tokens>
struct Pair {
    static constexpr int LayerRows = Tokens * LocalHeads;
    Table first, second;
    Address dst;
    int32_t head;
    bool mx;

    __aicore__ __forceinline__ void store(int block, int64_t src) const {
        auto table = block >= LayerRows ? second : first;
        bool owned = src >= table.lower && src < table.upper;
        int64_t local = owned ? src - table.lower : 0;
        if (mx) columns<Width>(TableRow<true>{table.codes, table.scales, dst, local, owned}, block);
        else columns<Width>(TableRow<false>{table.codes, table.scales, dst, local, owned}, block);
    }
};

template<int Tokens>
struct Lookup {
    static constexpr int LayerRows = Tokens * LocalHeads;
    Pair<Tokens> pair;
    Address hashes;

    __aicore__ __forceinline__ void run(int block) const {
        int row = block % LayerRows, layer = block / LayerRows;
        int index = (row / LocalHeads * 2 + layer) * Heads + pair.head + row % LocalHeads;
        pair.store(block, gm<int32_t>(hashes)[index]);
    }
};

template<int Tokens>
struct HashLookup {
    static constexpr int LayerRows = Tokens * LocalHeads;
    History<Tokens> inputs;
    Pair<Tokens> pair;

    __aicore__ __forceinline__ void run(int block) const {
        if (block == 2 * LayerRows) {
            columns<32>(*this, block);
            return;
        }
        int layer = block / LayerRows, row = block % LayerRows;
        int head = pair.head + row % LocalHeads, token = row / LocalHeads;
        int lo = 0, hi = inputs.rows - 1;
        auto ends = gm<int32_t>(inputs.query);
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (ends[mid + 1] <= token) lo = mid + 1;
            else hi = mid;
        }
        auto positions = gm<int64_t>(inputs.positions);
        int64_t start = positions[ends[lo] < Tokens ? ends[lo] : Tokens - 1];
        int index = layer * Heads + head;
        int64_t prime = inputs.prime.scalar(index), offset = inputs.offset.scalar(index);
        bool blocked = token >= gm<int32_t>(inputs.valid)[0];
        uint64_t rolling = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int64_t prev = positions[token] - i, col = start - 1 - prev;
            int raw = prev >= start ? gm<int32_t>(inputs.ids)[token >= i ? token - i : 0]
                      : col < 3 ? gm<int32_t>(inputs.prior)[lo * 3 + col] : -1;
            bool known = prev >= start || raw >= 0;
            blocked |= prev < 0 || (known && (raw == inputs.image || raw == inputs.imagePad));
            int64_t compressed = inputs.map.scalar(!blocked && known ? raw : 0);
            blocked |= known && compressed == -1;
            if (i < 2 + head / 8)
                rolling ^= uint64_t(blocked || !known ? inputs.pad : compressed) *
                           uint64_t(inputs.mult.scalar(layer * 4 + i));
        }
        int32_t src = int64_t(rolling) % prime + offset;
        pair.store(block, src);
    }

    __simt_callee__ __forceinline__ void column(int, int tid) const {
        if (tid < Tokens) inputs.writeMask(tid, false);
    }
};
} // namespace dsv41::vector::engram
