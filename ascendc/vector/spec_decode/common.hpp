// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"

namespace dsv41::vector::spec {
using namespace AscendC;
using Bf = bfloat16_t;
constexpr int Hidden = 5120, Shard = 16160, Vocab = 8 * Shard, Tile = 2048;
#ifdef DSV41_DRAFT7
constexpr int Drafts = 7;
#else
constexpr int Drafts = 5;
#endif
constexpr int Rows = Drafts + 1, Branches = 4;

// Bisheng SIMT contracts across statements even with -ffp-contract=off.
// Normalize signed zero as required by the positive-zero reduction initializer.
__simt_callee__ inline float roundedProduct(float a, float b) {
    float product = a * b;
    return product == 0.f ? 0.f : product;
}

struct ReductionLayout {
    static constexpr int Raw = 0;
    static constexpr int Values = Tile * sizeof(Bf);
    static constexpr int Scratch = Values + Tile * sizeof(float);
    static constexpr int Output = Scratch + Tile * sizeof(float);
    static constexpr int Pitch = 8;
    static_assert(Output + 6 * Pitch * sizeof(float) <= 32 * 1024);
};

struct Index {
    uint64_t address;
    int32_t bytes;

    __aicore__ inline int64_t operator[](int64_t i) const {
        return bytes == 8 ? reinterpret_cast<__gm__ int64_t*>(address)[i]
                          : reinterpret_cast<__gm__ int32_t*>(address)[i];
    }
    __aicore__ inline void set(int64_t i, int64_t v) const {
        if (bytes == 8) reinterpret_cast<__gm__ int64_t*>(address)[i] = v;
        else reinterpret_cast<__gm__ int32_t*>(address)[i] = v;
    }
};

struct Score {
    uint64_t address;
    int32_t type;

    __aicore__ inline float operator[](int64_t i) const {
        if (type == 4) return reinterpret_cast<__gm__ float*>(address)[i];
        if (type == 2) return float(reinterpret_cast<__gm__ half*>(address)[i]);
        Bf value = reinterpret_cast<__gm__ Bf*>(address)[i]; return ToFloat(value);
    }
};

template<class T>
__aicore__ inline void transfer(__gm__ T* dst, __gm__ T* src, int count, int copies = 1) {
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(src);
    output.SetGlobalBuffer(dst);
    LocalTensor<T> tile(TPosition::VECCALC, 0, count);
    if (src) DataCopy(tile, input, count);
    else Duplicate(tile.template ReinterpretCast<uint16_t>(), uint16_t(0), count);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < copies; ++i) DataCopy(output[i * Hidden], tile, count);
}

__aicore__ inline void countDrafts(Index table, Index cu, int64_t row, int steps,
                                   __gm__ int64_t* drafted, __gm__ int64_t* verified) {
    int64_t count = 0;
    if (row >= 0)
        for (int i = 0; i < steps; ++i) count += table[row * steps + i] != -1;
    int64_t available = cu[1] - cu[0] - 1;
    *drafted = count;
    *verified = count < available ? count : available;
}
} // namespace dsv41::vector::spec
