// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "resident.hpp"

#ifdef DSV41_HOST_TEST
#define __simt_callee__
#define __gm__
#define __aicore__
#define __forceinline__ inline
#else
#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_bf16.h"
#include "acl/acl_rt.h"
#endif

namespace dsv41::vector {
using Address = uint64_t;

template<class T>
__aicore__ __forceinline__ __gm__ T* gm(Address address) {
    return reinterpret_cast<__gm__ T*>(address);
}

template<class T>
__simt_callee__ __forceinline__ __gm__ T* lanes(Address address) {
    return reinterpret_cast<__gm__ T*>(address);
}

// Engram metadata may independently use int32 or int64 storage.
struct Index {
    Address address;
    int32_t width;

    __aicore__ __forceinline__ int64_t scalar(int64_t i) const {
        return width == 8 ? gm<int64_t>(address)[i] : gm<int32_t>(address)[i];
    }
    __aicore__ __forceinline__ void put(int64_t i, int64_t value) const {
        if (width == 8) gm<int64_t>(address)[i] = value;
        else gm<int32_t>(address)[i] = static_cast<int32_t>(value);
    }

    __simt_callee__ __forceinline__ int64_t operator[](int64_t i) const {
        return width == 8 ? lanes<int64_t>(address)[i] : lanes<int32_t>(address)[i];
    }
    __simt_callee__ __forceinline__ void store(int64_t i, int64_t value) const {
        if (width == 8) lanes<int64_t>(address)[i] = value;
        else lanes<int32_t>(address)[i] = static_cast<int32_t>(value);
    }
};

__simt_callee__ __forceinline__ float as_float(uint32_t u) {
    return __builtin_bit_cast(float, u);
}

#ifdef DSV41_HOST_TEST
using BFloat = uint16_t;
__aicore__ __forceinline__ uint16_t bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (u + 0x7fffU + ((u >> 16) & 1)) >> 16;
}

__aicore__ __forceinline__ float widen(uint16_t x) {
    return as_float(uint32_t(x) << 16);
}

#else
using BFloat = bfloat16_t;
__simt_callee__ __forceinline__ BFloat bf16(float x) { return __float2bfloat16_rn(x); }
__simt_callee__ __forceinline__ float widen(BFloat x) { return __bfloat162float(x); }

template<int Threads, class Op>
__simt_vf__ __launch_bounds__(Threads) inline void columnsVF(Op op, int row) {
    op.column(row, threadIdx.x);
}
#endif

template<int Threads, class Op>
__aicore__ __forceinline__ void columns(Op op, int row) {
#ifdef DSV41_HOST_TEST
    for (int tid = 0; tid < Threads; ++tid) op.column(row, tid);
#else
    asc_vf_call<columnsVF<Threads, Op>>(dim3(Threads), op, row);
#endif
}

#ifndef DSV41_HOST_TEST
template<class Op>
__vector__ __global__ __aicore__ __schedmode__(1) void execute(Op op, int blocks, int grid) {
    for (int i = block_idx; i < blocks; i += grid) op.run(i);
}
#endif

template<class Op>
inline void launch(Op op, int blocks, void* stream) {
    const int grid = residentGrid(blocks);
#ifdef DSV41_HOST_TEST
    for (int block = 0; block < grid; ++block)
        for (int i = block; i < blocks; i += grid) op.run(i);
#else
    execute<Op><<<grid, 0, static_cast<aclrtStream>(stream)>>>(op, blocks, grid);
#endif
}
} // namespace dsv41::vector
