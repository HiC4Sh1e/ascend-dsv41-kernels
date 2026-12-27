// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"

namespace dsv41::vector::schedule {
using Word = int32_t;
using Global = __gm__ Word*;
using Local = __ubuf__ Word*;
constexpr int kPlanWords = 1024;
constexpr int kRows = 6;
constexpr int kParts = 5;
constexpr int kTopK = 512;

__aicore__ inline Global words(uint64_t address) {
    return reinterpret_cast<Global>(address);
}

__aicore__ inline int position(uint64_t address, bool wide, int row) {
    return wide ? static_cast<int>(reinterpret_cast<__gm__ int64_t*>(address)[row]) : words(address)[row];
}

__aicore__ inline int clamp(int value, int low, int high) {
    return value < low ? low : (value > high ? high : value);
}

// All local offsets are in INT32 words. The two DMA helpers support partial records.
__aicore__ inline void load(Local dst, Global src, int count) {
    copy_gm_to_ubuf_align_v2(dst, src, 0, 1, count * sizeof(Word), 0, 0, false, 0, 0, 0);
}

__aicore__ inline void store(Global dst, Local src, int count) {
    copy_ubuf_to_gm_align_v2((__gm__ void*)dst, (__ubuf__ void*)src, 0, 1, count * sizeof(Word), 0, 0, 0);
}

template<pipe_t Source, pipe_t Destination>
__aicore__ inline void fence() {
    set_flag(Source, Destination, EVENT_ID0);
    wait_flag(Source, Destination, EVENT_ID0);
}

__aicore__ inline AscendC::LocalTensor<Word> buffer(int offset, int count) {
    return AscendC::LocalTensor<Word>(AscendC::TPosition::VECCALC, offset * sizeof(Word), count);
}

__aicore__ inline Local local(int offset = 0) {
    return reinterpret_cast<Local>(offset * sizeof(Word));
}

__aicore__ inline void zeros(Global dst, int count) {
    AscendC::Duplicate(buffer(0, kPlanWords), Word(0), kPlanWords);
    fence<PIPE_V, PIPE_MTE3>();
    store(dst, local(), count);
}
}  // namespace dsv41::vector::schedule
