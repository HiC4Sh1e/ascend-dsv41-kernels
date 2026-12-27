// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention.hpp"

namespace dsv41::attention::detail {
// Each bin contains the cumulative count through its byte value. The first
// bin reaching the requested order statistic is the next byte of the cutoff.
template<bool Low>
__simd_callee__ inline vector_uint16_t cutoffByte(__ubuf__ uint16_t* keys, int length,
                                                  int order, vector_uint16_t high) {
    vector_bool words = asc_create_mask_b16(PAT_ALL);
    vector_bool bytes = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t zero, full, left, right;
    asc_duplicate_scalar(zero, 0, words);
    asc_duplicate_scalar(full, -1, words);
    left = right = zero;
    for (int i = 0; i < length; i += 256) {
        vector_uint16_t x, y;
        asc_loadalign(x, keys + i);
        asc_loadalign(y, keys + i + 128);
        if constexpr (Low) {
            // Saturate all other high-byte buckets without changing the order statistic.
            vector_uint16_t xh, yh;
            vector_bool less, greater;
            asc_shiftright_scalar(xh, x, 8, words);
            asc_shiftright_scalar(yh, y, 8, words);
            asc_lt(less, xh, high, words);
            asc_gt(greater, xh, high, words);
            asc_select(x, zero, x, less);
            asc_select(x, full, x, greater);
            asc_lt(less, yh, high, words);
            asc_gt(greater, yh, high, words);
            asc_select(y, zero, y, less);
            asc_select(y, full, y, greater);
        }
        vector_uint8_t lowByte, highByte;
        asc_deintlv(lowByte, highByte, (vector_uint8_t&)x, (vector_uint8_t&)y);
        if constexpr (Low) {
            asc_cumulative_histogram_bin0(left, lowByte, bytes);
            asc_cumulative_histogram_bin1(right, lowByte, bytes);
        } else {
            asc_cumulative_histogram_bin0(left, highByte, bytes);
            asc_cumulative_histogram_bin1(right, highByte, bytes);
        }
    }
    vector_uint16_t need, first, second, chosen;
    vector_bool enough;
    asc_duplicate_scalar(need, (uint16_t)order, words);
    asc_arange((vector_int16_t&)first, (int16_t)0);
    asc_arange((vector_int16_t&)second, (int16_t)128);
    asc_ge(enough, left, need, words);
    asc_select(first, first, full, enough);
    asc_ge(enough, right, need, words);
    asc_select(second, second, full, enough);
    asc_min(chosen, first, second, words);
    asc_reduce_min(chosen, chosen, words);
    asc_duplicate(chosen, chosen, words);
    return chosen;
}

// length is padded to 256 entries and fits in 16 bits. tmp has room for
// length indices because even a completely tied row may be squeezed.
template<int K>
__simd_vf__ inline void rank(__ubuf__ uint16_t* keys, int length, __ubuf__ uint16_t* tmp) {
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold;
    asc_duplicate_scalar(threshold, 0, all);
    auto high = cutoffByte<false>(keys, length, length - K + 1, threshold);
    auto low = cutoffByte<true>(keys, length, length - K + 1, high);
    asc_shiftleft_scalar(threshold, high, 8, all);
    asc_add(threshold, threshold, low, all);

    // The first K entries contain every strict winner and the earliest ties.
    vector_store_unalign cursor;
    sprclr(SPR_AR);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < length; i += 128) {
            vector_uint16_t index, key, packed;
            vector_bool selected;
            asc_arange((vector_int16_t&)index, (int16_t)i);
            asc_loadalign(key, keys + i);
            if (pass == 0) asc_gt(selected, key, threshold, all);
            else asc_eq(selected, key, threshold, all);
            vsqz(packed, index, selected, MODE_STORED);
            vstur(cursor, packed, tmp, POST_UPDATE);
        }
    }
    vstar(cursor, tmp);
    asc_mem_bar(VST_VLD);
}
}  // namespace dsv41::attention::detail
