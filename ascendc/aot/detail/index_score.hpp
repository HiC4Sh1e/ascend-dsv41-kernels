// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention.hpp"

namespace dsv41::attention::detail::index_score {
// C1 uses a full page, C2 two half pages. Each MX product scores 128
// keys against two rows of 32 heads, one row per vector sub-block.
constexpr int Heads = 32;
constexpr int PairHeads = 2 * Heads;
constexpr int Tile = 128;
constexpr int KeyBytes = 64;
constexpr int ScaleBytes = 4;
constexpr int BridgeBytes = Heads * Tile * sizeof(bfloat16_t);
constexpr int MaxDepth = 4;
constexpr int PeerOffset = 16;

struct Pages {
    __gm__ uint8_t *key, *keyScale;
    __gm__ int32_t* table;
    int64_t keyStride;
};

using Packed = fp4x2_e2m1_t;
using Scale = fp8_e8m0_t;
constexpr int QueryBytes = PairHeads * KeyBytes;
constexpr int KeyRing = QueryBytes;
constexpr int QueryScales = KeyRing + MaxDepth * Tile * KeyBytes;
constexpr int KeyScaleRing = QueryScales + PairHeads * ScaleBytes;
static_assert(MaxDepth * Tile * KeyBytes <= 64 * 1024);
static_assert(MaxDepth * PairHeads * Tile * sizeof(float) <= 128 * 1024);

__aicore__ inline void loadPage(__cbuf__ Packed* data, __cbuf__ Scale* scales,
                               __gm__ uint8_t* key, __gm__ uint8_t* sf, int rows, int pitch) {
    // ND to NZ for FP4 pairs, DN to NZ for pairs of E8M0 scales.
    constexpr uint64_t single = (1ULL << 16) | 1;
    set_mte2_nz_para((uint64_t(pitch) << 32) | single);
    asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)data, (__gm__ int8_t*)key, KeyBytes, 0, rows, KeyBytes, 0, false);
    constexpr int pairs = ScaleBytes / 2;
    set_mte2_nz_para((uint64_t(pairs) << 32) | single);
    asc_copy_gm2l1_dn2nz((__cbuf__ int16_t*)scales, (__gm__ int16_t*)sf, ScaleBytes, 0, pairs, rows, 0, false);
}

__aicore__ inline void loadPair(__gm__ uint8_t* q, __gm__ uint8_t* sf, int first) {
    auto data = (__cbuf__ Packed*)0;
    auto scales = (__cbuf__ Scale*)QueryScales;
    loadPage(data, scales, q + first * Heads * KeyBytes,
             sf + first * Heads * ScaleBytes, PairHeads, PairHeads);
    fence<PIPE_MTE2, PIPE_MTE1>();
    asc_copy_l12l0a((__ca__ Packed*)0, data, 0, 0, 4, 2, 4, 4);
    asc_copy_l12l0a_mx(0, scales, 0, 0, 4, 2, 2, 2);
    fence<PIPE_MTE1, PIPE_M>();
}

__aicore__ inline __ubuf__ bfloat16_t* bridge(int slot) {
    return (__ubuf__ bfloat16_t*)(uintptr_t)(slot * BridgeBytes);
}

template<int Ratio, bool Gathered, int FirstCredit>
__aicore__ inline void multiply(const Pages& a, int size, int t, int slot, __gm__ uint8_t* gathered = nullptr) {
    int dataOffset = slot * Tile * KeyBytes;
    auto key = (__cbuf__ Packed*)(uintptr_t)(KeyRing + dataOffset);
    auto sf = (__cbuf__ Scale*)(uintptr_t)(KeyScaleRing + slot * Tile * ScaleBytes);
    auto right = (__cb__ Packed*)(uintptr_t)dataOffset;
    auto acc = (__cc__ float*)(uintptr_t)(slot * PairHeads * Tile * sizeof(float));
    // One lock per live page, L0B bank and L0C bank. The two AIVs return
    // independent credits after consuming the two halves of each tile.
    int pageLock = slot, operandLock = slot + MaxDepth, accLock = slot + 2 * MaxDepth;
    asc_lock(PIPE_MTE2, pageLock);
    if constexpr (Gathered) {
        auto src = gathered + t * Tile * (KeyBytes + ScaleBytes);
        loadPage(key, sf, src, src + Tile * KeyBytes, Tile, Tile);
    } else {
        constexpr int rows = Tile / Ratio;
        #pragma unroll
        for (int halfPage = 0; halfPage < Ratio; ++halfPage) {
            int page = t * Ratio + halfPage;
            int last = (size - 1) / rows;
            int logical = page < last ? page : last;
            int64_t offset = a.table[logical] * a.keyStride;
            // The public direct-page contract gives both planes the key pitch.
            loadPage(key + halfPage * rows * KeyBytes / 2, sf + halfPage * rows * ScaleBytes,
                     a.key + offset, a.keyScale + offset, rows, Tile);
        }
    }
    asc_unlock(PIPE_MTE2, pageLock);
    asc_lock(PIPE_MTE1, operandLock);
    asc_lock(PIPE_MTE1, pageLock);
    asc_copy_l12l0b(right, key, 0, 0, 8, 2, 8, 8);
    asc_copy_l12l0b_mx(dataOffset / 16, sf, 0, 0, 8, 2, 2, 2);
    asc_unlock(PIPE_MTE1, pageLock);
    asc_unlock(PIPE_MTE1, operandLock);

    asc_lock(PIPE_M, accLock);
    asc_lock(PIPE_M, operandLock);
    asc_mmad_mx(acc, (__ca__ Packed*)0, right, PairHeads, Tile, Tile, 0, true, false, true);
    asc_unlock(PIPE_M, operandLock);
    asc_unlock(PIPE_M, accLock);

    int credit = FirstCredit + slot;
    asc_sync_intra_wait(PIPE_FIX, credit);
    asc_sync_intra_wait(PIPE_FIX, credit + PeerOffset);
    asc_lock(PIPE_FIX, accLock);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    #pragma unroll
    for (int lane = 0; lane < 2; ++lane) {
        constexpr int nzWidth = 16;
        copy_matrix_cc_to_ub(bridge(slot), acc + lane * Heads * nzWidth,
                             0, Tile, Heads, Tile, PairHeads, 0, bool(lane), 0, 0, QuantMode_t::F322BF16,
                             0, false, true, static_cast<QuantMode_post>(0), 0, false, false, 0, false,
                             false, false, false, false, false);
    }
    asc_unlock(PIPE_FIX, accLock);
    asc_sync_intra_arrive(PIPE_FIX, credit);
    asc_sync_intra_arrive(PIPE_FIX, credit + PeerOffset);
}

__simd_vf__ inline void weights(__ubuf__ float* src, __ubuf__ bfloat16_t* dst) {
    vector_float fp;
    vector_bfloat16_t bf;
    vector_uint16_t packed;
    uint32_t count = Heads;
    asc_loadalign(fp, src);
    asc_float2bfloat16_rn(bf, fp, asc_update_mask_b32(count), ASC_POSITION_EVEN);
    asc_pack_to_low(packed, (vector_uint32_t&)bf);
    count = Heads;
    asc_storealign(dst, (vector_bfloat16_t&)packed, asc_update_mask_b16(count));
    asc_mem_bar(VST_VLD);
}

// Use the ordered BF16 multiply-add chain. Reassociation changes ties at
// the TopK cutoff. Flipping the sign bucket maps BF16 order to uint16.
__simd_callee__ inline vector_uint16_t weightedScore(__ubuf__ bfloat16_t* dot, __ubuf__ bfloat16_t* weight) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero, sum;
    bfloat16_t floor = __builtin_bit_cast(bfloat16_t, (uint16_t)0);
    asc_duplicate_scalar(zero, floor, mask);
    sum = zero;
    for (int h = 0; h < Heads; ++h) {
        vector_bfloat16_t x, w;
        asc_loadalign(x, dot + h * Tile);
        asc_max_scalar(x, x, floor, mask);
        asc_loadalign_brc(w, weight + h);
        if ASC_IS_AIV { vmadd(x, w, sum, mask, MODE_ZEROING); }
        sum = x;
    }
    asc_add(sum, sum, zero, mask);
    vector_uint16_t sign, flip, bits = (vector_uint16_t&)sum;
    vector_bool nonnegative;
    asc_duplicate_scalar(sign, -32768, mask);
    asc_duplicate_scalar(flip, -1, mask);
    asc_lt(nonnegative, bits, sign, mask);
    asc_select(flip, sign, flip, nonnegative);
    asc_xor(bits, bits, flip, mask);
    return bits;
}

}  // namespace dsv41::attention::detail::index_score
