// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mx.hpp"
#include "../w4a8_lut.hpp"

namespace dsv41::aot::local_w4a8 {
using Fp4 = fp4x2_e2m1_t;
using Scale = fp8_e8m0_t;
// Keep the scalar LUT stores above HC live data, even before its MTE3 publication retires.
constexpr int Table = 184320, Digits = 34816, Exponents = 51200;

template<int K>
__simd_vf__ inline void encode(__ubuf__ uint8_t *x, __ubuf__ uint8_t *sx, __ubuf__ uint8_t *lut,
                               __ubuf__ uint8_t *digits, __ubuf__ uint8_t *exponents) {
    constexpr int Pitch = K == 320 ? 32 : K / 32;
    auto bytes = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t scales;
    asc_loadalign(scales, sx);
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        vector_uint8_t table, adjusted;
        asc_loadalign(table, lut + p * 256);
        asc_add_scalar(adjusted, scales, static_cast<uint8_t>(3 * p), bytes);
        uint32_t length = K / 32;
        asc_storealign(exponents + p * Pitch, adjusted, asc_update_mask_b8(length));
#pragma unroll 1
        for (int i = 0; i < K; i += 256) {
            vector_uint8_t codes, values;
            vector_uint16_t high, packed;
            asc_loadalign(codes, x + i);
            asc_gather(values, table, codes);
            auto mask = asc_create_mask_b16(PAT_ALL);
            asc_shiftright_scalar(high, (vector_uint16_t &)values, 4, mask);
            asc_or(packed, high, (vector_uint16_t &)values, mask);
            uint32_t count = (K - i) / 2;
            asc_storealign_pack((__ubuf__ uint16_t *)(digits + p * (K / 2) + i / 2),
                                packed, asc_update_mask_b16(count));
        }
    }
    asc_mem_bar(VST_VLD);
}

// Pair-major rows in GM. Stripes from HC cover 1024 channels each.
// The W2 row index is the sorted route, keeping each expert contiguous.
template<int K, int Rows>
__aicore__ inline void publish(__ubuf__ uint8_t *x, __ubuf__ uint8_t *sx, __gm__ uint8_t *q,
                               __gm__ uint8_t *sf, int worker) {
    constexpr int Stripes = K == 1024 ? 5 : 1, Width = Stripes * K / 2, Pitch = Stripes * 32;
    int row = worker / Stripes, stripe = worker % Stripes;
    auto digits = (__ubuf__ uint8_t *)Digits;
    auto scales = (__ubuf__ uint8_t *)Exponents;
    encode<K>(x, sx, (__ubuf__ uint8_t *)Table, digits, scales);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int pair = 0; pair < 3; ++pair) {
        int first = (pair * Rows + row) * 2;
        copy_ub2gm_align(q + first * Width + stripe * (K / 2), digits + pair * K, 2, K / 2, 0, Width, K / 2);
        copy_ub2gm_align(sf + first * Pitch + stripe * 32, scales + pair * 64, 2, K / 32, 0, Pitch, 32);
    }
}

constexpr int ScaleBase = 3 * 16 * 2560, WeightBase = 131072, WeightScale = WeightBase + 3 * 65536;

template<int K, int Rows>
__aicore__ inline void loadRows(__gm__ uint8_t *q, __gm__ uint8_t *sf, int begin, int count, int buffer = 0) {
    constexpr int Pitch = K == 320 ? 32 : K / 32;
    asc_lock(PIPE_MTE2, 1 + 18 * buffer);
    mx::nz(48);
    for (int pair = 0; pair < 3; ++pair)
        asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)(uintptr_t)(buffer * 8192 + pair * 512),
                             (__gm__ int8_t *)(q + (pair * Rows + begin) * K), K / 2, 0, 2 * count, K / 2, 0, false);
    mx::nz(K / 64);
    for (int pair = 0; pair < 3; ++pair)
        asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)(uintptr_t)(ScaleBase + buffer * 512 + pair * 16 * (K / 32)),
                             (__gm__ int16_t *)(sf + (pair * Rows + begin) * 2 * Pitch),
                             Pitch, 0, K / 64, 2 * count, 0, false);
    asc_unlock(PIPE_MTE2, 1 + 18 * buffer);
}

template<int Bytes>
__aicore__ inline void fetch(__gm__ uint8_t *w, int slot) {
    asc_lock(PIPE_MTE2, 2 + slot);
    asc_copy_gm2l1_align((__cbuf__ uint8_t *)(uintptr_t)(WeightBase + slot * 65536),
                         w, 1, Bytes, 0, 0, false, 4, 0, Bytes);
    asc_unlock(PIPE_MTE2, 2 + slot);
}

template<int K, int Tile>
__aicore__ inline void fetchScale(__gm__ uint8_t *sw, int panel, int buffer) {
    auto sb = (__cbuf__ Scale *)(uintptr_t)(WeightScale + buffer * 4096);
    asc_lock(PIPE_MTE2, 5 + 16 * buffer);
    mx::nz(K / 64);
    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t *)sb, (__gm__ int16_t *)(sw + panel * (Tile * K / 32)),
                         Tile * 2, 4, K / 64, Tile, 0, false);
    asc_unlock(PIPE_MTE2, 5 + 16 * buffer);
}

// Two independent W2 slots hold 7680 B of digits and 480 B of scales each.
template<int Rows>
__aicore__ inline void fetchDown(__gm__ int32_t *meta, __gm__ uint8_t *q, __gm__ uint8_t *sf,
                                __gm__ uint8_t *w, __gm__ uint8_t *sw, int job, int buffer) {
    int desc = asc_load_dev(meta + 1 + job / 32);
    int panel = (desc & 1023) * 32 + job % 32;
    fetch<25600>(w + panel * 25600, buffer);
    fetchScale<320, 160>(sw, panel, buffer);
    loadRows<320, Rows>(q, sf, (desc >> 17) & 63, (desc >> 23) & 15, buffer);
}

// A single L0B load and three MMADs per K slice. Two independent FIX
// channels transfer the 16 FP32 rows to lane zero for pair reduction.
template<int K, int Tile, bool Prefetched = false>
__aicore__ inline void multiply(__gm__ uint8_t *w, __gm__ uint8_t *sw, int panel, int ring) {
    constexpr int Step = K == 320 ? 320 : 512, Steps = K / Step, Chunk = Tile * Step / 2;
    constexpr int Blocks = Tile / 16, Groups = Step / 64;
    auto acc = (__cc__ float *)(uintptr_t)(ring * 16384);
    int buffer = Prefetched ? ring : 0;
    auto sb = (__cbuf__ Scale *)(uintptr_t)(WeightScale + buffer * 4096);
    if constexpr (!Prefetched) {
        w += panel * (Tile * K / 2);
        fetchScale<K, Tile>(sw, panel, buffer);
        for (int i = 0; i < (Steps < 3 ? Steps : 3); ++i) fetch<Chunk>(w + i * Chunk, i);
    }
    for (int step = 0; step < Steps; ++step) {
        int slot = Prefetched ? buffer : step % 3, bank = Prefetched ? buffer : step & 1;
        auto b = (__cb__ Fp4 *)(uintptr_t)(bank * 32768);
        auto src = (__cbuf__ Fp4 *)(uintptr_t)(WeightBase + slot * 65536);
        asc_lock(PIPE_MTE1, 6 + bank);
        asc_lock(PIPE_MTE1, 2 + slot);
        asc_lock(PIPE_MTE1, 5 + 16 * buffer);
        asc_copy_l12l0b(b, src, 0, 0, Blocks, Groups, Blocks, Blocks);
        asc_copy_l12l0b_mx((uint64_t)b / 16, sb, 0, step * Groups, Blocks, Groups, K / 64, Groups);
        asc_unlock(PIPE_MTE1, 5 + 16 * buffer);
        asc_unlock(PIPE_MTE1, 2 + slot);
        asc_unlock(PIPE_MTE1, 6 + bank);
        if (step + 3 < Steps) fetch<Chunk>(w + (step + 3) * Chunk, slot);
#pragma unroll
        for (int pair = 0; pair < 3; ++pair) {
            int index = 3 * bank + pair;
            auto a = (__ca__ Fp4 *)(uintptr_t)(index * 4096);
            asc_lock(PIPE_MTE1, 8 + index);
            asc_lock(PIPE_MTE1, 1 + 18 * buffer);
            asc_copy_l12l0a(a, (__cbuf__ Fp4 *)(uintptr_t)(buffer * 8192), pair, step * Groups, 1, Groups, 3, 1);
            asc_copy_l12l0a_mx((uint64_t)a / 16, (__cbuf__ Scale *)(uintptr_t)(ScaleBase + buffer * 512), pair, step * Groups,
                                1, Groups, K / 64, Groups);
            asc_unlock(PIPE_MTE1, 1 + 18 * buffer);
            asc_unlock(PIPE_MTE1, 8 + index);
            asc_lock(PIPE_M, 8 + index);
            asc_lock(PIPE_M, 6 + bank);
            asc_mmad_mx(acc, a, b, 16, Step, Tile, pair == 2 && step == Steps - 1 ? 3 : 2,
                        true, false, step == 0 && pair == 0);
            asc_unlock(PIPE_M, 6 + bank);
            asc_unlock(PIPE_M, 8 + index);
        }
    }
    asc_sync_intra_wait(PIPE_FIX, 13 + ring);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_ub((__ubuf__ float *)(uintptr_t)(ring * 16384), acc, 0, Tile, 16, Tile, 16, 0, false, 0, 3,
                         QuantMode_t::NoQuant, 0, false, true, static_cast<QuantMode_post>(0), 0, false, false, 0,
                         false, false, false, false, false, false);
    asc_sync_intra_arrive(PIPE_FIX, 13 + ring);
}

template<int Tile>
__simd_vf__ inline void combine(__ubuf__ float *src, __ubuf__ bfloat16_t *dst) {
    for (int i = 0; i < Tile; i += 64) {
        vector_float even, odd, sum;
        vector_bfloat16_t rounded;
        uint32_t count = Tile - i;
        auto mask = asc_update_mask_b32(count);
        asc_loadalign(even, src + i);
        asc_loadalign(odd, src + Tile + i);
        asc_add(sum, even, odd, mask);
        asc_mul_scalar(sum, sum, 0.00390625f, mask);
        asc_float2bfloat16_rn(rounded, sum, mask, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t *)(dst + i), (vector_uint32_t &)rounded, mask);
    }
}

template<int Tile>
__aicore__ inline void store(__gm__ bfloat16_t *dst, int ring, int row) {
    auto src = (__ubuf__ float *)(uintptr_t)(ring * 16384);
    auto out = (__ubuf__ bfloat16_t *)(uintptr_t)(55296 + (ring * 8 + row) * Tile * 2);
    asc_lock(PIPE_V, 15 + ring);
    combine<Tile>(src + 2 * row * Tile, out);
    asc_unlock(PIPE_V, 15 + ring);
    asc_lock(PIPE_MTE3, 15 + ring);
    copy_ub2gm_align(dst, out, 1, Tile * 2, 0, 0, 0);
    asc_unlock(PIPE_MTE3, 15 + ring);
}

// Fused draft shares the gate's descriptor and sorted route list. W13
// computes token pairs once per expert. W2 only needs that expert's rows.
template<int Cores, int Tokens, int K, int N, int Tile>
__aicore__ inline void grouped(__gm__ int32_t *meta, __gm__ uint8_t *q, __gm__ uint8_t *sf,
                               __gm__ uint8_t *w, __gm__ uint8_t *sw, __gm__ bfloat16_t *y, int lane) {
    constexpr int Tiles = N / Tile;
    if ASCEND_IS_AIC {
        asc_enable_fp8();
        asc_set_fp32_mode();
        if constexpr (K == 5120) loadRows<K, Tokens>(q, sf, 0, Tokens);
        int unique = asc_load_dev(meta);
        int ring = 0;
        if constexpr (K == 320)
            if (block_idx < unique * Tiles) fetchDown<Tokens * 3>(meta, q, sf, w, sw, block_idx, ring);
        for (int job = block_idx; job < unique * Tiles; job += Cores) {
            if constexpr (K == 320) {
                if (job + Cores < unique * Tiles)
                    fetchDown<Tokens * 3>(meta, q, sf, w, sw, job + Cores, ring ^ 1);
                multiply<K, Tile, true>(w, sw, 0, ring);
            } else {
                int desc = asc_load_dev(meta + 1 + job / Tiles);
                multiply<K, Tile>(w, sw, (desc & 1023) * Tiles + job % Tiles, ring);
            }
            ring ^= 1;
        }
        asc_sync();
    }
    if ASCEND_IS_AIV {
        if (lane) return;
        auto table = (__ubuf__ int32_t *)61440;
        copy_gm2ub_align(table, meta, 1, 512, 0, 0, false, 0, 0, 0);
        asc_sync();
        int unique = table[0], ring = 0;
        for (int job = block_idx; job < unique * Tiles; job += Cores) {
            int desc = table[1 + job / Tiles];
            int begin = (desc >> 17) & 63, count = (desc >> 23) & 15;
            asc_sync_intra_wait(PIPE_V, 13 + ring);
            for (int i = 0; i < count; ++i) {
                int route = table[40 + begin + i];
                store<Tile>(y + route * N + job % Tiles * Tile, ring, K == 320 ? i : route / 3);
            }
            asc_sync_intra_arrive(PIPE_V, 13 + ring);
            ring ^= 1;
        }
        asc_sync();
    }
}

// Standalone ABI has no GM scratch. Lane one writes the one-token
// activation directly to L1, transposing scale pairs into NZ blocks.
template<int K>
__simd_vf__ inline void transposeScale(__ubuf__ uint16_t *src, __ubuf__ uint16_t *dst) {
    vector_uint16_t lane, index;
    asc_arange((vector_int16_t &)lane, 0);
    auto all = asc_create_mask_b16(PAT_ALL);
    asc_shiftleft_scalar(index, lane, 4, all);
    for (int p = 0; p < 6; ++p) {
        vector_uint16_t values;
        asc_loadalign(values, src + p * (K == 320 ? 16 : K / 64));
        uint32_t count = K / 64;
        asc_scatter(dst + (p / 2) * (K / 64) * 16 + p % 2, values, index, asc_update_mask_b16(count));
    }
    asc_mem_bar(VST_VLD);
}

template<int K>
__aicore__ inline void single(__gm__ mx::Data *x, __gm__ uint8_t *sx) {
    auto input = (__ubuf__ uint8_t *)0;
    auto sf = (__ubuf__ uint8_t *)8192;
    auto q = (__ubuf__ uint8_t *)Digits;
    auto scales = (__ubuf__ uint8_t *)Exponents;
    auto sa = (__ubuf__ uint8_t *)16384;
    copy_gm2ub_align(input, (__gm__ uint8_t *)x, 1, K, 0, 0, false, 0, 0, 0);
    copy_gm2ub_align(sf, sx, 1, K / 32, 0, 0, false, 0, 0, 0);
    asc_sync();
    encode<K>(input, sf, (__ubuf__ uint8_t *)Table, q, scales);
    transposeScale<K>((__ubuf__ uint16_t *)scales, (__ubuf__ uint16_t *)sa);
    asc_sync();
    asc_sync_intra_wait(PIPE_MTE3, 1);
    for (int p = 0; p < 6; ++p)
        asc_copy_ub2l1((__cbuf__ uint8_t *)(uintptr_t)((p / 2) * 512 + (p % 2) * 32),
                       q + p * (K / 2), K / 64, 1, 0, 47);
    asc_copy_ub2l1((__cbuf__ uint8_t *)ScaleBase, sa, 3 * 16 * (K / 32));
    asc_sync_intra_arrive(PIPE_MTE3, 18);
    asc_sync();
}

template <int Cores, int K, int N, int Tile, int Step, class Id>
__aicore__ inline void projectTiles(
    __gm__ Id *ids, int routes, int topk, __gm__ mx::Data *x, __gm__ uint8_t *sx,
    __gm__ uint8_t *w, __gm__ uint8_t *sw, __gm__ bfloat16_t *y, int experts) {
    constexpr int Tiles = N / Tile;
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();
        asc_enable_fp8();
        asc_set_fp32_mode();
    }
    if ASCEND_IS_AIV {
        if (asc_get_sub_block_id()) init_w4a8_lut((__ubuf__ uint8_t *)Table);
        else asc_sync_intra_arrive(PIPE_V, 13);
    }
    for (int job = block_idx; job < routes * Tiles; job += Cores) {
        int row = job / Tiles;
        int expert = asc_load_dev(ids + row);
        if (expert < 0 || expert >= experts) continue;
        if ASCEND_IS_AIV {
            if (asc_get_sub_block_id()) {
                int token = row / topk;
                single<K>(x + token * K, sx + token * (K / 32));
            } else {
                asc_sync_intra_wait(PIPE_V, 13);
                store<Tile>(y + job * Tile, 0, 0);
                asc_sync_intra_arrive(PIPE_V, 13);
            }
        }
        if ASCEND_IS_AIC {
            asc_sync_intra_arrive(PIPE_MTE1, 17);
            asc_sync_intra_wait(PIPE_MTE1, 18);
            multiply<K, Tile>(w, sw, expert * Tiles + job % Tiles, 0);
        }
    }
    if ASCEND_IS_AIC { asc_sync_intra_wait(PIPE_FIX, 13); }
    asc_sync();
}
} // namespace dsv41::aot::local_w4a8
