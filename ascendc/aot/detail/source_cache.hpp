// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention.hpp"

namespace dsv41::attention::detail {
struct CacheArgs {
    __gm__ void *latent, *indexWeight, *gain, *cosine, *sine;
    __gm__ void *projection, *normalized, *keys, *exponents, *slots, *flat;
    __gm__ void *keyPages, *scalePages, *foldedPages, *compressedPages;
    int64_t keyPitch, scalePitch, foldPitch, compressedPitch;
    float epsilon;
    __gm__ void *hidden, *weight, *scratch, *compressGain;
    float compressEpsilon;
    __gm__ void *metadata, *ring;
    int64_t ringRows;
};

namespace cache {
using Bf = bfloat16_t;
using F = vector_float;
using H = vector_bfloat16_t;
using U = vector_uint16_t;
constexpr int Rows = ProjectionRows, Model = 5120, Latent = 512, Index = 128, Rope = 64;
constexpr int Lanes = 64, Group = 16, History = 32;
constexpr int CompressedBytes = Latent / 2 + Latent / Group * sizeof(Bf);
constexpr int IndexBytes = Index / 2, ScaleBytes = Index / 32;
constexpr int FoldRows = 8, FoldBytes = FoldRows * (IndexBytes + ScaleBytes);
constexpr int ProjectionReady = 10, IndexReady = 12, LatentReady = 13;
constexpr int Broadcast = 2 << 4;

template<typename T>
__aicore__ inline __gm__ T* global(__gm__ void * ptr) { return (__gm__ T*)ptr; }

template<typename T>
__aicore__ inline __ubuf__ T* local(uintptr_t bytes = 0) { return (__ubuf__ T*)bytes; }

template<pipe_t Pipe, int Flag>
__aicore__ inline void publish() {
    constexpr int arrive = 1 | (Flag << 8);
    ffts_cross_core_sync(Pipe, arrive);
    asc_sync_block_wait(Pipe, Flag);
    ffts_cross_core_sync(Pipe, arrive | Broadcast);
}

// Six live rows occupy one 16-row NZ fragment. Keep every weight tile in L1:
// even the wider C2 projection fits, so MTE2 never waits on L1 reuse.
constexpr int Fragment = 16, Tile = 1024;
template<int Leading, int Width, int Height, int CachePolicy = 0>
__aicore__ inline void toNz(__cbuf__ Bf* target, __gm__ Bf* source) {
    constexpr int padded = Height < Fragment ? Fragment : Height;
    set_mte2_nz_para((uint64_t(padded) << 32) | (1ULL << 16) | 1);
    asc_copy_gm2l1_nd2nz(target, source, Leading * sizeof(Bf), CachePolicy, Height, Width, 0, false);
}

template<int Width, int Pitch, typename T>
__aicore__ inline void storeTile(__gm__ T* dst) {
    constexpr auto quant = sizeof(T) == sizeof(Bf) ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_gm(dst, (__cc__ float*)0, 0, Width, Rows, Pitch, Fragment, 0, 0, 3, quant,
                         0, false, true, static_cast<QuantMode_post>(0), 0, false, false,
                         0, false, false, false, false, false, false);
}

template<int Ratio>
__aicore__ inline void projectLatent(const CacheArgs& a, int core) {
    constexpr int Width = Fragment * Ratio;
    constexpr int Step = Tile / Ratio;
    constexpr int Banks = 2;
    constexpr int Tiles = Model / Tile;
    constexpr int Blocks = Step / Fragment;
    static_assert((Fragment + Width) * Model * sizeof(Bf) <= 512 * 1024);
    static_assert(Banks * Width * Step * sizeof(Bf) <= 64 * 1024);
    auto input = (__cbuf__ Bf*)0;
    auto weights = input + Fragment * Model;
    auto weight = global<Bf>(a.weight) + core * Width * Model;
    asc_set_mmad_direction_n();
    toNz<Model, Model, Rows>(input, global<Bf>(a.hidden));
    #pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        toNz<Model, Tile, Width, 4>(weights + tile * Width * Tile, weight + tile * Tile);
        set_flag(PIPE_MTE2, PIPE_MTE1, tile);
    }
    #pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, tile);
        #pragma unroll
        for (int part = 0; part < Ratio; ++part) {
            const int step = tile * Ratio + part;
            const int bank = step % Banks;
            auto left = (__ca__ Bf*)(uintptr_t)(bank * Fragment * Step * sizeof(Bf));
            auto right = (__cb__ Bf*)(uintptr_t)(bank * Width * Step * sizeof(Bf));
            if (step >= Banks) wait_flag(PIPE_M, PIPE_MTE1, bank);
            asc_copy_l12l0a(left, input, 0, step * Blocks, 1, Blocks, 1, 1);
            asc_copy_l12l0b(right, weights + tile * Width * Tile, 0, part * Blocks, Ratio, Blocks, Ratio, Ratio);
            fence<PIPE_MTE1, PIPE_M>();
            asc_mmad((__cc__ float*)0, left, right, Fragment, Step, Width,
                     step + 1 == Tiles * Ratio ? 3 : 2, true, false, step == 0);
            if (step + Banks < Tiles * Ratio) set_flag(PIPE_M, PIPE_MTE1, bank);
        }
    }
    // C2 stores [values, scores] to match history, swapping the weight halves.
    if constexpr (Ratio == 2)
        storeTile<Width, 2 * Latent>(global<float>(a.scratch) + (core * Width + Latent) % (2 * Latent));
    else
        storeTile<Width, Latent>(global<Bf>(a.scratch) + core * Width);
    publish<PIPE_FIX, ProjectionReady>();
}

__aicore__ inline void projectIndex(const CacheArgs& a, int core) {
    constexpr int Width = Index / 2;
    auto input = (__cbuf__ Bf*)0;
    auto weight = input + Fragment * Latent;
    if (core < Index / Width) {
        toNz<Latent, Latent, Width>(weight, global<Bf>(a.indexWeight) + core * Width * Latent);
        fence<PIPE_MTE2, PIPE_MTE1>();
        asc_copy_l12l0b((__cb__ Bf*)0, weight, 0, 0, Width / Fragment, Latent / Fragment,
                       Width / Fragment, Width / Fragment);
    }
    asc_sync_block_wait(PIPE_S, LatentReady);
    if (core < Index / Width) {
        toNz<Latent, Latent, Rows>(input, global<Bf>(a.latent));
        fence<PIPE_MTE2, PIPE_MTE1>();
        asc_copy_l12l0a((__ca__ Bf*)0, input, 0, 0, 1, Latent / Fragment, 1, 1);
        fence<PIPE_MTE1, PIPE_M>();
        asc_mmad((__cc__ float*)0, (__ca__ Bf*)0, (__cb__ Bf*)0, Fragment, Latent, Width, 3, true, false, true);
        storeTile<Width, Index>(global<Bf>(a.projection) + core * Width);
    }
    publish<PIPE_FIX, IndexReady>();
}

__simd_callee__ inline F unpack(__ubuf__ Bf* src, vector_bool mask) {
    H packed;
    F x;
    asc_loadalign_unpack(packed, src);
    asc_bfloat162float(x, packed, mask);
    return x;
}

__simd_callee__ inline void pack(__ubuf__ Bf* dst, F x, vector_bool mask) {
    H packed;
    asc_float2bfloat16_rn(packed, x, mask, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)dst, (vector_uint32_t&)packed, mask);
}

__simd_callee__ inline F roundBf(F x, vector_bool mask) {
    H packed;
    F result;
    asc_float2bfloat16_rn(packed, x, mask, ASC_POSITION_EVEN);
    asc_bfloat162float(result, packed, mask);
    return result;
}

__simd_callee__ inline F pool(__ubuf__ float* previous, __ubuf__ float* current, vector_bool mask) {
    F left, right, first, second, peak, sum;
    asc_loadalign(left, previous);
    asc_loadalign(right, current);
    asc_loadalign(first, previous + Latent);
    asc_loadalign(second, current + Latent);
    asc_max(peak, first, second, mask);
    asc_sub(first, first, peak, mask);
    asc_sub(second, second, peak, mask);
    asc_exp(first, first, mask);
    asc_exp(second, second, mask);
    asc_add(sum, first, second, mask);
    asc_div(first, first, sum, mask);
    asc_div(second, second, sum, mask);
    asc_mul(left, first, left, mask);
    asc_mul(right, second, right, mask);
    asc_add(sum, left, right, mask);
    return roundBf(sum, mask);
}

__simd_callee__ inline F squarePair(F left, F right, vector_bool mask) {
    F x, y, sum, result;
    asc_mul(x, left, left, mask);
    asc_mul(y, right, right, mask);
    asc_add(sum, x, y, mask);
    asc_reduce_sum(result, sum, mask);
    return result;
}

// Preserve the compensated inverse square root, including its fused operations.
__simd_callee__ inline F inverseRms(F total, float eps, vector_bool mask) {
    F variance, one, inv, squared, error, negative, correction, halfInv, rms;
    asc_mul_scalar(variance, total, 1.f / Latent, mask);
    asc_add_scalar(variance, variance, eps, mask);
    asc_duplicate_scalar(one, 1.f);
    asc_sqrt(inv, variance, mask);
    asc_div(inv, one, inv, mask);
    asc_mul(squared, inv, inv, mask);
    asc_mul_scalar(error, squared, -1.f, mask);
    asc_mula(error, inv, inv, mask);
    asc_mul_scalar(negative, variance, -1.f, mask);
    asc_duplicate_scalar(correction, 1.f);
    asc_mula(correction, negative, squared, mask);
    asc_mula(correction, negative, error, mask);
    asc_mul_scalar(halfInv, inv, .5f, mask);
    asc_mula(inv, halfInv, correction, mask);
    asc_duplicate(rms, inv, mask);
    return rms;
}

template<int Ratio>
__simd_vf__ inline void normalizeLatent(__ubuf__ float* previous, __ubuf__ float* current,
                                        __ubuf__ Bf* gain, __ubuf__ Bf* output, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    auto values = current + 2 * Latent;
    #pragma unroll
    for (int col = 0; col < Latent; col += Lanes) {
        F x;
        if constexpr (Ratio == 2) x = pool(previous + col, current + col, mask);
        else x = unpack((__ubuf__ Bf*)current + col, mask);
        asc_storealign(values + col, x, mask);
    }
    asc_mem_bar(VST_VLD);
    // Pair lanes 256 apart, then reduce adjacent groups in a balanced tree.
    F low, high, first, second, third, fourth, total;
    asc_loadalign(low, values);
    asc_loadalign(high, values + Latent / 2);
    first = squarePair(low, high, mask);
    asc_loadalign(low, values + Lanes);
    asc_loadalign(high, values + Latent / 2 + Lanes);
    second = squarePair(low, high, mask);
    asc_loadalign(low, values + 2 * Lanes);
    asc_loadalign(high, values + Latent / 2 + 2 * Lanes);
    third = squarePair(low, high, mask);
    asc_loadalign(low, values + 3 * Lanes);
    asc_loadalign(high, values + Latent / 2 + 3 * Lanes);
    fourth = squarePair(low, high, mask);
    asc_add(first, first, second, mask);
    asc_add(third, third, fourth, mask);
    asc_add(total, first, third, mask);
    F scale = inverseRms(total, eps, mask);
    #pragma unroll
    for (int col = 0; col < Latent; col += Lanes) {
        F x;
        asc_loadalign(x, values + col);
        asc_mul(x, x, scale, mask);
        asc_mul(x, x, unpack(gain + col, mask), mask);
        pack(output + col, x, mask);
    }
}

__simd_vf__ inline void emptyLatent(__ubuf__ Bf* gain, __ubuf__ Bf* output) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    F zero;
    asc_duplicate_scalar(zero, 0.f);
    #pragma unroll
    for (int col = 0; col < Latent; col += Lanes) {
        F x;
        asc_mul(x, zero, unpack(gain + col, mask), mask);
        pack(output + col, x, mask);
    }
}

template<int Ratio>
__aicore__ inline void compress(const CacheArgs& a, int lane) {
    constexpr int RowWords = 2 * Latent;
    constexpr int RowBytes = RowWords * sizeof(float);
    constexpr int HistoryLane = 8;
    auto gain = local<Bf>();
    auto result = gain + Latent;
    auto previous = (__ubuf__ float*)(result + Latent);
    auto current = previous + RowWords;
    int row = lane % HistoryLane;
    int base = 0;
    int64_t pos = 0, page = 0;
    bool live = true;
    if (lane < Rows) read(gain, global<Bf>(a.compressGain), Latent * sizeof(Bf));
    if constexpr (Ratio == 2) {
        if (lane < HistoryLane + Rows) {
            auto metadata = global<int32_t>(a.metadata);
            int64_t start = asc_load_dev(metadata);
            int used = asc_load_dev(metadata + 1);
            base = asc_load_dev(metadata + 3);
            page = asc_load_dev(metadata + 4);
            pos = start + row - base;
            live = page > 0 && page < a.ringRows / History && row >= base && row < base + used;
            if (lane < Rows && live && pos % 2 == 1 && row == base) {
                int64_t history = page * History + (pos - 1) % History;
                read(previous, global<float>(a.ring) + history * RowWords, RowBytes);
            }
        }
    }
    asc_sync_block_wait(PIPE_S, ProjectionReady);
    if constexpr (Ratio == 2) {
        // The history writers and the pooling lanes read the same immutable scratch.
        if (lane >= HistoryLane && lane < HistoryLane + Rows && live) {
            read(current, global<float>(a.scratch) + row * RowWords, RowBytes);
            fence<PIPE_MTE2, PIPE_MTE3>();
            write(global<float>(a.ring) + (page * History + pos % History) * RowWords, current, RowBytes);
        }
    }
    if (lane < Rows) {
        if (Ratio == 1 || (live && pos % 2 == 1)) {
            if constexpr (Ratio == 2) {
                auto src = global<float>(a.scratch) + row * RowWords;
                read(current, src, RowBytes);
                if (row > base) read(previous, src - RowWords, RowBytes);
            } else {
                read(current, global<Bf>(a.scratch) + row * Latent, Latent * sizeof(Bf));
            }
            fence<PIPE_MTE2, PIPE_V>();
            normalizeLatent<Ratio>(previous, current, gain, result, a.compressEpsilon);
        } else {
            fence<PIPE_MTE2, PIPE_V>();
            emptyLatent(gain, result);
        }
        fence<PIPE_V, PIPE_MTE3>();
        write(global<Bf>(a.latent) + row * Latent, result, Latent * sizeof(Bf));
    }
    publish<PIPE_MTE3, LatentReady>();
}

// Rotate adjacent pairs. Each coefficient is repeated for the real and imaginary lanes.
__simd_callee__ inline void rotate(F even, F odd, __ubuf__ float* cosine, __ubuf__ float* sine,
                                  F& real, F& imag, vector_bool mask) {
    F c, s, ignored, left, right;
    asc_loadalign_deintlv(c, ignored, cosine);
    asc_loadalign_deintlv(s, ignored, sine);
    asc_mul(left, even, c, mask);
    asc_mul(right, odd, s, mask);
    asc_sub(real, left, right, mask);
    asc_mul(left, odd, c, mask);
    asc_mul(right, even, s, mask);
    asc_add(imag, left, right, mask);
}

// Compressed KV has one BF16 scale per 16 elements followed by native E2M1 packing.
__simd_vf__ inline void encode(__ubuf__ Bf* x, __ubuf__ float* cosine, __ubuf__ float* sine,
                               __ubuf__ uint8_t* packed) {
    auto fp = asc_create_mask_b32(PAT_ALL);
    auto all = asc_create_mask_b16(PAT_ALL);
    auto bytes = asc_create_mask_b8(PAT_ALL);
    uint32_t groups = 8, scales = Latent / Group, pairs = Rope / 2;
    auto low8 = asc_update_mask_b16(groups);
    auto low32 = asc_update_mask_b16(scales);
    auto halfMask = asc_update_mask_b32(pairs);
    auto tail = (__ubuf__ float*)(packed + CompressedBytes);
    auto reciprocal = (__ubuf__ uint16_t*)(tail + 2 * Lanes);
    auto powers = reciprocal + Lanes;
    auto quant = (__ubuf__ fp4x2_e2m1_t*)(powers + 2 * Lanes);
    auto end = x + Latent - Rope;
    asc_storealign(tail, unpack(end, fp), fp);
    asc_mem_bar(VST_VLD);
    F even, odd, real, imag, rotated, ignored;
    asc_loadalign_deintlv(even, odd, tail);
    rotate(even, odd, cosine, sine, real, imag, halfMask);
    asc_intlv(rotated, ignored, real, imag);
    pack(end, rotated, fp);
    asc_mem_bar(VST_VLD);

    U magnitude, zero, two, twiceBias;
    asc_duplicate_scalar(magnitude, 0x7fff);
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(two, 2);
    asc_duplicate_scalar(twiceBias, 254);
    #pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        U value, peak, exponent, biased, power, inv;
        vector_bool nonzero;
        asc_loadalign(value, (__ubuf__ uint16_t*)x + chunk * Index);
        asc_and(value, value, magnitude, all);
        asc_reduce_max_datablock(peak, value, all);
        asc_shiftright_scalar(biased, peak, 7, all);
        asc_max(exponent, biased, two, all);
        asc_sub(exponent, exponent, two, all);
        asc_shiftleft_scalar(power, exponent, 7, all);
        asc_sub(inv, twiceBias, exponent, all);
        asc_shiftleft_scalar(inv, inv, 7, all);
        asc_gt(nonzero, biased, zero, all);
        asc_select(inv, inv, zero, nonzero);
        asc_storealign(reciprocal + chunk * Group, inv, low8);
        asc_storealign(powers + chunk * Group, power, low8);
    }
    asc_mem_bar(VST_VLD);
    // Each eight-scale strip starts at a 32-byte register-load boundary.
    U lane, within, strip, indices, values, result;
    asc_arange((vector_int16_t&)lane, int16_t(0));
    asc_duplicate_scalar(within, 7);
    asc_and(within, lane, within, all);
    asc_shiftleft_scalar(strip, lane, 1, all);
    asc_duplicate_scalar(indices, 3 * Group);
    asc_and(strip, strip, indices, all);
    asc_or(indices, within, strip, all);
    asc_loadalign(values, powers);
    asc_gather(result, values, indices);
    asc_storealign((__ubuf__ uint16_t*)(packed + Latent / 2), result, low32);
    #pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        U inv;
        H data;
        vector_fp4x2_e2m1_t code;
        vector_float words;
        vlds(inv, reciprocal + chunk * Group, 0, E2B_B16);
        asc_loadalign(data, x + chunk * Index);
        asc_mul(data, data, (H&)inv, all);
        asc_bfloat162e2m1x2_rn(code, data, all);
        asc_storealign(quant, code, bytes);
        asc_mem_bar(VST_VLD);
        asc_loadalign(words, (__ubuf__ float*)quant);
        asc_storealign_pack_quarter((__ubuf__ float*)(packed + chunk * IndexBytes), words, fp);
    }
}

// E2M1 index keys use strict midpoint comparisons. The native converter on the
// compressed KV path has a different tie rule.
template<int Threshold>
__simd_callee__ inline void increment(U& code, U magnitude, vector_bool all) {
    U next;
    vector_bool above;
    asc_add_scalar(next, code, 1, all);
    asc_gt_scalar(above, magnitude, Threshold, all);
    asc_select(code, next, code, above);
}

__simd_callee__ inline U indexCode(H data, H factor, vector_bool all) {
    H value;
    U magnitude, bits, zero, code, sign;
    vector_bool nonzero;
    asc_mul(value, data, factor, all);
    asc_duplicate_scalar(bits, 0x7fff);
    asc_and(magnitude, (U&)value, bits, all);
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(code, 0);
    increment<0x3e80>(code, magnitude, all);
    increment<0x3f40>(code, magnitude, all);
    increment<0x3fa0>(code, magnitude, all);
    increment<0x3fe0>(code, magnitude, all);
    increment<0x4020>(code, magnitude, all);
    increment<0x4060>(code, magnitude, all);
    increment<0x40a0>(code, magnitude, all);
    asc_shiftright_scalar(sign, (U&)value, 15, all);
    asc_shiftleft_scalar(sign, sign, 3, all);
    asc_gt(nonzero, magnitude, zero, all);
    asc_select(sign, sign, zero, nonzero);
    asc_or(code, code, sign, all);
    return code;
}

__simd_callee__ inline F indexBoundary(F value, vector_bool all) {
    vector_uint32_t one, upper, rounded, keep;
    asc_duplicate_scalar(one, 1);
    asc_shiftright_scalar(upper, (vector_uint32_t&)value, 16, all);
    asc_and(upper, upper, one, all);
    asc_add_scalar(upper, upper, 0x7fff, all);
    asc_add(rounded, (vector_uint32_t&)value, upper, all);
    asc_duplicate_scalar(keep, -65536);
    asc_and(rounded, rounded, keep, all);
    return (F&)rounded;
}

__simd_vf__ inline void indexRow(__ubuf__ Bf* input, __ubuf__ Bf* gain, __ubuf__ float* cosine,
                                __ubuf__ float* sine, __ubuf__ Bf* normalized, float eps,
                                __ubuf__ uint8_t* keys, __ubuf__ uint16_t* exponents) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    auto all = asc_create_mask_b16(PAT_ALL);
    uint32_t scales = ScaleBytes, count = IndexBytes;
    auto low4 = asc_update_mask_b16(scales);
    auto low64 = asc_update_mask_b16(count);
    auto source = (__ubuf__ float*)(exponents + Group);
    auto gamma = source + Index;
    auto reciprocal = (__ubuf__ uint16_t*)(gamma + Index);
    #pragma unroll
    for (int i = 0; i < Index; i += Lanes) {
        asc_storealign(source + i, unpack(input + i, mask), mask);
        asc_storealign(gamma + i, unpack(gain + i, mask), mask);
    }
    asc_mem_bar(VST_VLD);
    F even, odd, ge, go, variance, one, inv;
    asc_loadalign_deintlv(even, odd, source);
    asc_loadalign_deintlv(ge, go, gamma);
    F total = squarePair(even, odd, mask);
    asc_duplicate(variance, total, mask);
    asc_mul_scalar(variance, variance, 1.f / Index, mask);
    asc_add_scalar(variance, variance, eps, mask);
    asc_duplicate_scalar(one, 1.f);
    asc_sqrt(inv, variance, mask);
    asc_div(inv, one, inv, mask);
    asc_mul(even, even, inv, mask);
    asc_mul(odd, odd, inv, mask);
    asc_mul(even, even, ge, mask);
    asc_mul(odd, odd, go, mask);
    even = indexBoundary(even, mask);
    odd = indexBoundary(odd, mask);
    F real, imag, lower, upper, ignored;
    rotate(even, odd, cosine, sine, real, imag, mask);
    asc_intlv(lower, ignored, even, odd);
    asc_intlv(ignored, upper, real, imag);
    pack(normalized, lower, mask);
    pack(normalized + Lanes, upper, mask);
    asc_mem_bar(VST_VLD);

    // Quantize pairs in-place from the normalized BF16 boundary. Each group
    // contains 32 channels and contributes one byte to the scale word.
    H left, right;
    U bits, a, b, peak, power, fraction, next, two, twiceBias, multiplier;
    vector_bool carry;
    asc_loadalign_deintlv(left, right, normalized);
    asc_duplicate_scalar(bits, 0x7fff);
    asc_and(a, (U&)left, bits, all);
    asc_and(b, (U&)right, bits, all);
    asc_max(a, a, b, all);
    asc_reduce_max_datablock(peak, a, all);
    asc_shiftright_scalar(power, peak, 7, all);
    asc_duplicate_scalar(bits, 127);
    asc_and(fraction, peak, bits, all);
    asc_add_scalar(next, power, 1, all);
    asc_gt_scalar(carry, fraction, 64, all);
    asc_select(power, next, power, carry);
    asc_max_scalar(power, power, 3, all);
    asc_duplicate_scalar(two, 2);
    asc_sub(power, power, two, all);
    asc_duplicate_scalar(twiceBias, 254);
    asc_sub(multiplier, twiceBias, power, all);
    asc_shiftleft_scalar(multiplier, multiplier, 7, all);
    asc_storealign(reciprocal, multiplier, low4);
    asc_storealign_pack(exponents, power, low4);
    asc_mem_bar(VST_VLD);
    vlds(multiplier, reciprocal, 0, E2B_B16);
    U lo = indexCode(left, (H&)multiplier, all);
    U hi = indexCode(right, (H&)multiplier, all);
    asc_shiftleft_scalar(hi, hi, 4, all);
    asc_or(lo, lo, hi, all);
    asc_storealign_pack((__ubuf__ uint16_t*)keys, lo, low64);
}

template<int Ratio>
__aicore__ inline void writeCompressed(const CacheArgs& a, int row) {
    constexpr int PageRows = 128 / Ratio;
    int64_t slot = global<int32_t>(a.flat)[row];
    if (slot < 0) return;
    auto latent = local<Bf>();
    auto cosine = (__ubuf__ float*)(latent + Latent);
    auto sine = cosine + Index;
    auto packed = (__ubuf__ uint8_t*)(sine + Index);
    read(latent, global<Bf>(a.latent) + row * Latent, Latent * sizeof(Bf));
    read(cosine, global<float>(a.cosine) + row * Rope, Rope * sizeof(float));
    read(sine, global<float>(a.sine) + row * Rope, Rope * sizeof(float));
    fence<PIPE_MTE2, PIPE_V>();
    encode(latent, cosine, sine, packed);
    fence<PIPE_V, PIPE_MTE3>();
    auto page = global<uint8_t>(a.compressedPages) + slot / PageRows * a.compressedPitch;
    write(page + slot % PageRows * CompressedBytes, packed, CompressedBytes);
}

template<int Ratio, bool PublishScratch>
__aicore__ inline void writeIndex(const CacheArgs& a, int row) {
    auto projection = local<Bf>();
    auto gain = projection + Index;
    auto cosine = (__ubuf__ float*)(gain + Index);
    auto sine = cosine + Index;
    auto normalized = (__ubuf__ Bf*)(sine + Index);
    auto keys = (__ubuf__ uint8_t*)(normalized + 2 * Index);
    auto exponents = (__ubuf__ uint16_t*)(keys + IndexBytes);
    read(projection, global<Bf>(a.projection) + row * Index, Index * sizeof(Bf));
    read(gain, global<Bf>(a.gain), Index * sizeof(Bf));
    read(cosine, global<float>(a.cosine) + row * Rope, Rope * sizeof(float), 0, 2, 0, Rope * sizeof(float));
    read(sine, global<float>(a.sine) + row * Rope, Rope * sizeof(float), 0, 2, 0, Rope * sizeof(float));
    fence<PIPE_MTE2, PIPE_V>();
    indexRow(projection, gain, cosine, sine, normalized, a.epsilon, keys, exponents);
    fence<PIPE_V, PIPE_MTE3>();
    // L20 publishes directly from UB. Its ABI retains three scratch pointers
    // that only the standalone cache kernels populate.
    if constexpr (PublishScratch) {
        write(global<Bf>(a.normalized) + row * Index, normalized, Index * sizeof(Bf));
        write(global<uint8_t>(a.keys) + row * IndexBytes, keys, IndexBytes);
    }
    auto slots = global<int32_t>(a.slots) + row * 2;
    int64_t page = slots[0], slot = slots[1];
    fence<PIPE_V, PIPE_S>();
    asc_sync_data_barrier(mem_dsb_t::DSB_UB);
    uint32_t word = *(__ubuf__ uint32_t*)exponents;
    if constexpr (PublishScratch) asc_store_dev(global<uint32_t>(a.exponents) + row, word);
    if (page >= 0 && slot >= 0) {
        auto target = global<uint8_t>(a.keyPages) + page * a.keyPitch;
        auto scales = global<uint8_t>(a.scalePages) + page * a.scalePitch;
        write(target + slot * IndexBytes, keys, IndexBytes);
        asc_store_dev((__gm__ uint32_t*)scales + slot, word);
        if constexpr (Ratio == 1) {
            auto group = global<uint8_t>(a.foldedPages) + page * a.foldPitch + slot / FoldRows * FoldBytes;
            int lane = slot % FoldRows;
            write(group + lane * IndexBytes, keys, IndexBytes);
            asc_store_dev((__gm__ uint32_t*)(group + FoldRows * IndexBytes) + lane, word);
        }
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}
}  // namespace cache

template<int Ratio, bool PublishScratch = true>
__aicore__ inline void publishCache(const CacheArgs& a) {
    static_assert(Ratio == 1 || Ratio == 2);
    asc_sync();
    if ASCEND_IS_AIC {
        cache::projectLatent<Ratio>(a, block_idx);
        asc_sync();
        cache::projectIndex(a, block_idx);
    }
    if ASCEND_IS_AIV {
        int row = block_idx;
        int sub = asc_get_sub_block_id();
        cache::compress<Ratio>(a, row * 2 + sub);
        asc_sync();
        if (row < cache::Rows && sub == 1) cache::writeCompressed<Ratio>(a, row);
        asc_sync_block_wait(PIPE_S, cache::IndexReady);
        if (row < cache::Rows && sub == 0) cache::writeIndex<Ratio, PublishScratch>(a, row);
    }
    asc_sync();
}
}  // namespace dsv41::attention::detail
