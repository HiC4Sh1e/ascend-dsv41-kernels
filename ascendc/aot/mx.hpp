#pragma once
#include "device.hpp"

namespace dsv41::aot::mx {
using Data = fp8_e4m3fn_t;
using Scale = fp8_e8m0_t;

// Two independent 32-element E8M0 groups per register. The exponent 255
// sentinel propagates to the scale while the corresponding payload is zero.
template <int Elements>
__simd_vf__ inline void encode(__ubuf__ bfloat16_t *x, __ubuf__ Data *q, __ubuf__ uint8_t *sf) {
    auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t width = 32;
    auto low = asc_update_mask_b32(width);
    vector_uint32_t lanes, halfMask, folded, upper, zero, bias, twiceBias, nanBits;
    asc_arange((vector_int32_t &)lanes, 0);
    asc_duplicate_scalar(halfMask, 31);
    asc_and(folded, lanes, halfMask, all);
    asc_add_scalar(upper, folded, 32, all);
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(bias, 8);
    asc_duplicate_scalar(twiceBias, 254);
    asc_duplicate_scalar(nanBits, 255);
#pragma unroll 2
    for (int tile = 0; tile < Elements / 64; ++tile) {
        vector_float packed, values;
        asc_loadalign_unpack((vector_bfloat16_t &)packed, x + tile * 64);
        asc_bfloat162float(values, (vector_bfloat16_t &)packed, all
#if __NPU_ARCH__ == 9201
                           ,
                           ASC_POSITION_EVEN
#endif
        );
        vector_uint32_t shifted, exponent, lowMax, lowBroadcast, highExp, highMax, highBroadcast, peaks;
        asc_shiftright_scalar(shifted, (vector_uint32_t &)values, 23, all);
        asc_and(exponent, shifted, nanBits, all);
        asc_reduce_max(lowMax, exponent, low);
        asc_duplicate(lowBroadcast, lowMax, all);
        asc_gather(highExp, exponent, upper);
        asc_reduce_max(highMax, highExp, low);
        asc_duplicate(highBroadcast, highMax, all);
        asc_select(peaks, lowBroadcast, highBroadcast, low);
        vector_bool special, tiny;
        vector_uint32_t bounded, finite, scale, reciprocal, safe, bits, second;
        asc_max(bounded, peaks, bias, all);
        asc_sub(finite, bounded, bias, all);
        asc_eq_scalar(special, peaks, 255, all);
        asc_select(scale, nanBits, finite, special);
        asc_sub(reciprocal, twiceBias, scale, all);
        asc_eq_scalar(tiny, scale, 0, all);
        asc_select(safe, zero, reciprocal, tiny);
        asc_shiftleft_scalar(bits, safe, 23, all);
        vector_float scaled, clean;
        asc_mul(scaled, values, (vector_float &)bits, all);
        asc_select(clean, (vector_float &)zero, scaled, special);
        vector_fp8_e4m3fn_t result;
        asc_float2e4m3_rn_sat(result, clean, all
#if __NPU_ARCH__ == 9201
                              ,
                              ASC_DISPERSE_FIRST_QUARTER
#endif
        );
        asc_storealign_pack_quarter((__ubuf__ float *)(q + tile * 64), (vector_float &)result, all);
        asc_storealign_1st(sf + tile * 2, (vector_uint8_t &)scale);
        asc_gather(second, scale, upper);
        asc_storealign_1st(sf + tile * 2 + 1, (vector_uint8_t &)second);
    }
    asc_mem_bar(VST_VLD);
}

template <int Elements, int Base = 0>
__aicore__ inline void quantize(__gm__ bfloat16_t *x, __gm__ Data *q, __gm__ uint8_t *sf, int tile) {
    auto input = (__ubuf__ bfloat16_t *)Base;
    auto payload = (__ubuf__ Data *)(Base + 2 * Elements);
    auto scales = (__ubuf__ uint8_t *)(Base + 3 * Elements);
    auto ctrl = asc_get_ctrl();
    asc_set_ctrl(ctrl & ~((1ULL << 60) | (1ULL << 48)));
    copy_gm2ub_align(input, x + tile * Elements, 1, 2 * Elements, 0, 0, false, 0, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    encode<Elements>(input, payload, scales);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ub2gm_align(q + tile * Elements, payload, 1, Elements, 0, 0, 0);
    copy_ub2gm_align(sf + tile * (Elements / 32), scales, 1, Elements / 32, 0, 0, 0);
    asc_sync_pipe(PIPE_MTE3);
    asc_set_ctrl(ctrl);
}

__aicore__ inline void nz(int stride) { set_mte2_nz_para((uint64_t(stride) << 32) | (1ULL << 16) | 1); }

template <int K, int Rows = 6>
__aicore__ inline void loadInput(__gm__ Data *q, __gm__ uint8_t *sf, __cbuf__ Data *a, __cbuf__ Scale *scales,
                                 int lock) {
    nz(16);
    asc_copy_gm2l1_nd2nz((__cbuf__ int8_t *)a, (__gm__ int8_t *)q, K, 0, Rows, K, 0, false);
    asc_lock(PIPE_MTE2, lock);
    nz(K / 64);
    asc_copy_gm2l1_dn2nz((__cbuf__ int16_t *)scales, (__gm__ int16_t *)sf, K / 32, 0, K / 64, Rows, 0, false);
    asc_unlock(PIPE_MTE2, lock);
}

template <int K, int Slice, int N, int Slots, int AccBase = 0, bool Second = false>
__aicore__ inline void multiply(__cbuf__ Data *a, __cbuf__ Scale *sa, __cbuf__ Data *b, __cbuf__ Scale *sb,
                                int step, int localStep, int inputLock, int weightLock, int scaleLock) {
    constexpr int groups = Slice / 32;
    constexpr bool streamed = Slots != 0;
    int bankA = (step + Second) & 1;
    int bankB = N == 64 ? 0 : bankA;
    int lockA = streamed ? scaleLock + 1 + bankA : 4 + bankA;
    int lockB = streamed ? scaleLock + 3 + bankB : 6 + bankB;
    auto left = (__ca__ Data *)(uintptr_t)(bankA * 16 * Slice);
    auto right = (__cb__ Data *)(uintptr_t)(bankB * N * Slice);
    asc_lock(PIPE_MTE1, lockA);
    asc_lock(PIPE_MTE1, inputLock);
    asc_copy_l12l0a(left, a, 0, step * groups, 1, groups, 1, 1);
    asc_copy_l12l0a_mx((uint64_t)left / 16, sa, 0, step * (groups / 2), 1, groups / 2, K / 64, groups / 2);
    asc_unlock(PIPE_MTE1, inputLock);
    asc_unlock(PIPE_MTE1, lockA);
    asc_lock(PIPE_MTE1, lockB);
    if constexpr (streamed) {
        asc_lock(PIPE_MTE1, weightLock);
    }
    if constexpr (streamed || Second)
        asc_lock(PIPE_MTE1, scaleLock);
    asc_copy_l12l0b(right, b, 0, localStep * groups, N / 16, groups, N / 16, N / 16);
    asc_copy_l12l0b_mx((uint64_t)right / 16, sb, 0, step * (groups / 2), N / 16, groups / 2, K / 64, groups / 2);
    if constexpr (streamed || Second)
        asc_unlock(PIPE_MTE1, scaleLock);
    if constexpr (streamed) {
        asc_unlock(PIPE_MTE1, weightLock);
    }
    asc_unlock(PIPE_MTE1, lockB);
    asc_lock(PIPE_M, lockA);
    asc_lock(PIPE_M, lockB);
    asc_mmad_mx((__cc__ float *)AccBase, left, right, 16, Slice, N, step == K / Slice - 1 ? 3 : 2, true, false,
                step == 0);
    asc_unlock(PIPE_M, lockB);
    asc_unlock(PIPE_M, lockA);
}

template <int N, int Width, int Rows = 6> __aicore__ inline void store(__gm__ bfloat16_t *out) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    dsv41::aot::asc_copy_l0c2gm(out + block_idx * N, (__cc__ float *)0, N, Rows, Width, 16, 0, 0, 3,
                               QuantMode_t::F322BF16, 0, false, true, 0, 0, false, 0, false, false, false, false);
}
} // namespace dsv41::aot::mx
