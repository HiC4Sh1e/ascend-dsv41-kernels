// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_cache.hpp"

namespace dsv41::aot::track_f::attn {
enum Signal : int { BothPanels = 0, ScoresReady = 1, ProbabilityReady = 2, ProductReady = 3 };

template<class Args>
__aicore__ inline void preload(const Args& a, int core) {
    asc_fill_l1((__cbuf__ int16_t*)32768, 0u, asc_fill_value_config{.config = (1024ULL << 16) | 1});
    asc_copy_gm2l1_align((__cbuf__ uint8_t*)0, (__gm__ uint8_t*)a.wa + core * 131072,
                         1, 32768, 0, 0, true, 4, 0, 32768);
    set_mte2_nz_para((64ULL << 32) | (1ULL << 16) | 1);
    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)65536, (__gm__ int16_t*)a.sa + core * 32,
                         2048, 4, 64, 32, 0, false);
}

template<int N, int Pitch, int Unit>
__aicore__ inline void deliver(__ubuf__ float* dst, __cc__ float* src) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_ub(dst, src, 0, N, 16, Pitch, 16, 1, false, 0, Unit, QuantMode_t::NoQuant,
                         0, false, true, static_cast<QuantMode_post>(0), 0, false, false,
                         0, false, false, false, false, false, false);
}

// Four L0B banks: QK joins 64-token halves in N, PV joins them in K.
// Only the lower eight rows are live. The second AIV supplies half of Q
// and KV and drains the high rows of both FIX transfers.
__aicore__ inline void multiply(bool first) {
    asc_set_mmad_direction_m();
    auto scores = (__cc__ float*)32768;
    asc_sync_intra_wait(PIPE_MTE1, BothPanels);
    asc_sync_intra_wait(PIPE_MTE1, BothPanels + 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bank = i % 4;
        auto query = (__ca__ Bf*)(uintptr_t)(bank * 4096);
        auto keys = (__cb__ Bf*)(uintptr_t)(bank * 16384);
        asc_lock(PIPE_MTE1, bank);
        asc_copy_l12l0a(query, l1(QueryPanel), 0, i * 4, 1, 4, 1, 1);
        asc_copy_l12l0b(keys, l1(Keys), 0, i * 4, 4, 4, 4, 8);
        asc_copy_l12l0b(keys + 1024, l1(Values), 0, i * 4, 4, 4, 4, 8);
        asc_unlock(PIPE_MTE1, bank);
        asc_lock(PIPE_M, bank);
        asc_mmad(scores, query, keys, 16, 64, 128, i == 7 ? 3 : 2, true, false, i == 0);
        asc_unlock(PIPE_M, bank);
    }
    deliver<128, 128, 3>(ub<float>(Score), scores);
    asc_sync_intra_arrive(PIPE_FIX, ScoresReady);
    asc_sync_intra_arrive(PIPE_FIX, ScoresReady + 16);
    asc_set_mmad_direction_n();
    auto p = (__ca__ Bf*)16384;
    auto result = ub<float>(Result) + (first ? 0 : 4096);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bank = i % 4;
        auto value = (__cb__ Bf*)(uintptr_t)(bank * 16384);
        auto partial = (__cc__ float*)(uintptr_t)(i * 4096);
        asc_lock(PIPE_MTE1, bank);
        asc_copy_l12l0b_transpose(value, l1(Keys), 0, i * 4, 4, 4, 4, 4);
        asc_copy_l12l0b_transpose(value + 4096, l1(Values), 0, i * 4, 4, 4, 4, 4);
        if (i == 0) {
            asc_sync_intra_wait(PIPE_MTE1, ProbabilityReady);
            asc_copy_l12l0a(p, l1(P), 0, 0, 1, 8, 1, 1);
        }
        asc_unlock(PIPE_MTE1, bank);
        asc_lock(PIPE_M, 8 + i);
        asc_lock(PIPE_M, bank);
        asc_mmad(partial, p, value, 16, 128, 64, 0, true, false, true);
        asc_unlock(PIPE_M, bank);
        asc_unlock(PIPE_M, 8 + i);
        asc_lock(PIPE_FIX, 8 + i);
        deliver<64, 512, 0>(result + i * 64, partial);
        asc_unlock(PIPE_FIX, 8 + i);
    }
    asc_sync_intra_arrive(PIPE_FIX, ProductReady);
    asc_sync_intra_arrive(PIPE_FIX, ProductReady + 16);
}
}  // namespace dsv41::aot::track_f::attn
