// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace dsv41::vector::indexer {
constexpr int kWidth = 128;
constexpr int kLatent = 512;
constexpr int kTile = 16;
constexpr int kTiles = kWidth / kTile;

// One Cube owns a complete K reduction for 16 output channels. Both input
// matrices are ND, [T,512] and [16,512]. L0B consumes the latter transposed.
__cube__ __global__ __aicore__ void project_index(__gm__ bfloat16_t* latent,
                                               __gm__ bfloat16_t* weights,
                                               __gm__ bfloat16_t* keys, int rows) {
    asc_init();
    constexpr int tileElements = kTile * kLatent;
    constexpr int kBlocks = kLatent / kTile;
    constexpr int rowBytes = kLatent * sizeof(bfloat16_t);
    static_assert(tileElements * sizeof(bfloat16_t) <= 64 * 1024);
    auto x = (__cbuf__ bfloat16_t*)0;
    auto w = (__cbuf__ bfloat16_t*)(tileElements * sizeof(bfloat16_t));
    auto a = (__ca__ bfloat16_t*)0;
    auto b = (__cb__ bfloat16_t*)0;
    auto acc = (__cc__ float*)0;
    asc_set_gm2l1_loop_size(1, 1);
    constexpr uint64_t ndToNz = (uint64_t(kTile) << 32) | (1ULL << 16) | 1;
    set_mte2_nz_para(ndToNz);
    asc_copy_gm2l1_nd2nz(x, latent, rowBytes, 0, rows, kLatent, 0, false);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_copy_gm2l1_nd2nz(w, weights + block_idx * tileElements, rowBytes, 0, kTile, kLatent, 0, false);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    // Move the activations into L0A while weights are still arriving in L1.
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_copy_l12l0a(a, x, 0, 0, 1, kBlocks, 1, 1);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    asc_copy_l12l0b(b, w, 0, 0, 1, kBlocks, 1, 1);
    asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
    asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
    constexpr int lastUnit = 3;
    asc_mmad(acc, a, b, kTile, kLatent, kTile, lastUnit, true, false, true);
    asc_set_l0c2gm_config(0, 0, false);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    copy_matrix_cc_to_gm(keys + block_idx * kTile, acc, 0, kTile, rows, kWidth, kTile,
                         0, 0, lastUnit, QuantMode_t::F322BF16, 0, false, true,
                         static_cast<QuantMode_post>(0), 0, false, false, 0, false,
                         false, false, false, false, false);
    asc_sync();
}
}  // namespace dsv41::vector::indexer
