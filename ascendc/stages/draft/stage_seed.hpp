#pragma once

#include "layer.hpp"

namespace dsv41::draft {

__aicore__ __forceinline__ void Run::seed() {
    auto *req_desc = reinterpret_cast<__gm__ uint64_t *>(bs4.bs4_req_desc_ptr);
    auto *slot_valid_gm = reinterpret_cast<__gm__ int32_t *>(bs4.slot_valid_ptr);
#pragma unroll
    for (uint32_t sb = 0u; sb < Shape::batch; ++sb) {
        bs_valid[sb] = (slot_valid_gm != nullptr) ? asc_load_dev(slot_valid_gm + sb) : 1;
        bs_rings_base[sb] = (req_desc != nullptr && bs_valid[sb])
                                ? asc_load_dev(req_desc + sb * static_cast<unsigned>(abi::RequestCol::COUNT))
                                : 0ull;
        bs_first_prop[sb] = asc_load_dev(positions + sb * 5u);
    }
    if ASCEND_IS_AIC {
        wait_intra_block(PIPE_MTE2, 0, 12);
    } else {
        pipe_barrier(PIPE_ALL);
        // MAIN_PROJ and its all-gather no longer own this AIV's UB.
        // L0 consumes x_q [5,5120], packed scale pairs [80,16], four
        // residual streams per row, and MTP0 coeff_a [5,32].
        const uint32_t wid = bid * 2u + asc_get_sub_block_id();
        auto *base_req = reinterpret_cast<__gm__ int32_t *>(ext.seed);
        auto *tables = reinterpret_cast<__gm__ uint64_t *>(base_req + 16);
        auto *embedding = reinterpret_cast<__gm__ bfloat16_t *>(asc_load_dev(tables));
        auto *q_table = reinterpret_cast<__gm__ uint8_t *>(asc_load_dev(tables + 1));
        auto *sf_table = reinterpret_cast<__gm__ int16_t *>(asc_load_dev(tables + 2));
        auto *ca_table = reinterpret_cast<__gm__ float *>(asc_load_dev(tables + 3));
        uint32_t b_corr[Shape::batch], b_mask[Shape::batch];
#pragma unroll
        for (uint32_t sb = 0u; sb < Shape::batch; ++sb) {
            auto *req_b = (req_desc != nullptr && bs_valid[sb])
                              ? reinterpret_cast<__gm__ int32_t *>(
                                    asc_load_dev(req_desc + sb * static_cast<unsigned>(abi::RequestCol::COUNT) +
                                                 static_cast<unsigned>(abi::RequestCol::SEED)))
                              : base_req;
            const int32_t c_val = asc_load_dev(req_b);
            const int32_t m_val = asc_load_dev(req_b + 24);
            const bool ok_b = (bs_valid[sb] != 0) &&
                              (bs_first_prop[sb] >= 2 && bs_first_prop[sb] <= Policy::max_position) &&
                              (static_cast<uint32_t>(c_val) < 129280u && static_cast<uint32_t>(m_val) < 129280u);
            b_corr[sb] = ok_b ? static_cast<uint32_t>(c_val) : 0u;
            b_mask[sb] = ok_b ? static_cast<uint32_t>(m_val) : 0u;
            if (wid == sb) {
                asc_store_dev(req_b + 25, ok_b ? c_val : -1);
                asc_store_dev(req_b + 26, static_cast<int32_t>(history));
                asc_store_dev(req_b + 27, static_cast<int32_t>(visible));
            }
        }
        for (uint32_t w = wid; w < Shape::rows * 4u; w += 64u) {
            if (w != wid) pipe_barrier(PIPE_ALL);
            const uint32_t m = w / 4u;
            const uint32_t sb = m / 5u;
            const uint32_t lm = m % 5u;
            const uint64_t tok = (lm == 0u) ? b_corr[sb] : b_mask[sb];
            auto *row = reinterpret_cast<__ubuf__ bfloat16_t *>(Seed::embedding.offset);
            asc_copy_gm2ub_align(row, embedding + tok * kHiddenSize, 10240u);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(res_gm + w * kHiddenSize, row, 10240u);
            if ((w & 3u) == 0u) {
                auto *q = reinterpret_cast<__ubuf__ uint8_t *>(Seed::quant.offset);
                auto *ca = reinterpret_cast<__ubuf__ float *>(Seed::coeff.offset);
                asc_copy_gm2ub_align(q, q_table + tok * kHiddenSize, kHiddenSize);
                asc_copy_gm2ub_align(ca, ca_table + tok * 32u, 128u);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                asc_copy_ub2gm_align(x_q + m * kHiddenSize, q, kHiddenSize);
                asc_copy_ub2gm_align(coeff_a + m * 32u, ca, 128u);
            }
        }
        if (wid < 5u) {
            const uint32_t g0 = wid * 16u;
            auto *sf = reinterpret_cast<__ubuf__ int16_t *>(Seed::scales.offset);
            auto *tile = reinterpret_cast<__ubuf__ int16_t *>(Seed::tile.offset);
            for (uint32_t sb = 0u; sb < Shape::batch; ++sb) {
                asc_copy_gm2ub_align(sf + sb * 32u, sf_table + static_cast<uint64_t>(b_corr[sb]) * 80u + g0, 32u);
                asc_copy_gm2ub_align(sf + sb * 32u + 16u, sf_table + static_cast<uint64_t>(b_mask[sb]) * 80u + g0, 32u);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);
            for (uint32_t g = 0; g < 16u; ++g) {
                for (uint32_t m = 0; m < Shape::bm; ++m) tile[g * Shape::bm + m] = static_cast<int16_t>(0x7f7f);
                for (uint32_t sb = 0u; sb < Shape::batch; ++sb) {
                    const int16_t last = sf[sb * 32u + g];
                    const int16_t noise = sf[sb * 32u + 16u + g];
                    tile[g * Shape::bm + sb * 5u] = last;
                    for (uint32_t lm = 1u; lm < 5u; ++lm) tile[g * Shape::bm + sb * 5u + lm] = noise;
                }
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID2);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ int16_t *>(x_sf) + g0 * Shape::bm, tile, 16u * Shape::bm * 2u);
        }
        // Reuse the original collective and AIC credit 12 after the writes.
        pipe_barrier(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, 6);
        asc_sync_inter_wait(PIPE_S, 6);
        if (asc_get_sub_block_id() == 0u) set_intra_block(PIPE_S, 0, 12);
    }
    if ASCEND_IS_AIV {
        reg_local_epoch = asc_load_dev(reinterpret_cast<__gm__ int32_t *>(local_base + Arena::local_epoch.offset));
    }
}

} // namespace dsv41::draft
