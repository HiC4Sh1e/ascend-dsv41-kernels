#pragma once

#include "layout.hpp"

namespace dsv41::memory {

enum class OwnerStage { Wo, Moe };

// TP8: 20 AIVs publish five FP32 stripes per rank, one AIV per quarter.
// Consumers pull complete stripes in place. S3 and S6 share flags and epochs
// but use independent double-buffered output pages.
template <class Cfg>
struct OwnerReduceScatter {
    using Arena = DirectUbArena<Cfg>;
    using Ub = UbLayout<Cfg>;

    static constexpr unsigned first_block = 2;
    static constexpr unsigned aivs_per_block = 2;
    static constexpr unsigned workers = Arena::stripes_per_rank * Arena::quarters;
    static constexpr unsigned end_block = first_block + workers / aivs_per_block;
    static constexpr unsigned rank_mask = Cfg::ranks - 1;
    static constexpr unsigned input_row = Cfg::stripe_columns * sizeof(uint16_t);
    static constexpr unsigned output_row = Cfg::stripe_columns * sizeof(float);
    static constexpr unsigned peer_elements = Cfg::rows * Cfg::stripe_columns;
    static_assert(Cfg::verify && Cfg::ranks == 8 && Arena::quarters == 4);
    static_assert(workers == 20 && end_block == 12);
    static_assert(Cfg::ranks * Cfg::stripe_bytes == Ub::owner_in.bytes);
    static_assert(Cfg::rows * output_row <= Ub::owner_out.bytes);

    struct Slice {
        unsigned stripe;
        unsigned rows;
        unsigned input;
        unsigned output;
        unsigned flag;
    };

#ifdef DG_DEVICE_CODE
    __aicore__ __forceinline__
#endif
    static constexpr Slice slice(unsigned rank, unsigned worker) {
        const unsigned local = worker / Arena::quarters;
        const unsigned quarter = worker % Arena::quarters;
        const unsigned stripe = rank * Arena::stripes_per_rank + local;
        // Use both endpoints: the BS=3 split is 4, 5, 4, 5 rows.
        const unsigned begin = quarter * Cfg::rows / Arena::quarters;
        const unsigned end = (quarter + 1) * Cfg::rows / Arena::quarters;
        return {stripe, end - begin,
                (stripe * Cfg::rows + begin) * input_row,
                (local * Cfg::rows + begin) * output_row,
                Arena::owner_flags.offset + (rank * workers + worker) * Arena::line};
    }

#ifdef DG_DEVICE_CODE
    __aicore__ __forceinline__
#endif
    static constexpr unsigned page(OwnerStage stage, unsigned layer) {
        const unsigned base = stage == OwnerStage::Wo ? Arena::owner_s3.offset : Arena::owner_s6.offset;
        return base + (layer & 1u) * Arena::page;
    }

#ifdef DG_DEVICE_CODE
    static __aicore__ __forceinline__ void publish(
        unsigned bid, unsigned sub, int layer, int rank, __gm__ const uint64_t* peers,
        uint64_t base, uint64_t slot, int local_epoch, int32_t& owner_epoch, OwnerStage stage) {
        // Every AIV must advance, including the consumers and the epoch writer.
        ++owner_epoch;
        if (bid < first_block || bid >= end_block) return;

        const unsigned lr = rank & rank_mask;
        const unsigned node = rank & ~rank_mask;
        const auto part = slice(lr, (bid - first_block) * aivs_per_block + sub);
        auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(Ub::owner_in.offset);
        auto* result = reinterpret_cast<__ubuf__ float*>(Ub::owner_out.offset);
        // Preserve the seal's rotating peer order for bitwise FP32 reduction.
        const unsigned own = (lr + Cfg::stripes - part.stripe) & rank_mask;
        const uint64_t source = slot + part.input;
        asc_copy_gm2ub_align(input + own * peer_elements,
                             reinterpret_cast<__gm__ bfloat16_t*>(base + source), part.rows * input_row);
        peer_pull::pull_7_scan(input, peers, base + Arena::local_flags.offset,
                               rank, part.stripe, source, local_epoch, part.rows * input_row);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_vf_call<vf_res_sum8_f32>(input, result, static_cast<int32_t>(part.rows));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        auto* output = reinterpret_cast<__gm__ float*>(base + page(stage, layer) + part.output);
        asc_copy_ub2gm_align(output, result, part.rows * output_row);

        // Publish only after the payload is visible. No global barrier.
        pipe_barrier(PIPE_MTE3);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID4);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID4);
        #pragma unroll
        for (unsigned p = 0; p < Cfg::ranks; ++p) {
            const unsigned peer = node + ((lr + p) & rank_mask);
            asc_store_dev(reinterpret_cast<__gm__ int32_t*>(peers[peer] + part.flag), owner_epoch);
        }
    }

    static __aicore__ __forceinline__ void gather(
        int layer, unsigned stripe, unsigned node, __gm__ const uint64_t* peers,
        uint64_t base, int owner_epoch, OwnerStage stage) {
        const unsigned owner = stripe / Arena::stripes_per_rank;
        const unsigned local = stripe % Arena::stripes_per_rank;
        const auto first = slice(owner, local * Arena::quarters);
        auto* result = reinterpret_cast<__ubuf__ float*>(Ub::peers.offset);
        peer_pull::pull_owner_q4(result, peers[node + owner] + page(stage, layer) + first.output,
                                 base + first.flag, Cfg::rows, owner_epoch);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_vf_call<vf_res_mhc_128_post_inplace<ResidualInput::OwnerSum>>(
            reinterpret_cast<__ubuf__ uint8_t*>(result), static_cast<int32_t>(Cfg::rows));
    }
#endif
};

}  // namespace dsv41::memory
