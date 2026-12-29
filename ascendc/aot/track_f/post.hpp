// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wo.hpp"

namespace dsv41::aot::track_f {
template<int Tokens> struct Push40 {
    using Bf = bfloat16_t;
    using Vec = vector_float;
    using Bits = vector_uint32_t;
    static constexpr int Width = 128, Workers = 40, Hidden = Workers * Width;
    static constexpr int Stripe = Tokens * Width, Ranks = 8, Bytes = Stripe * sizeof(Bf);
    static constexpr int Partial = 32, Pair = Workers * Partial * 2;
    static constexpr int RmsBase = Tokens == 7 ? 4 * Pair : Tokens * Workers * Partial;
    static constexpr int EpochOwner = Workers, SinkStart = EpochOwner + 1, SinkCount = (Tokens + 1) / 2;
    static constexpr int PeerStart = SinkStart + SinkCount;

    // Each AIV owns a column stripe. Its partial sums remain in UB across the
    // rank exchange. The three Sinkhorn workers use the weight tile as scratch.
    struct Workspace {
        uint64_t peer[Ranks];
        Bf shared[Stripe], routed[4 * Stripe], sum[Stripe];
        // All peer rows retire at fold<7>. Keep fn2 live for the deferred projection.
        union { Bf rows[Ranks][Stripe]; float totals[Workers * 8]; };
        Bf residual[4 * Stripe], next[4 * Stripe], gamma[Width], hidden[Stripe];
        float comb[Tokens * 16];
        // Both four-way arrays must occupy whole DMA blocks, including the five-row variant.
        float pre[32], post[32];
        float mixed[4 * Stripe], activation[Stripe], partial[Tokens * Partial], rms[8];
        float weight[24 * 4 * Width], scales[8], bias[24];
        uint8_t quant[Stripe], packed[64];
        uint32_t exponent[32];
    };
    static_assert(sizeof(Workspace) <= 192 * 1024);

    __simd_callee__ static inline Vec expand(__ubuf__ Bf* src, vector_bool all) {
        vector_bfloat16_t packed;
        Vec x;
        asc_loadalign_unpack(packed, src);
        asc_bfloat162float(x, packed, all);
        return x;
    }

    __simd_callee__ static inline void store(__ubuf__ Bf* dst, Vec x, vector_bool all) {
        vector_bfloat16_t rounded;
        asc_float2bfloat16_rn(rounded, x, all, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)dst, (Bits&)rounded, all);
    }

    // Shared + four routed planes, then rank 0 + ranks 1..7. Keep both BF16
    // rounding points, including the one immediately before the mHC update.
    template<int Count>
    __simd_vf__ static inline void fold(__ubuf__ Bf* first, __ubuf__ Bf* rest, __ubuf__ Bf* dst) {
        auto all = asc_create_mask_b32(PAT_ALL);
        #pragma unroll 4
        for (int col = 0; col < Stripe; col += 64) {
            Vec sum = expand(first + col, all);
            #pragma unroll
            for (int plane = 0; plane < Count; ++plane) {
                Vec term = expand(rest + plane * Stripe + col, all);
                asc_add(sum, sum, term, all);
            }
            store(dst + col, sum, all);
        }
        asc_mem_bar(VST_VLD);
    }

    __simd_vf__ static inline void update(__ubuf__ Workspace* u) {
        auto all = asc_create_mask_b32(PAT_ALL);
        Vec zero;
        asc_duplicate_scalar(zero, 0.f);
        asc_storealign(u->rms, zero, asc_create_mask_b32(PAT_VL8));
        for (int t = 0; t < Tokens; ++t) {
            Vec x = expand(u->sum + t * Width, all), y = expand(u->sum + t * Width + 64, all);
            Vec left = zero, right = zero, squares = zero;
            for (int r = 0; r < 4; ++r) {
                int idx = 4 * t + r;
                auto mix = u->mixed + (r * Tokens + t) * Width;
                Vec a, b, pre, post;
                asc_loadalign_brc(post, u->post + idx);
                asc_loadalign_brc(pre, u->pre + idx);
                asc_loadalign(a, mix);
                asc_loadalign(b, mix + 64);
                asc_mula(a, x, post, all);
                asc_mula(b, y, post, all);
                if constexpr (hc::DraftMx8) { hc::rounded(a); hc::rounded(b); }
                asc_storealign(mix, a, all);
                asc_storealign(mix + 64, b, all);
                store(u->next + idx * Width, a, all);
                store(u->next + idx * Width + 64, b, all);
                asc_mula(squares, a, a, all);
                asc_mula(squares, b, b, all);
                asc_mula(left, a, pre, all);
                asc_mula(right, b, pre, all);
            }
            if constexpr (hc::DraftMx8) { hc::rounded(left); hc::rounded(right); }
            asc_storealign(u->activation + t * Width, left, all);
            asc_storealign(u->activation + t * Width + 64, right, all);
            Vec total;
            asc_reduce_sum(total, squares, all);
            asc_storealign_1st(u->partial + t * Partial + 24, total);
            asc_mul(squares, left, left, all);
            asc_mula(squares, right, right, all);
            asc_reduce_sum(total, squares, all);
            asc_storealign_1st(u->rms + t, total);
        }
        asc_mem_bar(VST_VLD);
    }

    __simd_callee__ static inline Vec dotPair(__ubuf__ float* w, Vec a, Vec b, Vec c, Vec d, vector_bool all) {
        Vec x, y, lo, hi;
        asc_loadalign(x, w);
        asc_loadalign(y, w + 64);
        asc_mul(lo, a, x, all);
        asc_mul(hi, b, y, all);
        asc_loadalign(x, w + 2 * Width);
        asc_loadalign(y, w + 2 * Width + 64);
        asc_mula(lo, c, x, all);
        asc_mula(hi, d, y, all);
        asc_add(lo, lo, hi, all);
        return lo;
    }

    __simd_vf__ static inline void project(__ubuf__ Workspace* u) {
        if constexpr (hc::DraftMx8) hc::roundHf32<96 * Width>(u->weight);
        auto all = asc_create_mask_b32(PAT_ALL);
        for (int t = 0; t < Tokens; ++t) {
            auto p = u->mixed + t * Width;
            Vec a, b, c, d, e, f, g, h;
            asc_loadalign(a, p);              asc_loadalign(b, p + 64);
            asc_loadalign(c, p + Stripe);     asc_loadalign(d, p + Stripe + 64);
            asc_loadalign(e, p + 2 * Stripe); asc_loadalign(f, p + 2 * Stripe + 64);
            asc_loadalign(g, p + 3 * Stripe); asc_loadalign(h, p + 3 * Stripe + 64);
            #pragma unroll 2
            for (int j = 0; j < 24; ++j) {
                auto w = u->weight + j * 4 * Width;
                Vec even = dotPair(w, a, b, e, f, all);
                Vec odd = dotPair(w + Width, c, d, g, h, all);
                Vec total;
                asc_add(even, even, odd, all);
                asc_reduce_sum(total, even, all);
                asc_storealign_1st(u->partial + t * Partial + j, total);
            }
        }
        asc_mem_bar(VST_VLD);
    }

    __simd_callee__ static inline void merge(Vec& values, Bits lane, int distance, vector_bool active) {
        Bits peer;
        Vec other;
        asc_add_scalar(peer, lane, distance, active);
        asc_gather(other, values, peer);
        asc_add(values, values, other, active);
    }

    __simd_vf__ static inline void normalize(__ubuf__ Workspace* u, float epsilon) {
        auto all = asc_create_mask_b32(PAT_ALL);
        auto eight = asc_create_mask_b32(PAT_VL8);
        Bits lane;
        asc_arange((vector_int32_t&)lane, 0);
        // Match the five 8-stripe blocks and the subsequent 4/2/1 reduction.
        Vec a, b, c, d, e, one;
        asc_loadalign(a, u->totals);
        asc_loadalign(b, u->totals + 64);
        asc_loadalign(c, u->totals + 128);
        asc_loadalign(d, u->totals + 192);
        asc_loadalign(e, u->totals + 256);
        asc_add(a, a, b, all);
        asc_add(c, c, d, all);
        asc_add(a, a, c, all);
        asc_add(a, a, e, all);
        merge(a, lane, 32, asc_create_mask_b32(PAT_VL32));
        merge(a, lane, 16, asc_create_mask_b32(PAT_VL16));
        merge(a, lane, 8, eight);
        asc_mul_scalar(a, a, 1.f / Hidden, eight);
        asc_add_scalar(a, a, epsilon, eight);
        asc_sqrt(a, a, eight);
        asc_duplicate_scalar(one, 1.f);
        asc_div(a, one, a, eight);
        asc_storealign(u->rms, a, eight);
        asc_mem_bar(VST_VLD);
        for (int t = 0; t < Tokens; ++t) {
            Vec inv;
            asc_loadalign_brc(inv, u->rms + t);
            #pragma unroll
            for (int col = 0; col < Width; col += 64) {
                Vec x, gamma = expand(u->gamma + col, all);
                asc_loadalign(x, u->activation + t * Width + col);
                asc_mul(x, x, inv, all);
                asc_mul(x, x, gamma, all);
                store(u->hidden + t * Width + col, x, all);
            }
        }
        asc_mem_bar(VST_VLD);
    }

    // Interleave the two scale bytes of each 64-column block, grouped by token.
    __simd_vf__ static inline void pack(__ubuf__ Workspace* u) {
        auto active = asc_create_mask_b32(PAT_VL16);
        Bits lane, even, pair, idx, sf;
        asc_arange((vector_int32_t&)lane, 0);
        asc_duplicate_scalar(even, -2);
        asc_and(pair, lane, even, active);
        asc_add(idx, lane, pair, active);
        asc_gather(sf, u->exponent, idx, active);
        asc_storealign_pack_quarter((__ubuf__ float*)u->packed, (Vec&)sf, active);
        asc_add_scalar(idx, idx, 2, active);
        asc_gather(sf, u->exponent, idx, active);
        asc_storealign_pack_quarter((__ubuf__ float*)(u->packed + 32), (Vec&)sf, active);
    }

    // comm/config.py wire format, byte offsets relative to each registered peer.
    static constexpr int Arrive = 512, Done = 4608, Data = 8704, SlotBytes = 524288;
    __aicore__ static inline int payload(int slot, int rank, int stripe) {
        if constexpr (Tokens == 7) {
            int s = (rank & 4) ? ((slot + 1) & 7) : slot;
            return Data + s * SlotBytes + ((rank & 3) * Workers + stripe) * Bytes;
        } else {
            return Data + slot * SlotBytes + (rank * Workers + stripe) * Bytes;
        }
    }
    __aicore__ static inline void send(uint64_t address, uint64_t epoch) {
        asc_store_dev((__gm__ uint64_t*)address, epoch);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }
    __aicore__ static inline void poll(__gm__ uint8_t* address, uint64_t epoch) {
        while (asc_load_dev((__gm__ uint64_t*)address) < epoch) {}
    }

    // W4A8 W2 produces three BF16 outputs per token. Apply FP32 route
    // probabilities before rounding the combined routed result to BF16.
    __simd_vf__ static inline void weighted(__ubuf__ Workspace* u, __ubuf__ Bf* dst, float scale) {
        auto all = asc_create_mask_b32(PAT_ALL);
        for (int token = 0; token < Tokens; ++token) {
            for (int col = 0; col < Width; col += 64) {
                Vec sum;
                asc_duplicate_scalar(sum, 0.f);
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    int r = token * 3 + k;
                    Vec weight, term = expand(u->routed + r * Width + col, all);
                    asc_loadalign_brc(weight, u->partial + r);
                    asc_mul_scalar(weight, weight, scale, all);
                    asc_mul(term, term, weight, all);
                    asc_add(sum, sum, term, all);
                }
                int i = token * Width + col;
                experts::roundBf(sum);
                Vec shared = expand(u->shared + i, all);
                asc_add(sum, sum, shared, all);
                store(dst + i, sum, all);
            }
        }
        asc_mem_bar(VST_VLD);
    }

    template<bool Early, class Args>
    __aicore__ static inline void push(const Args& a, __ubuf__ Workspace* u, int slot, int stripe) {
        int col = stripe * Width;
        if constexpr (Args::w4a8) read(u->partial, a.n1_prob, Tokens * 3 * 4);
        read(u->routed, a.part24 + col, Width * 2, 0, (Args::w4a8 ? 3 : 4) * Tokens, Hidden * 2, Width * 2);
        read(u->shared, a.shared + col, Width * 2, 0, Tokens, Hidden * 2, Width * 2);
        asc_sync();
        auto local = u->rows[a.rank];
        if constexpr (Args::w4a8) weighted(u, local, a.n1_mult);
        else fold<4>(u->shared, u->routed, local);
        fence<PIPE_V, PIPE_MTE3>();
        int offset = payload(slot, a.rank, stripe);
        #pragma unroll
        for (int i = 1; i < Ranks; ++i)
            write((__gm__ uint8_t*)(u->peer[a.rank ^ i] + offset), local, Bytes, 4);
        if constexpr (Early) write(a.win + offset, local, Bytes);
    }

    template<class Args>
    __aicore__ static inline void carry(const Args& a, __ubuf__ Workspace* u, int worker) {
        int col = worker * Width;
        read(u->residual, a.nres + col, Width * 2, 0, 4 * Tokens, Hidden * 2, Width * 2);
        read(u->comb, a.ncomb, sizeof(u->comb));
        read(u->pre, a.npre, Tokens * 16);
        read(u->post, a.npost, Tokens * 16);
        read(u->gamma, a.gamma2 + col, Width * 2);
        asc_sync();
        read(u->weight, a.fn2 + col, Width * 4, 4, 96, Hidden * 4, Width * 4);
        hc::mix<Width, Tokens>(u->residual, u->comb, u->mixed);
    }

    template<class Args>
    __aicore__ static inline void phaseOne(const Args& a, __ubuf__ Workspace* u, int worker) {
        update(u);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.next_res + worker * Width, u->next, Width * 2, 0, 4 * Tokens, Hidden * 2, Width * 2);
        write(a.mhc_scr + RmsBase + worker * 8, u->rms, 32);
    }

    template<class Args>
    __aicore__ static inline void emitPartial(const Args& a, __ubuf__ Workspace* u, int worker) {
        project(u);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.mhc_scr + worker * Partial, u->partial, Partial * 4, 0, Tokens, Workers * Partial * 4, Partial * 4);
    }

    template<class Args>
    __aicore__ static inline void finish(const Args& a, __ubuf__ Workspace* u, int worker) {
        if (worker < Workers) {
            read(u->totals, a.mhc_scr + RmsBase, Workers * 32);
            fence<PIPE_MTE2, PIPE_V>();
            normalize(u, a.neps2);
            output::quantize<Stripe, Args::w4a8>(u->hidden, u->quant, u->exponent);
            pack(u);
            fence<PIPE_V, PIPE_MTE3>();
            write(a.next_y + worker * Width, u->hidden, Width * 2, 0, Tokens, Hidden * 2, Width * 2);
            write(a.next_fp8 + worker * Width, u->quant, Width, 0, Tokens, Hidden, Width);
            constexpr int pitch = (Tokens == 5 || Tokens == 7) ? 64 : 2 * Tokens;
            write(a.next_gsf + worker * 2 * pitch, u->packed, 2 * Tokens, 0, 2, pitch, 32);
        }
    }

    template<class Args>
    __aicore__ static inline void sink(const Args& a, __ubuf__ Workspace* u, int worker) {
        if (worker >= SinkStart && worker < PeerStart) {
            int pair = worker - SinkStart;
            read(u->weight, a.mhc_scr + pair * Pair, Pair * 4);
            read(u->scales, a.sc2, 12);
            read(u->bias, a.bs2, 96);
            fence<PIPE_MTE2, PIPE_V>();
            hc::resolveMix<Workers>(u->weight, a.neps2, u->scales, u->bias, a.heps2, u->pre, u->post, u->comb);
            fence<PIPE_V, PIPE_MTE3>();
            int bytes = ((Tokens == 5 && pair == 2) || (Tokens == 7 && pair == 3)) ? 16 : 32;
            write(a.next_pre + pair * 8, u->pre, bytes);
            write(a.next_post + pair * 8, u->post, bytes);
            write(a.next_comb + pair * 32, u->comb, bytes * 4);
        }
    }
    template<bool Boundary, bool Early = false, class Args>
    __aicore__ static inline void post(const Args& a, int core, int lane) {
        auto u = (__ubuf__ Workspace*)0;
        int worker = 2 * core + lane;
        uint64_t ctrl = asc_get_ctrl();
        asc_set_ctrl(ctrl & ~((1ULL << 60) | (1ULL << 48)));
        auto counter = (__gm__ uint64_t*)(a.win + 64);
        auto epoch = asc_load_dev(counter);
        int slot = epoch & 7;
        // Lane 0 publishes the first half of W2 in moe::consume. Lane 1
        // pushes those 20 stripes while the second half is still computing.
        if (lane == 1) {
            read(u->peer, a.win, 64);

            if (core < Workers / 2) push<true>(a, u, slot, core);
        }

        ffts_cross_core_sync(PIPE_MTE3, ffts(11));
        asc_sync_block_wait(PIPE_S, 11);
        asc_set_ctrl(ctrl & ~((1ULL << 56) | (1ULL << 48)));
        if (lane == 0) read(u->peer, a.win, 64);
        if (worker < Workers / 2)
            read(u->rows[a.rank], a.win + payload(slot, a.rank, worker), Bytes);
        else if (worker < Workers)
            push<false>(a, u, slot, worker);
        ffts_cross_core_sync(PIPE_MTE3, ffts(3));
        // Seed the residual matvec while seven independent workers handle
        // ARRIVE. Boundary launches also fence reuse of the next ring slot.
        if constexpr (!Boundary)
            if (worker < Workers) carry(a, u, worker);
        asc_sync_block_wait(PIPE_S, 3);
        bool control = worker >= PeerStart && worker < PeerStart + Ranks - 1;
        int peer = (a.rank + worker - PeerStart + 1) & 7;
        if (control) {
            asc_sync();
            int row = Arrive + slot * 512;
            send(u->peer[peer] + row + a.rank * 64, epoch);
            poll(a.win + row + peer * 64, epoch);
            if constexpr (Tokens == 7) {
                if (epoch >= 7) poll(a.win + Done + ((slot + 2) & 7) * 512 + peer * 64, epoch - 6);
                if constexpr (!Boundary)
                    if (epoch >= 6) poll(a.win + Done + ((slot + 3) & 7) * 512 + peer * 64, epoch - 5);
            } else if constexpr (Boundary) {
                if (epoch >= 8) poll(a.win + Done + ((slot + 1) & 7) * 512 + peer * 64, epoch - 7);
            }
        }
        ffts_cross_core_sync(PIPE_MTE2, ffts(4));
        asc_sync_block_wait(PIPE_MTE2, 4);
        if (worker < Workers) {
            #pragma unroll
            for (int step = 1; step < Ranks; ++step) {
                int src = a.rank ^ step;
                read(u->rows[src], a.win + payload(slot, src, worker), Bytes, 4);
            }
            asc_sync();
            fold<7>(u->rows[0], u->rows[1], u->sum);
            if constexpr (Boundary) {
                fence<PIPE_V, PIPE_MTE3>();
                write(a.moe_out + worker * Width, u->sum, Width * 2, 0, Tokens, Hidden * 2, Width * 2);
            } else {
                phaseOne(a, u, worker);
                if constexpr (!Early) emitPartial(a, u, worker);
            }
        }
        ffts_cross_core_sync(PIPE_MTE3, ffts(5));
        asc_sync_block_wait(PIPE_MTE2, 5);
        if (control) {
            send(u->peer[peer] + Done + slot * 512 + a.rank * 64, epoch);
            if constexpr (Tokens == 7)
                send(u->peer[peer] + Done + ((slot + 1) & 7) * 512 + a.rank * 64, epoch + 1);
        }
        if (worker == EpochOwner) send((uint64_t)counter, epoch + (Tokens == 7 ? 2 : 1));
        if constexpr (!Boundary) {
            finish(a, u, worker);
            if constexpr (Early) {
                // Pair with the existing cube wait. QKV only reads the published activations.
                qkv::publish<PIPE_MTE3, 1>();
                if (worker < Workers) emitPartial(a, u, worker);
                ffts_cross_core_sync(PIPE_MTE3, ffts(8));
                asc_sync_block_wait(PIPE_MTE2, 8);
            }
            sink(a, u, worker);
        }
        asc_sync();
        asc_set_ctrl(ctrl);
    }
};
} // namespace dsv41::aot::track_f
