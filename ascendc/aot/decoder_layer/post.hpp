// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wo.hpp"
#include "hc.hpp"

namespace dsv41::aot::layer::push40 {
using Bf = bfloat16_t;
using Vec = vector_float;
using Bits = vector_uint32_t;
constexpr int Width = 128, Tokens = 6, Workers = 40, Hidden = Workers * Width;
constexpr int Stripe = Tokens * Width, Ranks = 8, Bytes = Stripe * sizeof(Bf);
constexpr int Partial = 32, Pair = Workers * Partial * 2, RmsBase = Tokens * Workers * Partial;
constexpr int EpochOwner = Workers, SinkStart = EpochOwner + 1, PeerStart = SinkStart + 3;

// Each AIV owns a column stripe. Its partial sums remain in UB across the
// rank exchange. The three Sinkhorn workers use the weight tile as scratch.
struct Workspace {
    uint64_t peer[Ranks];
    Bf shared[Stripe], routed[4 * Stripe], rows[Ranks][Stripe], sum[Stripe];
    Bf residual[4 * Stripe], next[4 * Stripe], gamma[Width], hidden[Stripe];
    float comb[Tokens * 16], pre[Tokens * 4], post[Tokens * 4];
    float mixed[4 * Stripe], activation[Stripe], partial[Tokens * Partial], rms[8];
    float weight[24 * 4 * Width], scales[8], bias[24];
    uint8_t quant[Stripe], packed[64];
    uint32_t exponent[32];
};
static_assert(sizeof(Workspace) <= 192 * 1024);

using hc::add, hc::load, hc::mac, hc::mul, hc::splat, hc::sum;

// Shared + four routed planes, then rank 0 + ranks 1..7. Keep both BF16
// rounding points, including the one immediately before the mHC update.
template<int Count>
__simd_vf__ inline void fold(__ubuf__ Bf* first, __ubuf__ Bf* rest, __ubuf__ Bf* dst) {
    auto all = asc_create_mask_b32(PAT_ALL);
    #pragma unroll 4
    for (int col = 0; col < Stripe; col += 64) {
        Vec total = load(first + col);
        #pragma unroll
        for (int plane = 0; plane < Count; ++plane)
            total = add(total, load(rest + plane * Stripe + col));
        hc::pack(dst + col, total, all);
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void update(__ubuf__ Workspace* u) {
    auto all = asc_create_mask_b32(PAT_ALL);
    Vec zero = hc::scalar(0.f);
    asc_storealign(u->rms, zero, asc_create_mask_b32(PAT_VL8));
    for (int t = 0; t < Tokens; ++t) {
        Vec x = load(u->sum + t * Width), y = load(u->sum + t * Width + 64);
        Vec left = zero, right = zero, squares = zero;
        for (int r = 0; r < 4; ++r) {
            int idx = 4 * t + r;
            auto mix = u->mixed + (r * Tokens + t) * Width;
            Vec pre = splat(u->pre + idx), post = splat(u->post + idx);
            Vec a = mac(load(mix), x, post), b = mac(load(mix + 64), y, post);
            asc_storealign(mix, a, all);
            asc_storealign(mix + 64, b, all);
            hc::pack(u->next + idx * Width, a, all);
            hc::pack(u->next + idx * Width + 64, b, all);
            squares = mac(mac(squares, a, a), b, b);
            left = mac(left, a, pre);
            right = mac(right, b, pre);
        }
        asc_storealign(u->activation + t * Width, left, all);
        asc_storealign(u->activation + t * Width + 64, right, all);
        asc_storealign_1st(u->partial + t * Partial + 24, sum(squares));
        asc_storealign_1st(u->rms + t, sum(mac(mul(left, left), right, right)));
    }
    asc_mem_bar(VST_VLD);
}

// Keep the even/odd head pairs and low/high lane summation order.
__simd_callee__ inline Vec dotPair(hc::F w, Vec a, Vec b, Vec c, Vec d) {
    Vec lo = mac(mul(a, load(w)), c, load(w + 2 * Width));
    Vec hi = mac(mul(b, load(w + 64)), d, load(w + 2 * Width + 64));
    return add(lo, hi);
}

__simd_vf__ inline void project(__ubuf__ Workspace* u) {
    for (int t = 0; t < Tokens; ++t) {
        auto p = u->mixed + t * Width;
        Vec a = load(p), b = load(p + 64);
        Vec c = load(p + Stripe), d = load(p + Stripe + 64);
        Vec e = load(p + 2 * Stripe), f = load(p + 2 * Stripe + 64);
        Vec g = load(p + 3 * Stripe), h = load(p + 3 * Stripe + 64);
        #pragma unroll 2
        for (int j = 0; j < 24; ++j) {
            auto w = u->weight + j * 4 * Width;
            Vec even = dotPair(w, a, b, e, f);
            Vec odd = dotPair(w + Width, c, d, g, h);
            asc_storealign_1st(u->partial + t * Partial + j, sum(add(even, odd)));
        }
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void normalize(__ubuf__ Workspace* u, float epsilon) {
    auto all = asc_create_mask_b32(PAT_ALL);
    auto eight = asc_create_mask_b32(PAT_VL8);
    Bits lane;
    asc_arange((vector_int32_t&)lane, 0);
    // Match the five 8-stripe blocks and the subsequent 4/2/1 reduction.
    auto w = u->weight;
    Vec a = add(add(load(w), load(w + 64)), add(load(w + 128), load(w + 192)));
    a = add(a, load(w + 256));
    #pragma unroll
    for (int distance = 32; distance >= 8; distance /= 2) {
        Vec other;
        Bits peer;
        asc_add_scalar(peer, lane, distance, all);
        asc_gather(other, a, peer);
        a = add(a, other);
    }
    asc_mul_scalar(a, a, 1.f / Hidden, eight);
    asc_add_scalar(a, a, epsilon, eight);
    asc_sqrt(a, a, eight);
    asc_div(a, hc::scalar(1.f), a, eight);
    asc_storealign(u->rms, a, eight);
    asc_mem_bar(VST_VLD);
    for (int t = 0; t < Tokens; ++t) {
        Vec inv = splat(u->rms + t);
        #pragma unroll
        for (int col = 0; col < Width; col += 64) {
            int offset = t * Width + col;
            Vec x = mul(mul(load(u->activation + offset), inv), load(u->gamma + col));
            hc::pack(u->hidden + offset, x, all);
        }
    }
    asc_mem_bar(VST_VLD);
}

// Interleave the two scale bytes of each 64-column block, grouped by token.
__simd_vf__ inline void pack(__ubuf__ Workspace* u) {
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
constexpr int Arrive = 512, Done = 4608, Data = 8704, SlotBytes = 524288;
__aicore__ inline int payload(int slot, int rank, int stripe) {
    return Data + slot * SlotBytes + (rank * Workers + stripe) * Bytes;
}
__aicore__ inline void send(uint64_t address, uint64_t epoch) {
    asc_store_dev((__gm__ uint64_t*)address, epoch);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}
__aicore__ inline void poll(__gm__ uint8_t* address, uint64_t epoch) {
    while (asc_load_dev((__gm__ uint64_t*)address) < epoch) {}
}

template<bool Early, class Args>
__aicore__ inline void push(const Args& a, __ubuf__ Workspace* u, int slot, int stripe) {
    int col = stripe * Width;
    read(u->routed, a.part24 + col, Width * 2, 0, 24, Hidden * 2, Width * 2);
    read(u->shared, a.shared + col, Width * 2, 0, Tokens, Hidden * 2, Width * 2);
    asc_sync();
    auto local = u->rows[a.rank];
    fold<4>(u->shared, u->routed, local);
    fence<PIPE_V, PIPE_MTE3>();
    int offset = payload(slot, a.rank, stripe);
    #pragma unroll
    for (int i = 1; i < Ranks; ++i)
        write((__gm__ uint8_t*)(u->peer[a.rank ^ i] + offset), local, Bytes, 4);
    if constexpr (Early) write(a.win + offset, local, Bytes);
}

template<class Args>
__aicore__ inline void carry(const Args& a, __ubuf__ Workspace* u, int worker) {
    int col = worker * Width;
    read(u->residual, a.nres + col, Width * 2, 0, 24, Hidden * 2, Width * 2);
    read(u->comb, a.ncomb, sizeof(u->comb));
    read(u->pre, a.npre, sizeof(u->pre));
    read(u->post, a.npost, sizeof(u->post));
    read(u->gamma, a.gamma2 + col, Width * 2);
    asc_sync();
    read(u->weight, a.fn2 + col, Width * 4, 4, 96, Hidden * 4, Width * 4);
    hc::mix<Width>(u->residual, u->comb, u->mixed);
}

template<class Args>
__aicore__ inline void phaseOne(const Args& a, __ubuf__ Workspace* u, int worker) {
    update(u);
    fence<PIPE_V, PIPE_MTE3>();
    write(a.next_res + worker * Width, u->next, Width * 2, 0, 24, Hidden * 2, Width * 2);
    write(a.mhc_scr + RmsBase + worker * 8, u->rms, 32);
    project(u);
    fence<PIPE_V, PIPE_MTE3>();
    write(a.mhc_scr + worker * Partial, u->partial, Partial * 4, 0, Tokens, Workers * Partial * 4, Partial * 4);
}

template<class Args>
__aicore__ inline void finish(const Args& a, __ubuf__ Workspace* u, int worker) {
    if (worker < Workers) {
        read(u->weight, a.mhc_scr + RmsBase, Workers * 32);
        fence<PIPE_MTE2, PIPE_V>();
        normalize(u, a.neps2);
        output::quantize<Stripe>(u->hidden, u->quant, u->exponent);
        pack(u);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.next_y + worker * Width, u->hidden, Width * 2, 0, Tokens, Hidden * 2, Width * 2);
        write(a.next_fp8 + worker * Width, u->quant, Width, 0, Tokens, Hidden, Width);
        write(a.next_gsf + worker * 4 * Tokens, u->packed, 2 * Tokens, 0, 2, 2 * Tokens, 32);
    } else if (worker >= SinkStart && worker < PeerStart) {
        int pair = worker - SinkStart;
        read(u->weight, a.mhc_scr + pair * Pair, Pair * 4);
        read(u->scales, a.sc2, 12);
        read(u->bias, a.bs2, 96);
        fence<PIPE_MTE2, PIPE_V>();
        hc::resolveMix<Workers>(u->weight, a.neps2, u->scales, u->bias, a.heps2, u->pre, u->post, u->comb);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.next_pre + pair * 8, u->pre, 32);
        write(a.next_post + pair * 8, u->post, 32);
        write(a.next_comb + pair * 32, u->comb, 128);
    }
}
}  // namespace dsv41::aot::layer::push40

namespace dsv41::aot::layer {
template<bool Boundary, class Args>
__aicore__ inline void post(const Args& a, int core, int lane) {
    using namespace push40;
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
        ffts_cross_core_sync(PIPE_MTE3, ffts(12));
        asc_sync_block_wait(PIPE_S, 12);
        if (core < Workers / 2) push<true>(a, u, slot, core);
    }
    if constexpr (Boundary) asc_sync_block_wait(PIPE_S, 7);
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
        if constexpr (Boundary)
            if (epoch >= 8) poll(a.win + Done + ((slot + 1) & 7) * 512 + peer * 64, epoch - 7);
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
        }
    }
    ffts_cross_core_sync(PIPE_MTE3, ffts(5));
    asc_sync_block_wait(PIPE_MTE2, 5);
    if (control) send(u->peer[peer] + Done + slot * 512 + a.rank * 64, epoch);
    if (worker == EpochOwner) send((uint64_t)counter, epoch + 1);
    if constexpr (!Boundary) finish(a, u, worker);
    asc_sync();
    asc_set_ctrl(ctrl);
}
}  // namespace dsv41::aot::layer
