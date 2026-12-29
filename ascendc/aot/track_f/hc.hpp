// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"
#include "sinkhorn.hpp"

namespace dsv41::aot::track_f::hc {
// Keep VF names stable in the original Track F image.
#ifdef DSV41_TRACK_F_DRAFT_W4A8
inline constexpr bool DraftMx8 = true;
#else
inline constexpr bool DraftMx8 = false;
#endif
using Bf = bfloat16_t;
using V = vector_float;
using F = __ubuf__ float*;
using B = __ubuf__ Bf*;
__simd_callee__ inline auto full() { return asc_create_mask_b32(PAT_ALL); }
__simd_callee__ inline V scalar(float x) { V v; asc_duplicate_scalar(v, x); return v; }
__simd_callee__ inline V splat(F x) { V v; asc_loadalign_brc(v, x); return v; }
__simd_callee__ inline V load(F x) { V v; asc_loadalign(v, x); return v; }
__simd_callee__ inline V load(B x) {
    vector_bfloat16_t p; V v; asc_loadalign_unpack(p, x); asc_bfloat162float(v, p, full()); return v;
}
__simd_callee__ inline V pack(B dst, V x, vector_bool mask) {
    vector_bfloat16_t p;
    asc_float2bfloat16_rn(p, x, mask, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)dst, (vector_uint32_t&)p, mask);
    asc_bfloat162float(x, p, mask);
    return x;
}
__simd_callee__ inline V mul(V a, V b) { V v; asc_mul(v, a, b, full()); return v; }
__simd_callee__ inline V add(V a, V b) { V v; asc_add(v, a, b, full()); return v; }
__simd_callee__ inline V mac(V a, V b, V c) { asc_mula(a, b, c, full()); return a; }
__simd_callee__ inline V sum(V a) { V v; asc_reduce_sum(v, a, full()); return v; }
__simd_callee__ inline V tail(V a) { asc_select(a, a, scalar(0), asc_create_mask_b32(PAT_VL32)); return a; }

// [token, input head, column] x [token, input head, output head].
// Push32 pads each FP32 stripe to three vectors. Push40 needs no padding.
template<int Width, int Tokens = 6>
__simd_vf__ inline void mix(B res, F comb, F out) {
    constexpr int pitch = (Width + 63) / 64 * 64;
    for (int t = 0; t < Tokens; ++t) {
        for (int r = 0; r < 4; ++r) {
            F c = comb + t * 16 + r;
            V a = splat(c), b = splat(c + 4), h = splat(c + 8), d = splat(c + 12);
#pragma unroll
            for (int j = 0; j < pitch; j += 64) {
                B row = res + t * 4 * Width + j;
                V z = mac(mul(load(row), a), load(row + Width), b);
                z = mac(mac(z, load(row + 2 * Width), h), load(row + 3 * Width), d);
                asc_storealign(out + (r * Tokens + t) * pitch + j, j == 128 ? tail(z) : z, full());
            }
        }
    }
    asc_mem_bar(VST_VLD);
}

// Compute the local terms of ||R + post x||² and F(R + post x) while
// the other subblock broadcasts x. Keep the two reductions separate.
template<int Tokens = 6>
__simd_vf__ inline void prepare(F residual, F post, F stats, F cross) {
    for (int t = 0; t < Tokens; ++t) {
        V squares = scalar(0), norm = scalar(0), lo = scalar(0), hi = scalar(0), end = scalar(0);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            F row = residual + (r * Tokens + t) * 192;
            V p = splat(post + t * 4 + r), x = load(row), y = load(row + 64), z = load(row + 128);
            squares = mac(mac(mac(squares, x, x), y, y), z, z);
            norm = mac(norm, p, p);
            lo = mac(lo, x, p); hi = mac(hi, y, p); end = mac(end, z, p);
        }
        asc_storealign_1st(stats + t, sum(squares));
        asc_storealign_1st(stats + 8 + t, norm);
        asc_storealign(cross + t * 192, add(lo, lo), full());
        asc_storealign(cross + t * 192 + 64, add(hi, hi), full());
        asc_storealign(cross + t * 192 + 128, add(end, end), full());
    }
    asc_mem_bar(VST_VLD);
}

template<int Tokens = 6>
__simd_vf__ inline void project(F weights, F residual, F post, F partial, F effective) {
    for (int t = 0; t < Tokens; ++t) {
        for (int o = 0; o < 24; ++o) {
            V dot = scalar(0), lo = scalar(0), hi = scalar(0), end = scalar(0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                F row = residual + (r * Tokens + t) * 192;
                F w = weights + (r * 24 + o) * 160;
                V p = splat(post + t * 4 + r), x = load(w), y = load(w + 64), z = tail(load(w + 128));
                dot = mac(mac(mac(dot, load(row), x), load(row + 64), y), load(row + 128), z);
                lo = mac(lo, x, p); hi = mac(hi, y, p); end = mac(end, z, p);
            }
            asc_storealign_1st(partial + t * 32 + o, sum(dot));
            F dst = effective + (t * 24 + o) * 160;
            asc_storealign(dst, lo, full()); asc_storealign(dst + 64, hi, full());
            asc_storealign(dst + 128, end, asc_create_mask_b32(PAT_VL32));
        }
    }
    asc_mem_bar(VST_VLD);
}

template<int Tokens = 6>
__simd_callee__ inline V combine(B row) {
    V total = load(row);
#pragma unroll
    for (int peer = 1; peer < 8; ++peer) total = add(total, load(row + peer * (Tokens * 160)));
    vector_bfloat16_t rounded;
    asc_float2bfloat16_rn(rounded, total, full(), ASC_POSITION_EVEN);
    asc_bfloat162float(total, rounded, full());
    return total;
}
__simd_callee__ inline V dot3(V x, V y, V z, F row) {
    return sum(mac(mac(mul(x, load(row)), y, load(row + 64)), z, tail(load(row + 128))));
}

template<int Tokens = 6>
__simd_vf__ inline void finish(B rows, F stats, F cross, F effective, F partial) {
    for (int t = 0; t < Tokens; ++t) {
        V x = combine<Tokens>(rows + t * 160), y = combine<Tokens>(rows + t * 160 + 64), z = tail(combine<Tokens>(rows + t * 160 + 128));
        V norm = sum(mac(mac(mul(x,x), y,y), z,z));
        V delta = mac(dot3(x,y,z,cross + t * 192), norm, splat(stats + t + 8));
        asc_storealign_1st(partial + t * 32 + 24, add(splat(stats + t), delta));
        for (int o = 0; o < 24; ++o) {
            F dst = partial + t * 32 + o;
            asc_storealign_1st(dst, add(splat(dst), dot3(x,y,z,effective + (t * 24 + o) * 160)));
        }
    }
    asc_mem_bar(VST_VLD);
}

__simd_callee__ inline void rounded(V& x) {
    vector_bfloat16_t p;
    asc_float2bfloat16_rn(p, x, full(), ASC_POSITION_EVEN);
    asc_bfloat162float(x, p, full());
}

template<int N>
__simd_callee__ inline void roundHf32(F weights) {
    // Match the Cube HC projection's ten fraction bits, ties to even.
    auto p = reinterpret_cast<__ubuf__ uint32_t*>(weights);
    auto all = full();
    vector_uint32_t one, mask;
    asc_duplicate_scalar(one, 1u);
    asc_duplicate_scalar(mask, 0xffffe000u);
    for (int i = 0; i < N; i += 64) {
        vector_uint32_t x, tie;
        asc_loadalign(x, p + i);
        asc_shiftright_scalar(tie, x, 13, all);
        asc_and(tie, tie, one, all);
        asc_add_scalar(x, x, 4095u, all);
        asc_add(x, x, tie, all);
        asc_and(x, x, mask, all);
        asc_storealign(p + i, x, all);
    }
    asc_mem_bar(VST_VLD);
}

// The standalone draft exposes the post residual in BF16 before
// computing its projection and squared norm. Both lanes use that value.
template<int Cap, int Tokens>
__simd_vf__ inline void draftProject(B rows, F mix, F post, F weights, F partial) {
    roundHf32<96 * 160>(weights);
    for (int t = 0; t < Tokens; ++t) {
        V x = combine<Cap>(rows + t * 160), y = combine<Cap>(rows + t * 160 + 64), z = tail(combine<Cap>(rows + t * 160 + 128));
        V energy = scalar(0);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            F row = mix + (r * Cap + t) * 192;
            V p = splat(post + t * 4 + r);
            V a = mac(load(row), x, p), b = mac(load(row + 64), y, p), c = tail(mac(load(row + 128), z, p));
            rounded(a); rounded(b); rounded(c);
            energy = mac(mac(mac(energy, a, a), b, b), c, c);
            asc_storealign(row, a, full());
            asc_storealign(row + 64, b, full());
            asc_storealign(row + 128, c, full());
        }
        asc_storealign_1st(partial + t * 32 + 24, sum(energy));
        asc_mem_bar(VST_VLD);
        for (int o = 0; o < 24; ++o) {
            V dot = scalar(0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                F row = mix + (r * Cap + t) * 192;
                F w = weights + (r * 24 + o) * 160;
                dot = mac(mac(mac(dot, load(row), load(w)), load(row + 64), load(w + 64)),
                          load(row + 128), tail(load(w + 128)));
            }
            asc_storealign_1st(partial + t * 32 + o, sum(dot));
        }
    }
    asc_mem_bar(VST_VLD);
}

template<int Tokens = 6>
__simd_vf__ inline void collapse(B rows, F res, F post, F pre, B next, F hidden, F rms) {
    asc_storealign(rms, scalar(0), asc_create_mask_b32(PAT_VL8));
    for (int t = 0; t < Tokens; ++t) {
        V x = combine<Tokens>(rows + t * 160), y = combine<Tokens>(rows + t * 160 + 64), z = tail(combine<Tokens>(rows + t * 160 + 128));
        V lo = scalar(0), hi = scalar(0), end = scalar(0);
        for (int r = 0; r < 4; ++r) {
            F row = res + (r * Tokens + t) * 192;
            V p = splat(post + t * 4 + r), w = splat(pre + t * 4 + r);
            V a = mac(load(row), x, p), b = mac(load(row + 64), y, p), c = tail(mac(load(row + 128), z, p));
            if constexpr (hc::DraftMx8) { rounded(a); rounded(b); rounded(c); }
            B dst = next + (t * 4 + r) * 160;
            pack(dst, a, full()); pack(dst + 64, b, full()); pack(dst + 128, c, asc_create_mask_b32(PAT_VL32));
            lo = mac(lo, a, w); hi = mac(hi, b, w); end = mac(end, c, w);
        }
        if constexpr (hc::DraftMx8) { rounded(lo); rounded(hi); rounded(end); }
        asc_storealign(hidden + t * 160, lo, full()); asc_storealign(hidden + t * 160 + 64, hi, full());
        asc_storealign(hidden + t * 160 + 128, end, asc_create_mask_b32(PAT_VL32));
        asc_storealign_1st(rms + t, sum(mac(mac(mul(lo,lo),hi,hi),end,end)));
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void normalize(F squares, F input, B gamma, B result, float eps, int token) {
    auto all = full();
    V energy = add(add(load(squares), load(squares + 64)), add(load(squares + 128), load(squares + 192)));
    vector_uint32_t lane, index;
    asc_arange((vector_int32_t&)lane, 0);
#pragma unroll
    for (int stride = 32; stride >= 8; stride /= 2) {
        V other;
        asc_add_scalar(index, lane, stride, all);
        asc_gather(other, energy, index);
        energy = add(energy, other);
    }
    V rms = add(mul(energy, scalar(1.f / 5120)), scalar(eps)), inverse;
    asc_sqrt(rms, rms, all);
    asc_div(inverse, scalar(1.f), rms, all);
    asc_duplicate_scalar(index, token);
    asc_gather(inverse, inverse, index);
#pragma unroll 2
    for (int i = 0; i < 1024; i += 64) pack(result + i, mul(mul(load(input + i), inverse), load(gamma + i)), all);
    asc_mem_bar(VST_VLD);
}

template<int Tokens = 6>
struct Stripe {
    uint64_t peers[8];
    float post[32], pre[32], comb[Tokens * 16], stats[16], rms[8], scale[8], bias[24];
    Bf source[Tokens * 4 * 160], rows[8][Tokens * 160];
    float mixed[Tokens * 4 * 192], cross[Tokens * 192], partial[Tokens * 32];
    union {
        struct { float weights[96 * 160], effective[Tokens * 24 * 160]; };
        struct { Bf next[Tokens * 4 * 160]; float hidden[Tokens * 160]; };
    };
};
static_assert(sizeof(Stripe<6>) + 12288 <= 256 * 1024);
static_assert(sizeof(Stripe<7>) + 12288 <= 256 * 1024);

__aicore__ inline void poll(__gm__ uint64_t* word, uint64_t value, bool done = false) {
    while (true) {
        auto seen = asc_load_dev(word);
        if (done ? seen >= value : seen == value) break;
        auto until = asc_get_system_cycle() + 32;
        while (asc_get_system_cycle() < until) {}
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    fence<PIPE_S, PIPE_MTE2, EVENT_ID1>();
}

template<int Cap> __aicore__ inline int rankOff(uint64_t slot, int c, int r) {
    if constexpr (Cap == 7) return 8704 + ((r & 4) ? int((slot + 1) & 7) : int(slot)) * 524288 + (r & 3) * 131072 + c * 4096;
    return 8704 + int(slot) * 524288 + c * 2048 + r * 65536;
}

template<class Args>
__aicore__ inline void push32(const Args& a, int core, int lane) {
    constexpr int Cap = Args::rows > 6 ? 7 : 6;
    constexpr int MsgBytes = Cap * 160 * 2;
    constexpr int RmsOff = Cap == 7 ? 8192 : 6144;
    constexpr int HidOff = Cap == 7 ? 8448 : 6400;
    uint64_t ctrl = asc_get_ctrl();
    asc_set_ctrl(ctrl & ~((1ULL << 56) | (1ULL << 48)));
    auto u = (__ubuf__ Stripe<Cap>*)12288;
    auto counter = (__gm__ uint64_t*)(a.win + 64);
    uint64_t epoch = asc_load_dev(counter), slot = epoch & 7;
    uint64_t tag = 0x5A3CE71900000000ULL | (epoch & 0xffffffff);
    int physical = core;
    // Seven-row traffic pairs slot (ranks 0..3) and (slot+1)&7 (ranks 4..7).
    if constexpr (Cap == 7) if (epoch >= 8) {
        if (!lane && core < 7) poll((__gm__ uint64_t*)(a.win + 4608 + ((slot + 1) & 7) * 512 + (a.rank ^ (core + 1)) * 64), epoch - 7, true);
        ffts_cross_core_sync(PIPE_MTE2, ffts(10)); asc_sync_block_wait(PIPE_S, 10);
    }
    for (; core < 32; core += Args::cubes) {
        int rank = a.rank;
        read(u->peers, a.win, 64);
        read(u->source, a.res + core * 160, 320, 0, Args::rows * 4, 10240, 320);
        read(u->comb, a.comb, Args::rows * 64);
        read(u->post, a.post, Args::rows * 16);
        if (!lane) read(u->pre, a.pre, Args::rows * 16);

        asc_sync();
        mix<160, Cap>(u->source, u->comb, u->mixed);
        if (!lane) {
            B local = core == physical ? (B)7168 : (B)0;
            asc_sync_intra_wait(PIPE_MTE3, core == physical ? 12 : 10);
            int offset = rankOff<Cap>(slot, core, rank);
#pragma unroll
            for (int step = 0; step < 8; ++step)
                write((__gm__ uint8_t*)u->peers[rank ^ step] + offset, local, MsgBytes, step ? 4 : 0);
            asc_sync_intra_arrive(PIPE_MTE3, core == physical ? 12 : 10);
            fence<PIPE_MTE3, PIPE_S, EVENT_ID2>();
#pragma unroll
            for (int step = 0; step < 8; ++step)
                asc_store_dev((__gm__ uint64_t*)(u->peers[rank ^ step] + offset + MsgBytes), tag);
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                read(u->weights + r * 3840, a.fn + r * 5120 + core * 160, 640, 4, 24, 81920, 640);
            if constexpr (!Args::w4a8) prepare<Cap>(u->mixed, u->post, u->stats, u->cross);
            fence<PIPE_MTE2, PIPE_V>();
            if constexpr (!Args::w4a8) project<Cap>(u->weights, u->mixed, u->post, u->partial, u->effective);
        }
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            int peer = lane ? step : rank ^ step;
            auto src = a.win + rankOff<Cap>(slot, core, peer);
            poll((__gm__ uint64_t*)(src + MsgBytes), tag);
            read(u->rows[peer], src, MsgBytes, 4);
        }
        if constexpr (Cap == 7) {
            if (!lane && core < 7 && epoch >= 7) poll((__gm__ uint64_t*)(a.win + 4608 + ((slot + 2) & 7) * 512 + (rank ^ (core + 1)) * 64), epoch - 6, true);
            if (lane && core < 7 && epoch >= 6) poll((__gm__ uint64_t*)(a.win + 4608 + ((slot + 3) & 7) * 512 + (rank ^ (core + 1)) * 64), epoch - 5, true);
        } else if (!lane && core < 7 && epoch >= 8) {
            poll((__gm__ uint64_t*)(a.win + 4608 + ((slot + 1) & 7) * 512 + (rank ^ (core + 1)) * 64), epoch - 7, true);
        }
        fence<PIPE_MTE2, PIPE_V>();
        if (lane) {
            if constexpr (Args::w4a8)
                draftProject<Cap, Args::rows>(u->rows[0], u->mixed, u->post, u->weights, u->partial);
            else finish<Cap>(u->rows[0], u->stats, u->cross, u->effective, u->partial);
            fence<PIPE_V, PIPE_MTE3>();
            write(a.mhc_scr + core * 32, u->partial, 128, 0, Cap, 4096, 128);
        } else {
            collapse<Cap>(u->rows[0], u->mixed, u->post, u->pre, u->next, u->hidden, u->rms);
            fence<PIPE_V, PIPE_MTE3>();
            write(a.nres + core * 160, u->next, 320, 0, Args::rows * 4, 10240, 320);
            write(a.mhc_scr + RmsOff + core * 8, u->rms, 32);
            write(a.mhc_scr + HidOff + core * 160, u->hidden, 640, 0, Cap, 20480, 640);
        }
        if constexpr (Args::cubes < 32) asc_sync();
    }
    core = physical;
    int rank = a.rank, worker = core * 2 + lane;
    ffts_cross_core_sync(PIPE_MTE3, ffts(11));
    asc_sync_block_wait(PIPE_MTE2, 11);
    if (lane && core >= 18 && core <= 24) {
        asc_sync();
        auto peer = u->peers[rank ^ (25 - core)];
        asc_store_dev((__gm__ uint64_t*)(peer + 4608 + slot * 512 + rank * 64), epoch);
        if constexpr (Cap == 7)
            asc_store_dev((__gm__ uint64_t*)(peer + 4608 + ((slot + 1) & 7) * 512 + rank * 64), epoch + 1);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        if (core == 24) { asc_store_dev(counter, epoch + (Cap == 7 ? 2 : 1)); asc_sync_data_barrier(mem_dsb_t::DSB_DDR); }
    }
    const bool doSink = (lane && core >= 25 && core < 28) || (Cap == 7 && !lane && core == 25);
    if (doSink) {
        int pair = lane ? core - 25 : 3;
        read(u->scale, a.sc, 12); read(u->bias, a.bs, 96);
        read(u->weights, a.mhc_scr + pair * 2048, 8192);
        fence<PIPE_MTE2, PIPE_V>();
        resolveMix<32>(u->weights, a.neps, u->scale, u->bias, a.heps, u->pre, u->post, u->comb);
        fence<PIPE_V, PIPE_MTE3>();
        int bytes = ((Args::rows == 5 && pair == 2) || (Args::rows == 7 && pair == 3)) ? 16 : 32;
        write(a.npre + pair * 8, u->pre, bytes);
        write(a.npost + pair * 8, u->post, bytes);
        write(a.ncomb + pair * 32, u->comb, bytes * 4);
    }
    // Gate reads this same BF16 stripe directly from UB.
    B stripe = (B)69760;
    if (worker < Args::rows * 5) {
        read((F)62592, a.mhc_scr + RmsOff, 1024);
        read((F)63616, a.mhc_scr + HidOff + worker * 1024, 4096);
        read((B)67712, a.gamma + worker % 5 * 1024, 2048);
        fence<PIPE_MTE2, PIPE_V>();
        normalize((F)62592, (F)63616, (B)67712, stripe, a.neps, worker / 5);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.ybf + worker * 1024, stripe, 2048);
    }
    qkv::publish<PIPE_MTE3, 0>();
    if (worker < Args::rows * 5) {
        auto data = (__ubuf__ uint8_t*)75936;
        output::quantize<1024, Args::draft>(stripe, data, data + 1024);
        fence<PIPE_V, PIPE_MTE3>();
        write(a.yfp8 + worker * 1024, data, 1024);
        write(a.ysf + worker * 32, data + 1024, 32);
    }
    qkv::publish<PIPE_MTE3, 2>();
    asc_set_ctrl(ctrl);
}
} // namespace dsv41::aot::track_f::hc
