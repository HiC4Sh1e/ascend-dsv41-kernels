// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../launch.hpp"

namespace dsv41::vector::engram {
constexpr int GateThreads = 512, Warp = 32, Warps = GateThreads / Warp;
static_assert(Warps <= Warp);

struct Moments {
    float hidden2, key2, dot;

    __simt_callee__ __forceinline__ void add(Moments v) {
        hidden2 += v.hidden2;
        key2 += v.key2;
        dot += v.dot;
    }

#ifndef DSV41_HOST_TEST
    __simt_callee__ __forceinline__ void reduceWarp() {
        for (int delta = Warp / 2; delta; delta >>= 1) {
            add({asc_shfl_down(hidden2, delta, Warp), asc_shfl_down(key2, delta, Warp),
                 asc_shfl_down(dot, delta, Warp)});
        }
    }
#endif
};

struct Gate {
    Address hidden, kv, q, k, mask, output, x, post, comb;
    int64_t ht, hh, kt, qh, qd, kh, kd, mt;
    int32_t dim, branches;
    float eps, scale;

    __simt_callee__ __forceinline__ float residual(int t, int b, int col) const {
        auto row = lanes<BFloat>(hidden) + t * ht + col;
        if (!x) return widen(row[b * hh]);
        auto coeff = lanes<float>(comb) + t * 16 + b;
        float h = widen(row[0]) * coeff[0];
        // HC post uses source order 0,3,1,2 and a BF16 round trip.
        for (int i = 0; i < 3; ++i) {
            int src = (i + 2) % 3 + 1;
            h = __builtin_fmaf(widen(row[src * hh]), coeff[src * 4], h);
        }
        h = __builtin_fmaf(widen(lanes<BFloat>(x)[t * dim + col]), lanes<float>(post)[t * 4 + b], h);
        return widen(bf16(h));
    }

    __simt_callee__ __forceinline__ Moments accumulate(int t, int b, int tid) const {
        auto key = lanes<BFloat>(kv) + t * kt + b * dim;
        Moments partial{};
        for (int col = tid; col < dim; col += GateThreads) {
            float h = residual(t, b, col), v = widen(key[col]);
            float qw = widen(lanes<BFloat>(q)[b * qh + col * qd]);
            float kw = widen(lanes<BFloat>(k)[b * kh + col * kd]);
            partial.add({h * h, v * v, (h * (qw * kw)) * v});
        }
        return partial;
    }

    __simt_callee__ __forceinline__ float weight(Moments m) const {
        float rstd = 1.f / __builtin_sqrtf(m.hidden2 / dim + eps);
        rstd /= __builtin_sqrtf(m.key2 / dim + eps);
        float dot = m.dot * rstd * scale;
        float mag = __builtin_fabsf(dot);
        mag = __builtin_sqrtf(mag < 1.e-6f ? 1.e-6f : mag);
        float exponent = (__builtin_bit_cast(uint32_t, dot) >> 31) ? mag : -mag;
#ifdef DSV41_HOST_TEST
        return 1.f / (1.f + __builtin_expf(exponent));
#else
        return 1.f / (1.f + expf(exponent));
#endif
    }

    __simt_callee__ __forceinline__ void store(int block, int tid, bool active, float gate) const {
        int t = block / branches, b = block % branches;
        auto value = lanes<BFloat>(kv) + t * kt + branches * dim;
        for (int col = tid; col < dim; col += GateThreads) {
            float h = residual(t, b, col);
            // Bisheng contracts the SIMT epilogue even with -ffp-contract=off.
            // Triton emits VMUL followed by VADD, including the FP32 rounding.
            volatile float scaled = gate * widen(value[col]);
            lanes<BFloat>(output)[block * dim + col] = bf16(active ? h + scaled : h);
        }
    }

    __aicore__ __forceinline__ void run(int block) const;
};

#ifndef DSV41_HOST_TEST
// Triton lowers the 5120-wide reduction to 80 consecutive VCADD instructions
// per moment. Parallelize the products, preserving that FP32 accumulation order.
constexpr int GateDim = 5120;
__simt_vf__ __launch_bounds__(GateThreads) inline void productsVF(Gate op, int block, int base, __ubuf__ float* buf) {
    int t = block / op.branches, b = block % op.branches;
    int col = base + threadIdx.x;
    float h = op.residual(t, b, col);
    float v = widen(lanes<BFloat>(op.kv)[t * op.kt + b * GateDim + col]);
    float q = widen(lanes<BFloat>(op.q)[b * op.qh + col * op.qd]);
    float k = widen(lanes<BFloat>(op.k)[b * op.kh + col * op.kd]);
    buf[threadIdx.x] = h * h;
    buf[GateThreads + threadIdx.x] = v * v;
    buf[2 * GateThreads + threadIdx.x] = (h * (q * k)) * v;
}

__simd_callee__ inline vector_float denominator(vector_float a, vector_float b, vector_float c,
                                               float eps, float scale, vector_bool all) {
    vector_float one, dim;
    vector_uint32_t sign, neg;
    asc_duplicate_scalar(one, 1.f);
    asc_duplicate_scalar(dim, float(GateDim));
    asc_div(a, a, dim, all);
    asc_div(b, b, dim, all);
    asc_add_scalar(a, a, eps, all);
    asc_add_scalar(b, b, eps, all);
    asc_sqrt(a, a, all);
    asc_sqrt(b, b, all);
    asc_div(a, one, a, all);
    asc_div(a, a, b, all);
    asc_mul(c, c, a, all);
    asc_mul_scalar(c, c, scale, all);
    asc_duplicate_scalar(neg, 0x80000000U);
    asc_and(sign, (vector_uint32_t)c, neg, all);
    asc_abs(c, c, all);
    asc_max_scalar(c, c, 1.e-6f, all);
    asc_sqrt(c, c, all);
    c = (vector_float)asc_or((vector_uint32_t)c, sign, all);
    asc_mul_scalar(c, c, -1.f, all);
    asc_exp(c, c, all);
    asc_add_scalar(a, c, 1.f, all);
    return a;
}

__simd_callee__ inline vector_float readBF(__ubuf__ BFloat* ptr, vector_bool m) {
    vector_bfloat16_t data;
    vector_float v;
    asc_loadalign_unpack(data, ptr);
    asc_bfloat162float(v, data, m, ASC_POSITION_EVEN);
    return v;
}

__simd_callee__ inline void writeBF(__ubuf__ BFloat* ptr, vector_float v, vector_bool m) {
    vector_bfloat16_t y;
    asc_float2bfloat16_rn(y, v, m, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)ptr, *(vector_uint32_t*)&y, m);
}

__simd_vf__ inline void postVF(__ubuf__ BFloat* h, float p0, float p3, float p1, float p2, float px) {
    auto m = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < GateDim / 64; ++i) {
        auto row = h + i * 64;
        vector_float v = asc_mul_scalar(readBF(row, m), p0, m);
        asc_mula(v, readBF(row + 3 * GateDim, m), asc_duplicate_scalar(p3, m), m);
        asc_mula(v, readBF(row + GateDim, m), asc_duplicate_scalar(p1, m), m);
        asc_mula(v, readBF(row + 2 * GateDim, m), asc_duplicate_scalar(p2, m), m);
        asc_mula(v, readBF(row + 4 * GateDim, m), asc_duplicate_scalar(px, m), m);
        writeBF(row, v, m);
    }
}

__simd_vf__ inline void denseVF(__ubuf__ BFloat* h, __ubuf__ float* out, float eps, float scale) {
    auto m = asc_create_mask_b32(PAT_ALL);
    vector_float a, b, c, v;
    asc_duplicate_scalar(a, 0.f);
    asc_duplicate_scalar(b, 0.f);
    asc_duplicate_scalar(c, 0.f);
    for (uint16_t i = 0; i < GateDim / 64; ++i) {
        auto row = h + i * 64;
        auto u = readBF(row, m);
        auto key = readBF(row + 5 * GateDim, m);
        auto q = readBF(row + 6 * GateDim, m);
        auto k = readBF(row + 7 * GateDim, m);
        asc_reduce_sum(v, asc_mul(u, u, m), m);
        asc_add(a, a, v, m);
        asc_reduce_sum(v, asc_mul(key, key, m), m);
        asc_add(b, b, v, m);
        asc_mul(v, q, k, m);
        asc_mul(v, u, v, m);
        asc_mul(v, v, key, m);
        asc_reduce_sum(v, v, m);
        asc_add(c, c, v, m);
    }
    asc_storealign_1st(out, denominator(a, b, c, eps, scale, m));
}

__simd_vf__ inline void residualVF(__ubuf__ BFloat* h, float weight) {
    auto m = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < GateDim / 64; ++i) {
        auto row = h + i * 64;
        auto scaled = asc_mul_scalar(readBF(row + 8 * GateDim, m), weight, m);
        writeBF(row, asc_add(readBF(row, m), scaled, m), m);
    }
}

__aicore__ inline void denseGate(Gate op, int block) {
    int t = block / op.branches, b = block % op.branches;
    auto h = reinterpret_cast<__ubuf__ BFloat*>(0);
    auto denom = reinterpret_cast<__ubuf__ float*>(h + 9 * GateDim);
    constexpr int Bytes = GateDim * 2;
    auto hidden = gm<BFloat>(op.hidden) + t * op.ht;
    auto kv = gm<BFloat>(op.kv) + t * op.kt;
    bool active = gm<uint8_t>(op.mask)[t * op.mt] != 0;
    copy_gm_to_ubuf_align_v2(h, op.x ? hidden : hidden + b * op.hh, 0, op.x ? 4 : 1,
                             Bytes, 0, 0, false, 0, op.hh * 2, Bytes);
    if (op.x) copy_gm_to_ubuf_align_v2(h + 4 * GateDim, gm<BFloat>(op.x) + t * GateDim,
                                       0, 1, Bytes, 0, 0, false, 0, 0, 0);
    if (active) {
        copy_gm_to_ubuf_align_v2(h + 5 * GateDim, kv + b * GateDim, 0, 1, Bytes, 0, 0, false, 0, 0, 0);
        copy_gm_to_ubuf_align_v2(h + 6 * GateDim, gm<BFloat>(op.q) + b * op.qh, 0, 1, Bytes, 0, 0, false, 0, 0, 0);
        copy_gm_to_ubuf_align_v2(h + 7 * GateDim, gm<BFloat>(op.k) + b * op.kh, 0, 1, Bytes, 0, 0, false, 0, 0, 0);
        copy_gm_to_ubuf_align_v2(h + 8 * GateDim, kv + op.branches * GateDim, 0, 1, Bytes, 0, 0, false, 0, 0, 0);
    }
    pipe_barrier(PIPE_ALL);
    if (op.x) {
        auto coeff = gm<float>(op.comb) + t * 16 + b;
        postVF(h, coeff[0], coeff[12], coeff[4], coeff[8], gm<float>(op.post)[t * 4 + b]);
    }
    if (active) {
        denseVF(h, denom, op.eps, op.scale);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        residualVF(h, 1.f / denom[0]);
    }
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2((__gm__ void*)(gm<BFloat>(op.output) + block * GateDim),
                             (__ubuf__ void*)h, 0, 1, Bytes, 0, 0, 0);
    pipe_barrier(PIPE_ALL);
}

__simd_vf__ inline void momentsVF(__ubuf__ float* buf, int base, float eps, float scale) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float a, b, c, v;
    auto out = buf + 3 * GateThreads;
    if (!base) {
        asc_duplicate_scalar(a, 0.f);
        asc_duplicate_scalar(b, 0.f);
        asc_duplicate_scalar(c, 0.f);
    } else {
        asc_loadalign_brc(a, out);
        asc_loadalign_brc(b, out + 8);
        asc_loadalign_brc(c, out + 16);
    }
    for (uint16_t i = 0; i < GateThreads / 64; ++i) {
        asc_loadalign(v, buf + i * 64);
        asc_reduce_sum(v, v, all);
        asc_add(a, a, v, all);
        asc_loadalign(v, buf + GateThreads + i * 64);
        asc_reduce_sum(v, v, all);
        asc_add(b, b, v, all);
        asc_loadalign(v, buf + 2 * GateThreads + i * 64);
        asc_reduce_sum(v, v, all);
        asc_add(c, c, v, all);
    }
    if (base == GateDim - GateThreads) a = denominator(a, b, c, eps, scale, all);
    asc_storealign_1st(out, a);
    asc_storealign_1st(out + 8, b);
    asc_storealign_1st(out + 16, c);
}

__simt_vf__ __launch_bounds__(GateThreads) inline void gateVF(Gate op, int block, __ubuf__ float* scratch) {
    int tid = threadIdx.x, lane = tid % Warp, warp = tid / Warp;
    int t = block / op.branches;
    bool active = lanes<uint8_t>(op.mask)[t * op.mt] != 0;
    float gate = 0;
    if (active && op.dim == GateDim) {
        gate = 1.f / scratch[0];
    } else if (active) {
        Moments m = op.accumulate(t, block % op.branches, tid);
        m.reduceWarp();
        if (!lane) {
            scratch[warp] = m.hidden2;
            scratch[Warps + warp] = m.key2;
            scratch[2 * Warps + warp] = m.dot;
        }
        asc_syncthreads();
        // Each warp reduces the same 16 partials, avoiding a second UB barrier.
        Moments total{};
        if (lane < Warps)
            total = {scratch[lane], scratch[Warps + lane], scratch[2 * Warps + lane]};
        total.reduceWarp();
        if (!lane) gate = op.weight(total);
        gate = asc_shfl(gate, 0, Warp);
    }
    op.store(block, tid, active, gate);
}
#endif

__aicore__ __forceinline__ void Gate::run(int block) const {
#ifdef DSV41_HOST_TEST
    int t = block / branches;
    bool active = gm<uint8_t>(mask)[t * mt] != 0;
    Moments sums[Warps]{};
    auto reduce = [](Moments* values, int n) {
        for (int step = n / 2; step; step /= 2)
            for (int i = 0; i < step; ++i) values[i].add(values[i + step]);
    };
    if (active) {
        for (int w = 0; w < Warps; ++w) {
            Moments partial[Warp];
            for (int i = 0; i < Warp; ++i) partial[i] = accumulate(t, block % branches, w * Warp + i);
            reduce(partial, Warp);
            sums[w] = partial[0];
        }
        reduce(sums, Warps);
    }
    float gate = active ? weight(sums[0]) : 0.f;
    for (int tid = 0; tid < GateThreads; ++tid) store(block, tid, active, gate);
#else
    if (dim == GateDim && qd == 1 && kd == 1) {
        denseGate(*this, block);
        return;
    }
    auto buf = reinterpret_cast<__ubuf__ float*>(0);
    if (dim == GateDim) {
        for (int base = 0; base < GateDim; base += GateThreads) {
            asc_vf_call<productsVF>(dim3(GateThreads), *this, block, base, buf);
            pipe_barrier(PIPE_ALL);
            momentsVF(buf, base, eps, scale);
            pipe_barrier(PIPE_ALL);
        }
        buf += 3 * GateThreads;
    }
    asc_vf_call<gateVF>(dim3(GateThreads), *this, block, buf);
#endif
}
} // namespace dsv41::vector::engram
