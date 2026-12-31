# SPDX-License-Identifier: Apache-2.0
"""TP8 compare new shapes against two overlapping calls to the original entries."""

import statistics
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.engram import layer_aot as eng
from dsv41_kernels.moe import TP8FP4MoERunner
from dsv41_kernels.moe.fp4_moe import KP, N_UP, H
from dsv41_kernels.moe.mxfp8_linear import run_mxfp8_odd_k_linear
from dsv41_kernels.spec_decode.draft_context import pack_draft_fc, run_draft_context_fused
from dsv41_kernels.spec_decode.dspark_glue import collapse_with_aux, post_collapse_hc
from dsv41_kernels.spec_decode.lmhead_mix import run_tp8_mix_lmhead

bf, f, u, mx = torch.bfloat16, torch.float32, torch.uint8, torch.float8_e4m3fn


def cases(ctx, ctrl):
    device = npu.current_stream().device
    torch.manual_seed(123 + ctx.rank)

    def rand(*shape, dtype=bf):
        return torch.randn(shape, dtype=dtype).to(device)

    def raw(*shape):
        return torch.randint(0, 64, shape, dtype=u, device=device)

    def scale(*shape):
        return torch.full(shape, 123, dtype=u, device=device)

    def compare(name, n, fn):
        if not ctx.rank:
            print("start", name, flush=True)

        def read(a, b):
            if not ctx.rank:
                print("read", name, a, b, flush=True)
            return [v.cpu().contiguous().view(u).reshape(b - a, -1) for v in fn(slice(a, b))]

        r0, r1 = read(0, n - 2), read(2, n)
        ref = [torch.cat((a, b[-2:])) for a, b in zip(r0, r1)]
        got = read(0, n)
        diff = torch.tensor([int((a != b).sum()) for a, b in zip(ref, got)])
        dist.all_reduce(diff, group=ctrl)
        samples = []
        for _ in range(3):
            npu.synchronize()
            dist.barrier(group=ctrl)
            start = time.perf_counter()
            for _ in range(20):
                fn(slice(0, n))
            npu.synchronize()
            samples.append((time.perf_counter() - start) * 50000)
        times = [None] * 8
        dist.all_gather_object(times, round(statistics.median(samples), 2), group=ctrl)
        if not ctx.rank:
            print(name, "byte_diffs", diff.tolist(), "eager_us", times, flush=True)
        failures.append(int(diff.sum()))

    failures = []
    x, res, post = rand(8, H), rand(8, 4, H), rand(8, 4, dtype=f)
    comb, pre, gamma = rand(8, 4, 4, dtype=f), rand(8, 4, dtype=f), rand(H)
    table = rand(8, 6144)
    w = raw(3200, 6144).view(mx)
    wp, ws = eng.pack_wkv(w), scale(3200, 192)
    compare("engram_post", 8, lambda s: eng.post_quantize(x[s], res[s], post[s], comb[s], table[s]))
    compare("engram_quant", 8, lambda s: eng.quantize_rows(table[s]))
    q, sf = eng.quantize_rows(table)
    for packed in (False, True):
        compare(
            f"engram_wkv_{packed}",
            8,
            lambda s, packed=packed: [eng.project_wkv(q[s], sf[s], wp if packed else w, ws, packed=packed)],
        )
    lm = rand(16384 * H)
    aux = [rand(8, 4, H) for _ in range(3)]
    for n in (7, 8):

        def mix(s, n=n):
            y, p, a = run_tp8_mix_lmhead(
                x[s],
                res[s],
                post[s],
                comb[s],
                pre[s],
                gamma,
                1e-6,
                lm,
                greedy=n == 8,
                aux_inputs=tuple(z[s] for z in aux) if n == 8 else None,
            )
            return [y] if p is None else [y, p, *a]

        compare(f"lmhead_{n}", n, mix)
        compare(
            f"draft_post_{n}", n, lambda s: [post_collapse_hc(x[s], res[s], post[s], comb[s], pre[s], vector_cores=64)]
        )

    def tail(s):
        output, means = collapse_with_aux(
            x[s], res[s], post[s], comb[s], pre[s], tuple(z[s] for z in aux), vector_cores=64
        )
        return [output, *means]

    compare("draft_m9_tail", 8, tail)
    wide = rand(8, 15360)
    cw, cs = raw(1536, H).view(mx), scale(1536, 80, 2)
    opts = dict(fc_packed=pack_draft_fc(raw(640, 15360).view(mx)), fc_scales=scale(640, 240, 2), ubmem_ctx=ctx)
    compare("draft_linear", 8, lambda s: run_mxfp8_odd_k_linear(x[s], cw, cs))
    compare("draft_quant", 8, lambda s: run_mxfp8_odd_k_linear(wide[s])[:2])
    for fc in (False, True):

        def context(s, fc=fc):
            norm, kv = torch.empty_like(x[s]), x.new_empty((x[s].shape[0], 1536))
            run_draft_context_fused((wide if fc else x)[s], gamma, cw, cs, norm, kv, **(opts if fc else {}))
            return norm, kv

        compare(f"draft_context_fc_{fc}", 8, context)
    for n, e, k in ((7, 128, 3), (8, 384, 6)):
        runner = TP8FP4MoERunner(draft=n == 7)
        weights = SimpleNamespace(
            w13=raw(e * N_UP * H // 2),
            s13=scale(e * N_UP * H // 32),
            w2=raw(e * H * KP // 2),
            s2=scale(e * H * KP // 32),
        )
        prob = torch.rand((n, k), device=device)
        for unique in (2 * k, 3 * k, n * k):
            ids = torch.arange(n * k, device=device).view(n, k) % unique
            compare(
                f"local_fp4_{n}_unique{unique}",
                n,
                lambda s, runner=runner, ids=ids, prob=prob, weights=weights: [
                    runner.run_local(x[s], ids[s], prob[s], weights)
                ],
            )

    # A different number of routes through an expert changes the number of
    # quantization planes. Use the last two slots of a six-way collision as
    # the two-plane reference for a seven- or eight-way collision.
    target = TP8FP4MoERunner(draft=False)
    ids6 = torch.arange(6, device=device).repeat(6, 1)
    for n, k in ((7, 3), (8, 6)):
        runner = TP8FP4MoERunner(draft=n == 7)
        planes = SimpleNamespace(
            **{key: val[: val.numel() // 3] if n == 7 else val for key, val in vars(weights).items()}
        )
        ids = ids6[0, :k].repeat(n, 1)
        prob = torch.rand((n, k), device=device) * 0.25 + 0.125
        out = runner.run_local(x[:n], ids, prob, planes).cpu()
        expected = []
        for i in range(0, n, 2):
            chosen = [i, min(i + 1, n - 1)]
            inputs = torch.cat((x[:4], x[chosen]))
            scores = prob.new_ones((6, 6))
            scores[4:] = 0
            scores[4:, :k] = prob[chosen]
            expected.append(target.run_local(inputs, ids6, scores, weights)[4:].cpu())
        ref = torch.cat(expected)[:n]
        diff = torch.tensor([int((ref.view(u) != out.view(u)).sum())])
        dist.all_reduce(diff, group=ctrl)
        if not ctx.rank:
            print(f"local_fp4_{n}_all_shared byte_diffs", diff.tolist(), flush=True)
        failures.append(diff.item())
    assert not any(failures), failures


if __name__ == "__main__":
    import faulthandler

    faulthandler.dump_traceback_later(65)
    npu.set_device(dist.get_node_local_rank())
    npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        group = dist.new_group(backend="gloo")
        win = UbMemWindowContext.create(dist.group.WORLD, group, dist.get_rank())
        assert win is not None
        try:
            cases(win, group)
        finally:
            win.close()
    finally:
        dist.destroy_process_group()
