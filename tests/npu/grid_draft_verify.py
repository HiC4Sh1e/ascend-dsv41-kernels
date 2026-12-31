# SPDX-License-Identifier: Apache-2.0
"""TP8 synthetic Markov -> counted Verify smoke. Launch with torchrun --nproc-per-node=8."""

import statistics
import time

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.spec_decode import markov
from dsv41_kernels.spec_decode.verify import run_tp8_verify_and_sample


def check(ctx, control, steps):
    device = npu.current_stream().device
    c, v, r = markov.C, markov.V, markov.R
    rows = steps + 1
    winners = [(i + 1) * c - 1 for i in range(rows)]
    local = torch.full((rows, c), -64, device=device, dtype=torch.bfloat16)
    if ctx.rank < rows:
        local[ctx.rank, -1] = 64
    w1 = local.new_zeros((v, r))
    w2 = markov.pack_markov_weight(w1, ctx.rank)
    cache = local.new_full((1, steps, v), float("nan"))
    tokens = torch.empty(steps, device=device, dtype=torch.int64)
    seeds = torch.tensor([42], device=device)
    positions = torch.arange(100, 100 + rows, device=device)
    idx = torch.zeros(1, dtype=torch.int64, device=device)
    prev = torch.tensor([9], dtype=torch.int32, device=device)
    temp = torch.ones(1, device=device)
    order = torch.arange(rows, device=device)
    offsets = order.int()
    prefill = idx.int()
    lens = torch.tensor([100 + rows], dtype=torch.int32, device=device)
    cu = torch.tensor([0, rows], dtype=torch.int32, device=device)
    for tagged in (False, True):
        npu.synchronize()
        dist.barrier(group=control)
        start = time.perf_counter()

        def draft():
            return markov.run_tp8_dspark_markov_chain(
                local[:-1],
                w1,
                w2,
                prefill,
                positions[1:],
                prev,
                tokens,
                ctx,
                draft_logits=cache,
                temperature=temp,
                seeds=seeds,
                sharded=True,
            )

        embeds = draft()
        ids = torch.cat((prev, tokens.int()))

        def verify(ids=ids, tagged=tagged):
            return run_tp8_verify_and_sample(
                local,
                idx,
                ids,
                positions,
                order,
                offsets,
                prefill,
                lens,
                ubmem_ctx=ctx,
                cache=cache,
                seeds=seeds,
                table=tokens.view(1, steps),
                cu=cu,
                tagged=tagged,
            )

        result = verify()
        npu.synchronize()
        elapsed = time.perf_counter() - start
        counts = [t.item() for t in (result.num_sampled, result.num_rejected, result.num_drafted, result.num_verified)]
        observed = result.sampled_token_ids.flatten().tolist()
        failed = (
            tokens.tolist() != winners[:-1]
            or observed != winners
            or counts != [rows, 0, steps, steps]
            or embeds.count_nonzero().item() != 0
        )
        errors = torch.tensor([int(failed)])
        dist.all_reduce(errors, group=control)
        if errors.item():
            raise AssertionError((ctx.rank, tokens.tolist(), observed, counts, errors.item()))
        if not ctx.rank:
            print("pass", steps, tagged, counts, "single_eager_step_ms", elapsed * 1000, flush=True)
        # Exercise every rejection position, including the final draft row.
        for j in range(steps):
            if ctx.rank == j:
                local[j, -1] = -64
                local[j, -2] = 64
            rejected = verify()
            got = rejected.sampled_token_ids.flatten()[: j + 1].tolist()
            mismatch = (
                got != winners[:j] + [winners[j] - 1]
                or rejected.num_sampled.item() != j + 1
                or rejected.num_rejected.item() != steps - j
            )
            errors = torch.tensor([int(mismatch)])
            dist.all_reduce(errors, group=control)
            if errors.item():
                raise AssertionError((steps, tagged, j, got, rejected.num_rejected.item()))
            if ctx.rank == j:
                local[j, -1] = 64
                local[j, -2] = -64
        if not ctx.rank:
            print("forced_rejections", steps, tagged, "pass", flush=True)
        for fn in (draft, verify):
            samples = []
            for _ in range(3):
                npu.synchronize()
                dist.barrier(group=control)
                start = time.perf_counter()
                for _ in range(20):
                    fn()
                npu.synchronize()
                samples.append((time.perf_counter() - start) * 50000)
            times = [None] * 8
            dist.all_gather_object(times, round(statistics.median(samples), 2), group=control)
            if not ctx.rank:
                print(fn.__name__, steps, tagged, "eager_us", times, flush=True)


def compare_markov(ctx, control):
    """Match the last two steps by restarting the five-step chain with its real predecessor."""
    device = npu.current_stream().device
    c, v, r = markov.C, markov.V, markov.R
    rng = torch.Generator().manual_seed(31)
    w1 = torch.randn((v, r), generator=rng, dtype=torch.bfloat16).mul_(0.0625).to(device)
    w2 = markov.pack_markov_weight(w1, ctx.rank)
    scores = torch.randn((7, c), generator=rng, dtype=torch.bfloat16).to(device)
    for i in range(7):
        if i == ctx.rank:
            scores[i, -1] = 64
    noise = torch.randn((7, c), generator=rng).to(device)
    positions = torch.arange(90, 97, device=device)
    zero = torch.zeros(1, dtype=torch.int32, device=device)
    temp = torch.ones(1, device=device)
    seeds = torch.tensor([42], device=device)

    def run(start, stop, prev):
        count = stop - start
        meta = torch.tensor([prev, 0, 1065353216, 0, 0, 0, 0, 0], device=device, dtype=torch.int32)
        tokens = seeds.new_empty(count)
        cache = scores.new_full((1, count, v), float("nan"))
        embeds = markov.run_tp8_dspark_markov_chain(
            scores[start:stop],
            w1,
            w2,
            zero,
            positions[start:stop],
            meta[:1],
            tokens,
            ctx,
            draft_logits=cache,
            temperature=temp,
            seeds=seeds,
            sharded=True,
            prepared=(meta, noise[start:stop]),
        )
        live = cache[0, :, ctx.rank * c : (ctx.rank + 1) * c]
        return tokens.cpu(), embeds[0].cpu(), live.cpu()

    first = run(0, 5, 9)
    tail = run(2, 7, first[0][1].item())
    wide = run(0, 7, 9)
    diffs = torch.tensor(
        [
            int((torch.cat((a, b[-2:])).view(torch.uint8) != y.contiguous().view(torch.uint8)).sum())
            for a, b, y in zip(first, tail, wide, strict=True)
        ]
    )
    dist.all_reduce(diffs, group=control)
    if not ctx.rank:
        print("markov_7_ids_embeddings_cache byte_diffs", diffs.tolist(), flush=True)
    assert not diffs.any() and wide[0].tolist() == [(i + 1) * c - 1 for i in range(7)]


if __name__ == "__main__":
    npu.set_device(dist.get_node_local_rank())
    npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        group = dist.new_group(backend="gloo")
        win = UbMemWindowContext.create(dist.group.WORLD, group, dist.get_rank())
        assert win is not None
        try:
            compare_markov(win, group)
            for steps in (5, 7):
                check(win, group, steps)
        finally:
            win.close()
    finally:
        dist.destroy_process_group()
