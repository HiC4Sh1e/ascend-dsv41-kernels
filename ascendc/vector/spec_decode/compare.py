"""Run against the unmodified 91ca706 tree imported as baseline."""

import json
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from baseline.spec_decode import draft_embed_hc as old_embed
from baseline.spec_decode import dspark_glue as old
from baseline.spec_decode import step_staging as old_stage

from dsv41_kernels.spec_decode import draft_embed_hc as embed
from dsv41_kernels.spec_decode import dspark_glue as new
from dsv41_kernels.spec_decode import step_staging as stage

torch.manual_seed(910706)
torch.npu.set_device(0)
torch.set_default_device("npu:0")
bf, f32, i64, i32 = torch.bfloat16, torch.float32, torch.int64, torch.int32
results = {}


def measure(fn):
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    fn.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 20


def compare(name, a, b, *, validate=None):
    left, right = a(), b()
    if validate is not None:
        validate(left)
        validate(right)
    if isinstance(left, torch.Tensor):
        left, right = (left,), (right,)
    metrics = []
    for x, y in zip(left, right, strict=True):
        if x is None:
            assert y is None
            continue
        x, y = x.cpu().contiguous(), y.cpu().contiguous()
        assert x.shape == y.shape and x.dtype == y.dtype
        err = (x.double() - y.double()).abs()
        xf, yf = x.double().flatten(), y.double().flatten()
        cosine = float(torch.nn.functional.cosine_similarity(xf, yf, dim=0)) if err.any() else 1.0
        metrics.append([int((x.view(torch.uint8) != y.view(torch.uint8)).sum()), float(err.max()), cosine])
    pairs = []
    for _ in range(5):
        a()
        b()
    torch.npu.synchronize()

    def capture(fn):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            for _ in range(20):
                fn()
        return graph

    a, b = capture(a), capture(b)
    # First replay includes graph instantiation on this runtime.
    for _ in range(4):
        a.replay()
        b.replay()
    torch.npu.synchronize()
    for _ in range(64 if name == "target" else 16):
        pairs.append([measure(a), measure(b)])
        second, first = measure(b), measure(a)
        pairs.append([first, second])
    delta = statistics.median(y - x for x, y in pairs)
    results[name] = dict(mismatch_bytes_max_abs_cosine=metrics, triton_aot_us=pairs, delta_us=delta)
    Path("target.json" if sys.argv[1:] == ["--target"] else "results.json").write_text(json.dumps(results, indent=2))
    print(name, metrics, delta, flush=True)


def glue():
    ids = torch.tensor([-1, 0, 1, 129279, 129280])
    x = torch.randn(5, 5120, dtype=bf)
    table = torch.zeros(129280, 5120, dtype=bf)
    table[:2] = x[:2]
    table[-1] = x[-1]
    compare(
        "embedding",
        lambda: old_embed.run_draft_embedding_hc5(ids, table, image_base=1, image_count=2),
        lambda: embed.run_draft_embedding_hc5(ids, table, image_base=1, image_count=2),
    )
    compare("init", lambda: old.init_hc(x, ids, 1, 2), lambda: new.init_hc(x, ids, 1, 2))
    residual = torch.randn(6, 4, 5120, dtype=bf)
    weights = torch.randn(6, 4)
    compare("collapse", lambda: old.collapse_hc(residual, weights), lambda: new.collapse_hc(residual, weights))
    compare("mean", lambda: old.aux_mean(residual), lambda: new.aux_mean(residual))
    data = (torch.randn(6, 5120, dtype=bf), residual, torch.randn(6, 4), torch.randn(6, 4, 4), weights)
    compare(
        "post",
        lambda: old.post_collapse_hc(*data, vector_cores=56),
        lambda: new.post_collapse_hc(*data, vector_cores=56),
    )
    mask = torch.empty(127, dtype=torch.bool)

    def pad(mod, out):
        mod.write_padding(out, 5)
        return out

    other = mask.clone()
    compare("padding", lambda: pad(old, mask), lambda: pad(new, other))
    count = (ids.view(1, 5), torch.tensor([-1], dtype=i32), torch.tensor([1, 4]))
    compare("counts", lambda: old.draft_counts(*count), lambda: new.draft_counts(*count))
    angles = torch.randn(8, 32).repeat_interleave(2, dim=1)
    rope = (torch.tensor([-9, -8, -1, 0, 7, 8]), angles.cos(), angles.sin())
    keys = [torch.randn(6, 512, dtype=bf) for _ in range(3)]
    copy = [k.clone() for k in keys]

    def rotate(mod, k):
        mod.run_dspark_glue(*rope, *k)
        return k

    compare("rope", lambda: rotate(old, keys), lambda: rotate(new, copy))
    target_staging()


def target_staging():
    ids = torch.tensor([-1, 0, 1, 129279, 129280])
    args = (
        torch.tensor([0]),
        torch.tensor([4], dtype=i32),
        torch.tensor([[7]]),
        ids.view(1, 5),
        torch.tensor([5], dtype=i32),
    )
    buf = [torch.zeros(6, dtype=t) for t in (i64, i32, i32, torch.bool)]
    dup = [t.clone() for t in buf]

    def target(mod, outputs):
        return (mod.run_opt41_target_staging(*args, *outputs), *outputs)

    compare("target", lambda: target(old_stage, buf), lambda: target(stage, dup))


def sample():
    from baseline.spec_decode import rejection_sampler as ref

    from dsv41_kernels._internal.sampling import index, launch
    from dsv41_kernels.spec_decode import rejection_sampler as impl

    x = torch.randn(6, 16160, dtype=bf)
    x[1].fill_(1.0)
    compare("winners", lambda: ref.local_winners(x), lambda: impl.local_winners(x))
    pairs = torch.zeros(8, 6, 8, 2)
    pairs[:, :, :, 1] = torch.arange(6).view(1, 6, 1)
    ids = torch.tensor([1, 0, 1, 2, 3, 4], dtype=i32)
    mapping = torch.tensor([0])
    args = (
        ids,
        torch.arange(6),
        torch.arange(6),
        torch.arange(6, dtype=i32),
        mapping,
        torch.tensor([0], dtype=i32),
        torch.tensor([6], dtype=i32),
    )
    typed = (*args[:4], index(mapping), *args[5:])

    def zero(*shape, dtype=i32):
        return torch.zeros(shape, dtype=dtype)

    def buffers():
        return zero(6, dtype=i64), zero(1), zero(1)

    a, b = buffers(), buffers()

    def raw(fn, out):
        fn()
        return out

    compare(
        "greedy",
        lambda: raw(lambda: ref._r22_finish_greedy[(1,)](pairs, *args, *a, num_warps=1), a),
        lambda: raw(lambda: launch("finish_greedy", 1, pairs, *typed, *b), b),
    )
    peers = pairs.permute(1, 0, 2, 3).contiguous()
    table, cu = torch.tensor([[0, -1, 2, 3, 4]]), torch.tensor([0, 5], dtype=i32)

    def work():
        return zero(32), zero(1, dtype=i64), zero(1, dtype=i64)

    u, v = work(), work()
    compare(
        "rows",
        lambda: raw(lambda: ref._opt65_rows[(8,)](peers, *args, u[0], table, cu, *u[1:], num_warps=1), u),
        lambda: raw(lambda: launch("greedy_rows", 8, peers, *typed, v[0], index(table), index(cu), *v[1:]), v),
    )
    compare(
        "finish",
        lambda: raw(lambda: ref._opt65_finish[(1,)](u[0], *a, num_warps=1), a),
        lambda: raw(lambda: launch("greedy_finish", 1, v[0], *b), b),
    )
    n = 8
    stats = torch.randn(n * 6, 5)
    sums = torch.rand_like(stats) + 1
    logits = torch.randn(n * 6, 20)
    tokens = torch.arange(n * 6) % 6
    tokens[10] = -1
    inp = (
        logits,
        torch.arange(5).repeat(n * 6, 1),
        stats,
        sums,
        tokens,
        torch.arange(n + 1, dtype=i32) * 6,
        torch.arange(n * 6) + 13,
        torch.arange(n, dtype=i32),
        torch.arange(n, dtype=f32).clamp(max=1),
        torch.arange(n) * 12345678901 - 31,
    )
    dense = dict(draft_logits=torch.randn(n, 5, 20, dtype=bf), draft_max=stats, draft_sumexp=sums)
    block = dict(cumulative_log_p=-torch.rand(n * 6))
    entropy = dict(posterior_threshold=0.6, entropy_partials=sums)
    modes = {
        "ratio": {},
        "synthetic": dict(synthetic_rates=torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])),
        "dense": dense,
        "entropy": dense | entropy,
        "block": block,
        "residual": block | dense | entropy | dict(residual_mass=sums),
    }

    def defined_prefix(outputs):
        sampled, count, _, _ = outputs
        for row, length in enumerate(count.tolist()):
            # Request zero is greedy and also publishes its first mismatch.
            sampled[row, length + (row == 0 and length < 5) :] = 0

    for key, opts in modes.items():
        compare(
            key,
            lambda opts=opts: ref.run_rejection_prefix(*inp, steps=5, **opts),
            lambda opts=opts: impl.run_rejection_prefix(*inp, steps=5, **opts),
            validate=defined_prefix,
        )


def full_vocab():
    """Six actual 129280-way target rows, reduced over 63 full tiles and one tail."""
    from baseline.spec_decode import rejection_sampler as ref

    from dsv41_kernels.spec_decode import rejection_sampler as impl

    values = torch.randn(6, 129280, device="cpu", dtype=bf)
    # Round up 129280 to the next 2048-element tile.
    tiles = torch.nn.functional.pad(values.float(), (0, 64 * 2048 - 129280), value=-torch.inf).view(6, 64, 2048)
    peaks, ids = tiles.max(dim=2)
    sums = (tiles - peaks.unsqueeze(2)).exp().sum(dim=2)
    ids += torch.arange(64, device="cpu") * 2048
    args = (
        values.npu(),
        ids.npu(),
        peaks.npu(),
        sums.npu(),
        torch.tensor([0, 1, 129279, 3, 4, 5]),
        torch.tensor([0, 6], dtype=i32),
        torch.arange(6),
        torch.tensor([0], dtype=i32),
        torch.ones(1),
        torch.tensor([-9223372036854775807]),
    )

    def defined(outputs):
        outputs[0][0, int(outputs[1].item()) :] = 0

    compare(
        "full_ratio",
        lambda: ref.run_rejection_prefix(*args, steps=5),
        lambda: impl.run_rejection_prefix(*args, steps=5),
        validate=defined,
    )


def boundaries():
    """Reference-only edge cases, separate from the paired latency population."""
    from baseline.spec_decode import rejection_sampler as ref

    from dsv41_kernels.spec_decode import rejection_sampler as impl

    seeds = torch.tensor([-(1 << 63), -1, 0, (1 << 63) - 1])
    cases = {}
    for steps, blocks in ((5, 1), (5, 33), (10, 7)):
        cu = torch.tensor([0, 1, 3, 4 + steps, 5 + 2 * steps], dtype=i32)
        n = 5 + 2 * steps
        logits = torch.zeros(n, 16)
        stats = torch.zeros(n, blocks)
        sums = torch.ones_like(stats)
        tokens = torch.arange(n, dtype=i32) % 8
        tokens[5] = -1
        inp = (
            logits,
            torch.zeros(n, blocks, dtype=i64),
            stats,
            sums,
            tokens,
            cu,
            torch.arange(n) + (1 << 31) - 2,
            torch.arange(4),
            torch.tensor([1.0, 0.0, 1.0, 1.0]),
            seeds,
        )
        modes = {
            "ratio": {},
            "synthetic": dict(synthetic_rates=torch.linspace(1.0, 0.0, steps)),
            "block": dict(cumulative_log_p=torch.full((n,), -1000.0), posterior_threshold=1.0, posterior_alpha=0.0),
            "dense": dict(
                draft_logits=torch.zeros(4, steps, 32)[:, :, :16],
                draft_max=stats,
                draft_sumexp=sums,
                posterior_threshold=1.0,
                posterior_alpha=0.0,
            ),
        }
        for mode, options in modes.items():
            outputs = []
            for module in (ref, impl):
                sampled, count, p, q = module.run_rejection_prefix(*inp, steps=steps, **options)
                for row, length in enumerate(count.tolist()):
                    sampled[row, length + (row == 1 and length < 1) :] = 0
                outputs.append([t.cpu() for t in (sampled, count, p, q)])
            key = f"{steps}_{blocks}_{mode}"
            cases[key] = [
                int((a.view(torch.uint8) != b.view(torch.uint8)).sum()) for a, b in zip(*outputs, strict=True)
            ]
            print(key, cases[key], flush=True)
    Path("edges.json").write_text(json.dumps(cases, indent=2))


def prepare():
    from baseline.spec_decode import markov as ref

    from dsv41_kernels._internal.sampling import index, launch, score
    from dsv41_kernels.spec_decode import markov as impl

    req = torch.tensor([0], dtype=i32)
    pos = torch.arange(5) + 3
    prev = torch.tensor([123])
    temp = torch.tensor([1.0])
    seeds = torch.tensor([-123456789012])

    def buf():
        return torch.zeros(8, dtype=i32), torch.zeros(5, 16160)

    a, b = buf(), buf()

    def triton_prepare():
        ref._prepare[(40,)](
            req, pos, prev, temp, seeds, req, *a, 7, 1, 1, False, True, 2048, has_auto_blockify_blacklist_op=True
        )
        return a

    def device_prepare():
        launch(
            "prepare_markov",
            40,
            index(req),
            index(pos),
            index(prev),
            score(temp),
            index(seeds),
            index(None),
            *b,
            7,
            1,
            1,
        )
        return b

    compare("prepare", triton_prepare, device_prepare)
    slots = torch.tensor([0, 2, -1, 4, 5])
    cu = torch.tensor([0, 4], dtype=i32)
    seq = torch.tensor([234], dtype=i32)
    tables = tuple(torch.randn(8, 64, dtype=t) for t in (bf, bf, f32, f32))
    plans = torch.arange(6144, dtype=i32).view(6, 1024)

    def scratch():
        return (
            torch.empty(5, 2, dtype=i32),
            torch.empty(5, dtype=i64),
            torch.empty(5, 1, 256, dtype=i32),
            torch.empty(5, 1, dtype=i32),
            tuple(torch.empty_like(t[:5]) for t in tables),
            torch.empty_like(plans[0]),
        )

    reference, r = scratch(), scratch()

    def swa(mod, out):
        mod.run_swa_plan5(slots, cu, pos, seq, *out[:4], tables, out[4], out[5], plans, page_size=128)
        return *out[:4], *out[4], out[5]

    compare("swa", lambda: swa(ref, reference), lambda: swa(impl, r))

    def fused(mod, out, prepared):
        meta, noise = mod.run_swa_plan5(
            slots,
            cu,
            pos,
            seq,
            *out[:4],
            tables,
            out[4],
            out[5],
            plans,
            page_size=128,
            rank=7,
            cache_rows=1,
            idx_mapping=req,
            sample_positions=pos,
            previous=prev,
            temperature=temp,
            seeds=seeds,
            meta_out=prepared[0],
            noise_out=prepared[1],
        )
        return meta[:3], noise, *out[:4], *out[4], out[5]

    a, b = buf(), buf()
    compare("swa_prep", lambda: fused(ref, reference, a), lambda: fused(impl, r, b))


def verify():
    from baseline.spec_decode import verify as ref

    from dsv41_kernels._internal.sampling import index, launch

    slots = torch.tensor([0], dtype=i32)
    cache = torch.randn(1, 5, 129280, dtype=bf)
    other = cache.clone()
    a, b = [torch.zeros(5, 16160, dtype=bf) for _ in range(2)]

    def restore(old_path, unpack):
        dest = cache if old_path else other
        data = a if old_path else b
        if unpack:
            data = dense
        if old_path:
            ref._restore_rows[(316 if unpack else 40,)](dest, slots, data, 0, 3, 1, unpack)
        else:
            launch("restore_rows", 40, dest, index(slots), data, 0, 3, 1, unpack)
        return dest if unpack else data

    dense = torch.randn(5, 129280, dtype=bf)
    for unpack in [False, True]:
        compare(
            "unpack" if unpack else "pack",
            lambda unpack=unpack: restore(True, unpack),
            lambda unpack=unpack: restore(False, unpack),
        )
    x = torch.randn(6, 16160, dtype=bf)
    args = (
        torch.tensor([0, 1, 2, -1, 3, 4], dtype=i32),
        torch.arange(6),
        torch.arange(6) + 13,
        torch.arange(6, dtype=i32),
        torch.tensor([1], dtype=i32),
        torch.tensor([6], dtype=i32),
        torch.tensor([-123456789012]),
        0,
    )
    table, cu = torch.tensor([[1, 2, -1, 3, 4]]), torch.tensor([0, 6], dtype=i32)

    def buffers():
        return torch.zeros(512, dtype=f32), torch.zeros(2, dtype=i32), torch.zeros(2, dtype=i64)

    reference, r = buffers(), buffers()

    def stats(old_path):
        win, state, counts = reference if old_path else r
        head, bits = win.view(i64), win.view(i32)
        if old_path:
            ref._publish_stats[(50,)](
                x,
                cache,
                *cache.stride()[:2],
                slots,
                *args,
                head,
                win,
                bits,
                state,
                table,
                cu,
                counts,
                6,
                512,
                64,
                True,
                has_auto_blockify_blacklist_op=True,
            )
        else:
            launch(
                "publish_stats",
                50,
                x,
                cache,
                *cache.stride()[:2],
                index(slots),
                *args,
                head,
                state,
                index(table),
                index(cu),
                counts,
                6,
                512,
                64,
            )
        rows = win[64:448].view(6, 64)
        return rows[:, :48], rows[:, 48], rows[:, 49:52].view(i32), state, counts

    compare("publish", lambda: stats(True), lambda: stats(False))


def draft():
    def zeros(*shape, dtype=i32):
        return torch.zeros(shape, dtype=dtype)

    aux = tuple(torch.randn(6, 5120, dtype=bf) for _ in range(3))

    def buffers():
        return stage.DraftStage(
            zeros(4),
            zeros(4, dtype=i64),
            zeros(4, 129280),
            zeros(4, 4096),
            zeros(4),
            zeros(4),
            torch.ones(4),
            torch.arange(32, dtype=i32).view(1, 32),
            aux,
            zeros(5),
            zeros(5, dtype=i64),
            zeros(5),
            zeros(4),
            zeros(2048),
            zeros(2048, dtype=torch.bool),
            zeros(6, dtype=i64),
            zeros(6),
            zeros(20, dtype=i64),
            zeros(20, dtype=i64),
            zeros(20, dtype=i64),
            zeros(4, dtype=f32),
            zeros(4, dtype=i64),
            zeros(6, 15360, dtype=bf),
            42,
            128,
            128,
            4096,
        )

    args = (
        torch.tensor([2]),
        torch.tensor([[3, 3, 5, 4, 5, 6]]),
        torch.tensor([4], dtype=i32),
        torch.tensor([2], dtype=i32),
        torch.arange(4),
        torch.arange(6) + 126,
    )
    a, b = buffers(), buffers()

    def call(mod, buf):
        mod.run_opt41_draft_staging(*args, stage=buf)
        return buf._operands(args[1])

    compare("draft", lambda: call(old_stage, a), lambda: call(stage, b))


if __name__ == "__main__":
    with torch.npu.stream(torch.npu.Stream()):
        if sys.argv[1:] == ["--target"]:
            target_staging()
            sys.exit(0)
        draft()
        verify()
        prepare()
        sample()
        glue()
        full_vocab()
        boundaries()
