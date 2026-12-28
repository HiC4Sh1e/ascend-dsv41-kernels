# SPDX-License-Identifier: Apache-2.0
"""Pair a baseline package named base with the installed AOT build on an idle 950DT."""

import importlib
import json
import statistics as st
import sys
from pathlib import Path

import torch
from torch_npu import npu

i32 = torch.int32
i64 = torch.int64
bf = torch.bfloat16
u8 = torch.uint8


def ints(x, d=i32):
    return torch.tensor(x, dtype=d).npu()


def out(*s, d=i32):
    return torch.full(s, 19, dtype=d).npu()


def rnd(*s, d=torch.float32):
    return torch.randn(s).to(d).npu()


def meta_case(module, history_enabled, num_packed_rows=3, *, device="npu"):
    def ints(x, dtype=torch.int32):
        return torch.tensor(x, dtype=dtype, device=device)

    def out(*shape, dtype=torch.int32):
        return torch.full(shape, -13, device=device, dtype=dtype)

    seq, dst, half, rem = ints([135]), out(1), out(1), out(1)
    query, pos, block = ints([0, 5]), ints([129, 130, 131, 132, 133, 134], torch.int64), ints([[9]])
    ctrl, mask, previous = out(5, 1), out(6, dtype=torch.bool), out(6, dtype=torch.int64)
    tables = [torch.randn(256, 1, 1, 64, device=device, dtype=torch.float32) for _ in range(6)]
    rows = [out(6, 1, 1, 64, dtype=torch.float32) for _ in tables]
    window, counts = out(6, 128), out(6)
    slots = ints([513, 514, -1, 516, 517, 518], torch.int64)
    pairs = [(out(6, 2), out(6, dtype=torch.int64)) for _ in range(num_packed_rows)]
    desc = ints(
        [[slots.data_ptr(), a.data_ptr(), b.data_ptr(), (8, 11, 15)[i % 3]] for i, (a, b) in enumerate(pairs)],
        torch.int64,
    )
    history = torch.arange(32, device=device, dtype=torch.int32).view(2, 16)
    lookback, graph, valid = out(4, 3), out(5), out(1)
    args = (
        seq,
        dst,
        half,
        rem,
        query,
        pos,
        block,
        *tables[:2],
        ctrl,
        mask,
        previous,
        *rows[:2],
        *tables[2:],
        *rows[2:],
        window,
        counts,
        desc,
        lookback,
        ints([1]),
        ints([3, 2]),
        history,
        16,
        graph,
        valid,
        4,
        3,
        4,
        True,
        1,
        1,
        64,
        1,
        1,
        1,
        1,
        64,
        1,
    )
    opts = dict(
        num_tokens=6,
        num_history_requests=4,
        num_packed_rows=num_packed_rows,
        HAS_C2_LENS=True,
        HAS_C2_RING=True,
        HAS_ROPE=True,
        ROPE_N=256,
        HAS_SWA_WIN=True,
        WINDOW_SIZE=128,
        WIN_BLOCK=128,
        SLOTS_ARE_INT32=False,
    )
    outputs = [
        dst,
        half,
        rem,
        ctrl,
        mask,
        previous,
        *rows,
        window,
        counts,
        lookback,
        graph,
        valid,
        *[v for pair in pairs for v in pair],
    ]

    if not history_enabled:
        args = (*args[:25], None, None, None, None, 0, None, None, 0, 1, 1, False, *args[36:])
        opts["num_history_requests"] = 0
        del outputs[14:17]

    def run(keep_alive=(slots, pairs)):
        module.run_opt41_attn_meta(*args, **opts)

    return run, outputs


def case(tag, root):
    torch.manual_seed(725)
    name, *opts = tag.split(".")

    def mod(m):
        return importlib.import_module(root + ".attention." + m)

    if name == "meta":
        return meta_case(mod("opt41_meta"), "replay" not in opts)
    if name in ("rope", "draft"):
        t = 5 if name == "draft" else 6
        pos = ints([-1, 30, 4, 18, 31, 0][:t], i32 if opts else i64)
        src = [rnd(31, 64) for _ in range(4)]
        dst = [out(t, 64, d=torch.float32) for _ in range(4)]
        if name == "rope":
            a, b, c, d, e, f, g, h = [v.view(-1, 1, 1, 64) for v in src + dst]
            fn = mod("rope_rows").gather_rope_rows
            return lambda: fn(pos, ((a, b, (e, f)), (c, d, (g, h)))), dst
        x = [out(5, 2), out(5, d=i64), out(5, 1, 256), out(5, 1)]
        args = [ints([5, -1, 137, 256, 1], pos.dtype), ints([0, 4]), pos, ints([237]), *x, *src, *dst]
        fn = mod("draft_swa_inputs").run_draft_swa_inputs5
        return lambda: fn(*args, page_size=128), x + dst
    if name in ("quant", "cache"):
        m = mod("indexer_mxfp4")
        if name == "quant":
            x = rnd(6, 32, 128, d=bf)
            x[0, 0].zero_()
            x[0, 1] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6] * 16).to(bf).npu()
            x[0, 2] = -x[0, 1]
            return lambda: m.quantize_mxfp4_indexer(x), []
        t = 7 if "7" in opts else 6
        x = rnd(t, 128, d=bf)
        slots = ints([[1, i + 8] if i != 1 else [-1, -1] for i in range(t)], i64 if opts else i32)
        data, sf, fold = [out(2, r, 1, w, d=u8) for r, w in [(128, 64), (128, 4), (16, 544)]]
        res = [data, sf, fold]
        kw = dict(dense_query=(torch.randint(0, 256, (t, 32, 4), dtype=u8).npu(), rnd(t, 32)), folded=fold)
        if opts:
            latent = rnd(t, 512, d=bf)
            cmp = out(2, 64, 1, 320, d=u8)
            res.extend([latent, cmp])
            # Seven-row launches mutate the latent. A quarter turn makes 4 replays an exact cycle.
            cosine, sine = (torch.zeros(t, 64).npu(), torch.ones(t, 64).npu()) if t == 7 else (rnd(t, 64), rnd(t, 64))
            kw.update(
                decode_kv=(latent, cosine, sine, ints(list(range(t)), i64), cmp),
                decode_index_norm=(rnd(128, d=bf), 1e-6),
            )
            if "proj" in opts:
                kw["projection"] = rnd(128, 512, d=bf)
        return lambda: m.write_mxfp4_indexer_cache(x, slots, data, sf, **kw), res
    n = 7 if "7" in opts else 6
    used = 480 if "short" in opts else 1024 if "mid" in opts else 4096
    cu = ints([0, n - 1 if "pad" in opts else n])
    seq = ints([used])
    pos = ints(range(used - n, used), i64)
    lens = ints([128] * n)
    if name in ("qli", "pair", "five", "mla", "table"):
        m = mod("decode_plan")
        plans = [out(1024) for i in range(3)]
        table = (torch.arange(7 * 32769, dtype=i32).remainder(6).npu(), torch.arange(6144, dtype=i32).npu())
        a = (out(1024), table, cu, seq, None, out(1024))
        b = (out(1024), table, cu, seq // 2, seq % 2, out(1024))
        results = [a[0], a[-1], b[0], b[-1]]
        if name == "qli":
            return lambda: m.copy_qli_plan(*b), results[2:]
        if name == "pair":
            return lambda: m.copy_qli_plan_pair(a, b), results
        if name == "table":
            return lambda: m.copy_draft_plan(plans[0], table[1], cu), plans[:1]
        if name == "mla":
            return lambda: m._decode_plan_kernel[(4,)](
                plans[0], pos, lens, seq, cu, RATIO=2, PACKED="pack" in opts
            ), plans[:1]
        return lambda: m.build_five_decode_plans(plans, pos, lens, seq, cu, {1: a, 2: b}), plans + results
    m = mod("qsli_decode")
    counts = ints([64, 65, 128, 129, 200, 512, 0][:n])
    selected = torch.randint(-10, used + 33, (n, 512), dtype=i32).npu()
    dst = out(n, 512)
    sizes = out(n, 1)
    if name == "plan":
        return lambda: m.build_qsli_plan(counts, cu, seq), []
    if name == "finish":
        return lambda: m.finish_qsli(selected, pos, cu, seq, dst, sizes, 2 if "c2" in opts else 1), [sizes]
    if name == "publish":
        return lambda: m.publish_qsli(selected, pos, counts, cu, seq, dst, sizes), [dst, sizes]
    m = mod("source_consumer")
    blocks = torch.arange(n * 2048, dtype=i32).npu()
    live = out(n, 1, 2048)
    lc = out(n, 1)
    common = dict(cu_seqlens_q=cu, seqused_k=seq)
    return lambda: m.publish_full_index(
        selected, pos, blocks, counts, common, dst, sizes, live, lc, short="short" in opts
    ), [dst, sizes, counts, blocks, live, lc]


def verify_wide_meta(tag, stream):
    # Never launch an oversized resident grid on the unpatched reference.
    # Each descriptor reads the same slots and cycles through three controls.
    rows = 20
    history = "replay" not in tag
    torch.manual_seed(725)
    reference, small = meta_case(importlib.import_module("base.attention.opt41_meta"), history)
    reference()
    npu.synchronize()
    expected = [x.cpu() for x in small]
    expected = expected[:-6] + [expected[-6 + i % 6] for i in range(2 * rows)]

    torch.manual_seed(725)
    candidate = importlib.import_module("dsv41_kernels.attention.opt41_meta")
    launch, outputs = meta_case(candidate, history, num_packed_rows=rows)

    def check():
        npu.synchronize()
        for actual, golden in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual.cpu().view(u8), golden.view(u8))

    launch()
    check()
    graph = npu.NPUGraph()
    with npu.graph(graph, stream=stream):
        launch()
    for _ in range(2):
        for tensor in outputs:
            tensor.zero_()
        graph.replay()
        check()
    print(tag, "eager and two replays passed", flush=True)
    return dict(tag=tag, diff=[], replays=2)


def run(tag, stream):
    if tag in ("meta.wide", "meta.replay.wide"):
        return verify_wide_meta(tag, stream)
    print("starting", tag, flush=True)
    graphs = []
    copies = []
    reps = 80
    keep = []
    for root in ("base", "dsv41_kernels"):
        fn, buf = case(tag, root)
        keep.append(fn)
        val = fn()
        npu.synchronize()
        if isinstance(val, tuple):
            buf.extend(val)
        elif isinstance(val, torch.Tensor):
            buf.append(val)
        copies.append([x.cpu() for x in buf])
        for _ in range(8):
            fn()
        npu.synchronize()
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream):
            for _ in range(reps):
                fn()
        graphs.append(graph)
        graph.replay()
        npu.synchronize()
    diff = []
    for j, (a, b) in enumerate(zip(*copies, strict=True)):
        mask = a.contiguous().view(u8) != b.contiguous().view(u8)
        if mask.any():
            diff.append([j, int(mask.sum()), torch.nonzero(mask)[:6].tolist()])
    times = []
    for i in range(48):
        pair = [0, 0]
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            start, end = [npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            pair[k] = start.elapsed_time(end) * 1000 / reps
        times.append(pair)
    delta = st.median(b - a for a, b in times)
    result = dict(tag=tag, diff=diff, elements=sum(x.numel() for x in copies[0]), us=times, median_delta_us=delta)
    print(tag, diff, [st.median(x) for x in zip(*times)], delta, flush=True)
    return result


CASES = [
    "rope",
    "draft",
    "table",
    "qli",
    "pair",
    "mla",
    "five",
    "meta",
    "quant",
    "cache",
    "cache.norm",
    "cache.proj",
    "plan",
    "finish",
    "publish",
    "full",
    "rope.i32",
    "draft.i32",
    "mla.pack",
    "pair.short",
    "five.short",
    "plan.short",
    "finish.short",
    "finish.c2",
    "publish.mid",
    "full.short",
    "full.7",
    "full.7.short",
    "full.short.pad",
    "cache.7.proj",
    "meta.replay",
    "meta.wide",
    "meta.replay.wide",
]


def main():
    npu.set_device(0)
    stream = npu.Stream()
    with npu.stream(stream):
        results = [run(tag, stream) for tag in sys.argv[1:] or CASES]
    Path("paired.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(r["diff"] or ("replays" not in r and r["median_delta_us"] > 0) for r in results):
        raise SystemExit("A1 parity or latency regression")


if __name__ == "__main__":
    main()
