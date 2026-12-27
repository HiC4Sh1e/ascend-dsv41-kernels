"""Paired B2 validation. Use PYTHONPATH=src, then python compare.py OLD NEW OUT.

For the five cross-rank entries run torchrun --standalone --nproc-per-node=8
compare.py OLD NEW OUT --tp8. Use a different output file for each invocation.
Inputs use the production layouts with deterministic synthetic weights.
"""

import argparse
import ctypes
import json
import os
import re
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels._internal import ascendc
from dsv41_kernels.comm.config import DATA_OFFSET, NUM_SLOTS, SLOT_BYTES

# These variants have a real 36-Cube / 72-Vector grid. The MX and context
# specializations tagged aic36 actually launch <=32 Cubes or 60 Vectors.
LIMITED = (
    "prefill_cube_down",
    "prefill_cube_up",
    "prefill_vec_gate",
    "prefill_vec_x",
    "local_fp4_target",
    "local_fp4_draft",
    "hc_gate_post",
    "hc_gate_nopost",
)
LOCAL = (
    *(f"{tag}_aic{grid}" for tag in LIMITED for grid in (28, 32)),
    *(
        f"{tag}_aic{grid}"
        for tag in ("mxfp8_lin_5120", "mxfp8_lin_15360", "draft_m10_context")
        for grid in (28, 32, 36)
    ),
    *(f"hc_boot_{tag}_i{bits}" for tag in ("t5_m2", "t6_m1", "t6_m3") for bits in (32, 64)),
    *(f"{tag}_t{rows}" for tag in ("hc_pre", "dspark_tail_post", "dspark_m9_tail") for rows in (5, 6)),
    "engram_m10_quant",
    "engram_m10_wkv_nd",
    "engram_post_mx",
    "engram_wkv",
    "swa_ctx3_i32",
    "swa_ctx3_i64",
    "qkv_prelude_idx_s6",
    "qkv_prelude_idx_s32",
)
TP8 = (*(f"draft_fc_context_aic{grid}" for grid in (28, 32, 36)), "opt65_ag", "verify_resolve_t6")
DTYPES = {
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "i32": torch.int32,
    "i64": torch.int64,
    "ui8": torch.uint8,
    "f8E4M3FN": torch.float8_e4m3fn,
}
TOKENS = 96
ROUTES = TOKENS * 6
PAGE = 128 * 544 // 32


def dynamic_rows(name):
    if name.startswith("local_fp4"):
        return [1] * 4
    if name.startswith("prefill_vec_x"):
        return [TOKENS, 4 * TOKENS, 4 * TOKENS]
    if name.startswith("prefill_vec_gate"):
        return [4 * ROUTES, ROUTES, ROUTES, 4 * ROUTES, 4 * ROUTES]
    if name.startswith("prefill_cube"):
        return [4 * ROUTES] * 3
    if name.startswith("swa_"):
        return [128, 128, PAGE, PAGE, PAGE]
    if name.startswith("qkv_"):
        return [PAGE]
    return []


def operand(field, dims):
    if isinstance(field, str):
        return 1e-6 if field == "float" else 0
    kind, template = field[:2]
    shape = tuple(next(dims) if d is None else d for d in template)
    dtype = DTYPES[kind]
    if kind in ("bf16", "f32"):
        # Only the first six rows of the 129280-entry embedding are selected.
        if shape[0] == 129280:
            x = torch.empty(shape, dtype=dtype, device="npu")
            x[:6].normal_()
            return x
        return torch.randn(shape, dtype=dtype, device="npu")
    if kind == "f8E4M3FN":
        return torch.randint(16, 59, shape, dtype=torch.uint8, device="npu").view(dtype)
    return torch.zeros(shape, dtype=dtype, device="npu")


def fp4_weights(w, sw, down):
    w.random_(0, 256)
    sw.random_(119, 123)
    if down:
        w.view(-1, 16, 5, 320, 32)[:, :, 4, :, 16:].zero_()
        sw.view(-1, 16, 5, 320, 2)[:, :, 4, :, 1].fill_(127)


def verify_inputs(a, win):
    # Simulate publish() in all ring slots. Resolve consumes two slots per
    # invocation, overwriting only the second. Keep the first payload stable.
    x = a[0]
    cache = torch.randn((5, 129280), dtype=x.dtype, device=x.device)
    a[1:4] = [cache.data_ptr(), cache.numel() * 2, cache.stride(0) * 2]
    a[7:9] = [win.window, win.rank]
    stats = torch.zeros((6, 64), dtype=torch.float32)
    # Draft IDs 4..8 all belong to rank zero. Force two accepts then a
    # rejection far from the threshold. Keep the model's 8 x 2048 tiling.
    local = cache[:, win.rank * 16160 : (win.rank + 1) * 16160]
    if win.rank == 0:
        for row, score in enumerate((6, 6, -6, 0, 0)):
            x[row, row + 4] = score
            local[row, row + 4] = -score
            stats[row, 16] = score
            stats[row, 40] = -score
    for offset, logits in ((0, x), (24, local)):
        tiles = torch.nn.functional.pad(logits.cpu().float(), (0, 224), value=-torch.inf).view(-1, 8, 2048)
        peak = tiles.amax(dim=-1)
        stats[: len(tiles), offset : offset + 8] = peak
        stats[: len(tiles), offset + 8 : offset + 16] = (tiles - peak.unsqueeze(-1)).exp().sum(dim=-1)
    stats[5, 32:40] = 1
    stats[:, 48] = -0.5
    bits = stats.view(torch.int32)
    bits[:, 49] = 12345
    bits[:5, 50] = 1
    bits[:, 51] = torch.arange(6) + 4
    payload = stats.view(torch.uint8).flatten().to(x.device)
    for slot in range(NUM_SLOTS):
        start = DATA_OFFSET + slot * SLOT_BYTES
        win.window[start : start + payload.numel()].copy_(payload)
    npu.synchronize()
    dist.barrier()
    return cache


def fixture(name, abi, win, shared=False):
    dims = iter(dynamic_rows(name))
    a = [operand(field, dims) for field in abi]
    keep = None
    scales = ()
    weights = ()
    if name.startswith("local_fp4"):
        rows = a[14].size(1)
        routes = a[0].numel()
        ids = torch.arange(routes // rows).repeat(rows) if shared else torch.arange(routes)
        a[0].copy_(ids.view(1, routes))
        a[11].copy_(torch.softmax(torch.randn(rows, routes // rows), 1).reshape(1, routes))
        fp4_weights(a[3], a[4], False)
        fp4_weights(a[8], a[9], True)
        a[15] = 1.0
        outputs = [a[13]]
    elif name.startswith("prefill_cube"):
        down = "down" in name
        fp4_weights(a[2], a[3], down)
        a[0].random_(0, 256)
        a[1].random_(119, 123)
        if down:
            a[0][:, 144:].zero_()
            a[1][:, 9].fill_(127)
        a[4].copy_(torch.arange(385) * ROUTES // 384)
        outputs = [a[5]]
    elif name.startswith("prefill_vec_gate"):
        a[1].uniform_(0.05, 0.3)
        a[2].fill_(4)
        a[5] = 1.0
        # Only the 10 E8M0 exponents consumed by the down projection are defined.
        outputs = [a[3], a[4][:, :10]]
    elif name.startswith(("prefill_vec_x", "engram_m10_quant", "mxfp8_lin_15360")):
        outputs = a[1:3]
    elif name.startswith("mxfp8_lin_5120"):
        weights, scales = (3,), (4,)
        outputs = [a[1], a[2], a[5]]
    elif name.startswith("hc_"):
        outputs = a[7:11]
        if not name.startswith("hc_pre"):
            outputs.extend([a[11], a[12].view(80, 32, 2)[:, : a[0].size(0)]])
        if name.startswith("hc_boot"):
            a[14].copy_(torch.arange(a[14].numel()))
            a[15][::2].fill_(1)
            a[17].fill_(1)
            outputs.extend(a[:2])
        if name.startswith("hc_gate"):
            a[16][::2].fill_(1)
            outputs.append(a[17])
    elif name.startswith("dspark"):
        outputs = [a[5], *a[9:]]
    elif name.startswith("draft_m10"):
        weights, scales = (6,), (7,)
        outputs = [a[2], a[4], a[5], a[8]]
    elif name.startswith("draft_fc"):
        weights, scales = (2, 13), (1, 3, 14)
        a[6:8] = [win.private_window(), win.rank]
        outputs = [a[i] for i in (4, 5, 9, 11, 12, 15)]
    elif name.startswith("engram_post"):
        outputs = a[5:]
    elif name.startswith("engram_"):
        weights, scales = (2,), (1, 3)
        outputs = [a[4]]
    elif name.startswith("swa_"):
        for t in a[6:10]:
            t.copy_(torch.arange(6))
        a[-1] = 1e-20
        outputs = [plane[: 6 * 17] for plane in a[10:13]]
    elif name.startswith("qkv_"):
        weights, scales = (2, 6, 22), (1, 3, 7, 23)
        a[10].copy_(torch.arange(6))
        outputs = [a[11][: 6 * 17], a[13][:, :40], a[14], a[17], *a[26:]]
    elif name == "opt65_ag":
        a[2:] = [win.private_window(), win.rank]
        outputs = [a[1]]
    elif name == "verify_resolve_t6":
        keep = verify_inputs(a, win)
        outputs = [a[5][:3], a[6]]
    else:
        raise KeyError(name)
    for i in weights:
        # Signed, finite E4M3 bytes.
        a[i].random_(16, 60)
        a[i].view(-1)[::2].add_(128)
    for i in scales:
        a[i].random_(119, 123)
    return a, [t.view(torch.uint8) for t in outputs], keep


def bind(path, name):
    # Separate cached binders. Each returned closure owns its library handle.
    ascendc._LIBRARY = path.resolve()
    ascendc._library.cache_clear()
    ascendc.program.cache_clear()
    fn = ascendc.program(name)
    if fn is None:
        raise LookupError((path, name))
    abi = getattr(ascendc._library(), fn.__name__ + "_abi")
    abi.restype = ctypes.c_char_p
    return fn, abi()


def snapshot(fn, args, outputs, poison):
    for out in outputs:
        out.fill_(poison)
    fn(*args)
    return [out.contiguous().cpu() for out in outputs]


def measure(options, name, win, stream, ctrl):
    ref, abi = bind(options.reference, name)
    new, second = bind(options.candidate, name)
    if abi != second:
        raise ValueError(f"{name}: ABI mismatch")
    args, outputs, keep = fixture(name, json.loads(abi), win, options.shared)
    gold = snapshot(ref, args, outputs, 0x55)
    got = snapshot(new, args, outputs, 0xAA)
    errors = [int((a != b).sum()) for a, b in zip(gold, got, strict=True)]

    repeats = options.repeats
    graphs = []
    for fn in (ref, new):
        for _ in range(8):
            fn(*args)
        stream.synchronize()
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream):
            for _ in range(repeats):
                fn(*args)
        graphs.append(graph)
    for _ in range(5):
        for graph in graphs:
            graph.replay()
    stream.synchronize()
    if win is not None:
        dist.barrier(group=ctrl)
    events = [(npu.Event(enable_timing=True), npu.Event(enable_timing=True)) for _ in range(128)]
    for start, end in events:
        start.record()
        end.record()
    stream.synchronize()
    for i, (start, end) in enumerate(events):
        start.record()
        graphs[(i // 2 + i) % 2].replay()
        end.record()
    stream.synchronize()
    us = [start.elapsed_time(end) * 1000 / repeats for start, end in events]
    for graph in graphs:
        graph.reset()
    if any(t <= 0 for t in us):
        raise ValueError(f"{name}: nonpositive event time")
    if win is not None:
        # A collective finishes when the slowest participant finishes.
        all_ranks = [None] * 8
        dist.all_gather_object(all_ranks, (errors, us), group=ctrl)
        errors = [sum(t) for t in zip(*(r[0] for r in all_ranks), strict=True)]
        us = [max(t) for t in zip(*(r[1] for r in all_ranks), strict=True)]
    pairs = [us[i : i + 2] if i % 4 == 0 else us[i : i + 2][::-1] for i in range(0, 128, 2)]
    delta = statistics.median(y - x for x, y in pairs)
    return dict(mismatch_bytes=errors, paired_us=pairs, delta_us=delta, repeats=repeats)


def run(options, win=None, ctrl=None):
    results = {}
    names = TP8 if win is not None else LOCAL
    for name in names:
        if not re.search(options.only, name):
            continue
        torch.manual_seed(910706 + (win.rank if win is not None else 0))
        stream = npu.Stream()
        # The 15360 quantizer always launches 60 AIVs, including the aic28 tag.
        cores = 28 if name.endswith("_aic28") and not name.startswith("mxfp8_lin_15360") else 32
        npu.set_stream_limit(stream, cores, 2 * cores)
        try:
            with npu.stream(stream):
                if win is None or win.rank == 0:
                    print("start", name, flush=True)
                r = measure(options, name, win, stream, ctrl)
                results[name] = r
                if win is None or win.rank == 0:
                    print(name, r["mismatch_bytes"], f"delta_us={r['delta_us']:+.6f}", flush=True)
                    options.output.write_text(json.dumps(results, indent=2))
        finally:
            npu.reset_stream_limit(stream)
    if not results:
        raise ValueError("No cases selected")
    return int(any(any(r["mismatch_bytes"]) or r["delta_us"] > 0 for r in results.values()))


@torch.no_grad()
def main(options):
    npu.set_device(int(os.environ["LOCAL_RANK"]) if options.tp8 else 0)
    if not options.tp8:
        return run(options)
    from dsv41_kernels.comm import UbMemWindowContext

    # Keep peer registration on the baseline AOT communication path.
    ascendc._LIBRARY = options.reference.resolve()
    ascendc._library.cache_clear()
    ascendc.program.cache_clear()
    dist.init_process_group("hccl")
    try:
        ctrl = dist.new_group(backend="gloo")
        win = UbMemWindowContext.create(dist.group.WORLD, ctrl, dist.get_rank())
        if win is None:
            raise RuntimeError("Unable to initialize TP8 peer windows")
        try:
            return run(options, win, ctrl)
        finally:
            win.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", default=".")
    parser.add_argument("--shared", action="store_true", help="Route all local FP4 tokens to the same experts")
    parser.add_argument("--tp8", action="store_true")
    parser.add_argument("--repeats", type=int, default=20)
    opts = parser.parse_args()
    if opts.reference.samefile(opts.candidate):
        parser.error("Provide two different libraries")
    raise SystemExit(main(opts))
