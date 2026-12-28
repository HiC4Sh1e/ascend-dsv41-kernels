"""Single-layer TP8 regression. Run with torchrun --standalone --nproc-per-node=8."""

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
from dsv41_kernels.comm import UbMemWindowContext

LAYERS = (
    "layer_l0_swa_bnd",
    "layer_l0_swa_bnd_s32",
    "layer_r21_mla_bnd_s6",
    "layer_r21_mla_bnd_s32",
    "layer_r21_mla_cont_s6",
    "layer_r21_mla_cont_s32",
    "layer_l1_swa_s6",
    "layer_l1_swa_s32",
    "layer_mla_only_bnd",
    "layer_mla_only_cont",
    "layer_c1_short",
)
U, I32, BF = torch.uint8, torch.int32, torch.bfloat16
TYPES = {"bf16": BF, "f32": torch.float32, "i32": I32, "i64": torch.int64, "ui8": U, "f8E4M3FN": torch.float8_e4m3fn}


def bind(path, name):
    ascendc._LIBRARY = path.resolve()
    ascendc._library.cache_clear()
    ascendc.program.cache_clear()
    fn = ascendc.program(name)
    if fn is None:
        raise LookupError((path, name))
    abi = getattr(ascendc._library(), fn.__name__ + "_abi")
    abi.restype = ctypes.c_char_p
    return fn, abi()


def plan(swa, layout):
    """attention/decode_plan.py, unpacked 32-Cube grid, one full batch.

    SWA occupies one tile per row. Compressed lengths 507..512 contribute
    four more tiles, requiring a five-way split and two FD reducers per row.
    """
    words = torch.zeros(1024, dtype=I32)
    for row in range(6):
        for part in range(1 if swa else 5):
            tail = swa or part == 4
            slot = 5 * row + part
            words[9 * slot : 9 * slot + 9] = torch.tensor(
                [1, 0, row, part, 0, row + int(tail), 0 if tail else part + 1, slot, 0]
            )
        if not swa:
            for half in (0, 1):
                offset = 324 + 16 * row + 8 * half
                words[offset : offset + 8] = torch.tensor([1, 0, row, row * 5, 5, half * 8, 8, 0])
    if layout == "packed" and not swa:
        # One worker finishes row 0 and starts row 1. Preserve both split slots.
        words[36:45] = torch.tensor([1, 0, 0, 4, 0, 1, 1, 4, 0])
        words[45:54].zero_()
    words[900] = 0 if swa else 12
    return words.to("npu")


def fixture(name, abi, win, layout):
    """Build the flattened compose.py launch, including the query and cache aliases."""
    swa, short = "swa" in name, name == "layer_c1_short"
    torch.manual_seed(910706 + win.rank)

    def static(field):
        if isinstance(field, str):
            return 1e-6 if field == "float" else 0
        kind, shape = field[:2]
        if None in shape:
            return None
        if kind in ("bf16", "f32"):
            return torch.randn(shape, dtype=TYPES[kind], device="npu").mul_(0.1)
        return (
            torch.zeros(shape, device="npu", dtype=U).view(TYPES[kind])
            if kind == "f8E4M3FN"
            else torch.zeros(shape, device="npu", dtype=TYPES[kind])
        )

    def mx(data, scales):
        payload = data.view(U).view(-1)
        payload.random_(16, 59)
        payload[::2].add_(128)
        scales.random_(119, 123)

    def cache(width, payload):
        page = torch.randint(0, 256, (4, 128, 1, width), dtype=U)
        if width == 544:
            page[..., :payload].random_(16, 59)
            page[..., :payload:2].add_(128)
        page[..., payload:].view(BF).fill_(0.125)
        return page.to("npu")

    a = [static(field) for field in abi]
    a[12:14] = [win.window, win.rank]
    a[15].fill_(0.25)
    a[16].fill_(0.25)
    a[17].copy_(torch.eye(4).expand(6, 4, 4).contiguous())
    for i in (21, 63):
        a[i].fill_(1)
    for i in (18, 60):
        a[i].mul_(0.1)
        a[i + 1].fill_(0.1)
    a[35][::2].fill_(1)
    a[38] = 1.0
    for i in (3, 5, 36, 56):
        mx(a[i], a[i + 1])
    for i in (46, 51):
        a[i].random_(0, 256)
        a[i + 1].random_(119, 123)
    # MXFP4 down uses 288 active columns padded to a 320-column tile.
    a[51].view(-1, 16, 5, 320, 32)[:, :, 4, :, 16:].zero_()
    a[52].view(-1, 16, 5, 320, 2)[:, :, 4, :, 1].fill_(127)

    # One unsplit compressed tile plus the sliding window, or five split tiles.
    used = 128 if layout == "unsplit" else 512
    positions = torch.arange(used - 6, used)
    table = torch.arange(4, dtype=I32).view(1, 4).to("npu")
    cu = torch.tensor([0, 6], dtype=I32, device="npu")
    ori = cache(544, 512)
    indices = ((positions[:, None] - 127).clamp_min(0) + torch.arange(128)).int().view(6, 1, 128)
    workspace = 32 * 2 * (16 * 512 + 32) * 4
    address = (32 + 6) * (128 if swa else 640) * 4
    storage = torch.zeros(workspace + address, dtype=U, device="npu")
    k = 73 if short else 74
    a[k : k + 8] = [
        ori,
        indices.to("npu"),
        table,
        (positions + 1).clamp_max(128).int().view(6, 1).to("npu"),
        a[k + 4],
        cu,
        plan(swa or layout == "unsplit", layout),
        storage[:workspace],
    ]
    k += 8
    if not swa:
        cmp = cache(320, 256)
        if short:
            a[k : k + 2] = [cmp, table]
            k += 2
        else:
            cols = torch.arange(512, dtype=I32).expand(6, 512)
            ids = torch.where(cols <= positions[:, None], cols, -1)
            a[k : k + 4] = [cmp, ids.view(6, 1, 512).to("npu"), table, (positions + 1).int().view(6, 1).to("npu")]
            k += 4
    a[k : k + 3] = [512**-0.5, 0, storage[workspace:]]
    k += 3
    outputs = dict(
        attention=a[0],
        residual=a[23],
        pre=a[24],
        post=a[25],
        comb=a[26],
        hidden=a[27],
        fp8=a[28],
        scale=a[29],
        experts=a[40],
        weights=a[41],
        shared=a[58],
    )
    if "_bnd" in name:
        outputs["moe"] = a[59]
    else:
        outputs.update(
            zip(
                ("next_res", "next_pre", "next_post", "next_comb", "next_hidden", "next_fp8", "next_scale"),
                a[64:71],
                strict=True,
            )
        )
    if "mla_only" not in name:
        for start in (k, k + 2, k + 6):
            mx(a[start], a[start + 1])
        a[k + 4].fill_(1)
        a[k + 5].fill_(1)
        a[k + 8 : k + 12] = [a[1], a[2], positions.to("npu"), ori.view(-1, 32)]
        outputs.update(
            query=a[k + 17], cache=ori.view(-1, 544)[used - 6 : used], q_quant=a[k + 14], q_scale=a[k + 13][:, :40]
        )
        if short:
            a[-5:-2] = [a[k + 10], cu, torch.tensor([used], dtype=I32, device="npu")]
            outputs.update(indices=a[-2], lengths=a[-1], compact_scales=a[k + 15])
        else:
            a[73] = a[k + 17].view(6, 8, 512)
    else:
        a[73] = torch.randn((6, 8, 512), dtype=BF, device="npu")
    return a, outputs


def measure(opts, name, win, stream, ctrl, layout):
    ref, abi = bind(opts.reference, name)
    new, second = bind(opts.candidate, name)
    if abi != second:
        raise ValueError(f"{name}: ABI mismatch")
    args, outputs = fixture(name, json.loads(abi), win, layout)

    def snapshot(fn, poison):
        for t in outputs.values():
            t.view(U).fill_(poison)
        fn(*args)
        return {key: t.view(U).contiguous().cpu() for key, t in outputs.items()}

    gold = snapshot(ref, 0x55)
    got = snapshot(new, 0xAA)
    for key, t in outputs.items():
        if t.dtype in (BF, torch.float32):
            value = gold[key].view(t.dtype)
            if not torch.isfinite(value).all() or not value.any():
                raise ValueError((name, key, "degenerate reference result"))
    errors = {key: int((gold[key] != got[key]).sum()) for key in outputs}
    graphs = []
    for fn in (ref, new):
        for _ in range(8):
            fn(*args)
        stream.synchronize()
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream):
            for _ in range(opts.repeats):
                fn(*args)
        graphs.append(graph)
    events = [(npu.Event(enable_timing=True), npu.Event(enable_timing=True)) for _ in range(2 * opts.pairs)]
    for start, end in events:
        start.record()
        end.record()
    stream.synchronize()
    dist.barrier(group=ctrl)
    for _ in range(5):
        for graph in graphs:
            graph.replay()
    for i, (start, end) in enumerate(events):
        start.record()
        graphs[(i // 2 + i) % 2].replay()
        end.record()
    stream.synchronize()
    us = [start.elapsed_time(end) * 1000 / opts.repeats for start, end in events]
    for graph in graphs:
        graph.reset()
    if any(t <= 0 for t in us):
        raise ValueError(f"{name}: nonpositive event time")
    all_ranks = [None] * 8
    dist.all_gather_object(all_ranks, (errors, us), group=ctrl)
    errors = {key: sum(r[0][key] for r in all_ranks) for key in errors}
    us = [max(t) for t in zip(*(r[1] for r in all_ranks), strict=True)]
    pairs = [us[i : i + 2] if i % 4 == 0 else us[i : i + 2][::-1] for i in range(0, len(us), 2)]
    delta = statistics.median(y - x for x, y in pairs)
    return dict(mismatch_bytes=errors, paired_us=pairs, delta_us=delta, repeats=opts.repeats)


@torch.no_grad()
def main(opts):
    npu.set_device(int(os.environ["LOCAL_RANK"]))
    ascendc._LIBRARY = opts.reference.resolve()
    dist.init_process_group("hccl")
    results = {}
    try:
        if dist.get_world_size() != 8:
            raise ValueError("TP8 requires eight ranks")
        ctrl = dist.new_group(backend="gloo")
        win = UbMemWindowContext.create(dist.group.WORLD, ctrl, dist.get_rank())
        if win is None:
            raise RuntimeError("Unable to initialize TP8 peer windows")
        try:
            stream = npu.Stream()
            npu.set_stream_limit(stream, 32, 64)
            try:
                with npu.stream(stream):
                    layouts = ("split", "unsplit", "packed") if opts.layout == "all" else (opts.layout,)
                    for layout in layouts:
                        for name in LAYERS:
                            if not re.search(opts.only, name) or (layout == "packed" and "swa" in name):
                                continue
                            key = name if layout == "split" else f"{name}/{layout}"
                            if win.rank == 0:
                                print("start", key, flush=True)
                            results[key] = r = measure(opts, name, win, stream, ctrl, layout)
                            if win.rank == 0:
                                print(key, r["mismatch_bytes"], f"delta_us={r['delta_us']:+.6f}", flush=True)
                                opts.output.write_text(json.dumps(results, indent=2))
            finally:
                npu.reset_stream_limit(stream)
        finally:
            win.close()
    finally:
        dist.destroy_process_group()
    if not results:
        raise ValueError("No cases selected")
    return int(any(any(r["mismatch_bytes"].values()) or r["delta_us"] > 0 for r in results.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", choices=("split", "packed", "unsplit", "all"), default="split")
    parser.add_argument("--only", default=".")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=20)
    options = parser.parse_args()
    if options.reference.samefile(options.candidate):
        parser.error("Provide two different libraries")
    if min(options.pairs, options.repeats) < 1 or options.pairs % 2:
        parser.error("Use positive repeats and a positive even pair count")
    raise SystemExit(main(options))
