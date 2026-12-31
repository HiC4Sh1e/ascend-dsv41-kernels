# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node=8 tests/npu/local_w4a8.py MODEL_DIR"""

import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch_npu as tn

from dsv41_kernels.moe.local_w4a8 import pack_local_w4a8, project, run_local_w4a8


def read_tensor(root, index, key):
    with (root / index[key]).open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        item = header[key]
        assert item["dtype"] in ("I8", "F8_E8M0")
        lo, hi = item["data_offsets"]
        f.seek(lo, 1)
        return torch.frombuffer(bytearray(f.read(hi - lo)), dtype=torch.uint8).view(item["shape"])


def weights(root, rank):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def shard(e, name, kind):
        key = f"layers.0.ffn.experts.{e}.{name}.{kind}"
        data = read_tensor(root, index, key)
        axis = 1 if name == "w2" else 0
        factor = (32 if kind == "scale" else 2) if axis else 1
        part = data.narrow(axis, rank * 288 // factor, 288 // factor)
        pad = (0, 32 // factor) if axis else (0, 0, 0, 32)
        return torch.nn.functional.pad(part, pad, value=127 if kind == "scale" else 0)

    return tuple(
        torch.stack([torch.cat([shard(e, name, kind) for name in names]) for e in range(6)])
        for names in (("w1", "w3"), ("w2",))
        for kind in ("weight", "scale")
    )


def cann(x, w, s):
    fp8, fp4 = torch.float8_e4m3fn, tn.float4_e2m1fn_x2
    q, sx = tn.npu_dynamic_mx_quant(x, dst_type=fp8)
    b = tn.npu_format_cast(w.view(torch.int8).npu(), 29, customize_dtype=fp8, input_dtype=fp4).T
    sw = s.reshape(len(s), -1, 2).npu().transpose(0, 1)
    return tn.npu_quant_matmul(
        q,
        b,
        sw,
        scale_dtype=tn.float8_e8m0fnu,
        pertoken_scale=sx,
        pertoken_scale_dtype=tn.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[0, 0, 32],
        x2_dtype=fp4,
    )


def compare(rank, m, stage, actual, expected):
    a, b = actual.cpu().contiguous(), expected.cpu().contiguous()
    diff = (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()
    print(rank, m, stage, "bytes", diff, "max", (a.float() - b.float()).abs().max().item(), flush=True)
    assert not diff and torch.isfinite(a).all()


def graph_bench(rank, m, x, act, routes, planes, args, up_gold, down_gold, expected):
    from dsv41_kernels._internal import ascendc
    from dsv41_kernels._internal.core_grid import stream_grid

    npu = torch.npu
    stream = npu.Stream()
    npu.synchronize()
    with npu.stream(stream):
        grid = stream_grid(stream)

        def bind(name, data, weights, n):
            q, sx = tn.npu_dynamic_mx_quant(data, dst_type=torch.float8_e4m3fn)
            y = data.new_empty((len(routes), n))
            fn = ascendc.program("local_w4a8_" + name, grid)
            inputs = (routes, q.view(torch.uint8), sx.view(torch.uint8).reshape(len(data), -1), *weights, y)

            def launch():
                fn(*inputs)
                return y

            return launch

        stages = (
            ("up", bind("up", x, planes[:2], 640), up_gold),
            ("down", bind("down", act, planes[2:], 5120), down_gold),
            ("chain", lambda: run_local_w4a8(*args), expected),
        )
        for name, launch, gold in stages:
            for _ in range(3):
                launch()
            stream.synchronize()
            graph = npu.NPUGraph()
            with npu.graph(graph, stream=stream):
                y = launch()
            y.fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            compare(rank, m, "graph_" + name, y, gold)
            samples = []
            for _ in range(7):
                a, b = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
                a.record()
                for _ in range(40):
                    graph.replay()
                b.record()
                stream.synchronize()
                samples.append(a.elapsed_time(b) * 1000 / 40)
            print(
                json.dumps(
                    dict(rank=rank, m=m, stage=name, cores=grid.num_aic, us=statistics.median(samples), samples=samples)
                ),
                flush=True,
            )
        stream.synchronize()


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.manual_seed(1200 + rank)
    w, s, v, t = weights(Path(sys.argv[1]), rank)
    planes = tuple(a.npu() for a in (*pack_local_w4a8(w, s, down=False), *pack_local_w4a8(v, t, down=True)))
    for m in (5, 7, 6, 8):
        topk = 3 if m % 2 else 6
        x = torch.randn(m, 5120, dtype=torch.bfloat16).npu()
        ids = (torch.arange(m)[:, None] + torch.arange(topk)) % 6
        prob = torch.rand(m, topk).softmax(1).npu()
        routes = ids.int().flatten().npu()
        sel = torch.arange(m)[:, None], ids
        up = torch.stack([cann(x, w[e], s[e]).cpu() for e in range(6)], 1)
        gate, val = up.npu().float().chunk(2, -1)
        mid = (torch.nn.functional.silu(gate.clamp_max(10)) * val.clamp(-10, 10)).bfloat16()
        down = torch.stack([cann(mid[:, e].contiguous(), v[e], t[e]).cpu() for e in range(6)], 1)
        print(rank, m, "reference_ready", flush=True)
        compare(rank, m, "up", project(routes, x, *planes[:2], down=False), up[sel].flatten(0, 1))
        act = mid.cpu()[sel].flatten(0, 1).npu()
        compare(rank, m, "down", project(routes, act, *planes[2:], down=True), down[sel].flatten(0, 1))
        expected = (down[sel].npu().float() * prob.unsqueeze(-1)).sum(1).bfloat16()
        args = x, ids.npu(), prob, planes
        compare(rank, m, "out", run_local_w4a8(*args), expected)
        graph_bench(rank, m, x, act, routes, planes, args, up[sel].flatten(0, 1), down[sel].flatten(0, 1), expected)
        for _ in range(5):
            run_local_w4a8(*args)
        events = [torch.npu.Event(enable_timing=True) for _ in range(31)]
        events[0].record()
        for ev in events[1:]:
            run_local_w4a8(*args)
            ev.record()
        torch.npu.synchronize()
        times = [a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:])]
        print(json.dumps(dict(rank=rank, m=m, us=statistics.median(times), samples=times)), flush=True)


if __name__ == "__main__":
    main()
