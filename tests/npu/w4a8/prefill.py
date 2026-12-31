# SPDX-License-Identifier: Apache-2.0
"""Each device tests two complementary real shards at four group lengths."""

import json
import sys
from pathlib import Path

import torch
import torch_npu as tn
from rotated import FP8, pack, project, read_tensor

from dsv41_kernels.moe.prefill_w4a8 import grouped


def test_group(root, index, rank):
    first = 9 * (rank // 2) + 4 * (rank % 2)
    banks = []
    for eid in (rank, rank + 8):

        def load(name, kind, eid=eid):
            return read_tensor(root, index, f"layers.0.ffn.experts.{eid}.{name}.{kind}")

        up = [
            torch.stack([load(name, kind).reshape(36, 64, -1)[first : first + 5] for name in ("w1", "w3")], 1).reshape(
                640, -1
            )
            for kind in ("weight", "scale")
        ]
        down = [
            load("w2", kind).reshape(5120, 36, -1)[:, first : first + 5].reshape(5120, -1)
            for kind in ("weight", "scale")
        ]
        banks.append((up, down))
    planes = [torch.cat(t) for t in zip(*[(*pack(*up, 128), *pack(*down, 160)) for up, down in banks])]
    errors = 0
    for rows in (1, 6, 16, 33):
        x = torch.randn(rows * 2, 5120, dtype=torch.bfloat16).npu()
        p = torch.rand(rows * 2).npu()
        ends = torch.tensor([0, rows] + [rows * 2] * 383, dtype=torch.int32).npu()
        q, sx = tn.npu_dynamic_mx_quant(x, dst_type=FP8)
        got = grouped(q, sx, ends, p, planes, rank).bfloat16()
        for i, (up, down) in enumerate(banks):
            sl = slice(i * rows, (i + 1) * rows)
            n = [5, 4, 4, 5][(rank ^ (i * 2)) % 4]
            start = int(rank % 2 and n == 4)
            live = slice(start, start + n)
            gu = project(x[sl], *(a.reshape(5, 128, -1)[live].flatten(0, 1) for a in up))
            g, u = gu.float().view(rows, n, 128).chunk(2, -1)
            mid = torch.nn.functional.silu(g.clamp_max(10)) * u.clamp(-10, 10) * p[sl, None, None]
            ref = project(mid.flatten(1).bfloat16(), *(a.reshape(5120, 5, -1)[:, live].flatten(1) for a in down))
            err = int((ref != got[sl]).sum())
            print(json.dumps(dict(rank=rank, rows=rows, n=n, errors=err)), flush=True)
            errors += err
    assert errors == 0, errors


if __name__ == "__main__":
    root, device = Path(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(2)
    torch.npu.set_device(device)
    torch.manual_seed(66 + device)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    test_group(root, index, device)
