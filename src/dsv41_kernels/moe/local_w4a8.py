# SPDX-License-Identifier: Apache-2.0
"""Local TP8 W4A8 projections for padded 288/320-channel shards."""

import torch

from .._internal import ascendc
from .._internal.core_grid import stream_grid


def pack_local_w4a8(weight, scale, *, down):
    """Convert checkpoint E2M1 bytes to K32 tiles and pre-bias E8M0 scales."""
    n, k, tile = (5120, 320, 160) if down else (640, 5120, 128)
    if weight.ndim != 3 or weight.shape[1:] != (n, k // 2) or scale.shape != (len(weight), n, k // 32):
        raise ValueError("Expected a padded TP8 W4A8 shard")
    if weight.element_size() != 1 or scale.element_size() != 1:
        raise TypeError("Expected byte-packed FP4 weights and E8M0 scales")
    e = len(weight)
    w = weight.view(torch.uint8).reshape(e, n // tile, tile, k // 32, 16)
    s = scale.view(torch.uint8).reshape(e, n // tile, tile, k // 64, 2)
    if s.max().item() > 248:
        raise ValueError("W4A8 scale +6 cannot be represented in E8M0")
    return (w.transpose(2, 3).contiguous().view(e, -1),
            (s + 6).transpose(2, 3).contiguous().view(e, -1))


def project(ids, x, w, sw, *, down):
    import torch_npu

    q, sx = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    y = x.new_zeros((ids.numel(), 5120 if down else 640))
    grid = stream_grid(torch.npu.current_stream())
    fn = ascendc.program("local_w4a8_down" if down else "local_w4a8_up", grid)
    fn(ids, q.view(torch.uint8), sx.view(torch.uint8).reshape(len(x), -1), w, sw, y)
    return y


def run_local_w4a8(x, ids, probabilities, planes):
    """Run top-3 draft or top-6 verify, with FP32 routing and BF16 output."""
    m = len(x)
    topk = 3 if m in (5, 7) else 6
    if m not in (5, 6, 7, 8) or x.shape != (m, 5120) or x.dtype != torch.bfloat16:
        raise ValueError("Expected 5/7 draft or 6/8 verify rows of BF16 activations")
    if ids.shape != (m, topk) or ids.shape != probabilities.shape or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Unexpected W4A8 routing layout")
    if len(planes) != 4 or len({len(t) for t in planes}) != 1:
        raise ValueError("Inconsistent W4A8 expert count")
    routes = ids.to(torch.int32).reshape(-1).contiguous()
    gate, value = project(routes, x, *planes[:2], down=False).float().chunk(2, dim=-1)
    mid = (torch.nn.functional.silu(gate.clamp_max(10)) * value.clamp(-10, 10)).bfloat16()
    out = project(routes, mid, *planes[2:], down=True).view(m, topk, 5120)
    return (out.float() * probabilities.float().unsqueeze(-1)).sum(1).bfloat16()
