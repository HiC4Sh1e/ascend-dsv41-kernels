# SPDX-License-Identifier: Apache-2.0
"""Six- and eight-row MXFP8 draft projection and context linear."""

import torch

from .._internal.core_grid import CoreGrid, stream_grid


def compile_mxfp8_linear(width, rows=6):
    return _compile_mxfp8_linear(width, stream_grid(torch.npu.current_stream()), rows)


def _compile_mxfp8_linear(width: int, grid: CoreGrid, rows=6):
    """Keep the 60 logical quantization stripes independent of the resident grid."""
    from .._internal import ascendc

    if rows not in (6, 8):
        raise ValueError("Expected six or eight context rows")
    return ascendc.program(f"mxfp8_lin_{width}" + ("_t8" if rows == 8 else ""), grid)


def run_mxfp8_odd_k_linear(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize [M, 15360] or fuse [M, 5120] with the context projection.

    Context weights and scale views are contiguous expert-free ND rows
    [1536, 5120] FP8 and [1536, 80, 2] UINT8, respectively.
    """
    if x.ndim != 2 or x.shape[0] not in (6, 8) or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("MXFP8 linear requires a contiguous six- or eight-row BF16 input")
    width = x.shape[1]
    if width not in (5120, 15360):
        raise ValueError("Unsupported draft projection width")
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((x.shape[0], width // 64, 2), dtype=torch.uint8, device=x.device)
    program = compile_mxfp8_linear(width, x.shape[0])
    if width == 15360:
        program(x.view(-1), q.view(-1), scales.view(-1))
        return q, scales, None
    if (
        weight is None
        or weight_scale is None
        or weight.shape != (1536, 5120)
        or weight_scale.shape != (1536, 80, 2)
        or weight.dtype != torch.float8_e4m3fn
        or weight_scale.dtype != torch.uint8
        or weight.device != x.device
        or weight_scale.device != x.device
        or not weight.is_contiguous()
        or not weight_scale.is_contiguous()
    ):
        raise ValueError("Provide context weight and scale in contiguous ND order")
    out = torch.empty((x.shape[0], 1536), dtype=torch.bfloat16, device=x.device)
    program(x.view(-1), q.view(-1), scales.view(-1), weight.view(torch.uint8).view(-1), weight_scale.view(-1), out)
    return q, scales, out
