# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Six-row context projection with optional fused TP8 FC and private gather."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import CoreGrid, stream_grid
from ..comm import UbMemWindowContext


def _compile_fc_context(grid: CoreGrid, rows=6):
    from .._internal import ascendc

    return ascendc.program("draft_fc_context" + ("_t8" if rows == 8 else ""), grid)


def _compile_m10_context(grid: CoreGrid, rows=6):
    """Normalize the six context rows and project their KV in one mixed kernel."""
    from .._internal import ascendc

    return ascendc.program("draft_m10_context" + ("_t8" if rows == 8 else ""), grid)


def pack_draft_fc(weight: torch.Tensor) -> torch.Tensor:
    """Pack local [640,15360] E4M3 ND rows into the FC kernel's K-tiled order."""
    check_tensor(weight, (640, 15360), torch.float8_e4m3fn)
    if weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("Pack context weights before capture")
    return weight.view(torch.uint8).view(20, 32, 24, 20, 32).permute(0, 2, 3, 1, 4).contiguous().view(-1)


def run_draft_context_fused(
    x: torch.Tensor,
    gamma: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    normalized: torch.Tensor,
    kv: torch.Tensor,
    *,
    eps: float = 1e-20,
    fc_packed: torch.Tensor | None = None,
    fc_scales: torch.Tensor | None = None,
    ubmem_ctx: UbMemWindowContext | None = None,
) -> None:
    """Write normalized [6,5120] and three KV heads [6,1536] to BF16 output buffers.

    For local context, pass six 5120-wide BF16 rows. The fused TP8 variant
    uses 15360-wide rows, prepacked FC weights and the private tagged inbox.
    Both consume contiguous ND [1536,5120] MX weights and E8M0 scale bytes.
    """
    check_device(x, gamma, weight, weight_scales, normalized, kv, fc_packed, fc_scales)
    check_tensor(gamma, (5120,), torch.bfloat16)
    check_tensor(weight, (1536, 5120), torch.float8_e4m3fn)
    check_tensor(weight_scales.view(1536, 160), (1536, 160), torch.uint8)
    rows = x.shape[0]
    if rows not in (6, 8):
        raise ValueError("Expected six or eight context rows")
    check_tensor(normalized, (rows, 5120), torch.bfloat16)
    check_tensor(kv, (rows, 1536), torch.bfloat16)
    grid = stream_grid(torch.npu.current_stream(x.device))
    cw = weight.view(torch.uint8).view(-1)
    cws = weight_scales.view(-1)
    cq = x.new_empty((rows * 5120,), dtype=torch.float8_e4m3fn)
    cs = x.new_empty((rows * 160,), dtype=torch.uint8)
    if fc_packed is None and fc_scales is None and ubmem_ctx is None:
        check_tensor(x, (rows, 5120), torch.bfloat16)
        _compile_m10_context(grid, rows)(x.view(-1), gamma, normalized.view(-1), eps, cq, cs, cw, cws, kv)
        return
    if fc_packed is None or fc_scales is None or ubmem_ctx is None:
        raise ValueError("Fused context requires FC weights, scales and TP8 context together")
    from ..moe.mxfp8_linear import run_mxfp8_odd_k_linear

    check_tensor(x, (rows, 15360), torch.bfloat16)
    check_tensor(fc_packed, (640 * 15360,), torch.uint8)
    check_tensor(fc_scales.view(640, 480), (640, 480), torch.uint8)
    inbox = ubmem_ctx.private_window()
    program = _compile_fc_context(grid, rows)
    q, sf, _ = run_mxfp8_odd_k_linear(x)
    part = x.new_empty((rows, 640))
    agg = x.new_empty((rows * 5120,))
    ubmem_ctx.prepare_launch(x, aic=grid.context_blocks, aiv=2 * grid.context_blocks)
    program(
        q,
        sf.view(rows, 480),
        fc_packed,
        fc_scales.view(640, 480),
        part,
        agg,
        inbox,
        ubmem_ctx.rank,
        gamma,
        normalized.view(-1),
        eps,
        cq,
        cs,
        cw,
        cws,
        kv,
    )
