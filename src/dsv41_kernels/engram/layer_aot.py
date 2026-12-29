# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Six-row Engram projection and HC post with explicit weight storage."""

import torch

from .._internal.checks import check_device, check_tensor
from ..comm import UbMemWindowContext


def _compile_engram_post_mx(n=6):
    """Form native HcPost and WKV MX inputs on disjoint AIVs."""
    from .._internal import ascendc

    return ascendc.program("engram_post_mx" + ("_t8" if n == 8 else ""))


def _compile_engram_wkv(n=6):
    # One AIC owns 128 columns and keeps the accumulator for the full K.
    from .._internal import ascendc

    return ascendc.program("engram_wkv" + ("_t8" if n == 8 else ""))


def _compile_m10_quant(n=6):
    """Quantize all six local Engram rows using the native scale_alg=0 rounding points."""
    from .._internal import ascendc

    return ascendc.program("engram_m10_quant" + ("_t8" if n == 8 else ""))


def _compile_m10_wkv_nd(n=6):
    # One AIC owns 128 columns and keeps the accumulator for the full K.
    from .._internal import ascendc

    return ascendc.program("engram_m10_wkv_nd" + ("_t8" if n == 8 else ""))


def pack_wkv(weight: torch.Tensor) -> torch.Tensor:
    """Pack contiguous [3200,6144] E4M3 weights once per load, outside capture."""
    check_tensor(weight, (3200, 6144), torch.float8_e4m3fn)
    if weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("Pack Engram weights before capture")
    return weight.view(torch.uint8).view(25, 8, 16, 192, 32).permute(0, 3, 1, 2, 4).contiguous().view(-1)


def post_quantize(
    x: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return HC BF16 [6,4,5120], E4M3 [6,6144] and E8M0 bytes [6,96,2]."""
    n = x.shape[0]
    if n not in (6, 8):
        raise ValueError("Expected six or eight Engram rows")
    check_device(x, res, post, comb, rows)
    check_tensor(x, (n, 5120), torch.bfloat16)
    check_tensor(res, (n, 4, 5120), torch.bfloat16)
    check_tensor(post, (n, 4), torch.float32)
    check_tensor(comb, (n, 4, 4), torch.float32)
    check_tensor(rows, (n, 6144), torch.bfloat16)
    q = torch.empty_like(rows, dtype=torch.float8_e4m3fn)
    sf = torch.empty(n * 192, dtype=torch.uint8, device=rows.device)
    hidden = torch.empty_like(res)
    _compile_engram_post_mx(n)(x, res, post, comb, rows, hidden, q, sf)
    return hidden, q, sf.view(n, 96, 2)


def quantize_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous [6,6144] BF16 table rows with 32-element scale groups."""
    n = rows.shape[0]
    if n not in (6, 8):
        raise ValueError("Expected six or eight Engram rows")
    check_device(rows)
    check_tensor(rows, (n, 6144), torch.bfloat16)
    q = torch.empty((n, 6144), device=rows.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((n, 192), device=rows.device, dtype=torch.uint8)
    _compile_m10_quant(n)(rows.view(-1), q.view(-1), sf.view(-1))

    return q, sf


def project_wkv(
    q: torch.Tensor, scales: torch.Tensor, weight: torch.Tensor, weight_scales: torch.Tensor, *, packed: bool
) -> torch.Tensor:
    """Project MX activations to BF16 [6,3200] with ND or explicitly packed E4M3 weights."""
    n = q.shape[0]
    if n not in (6, 8):
        raise ValueError("Expected six or eight Engram rows")
    check_device(q, scales, weight, weight_scales)
    check_tensor(q, (n, 6144), torch.float8_e4m3fn)
    check_tensor(scales.view(n, 192), (n, 192), torch.uint8)
    check_tensor(weight_scales, (3200, 192), torch.uint8)
    if packed:
        check_tensor(weight, (3200 * 6144,), torch.uint8)
    else:
        check_tensor(weight, (3200, 6144), torch.float8_e4m3fn)
    program = _compile_engram_wkv(n) if packed else _compile_m10_wkv_nd(n)
    out = torch.empty((n, 3200), device=q.device, dtype=torch.bfloat16)
    program(q, scales.view(n, 192), weight.view(torch.uint8).view(-1), weight_scales, out)
    return out


def run_engram_layer_fused(
    rows: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    mask: torch.Tensor,
    ubmem_ctx: UbMemWindowContext,
    *,
    eps: float,
    packed: bool,
    hc_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    writeback: bool = False,
) -> torch.Tensor:
    """Project [6,6144] BF16 rows, gather eight shards and gate [6,4,5120] residuals.

    Supply (x, post, comb) to combine HC post and quantization. That path
    writes its private intermediate, leaving the original residual untouched.
    """
    from .gate import fused_engram_gate

    n = rows.shape[0]
    check_tensor(hidden, (n, 4, 5120), torch.bfloat16, contiguous=False)
    if hc_post is None:
        q, sf = quantize_rows(rows)
    else:
        x, post, comb = hc_post
        hidden, q, sf = post_quantize(x, hidden, post, comb, rows)
        writeback = True
    part = project_wkv(q, sf, weight, weight_scales, packed=packed)
    kv = ubmem_ctx.all_gather_last_dim_2d(part)
    return fused_engram_gate(hidden, kv, q_weight, k_weight, mask, eps, writeback=writeback)
