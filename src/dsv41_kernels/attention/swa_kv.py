# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SWA cache writers."""

from __future__ import annotations

import functools

import torch


def run_swa_kv_write(
    qkv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    eps: float,
) -> None:
    raise RuntimeError("No standalone AscendC AOT entry for run_swa_kv_write")


@functools.lru_cache(maxsize=2)
def _compiled_ctx3_write(int_slot, rows=6):
    from .._internal import ascendc

    return ascendc.program(("swa_ctx3_i32" if int_slot else "swa_ctx3_i64") + ("_t8" if rows == 8 else ""))


def run_ctx3_kv_write(
    kv: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    gammas: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    slots: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eps: float,
) -> None:
    """Publish BF16 [6, 3, 512] KV to the three packed A5 draft caches.

    All layers share full FP32 [capacity, 64] RoPE tables and epsilon.
    Each cache uses 128 rows of 544 bytes per page, with optional page pitch.
    """
    from .qkv_prelude import swa_cache_view_and_gap

    rows = positions.numel()
    if rows not in (6, 8) or kv.shape != (rows, 3, 512) or kv.dtype != torch.bfloat16 or not kv.is_contiguous():
        raise ValueError("CTX3 input must be contiguous BF16 [6, 3, 512]")
    if eps != 1e-20 or positions.shape != (rows,) or positions.dtype != torch.int64:
        raise ValueError("CTX3 requires six INT64 positions and epsilon 1e-20")
    if any(s.shape != (rows,) or s.dtype != slots[0].dtype for s in slots) or slots[0].dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("CTX3 requires three same-dtype, six-row slot vectors")
    views = tuple(swa_cache_view_and_gap(cache) for cache in caches)
    if any(view is None for view in views):
        raise ValueError("CTX3 requires packed A5 SWA caches")
    if any(x.device != kv.device or not x.is_contiguous() for x in (positions, cos, sin, *gammas, *slots)):
        raise ValueError("CTX3 tensor arguments must be contiguous on the KV device")
    pages, gaps = zip(*(view for view in views if view is not None), strict=True)
    _compiled_ctx3_write(slots[0].dtype == torch.int32, rows)(
        kv.view(3 * rows, 512),
        *gammas,
        cos.view(-1, 64),
        sin.view(-1, 64),
        positions,
        *slots,
        *pages,
        *gaps,
        eps,
    )
