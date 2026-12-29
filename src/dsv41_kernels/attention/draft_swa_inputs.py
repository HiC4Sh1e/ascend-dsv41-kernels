# SPDX-License-Identifier: Apache-2.0
"""Fused slot coordinates, RoPE rows, and DSpark SWA visibility."""

import torch

from .rope_rows import _launch


def run_draft_swa_inputs5(
    slots: torch.Tensor,
    cu: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    coordinates: torch.Tensor,
    flat_slots: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    cos0: torch.Tensor,
    sin0: torch.Tensor,
    cos1: torch.Tensor,
    sin1: torch.Tensor,
    out_cos0: torch.Tensor,
    out_sin0: torch.Tensor,
    out_cos1: torch.Tensor,
    out_sin1: torch.Tensor,
    *,
    page_size: int,
) -> None:
    """Publish five rows of device metadata in one launch.

    Slots and positions are contiguous five-row vectors, CU is INT32 with
    two entries, and SWA output has 256 index slots per row. RoPE tables
    contain 64 FP32 elements per position, and outputs are [5, 64].
    """
    if page_size <= 0 or slots.shape not in ((5,), (7,)) or positions.shape != slots.shape:
        raise ValueError("DSpark SWA input publication requires five rows and a positive page size")
    if cos0.ndim != 2 or cos0.shape[1] != 64 or not (cos0.shape == sin0.shape == cos1.shape == sin1.shape):
        raise ValueError("The two RoPE pairs must share the [positions, 64] layout")
    if any(x.dtype not in (torch.int32, torch.int64) for x in (positions, slots)):
        raise ValueError("Expected int32 or int64 slots and positions")
    if (
        any(x.dtype != torch.int32 for x in (cu, seq_lens, coordinates, indices, lengths))
        or flat_slots.dtype != torch.int64
    ):
        raise ValueError("Expected int32 metadata and int64 flat slots")
    if any(x.dtype != torch.float32 for x in (cos0, sin0, cos1, sin1, out_cos0, out_sin0, out_cos1, out_sin1)):
        raise ValueError("Expected float32 RoPE tables and rows")
    _launch(
        "draft_swa_inputs7" if slots.numel() == 7 else "draft_swa_inputs5",
        slots,
        cu,
        positions,
        seq_lens,
        coordinates,
        flat_slots,
        indices,
        lengths,
        cos0,
        sin0,
        cos1,
        sin1,
        out_cos0,
        out_sin0,
        out_cos1,
        out_sin1,
        page_size,
        cos0.shape[0],
        slots.dtype == torch.int64,
        positions.dtype == torch.int64,
    )
