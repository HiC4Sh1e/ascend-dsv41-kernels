# SPDX-License-Identifier: Apache-2.0
"""Fused attention metadata and Engram history publication."""

import torch

from .rope_rows import _launch


def run_opt41_attn_meta(
    *kernel_args: torch.Tensor | int | bool | None,
    num_tokens: int,
    num_history_requests: int,
    num_packed_rows: int,
    **specialization: int | bool,
) -> None:
    """Launch for six target rows plus the history and packed-slot programs.

    The caller owns descriptor construction and the lifetime of every
    tensor referenced by a packed-slot descriptor during replay.
    """
    if num_tokens not in (6, 8) or not 0 <= num_history_requests <= 256 or num_packed_rows < 0:
        raise ValueError("Invalid fused target metadata geometry")
    # Keep the capture-time positional contract emitted by build_opt41_replay_plan.
    # Disabled features may use dst as a placeholder. Never infer them from pointer truth.
    buffers, strides = kernel_args[:32], kernel_args[36:]
    requests, depth, _, graph = kernel_args[32:36]
    if requests != num_history_requests or len(strides) != 9:
        raise ValueError("Inconsistent OPT-41 replay arguments")
    positions = buffers[5]
    if positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("OPT-41 positions must be INT32 or INT64")
    _launch(
        "opt41_attn_meta_t8" if num_tokens == 8 else "opt41_attn_meta",
        *buffers,
        requests,
        depth,
        graph,
        *strides,
        num_packed_rows,
        specialization["HAS_C2_LENS"],
        specialization["HAS_C2_RING"],
        specialization["ROPE_N"] if specialization["HAS_ROPE"] else 0,
        specialization["WINDOW_SIZE"] if specialization["HAS_SWA_WIN"] else 0,
        specialization["SLOTS_ARE_INT32"],
        positions.dtype == torch.int32,
    )
