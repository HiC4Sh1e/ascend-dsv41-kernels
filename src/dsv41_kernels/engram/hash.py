# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Six-token rolling hashes with padded request endpoints."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.vector import index, launch


def _check_hash_inputs(ids, positions, qsl, valid, history, token_map, mult, primes, offsets, active):
    tokens = ids.numel()
    if tokens not in (6, 8):
        raise ValueError("Expected six or eight token IDs")
    rows = qsl.numel() - 1
    if rows < 1 or valid.numel() != 1 or active.numel() < tokens or primes.numel() != 48 or offsets.numel() != 48:
        raise ValueError("Expected at least one request, 48 hash heads and six mask entries")
    check_tensor(ids, (tokens,), torch.int32)
    check_tensor(positions, (tokens,), torch.int64)
    check_tensor(qsl, (rows + 1,), torch.int32)
    check_tensor(history, (rows, 3), torch.int32)
    check_tensor(valid, dtype=torch.int32)
    check_tensor(active, dtype=torch.bool)
    check_tensor(mult, (2, 4))
    for table in (token_map, primes, offsets):
        check_tensor(table)
    check_device(ids, positions, qsl, valid, history, token_map, mult, primes, offsets, active)
    return rows


def _history(
    ids, positions, qsl, valid, history, token_map, mult, primes, offsets, active, pad, image, image_pad, rows
):
    return (
        ids,
        positions,
        qsl,
        valid,
        history,
        *index(token_map),
        *index(mult),
        *index(primes),
        *index(offsets),
        active,
        pad,
        image,
        image_pad,
        rows,
    )


def run_engram_hash(
    ids: torch.Tensor,
    positions: torch.Tensor,
    qsl: torch.Tensor,
    valid: torch.Tensor,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    active: torch.Tensor,
    *,
    pad_id: int,
    image_id: int,
    image_pad_id: int,
    blocked_mask: bool = False,
) -> torch.Tensor:
    """Hash six int32 token IDs to [6,2,24] int32, writing the supplied bool mask.

    History is contiguous [requests,3] in reverse chronological order. Padded
    request boundaries and the valid token count stay on device during replay.
    """
    rows = _check_hash_inputs(ids, positions, qsl, valid, history, token_map, multipliers, primes, offsets, active)
    output = torch.empty((ids.numel(), 2, 24), device=ids.device, dtype=torch.int32)
    args = _history(
        ids,
        positions,
        qsl,
        valid,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        active,
        pad_id,
        image_id,
        image_pad_id,
        rows,
    )
    launch("engram_rolling_hash_t8" if ids.numel() == 8 else "engram_rolling_hash", *args, output, bool(blocked_mask))
    return output
