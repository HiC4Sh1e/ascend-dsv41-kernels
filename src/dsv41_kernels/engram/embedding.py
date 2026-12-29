# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two local Engram table shards, with an optional TP8 gather."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.vector import launch
from ..comm import UbMemWindowContext
from .hash import _check_hash_inputs, _history


def _tables(ref, w0, s0, w1, s1, lo0, lo1, head):
    if not 0 <= head <= 21 or w0.dtype != w1.dtype or s0.dtype != s1.dtype:
        raise ValueError("Expected three consecutive heads with matching table encodings")
    check_device(ref, w0, w1, s0, s1)
    if (w0.dtype, s0.dtype) not in ((torch.float8_e4m3fn, torch.uint8), (torch.int8, torch.float32)):
        raise TypeError("Expected E4M3/E8M0 or INT8/FP32 tables")
    for w, s in ((w0, s0), (w1, s1)):
        if w.ndim != 2 or w.shape[0] == 0:
            raise ValueError("Each Engram shard must have a nonempty row dimension")
        check_tensor(w, (w.shape[0], 256))
        check_tensor(s, (w.shape[0], 8))
    return (w0, s0, lo0, lo0 + w0.shape[0], w1, s1, lo1, lo1 + w1.shape[0]), w0.dtype == torch.float8_e4m3fn


def lookup_pair(
    hashes: torch.Tensor,
    w0: torch.Tensor,
    s0: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    *,
    start0: int,
    start1: int,
    head: int,
) -> torch.Tensor:
    """Map [6,2,24] int32 hashes to contiguous local BF16 [12,3,256] in layer order."""
    tokens = hashes.shape[0]
    if tokens not in (6, 8):
        raise ValueError("Expected six or eight Engram rows")
    check_tensor(hashes, (tokens, 2, 24), torch.int32)
    args, mx = _tables(hashes, w0, s0, w1, s1, start0, start1, head)
    dst = torch.empty((2 * tokens, 3, 256), device=hashes.device, dtype=torch.bfloat16)
    launch("engram_lookup_t8" if tokens == 8 else "engram_lookup", *args, dst, head, mx, hashes)
    return dst


def run_engram_hash_and_lookup(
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
    w0: torch.Tensor,
    s0: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    *,
    start0: int,
    start1: int,
    head: int,
    pad_id: int,
    image_id: int,
    image_pad_id: int,
    ubmem_ctx: UbMemWindowContext | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute both six-row BF16 tables with one launch and update active in place.

    Each shard supplies three 256-wide heads. Pass a TP8 context to gather
    24 heads per token. The four request slots include padded graph entries.
    """
    rows = _check_hash_inputs(ids, positions, qsl, valid, history, token_map, multipliers, primes, offsets, active)
    if rows != 4:
        raise ValueError("Fused dual-table lookup requires four padded request slots")
    args, mx = _tables(ids, w0, s0, w1, s1, start0, start1, head)
    tokens = ids.numel()
    local = torch.empty((2 * tokens, 3, 256), device=ids.device, dtype=torch.bfloat16)
    inputs = _history(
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
    launch("engram_hash_lookup_t8" if tokens == 8 else "engram_hash_lookup", *inputs, *args, local, head, mx)
    output = ubmem_ctx.all_gather_dim(local, dim=1) if ubmem_ctx is not None else local
    return output[:tokens], output[tokens:]
