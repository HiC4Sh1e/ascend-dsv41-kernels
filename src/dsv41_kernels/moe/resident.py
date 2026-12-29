# SPDX-License-Identifier: Apache-2.0
"""Resident Verify's overlapping TP8 shards for decode and prefill."""

import torch
import torch.distributed as dist

from .._internal.core_grid import stream_grid
from .prefill import run_prefill
from .tp8_fp4_runner import FP4MoEWeights


def _expand(plane, rank, down, scale, group):
    # Each pair covers 576 channels. Both sides need the central 64 because
    # the owner of tile four changes with the active expert slot.
    data = plane.detach().view(torch.uint8)
    n = data.size(0)
    units = (1 if scale else 16) if down else 32
    rows = data.view(n, 5120 if down else 2, 10 * units, -1)
    live = rows[:, :, : 9 * units]
    offset = 0 if rank % 2 else 8 * units
    send = live[:, :, offset : offset + units].contiguous().cpu()
    recv = torch.empty_like(send)
    peer = dist.get_global_rank(group, rank ^ 1)
    request = dist.irecv(recv, src=peer, group=group)
    dist.send(send, dst=peer, group=group)
    request.wait()
    peer_plane = recv.to(plane.device)
    parts = (peer_plane, live) if rank % 2 else (live, peer_plane)
    joined = torch.cat(parts, dim=2)
    if down:
        return joined.view(n, 5120, -1)
    return joined.view(n, 2, 5, 64, -1).transpose(1, 2).contiguous().view(n, 640, -1)


def pack_resident(planes, rank, group):
    """Collectively replace four raw 320-wide checkpoint planes before capture."""
    if dist.get_world_size(group) != 8 or dist.get_rank(group) != rank:
        raise ValueError("Resident sharding requires an ordered TP8 control group")
    shapes = [(384, 640, 2560), (384, 640, 160), (384, 5120, 160), (384, 5120, 10)]
    if any(x.element_size() != 1 or tuple(x.shape) != shape for x, shape in zip(planes, shapes, strict=True)):
        raise ValueError("Expected a 384-expert TP8 checkpoint shard with 320 physical channels")
    packed = []
    for i, plane in enumerate(planes):
        block = 128 if i < 2 else 160
        x = _expand(plane, rank, i >= 2, i % 2, group)
        if i % 2:
            x = x.view(-1, block // 16, 16, x.size(-1) // 2, 2).transpose(2, 3)
        else:
            x = x.view(-1, block, x.size(-1) // 32, 32).transpose(1, 2)
        packed.append(x.contiguous().view(-1))
    return tuple(packed)


def resident_prefill(hidden, ids, probabilities, planes, rank):
    """Use the paired-rank layout directly, including partial six-token groups."""
    grid = stream_grid(torch.npu.current_stream())
    return run_prefill(hidden.contiguous(), ids, probabilities, FP4MoEWeights(*planes), 1.0, grid.num_aic, rank=rank)
