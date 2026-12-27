# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram request history and graph-safe cache slot masking."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.vector import index, launch


def run_engram_state_update(
    slots: torch.Tensor,
    groups: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    replay_start: torch.Tensor,
    *,
    num_reqs: int,
    replay_window: int,
    pad_slot_id: int,
) -> None:
    """Invalidate replayed slots in place in a [groups,tokens] unit-column-stride view."""
    if not num_reqs or replay_window <= 0 or not groups.numel():
        return
    if (
        num_reqs < 0
        or slots.ndim != 2
        or slots.stride(1) != 1
        or query_start_loc.numel() < num_reqs + 1
        or replay_start.numel() < num_reqs
    ):
        raise ValueError("Invalid slot or request capacity")
    check_device(slots, groups, query_start_loc, positions, replay_start)
    for tensor in (groups, query_start_loc, positions, replay_start):
        check_tensor(tensor)
    launch(
        "engram_replay",
        *index(slots),
        *index(groups),
        *index(query_start_loc),
        *index(positions),
        *index(replay_start),
        slots.stride(0),
        groups.numel(),
        replay_window,
        pad_slot_id,
        num_reqs,
    )


def gather_lookback(
    history: torch.Tensor,
    idx_mapping: torch.Tensor,
    computed: torch.Tensor,
    all_token_ids: torch.Tensor,
    *,
    num_reqs: int,
    query: torch.Tensor | None = None,
    graph_query: torch.Tensor | None = None,
    valid_count: torch.Tensor | None = None,
    num_tokens: int = 0,
) -> None:
    """Write reversed int32 history [capacity,depth] and optional padded graph metadata."""
    check_tensor(history, dtype=torch.int32)
    capacity, depth = history.shape
    if (
        not 0 <= num_reqs <= capacity
        or min(capacity, depth) <= 0
        or idx_mapping.numel() < num_reqs
        or all_token_ids.ndim != 2
        or all_token_ids.stride(1) != 1
    ):
        raise ValueError("Invalid history capacity or token table stride")
    if any(x is not None for x in (query, graph_query, valid_count)):
        if (
            query is None
            or graph_query is None
            or valid_count is None
            or query.numel() < num_reqs + 1
            or graph_query.numel() < capacity + 1
            or valid_count.numel() != 1
        ):
            raise ValueError("Incomplete graph history metadata")
    check_device(history, idx_mapping, computed, all_token_ids, query, graph_query, valid_count)
    for tensor in (idx_mapping, computed, query, graph_query, valid_count):
        if tensor is not None:
            check_tensor(tensor)
    launch(
        "engram_lookback",
        history,
        *index(idx_mapping),
        *index(computed),
        *index(all_token_ids),
        *index(query),
        *index(graph_query),
        *index(valid_count),
        all_token_ids.stride(0),
        num_reqs,
        capacity,
        depth,
        num_tokens,
    )
