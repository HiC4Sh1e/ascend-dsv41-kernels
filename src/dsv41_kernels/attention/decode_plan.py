# SPDX-License-Identifier: Apache-2.0
"""B=1, T<=6 QLI and MLA plans, including the 28-Cube FA schedule."""

from collections.abc import Callable
from functools import cache

import torch

from .rope_rows import _launch

_LIMIT = 32768

# At each tile boundary the last partial query group can split once more.
# These are inclusive starts in original token coordinates, indexed by live Q.
# Both sets were checked at every length 0..32768 against the native planner.
_C1 = ((), (1,), (1,), (1, 2), (1, 3), (1, 2, 4), (1,))
_C2 = ((), (2,), (2,), (2,), (2,), (2, 3), (2, 4))


def representatives(ratio):
    width, offsets = (256, _C1) if ratio == 1 else (128, _C2)
    for live, starts in enumerate(offsets):
        yield live, 0
        for tile in range(0, _LIMIT, width):
            # Switching the candidate policy at 2048 * 8 precedes the
            # next tile's first token. Do not round this edge up.
            if ratio == 1 and live and tile == 16384:
                yield live, tile
            for offset in starts:
                yield live, tile + offset


@cache
def build_qli_table(
    device: torch.device,
    ratio: int,
    metadata_builder: Callable[..., torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the device ABI lookup table outside graph capture."""

    # Only populated before graph capture. Keep the device's own full ABI,
    # including reserved words, without exporting binary plans between hosts.
    keys = list(representatives(ratio))
    starts = torch.tensor([q * (_LIMIT + 1) + n for q, n in keys], dtype=torch.int32, device="cpu")
    index = (
        torch.searchsorted(
            starts, torch.arange(7 * (_LIMIT + 1), dtype=torch.int32, device="cpu"), right=True, out_int32=True
        )
        - 1
    )
    args = [[0, q, n // ratio, n % ratio] for q, n in keys]
    inputs = torch.tensor(args, dtype=torch.int32, device=device)
    plans = []
    for row in inputs.unbind():
        plans.append(
            metadata_builder(
                cu_seqlens_q=row[:2],
                seqused_k=row[2:3],
                cmp_residual_k=row[3:] if ratio == 2 else None,
                batch_size=1,
                max_seqlen_q=-1,
                max_seqlen_k=-1,
                num_heads_q=32,
                num_heads_k=1,
                head_dim=128,
                topk=512,
                mask_mode=3,
                cmp_ratio=ratio,
                layout_q="TND",
                layout_k="PA_BBND",
                candidate_topk_blocks=2048 if ratio == 1 else -1,
                candidate_block_size=8 if ratio == 1 else -1,
            )
        )
    return index.to(device), torch.stack(plans)


def copy_qli_plan(out, table, cu, lens, residual, full=None):
    """Copy the live QLI plan into caller-owned output and optional full-graph buffers."""
    _launch("qli_decode_plan", out, *table, cu, lens, residual, full)


def copy_qli_plan_pair(c1, c2):
    """Copy C1 and C2 in one launch using two `copy_qli_plan` argument tuples."""
    out1, table1, cu1, lens1, _, full1 = c1 if len(c1) == 6 else (*c1, None)
    out2, table2, cu2, lens2, residual2, full2 = c2 if len(c2) == 6 else (*c2, None)
    _launch(
        "paired_qli_decode_plan",
        out1,
        *table1,
        cu1,
        lens1,
        full1,
        out2,
        *table2,
        cu2,
        lens2,
        residual2,
        full2,
    )


@cache
def build_draft_table(
    device: torch.device,
    metadata_builder: Callable[..., torch.Tensor],
    steps: int = 5,
) -> torch.Tensor:
    """Build one SWA plan for each possible live prefix."""

    # One FA partition per row for 0..133 visible entries. The row's
    # request-relative offset still depends on the live prefix.
    lengths = torch.full((steps, 1), 128 + steps, dtype=torch.int32, device=device)
    empty = torch.zeros_like(lengths)
    cu = torch.tensor([[0, i] for i in range(steps + 1)], dtype=torch.int32, device=device)
    return torch.stack(
        [
            metadata_builder(
                lengths,
                empty,
                cu_seqlens_q=offsets,
                num_heads_q=8,
                num_heads_kv=1,
                head_dim=512,
                quant_mode=1,
                layout_q="TND",
                layout_kv="PA_BBND",
                has_ori_kv=True,
                has_cmp_kv=False,
            )
            for offsets in cu.unbind()
        ]
    )


def copy_draft_plan(out: torch.Tensor, table: torch.Tensor, cu: torch.Tensor) -> None:
    """Copy the live DSpark SWA plan from `build_draft_table` into `out`."""
    _launch("draft_swa_plan_t7" if table.shape[0] == 8 else "draft_swa_plan", out, table, cu)


def _cpu_plan(out, positions, lengths, seq_lens, query_start, ratio, packed):
    """Reference path for tests/npu/grid_mla.py --plans-only."""
    out.zero_()
    live = int(query_start[1])
    visible = [max(0, min(int(positions[r]) + 1, int(seq_lens[0]))) if r < live else 0 for r in range(6)]
    parts = [1] * 6
    if ratio:
        for row, end in enumerate(visible):
            tiles = (int(lengths[row]) + 127) // 128 + (min(512, end // ratio) + 127) // 128
            if tiles >= 3:
                parts[row] = tiles
                for lane in (0, 8):
                    start = 324 + 16 * row + lane
                    out[start : start + 8] = out.new_tensor([1, 0, row, row * 5, tiles, lane, 8, 0])
                out[900] += 2
    for core in range(28 if packed else 30):
        logical = core + int(packed and core >= 4) + int(packed and core >= 13)
        row, part = divmod(logical, 5)
        if part >= parts[row]:
            continue
        tail = part + 1 >= parts[row]
        join = bool(packed and ratio and core in (4, 13) and lengths[row - 1] > 0 and visible[row - 1] // ratio > 384)
        out[core * 9 : core * 9 + 9] = out.new_tensor(
            [1, 0, row - join, 4 if join else part, 0, row + tail, 0 if tail else part + 1, logical - join, 0]
        )


def _run_plan(out, positions, lengths, seq_lens, query_start, *, RATIO, PACKED):
    if out.device.type == "cpu":
        return _cpu_plan(out, positions, lengths, seq_lens, query_start, RATIO, PACKED)
    _launch(
        "decode_plan", out, positions, lengths, seq_lens, query_start, RATIO, PACKED, positions.dtype == torch.int64
    )


class _PlanGrid:
    """Keep the private fixed-grid API used by the stream quota test."""

    def __getitem__(self, grid):
        if grid != (4,):
            raise ValueError("The schedule requires four logical tiles")
        return _run_plan


_decode_plan_kernel = _PlanGrid()


def _pack_boundaries(plan):
    from .qsmla_n8 import _get_cube_core_num

    cores = _get_cube_core_num(plan.device)
    if cores < 28:
        raise ValueError("The six-row split plan needs at least 28 resident Cube cores")
    return cores < 30


def build_decode_plan(out, positions, lengths, seq_lens, query_start, ratio):
    _run_plan(out, positions, lengths, seq_lens, query_start, RATIO=ratio, PACKED=_pack_boundaries(out))


def build_five_decode_plans(plans, positions, lengths, seq_lens, query_start, pair):
    q1, table1, cu1, lens1, _, full1 = pair[1]
    q2, table2, cu2, lens2, rem, full2 = pair[2]
    _launch(
        "decode_five",
        plans[0],
        plans[1],
        plans[2],
        positions,
        lengths,
        seq_lens,
        query_start,
        q1,
        *table1,
        cu1,
        lens1,
        full1,
        q2,
        *table2,
        cu2,
        lens2,
        rem,
        full2,
        _pack_boundaries(plans[0]),
        positions.dtype == torch.int64,
    )


run_decode_plan = build_decode_plan
