# SPDX-License-Identifier: Apache-2.0
"""In-place 8-rank QLI-CP8 V2 (L2/8/14 C2 Source + L20 C1 Candidate Source).

V2 upgrades over V1:
- Pure 6-instruction SIMD 128->16 block-max inside L20 hot tile loop (zero SIMT
  switch / zero pipe barrier per tile) + score_ring_depth=4.
- Zero-stall single-vf radix _rank + UB flag-bitmap ascending compaction across
  CP=1, Phase 2 local Top-512, and Phase 4 global Token Top-512 & Block Top-2048
  (zero PIPE.V->PIPE.S scalar stalls).
- Exact CANN partial-tail-block promotion (eff % 8 != 0 -> last block priority
  0xFFFF) for 2048/2048 exact parity with CANN quant_lightning_indexer.
"""

import functools
from dataclasses import dataclass

import torch

try:
    from .._internal.core_grid import SUPPORTED_AIC, TRACK_F_GRID, CoreGrid, stream_grid
except ImportError:
    SUPPORTED_AIC = (28, 32, 36)

    @dataclass(frozen=True, slots=True)
    class CoreGrid:
        num_aic: int
        num_aiv: int

    TRACK_F_GRID = CoreGrid(32, 64)

    def stream_grid(stream, requested: CoreGrid | None = None) -> CoreGrid:
        quota = torch.npu.get_stream_limit(stream)
        cubes, vectors = quota["cube_core_num"], quota["vector_core_num"]
        grids = tuple(CoreGrid(n, n * 2) for n in reversed(SUPPORTED_AIC))
        for g in grids if requested is None else (requested,):
            if cubes >= g.num_aic and vectors >= g.num_aiv:
                return g
        raise RuntimeError(f"Insufficient MIX stream quota {cubes}/{vectors}")


from .._internal.sync_contract import (
    QLI_CP8_ARRIVE_READY,
    QLI_CP8_DONE_READY,
    QLI_CP8_PUB_READY,
    QLI_CP8_SCORE_READY,
)
from ..comm.config import (
    CACHE_LINE_BYTES,
    SLOT_BYTES,
    WINDOW_BYTES,
    WORLD_SIZE,
)

TOKEN_TOPK = 512
CANDIDATE_TOPK_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8
TILE_KEYS = 128
TILE_BLOCKS = TILE_KEYS // CANDIDATE_BLOCK_SIZE  # 16

CHUNK_TOKENS = 16384
MAX_LOCAL_TOKENS = 131072
MAX_LOCAL_BLOCKS = 16640
MAX_MERGED_TOKENS = WORLD_SIZE * TOKEN_TOPK  # 4096
MAX_MERGED_BLOCKS = 16640

DEFAULT_C2_CP8_THRESHOLD = 4096
DEFAULT_C1_CP8_THRESHOLD = 4096

TOKEN_KEYS_BYTES = TOKEN_TOPK * 2  # 1024 B
TOKEN_OFFS_BYTES = TOKEN_TOPK * 4  # 2048 B (int32 local offsets up to 131,072)
TOKEN_ROW_BYTES = TOKEN_KEYS_BYTES + TOKEN_OFFS_BYTES  # 3072 B
BLOCK_KEYS_BYTES = CANDIDATE_TOPK_BLOCKS * 2  # 4096 B
BLOCK_OFFS_BYTES = CANDIDATE_TOPK_BLOCKS * 2  # 4096 B
BLOCK_ROW_MAX_BYTES = BLOCK_KEYS_BYTES + BLOCK_OFFS_BYTES  # 8192 B (fits 6x8KB=48KB << 512KB SLOT_BYTES)

_SYNC_SCORE_READY = QLI_CP8_SCORE_READY
_SYNC_PUB_READY = QLI_CP8_PUB_READY
_SYNC_ARRIVE_READY = QLI_CP8_ARRIVE_READY
_SYNC_DONE_READY = QLI_CP8_DONE_READY

_CACHE_NOTALLOC_KEEP = 4
_DMA_EVENT_ID = 5
_POLL_PAUSE_CYCLES = 8
_LINE_WORDS = CACHE_LINE_BYTES // 8
_ROW_WORDS = WORLD_SIZE * _LINE_WORDS


@dataclass(frozen=True, slots=True)
class QliCp8Workspace:
    """Caller-owned device scratch buffers for QLI-CP8 (graph-capture safe)."""

    local_scores: torch.Tensor
    local_block_scores: torch.Tensor
    dummy_cand_out: torch.Tensor
    dummy_cand_lengths: torch.Tensor
    zero_residual: torch.Tensor


def allocate_qli_cp8_workspace(
    rows: int,
    device: torch.device | str,
    *,
    max_local_tokens: int = MAX_LOCAL_TOKENS,
) -> QliCp8Workspace:
    if rows not in (6, 7):
        raise ValueError(f"QLI-CP8 supports 6 or 7 decode rows, got {rows}")
    if max_local_tokens <= 0 or max_local_tokens % 256 != 0 or max_local_tokens > MAX_LOCAL_TOKENS:
        raise ValueError(f"max_local_tokens must be a multiple of 256 in (0, {MAX_LOCAL_TOKENS}]")
    local_scores = torch.empty((rows, max_local_tokens), dtype=torch.uint16, device=device)
    local_block_scores = torch.empty(
        (rows, max_local_tokens // CANDIDATE_BLOCK_SIZE), dtype=torch.uint16, device=device
    )
    dummy_cand_out = torch.empty((rows, CANDIDATE_TOPK_BLOCKS), dtype=torch.int32, device=device)
    dummy_cand_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
    zero_residual = torch.zeros((1,), dtype=torch.int32, device=device)
    return QliCp8Workspace(
        local_scores=local_scores,
        local_block_scores=local_block_scores,
        dummy_cand_out=dummy_cand_out,
        dummy_cand_lengths=dummy_cand_lengths,
        zero_residual=zero_residual,
    )


def rank_tile_range(num_tiles: int, rank: int, world_size: int = WORLD_SIZE) -> tuple[int, int]:
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    return (num_tiles * rank) // world_size, (num_tiles * (rank + 1)) // world_size


def ubmem_payload_bytes(rows: int, candidate_source: bool) -> int:
    return rows * TOKEN_ROW_BYTES + (rows * BLOCK_ROW_MAX_BYTES if candidate_source else 0)


def bf16_to_order_key(scores_bf16: torch.Tensor) -> torch.Tensor:
    z = scores_bf16.to(torch.bfloat16) + torch.tensor(0.0, dtype=torch.bfloat16, device=scores_bf16.device)
    bits = z.view(torch.uint16).to(torch.int32)
    hi = bits ^ 0x8000
    lo = bits ^ 0xFFFF
    return torch.where(bits < 0x8000, hi, lo).to(torch.uint16)


def _exact_topk_order_keys(keys_u16: torch.Tensor, valid_count: int, k: int):
    n = min(valid_count, keys_u16.numel())
    out_idx = torch.full((k,), -1, dtype=torch.int32)
    out_keys = torch.zeros((k,), dtype=torch.uint16)
    if n <= 0:
        return out_idx, out_keys, 0
    if n <= k:
        idx = torch.arange(n, dtype=torch.int32)
        out_idx[:n] = idx
        out_keys[:n] = keys_u16[:n]
        return out_idx, out_keys, n
    vals = keys_u16[:n].to(torch.int64)
    order = torch.argsort(vals, descending=True, stable=True)[:k]
    chosen, _ = torch.sort(order)
    out_idx[:k] = chosen.to(torch.int32)
    out_keys[:k] = keys_u16[chosen]
    return out_idx, out_keys, k


def effective_row_limit(row: int, pos_row: int, size: int, live: int, residual: int, ratio: int) -> int:
    if row >= live or size <= 0:
        return 0
    if ratio == 2:
        seen = (size * 2 + residual - live + row + 1) // 2
        limit = max(0, min((pos_row + 1) // 2, size))
        return max(0, min(seen, limit))
    seen = size - live + row + 1
    return max(0, min(pos_row + 1, seen))


def reference_qli_cp1(
    order_keys: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    topk: int = TOKEN_TOPK,
    candidate_topk_blocks: int = CANDIDATE_TOPK_BLOCKS,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
):
    rows = order_keys.shape[0]
    size = int(used.item())
    live = int(cu[1].item())
    res = int(residual.item()) if ratio == 2 else 0
    out = torch.full((rows, topk), -1, dtype=torch.int32)
    lens = torch.zeros((rows,), dtype=torch.int32)
    cand_out = torch.full((rows, candidate_topk_blocks), -1, dtype=torch.int32) if candidate_source else None
    cand_lens = torch.zeros((rows,), dtype=torch.int32) if candidate_source else None

    for r in range(rows):
        eff = effective_row_limit(r, int(positions[r].item()), size, live, res, ratio)
        if size <= topk or r >= live:
            cnt = min(eff, topk) if r < live else 0
            if cnt > 0:
                out[r, :cnt] = torch.arange(cnt, dtype=torch.int32)
            lens[r] = cnt
            if candidate_source:
                bcnt = (
                    min((eff + candidate_block_size - 1) // candidate_block_size, candidate_topk_blocks)
                    if r < live
                    else 0
                )
                if bcnt > 0:
                    cand_out[r, :bcnt] = torch.arange(bcnt, dtype=torch.int32)
                cand_lens[r] = bcnt
            continue
        idx, _, cnt = _exact_topk_order_keys(order_keys[r, :eff], eff, topk)
        out[r] = idx
        lens[r] = cnt
        if candidate_source:
            num_blks = (eff + candidate_block_size - 1) // candidate_block_size
            if num_blks <= candidate_topk_blocks:
                if num_blks > 0:
                    cand_out[r, :num_blks] = torch.arange(num_blks, dtype=torch.int32)
                cand_lens[r] = num_blks
            else:
                row_pad = torch.zeros((num_blks * candidate_block_size,), dtype=torch.uint16)
                row_pad[:eff] = order_keys[r, :eff]
                blk_scores = (
                    row_pad.view(num_blks, candidate_block_size).to(torch.int32).max(dim=1).values.to(torch.uint16)
                )
                if eff % candidate_block_size != 0:
                    blk_scores[eff // candidate_block_size] = 0xFFFF
                bidx, _, bcnt = _exact_topk_order_keys(blk_scores, num_blks, candidate_topk_blocks)
                cand_out[r] = bidx
                cand_lens[r] = bcnt
    return out, lens, cand_out, cand_lens


def reference_qli_cp8_simulate(
    order_keys: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    cp8_threshold: int = DEFAULT_C2_CP8_THRESHOLD,
    world_size: int = WORLD_SIZE,
):
    size = int(used.item())
    if size <= cp8_threshold:
        return reference_qli_cp1(
            order_keys, positions, cu, used, residual, ratio=ratio, candidate_source=candidate_source
        )
    rows = order_keys.shape[0]
    live = int(cu[1].item())
    res = int(residual.item()) if ratio == 2 else 0
    num_tiles = (size + TILE_KEYS - 1) // TILE_KEYS

    peer_tok_keys = torch.zeros((world_size, rows, TOKEN_TOPK), dtype=torch.uint16)
    peer_tok_offs = torch.full((world_size, rows, TOKEN_TOPK), -1, dtype=torch.int32)
    max_rank_blks = ((num_tiles + world_size - 1) // world_size) * TILE_BLOCKS
    peer_blk_scores = torch.zeros((world_size, rows, max_rank_blks), dtype=torch.uint16) if candidate_source else None

    for rank in range(world_size):
        t_start, t_end = rank_tile_range(num_tiles, rank, world_size)
        n_local = (t_end - t_start) * TILE_KEYS
        tok_base = t_start * TILE_KEYS
        for r in range(rows):
            eff = effective_row_limit(r, int(positions[r].item()), size, live, res, ratio)
            local_valid = max(0, min(eff - tok_base, n_local))
            if local_valid <= 0:
                continue
            local_slice = torch.zeros((n_local,), dtype=torch.uint16)
            local_slice[:local_valid] = order_keys[r, tok_base : tok_base + local_valid]
            lidx, lkeys, lcnt = _exact_topk_order_keys(local_slice, local_valid, TOKEN_TOPK)
            if lcnt > 0:
                peer_tok_keys[rank, r, :lcnt] = lkeys[:lcnt]
                peer_tok_offs[rank, r, :lcnt] = lidx[:lcnt].to(torch.int32)
            if candidate_source:
                local_blks = (t_end - t_start) * TILE_BLOCKS
                blk_max = (
                    local_slice.view(local_blks, CANDIDATE_BLOCK_SIZE)
                    .to(torch.int32)
                    .max(dim=1)
                    .values.to(torch.uint16)
                )
                peer_blk_scores[rank, r, :local_blks] = blk_max

    out = torch.full((rows, TOKEN_TOPK), -1, dtype=torch.int32)
    lens = torch.zeros((rows,), dtype=torch.int32)
    cand_out = torch.full((rows, CANDIDATE_TOPK_BLOCKS), -1, dtype=torch.int32) if candidate_source else None
    cand_lens = torch.zeros((rows,), dtype=torch.int32) if candidate_source else None

    for r in range(rows):
        eff = effective_row_limit(r, int(positions[r].item()), size, live, res, ratio)
        merged_keys = peer_tok_keys[:, r, :].reshape(-1)
        merged_offs = peer_tok_offs[:, r, :].reshape(-1)
        valid_positions = torch.nonzero(merged_offs >= 0, as_tuple=False).squeeze(-1)
        n_valid = valid_positions.numel()
        if n_valid <= TOKEN_TOPK:
            chosen_pos, cnt = valid_positions, n_valid
        else:
            order = torch.argsort(merged_keys[valid_positions].to(torch.int64), descending=True, stable=True)[
                :TOKEN_TOPK
            ]
            chosen_pos = valid_positions[torch.sort(order).values]
            cnt = TOKEN_TOPK
        for j in range(cnt):
            p_slot = int(chosen_pos[j].item())
            peer = p_slot // TOKEN_TOPK
            t_start, _ = rank_tile_range(num_tiles, peer, world_size)
            out[r, j] = t_start * TILE_KEYS + int(merged_offs[p_slot].item())
        lens[r] = cnt
        if candidate_source:
            total_valid_blks = (eff + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
            if total_valid_blks <= CANDIDATE_TOPK_BLOCKS:
                if total_valid_blks > 0:
                    cand_out[r, :total_valid_blks] = torch.arange(total_valid_blks, dtype=torch.int32)
                cand_lens[r] = total_valid_blks
            else:
                merged_blks = torch.zeros((num_tiles * TILE_BLOCKS,), dtype=torch.uint16)
                for peer in range(world_size):
                    t_start, t_end = rank_tile_range(num_tiles, peer, world_size)
                    b_start, b_cnt = t_start * TILE_BLOCKS, (t_end - t_start) * TILE_BLOCKS
                    if b_cnt > 0:
                        merged_blks[b_start : b_start + b_cnt] = peer_blk_scores[peer, r, :b_cnt]
                if eff % CANDIDATE_BLOCK_SIZE != 0:
                    merged_blks[eff // CANDIDATE_BLOCK_SIZE] = 0xFFFF
                bidx, _, bcnt = _exact_topk_order_keys(merged_blks, total_valid_blks, CANDIDATE_TOPK_BLOCKS)
                cand_out[r] = bidx
                cand_lens[r] = bcnt
    return out, lens, cand_out, cand_lens


@functools.lru_cache(32)
def compile_qli_cp8(
    rows: int,
    pages: int,
    pitch: int,
    cap: int,
    pdtype: torch.dtype,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    cp8_enabled: bool = True,
    cp8_threshold: int | None = None,
    score_ring_depth: int = 4,
    grid: CoreGrid = TRACK_F_GRID,
    poll_pause_cycles: int = _POLL_PAUSE_CYCLES,
):
    if rows not in (6, 7):
        raise ValueError(f"QLI-CP8 requires 6 or 7 rows, got {rows}")
    if ratio not in (1, 2):
        raise ValueError(f"ratio must be 1 or 2, got {ratio}")
    if candidate_source and ratio != 1:
        raise ValueError("candidate_source (L20 Top-2048 blocks) requires ratio == 1")
    if grid.num_aic not in SUPPORTED_AIC:
        raise ValueError(f"Unsupported AIC count {grid.num_aic}; expected one of {SUPPORTED_AIC}")
    if pdtype not in (torch.int32, torch.int64):
        raise ValueError(f"Unsupported positions dtype {pdtype}")
    if min(pages, pitch, cap) <= 0:
        raise ValueError("pages, pitch, and cap must be positive")
    if score_ring_depth not in (2, 4):
        raise ValueError("score_ring_depth must be 2 or 4")

    if cp8_threshold is None:
        cp8_threshold = DEFAULT_C2_CP8_THRESHOLD if ratio == 2 else DEFAULT_C1_CP8_THRESHOLD
    if cp8_enabled and not (1024 <= cp8_threshold <= CHUNK_TOKENS - 256):
        raise ValueError(f"cp8_threshold must be in [1024, {CHUNK_TOKENS - 256}], got {cp8_threshold}")
    if ubmem_payload_bytes(rows, candidate_source) > SLOT_BYTES:
        raise ValueError("Per-rank UB-Mem payload exceeds shared SLOT_BYTES")

    if (
        rows == 6
        and pdtype == torch.int64
        and ratio in (1, 2)
        and candidate_source == (ratio == 1)
        and cp8_enabled
        and cp8_threshold == 4096  # LocalLimit in aot/qli_cp8.asc
        and score_ring_depth == 4
        and poll_pause_cycles == _POLL_PAUSE_CYCLES
    ):
        from .._internal import ascendc

        return ascendc.program(f"qli_cp8_c{ratio}", grid)
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_qli_cp8")


def run_qli_cp8(
    q: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor,
    workspace: QliCp8Workspace,
    out: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    cand_out: torch.Tensor | None = None,
    cand_lengths: torch.Tensor | None = None,
    ubmem_window: torch.Tensor | None = None,
    rank: int = 0,
    cp8_enabled: bool = True,
    cp8_threshold: int | None = None,
    score_ring_depth: int = 4,
    grid: CoreGrid | None = None,
) -> None:
    rows = positions.numel()
    if rows not in (6, 7):
        raise ValueError(f"QLI-CP8 expects 6 or 7 rows, got {rows}")
    if cp8_enabled and ubmem_window is None:
        raise ValueError("cp8_enabled=True requires a registered UbMemWindowContext window tensor")
    if candidate_source and (cand_out is None or cand_lengths is None):
        raise ValueError("candidate_source=True requires cand_out [rows, 2048] and cand_lengths [rows]")

    device = q.device
    if cand_out is None:
        cand_out = workspace.dummy_cand_out
    if cand_lengths is None:
        cand_lengths = workspace.dummy_cand_lengths
    if ubmem_window is None:
        ubmem_window = torch.empty((WINDOW_BYTES,), dtype=torch.uint8, device=device)

    active_grid = grid if grid is not None else stream_grid(torch.npu.current_stream())
    program = compile_qli_cp8(
        rows,
        key.shape[0],
        key.stride(0),
        table.shape[1],
        positions.dtype,
        ratio=ratio,
        candidate_source=candidate_source,
        cp8_enabled=cp8_enabled,
        cp8_threshold=cp8_threshold,
        score_ring_depth=score_ring_depth,
        grid=active_grid,
    )
    program(
        q.view(rows * 32, 64),
        scales.view(rows * 32, 4),
        weight,
        key.flatten(1),
        key_scales.flatten(1),
        table,
        positions,
        cu,
        used,
        residual,
        workspace.local_scores,
        workspace.local_block_scores,
        out,
        lengths.view(rows),
        cand_out.view(rows, CANDIDATE_TOPK_BLOCKS),
        cand_lengths.view(rows),
        ubmem_window,
        int(rank),
    )


def run_qli_cp8_for_layer(
    q: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int,
    cand_out: torch.Tensor | None = None,
    cand_lengths: torch.Tensor | None = None,
    ubmem_window: torch.Tensor,
    rank: int,
) -> None:
    """High-level single-call entry for QLI-CP8 source layers (allocates scratch & checks pitches)."""
    if key.stride(0) != key_scales.stride(0):
        raise RuntimeError("QLI-CP8 requires equal cache plane pitches")
    max_seq_tokens = table.shape[1] * (64 if ratio == 2 else 128)
    per_rank_tokens = ((max_seq_tokens + WORLD_SIZE - 1) // WORLD_SIZE + 255) // 256 * 256
    work = allocate_qli_cp8_workspace(
        positions.numel(),
        q.device,
        max_local_tokens=min(MAX_LOCAL_TOKENS, max(16896, per_rank_tokens)),
    )
    run_qli_cp8(
        q,
        scales,
        weight,
        key,
        key_scales,
        table,
        positions,
        cu,
        used,
        residual if ratio == 2 and residual is not None else work.zero_residual,
        work,
        out,
        lengths,
        ratio=ratio,
        candidate_source=(ratio == 1),
        cand_out=cand_out if ratio == 1 else None,
        cand_lengths=cand_lengths if ratio == 1 else None,
        ubmem_window=ubmem_window,
        rank=rank,
    )
