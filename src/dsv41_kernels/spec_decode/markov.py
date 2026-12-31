# SPDX-License-Identifier: Apache-2.0
"""TP8 DSpark on Ascend950. One 16,160-row shard per rank, one MIX launch."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import CoreGrid, stream_grid
from .._internal.sampling import index, launch, score
from ..comm import UbMemWindowContext

C = 16160
V = 129280
R = 256
S = 5  # Default for callers requesting the original geometry.


def prepare_markov(mapping, positions, previous, temps, seeds, rows, meta, noise, rank, requests, capacity):
    launch(
        "prepare_markov",
        8 * noise.shape[0] if temps is not None else 1,
        index(mapping),
        index(positions),
        index(previous),
        score(temps),
        index(seeds),
        index(rows),
        meta,
        noise,
        rank,
        requests,
        capacity,
    )


class _PrepareGrid:
    """vLLM DSpark calls the fixed-grid entry when SWA did not prepare the noise."""

    def __getitem__(self, grid):
        if grid not in ((40,), (56,)):
            raise ValueError("Markov noise needs eight tiles for each draft row")
        return self.run

    @staticmethod
    def run(
        mapping,
        positions,
        previous,
        temps,
        seeds,
        rows,
        meta,
        noise,
        rank,
        requests,
        capacity,
        mapped,
        stochastic,
        block,
        *,
        has_auto_blockify_blacklist_op=True,
    ):
        if not stochastic or block != 2048 or temps is None or seeds is None:
            raise ValueError("Expected stochastic Markov preparation with 2048-column tiles")
        prepare_markov(
            mapping,
            positions,
            previous,
            temps,
            seeds,
            rows if mapped else None,
            meta,
            noise,
            rank,
            requests,
            capacity,
        )


_prepare = _PrepareGrid()


def _compile(local: bool, sharded: bool, wide: bool, pause: int, grid: CoreGrid, steps: int = 5):
    from .._internal import ascendc

    if steps not in (5, 7) or pause != 8 or (sharded and not local):
        raise RuntimeError(f"Unsupported Markov AOT layout {local=}, {sharded=}, {pause=}")
    layout = "local_sharded" if sharded else "local" if local else "full"
    return ascendc.program(f"markov_{layout}_{'i64' if wide else 'i32'}" + ("_t7" if steps == 7 else ""), grid)


def pack_markov_weight(weight: torch.Tensor, rank: int) -> torch.Tensor:
    """Pack this rank's [16160,256] BF16 NZ shard from a full ND [129280,256] table."""
    import torch_npu

    check_device(weight)
    check_tensor(weight, (V, R), torch.bfloat16)
    if not 0 <= rank < 8 or torch.npu.is_current_stream_capturing():
        raise ValueError("Pack a valid TP8 rank outside graph capture")
    # Format conversion needs a fresh, zero-offset allocation on every rank.
    shard = weight.narrow(0, rank * C, C).clone(memory_format=torch.contiguous_format)
    return torch_npu.npu_format_cast(shard, 29)


def run_swa_plan5(
    slots: torch.Tensor,
    cu: torch.Tensor,
    positions: torch.Tensor,
    seq: torch.Tensor,
    coords: torch.Tensor,
    flat: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    rope_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    rope_rows: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    plan: torch.Tensor,
    table: torch.Tensor,
    *,
    page_size: int,
    rank: int = 0,
    cache_rows: int = 0,
    idx_mapping: torch.Tensor | None = None,
    sample_positions: torch.Tensor | None = None,
    previous: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    meta_out: torch.Tensor | None = None,
    noise_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Write five SWA rows and one 1024-element plan, optionally generating sampling noise.

    Each RoPE table stores 64 contiguous elements per position. Supply all
    sampling inputs for a single unmapped request to fuse the RNG work.
    """
    prep = idx_mapping is not None
    operands = (idx_mapping, sample_positions, previous, temperature, seeds)
    if len(rope_tables) != 4 or len(rope_rows) != 4 or page_size <= 0 or not 0 <= rank < 8:
        raise ValueError("Expected four RoPE pairs of inputs/outputs and a valid TP8 rank")
    check_device(
        slots, cu, positions, seq, coords, flat, indices, lengths, *rope_tables, *rope_rows, plan, table, *operands
    )
    steps = slots.numel()
    if steps not in (5, 7):
        raise ValueError("Expected five or seven slots")
    n = rope_tables[0].shape[0]
    if (
        cu.numel() < 2
        or seq.numel() < 1
        or plan.numel() != 1024
        or table.shape != (steps + 1, 1024)
        or table.dtype != plan.dtype
        or n <= 0
        or any(t.numel() != n * 64 for t in rope_tables)
        or any(t.numel() != steps * 64 for t in rope_rows)
    ):
        raise ValueError("Invalid SWA or RoPE table geometry")
    for t in (cu, seq, *rope_tables, *rope_rows, plan, table):
        check_tensor(t)
    check_tensor(slots, (steps,))
    check_tensor(positions, (steps,))
    check_tensor(coords, (steps, 2), torch.int32)
    check_tensor(flat, (steps,), torch.int64)
    check_tensor(indices, (steps, 1, 256))
    check_tensor(lengths, (steps, 1))
    for source, output in zip(rope_tables, rope_rows, strict=True):
        if source.dtype != output.dtype:
            raise TypeError("RoPE input and output must share a storage type")
    args = (
        index(slots),
        index(cu),
        index(positions),
        index(seq),
        coords,
        flat,
        index(indices),
        index(lengths),
        *rope_tables,
        *rope_rows,
        *(t.element_size() for t in rope_tables),
        plan,
        table,
        plan.element_size(),
        page_size,
        n,
    )
    if not prep:
        if any(t is not None for t in operands):
            raise ValueError("Incomplete Markov preparation inputs")
        launch(
            "swa_plan_t7" if steps == 7 else "swa_plan",
            2 * steps + 2,
            *args,
            index(None),
            index(None),
            index(None),
            score(None),
            index(None),
            None,
            None,
            0,
            0,
            0,
        )
        return None
    if (
        temperature is None
        or seeds is None
        or previous is None
        or sample_positions is None
        or cache_rows <= 0
        or sample_positions.numel() < steps
        or not previous.numel()
        or not idx_mapping.numel()
    ):
        raise ValueError("Markov preparation needs five positions, one token, request, seeds and temperatures")
    for t in operands:
        check_tensor(t)
    nreq = min(cache_rows, temperature.numel(), seeds.numel())
    meta = slots.new_empty(8, dtype=torch.int32) if meta_out is None else meta_out
    noise = slots.new_empty((steps, C), dtype=torch.float32) if noise_out is None else noise_out
    check_tensor(noise, (steps, C), torch.float32)
    check_tensor(meta, (8,), torch.int32)
    launch(
        "swa_plan_t7" if steps == 7 else "swa_plan",
        10 * steps + 2,
        *args,
        index(idx_mapping),
        index(sample_positions),
        index(previous),
        score(temperature),
        index(seeds),
        meta,
        noise,
        rank,
        nreq,
        cache_rows,
    )
    return meta, noise


def run_tp8_dspark_markov_chain(
    logits: torch.Tensor,
    w1: torch.Tensor,
    w2_nz: torch.Tensor,
    idx_mapping: torch.Tensor,
    positions: torch.Tensor,
    previous: torch.Tensor,
    draft_tokens: torch.Tensor,
    ubmem_ctx: UbMemWindowContext,
    *,
    draft_logits: torch.Tensor | None = None,
    row_mapping: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    sharded: bool = False,
    prepared: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Write five sampled tokens, returning [1,5,256] BF16 Markov embeddings.

    Logits are contiguous BF16 [5,16160] or [5,129280]. For sharded cache
    writes, only this rank's columns of [requests,5,129280] are current.
    A prepared pair must come from run_swa_plan5 for this step and rank.
    """
    check_device(
        logits, w1, w2_nz, idx_mapping, positions, previous, draft_tokens, draft_logits, row_mapping, temperature, seeds
    )
    steps = logits.shape[0]
    if steps not in (5, 7):
        raise ValueError("Expected five or seven Markov steps")
    local = logits.shape == (steps, C)
    check_tensor(logits, (steps, C if local else V), torch.bfloat16)
    check_tensor(w1, (V, R), torch.bfloat16)
    check_tensor(w2_nz, (C, R), torch.bfloat16, contiguous=False)
    check_tensor(draft_tokens, (steps,))
    if draft_tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected contiguous int32 or int64 output IDs")
    if min(idx_mapping.numel(), previous.numel()) < 1 or positions.numel() < steps:
        raise ValueError("Missing sample mapping, previous token or sample positions")
    for value in (idx_mapping, previous, positions, row_mapping, temperature, seeds):
        if value is not None:
            check_tensor(value)
    if sharded and (not local or draft_logits is None):
        raise ValueError("Sharded Markov sampling requires local logits and a persistent cache")
    if draft_logits is not None:
        check_tensor(draft_logits, (draft_logits.shape[0], steps, V), torch.bfloat16, contiguous=False)
        if (
            draft_logits.stride(2) != 1
            or draft_logits.stride(1) < V
            or draft_logits.stride(0) < steps * draft_logits.stride(1)
        ):
            raise ValueError("Draft cache requires disjoint rows with unit vocabulary stride")
    random = temperature is not None
    if random != (seeds is not None) or (random and draft_logits is None):
        raise ValueError("Stochastic sampling requires a cache, temperatures and seeds")
    mapped = row_mapping is not None
    rows = row_mapping if mapped else idx_mapping
    cache = draft_logits if draft_logits is not None else logits
    nrow = cache.shape[0] if draft_logits is not None else 0
    nreq = rows.numel() if mapped else (nrow if draft_logits is not None else 2**31 - 1)
    if random:
        nreq = min(nreq, temperature.numel(), seeds.numel())
    if prepared is not None:
        if mapped or not random:
            raise ValueError("Fused SWA preparation requires unmapped stochastic sampling")
        meta, noise = prepared
        check_device(logits, meta, noise)
        check_tensor(meta, (8,), torch.int32)
        check_tensor(noise, (steps, C), torch.float32)
    else:
        meta = logits.new_empty(8, dtype=torch.int32)
        noise = logits.new_empty((steps, C), dtype=torch.float32)
        prepare_markov(
            idx_mapping,
            positions,
            previous,
            temperature,
            seeds,
            rows if mapped else None,
            meta,
            noise,
            ubmem_ctx.rank,
            nreq,
            nrow,
        )
    wide = draft_tokens.dtype == torch.int64
    embeds = logits.new_empty((steps, R))
    red = logits.new_empty((256,), dtype=torch.float32)
    grid = stream_grid(torch.npu.current_stream())
    program = _compile(local, sharded, wide, ubmem_ctx.config.poll_pause_cycles, grid, steps)
    ubmem_ctx.prepare_launch(logits, aic=grid.num_aic, aiv=grid.num_aiv)
    program(
        logits,
        w1,
        w2_nz,
        meta,
        noise,
        cache.data_ptr(),
        cache.stride(0) * 2,
        cache.stride(1) * 2,
        draft_tokens,
        embeds,
        red,
        ubmem_ctx.window,
        ubmem_ctx.rank,
    )
    return embeds.view(1, steps, R)
