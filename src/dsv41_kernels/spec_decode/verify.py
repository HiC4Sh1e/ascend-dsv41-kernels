# SPDX-License-Identifier: Apache-2.0
"""Single-request TP8 ratio verification, for unmodified T=1 target/draft distributions."""

from dataclasses import dataclass

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import stream_grid
from .._internal.sampling import index, launch
from ..comm import UbMemWindowContext
from ..comm.config import DATA_OFFSET, SLOT_BYTES
from .rejection_sampler import greedy_sample, local_winners
from .step_staging import DraftStage
from .verify_aot import compile_fused_verify, compile_resolve


@dataclass(frozen=True, slots=True)
class VerifyOutput:
    """Device-only result. Only the first num_sampled entries of each row are valid."""

    sampled_token_ids: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    num_drafted: torch.Tensor | None = None
    num_verified: torch.Tensor | None = None
    staged: bool = False


def restore_draft_cache(cache: torch.Tensor, slots: torch.Tensor, ubmem_ctx: UbMemWindowContext) -> None:
    """Gather sharded BF16 [requests,5,129280] cache rows for a dense consumer in place."""
    check_device(cache, slots)
    steps = cache.shape[1]
    if steps not in (5, 7):
        raise ValueError("Expected five or seven draft logits")
    check_tensor(cache, (cache.size(0), steps, 129280), torch.bfloat16)
    check_tensor(slots, (slots.numel(),))
    if slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("Request slots must be integers")
    local = cache.new_empty((steps, 16160))
    for i in range(slots.numel()):
        launch("restore_rows", steps * 8, cache, index(slots), local, i, ubmem_ctx.rank, cache.size(0), False)
        dense = ubmem_ctx.all_gather_last_dim_2d(local)
        launch("restore_rows", steps * 8, cache, index(slots), dense, i, ubmem_ctx.rank, cache.size(0), True)


@dataclass(frozen=True, slots=True)
class TP8VerifyRunner:
    """Fix the TP8 communicator and temperature policy before ACLGraph capture."""

    ubmem_ctx: UbMemWindowContext
    greedy: bool = False
    tagged: bool = True

    def __call__(
        self,
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        logits_indices: torch.Tensor,
        local_pos: torch.Tensor,
        prefill: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        cache: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        table: torch.Tensor | None = None,
        cu: torch.Tensor | None = None,
        pairs: torch.Tensor | None = None,
        stage: DraftStage | None = None,
    ) -> VerifyOutput:
        """Verify one contiguous BF16 [6,16160] local shard, optionally staging the next draft."""
        return run_tp8_verify_and_sample(
            logits,
            idx_mapping,
            input_ids,
            positions,
            logits_indices,
            local_pos,
            prefill,
            seq_lens,
            ubmem_ctx=self.ubmem_ctx,
            greedy=self.greedy,
            tagged=self.tagged,
            cache=cache,
            seeds=seeds,
            table=table,
            cu=cu,
            pairs=pairs,
            stage=stage,
        )


def run_tp8_verify_and_sample(
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    local_pos: torch.Tensor,
    prefill: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    ubmem_ctx: UbMemWindowContext,
    greedy: bool = False,
    tagged: bool = True,
    cache: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    table: torch.Tensor | None = None,
    cu: torch.Tensor | None = None,
    pairs: torch.Tensor | None = None,
    stage: DraftStage | None = None,
) -> VerifyOutput:
    """Verify a single request using greedy pairs or unbiased temperature-one ratio sampling.

    Supply BF16 local logits [M,16160], M=6 or 8 (or 7 for the split ratio
    kernel), device indices, raw BF16 draft cache [requests,M-1,129280]
    and int64 request seeds. The optional [requests,M-1] draft table and
    [2] prefix counts must describe the same request as the device mapping.
    Contiguous six- and eight-row counted paths support fused post-stage.
    """
    ctx = ubmem_ctx
    x = logits
    m = x.shape[0]
    if m not in (6, 7, 8) or (greedy and m == 7):
        raise ValueError("Expected six or eight greedy rows or six to eight ratio rows")
    check_device(
        x,
        idx_mapping,
        input_ids,
        positions,
        logits_indices,
        local_pos,
        prefill,
        seq_lens,
        cache,
        seeds,
        table,
        cu,
        pairs,
    )
    check_tensor(x, (m, 16160), torch.bfloat16)
    check_tensor(idx_mapping, (1,))
    check_tensor(logits_indices, (m,), torch.int64)
    check_tensor(local_pos, (m,), torch.int32)
    check_tensor(seq_lens, (1,), torch.int32)
    check_tensor(input_ids, (input_ids.numel(),), torch.int32)
    check_tensor(positions, (positions.numel(),), torch.int64)
    check_tensor(prefill, (prefill.numel(),), torch.int32)
    integers = (torch.int32, torch.int64)
    if (
        idx_mapping.dtype not in integers
        or min(input_ids.numel(), positions.numel()) < m
        or not prefill.numel()
        or (table is None) != (cu is None)
    ):
        raise ValueError("Missing or invalid request metadata")
    if table is not None and cu is not None:
        check_tensor(table, (table.shape[0], m - 1))
        check_tensor(cu, (2,))
        if table.dtype not in integers or cu.dtype not in integers or not table.shape[0]:
            raise ValueError("Invalid request draft table")
    if greedy:
        if stage is not None:
            raise ValueError("Use separate draft staging after greedy sampling")
        pairs = local_winners(x) if pairs is None else pairs
        return VerifyOutput(
            *greedy_sample(
                ctx,
                pairs,
                input_ids,
                positions,
                logits_indices,
                local_pos,
                idx_mapping,
                prefill,
                seq_lens,
                table,
                cu,
                tagged=tagged,
            )
        )
    if cache is None or seeds is None or pairs is not None:
        raise ValueError("Ratio verification requires draft logits and request seeds, without greedy pairs")
    check_tensor(cache, (cache.shape[0], m - 1, 129280), torch.bfloat16, contiguous=False)
    if (
        not cache.shape[0]
        or cache.stride(2) != 1
        or cache.stride(1) < 129280
        or cache.stride(0) < (m - 1) * cache.stride(1)
    ):
        raise ValueError("Invalid draft cache stride")
    check_tensor(seeds, (seeds.numel(),), torch.int64)
    if not seeds.numel():
        raise ValueError("Expected at least one request seed")
    fused = (
        m in (6, 8) and table is not None and cu is not None and table.dtype == torch.int64 and cu.dtype == torch.int32
    )
    if m == 8 and not fused:
        raise ValueError("Eight-row ratio verification requires an int64 table and int32 prefix counts")
    if stage is not None and not fused:
        raise ValueError("Fused staging requires an int64 table and int32 prefix counts")
    config, extra = stage.fused_arguments(x) if stage is not None else (None, ())
    if config is not None:
        extra = (*extra, *config)
    pause = ctx.config.poll_pause_cycles
    w = ctx.private_window() if fused and tagged else ctx.window
    if fused:
        grid = stream_grid(torch.npu.current_stream())
        resolve = compile_fused_verify(idx_mapping.dtype == torch.int64, config is not None, tagged, pause, grid, m)
    else:
        resolve = compile_resolve(m, pause)
    scratch = x.new_empty(72, dtype=torch.int32)
    sampled = x.new_empty(m, dtype=torch.int64)
    sizes = x.new_empty(2, dtype=torch.int32)
    counts = x.new_empty(2, dtype=torch.int64) if table is not None else sampled
    args = (x, cache.data_ptr(), cache.stride(0) * 2, cache.stride(1) * 2, scratch, sampled, sizes, w, ctx.rank)
    ctx.prepare_launch(x, aiv=grid.num_aiv if fused else 16)
    if fused:
        resolve(
            *args,
            idx_mapping,
            input_ids,
            logits_indices,
            positions,
            local_pos,
            prefill,
            seq_lens,
            seeds,
            table,
            cu,
            counts,
            *extra,
        )
    else:
        launch(
            "publish_stats",
            m * 8 + 2,
            x,
            cache,
            cache.stride(0),
            cache.stride(1),
            index(idx_mapping),
            input_ids,
            logits_indices,
            positions,
            local_pos,
            prefill,
            seq_lens,
            seeds,
            ctx.rank,
            w,
            scratch[64:],
            index(table),
            index(cu),
            counts,
            m,
            SLOT_BYTES // 4,
            DATA_OFFSET // 4,
        )
        resolve(*args)
    return VerifyOutput(
        sampled.view(1, m),
        sizes[:1],
        sizes[1:],
        counts[:1] if table is not None else None,
        counts[1:] if table is not None else None,
        stage is not None,
    )
