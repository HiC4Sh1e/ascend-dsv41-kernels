# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Local rejection tests and TP8 distributed greedy resolution."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.programs import device_program
from .._internal.sampling import index, launch, score
from ..comm import UbMemWindowContext
from ..comm.config import GREEDY_INBOX_OFFSET, WORLD_SIZE


def _compile_opt65():
    from .._internal import ascendc

    aot = ascendc.program("opt65_ag")
    if aot is not None:
        return aot
    return _compile_opt65_dsl()


@device_program
def _compile_opt65_dsl():
    from ..comm.ubmem_dsl import (
        CACHE_NOTALLOC_KEEP,
        PIPE,
        WINDOW_BYTES,
        Buffer,
        MemLoc,
        Tensor,
        _gm_view,
        _sv_check,
        _sv_pack,
        copy_options,
        dsl,
        dtypes,
        from_tensor,
        get_block_idx,
        host,
        kernel,
        make_layout,
        mem_copy,
        scalar,
        vec_sync_notify,
        vec_sync_pipe,
        vec_sync_wait,
    )

    @kernel(schedmode=1)
    def _opt65_exchange(source: Tensor, output: Tensor, inbox: Tensor, rank_id: dtypes.uint64):
        rank = dtypes.int64(rank_id)
        peer = (dtypes.int64(get_block_idx()) + rank) % WORLD_SIZE
        buf = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))
        src = from_tensor(source, dtypes.uint16, make_layout((192,)))
        mem_copy(buf[:192], src)
        # 6 rows, 8 peers, 8 pairs. Interleave ranks on the DMA write.
        dst = from_tensor(output, dtypes.uint16, make_layout((6, 32), stride=(256, 1)), offset=peer * 64)
        if peer == rank:
            mem_copy(dst, from_tensor(buf, dtypes.uint16, make_layout((6, 32))))
        else:
            # Duplicate one aligned stripe for padding. Never transmit stale UB.
            mem_copy(buf[192:256], src[:64])
            cnt = from_tensor(inbox, dtypes.uint64, make_layout((1,)), offset=GREEDY_INBOX_OFFSET + peer * 64).ptr(0)
            seq = scalar.load_bypass(cnt)
            target = scalar.load_bypass(from_tensor(inbox, dtypes.uint64, make_layout((WORLD_SIZE,))).ptr(peer))
            bank = GREEDY_INBOX_OFFSET + 4096 + dtypes.int64(seq & dtypes.uint64(1)) * 8192
            local = bank + peer * 1024
            remote = dtypes.int64(target) + bank + rank * 1024
            tx = Buffer(MemLoc.UB, dtypes.uint16, make_layout((512,)))
            rx = Buffer(MemLoc.UB, dtypes.uint16, make_layout((512,)))
            recv = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))
            status = Buffer(MemLoc.UB, dtypes.uint16, make_layout((16,)))
            gen = dtypes.uint16((seq >> 1) + dtypes.uint64(1))
            _sv_pack(buf, tx, gen, 2)
            mem_copy(
                _gm_view(remote, 256, dtypes.uint32),
                from_tensor(tx, dtypes.uint32, make_layout((256,))),
                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
            )
            pending = dtypes.int32(1)
            while pending != 0:
                mem_copy(
                    from_tensor(rx, dtypes.uint32, make_layout((256,))),
                    from_tensor(inbox, dtypes.uint32, make_layout((256,)), offset=local),
                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                )
                _sv_check(rx, recv, status, gen, 2)
                vec_sync_notify(PIPE.V, PIPE.S, 3)
                vec_sync_wait(PIPE.V, PIPE.S, 3)
                scalar.data_barrier(scope="ub")
                pending = dtypes.int32(status[0])
            mem_copy(dst, from_tensor(recv, dtypes.uint16, make_layout((6, 32))))
            scalar.vec_store_bypass(cnt, seq + dtypes.uint64(1))
            scalar.data_barrier(scope="gm")
        vec_sync_pipe(PIPE.MTE3)

    @host
    def _opt65_ag(source: Tensor, output: Tensor, inbox: Tensor, rank: dtypes.uint64):
        _opt65_exchange[WORLD_SIZE](source, output, inbox, rank)

    return dsl.compile(
        _opt65_ag,
        dsl.TensorSpec((192,), dtypes.bfloat16),
        dsl.TensorSpec((1536,), dtypes.bfloat16),
        dsl.TensorSpec((WINDOW_BYTES,), dtypes.uint8),
        dtypes.uint64,
    )


def run_rejection_prefix(
    target_logits: torch.Tensor,
    target_argmax: torch.Tensor,
    target_max: torch.Tensor,
    target_sumexp: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    *,
    steps: int,
    draft_logits: torch.Tensor | None = None,
    draft_max: torch.Tensor | None = None,
    draft_sumexp: torch.Tensor | None = None,
    draft_temperature: torch.Tensor | None = None,
    synthetic_rates: torch.Tensor | None = None,
    cumulative_log_p: torch.Tensor | None = None,
    residual_mass: torch.Tensor | None = None,
    entropy_partials: torch.Tensor | None = None,
    posterior_threshold: float | None = None,
    posterior_alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verify draft prefixes with caller-computed vocabulary block statistics.

    Target logits have shape [rows, vocab], maxima and sums [rows, blocks]
    are FP32 and block argmax IDs are int64. Supply unsharded draft logits
    [requests, steps, vocab] and their two statistics together, or omit all
    three for one-hot drafts. Each request spans at most steps+1 rows.
    Cumulative log probabilities select block verification. A posterior
    threshold enables entropy verification. All scratch is local to the call.

    Returns int64 candidate rows, int32 accepted prefix lengths, and two
    FP32 log normalizers for the host's rejection or bonus resampling step.
    Only accepted IDs and a greedy mismatch are defined before resampling.
    """
    rows, vocab = target_logits.shape
    requests = idx_mapping.numel()
    capacity = temperature.numel()
    if min(rows, vocab, requests, capacity, steps) <= 0 or not requests <= rows <= requests * (steps + 1):
        raise ValueError("Invalid request or vocabulary geometry")
    if target_max.ndim != 2 or not target_max.shape[1]:
        raise ValueError("Expected a nonempty block axis")
    blocks = target_max.shape[1]
    has_draft = draft_logits is not None
    block = cumulative_log_p is not None
    entropy = posterior_threshold is not None
    if (draft_max is not None) != has_draft or (draft_sumexp is not None) != has_draft:
        raise ValueError("Provide both draft statistics with the draft cache")
    if block and synthetic_rates is not None:
        raise ValueError("Block verification cannot use synthetic acceptance")
    if block and has_draft and residual_mass is None:
        raise ValueError("Block verification of dense drafts needs residual mass")
    if entropy and (synthetic_rates is not None or not 0 < posterior_threshold <= 1 or not posterior_alpha >= 0):
        raise ValueError("Invalid entropy verification parameters")
    if entropy and posterior_alpha > 0 and entropy_partials is None:
        raise ValueError("Missing per-block entropy contributions")
    if draft_temperature is None:
        draft_temperature = temperature
    check_device(
        target_logits,
        target_argmax,
        target_max,
        target_sumexp,
        draft_sampled,
        cu_num_logits,
        positions,
        idx_mapping,
        temperature,
        seeds,
        draft_logits,
        draft_max,
        draft_sumexp,
        draft_temperature,
        synthetic_rates,
        cumulative_log_p,
        residual_mass,
        entropy_partials,
    )
    check_tensor(target_logits)
    check_tensor(target_argmax, (rows, blocks), torch.int64)
    for stat in (target_max, target_sumexp, draft_max, draft_sumexp, residual_mass, entropy_partials):
        if stat is not None:
            check_tensor(stat, (rows, blocks), torch.float32)
    for tensor, length in (
        (cu_num_logits, requests + 1),
        (positions, rows),
        (draft_sampled, rows),
        (idx_mapping, requests),
        (seeds, capacity),
    ):
        check_tensor(tensor, (length,))
        if tensor.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expected int32 or int64 request metadata")
    for t in (temperature, draft_temperature):
        check_tensor(t, (capacity,), torch.float32)
    if synthetic_rates is not None:
        check_tensor(synthetic_rates, (steps,), torch.float32)
    if cumulative_log_p is not None:
        check_tensor(cumulative_log_p, (rows,), torch.float32)
    if draft_logits is not None:
        check_tensor(draft_logits, (capacity, steps, vocab), contiguous=False)
        if draft_logits.stride(-1) != 1:
            raise ValueError("Draft vocabulary stride must be one")
    sampled = target_logits.new_empty((requests, steps + 1), dtype=torch.int64)
    accepted = target_logits.new_empty(requests, dtype=torch.int32)
    target_lse = target_logits.new_empty(requests, dtype=torch.float32)
    draft_lse = torch.empty_like(target_lse)
    launch(
        "rejection_prefix",
        requests,
        sampled,
        accepted,
        target_lse,
        draft_lse,
        score(target_logits),
        target_argmax,
        target_max,
        target_sumexp,
        index(draft_sampled),
        score(draft_logits),
        draft_logits.stride(0) if has_draft else 0,
        draft_logits.stride(1) if has_draft else 0,
        draft_max,
        draft_sumexp,
        index(cu_num_logits),
        index(idx_mapping),
        temperature,
        draft_temperature,
        index(seeds),
        index(positions),
        synthetic_rates,
        cumulative_log_p,
        residual_mass,
        entropy_partials,
        steps,
        vocab,
        blocks,
        posterior_threshold or 0.0,
        posterior_alpha if entropy else 0.0,
    )
    return sampled, accepted, target_lse, draft_lse


def local_winners(shard: torch.Tensor) -> torch.Tensor:
    """Reduce contiguous BF16 logits [6,16160] to 48 interleaved FP32 (score, ID) pairs."""
    check_device(shard)
    check_tensor(shard, (6, 16160), torch.bfloat16)
    pairs = shard.new_empty((1, 96), dtype=torch.float32)
    launch("local_winners", 48, shard, pairs)
    return pairs


def greedy_sample(
    ubmem_ctx: UbMemWindowContext,
    pairs: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    local_pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill: torch.Tensor,
    seq_lens: torch.Tensor,
    table: torch.Tensor | None,
    cu: torch.Tensor | None,
    *,
    tagged: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Select TP8 winners in rank and tile order. Count actual draft IDs including holes."""
    check_tensor(pairs, (1, 96), torch.float32)
    check_device(pairs, input_ids, positions, logits_indices, local_pos, idx_mapping, prefill, seq_lens, table, cu)
    sampled = pairs.new_empty((1, 6), dtype=torch.int64)
    count = pairs.new_empty((1,), dtype=torch.int32)
    rejected = torch.empty_like(count)
    inputs = (input_ids, positions, logits_indices, local_pos, index(idx_mapping), prefill, seq_lens)
    if tagged and table is not None and cu is not None:
        inbox = ubmem_ctx.private_window()
        program = _compile_opt65()
        peers = pairs.new_empty((6, 64, 2))
        ubmem_ctx.prepare_launch(pairs, aiv=WORLD_SIZE)
        program(pairs.view(torch.bfloat16).view(-1), peers.view(torch.bfloat16).view(-1), inbox, ubmem_ctx.rank)
        drafted = pairs.new_empty((1,), dtype=torch.int64)
        verified = torch.empty_like(drafted)
        work = pairs.new_empty(32, dtype=torch.int32)
        launch("greedy_rows", 8, peers, *inputs, work, index(table), index(cu), drafted, verified)
        launch("greedy_finish", 1, work, sampled, count, rejected)
        return sampled, count, rejected, drafted, verified
    peers = ubmem_ctx.all_gather_dim(pairs, dim=0)
    launch("finish_greedy", 1, peers, *inputs, sampled, count, rejected)
    if table is not None and cu is not None:
        from .dspark_glue import draft_counts

        counts = draft_counts(table, idx_mapping, cu)
        if counts is None:
            raise ValueError("Unsupported draft count metadata")
        return sampled, count, rejected, *counts
    return sampled, count, rejected, None, None
