# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Fixed one-request, five-draft staging with caller-owned persistent tensors."""

from dataclasses import dataclass, field

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.sampling import index, launch


@dataclass(frozen=True, slots=True)
class DraftStage:
    """Persistent device buffers for the single-request target-to-draft transition.

    The host supplies a valid mapping, enough remaining history, and one block
    table for the active request. Only tensor addresses are passed to the
    fused verification program. Do not rebind storage while graphs are live.
    """

    computed: torch.Tensor
    last: torch.Tensor
    bins: torch.Tensor
    history: torch.Tensor
    total: torch.Tensor
    next_prefill: torch.Tensor
    temperature: torch.Tensor
    block_table: torch.Tensor
    aux: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    query_ids: torch.Tensor
    query_pos: torch.Tensor
    query_start: torch.Tensor
    query_lens: torch.Tensor
    query_slots: torch.Tensor
    query_padding: torch.Tensor
    context_pos: torch.Tensor
    context_slots: torch.Tensor
    sample_idx: torch.Tensor
    sample_pos: torch.Tensor
    sample_req: torch.Tensor
    out_temp: torch.Tensor
    out_seeds: torch.Tensor
    staging: torch.Tensor
    mask_id: int
    page_size: int
    block_stride: int
    max_len: int
    max_reqs: int = 4
    max_tokens: int = 2048
    pad_slot_id: int = -1

    _validated: tuple[torch.Tensor, ...] | None = field(default=None, init=False, compare=False, repr=False)
    _rows: int = field(default=0, init=False, compare=False, repr=False)

    def bind_temperature(self, tensor: torch.Tensor) -> None:
        if (
            tensor.device != self.computed.device
            or tensor.dtype != torch.float32
            or tensor.numel() != self.max_reqs
            or not tensor.is_contiguous()
        ):
            raise ValueError("Invalid draft temperature")
        object.__setattr__(self, "temperature", tensor)
        if self._validated is not None:
            # Temperature follows the six persistent request-state planes in the staging ABI.
            object.__setattr__(self, "_validated", (*self._validated[:6], tensor, *self._validated[7:]))

    def _operands(self, ref: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rows = ref.shape[-1] if ref.ndim == 2 and ref.shape[0] == 1 else ref.shape[0]
        if rows not in (6, 8):
            raise ValueError("Expected six or eight verify rows")
        if self._validated is not None and rows == self._rows and ref.device == self.computed.device:
            return self._validated
        steps = rows - 1
        n = self.max_reqs
        t = self.max_tokens
        if not 1 <= n <= 7 or not rows <= t <= 2048 or min(self.max_len, self.page_size, self.block_stride) <= 0:
            raise ValueError("Invalid fixed decode capacities")
        if (
            self.history.shape != (n, self.max_len)
            or self.bins.shape != (n, 129280)
            or self.block_table.ndim != 2
            or not self.block_table.numel()
            or self.staging.shape[1:] != (15360,)
            or len(self.aux) != 3
            or any(x.shape[1:] != (5120,) for x in self.aux)
        ):
            raise ValueError("Invalid request state, block table or auxiliary plane layout")
        tensors = (
            self.computed,
            self.last,
            self.bins,
            self.history,
            self.total,
            self.next_prefill,
            self.temperature,
            self.block_table,
            *self.aux,
            self.query_ids,
            self.query_pos,
            self.query_start,
            self.query_lens,
            self.query_slots,
            self.query_padding,
            self.context_pos,
            self.context_slots,
            self.sample_idx,
            self.sample_pos,
            self.sample_req,
            self.out_temp,
            self.out_seeds,
            self.staging,
        )
        i, i64, f, bf = torch.int32, torch.int64, torch.float32, torch.bfloat16
        types = (i, i64, i, i, i, i, f, i, bf, bf, bf, i, i64, i, i, i, torch.bool, i64, i, i64, i64, i64, f, i64, bf)
        sizes = (
            n,
            n,
            n * 129280,
            n * self.max_len,
            n,
            n,
            n,
            1,
            rows * 5120,
            rows * 5120,
            rows * 5120,
            steps,
            steps,
            n + 1,
            n,
            t,
            t,
            rows,
            rows,
            n * steps,
            n * steps,
            n * steps,
            n,
            n,
            rows * 15360,
        )
        check_device(ref, *tensors)
        for tensor, dtype, size in zip(tensors, types, sizes, strict=True):
            check_tensor(tensor, dtype=dtype)
            if tensor.numel() < size:
                raise ValueError(f"Staging buffer needs at least {size} elements")
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "_validated", tensors)
        return tensors

    def fused_arguments(self, ref: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Validate the 4-request, 2048-token fused ABI and return spec and pointers."""
        if (self.max_reqs, self.max_tokens, self.pad_slot_id) != (4, 2048, -1) or self.max_len <= 0:
            raise ValueError("Fused verification requires the fixed 4x2048 request layout")
        pointers = tuple(t.data_ptr() for t in self._operands(ref))
        if any(pointers[i] % 32 for i in (8, 9, 10, 15, 16, 24)):
            raise ValueError("Fused staging requires 32-byte DMA alignment")
        config = (
            self.mask_id,
            self.page_size,
            self.block_stride,
            self.block_table.stride(0),
            self.max_len,
            self.history.stride(0),
            self.bins.stride(0),
        )
        return config, pointers


def run_opt41_target_staging(
    mapping: torch.Tensor,
    computed: torch.Tensor,
    last: torch.Tensor,
    drafts: torch.Tensor,
    prefill: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    ids: torch.Tensor,
    padding: torch.Tensor,
) -> torch.Tensor | None:
    """Stage one token plus five or seven drafts and return int64 logits indices.

    Unsupported layouts return None before any write, allowing the host's
    general preparation path to handle the request.
    """
    if (
        positions.device.type != "npu"
        or not 1 <= seq_lens.numel() <= 8
        or mapping.numel() != 1
        or drafts.ndim != 2
        or drafts.shape[1] not in (5, 7)
        or last.shape != (drafts.shape[0], 1)
        or min(positions.numel(), ids.numel(), padding.numel()) < drafts.shape[1] + 1
        or min(computed.numel(), prefill.numel()) < drafts.shape[0]
    ):
        return None
    for tensor in (mapping, computed, last, drafts, prefill, positions, seq_lens, ids, padding):
        if not tensor.is_contiguous() or tensor.device != positions.device:
            return None
    logits = torch.empty(drafts.shape[1] + 1, device=positions.device, dtype=torch.int64)
    launch(
        "stage_target_t7" if drafts.shape[1] == 7 else "stage_target",
        1,
        *(index(t) for t in (mapping, computed, last, drafts, prefill, positions, seq_lens, ids)),
        padding,
        logits,
        seq_lens.numel(),
    )
    return logits


def run_opt41_draft_staging(
    mapping: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    stage: DraftStage,
) -> None:
    """Update persistent counts and bins, then publish the next five draft rows.

    Use only on the unpadded single-request path when fused verification
    has not already staged this step. All integer counts stay on device.
    """
    check_device(sampled, mapping, num_sampled, num_rejected, seeds, positions)
    rows = sampled.numel()
    if rows not in (6, 8):
        raise ValueError("Expected six or eight sampled rows")
    check_tensor(sampled, (1, rows), torch.int64)
    if mapping.dtype not in (torch.int32, torch.int64) or mapping.shape != (1,):
        raise ValueError("Expected one request mapping")
    check_tensor(num_sampled, (1,), torch.int32)
    check_tensor(num_rejected, (1,), torch.int32)
    check_tensor(positions, dtype=torch.int64)
    check_tensor(seeds, dtype=torch.int64)
    if positions.numel() < rows or seeds.numel() < stage.max_reqs:
        raise ValueError("Insufficient positions or request seeds")
    args = stage._operands(sampled)
    launch(
        "stage_draft_t7" if rows == 8 else "stage_draft",
        rows * 9 + 5,  # Three tiles per row per plane, then five metadata tasks.
        index(mapping),
        sampled,
        num_sampled,
        num_rejected,
        *args[:7],
        seeds,
        positions,
        *args[7:],
        stage.max_reqs,
        stage.max_tokens,
        stage.max_len,
        stage.mask_id,
        stage.page_size,
        stage.block_stride,
        stage.block_table.stride(0),
        stage.history.stride(0),
        stage.bins.stride(0),
        stage.pad_slot_id,
    )
