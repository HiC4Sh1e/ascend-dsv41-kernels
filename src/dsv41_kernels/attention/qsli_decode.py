# SPDX-License-Identifier: Apache-2.0
"""V4.1 single-request QSLI schedule for a six-row decode graph.

The packaged A5 QSLI consumes 128 records of eight INT32s. Slots 0..35
are LI tile ranges, slots 36 onward hold LD merges of split TopK rows.
Only the existing C1 producer/consumer capture may share this schedule.
"""

import torch

from .rope_rows import _launch


def can_decode_qsli(q, common, candidates, counts, positions, out, lengths, *, cube_cores: int = 32) -> bool:
    """Check whether the six-row C1 tensors can use the native QSLI plan."""
    cu, used = common["cu_seqlens_q"], common["seqused_k"]
    return (
        q.shape == (6, 32, 64)
        and q.dtype == torch.uint8
        and candidates is not None
        and counts is not None
        and candidates.shape == (6, 1, 2048)
        and counts.shape == (6, 1)
        and counts.dtype == torch.int32
        and counts.is_contiguous()
        and cu.shape == (2,)
        and cu.is_contiguous()
        and used.numel() == 1
        and cu.dtype == used.dtype == torch.int32
        and positions.shape == (6,)
        and positions.is_contiguous()
        and out is not None
        and out.shape == (6, 512)
        and out.is_contiguous()
        and lengths is not None
        and lengths.shape == (6, 1)
        and lengths.is_contiguous()
        and out.dtype == lengths.dtype == torch.int32
        and out.device == lengths.device == q.device
        and 30 <= cube_cores <= 36
    )


def publish_qsli(selected, pos, counts, cu, seq_lens, out, lengths):
    plan = torch.empty(1024, dtype=torch.int32, device=selected.device)
    _launch("publish_qsli_plan", selected, pos, counts, cu, seq_lens, out, lengths, plan, pos.dtype == torch.int64)
    return plan


def build_qsli_plan(
    lengths: torch.Tensor,
    cu: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """Build the private INT32 schedule from six candidate lengths and one request."""
    out = torch.empty(1024, dtype=torch.int32, device=lengths.device)
    _launch("qsli_plan", out, lengths, cu, seq_lens)
    return out


def finish_qsli(selected, positions, cu, seq_lens, out, lengths, ratio=1):
    _launch("finish_qsli", selected, positions, cu, seq_lens, out, lengths, ratio, positions.dtype == torch.int64)
    return out


run_qsli_decode = build_qsli_plan
