# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Five draft rows expanded to four HC branches in one launch."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.sampling import index, launch


def run_draft_embedding_hc5(
    ids: torch.Tensor, table: torch.Tensor, *, image_base: int | None = None, image_count: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Read a full [129280,5120] BF16 table for five IDs, returning HC data, mix and mask."""
    check_device(ids, table)
    check_tensor(ids, (5,))
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Token IDs must be int32 or int64")
    check_tensor(table, (129280, 5120), torch.bfloat16)
    mask = None if image_base is None else ids.new_empty((5,), dtype=torch.bool)
    out = table.new_empty((5, 4, 5120))
    mix = ids.new_empty((5, 4), dtype=torch.float32)
    launch("expand_hc", 50, table, index(ids), out, mix, mask, image_base or 0, image_count, True)
    return out, mix, mask
