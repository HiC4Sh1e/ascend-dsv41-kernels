# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the upstream CANN software repository for the full text of the License.

"""TP8 AOT collectives with fixed polling and wire layout."""

from collections.abc import Callable
from typing import Any

from .config import (
    LARGE_AG_AIV_BLOCKS,
    LARGE_AG_GRIDS,
    WORLD_SIZE,
)

POLL_PAUSE_CYCLES = 8


def compile_all_reduce(*, poll_pause_cycles: int = POLL_PAUSE_CYCLES) -> Callable[..., Any]:
    """Compile the TP8 BF16 collective with a fixed device polling interval."""
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        return ascendc.program("ubmem_all_reduce")
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_all_reduce")


def compile_all_gather(*, poll_pause_cycles: int = POLL_PAUSE_CYCLES) -> Callable[..., Any]:
    """Compile the TP8 BF16 collective with a fixed device polling interval."""
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        return ascendc.program("ubmem_all_gather")
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_all_gather")


def compile_large_all_gather_2d(
    *, strided: bool = False, poll_pause_cycles: int = POLL_PAUSE_CYCLES, blocks: int = LARGE_AG_AIV_BLOCKS
) -> Callable[..., Any]:
    """Compile rank-interleaved BF16 gather over contiguous 32-column tiles."""
    if blocks not in LARGE_AG_GRIDS:
        raise ValueError(f"Unsupported AllGather grid {blocks}")
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        return ascendc.program(f"ubmem_{'r18' if strided else 'large'}_ag_2d_b{blocks}")
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_large_all_gather_2d")


def compile_zb_all_gather_2d(
    *, poll_pause_cycles: int = POLL_PAUSE_CYCLES, blocks: int = LARGE_AG_AIV_BLOCKS
) -> Callable[..., Any]:
    """Compile the TP8 BF16 collective with a fixed device polling interval."""
    if blocks not in LARGE_AG_GRIDS:
        raise ValueError(f"Unsupported AllGather grid {blocks}")
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        return ascendc.program(f"ubmem_zb_ag_2d_b{blocks}")
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_zb_all_gather_2d")


def compile_opt62(rows: int, cols: int, base: int) -> Callable[..., Any]:
    """Compile a private-window gather specialization with disjoint banks."""
    if (rows, cols) not in ((6, 640), (6, 3200), (12, 768), (6, 768)):
        raise ValueError("Unexpected OPT-62 shape")
    from .config import TAGGED_GATHER_BASE

    expected_base = TAGGED_GATHER_BASE
    for r0, c0 in ((6, 640), (6, 3200), (12, 768), (6, 768)):
        if (r0, c0) == (rows, cols):
            if base == expected_base:
                from .._internal import ascendc

                return ascendc.program(f"ubmem_opt62_{rows}x{cols}")
            break
        expected_base += 4096 + 2 * WORLD_SIZE * r0 * c0 * 4
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_opt62")
