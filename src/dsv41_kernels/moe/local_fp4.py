# SPDX-License-Identifier: Apache-2.0
"""Ungated local expert program, using the TP8 FP4 body and a local BF16 epilogue."""

from .._internal.core_grid import TRACK_F_GRID, CoreGrid
from .._internal.vector import launch
from .config import FP4MoEConfig
from .fp4_moe import (
    DSPARK_ROUTES,
    TARGET_ROUTES,
)


def compile_local_fp4(
    config: FP4MoEConfig, *, draft: bool, batched: bool, rows: int | None = None, grid: CoreGrid = TRACK_F_GRID
):
    """Submit padded six-row groups with AscendC. The stream orders full kernel launches."""
    if config == FP4MoEConfig(pramp_mode=0):
        from .._internal import ascendc

        if rows is not None and rows not in ((5, 7) if draft else (6, 8)):
            raise ValueError("Invalid local MoE row count")
        suffix = f"_t{rows}" if rows in (7, 8) else ""
        aot = ascendc.program(f"local_fp4_{'draft' if draft else 'target'}{suffix}", grid)
        if aot is not None:
            if not batched:
                return lambda *args: aot(*args, 0)

            def _run_batched(*args):
                for group in range(args[0].shape[0]):
                    aot(*args, group)

            return _run_batched
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_local_fp4")


class _PadLocalIds:
    def __getitem__(self, grid):
        if grid != (1,):
            raise ValueError("Expected one tail group")
        return self.__call__

    def __call__(self, tail, live_routes, DRAFT, ROUTES):
        import torch

        if (
            tail.dtype != torch.int64
            or not tail.is_contiguous()
            or tail.numel() < ROUTES
            or (DSPARK_ROUTES if DRAFT else TARGET_ROUTES) != ROUTES
            or not 0 < live_routes < ROUTES
            or live_routes % (3 if DRAFT else 6)
        ):
            raise ValueError("Expected a partially populated local int64 route group")
        launch("moe_pad", tail, live_routes, ROUTES, DRAFT)


pad_local_ids = _PadLocalIds()
