# SPDX-License-Identifier: Apache-2.0
"""One-launch TP8 Verify for the five- and seven-draft-token counted paths."""

from collections.abc import Callable
from typing import Any

from .._internal.core_grid import CoreGrid


def compile_fused_verify(
    idx_int64: bool,
    stage_config: bool | tuple[int, ...] | None,
    tagged: bool,
    pause: int,
    grid: CoreGrid,
    rows: int = 6,
) -> Callable[..., Any]:
    """Compile counted TP8 sampling with optional post-stage and a fixed wire protocol."""
    stage = bool(stage_config)
    if pause == 8 and rows in (6, 8):
        from .._internal import ascendc

        dtype = "i64" if idx_int64 else "i32"
        layout = "staged" if stage else "plain"
        tag = f"verify_fused_{dtype}_{layout}_{'tagged' if tagged else 'ring'}"
        return ascendc.program(tag + ("_t8" if rows == 8 else ""), grid)
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_fused_verify")


def compile_resolve(m: int, pause: int) -> Callable[..., Any]:
    """Compile the uncounted or variable-length TP8 verifier for six or seven rows."""
    if m == 6 and pause == 8:
        from .._internal import ascendc

        return ascendc.program("verify_resolve_t6")
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_resolve")
