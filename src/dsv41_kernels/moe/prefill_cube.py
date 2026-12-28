# SPDX-License-Identifier: Apache-2.0
"""Expert-major MXFP4 grouped matmuls over the existing TP8 NZ weight planes."""

# Each input is represented by four independent E2M1 rows, never reduced by Cube.
ROUTES_PER_TILE = 16
SLICES = 4
M = ROUTES_PER_TILE * SLICES
CHUNK_TOKENS = 2052  # A padded 2K chunk fits in one pass with < 1 GiB of FP32 projections.


def compile_grouped_fp4(cores: int, down: bool):
    """Reuse a whole expert NZ tile in L1 across all M tiles assigned to this core."""
    from .._internal import ascendc
    from .._internal.core_grid import CoreGrid

    return ascendc.program("prefill_cube_down" if down else "prefill_cube_up", CoreGrid(cores, 2 * cores))
