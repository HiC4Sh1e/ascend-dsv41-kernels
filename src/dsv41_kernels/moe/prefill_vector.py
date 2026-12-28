# SPDX-License-Identifier: Apache-2.0
"""Vector stages shared numerically with the six-row FP4 path."""


def compile_prefill_vector(vectors: int, gate: bool):
    """Apply the same BF16 rounding, E8M0 exponents and adaptive 2/3/4-slice quantizer."""
    from .._internal import ascendc
    from .._internal.core_grid import CoreGrid

    if vectors % 2 == 0:
        return ascendc.program("prefill_vec_gate" if gate else "prefill_vec_x", CoreGrid(vectors // 2, vectors))
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_prefill_vector")
