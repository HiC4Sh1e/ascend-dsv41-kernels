# SPDX-License-Identifier: Apache-2.0
"""Gather two registered RoPE pairs into their existing graph buffers."""

import torch

from .._internal import ascendc


def _launch(name, *args):
    # Scalar pointer fields let optional buffers remain null across graph capture.
    program = ascendc.program(name)
    if program is None:
        raise RuntimeError(f"Missing {name} in libdsv41_ascendc_aot.so. Run make -C ascendc install")
    device = torch.npu.current_stream().device
    flat = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.device != device:
                raise ValueError(f"{name} requires tensors on {device}")
            flat.append(arg.data_ptr())
        else:
            flat.append(0 if arg is None else arg)
    program(*flat)


def gather_rope_rows(positions: torch.Tensor, pairs: tuple) -> bool:
    """Gather two FP32 RoPE table pairs into preallocated [T, 64] views."""
    if len(pairs) != 2 or not positions.is_contiguous():
        return False
    (c0, s0, out0), (c1, s1, out1) = pairs
    sources = (c0, s0, c1, s1)
    outputs = (*out0, *out1)
    capacity = c0.shape[0]
    t = positions.shape[0]
    if not 0 < capacity <= 1048576:
        return False
    if any(x.shape != (capacity, 1, 1, 64) for x in sources):
        return False
    if any(x.shape != (t, 1, 1, 64) for x in outputs):
        return False
    if any(
        x.device != positions.device or x.dtype != torch.float32 or not x.is_contiguous() for x in (*sources, *outputs)
    ):
        return False
    if positions.dtype not in (torch.int32, torch.int64):
        return False
    if t:
        _launch("gather_rope_rows", positions, *sources, *outputs, t, capacity, positions.dtype == torch.int64)
    return True
