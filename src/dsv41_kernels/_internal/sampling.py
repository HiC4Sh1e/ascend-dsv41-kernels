# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative sampling AOT bindings. Device arithmetic lives in sampling_rng.hpp."""

import torch

from .ascendc import program


def index(tensor):
    if tensor is None:
        return 0, 0
    if tensor.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected int32 or int64 metadata")
    return tensor.data_ptr(), tensor.element_size()


def score(tensor):
    if tensor is None:
        return 0, 0
    return tensor.data_ptr(), {torch.float32: 4, torch.float16: 2, torch.bfloat16: 1}[tensor.dtype]


def launch(name, blocks, *operands):
    """Pass checked device addresses as uint64_t, preserving optional null operands."""
    kernel = program(name)
    if kernel is None:
        raise RuntimeError(f"Missing AscendC AOT program {name}")
    device = torch.npu.current_stream().device
    args = []
    for operand in operands:
        if isinstance(operand, torch.Tensor):
            if operand.device != device:
                raise ValueError(f"{name} requires tensors on {device}")
            args.append(operand.data_ptr())
        elif isinstance(operand, tuple):
            args.extend(operand)
        else:
            args.append(0 if operand is None else operand)
    kernel(blocks, *args)
