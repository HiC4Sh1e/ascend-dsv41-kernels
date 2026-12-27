# SPDX-License-Identifier: Apache-2.0
"""Flat AOT addresses for mixed-width metadata and optional graph buffers."""

import torch

from . import ascendc


def index(tensor):
    if tensor is None:
        return None, 0
    if tensor.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected int32 or int64 metadata")
    return tensor, tensor.element_size()


def launch(name, *args):
    program = ascendc.program(name)
    if program is None:
        raise RuntimeError(f"Missing {name} AOT kernel. Rebuild with make -C ascendc install")
    # Resolve the stream once. Raw stream lookup flushes the task queue,
    # preserving ordering with preceding torch operations on this stream.
    if args[0].device.type == "npu":
        import torch_npu

        idx = torch.npu.current_device()
        device = torch.device("npu", idx)
        stream = torch_npu._C._npu_getCurrentRawStream(idx)
    else:
        current = torch.npu.current_stream()
        device, stream = current.device, current.npu_stream
    flat = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.device != device:
                raise ValueError(f"{name} requires all tensors on {device}")
            flat.append(arg.data_ptr())
        else:
            flat.append(0 if arg is None else arg)
    program.flat(*flat, stream)
