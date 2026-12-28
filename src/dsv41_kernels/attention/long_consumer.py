"""Project the 6-row consumer, then run folded QSLI over L20 candidates."""

import torch


def compile_indexed(stride):
    if stride in (6, 32):
        from .._internal import ascendc

        return ascendc.program(f"qkv_prelude_idx_s{stride}")
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_indexed")


def project_indexed(args, stride, hidden, weights):
    query = hidden.new_empty((6, 2048), dtype=torch.uint8)
    scales = hidden.new_empty((6, 128), dtype=torch.uint8)
    head = hidden.new_empty((6, 32), dtype=torch.float32)
    compile_indexed(stride)(
        *args, hidden, *weights, hidden.new_empty((96, 32), dtype=torch.float32), query, scales, head
    )
    return args[17].view(6, 8, 512), query.view(6, 32, 64), scales.view(6, 32, 2, 2), head
