"""Project the 6-row consumer, then run folded QSLI over L20 candidates."""

import torch


def compile_indexed(stride, rows=6):
    if rows in (6, 8) and stride in (rows, 32):
        from .._internal import ascendc

        return ascendc.program(f"qkv_prelude_idx_s{stride}" + ("_t8" if rows == 8 else ""))
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_indexed")


def project_indexed(args, stride, hidden, weights):
    rows = hidden.shape[0]
    query = hidden.new_empty((rows, 2048), dtype=torch.uint8)
    scales = hidden.new_empty((rows, 128), dtype=torch.uint8)
    head = hidden.new_empty((rows, 32), dtype=torch.float32)
    compile_indexed(stride, rows)(
        *args, hidden, *weights, hidden.new_empty((16 * rows, 32), dtype=torch.float32), query, scales, head
    )
    return args[17].view(rows, 8, 512), query.view(rows, 32, 64), scales.view(rows, 32, 2, 2), head
