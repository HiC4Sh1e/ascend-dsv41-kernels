# SPDX-License-Identifier: Apache-2.0
"""Expert-major TP8 MXFP8 prefill over the Resident MXFP4 planes."""

import ctypes as ct
from functools import cache

import torch
import torch_npu

from .._internal.ascendc import _library


@cache
def _kernel(device):
    lib = _library()
    ptr = ct.c_void_p
    handle = (ptr * 2)()
    lib.dsv41_w4a8_load.argtypes = [ptr, ct.c_int]
    lib.dsv41_w4a8_prefill.argtypes = [ptr, ptr, ptr, ct.c_size_t]
    lib.dsv41_resident_unload.argtypes = [ptr]
    rc = lib.dsv41_w4a8_load(handle, 1)
    if rc:
        raise RuntimeError(f"Native W4A8 prefill load failed {rc}")
    return handle


def grouped(q, sx, ends, prob, planes, rank):
    handle = _kernel(q.device)
    stream = torch.npu.current_stream().npu_stream
    rows = q.size(0)
    mid = torch.empty((rows, 320), dtype=torch.uint8, device=q.device)
    scale = mid.new_empty((rows // 16 + 384, 160))
    out = mid.new_empty((rows, 5120), dtype=torch.float32)
    for down in (0, 1):
        w, sw = planes[down * 2 : down * 2 + 2]
        tensors = q, sx, w, sw, ends, prob, mid, scale, out
        packet = (ct.c_uint64 * 11)(*(t.data_ptr() for t in tensors), rank, down)
        rc = _library().dsv41_w4a8_prefill(handle, stream, packet, ct.sizeof(packet))
        if rc:
            raise RuntimeError(f"Native W4A8 prefill stage {down} failed {rc}")
    return out


def resident_prefill_w4a8(hidden, ids, probabilities, planes, rank):
    result = torch.empty_like(hidden)
    for first in range(0, hidden.size(0), 1024):
        sl = slice(first, first + 1024)
        x = hidden[sl].contiguous()
        values, order = torch.sort(ids[sl].reshape(-1).float())
        ends = torch_npu.npu_moe_compute_expert_tokens(values.int(), 384)
        ends = torch.nn.functional.pad(ends.int(), (1, 0))
        prob = probabilities[sl].reshape(-1).float().index_select(0, order)
        q, sx = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        tokens = order.int() // 6

        def expand(t, x=x, tokens=tokens):
            return t.view(len(x), -1).view(torch.int32).index_select(0, tokens).view(torch.uint8)

        down = grouped(expand(q), expand(sx), ends, prob, planes, rank)
        inverse = torch.empty_like(order)
        inverse.scatter_(0, order, torch.arange(len(order), device=x.device))
        result[sl] = down.index_select(0, inverse).view(len(x), 6, 5120).sum(1).bfloat16()
    return result
