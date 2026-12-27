# SPDX-License-Identifier: Apache-2.0
"""TP8 eager target prefill. The six-row route group defines the numerical contract."""

import torch

from .._internal.vector import launch
from .fp4_moe import KP, N_UP, TARGET_EXPERTS, TARGET_ROUTES, TARGET_TOKENS, TARGET_TOPK, H
from .prefill_cube import CHUNK_TOKENS, SLICES, compile_grouped_fp4
from .prefill_vector import compile_prefill_vector


def _prefill_chunk(x, ids, prob, weights, factor, output, cores):
    import torch_npu

    tokens = x.shape[0]
    routes = tokens * TARGET_TOPK
    device = x.device

    def alloc(*shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device=device)

    values, order = torch.sort(ids.reshape(-1).float())
    ends = torch_npu.npu_moe_compute_expert_tokens(values.int(), TARGET_EXPERTS)
    ends = torch.nn.functional.pad(ends.int(), (1, 0))
    inverse = torch.empty_like(order, dtype=torch.int32)
    inverse.scatter_(0, order, torch.arange(routes, device=device, dtype=torch.int32))
    counts = torch.empty_like(inverse)
    plan = torch.empty_like(inverse)
    ordered_prob = alloc(routes, dtype=torch.float32)
    launch("moe_plan", ids, prob, inverse, counts, ordered_prob, plan, routes // TARGET_ROUTES)

    q = alloc(tokens * SLICES, H // 2)
    sf = alloc(tokens * SLICES, H // 32)
    compile_prefill_vector(cores * 2, False)(x, q, sf)
    token_idx = order.int() // TARGET_TOPK

    def expand(plane):
        # Preserve the packed bytes. Route the four rows as a single activation.
        data = plane.view(torch.int32).view(tokens, -1)
        return data.index_select(0, token_idx).view(torch.uint8).view(routes * SLICES, -1)

    gu = alloc(routes * SLICES, N_UP, dtype=torch.bfloat16)
    compile_grouped_fp4(cores, False)(expand(q), expand(sf), weights.w13, weights.s13, ends, gu)
    dq = alloc(routes * SLICES, KP // 2)
    dsf = alloc(routes * SLICES, 32)
    compile_prefill_vector(cores * 2, True)(gu, ordered_prob, counts, dq, dsf, float(factor))
    del gu, q, sf
    down = alloc(routes * SLICES, H, dtype=torch.float32)
    compile_grouped_fp4(cores, True)(dq, dsf, weights.w2, weights.s2, ends, down)
    launch("moe_combine", down, plan, output, tokens)


def run_prefill(hidden, ids, probabilities, weights, factor, cores):
    """Bound scratch independently of prompt length, never split an original six-token group."""
    from .local_fp4 import pad_local_ids

    tokens = hidden.shape[0]
    pad = -tokens % TARGET_TOKENS
    ids = ids.to(torch.int64).contiguous()
    probabilities = probabilities.float().contiguous()
    if pad:
        hidden = torch.nn.functional.pad(hidden, (0, 0, 0, pad))
        ids = torch.nn.functional.pad(ids, (0, 0, 0, pad))
        probabilities = torch.nn.functional.pad(probabilities, (0, 0, 0, pad))
        pad_local_ids[(1,)](ids[-TARGET_TOKENS:], (TARGET_TOKENS - pad) * TARGET_TOPK, False, TARGET_ROUTES)
    out = torch.empty_like(hidden)
    for first in range(0, tokens, CHUNK_TOKENS):
        chunk = slice(first, first + CHUNK_TOKENS)
        _prefill_chunk(hidden[chunk], ids[chunk], probabilities[chunk], weights, factor, out[chunk], cores)
    return out[:tokens]
