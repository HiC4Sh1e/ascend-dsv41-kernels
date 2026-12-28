# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate kernels for unrotated BF16 Engram activations."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.vector import launch


def fused_engram_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    *,
    writeback: bool = False,
    hc_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Gate [T,H,D] residuals using [T,(H+1)*D] KV and [H,D] weights.

    HC post reads all four branches before rounding. It requires a disjoint
    destination. Ordinary writeback may alias each contiguous residual row.
    """
    tokens, branches, dim = hidden.shape
    check_device(hidden, kv, q_weight, k_weight, token_mask)
    if (
        kv.shape != (tokens, (branches + 1) * dim)
        or q_weight.shape != (branches, dim)
        or k_weight.shape != (branches, dim)
        or token_mask.numel() < tokens
        or token_mask.ndim != 1
    ):
        raise ValueError("Incompatible Engram gate operands")
    if hc_post is not None:
        check_device(hidden, *hc_post)
        if branches != 4:
            raise ValueError("HC post requires four branches")
        check_tensor(hc_post[0], (tokens, dim), torch.bfloat16)
        check_tensor(hc_post[1], (tokens, 4), torch.float32)
        check_tensor(hc_post[2], (tokens, 4, 4), torch.float32)
    if hidden.stride(-1) != 1 or kv.stride(-1) != 1:
        raise ValueError("fused Engram gate requires contiguous hidden/key channels")
    if writeback and (hc_post is not None or not hidden.is_contiguous()):
        raise ValueError("Engram gate writeback requires disjoint contiguous residual rows")
    output = hidden if writeback else torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    post_x, post, comb = hc_post if hc_post is not None else (None, None, None)
    if tokens:
        if any(t.dtype != torch.bfloat16 for t in (hidden, kv, q_weight, k_weight)):
            raise TypeError("Expected BF16 Engram activations and weights")
        if token_mask.dtype not in (torch.bool, torch.uint8):
            raise TypeError("Expected a byte or boolean token mask")
        launch(
            "engram_residual_gate",
            hidden,
            kv,
            q_weight,
            k_weight,
            token_mask,
            output,
            post_x,
            post,
            comb,
            hidden.stride(0),
            hidden.stride(1),
            kv.stride(0),
            *q_weight.stride(),
            *k_weight.stride(),
            token_mask.stride(0),
            dim,
            branches,
            eps,
            dim**-0.5,
            tokens,
        )
    return output
