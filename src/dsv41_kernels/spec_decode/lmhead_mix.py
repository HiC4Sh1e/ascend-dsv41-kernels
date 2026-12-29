# SPDX-License-Identifier: Apache-2.0
"""MIX BF16 LMHead fusing HcPost-Collapse + RMSNorm (+ hidden aux means + optional greedy winners).

The stream chooses a 28/56, 32/64 or 36/72 specialization. T=6 needs
60 logical vector jobs. On 28/56 the first four workers retain an extra
BF16 tile and gamma slice in UB across the common RMS barrier.

Original 32/64 schedule:
- 60 AIVs (T=6) or 50 AIVs (T=5) run bit-exact FP32 HcPost collapse + RMSNorm (~5.5 us).
- Concurrently, 32 AICs prefetch the first 4 BF16 LMHead weight blocks (256 KiB) into a
  depth-5 L1 RingBuffer, hiding the entire collapse+norm latency behind HBM weight reads.
- After AIV->AIC handshake, AICs run the 4-tile BF16 GEMM with continuous 4-block lookahead
  across all 4 tiles, while AIVs execute 3x Target aux_hidden_states means (and optional
  R22 greedy argmax stripes) completely hidden in the AIC shadow.
"""

from collections.abc import Callable
from typing import Any

import torch

from .._internal.ascendc import program
from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import CoreGrid, stream_grid

_MIX_RMS_SYNC = 4
_MIX_NORM_SYNC = 5


def compile_mix_lmhead(
    rows: int, *, has_aux: bool = False, greedy: bool = False, grid: CoreGrid | None = None
) -> Callable[..., Any]:
    """Select a resident specialization before the first launch or graph capture."""
    if rows not in (5, 6, 7, 8) or (greedy and rows not in (6, 8)):
        raise ValueError("Unsupported MIX LMHead specialization")
    selected = stream_grid(torch.npu.current_stream(), grid)
    if rows in (6, 8) or not has_aux:
        name = f"mix_t{rows}" + ("_aux" if has_aux else "") + ("_greedy" if greedy else "")
        fn = program(name, selected)
        if fn is not None:
            return fn
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_mix_lmhead")


def run_tp8_mix_lmhead(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    *,
    aux_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    aux_outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[torch.Tensor] | None = None,
    greedy: bool = False,
    grid: CoreGrid | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor] | None]:
    """Run fused HcPost-Collapse + RMSNorm + BF16 LMHead (+ optional 3x aux means + greedy winners).

    Returns ``(logits_shard [rows, 16160], greedy_pairs [1, 96] | None, aux_means [3 x (rows, 5120)] | None)``.
    """
    rows = x.shape[0]
    if rows not in (5, 6, 7, 8):
        raise ValueError(f"MIX LMHead requires 5 draft or 6 target rows, got {rows}")
    if greedy and rows not in (6, 8):
        raise ValueError("Greedy winners fusion requires 6 target rows")
    has_aux = aux_inputs is not None
    check_device(x, residual, post, comb, pre, gamma, weight, *(aux_inputs or ()), *(aux_outputs or ()))
    check_tensor(x, (rows, 5120), torch.bfloat16)
    check_tensor(residual, (rows, 4, 5120), torch.bfloat16)
    check_tensor(post, (rows, 4), torch.float32)
    check_tensor(comb, (rows, 4, 4), torch.float32)
    check_tensor(pre, (rows, 4), torch.float32)
    check_tensor(gamma, (5120,), torch.bfloat16)
    check_tensor(weight, (16384 * 5120,), torch.bfloat16)
    if aux_inputs is not None:
        if len(aux_inputs) != 3:
            raise ValueError("Expected exactly 3 aux_hidden_states tensors")
        for t in aux_inputs:
            check_tensor(t, (rows, 4, 5120), torch.bfloat16)

    norm_gm = x.new_empty((rows, 5120))
    rms_scr = x.new_empty((rows * 16 * 8,), dtype=torch.float32)
    out = x.new_empty((rows, 16160))
    args: list[Any] = [x, residual, post, comb, pre, gamma, float(eps), weight, norm_gm, rms_scr, out]
    pairs = None
    if greedy:
        pairs = x.new_empty((1, rows * 16), dtype=torch.float32)
        args.append(pairs.view(-1))
    aux_outs: list[torch.Tensor] | None = None
    if aux_inputs is not None:
        if aux_outputs is not None:
            if len(aux_outputs) != 3:
                raise ValueError("Expected exactly 3 aux_outputs tensors")
            for t in aux_outputs:
                check_tensor(t, (rows, 5120), torch.bfloat16)
            aux_outs = list(aux_outputs)
        else:
            aux_outs = [x.new_empty((rows, 5120)) for _ in range(3)]
        args.extend(aux_inputs)
        args.extend(aux_outs)

    fn = compile_mix_lmhead(rows, has_aux=has_aux, greedy=greedy, grid=grid)
    fn(*args)
    return out, pairs, aux_outs
