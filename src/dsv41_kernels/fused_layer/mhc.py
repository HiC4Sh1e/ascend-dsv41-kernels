# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Standalone mHC entry point. Decoder kernels own the fused mHC tail."""

import torch


def run_mhc_into(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    new_residual: torch.Tensor,
    y_bf16: torch.Tensor,
    new_post: torch.Tensor,
    new_comb: torch.Tensor,
    new_pre: torch.Tensor,
    *,
    scratch: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_gemm_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    raise RuntimeError("No standalone AscendC AOT entry for run_mhc_into")
