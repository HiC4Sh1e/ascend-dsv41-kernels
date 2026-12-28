# SPDX-License-Identifier: Apache-2.0
"""Standalone C2 entry points. Decode compression runs inside source publication."""

import torch


def project_t6(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    raise RuntimeError("No standalone AscendC AOT entry for project_t6")


def run_c2_compress(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    projected: torch.Tensor,
    gamma: torch.Tensor,
    metadata: torch.Tensor,
    ring: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> None:
    raise RuntimeError("No standalone AscendC AOT entry for run_c2_compress")
