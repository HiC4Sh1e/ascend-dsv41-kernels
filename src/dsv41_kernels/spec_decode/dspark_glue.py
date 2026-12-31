# SPDX-License-Identifier: Apache-2.0
"""Opt-in R17A short-decode kernels. All dispatch decisions use static metadata."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.sampling import index, launch


def _supported(x, shape, dtype, device):
    return x.shape == shape and x.dtype == dtype and x.device == device and x.is_contiguous()


def init_hc(
    x: torch.Tensor, ids: torch.Tensor | None, base: int | None, count: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Expand five or six BF16 rows to four branches with an FP32 identity mix."""
    if torch.compiler.is_compiling() or x.device.type != "npu" or x.ndim != 2:
        return None
    t = x.shape[0]
    if t not in (5, 6, 7, 8) or not _supported(x, (t, 5120), torch.bfloat16, x.device):
        return None
    if base is not None and (
        ids is None or ids.dtype not in (torch.int32, torch.int64) or not _supported(ids, (t,), ids.dtype, x.device)
    ):
        return None
    mask = None if base is None else torch.empty((t,), dtype=torch.bool, device=x.device)
    out = torch.empty((t, 4, 5120), dtype=x.dtype, device=x.device)
    mix = torch.empty((t, 4), dtype=torch.float32, device=x.device)
    launch("expand_hc", t * 5, x, index(ids if mask is not None else None), out, mix, mask, base or 0, count, False)
    return out, mix, mask


def collapse_hc(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor | None:
    """Collapse four contiguous BF16 branches with FP32 weights into [T,5120]."""
    if torch.compiler.is_compiling() or x.device.type != "npu" or x.ndim != 3:
        return None
    t = x.shape[0]
    if t not in (5, 6, 7, 8) or not _supported(x, (t, 4, 5120), torch.bfloat16, x.device):
        return None
    if not _supported(mix, (t, 4), torch.float32, x.device):
        return None
    out = torch.empty((t, 5120), dtype=x.dtype, device=x.device)
    launch("collapse_hc", t * 10, None, x, None, None, mix, out)
    return out


def _compile_tail_post(rows):
    """Fused native HcPost and HC collapse on 50 or 60 AIVs."""
    from .._internal import ascendc

    return ascendc.program(f"dspark_tail_post_t{rows}")


def post_collapse_hc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    mix: torch.Tensor,
    *,
    vector_cores: int,
) -> torch.Tensor | None:
    """Apply post, round to BF16 and collapse [T,4,5120] in the same launch."""
    if torch.compiler.is_compiling() or x.device.type != "npu" or x.ndim != 2:
        return None
    t = x.shape[0]
    if t not in (5, 6, 7, 8) or not _supported(x, (t, 5120), torch.bfloat16, x.device):
        return None
    if not all(
        (
            _supported(residual, (t, 4, 5120), torch.bfloat16, x.device),
            _supported(post, (t, 4), torch.float32, x.device),
            _supported(comb, (t, 4, 4), torch.float32, x.device),
            _supported(mix, (t, 4), torch.float32, x.device),
        )
    ):
        return None
    out = torch.empty_like(x)
    if vector_cores == 64:
        _compile_tail_post(t)(x, residual, post, comb, mix, out)
    else:
        launch("collapse_hc", t * 10, x, residual, post, comb, mix, out)
    return out


def aux_mean(x: torch.Tensor) -> torch.Tensor:
    """Compute the FP32 mean of four BF16 HC branches and round back to BF16."""
    if (
        x.device.type != "npu"
        or x.shape[0] not in (6, 8)
        or not _supported(x, (x.shape[0], 4, 5120), torch.bfloat16, x.device)
    ):
        return x.mean(dim=1)
    out = x.new_empty((x.shape[0], 5120))
    launch("collapse_hc", x.shape[0] * 10, None, x, None, None, None, out)
    return out


def run_dspark_glue(
    positions: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
) -> None:
    """Rotate the last 64 channels of three normalized BF16 [6,512] heads in place.

    The two FP32 tables contain one contiguous 64-element row per position.
    Negative positions wrap once. Each replay reads the current six positions.
    """
    check_device(positions, cosine, sine, k0, k1, k2)
    rows = positions.numel()
    if rows not in (6, 8):
        raise ValueError("Expected six or eight positions")
    check_tensor(positions, (rows,))
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected integer positions")
    n = cosine.shape[0]
    if not 0 < n <= 2**24 or cosine.numel() != n * 64:
        raise ValueError("Invalid rotary table length")
    check_tensor(cosine, dtype=torch.float32)
    check_tensor(sine, tuple(cosine.shape), torch.float32)
    for key in (k0, k1, k2):
        check_tensor(key, (rows, 512), torch.bfloat16)
    launch("context_rope", 3 * rows, index(positions), cosine, sine, k0, k1, k2, n)


def write_padding(mask: torch.Tensor, valid: int) -> bool:
    """Mark inactive entries in a contiguous bool vector of at most 128 tokens."""
    if (
        valid not in (5, 6, 7, 8)
        or not valid <= mask.numel() <= 128
        or mask.device.type != "npu"
        or mask.dtype != torch.bool
        or not mask.is_contiguous()
        or torch.compiler.is_compiling()
    ):
        return False
    launch("padding", 1, mask, valid, mask.numel())
    return True


def draft_counts(
    table: torch.Tensor, mapping: torch.Tensor, cu: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Count non-placeholder draft IDs and available verifications for one mapped row."""
    if (
        table.device.type != "npu"
        or table.dtype not in (torch.int64, torch.int32)
        or table.ndim != 2
        or table.shape[1] not in (5, 7)
        or not table.is_contiguous()
        or mapping.dtype not in (torch.int32, torch.int64)
        or cu.dtype not in (torch.int32, torch.int64)
        or not _supported(mapping, (1,), mapping.dtype, table.device)
        or not _supported(cu, (2,), cu.dtype, table.device)
    ):
        return None
    drafted = torch.empty((1,), dtype=torch.int64, device=table.device)
    verified = torch.empty_like(drafted)
    launch(
        "draft_counts_t7" if table.shape[1] == 7 else "draft_counts",
        1,
        index(table),
        index(mapping),
        index(cu),
        drafted,
        verified,
        table.shape[0],
    )
    return drafted, verified


def _compile_m9_tail(rows):
    """Six rows, ten 512-wide tiles per row. Keep all four outputs on the caller stream."""
    from .._internal import ascendc

    return ascendc.program(f"dspark_m9_tail_t{rows}")


def collapse_with_aux(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    mix: torch.Tensor,
    sources: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    vector_cores: int,
) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
    """Collapse six HC rows and average three [6,4,5120] BF16 sources on 64 AIVs."""
    rows = x.shape[0]
    if rows not in (6, 8) or x.device.type != "npu" or len(sources) != 3 or vector_cores != 64:
        return None
    if not (
        _supported(x, (rows, 5120), torch.bfloat16, x.device)
        and all(_supported(t, (rows, 4, 5120), torch.bfloat16, x.device) for t in (residual, *sources))
        and _supported(post, (rows, 4), torch.float32, x.device)
        and _supported(comb, (rows, 4, 4), torch.float32, x.device)
        and _supported(mix, (rows, 4), torch.float32, x.device)
    ):
        return None
    out = torch.empty_like(x)
    means = [torch.empty_like(x) for _ in range(3)]
    _compile_m9_tail(rows)(x, residual, post, comb, mix, out, *sources, *means)
    return out, means
