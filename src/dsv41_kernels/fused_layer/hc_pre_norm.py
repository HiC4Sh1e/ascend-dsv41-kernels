# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pure-AIV 43-core single-barrier Fused HcPre + RMSNorm (+ MXFP8 gemm_sf) kernel.

Replaces npu_hc_pre_v3 + RmsNorm + per_token_cast/DynamicMxQuant at Target L0,
Engram L1, Engram L14, and DSpark L0 (4 sites/step). Supports T in (5, 6), R=4,
H=5120, sinkhorn_iters=20, emit_qkv in (False, True) with 128B-aligned stride=32
column-major int16 scales directly consumed by the TP8 QKV prelude.

"""

from functools import cache
from typing import Any

import torch

from .._internal.core_grid import TRACK_F_GRID, CoreGrid, stream_grid

SUPPORTED_TOKENS = (5, 6, 7, 8)
R_FIXED = 4
H_FIXED = 5120
K_FIXED = R_FIXED * H_FIXED  # 20480
OUT_C = R_FIXED * (R_FIXED + 2)  # 24
ITERS_FIXED = 20

NUM_WORKERS = 40
W_COLS = H_FIXED // NUM_WORKERS  # 128 = 2 x 64 lanes
NUM_SINK = 3
NUM_BLOCKS = NUM_WORKERS + NUM_SINK  # 43 <= 64 AIVs
PART_STRIDE = 32
MAX_T = 6
RMS_OFF_FLOATS = MAX_T * NUM_WORKERS * PART_STRIDE  # 7680
SCRATCH_FLOATS = RMS_OFF_FLOATS + NUM_WORKERS * 8 + 64  # 8064 (~32 KB)
SCRATCH_FLOATS_WIDE = 8 * NUM_WORKERS * PART_STRIDE + NUM_WORKERS * 8 + 64  # 10624 (~42 KB)


def scratch_floats(num_tokens: int) -> int:
    return SCRATCH_FLOATS_WIDE if num_tokens > 6 else SCRATCH_FLOATS


GEMM_SF_UB_STRIDE = 32
GEMM_SF_COLS = H_FIXED // 64  # 80
GEMM_SF_BYTES = GEMM_SF_COLS * GEMM_SF_UB_STRIDE * 2  # 5120 B (128 B / worker)

CACHE_BYPASS = 4
FP4_CTRL_CLEAR_MASK = (1 << 60) | (1 << 48)


@cache
def compile_initial_hc_pre_norm(
    num_tokens: int,
    emit_qkv: bool,
    initial: int = 0,
    wide: bool = False,
) -> Any:
    if num_tokens not in SUPPORTED_TOKENS:
        raise ValueError(f"Unsupported num_tokens={num_tokens}; expected one of {SUPPORTED_TOKENS}")
    t_dim = int(num_tokens)
    from .._internal import ascendc

    if initial == 0 and not emit_qkv:
        return ascendc.program(f"hc_pre_t{t_dim}")
    if emit_qkv and ((t_dim in (6, 8) and initial in (1, 3)) or (t_dim in (5, 7) and initial == 2)):
        return ascendc.program(f"hc_boot_t{t_dim}_m{initial}_{'i64' if wide else 'i32'}")
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_initial_hc_pre_norm")


def run_initial_hc_pre_norm(
    hidden_states: torch.Tensor,
    pre_mix: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    y_bf16: torch.Tensor,
    new_post: torch.Tensor,
    new_comb: torch.Tensor,
    new_pre: torch.Tensor,
    *,
    scratch: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_gemm_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run initial HC for five or six rows into caller-owned output and scratch."""
    t_dim = int(hidden_states.shape[0])
    emit_qkv = out_fp8 is not None
    if emit_qkv:
        assert out_gemm_scale is not None
        fp8_arg = out_fp8
        sf_arg = out_gemm_scale.as_strided((GEMM_SF_COLS * GEMM_SF_UB_STRIDE,), (1,)).view(torch.uint8)
    else:
        fp8_arg = hidden_states.new_empty((t_dim, H_FIXED), dtype=torch.float8_e4m3fn)
        sf_arg = hidden_states.new_empty((GEMM_SF_BYTES,), dtype=torch.uint8)

    program = compile_initial_hc_pre_norm(t_dim, emit_qkv)
    program(
        hidden_states.contiguous(),
        pre_mix.contiguous(),
        projection.data,
        scale.data,
        base.data,
        gamma.data,
        scratch,
        new_pre,
        new_post,
        new_comb,
        y_bf16,
        fp8_arg,
        sf_arg,
        float(norm_eps),
        float(hc_eps),
    )

    return y_bf16, new_post, new_comb, new_pre


def run_hc_boot(
    source: torch.Tensor,
    input_ids: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    *,
    num_tokens: int,
    emit_qkv: bool,
    initial_mode: int,
    scratch: torch.Tensor,
    supplied: torch.Tensor | None = None,
    use_table: torch.Tensor | None = None,
    image_base: int = 0,
    image_count: int = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Fuse token embedding / initial HC expand, image mask, HcPre, RMSNorm and optional MXFP8."""
    if num_tokens not in SUPPORTED_TOKENS:
        raise ValueError(f"Unsupported num_tokens={num_tokens}; expected one of {SUPPORTED_TOKENS}")
    if initial_mode not in (1, 2, 3):
        raise ValueError(f"Unsupported initial_mode={initial_mode}; expected 1, 2, or 3")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected int32 or int64 input_ids")
    residual = source.new_empty((num_tokens, R_FIXED, H_FIXED))
    pre_mix = source.new_empty((num_tokens, R_FIXED), dtype=torch.float32)
    mask = input_ids.new_empty((num_tokens,), dtype=torch.bool)
    y_bf16 = source.new_empty((num_tokens, H_FIXED))
    new_pre = torch.empty_like(pre_mix)
    new_post = torch.empty_like(pre_mix)
    new_comb = pre_mix.new_empty((num_tokens, R_FIXED, R_FIXED))
    fp8 = y_bf16.new_empty((num_tokens, H_FIXED), dtype=torch.float8_e4m3fn)
    sf = y_bf16.new_empty((GEMM_SF_BYTES,), dtype=torch.uint8)
    supplied_arg = y_bf16 if supplied is None else supplied
    selector_arg = mask[:4].view(torch.int32) if use_table is None else use_table
    program = compile_initial_hc_pre_norm(
        num_tokens,
        emit_qkv,
        initial_mode,
        input_ids.dtype == torch.int64,
    )
    program(
        residual,
        pre_mix,
        projection.data,
        scale.data,
        base.data,
        gamma.data,
        scratch,
        new_pre,
        new_post,
        new_comb,
        y_bf16,
        fp8,
        sf,
        source.data,
        input_ids,
        mask.view(torch.uint8),
        supplied_arg,
        selector_arg,
        float(norm_eps),
        float(hc_eps),
    )
    from .._internal.vector import index, launch

    launch("hc_image_mask", *index(input_ids), mask, num_tokens, image_base, image_base + image_count)
    if emit_qkv:
        gemm_sf = sf.view(torch.int16).view(GEMM_SF_COLS, GEMM_SF_UB_STRIDE).T[:num_tokens]
        return residual, pre_mix, mask, y_bf16, new_pre, new_post, new_comb, fp8, gemm_sf
    return residual, pre_mix, mask, y_bf16, new_pre, new_post, new_comb, None, None


@cache
def compile_gate_hc(with_post: bool = True, grid: CoreGrid = TRACK_F_GRID):
    from .._internal import ascendc

    return ascendc.program("hc_gate_post" if with_post else "hc_gate_nopost", grid)


def run_gate_hc_tail_collapse(
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    scratch: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    normalized: torch.Tensor,
    fp8: torch.Tensor,
    fp8_scale: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    active_mask: torch.Tensor,
    out: torch.Tensor,
    x: torch.Tensor,
    additive: torch.Tensor,
    comb_in: torch.Tensor,
    gate_eps: float,
    norm_eps: float,
    hc_eps: float,
    *,
    with_post: bool,
) -> torch.Tensor:
    """Fuse six-row Engram gate and HC collapse using explicitly bound buffers."""
    compile_gate_hc(with_post, stream_grid(torch.npu.current_stream()))(
        hidden,
        pre_mix,
        projection,
        scale,
        base,
        gamma,
        scratch,
        pre,
        post,
        comb,
        normalized,
        fp8,
        fp8_scale,
        kv,
        query_weight,
        key_weight,
        active_mask.view(torch.uint8),
        out,
        x,
        additive,
        comb_in,
        gate_eps,
        norm_eps,
        hc_eps,
    )
    return out
