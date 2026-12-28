# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Weight packing and cache views for fused QKV projection."""

from __future__ import annotations

import torch

H_DIM = 5120
Q_A_WIDTH = 1280
SWA_KV_WIDTH = 512
QKV_WIDTH = Q_A_WIDTH + SWA_KV_WIDTH  # 1792
Q_OUT_WIDTH = 4096
NUM_HEADS = 8
HEAD_DIM = 512
SWA_BLOCK_TOKENS = 128
SWA_ROW_BYTES = 544
SWA_ROW_UNITS = SWA_ROW_BYTES // 32  # 17

SUPPORTED_ROWS = (5, 6)
SUPPORTED_SF_STRIDES = (5, 6, 32)


def pack_qkv_32aic_5chunk(
    w_qkv: torch.Tensor,
    ws_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack (1792, 5120) FP8 weight & scale into 32-AIC Split-K=2 5-chunk 1D NZ layout."""
    if w_qkv.shape != (QKV_WIDTH, H_DIM):
        raise ValueError(f"Expected w_qkv shape {(QKV_WIDTH, H_DIM)}, got {tuple(w_qkv.shape)}")
    w_u8 = w_qkv.contiguous().view(torch.uint8)
    u = w_u8.reshape(16, 112 // 16, 16, 2, 5, 512 // 32, 32)
    w_nz = u.permute(0, 3, 4, 5, 1, 2, 6).contiguous().reshape(-1)

    if ws_qkv.dtype == torch.int16 and ws_qkv.shape == (QKV_WIDTH, H_DIM // 64):
        s_u8 = ws_qkv.contiguous().view(torch.uint8).reshape(QKV_WIDTH, H_DIM // 32)
    elif ws_qkv.dtype == torch.uint8 and ws_qkv.shape == (QKV_WIDTH, H_DIM // 32):
        s_u8 = ws_qkv.contiguous()
    else:
        raise ValueError(f"Unsupported ws_qkv dtype/shape: {ws_qkv.dtype} {tuple(ws_qkv.shape)}")
    s_32 = s_u8.reshape(16, 112, 2, 80).permute(0, 2, 1, 3).contiguous().reshape(32, 112, 80)
    return w_nz, s_32


def pack_qb_32aic_1d_nz(
    w_qb: torch.Tensor,
    ws_qb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Q-B weight and scale into 32-AIC 1D NZ (128x1280/core)."""
    if w_qb.shape == (Q_A_WIDTH, Q_OUT_WIDTH):
        w_row = w_qb.T.contiguous()
    elif w_qb.shape == (Q_OUT_WIDTH, Q_A_WIDTH):
        w_row = w_qb.contiguous()
    else:
        raise ValueError(f"Unsupported w_qb shape: {tuple(w_qb.shape)}")
    u = w_row.view(torch.uint8).reshape(32, 128 // 16, 16, Q_A_WIDTH // 32, 32)
    w_nz = u.permute(0, 3, 1, 2, 4).contiguous().reshape(-1)

    if ws_qb.shape == (Q_A_WIDTH // 64, Q_OUT_WIDTH, 2) and ws_qb.dtype == torch.uint8:
        s_u8 = ws_qb.transpose(0, 1).contiguous().reshape(Q_OUT_WIDTH, Q_A_WIDTH // 32)
    elif ws_qb.shape == (Q_OUT_WIDTH, Q_A_WIDTH // 32) and ws_qb.dtype == torch.uint8:
        s_u8 = ws_qb.contiguous()
    else:
        raise ValueError(f"Unsupported ws_qb dtype/shape: {ws_qb.dtype} {tuple(ws_qb.shape)}")
    return w_nz, s_u8


def swa_cache_view_and_gap(cache: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    if cache.device.type != "npu" or cache.element_size() != 1:
        return None
    if cache.ndim == 3:
        if cache.shape[1:] != (SWA_BLOCK_TOKENS, SWA_ROW_BYTES):
            return None
    elif cache.ndim == 4:
        if cache.shape[1:] != (SWA_BLOCK_TOKENS, 1, SWA_ROW_BYTES):
            return None
    else:
        return None
    if cache.stride(1) != SWA_ROW_BYTES or cache.stride(-1) != 1:
        return None
    block_stride = cache.stride(0)
    min_stride = SWA_BLOCK_TOKENS * SWA_ROW_BYTES
    if block_stride < min_stride or (block_stride - min_stride) % 32 != 0:
        return None
    gap_bytes = 0 if cache.is_contiguous() else block_stride - min_stride
    span_bytes = cache.numel() + gap_bytes * (cache.shape[0] - 1)
    if span_bytes % 32 != 0:
        return None
    cache_u8 = cache.view(torch.uint8).as_strided((span_bytes // 32, 32), (32, 1))
    return cache_u8, gap_bytes // 32


def run_qb_rope(
    x: torch.Tensor,
    xs: torch.Tensor,
    weight: torch.Tensor,
    ws: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    raise RuntimeError("No standalone AscendC AOT entry for run_qb_rope")


def run_qkv_prelude(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_scale: torch.Tensor,
    q_gamma: torch.Tensor,
    kv_gamma: torch.Tensor,
    qb_weight: torch.Tensor,
    qb_scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    combined: torch.Tensor,
    padded_scale: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    q_norm: torch.Tensor,
    q_out: torch.Tensor,
    gap_units: int,
    q_eps: float,
    kv_eps: float,
    *,
    scale_stride: int,
    emit_bf16: bool = False,
) -> None:
    raise RuntimeError("No standalone AscendC AOT entry for run_qkv_prelude")


def run_qnorm_mx6(
    q_a: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    with_out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    raise RuntimeError("No standalone AscendC AOT entry for run_qnorm_mx6")
