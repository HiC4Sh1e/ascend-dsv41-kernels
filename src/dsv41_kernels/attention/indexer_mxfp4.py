# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MXFP4 query quantization for the DeepSeek V4.1 A5 indexer."""

from __future__ import annotations

import torch

from .rope_rows import _launch

# Eight packed K/scale pairs per A5 fold group.
FOLDED_GROUP_ROWS = 8
FOLDED_ROW_BYTES = FOLDED_GROUP_ROWS * (64 + 4)

_INDEXER_WIDTH = 128
_GROUP_SIZE = 32
_GROUP_COUNT = _INDEXER_WIDTH // _GROUP_SIZE
_PACKED_WIDTH = _INDEXER_WIDTH // 2


def _input_type(x: torch.Tensor) -> int:
    # Matches indexer::InputType.
    if x.dtype == torch.bfloat16:
        return 0
    if x.dtype == torch.float32:
        return 1
    if x.dtype == torch.float16:
        return 2
    raise ValueError(f"Unsupported indexer dtype {x.dtype}")


def quantize_mxfp4_indexer(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous 128-wide rows to packed E2M1 and E8M0 scales.

    The result preserves the caller's leading dimensions: data has a final
    width of 64 bytes and scale has a final width of four bytes.
    """
    if x.shape[-1] != _INDEXER_WIDTH:
        raise ValueError(f"MXFP4 indexer width must be {_INDEXER_WIDTH}, got {x.shape[-1]}")
    contiguous = x.contiguous()
    rows = contiguous.numel() // _INDEXER_WIDTH
    data_i8 = torch.empty((rows, _PACKED_WIDTH), dtype=torch.int8, device=x.device)
    packed_scale = torch.empty((rows,), dtype=torch.int32, device=x.device)
    if rows:
        _launch("quantize_mxfp4_indexer", contiguous, data_i8, packed_scale, rows, _input_type(x))
    leading_shape = tuple(x.shape[:-1])
    data = data_i8.view(torch.uint8).reshape(*leading_shape, _PACKED_WIDTH)
    scale = packed_scale.view(torch.uint8).reshape(*leading_shape, _GROUP_COUNT)
    return data, scale


def write_mxfp4_indexer_cache(
    x: torch.Tensor,
    slots: torch.Tensor,
    data_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    *,
    dense_query: tuple[torch.Tensor, torch.Tensor] | None = None,
    folded: torch.Tensor | None = None,
    decode_kv: tuple[torch.Tensor, ...] | None = None,
    decode_index_norm: tuple[torch.Tensor, float] | None = None,
    projection: torch.Tensor | None = None,
    fused_cache_publish: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Quantize ``x[T,128]`` and write strided A5 cache planes in one launch."""
    if x.ndim != 2 or x.shape[1] != _INDEXER_WIDTH:
        raise ValueError(f"index K must be [T,{_INDEXER_WIDTH}], got {tuple(x.shape)}")
    if slots.shape != (x.shape[0], 2) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slots must be INT32/64[T,2], got {slots.dtype}{tuple(slots.shape)}")
    expected_data_tail = (1, _PACKED_WIDTH)
    expected_scale_tail = (1, _GROUP_COUNT)
    if data_cache.ndim != 4 or tuple(data_cache.shape[2:]) != expected_data_tail:
        raise ValueError(f"data cache must end in {expected_data_tail}, got {tuple(data_cache.shape)}")
    if scale_cache.ndim != 4 or tuple(scale_cache.shape[2:]) != expected_scale_tail:
        raise ValueError(f"scale cache must end in {expected_scale_tail}, got {tuple(scale_cache.shape)}")
    if data_cache.dtype != torch.uint8 or scale_cache.dtype != torch.uint8:
        raise ValueError("A5 index cache data and scale planes must be uint8")
    if folded is not None:
        pages, rows = data_cache.shape[:2]
        if rows % FOLDED_GROUP_ROWS:
            raise ValueError("A5 index page size must be divisible by eight")
        expected_folded = (pages, rows // FOLDED_GROUP_ROWS, 1, FOLDED_ROW_BYTES)
        if (
            folded.shape != expected_folded
            or folded.stride(-1) != 1
            or folded.dtype != torch.uint8
            or folded.device != data_cache.device
        ):
            raise ValueError("A5 folded index cache requires a byte plane with eight K/scale pairs per group")
    query_sf = weights = dense_sf = bf16_weights = None
    if dense_query is not None:
        sf, w = dense_query
        if (
            w.shape == (x.shape[0], 32)
            and w.dtype == torch.float32
            and w.is_contiguous()
            and sf.shape in ((*w.shape, 2, 2), (*w.shape, 4))
            and sf.dtype == torch.uint8
            and sf.is_contiguous()
            and sf.storage_offset() % 4 == 0
        ):
            query_sf = sf.view(-1, 4).view(torch.int32)
            weights = w
            dense_sf = torch.empty_strided((w.numel(), 2), (1, w.numel()), dtype=torch.int16, device=w.device)
            bf16_weights = torch.empty_like(w, dtype=torch.bfloat16)
    if decode_kv is not None and x.shape[0] not in (6, 7):
        raise ValueError("joint cache writes require six or seven decode rows")
    if projection is not None and (
        decode_kv is None
        or decode_index_norm is None
        or x.shape[0] not in (6, 7)
        or projection.shape != (128, 512)
        or projection.dtype != torch.bfloat16
        or projection.device != x.device
        or not projection.is_contiguous()
    ):
        raise ValueError("unexpected index K projection layout")
    norm_weight, norm_eps = decode_index_norm if decode_index_norm is not None else (None, 0.0)
    if norm_weight is not None and (
        decode_kv is None
        or norm_weight.shape != (_INDEXER_WIDTH,)
        or norm_weight.dtype != x.dtype
        or x.dtype != torch.bfloat16
        or norm_weight.device != x.device
        or not norm_weight.is_contiguous()
    ):
        raise ValueError("joint index normalization requires a contiguous index norm weight")
    if x.shape[0]:
        latent, cos, sin, flat, cache = decode_kv if decode_kv is not None else (None,) * 5
        direct = projection is not None and x.shape[0] == 6 and fused_cache_publish
        if decode_kv is not None:
            if (
                latent.dtype != torch.bfloat16
                or not latent.is_contiguous()
                or latent.numel() < x.shape[0] * 512
                or flat.dtype not in (torch.int32, torch.int64)
                or flat.numel() < x.shape[0]
                or cache.dtype != torch.uint8
                or cache.ndim < 2
                or cache.shape[1] == 0
                or min(cos.numel(), sin.numel()) < x.shape[0] * 64
            ):
                raise ValueError("Invalid joint latent, rotation, slot or compressed cache layout")
            cos, sin, flat = cos.float().contiguous(), sin.float().contiguous(), flat.contiguous()
        # The Cube writes this private BF16 boundary before the vector launch.
        # x can be an arbitrary placeholder when projection is present.
        keys = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16) if projection is not None else x.contiguous()
        _launch(
            "write_mxfp4_indexer_cache",
            keys,
            slots.contiguous(),
            data_cache,
            scale_cache,
            folded,
            query_sf,
            weights,
            dense_sf,
            bf16_weights,
            latent,
            cos,
            sin,
            flat,
            cache,
            projection,
            norm_weight,
            data_cache.stride(0),
            data_cache.stride(1),
            scale_cache.stride(0),
            scale_cache.stride(1),
            folded.stride(0) if folded is not None else 0,
            folded.stride(1) if folded is not None else 0,
            cache.stride(0) if cache is not None else 0,
            cache.shape[1] if cache is not None else 0,
            x.shape[0],
            _input_type(keys),
            slots.dtype == torch.int64,
            flat is not None and flat.dtype == torch.int64,
            direct,
            norm_eps,
        )
    return None if dense_sf is None else (dense_sf, bf16_weights)
