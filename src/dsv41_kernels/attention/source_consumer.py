# SPDX-License-Identifier: Apache-2.0
"""C1/C2 index publication and native source-consumer kernels."""

import functools

import torch

from .._internal.core_grid import TRACK_F_GRID, stream_grid
from .qsli_decode import can_decode_qsli
from .rope_rows import _launch


def _publishable(q, common, dst, counts, positions, out, lengths):
    m = q.shape[0]
    cu, used = common["cu_seqlens_q"], common["seqused_k"]
    return (
        m in (6, 7, 8)
        and q.shape == (m, 32, 64)
        and q.dtype == torch.uint8
        and all(
            x is not None and x.is_contiguous() and x.dtype == torch.int32 and x.device == q.device
            for x in (dst, counts, out, lengths)
        )
        and dst.shape == (m, 1, 2048)
        and counts.shape == lengths.shape == (m, 1)
        and out.shape == (m, 512)
        and positions.shape == (m,)
        and positions.is_contiguous()
        and cu.shape == (2,)
        and cu.is_contiguous()
        and used.numel() == 1
        and cu.dtype == used.dtype == torch.int32
        and (m == 7 or can_decode_qsli(q, common, dst, counts, positions, out, lengths))
    )


def publish_full_index(indices, positions, blocks, counts, common, out, lengths, dst, dst_counts, *, short):
    rows = indices.shape[0]
    plan = torch.empty(1024, dtype=torch.int32, device=indices.device) if rows == 6 else None
    _launch(
        "publish_full_index",
        indices,
        positions,
        blocks,
        counts,
        common["cu_seqlens_q"],
        common["seqused_k"],
        out,
        lengths,
        dst,
        dst_counts,
        plan,
        rows,
        short,
        positions.dtype == torch.int64,
    )
    return plan


@functools.lru_cache(16)
def compile_source_consumer(
    rows,
    pages,
    pitch,
    cap,
    pdtype,
    ratio=1,
    prefix_stride=None,
    *,
    body_only=False,
    score_ring_depth=2,
    grid=TRACK_F_GRID,
    gm_bridge=False,
):
    """Keep stock MXFP4 dot and ordered BF16 accumulation. Fuse only candidate selection."""
    if (
        not body_only
        and rows in (6, 8)
        and ratio == 1
        and pdtype == torch.int64
        and prefix_stride in (rows, 32)
        and score_ring_depth == 4
    ):
        from .._internal import ascendc

        return ascendc.program(f"src_consumer_c1_s{prefix_stride}" + ("_t8" if rows == 8 else ""), grid)
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_source_consumer")


def run_qkv_source_consumer(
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
    hidden: torch.Tensor,
    index_weight: torch.Tensor,
    index_scale: torch.Tensor,
    index_head_weight: torch.Tensor,
    index_weight_partial: torch.Tensor,
    index_query: torch.Tensor,
    index_query_scales: torch.Tensor,
    index_query_weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    scores: torch.Tensor,
    out: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Write SWA KV, project Q, and publish C1 TopK in one six-row launch.

    Use the same first 21 arguments as `run_qkv_prelude` with no BF16
    intermediate output. The caller checks the packed TP8 layouts and orders
    the current request's L20 candidate producer before launch. Use
    `pack_qb_32aic_1d_nz` on the dense Indexer Q-B weight and its byte scales
    to prepare `index_weight` and `index_scale` before graph capture. Pass the
    BF16 [32, 5120] NZ head weight as `index_head_weight`.

    All output and scratch buffers are caller-owned. The index weight partial
    is FP32 [96, 32]. Supply the projection's packed index outputs as
    [6, 2048], [6, 128], and [6, 32], and uint16 scores as [6, 32768].
    For context up to 512 the kernel writes direct chronological indices and
    leaves the index projection and score scratch unused.

    Return the BF16 [6, 8, 512] view of `q_out`.
    """
    rows = x_fp8.shape[0]
    if rows not in (6, 8) or positions.shape != (rows,) or scale_stride not in (rows, 32):
        raise ValueError("C1 QKV consumer requires M=6 or 8 and scale stride M or 32")
    query = q_out.view(rows, 8, 512)
    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    program = compile_source_consumer(
        rows,
        key.shape[0],
        key.stride(0),
        table.shape[1],
        positions.dtype,
        prefix_stride=scale_stride,
        score_ring_depth=4,
    )
    program(
        x_fp8,
        x_scale,
        qkv_weight,
        qkv_scale,
        q_gamma,
        kv_gamma,
        qb_weight,
        qb_scale,
        cos,
        sin,
        slots,
        cache,
        combined,
        padded_scale,
        q_quant,
        q_scale,
        q_norm,
        q_out,
        gap_units,
        q_eps,
        kv_eps,
        hidden,
        index_weight,
        index_scale,
        index_head_weight,
        index_weight_partial,
        index_query,
        index_query_scales,
        index_query_weight,
        index_query.view(rows * 32, 64),
        index_query_scales.view(rows * 32, 4),
        index_query_weight,
        key.flatten(1),
        key_scales.flatten(1),
        table,
        positions,
        cu,
        used,
        candidates.view(rows, 2048),
        counts,
        scores,
        out,
        lengths.view(rows),
        scores.new_empty((rows * 128, 8704), dtype=torch.uint8),
    )
    return query


def supports_source_consumer(
    q, qs, w, cache, common, pos, candidates, counts, out, lengths, *, ratio=1, cube_cores: int = 32
):
    """BS1 Flash C2 or a C1 consumer tied to the current L20 producer."""

    rows = q.shape[0]
    if rows not in (6, 7) or len(cache) != (2 if ratio == 2 else 3) or cube_cores != 32:
        return False
    k, ks = cache[:2]
    table, cu, used = common["block_table"], common["cu_seqlens_q"], common["seqused_k"]
    if (
        table is None
        or table.ndim != 2
        or table.shape[0] != 1
        or not 4 <= table.shape[1] <= (8208 if ratio == 1 else 256)
    ):
        return False
    if pos.dtype not in (torch.int32, torch.int64):
        return False
    pages = k.shape[0]
    if (
        k.shape != (pages, 128 // ratio, 1, 64)
        or ks.shape != (pages, 128 // ratio, 1, 4)
        or (ratio == 1 and cache[2].shape != (pages, 16, 1, 544))
        or k.stride()[1:] != (64, 64, 1)
        or ks.stride()[1:] != (4, 4, 1)
        or k.stride(0) != ks.stride(0)
        or k.stride(0) < 8192 // ratio
        or k.stride(0) % 32
        or k.dtype != torch.uint8
        or ks.dtype != torch.uint8
        or k.device != q.device
        or ks.device != q.device
        or q.device.type != "npu"
    ):
        return False
    tensors = (
        (q, (rows, 32, 64), torch.uint8),
        (qs, (rows, 32, 2, 2), torch.uint8),
        (w, (rows, 32), torch.float32),
        (pos, (rows,), pos.dtype),
        (cu, (2,), torch.int32),
        (used, (1,), torch.int32),
        (table, table.shape, torch.int32),
        (candidates, (rows, 1, 2048), torch.int32),
        (counts, (1,) if ratio == 2 else (rows, 1), torch.int32),
        (out, (rows, 512), torch.int32),
        (lengths, (rows, 1), torch.int32),
    )
    return all(
        a is not None and a.shape == shape and a.dtype == dtype and a.device == q.device and a.is_contiguous()
        for a, shape, dtype in tensors
    )


def run_source_consumer(
    q: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    scores: torch.Tensor,
    out: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int = 1,
    score_ring_depth: int = 4,
) -> None:
    raise RuntimeError("Standalone source consumer has no AscendC AOT entry. Use run_qkv_source_consumer.")
