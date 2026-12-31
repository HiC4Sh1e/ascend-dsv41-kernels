"""Six-row TP8 indexed source projection, compression and A5 cache publication."""

from functools import cache

import torch

from .._internal.core_grid import TRACK_F_GRID, stream_grid


def source_indices(slots: torch.Tensor, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Narrow validated six-row indices on the capture stream, preserving the -1 sentinel."""
    from .._internal.vector import index, launch

    if (
        slots.shape not in ((6, 2), (8, 2))
        or flat.ndim != 1
        or flat.numel() < slots.shape[0]
        or not slots.is_contiguous()
        or not flat.is_contiguous()
    ):
        raise ValueError("Expected contiguous source pairs and six flat indices")
    flat = flat[: slots.shape[0]]
    if slots.shape[0] == 8:
        return slots.int(), flat.int()
    pairs = slots if slots.dtype == torch.int32 else slots.new_empty(slots.shape, dtype=torch.int32)
    linear = flat if flat.dtype == torch.int32 else flat.new_empty(flat.shape, dtype=torch.int32)
    if pairs is not slots or linear is not flat:
        launch("source_indices", *index(slots), *index(flat), pairs, linear)
    return pairs, linear


def c2_reindex_specs(specs):
    """Share QKV inputs and exclude the C1-only gather workspace."""
    return specs[3:-1]


@cache
def compile_source_cache(
    stride, rows, folded, ratio, ring_pages, index64, flat64, reindex_layout=None, ub_publish=False, tokens=6
):
    if tokens in (6, 8) and stride in (tokens, 32) and not index64 and not flat64 and not ub_publish:
        from .._internal import ascendc

        tag = None
        if ratio == 2 and rows == 64 and not folded:
            if reindex_layout is None:
                tag = f"src_cache_c2_plain_s{stride}"
            elif reindex_layout[3] == torch.int64:
                tag = f"src_cache_c2_reidx_s{stride}"
        elif ratio == 1 and rows == 128 and folded and reindex_layout is None:
            tag = f"src_cache_c1_folded_s{stride}"
        if tag is not None:
            return ascendc.program(tag + ("_t8" if tokens == 8 else ""))
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_source_cache")


@cache
def compile_l20_source(
    stride: int, rows: int, folded: bool, index64: bool, flat64: bool, *, ub_publish: bool = True, tokens=6
):
    """Return the short C1 SOURCE kernel with output publication at the tail.

    The caller provides the seven QLI tensors after the regular SOURCE
    arguments. Select only for six live rows with at most 512 visible tokens.
    """
    if (
        tokens in (6, 8)
        and stride in (tokens, 32)
        and rows == 128
        and folded
        and not index64
        and not flat64
        and ub_publish
    ):
        from .._internal import ascendc

        return ascendc.program(f"src_l20_short_s{stride}" + ("_t8" if tokens == 8 else ""))
    raise RuntimeError("Unsupported AscendC AOT specialization for compile_l20_source")


def run_source_cache_publish(
    *args: torch.Tensor | int | float,
    projection_stride: int,
    cache_page_rows: int,
    folded: bool,
    ratio: int,
    ring_pages: int = 0,
    index64: bool = False,
    flat64: bool = False,
    reindex_layout: tuple | None = None,
    short_l20: bool = False,
    ub_publish: bool | None = None,
) -> None:
    """Publish a six-row source projection, compressed KV and index planes.

    For short L20, the caller must provide visibility for six active rows
    bounded by 512 before replay. It owns the candidate plan and all outputs.
    """
    tokens = args[0].shape[0]
    if tokens not in (6, 8) or projection_stride not in (tokens, 32) or cache_page_rows <= 0 or ratio not in (1, 2):
        raise ValueError("Unsupported source projection layout")
    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    if ub_publish is None:
        ub_publish = short_l20
    if short_l20:
        if ratio != 1 or reindex_layout is not None:
            raise ValueError("The L20 publisher is a C1 short-graph specialization")
        program = compile_l20_source(
            projection_stride,
            cache_page_rows,
            folded,
            index64,
            flat64,
            ub_publish=ub_publish,
            tokens=tokens,
        )
    else:
        if ratio == 2 and ring_pages <= 0:
            raise ValueError("C2 publication requires a compressor ring")
        program = compile_source_cache(
            projection_stride,
            cache_page_rows,
            folded,
            ratio,
            ring_pages,
            index64,
            flat64,
            reindex_layout,
            ub_publish,
            tokens=tokens,
        )
    program(*args)
