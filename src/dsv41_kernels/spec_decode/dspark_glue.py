# SPDX-License-Identifier: Apache-2.0
"""Opt-in R17A short-decode kernels. All dispatch decisions use static metadata."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.programs import device_program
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
    if t not in (5, 6) or not _supported(x, (t, 5120), torch.bfloat16, x.device):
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
    if t not in (5, 6) or not _supported(x, (t, 4, 5120), torch.bfloat16, x.device):
        return None
    if not _supported(mix, (t, 4), torch.float32, x.device):
        return None
    out = torch.empty((t, 5120), dtype=x.dtype, device=x.device)
    launch("collapse_hc", t * 10, None, x, None, None, mix, out)
    return out


def _compile_tail_post(rows):
    """Fused native HcPost and HC collapse on 50 or 60 AIVs."""
    from .._internal import ascendc

    aot = ascendc.program(f"dspark_tail_post_t{rows}")
    if aot is not None:
        return aot
    return _compile_tail_post_dsl(rows)


@device_program
def _compile_tail_post_dsl(rows):
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, host, kernel, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @kernel(schedmode=1)
    def _post_collapse(x: Tensor, res: Tensor, post: Tensor, comb: Tensor, pre: Tensor, output: Tensor):
        core = dt.int64(get_block_idx())
        row = core // 10
        col = (core % 10) * 512
        hidden = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 512)))
        ff = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
        out = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
        mix = Buffer(MemLoc.UB, dt.float32, make_layout((16,)))
        additive = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        collapse = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        mem_copy(hidden, res.reshape(rows * 4, 5120)[row * 4 : row * 4 + 4, col : col + 512])
        mem_copy(ff, from_tensor(x, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2))
        mem_copy(mix, from_tensor(comb, dt.float32, make_layout((16,)), offset=row * 64))
        mem_copy(additive[:4], from_tensor(post, dt.float32, make_layout((4,)), offset=row * 16))
        mem_copy(collapse[:4], from_tensor(pre, dt.float32, make_layout((4,)), offset=row * 16))
        vec_pipe_barrier(PIPE.ALL)
        r = hidden.reshape(2048)
        with vf(mode="simd"):
            fm = reg.full_mask()
            for c in d.range(0, 512, 64, unroll=2):
                r0 = reg.vcast(reg.vload_unpack(r, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                r1 = reg.vcast(reg.vload_unpack(r, c + 512, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                r2 = reg.vcast(
                    reg.vload_unpack(r, c + 1024, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                r3 = reg.vcast(
                    reg.vload_unpack(r, c + 1536, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                add = reg.vcast(reg.vload_unpack(ff, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                h0 = reg.vmul(r0, reg.vload_broadcast(mix, 0), mask=fm)
                h0 = reg.vmula(h0, r3, reg.vload_broadcast(mix, 12), mask=fm)
                h0 = reg.vmula(h0, r1, reg.vload_broadcast(mix, 4), mask=fm)
                h0 = reg.vmula(h0, r2, reg.vload_broadcast(mix, 8), mask=fm)
                h0 = reg.vmula(h0, add, reg.vload_broadcast(additive, 0), mask=fm)
                h0 = reg.vcast(reg.vcast(h0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p0 = reg.vmul(h0, reg.vload_broadcast(collapse, 0), mask=fm)
                h1 = reg.vmul(r0, reg.vload_broadcast(mix, 1), mask=fm)
                h1 = reg.vmula(h1, r3, reg.vload_broadcast(mix, 13), mask=fm)
                h1 = reg.vmula(h1, r1, reg.vload_broadcast(mix, 5), mask=fm)
                h1 = reg.vmula(h1, r2, reg.vload_broadcast(mix, 9), mask=fm)
                h1 = reg.vmula(h1, add, reg.vload_broadcast(additive, 1), mask=fm)
                h1 = reg.vcast(reg.vcast(h1, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p1 = reg.vmul(h1, reg.vload_broadcast(collapse, 1), mask=fm)
                h2 = reg.vmul(r0, reg.vload_broadcast(mix, 2), mask=fm)
                h2 = reg.vmula(h2, r3, reg.vload_broadcast(mix, 14), mask=fm)
                h2 = reg.vmula(h2, r1, reg.vload_broadcast(mix, 6), mask=fm)
                h2 = reg.vmula(h2, r2, reg.vload_broadcast(mix, 10), mask=fm)
                h2 = reg.vmula(h2, add, reg.vload_broadcast(additive, 2), mask=fm)
                h2 = reg.vcast(reg.vcast(h2, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p2 = reg.vmul(h2, reg.vload_broadcast(collapse, 2), mask=fm)
                h3 = reg.vmul(r0, reg.vload_broadcast(mix, 3), mask=fm)
                h3 = reg.vmula(h3, r3, reg.vload_broadcast(mix, 15), mask=fm)
                h3 = reg.vmula(h3, r1, reg.vload_broadcast(mix, 7), mask=fm)
                h3 = reg.vmula(h3, r2, reg.vload_broadcast(mix, 11), mask=fm)
                h3 = reg.vmula(h3, add, reg.vload_broadcast(additive, 3), mask=fm)
                h3 = reg.vcast(reg.vcast(h3, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p3 = reg.vmul(h3, reg.vload_broadcast(collapse, 3), mask=fm)
                # Native HcPost uses 0, 3, 1, 2, x. Preserve BF16 rounding before the
                # independent branch weights and the (0+2)+(1+3) FP32 collapse.
                merged = reg.vadd(reg.vadd(p0, p2, mask=fm), reg.vadd(p1, p3, mask=fm), mask=fm)
                # tl.sum starts with positive zero, including an all-negative-zero input.
                negzero = reg.veqs(reg.vreinterpret(merged, dt.uint32), dt.uint32(0x80000000), mask=fm)
                merged = reg.vselect(reg.vdups(dt.float32(0.0), dtype=dt.float32), merged, cond_mask=negzero)
                bf = reg.vcast(merged, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                reg.vstore_pack(out, c, bf, fm, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(from_tensor(output, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2), out)
        vec_pipe_barrier(PIPE.MTE3)

    @host
    def launch(x, res, post, comb, pre, out):
        _post_collapse[rows * 10](x, res, post, comb, pre, out)

    S = d.TensorSpec
    return d.compile(
        launch,
        S((rows, 5120), dt.bfloat16),
        S((rows, 4, 5120), dt.bfloat16),
        S((rows, 4), dt.float32),
        S((rows, 4, 4), dt.float32),
        S((rows, 4), dt.float32),
        S((rows, 5120), dt.bfloat16),
    )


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
    if t not in (5, 6) or not _supported(x, (t, 5120), torch.bfloat16, x.device):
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
    if x.device.type != "npu" or not _supported(x, (6, 4, 5120), torch.bfloat16, x.device):
        return x.mean(dim=1)
    out = x.new_empty((6, 5120))
    launch("collapse_hc", 60, None, x, None, None, None, out)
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
    check_tensor(positions, (6,))
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected integer positions")
    n = cosine.shape[0]
    if not 0 < n <= 2**24 or cosine.numel() != n * 64:
        raise ValueError("Invalid rotary table length")
    check_tensor(cosine, dtype=torch.float32)
    check_tensor(sine, tuple(cosine.shape), torch.float32)
    for key in (k0, k1, k2):
        check_tensor(key, (6, 512), torch.bfloat16)
    launch("context_rope", 18, index(positions), cosine, sine, k0, k1, k2, n)


def write_padding(mask: torch.Tensor, valid: int) -> bool:
    """Mark inactive entries in a contiguous bool vector of at most 128 tokens."""
    if (
        valid not in (5, 6)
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
        or table.shape[1] != 5
        or not table.is_contiguous()
        or mapping.dtype not in (torch.int32, torch.int64)
        or cu.dtype not in (torch.int32, torch.int64)
        or not _supported(mapping, (1,), mapping.dtype, table.device)
        or not _supported(cu, (2,), cu.dtype, table.device)
    ):
        return None
    drafted = torch.empty((1,), dtype=torch.int64, device=table.device)
    verified = torch.empty_like(drafted)
    launch("draft_counts", 1, index(table), index(mapping), index(cu), drafted, verified, table.shape[0])
    return drafted, verified


def _compile_m9_tail(rows):
    """Six rows, ten 512-wide tiles per row. Keep all four outputs on the caller stream."""
    from .._internal import ascendc

    aot = ascendc.program(f"dspark_m9_tail_t{rows}")
    if aot is not None:
        return aot
    return _compile_m9_tail_dsl(rows)


@device_program
def _compile_m9_tail_dsl(rows):
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, host, kernel, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @d.jit
    def _avg(a, output):
        r = a.reshape(2048)
        with vf(mode="simd"):
            fm = reg.full_mask()
            for c in d.range(0, 512, 64, unroll=2):
                r0 = reg.vcast(reg.vload_unpack(r, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                r1 = reg.vcast(reg.vload_unpack(r, c + 512, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                r2 = reg.vcast(
                    reg.vload_unpack(r, c + 1024, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                r3 = reg.vcast(
                    reg.vload_unpack(r, c + 1536, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                # Preserve tl.sum's reduction tree and its positive-zero initializer.
                total = reg.vadd(reg.vadd(r0, r2, mask=fm), reg.vadd(r1, r3, mask=fm), mask=fm)
                total = reg.vadd(total, reg.vdups(dt.float32(0.0), dtype=dt.float32), mask=fm)
                y = reg.vmuls(total, dt.float32(0.25), mask=fm)
                rounded = reg.vcast(y, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                reg.vstore_pack(output, c, rounded, fm, pack_mode=reg.PackMode.B32_TO_B16)

    @kernel(schedmode=1)
    def _m9_collapse_aux(
        x: Tensor,
        res: Tensor,
        post: Tensor,
        comb: Tensor,
        pre: Tensor,
        output: Tensor,
        a: Tensor,
        b: Tensor,
        c0: Tensor,
        u: Tensor,
        v: Tensor,
        w: Tensor,
    ):
        core = dt.int64(get_block_idx())
        row = core // 10
        col = (core % 10) * 512
        hidden = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 512)))
        ff = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
        out = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
        mix = Buffer(MemLoc.UB, dt.float32, make_layout((16,)))
        additive = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        collapse = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        t0 = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 512)))
        t1 = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 512)))
        t2 = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 512)))
        y0 = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
        y1 = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
        y2 = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
        mem_copy(t0, a.reshape(rows * 4, 5120)[row * 4 : row * 4 + 4, col : col + 512])
        mem_copy(t1, b.reshape(rows * 4, 5120)[row * 4 : row * 4 + 4, col : col + 512])
        mem_copy(t2, c0.reshape(rows * 4, 5120)[row * 4 : row * 4 + 4, col : col + 512])
        mem_copy(hidden, res.reshape(rows * 4, 5120)[row * 4 : row * 4 + 4, col : col + 512])
        mem_copy(ff, from_tensor(x, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2))
        mem_copy(mix, from_tensor(comb, dt.float32, make_layout((16,)), offset=row * 64))
        mem_copy(additive[:4], from_tensor(post, dt.float32, make_layout((4,)), offset=row * 16))
        mem_copy(collapse[:4], from_tensor(pre, dt.float32, make_layout((4,)), offset=row * 16))
        vec_pipe_barrier(PIPE.ALL)
        r = hidden.reshape(2048)
        with vf(mode="simd"):
            fm = reg.full_mask()
            for c in d.range(0, 512, 64, unroll=2):
                r0 = reg.vcast(reg.vload_unpack(r, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                r1 = reg.vcast(reg.vload_unpack(r, c + 512, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                r2 = reg.vcast(
                    reg.vload_unpack(r, c + 1024, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                r3 = reg.vcast(
                    reg.vload_unpack(r, c + 1536, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                add = reg.vcast(reg.vload_unpack(ff, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                h0 = reg.vmul(r0, reg.vload_broadcast(mix, 0), mask=fm)
                h0 = reg.vmula(h0, r3, reg.vload_broadcast(mix, 12), mask=fm)
                h0 = reg.vmula(h0, r1, reg.vload_broadcast(mix, 4), mask=fm)
                h0 = reg.vmula(h0, r2, reg.vload_broadcast(mix, 8), mask=fm)
                h0 = reg.vmula(h0, add, reg.vload_broadcast(additive, 0), mask=fm)
                h0 = reg.vcast(reg.vcast(h0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p0 = reg.vmul(h0, reg.vload_broadcast(collapse, 0), mask=fm)
                h1 = reg.vmul(r0, reg.vload_broadcast(mix, 1), mask=fm)
                h1 = reg.vmula(h1, r3, reg.vload_broadcast(mix, 13), mask=fm)
                h1 = reg.vmula(h1, r1, reg.vload_broadcast(mix, 5), mask=fm)
                h1 = reg.vmula(h1, r2, reg.vload_broadcast(mix, 9), mask=fm)
                h1 = reg.vmula(h1, add, reg.vload_broadcast(additive, 1), mask=fm)
                h1 = reg.vcast(reg.vcast(h1, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p1 = reg.vmul(h1, reg.vload_broadcast(collapse, 1), mask=fm)
                h2 = reg.vmul(r0, reg.vload_broadcast(mix, 2), mask=fm)
                h2 = reg.vmula(h2, r3, reg.vload_broadcast(mix, 14), mask=fm)
                h2 = reg.vmula(h2, r1, reg.vload_broadcast(mix, 6), mask=fm)
                h2 = reg.vmula(h2, r2, reg.vload_broadcast(mix, 10), mask=fm)
                h2 = reg.vmula(h2, add, reg.vload_broadcast(additive, 2), mask=fm)
                h2 = reg.vcast(reg.vcast(h2, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p2 = reg.vmul(h2, reg.vload_broadcast(collapse, 2), mask=fm)
                h3 = reg.vmul(r0, reg.vload_broadcast(mix, 3), mask=fm)
                h3 = reg.vmula(h3, r3, reg.vload_broadcast(mix, 15), mask=fm)
                h3 = reg.vmula(h3, r1, reg.vload_broadcast(mix, 7), mask=fm)
                h3 = reg.vmula(h3, r2, reg.vload_broadcast(mix, 11), mask=fm)
                h3 = reg.vmula(h3, add, reg.vload_broadcast(additive, 3), mask=fm)
                h3 = reg.vcast(reg.vcast(h3, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm)
                p3 = reg.vmul(h3, reg.vload_broadcast(collapse, 3), mask=fm)
                # Native HcPost uses 0, 3, 1, 2, x. Preserve BF16 rounding before the
                # independent branch weights and the (0+2)+(1+3) FP32 collapse.
                merged = reg.vadd(reg.vadd(p0, p2, mask=fm), reg.vadd(p1, p3, mask=fm), mask=fm)
                # tl.sum starts with positive zero, including an all-negative-zero input.
                negzero = reg.veqs(reg.vreinterpret(merged, dt.uint32), dt.uint32(0x80000000), mask=fm)
                merged = reg.vselect(reg.vdups(dt.float32(0.0), dtype=dt.float32), merged, cond_mask=negzero)
                bf = reg.vcast(merged, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                reg.vstore_pack(out, c, bf, fm, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(from_tensor(output, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2), out)
        _avg(t0, y0)
        _avg(t1, y1)
        _avg(t2, y2)
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(from_tensor(u, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2), y0)
        mem_copy(from_tensor(v, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2), y1)
        mem_copy(from_tensor(w, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2), y2)
        vec_pipe_barrier(PIPE.MTE3)

    @host
    def launch(x, res, post, comb, pre, out, a, b, c0, u, v, w):
        _m9_collapse_aux[rows * 10](x, res, post, comb, pre, out, a, b, c0, u, v, w)

    S = d.TensorSpec
    return d.compile(
        launch,
        S((rows, 5120), dt.bfloat16),
        S((rows, 4, 5120), dt.bfloat16),
        S((rows, 4), dt.float32),
        S((rows, 4, 4), dt.float32),
        S((rows, 4), dt.float32),
        S((rows, 5120), dt.bfloat16),
        *([S((rows, 4, 5120), dt.bfloat16)] * 3),
        *([S((rows, 5120), dt.bfloat16)] * 3),
    )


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
    if x.device.type != "npu" or len(sources) != 3 or vector_cores != 64:
        return None
    if not (
        _supported(x, (6, 5120), torch.bfloat16, x.device)
        and all(_supported(t, (6, 4, 5120), torch.bfloat16, x.device) for t in (residual, *sources))
        and _supported(post, (6, 4), torch.float32, x.device)
        and _supported(comb, (6, 4, 4), torch.float32, x.device)
        and _supported(mix, (6, 4), torch.float32, x.device)
    ):
        return None
    out = torch.empty_like(x)
    means = [torch.empty_like(x) for _ in range(3)]
    _compile_m9_tail(6)(x, residual, post, comb, mix, out, *sources, *means)
    return out, means
