# SPDX-License-Identifier: Apache-2.0
"""BS1 Verify. Keep private communication arenas separate from the model collectives."""

from __future__ import annotations

import ctypes as ct
import struct
import weakref
from collections.abc import Sequence
from typing import Any

import torch
import torch_npu
from torch.nn.functional import pad

from .._internal.ascendc import _library
from ..attention.qkv_prelude import pack_qb_32aic_1d_nz, pack_qkv_32aic_5chunk
from .contracts import DeferredTail, npu

PAGES = 1024
V = ct.c_void_p
bf, f, i, q = torch.bfloat16, torch.float32, torch.int32, torch.int64
LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
ROWS = 128

_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "ui8": torch.uint8,
    "ui16": torch.uint16,
    "ui32": torch.uint32,
    "f8E4M3FN": torch.float8_e4m3fn,
    "i32": torch.int32,
    "i64": torch.int64,
}
_STORAGE_DTYPES: dict[torch.dtype, torch.dtype] = {
    torch.float8_e4m3fn: torch.uint8,
    torch.uint16: torch.int16,
    torch.uint32: torch.int32,
}


def ptr(x: Any) -> int:
    return x.data_ptr() if isinstance(x, torch.Tensor) else int(x)


class Plane:
    def __init__(self, dev: torch.device, ratio: int) -> None:
        self.ratio = ratio
        n = self.n = 128 // ratio
        self.plane = torch.zeros((PAGES, 68 * n), device=dev, dtype=torch.uint8)
        self.k, self.ks = self.plane.split((n * 64, n * 4), dim=1)
        self.fold = torch.zeros_like(self.plane) if ratio == 1 else self.k
        self.table = torch.arange(PAGES, device=dev, dtype=torch.int32).reshape(1, -1)
        self.kv = torch.zeros((PAGES * n, 512), device=dev, dtype=torch.bfloat16)
        self.ring = torch.zeros((64, 1024), device=dev, dtype=torch.float32)


def _tensor_decl(
    dtype: str, shape: Sequence[int | None], stride: Sequence[int | None] | None = None, fmt: str | None = None
) -> list[Any]:
    dims = list(shape)
    if stride is None:
        strides: list[int | None] = [1] * len(dims)
        acc = 1
        for axis in range(len(dims) - 1, -1, -1):
            strides[axis] = acc
            dim = dims[axis]
            if dim is None:
                break
            acc *= dim
    else:
        strides = list(stride)
    decl: list[Any] = [dtype, dims, strides]
    if fmt is not None:
        decl.append(fmt)
    return decl


def _build_abi(sha: str, fields: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    args: list[str] = []
    layout: list[Any] = []
    for name, decl in fields:
        args.append(name)
        layout.append(decl)
        if isinstance(decl, list):
            args.extend(f"{name}_shape{axis}" for axis, dim in enumerate(decl[1]) if dim is None)
            args.extend(f"{name}_stride{axis}" for axis, st in enumerate(decl[2]) if st is None)
    return {"sha": sha, "args": args, "layout": layout}


_QKV_PREFIX_LAYOUT: tuple[Any, ...] = (
    _tensor_decl("f8E4M3FN", (6, 5120)),
    _tensor_decl("ui8", (2560,)),
    _tensor_decl("ui8", (9175040,)),
    _tensor_decl("ui8", (32, 112, 80)),
    _tensor_decl("bf16", (1280,)),
    _tensor_decl("bf16", (512,)),
    _tensor_decl("ui8", (5242880,)),
    _tensor_decl("ui8", (4096, 40)),
    _tensor_decl("f32", (6, 64)),
    _tensor_decl("f32", (6, 64)),
    _tensor_decl("i64", (6,)),
    _tensor_decl("ui8", (None, 32), (32, 1)),
    _tensor_decl("f32", (2, 6, 1792)),
    _tensor_decl("ui8", (6, 64)),
    _tensor_decl("f8E4M3FN", (6, 1280)),
    _tensor_decl("ui8", (6, 40)),
    _tensor_decl("bf16", (6, 1280)),
    _tensor_decl("bf16", (6, 4096)),
    "int64_t",
    "float",
    "float",
    _tensor_decl("bf16", (6, 5120)),
    _tensor_decl("ui8", (5242880,)),
    _tensor_decl("ui8", (4096, 40)),
    _tensor_decl("bf16", (32, 5120), fmt="NZ"),
    _tensor_decl("f32", (96, 32)),
    _tensor_decl("ui8", (6, 2048)),
    _tensor_decl("ui8", (6, 128)),
    _tensor_decl("f32", (6, 32)),
)

_M12_PREFIX_NAMES = (
    "x",
    "xs",
    "wa",
    "was",
    "qg",
    "kg",
    "wb",
    "wbs",
    "c",
    "s",
    "sws",
    "swc",
    "cs",
    "qsp",
    "qq",
    "qs",
    "qn",
    "qo",
    "gap",
    "qe",
    "ke",
    "h",
    "iqw",
    "iqws",
    "iww",
    "wp",
    "iq",
    "isf",
    "iw",
)

_M3_PREFIX_NAMES = (
    "x_fp8",
    "x_sf",
    "w_qkv_nz",
    "ws_qkv_32",
    "q_gamma",
    "kv_gamma",
    "w_qb_nz",
    "ws_qb",
    "cos",
    "sin",
    "slots",
    "cache",
    "comb_scr",
    "q_scale_pad",
    "q_quant",
    "q_scale",
    "q_norm",
    "q_out",
    "gap_u32",
    "q_eps",
    "kv_eps",
    "h_bf16",
    "iq_nz",
    "iq_sf",
    "iw_nz",
    "w_part",
    "iq_out",
    "is_out",
    "iw_out",
)

_M12_KEY_PREP: tuple[tuple[str, Any], ...] = (
    ("latent", _tensor_decl("bf16", (6, 512))),
    ("w", _tensor_decl("bf16", (128, 512))),
    ("gamma", _tensor_decl("bf16", (128,))),
    ("cos", _tensor_decl("f32", (6, 64))),
    ("sin", _tensor_decl("f32", (6, 64))),
    ("kp", _tensor_decl("bf16", (6, 128))),
    ("knr", _tensor_decl("bf16", (6, 128))),
    ("keys", _tensor_decl("ui8", (6, 64))),
    ("sf", _tensor_decl("ui32", (6,))),
    ("slots", _tensor_decl("i32", (6, 2))),
    ("flat", _tensor_decl("i64", (6,))),
)

_M12_TAIL: tuple[tuple[str, Any], ...] = (
    ("table", _tensor_decl("i32", (1, None), (None, 1))),
    ("pos", _tensor_decl("i64", (6,))),
    ("cu", _tensor_decl("i32", (2,))),
    ("used", _tensor_decl("i32", (1,))),
    ("residual", _tensor_decl("i32", (1,))),
    ("local_scores", _tensor_decl("ui16", (6, None), (None, 1))),
    ("local_block_scores", _tensor_decl("ui16", (6, None), (None, 1))),
    ("out", _tensor_decl("i32", (6, 512))),
    ("lens", _tensor_decl("i32", (6,))),
    ("cand_out", _tensor_decl("i32", (6, 2048))),
    ("cand_lens", _tensor_decl("i32", (6,))),
    ("window", _tensor_decl("ui8", (4203008,))),
    ("rank_id", "int64_t"),
)


def _m12_fields(ratio: int) -> list[tuple[str, Any]]:
    k_cols, sf_cols = (8192, 512) if ratio == 1 else (4096, 256)
    fold_cols, kv_cols = (8704, 131072) if ratio == 1 else (4096, 65536)
    fields: list[tuple[str, Any]] = [
        *zip(_M12_PREFIX_NAMES, _QKV_PREFIX_LAYOUT, strict=True),
        *_M12_KEY_PREP,
        ("out_key", _tensor_decl("ui8", (None, k_cols), (None, 1))),
        ("out_sf", _tensor_decl("ui8", (None, sf_cols), (None, 1))),
        ("fold", _tensor_decl("ui8", (None, fold_cols), (None, 1))),
        ("kv", _tensor_decl("ui8", (None, kv_cols), (None, 1))),
        ("key_pitch", "int64_t"),
        ("scale_pitch", "int64_t"),
        ("fold_pitch", "int64_t"),
        ("cmp_pitch", "int64_t"),
        ("eps", "float"),
        ("hidden", _tensor_decl("bf16", (6, 5120))),
        ("cw", _tensor_decl("bf16", (512 * ratio, 5120))),
        ("scratch", _tensor_decl("bf16", (6, 512)) if ratio == 1 else _tensor_decl("f32", (6, 1024))),
        ("cg", _tensor_decl("bf16", (512,))),
        ("comp_eps", "float"),
    ]
    if ratio == 2:
        fields.extend(
            [
                ("meta", _tensor_decl("i32", (5,))),
                ("ring", _tensor_decl("f32", (None, 1024), (1024, 1))),
            ]
        )
    fields.extend(
        [
            ("index_k", _tensor_decl("ui8", (None, k_cols), (None, 1))),
            ("index_scale", _tensor_decl("ui8", (None, sf_cols), (None, 1))),
            *_M12_TAIL,
        ]
    )
    return fields


ABI: dict[str, dict[str, Any]] = {
    "1": _build_abi("2c5130ed18be00b4cdb942fd29ebc6ea4106231cc315160587d5cab1acd612eb", _m12_fields(1)),
    "2": _build_abi("6f5fbf08b30a9d4f72f227e079a18537520762f60977cf1ee994f29aad91b421", _m12_fields(2)),
    "3": _build_abi(
        "3f411b4d139b3863a2c9f98078e74e8296ab1dbf5bf4dfc60727b98c3d958a21",
        [
            *zip(_M3_PREFIX_NAMES, _QKV_PREFIX_LAYOUT, strict=True),
            ("q", _tensor_decl("ui8", (192, 64))),
            ("qs", _tensor_decl("ui8", (192, 4))),
            ("w", _tensor_decl("f32", (6, 32))),
            ("k", _tensor_decl("ui8", (None, 8192), (None, 1))),
            ("ks", _tensor_decl("ui8", (None, 512), (None, 1))),
            ("table", _tensor_decl("i32", (1, None), (None, 1))),
            ("pos", _tensor_decl("i64", (6,))),
            ("cu", _tensor_decl("i32", (2,))),
            ("used", _tensor_decl("i32", (1,))),
            ("cand", _tensor_decl("i32", (6, 2048))),
            ("length", _tensor_decl("i32", (6, 1))),
            ("scores", _tensor_decl("ui16", (6, 32768))),
            ("out", _tensor_decl("i32", (6, 512))),
            ("lens", _tensor_decl("i32", (6,))),
            ("gather", _tensor_decl("ui8", (768, 8704))),
        ],
    ),
}


def packet(spec: dict[str, Any], args: Sequence[Any]) -> list[int]:
    raw: list[int] = []
    for decl, value in zip(spec["layout"], args, strict=True):
        name = spec["args"][len(raw)]
        if isinstance(decl, str):
            raw.append(struct.unpack("<I", struct.pack("<f", value))[0] if decl == "float" else int(value))
            continue
        typ, shape, stride = decl[:3]
        if value.dtype != _DTYPES[typ] or value.ndim != len(shape) or value.data_ptr() % 32:
            raise ValueError((name, typ, value.dtype, shape, list(value.shape), value.data_ptr() % 32))
        raw.append(value.data_ptr())
        for actual, target in ((value.shape, shape), (value.stride(), stride)):
            for a, b in zip(actual, target, strict=True):
                if b is None:
                    raw.append(a)
                elif a != b:
                    raise ValueError((name, tuple(actual), target))
    if len(raw) != len(spec["args"]) or len(raw) > ROWS:
        raise ValueError("packet size")
    return raw + [0] * (ROWS - len(raw))


def nz(w: torch.Tensor, s: torch.Tensor, bn: int) -> list[torch.Tensor]:
    n, k = w.shape[-2:]
    assert n % bn == k % 32 == 0 and s.shape[:-1] == w.shape[:-1]
    return [
        w.reshape(-1, bn, k // 32, 32).transpose(1, 2).contiguous(),
        s.reshape(-1, bn // 16, 16, s.size(-1) // 2, 2).transpose(2, 3).contiguous(),
    ]


def nz_bf(w: torch.Tensor, bn: int) -> torch.Tensor:
    w = torch_npu.npu_format_cast(w.detach(), 2)
    return w.reshape(-1, bn, w.shape[-1] // 16, 16).transpose(1, 2).contiguous()


def fp(layer: Any, *, transposed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover logical FP8 rows from the post-load MX projection."""
    w = layer.weight.detach()
    if torch_npu.get_npu_format(w) != 2:
        w = torch_npu.npu_format_cast(w.view(torch.uint8), 2)
    w = w.view(torch.uint8).squeeze(0)
    s = layer.weight_scale.detach().squeeze(0)
    if transposed:
        w, s = w.T, s.transpose(0, 1)
    return w.contiguous(), s.reshape(w.size(0), -1).contiguous()


def hc(fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor) -> list[torch.Tensor]:
    w = pad(fn.bfloat16(), (0, 0, 0, 8))
    return [
        w.view(32, 4, 20, 2, 8, 16).permute(2, 3, 1, 4, 0, 5).contiguous(),
        pad(scale, (0, 5)),
        pad(base, (0, 8)),
    ]


def shared_planes(shared: Any, group: Any, rank: int) -> list[torch.Tensor]:
    """Repartition 288 live channels per worker into four 320 and four 256 shards."""
    start = min(rank, 4) * 320 + max(0, rank - 4) * 256
    stop = start + (320 if rank < 4 else 256)

    def gather(x: torch.Tensor) -> torch.Tensor:
        out = x.new_empty((8 * x.size(0), *x.shape[1:]))
        torch.distributed.all_gather_into_tensor(out, x.contiguous(), group=group)
        return out

    up = []
    for x in fp(shared.gate_up_proj):
        rows = gather(x.view(2, 320, -1)[:, :288].transpose(0, 1))[start:stop]
        up.append(rows.view(-1, 64, 2, x.size(1)).transpose(1, 2).flatten(0, 2))
    down = [
        gather(x.T[: 288 // unit])[start // unit : stop // unit].T for x, unit in zip(fp(shared.down_proj), (1, 32))
    ]
    return [*nz(up[0], up[1], 128), *nz(down[0], down[1], 160)]


def pack_model(
    model: Any, group: Any, rank: int, tail: Sequence[torch.Tensor]
) -> tuple[list[list[Any]], dict[int, dict[str, torch.Tensor]], list[list[torch.Tensor]]]:
    """Build Verify descriptors after quantization has finalized all model parameters."""
    weights, cas, engs = [], {}, []
    for layer_idx, layer in enumerate(model.layers):
        attn, moe = layer.self_attn, layer.mlp
        r = moe.experts.routed_experts
        if not r.resident_verify or not r.tp8_packed_inplace:
            raise RuntimeError("Incomplete Verify placement")
        qkv = [torch.cat(z) for z in zip(fp(attn.wq_a), fp(attn.wkv))]
        if layer_idx in LAYERS:
            idx = attn.indexer
            w, s = pack_qkv_32aic_5chunk(*qkv)
            b, bs = pack_qb_32aic_1d_nz(*fp(idx.wq_b, transposed=False))
            iw = torch_npu.npu_format_cast(idx.weights_proj.weight, 29)
            keys = (
                "w_qkv_nz ws_qkv_32 q_gamma kv_gamma w_qb_nz ws_qb iq_nz iq_sf iw_nz"
                if layer_idx > 20
                else "wa was qg kg wb wbs iqw iqws iww"
            )
            ca = dict(zip(keys.split(), [w, s, attn.q_norm.weight, attn.kv_norm.weight, b, bs, b, bs, iw], strict=True))
            if layer_idx <= 20:
                c = attn.compressor
                cw = torch_npu.npu_format_cast(c.wkv.weight.detach(), 2).bfloat16()
                if layer_idx < 20:
                    cw = torch.cat([torch_npu.npu_format_cast(c.wgate.weight.detach(), 2).bfloat16(), cw])
                ca.update(
                    w=torch_npu.npu_format_cast(idx.wk.weight.detach(), 2),
                    gamma=idx.k_norm.weight,
                    cw=cw,
                    cg=c.norm.weight,
                )
            cas[layer_idx] = ca
        if layer_idx in (1, 14):
            e = layer.engram
            engs.append([*nz(*fp(e.wkv), 128), e.q_weight.float() * e.k_weight.float()])
        if layer_idx < 39:
            nxt = model.layers[layer_idx + 1]
            mix = hc(nxt.hc_attn_fn, nxt.hc_attn_scale, nxt.hc_attn_base)
            norm = nxt.input_layernorm.weight
        else:
            mix = hc(*tail)
            norm = model.norm.weight
        weights.append(
            [
                *nz(qkv[0], qkv[1], 64),
                attn.q_norm.weight,
                attn.kv_norm.weight,
                *nz(*fp(attn.wq_b), 128),
                attn.attn_sink,
                None,
                *nz(*fp(attn.wo_a), 64),
                *nz(*fp(attn.wo_b), 256),
                *hc(layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base),
                layer.post_attention_layernorm.weight,
                nz_bf(moe.gate.weight, 32),
                torch.zeros(8, device=moe.gate.weight.device, dtype=f),
                moe.gate.e_score_correction_bias,
                r.w13_weight,
                r.w13_weight_scale,
                r.w2_weight,
                r.w2_weight_scale,
                *shared_planes(moe.shared_experts, group, rank),
                *mix,
                norm,
            ]
        )
    return weights, cas, engs


class ResidentVerify:
    def __init__(self, model: Any, ctx: Any, group: Any, cpu_group: Any, tail: Sequence[torch.Tensor]) -> None:
        if npu().is_current_stream_capturing():
            raise RuntimeError("Register the Verify windows before graph capture")
        # Release empty checkpoint staging segments before long-lived NZ allocations.
        npu().empty_cache()
        rank = self.rank = ctx.rank
        dev = self.device = model.norm.weight.device
        self.lib = lib = _library()
        lib.dsv41_resident_load.argtypes = [V]
        lib.dsv41_resident_verify.argtypes = [V, V, V, ct.c_size_t]
        lib.dsv41_resident_bridge.argtypes = [V, V, V, V, V, ct.c_int]
        lib.dsv41_resident_bridge.restype = None
        self.handle = (V * 2)()
        rc = lib.dsv41_resident_load(self.handle)
        if rc:
            raise RuntimeError(f"Resident Verify load failed {rc}")
        weakref.finalize(self, lib.dsv41_resident_unload, self.handle)
        self.ctx = ctx
        self.buf = ctx._register(group, cpu_group)
        self.peers = self.buf[:64].view(q).clone()
        self.buf.zero_()
        self.window = ctx._register(group, cpu_group)
        self.wire = self.buf[62 * 65536 + 98304 : 62 * 65536 + 98304 + 9504]
        self.owners: list[Any] = []
        self.constants: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        z = self._zeros

        def arr(values: Any, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device=dev)

        weights, self.cas, self.engs = pack_model(model, group, rank, tail)
        self.weights = weights
        self.pages = pages = {layer_idx: Plane(dev, 2 if layer_idx < 20 else 1) for layer_idx in LAYERS[:4]}
        self.swa = swa = z(40, 134, 512, d=bf)
        self.pos = z(6, d=q)
        self.cos = cos = z(12, 64, d=f)
        self.sin = sin = z(12, 64, d=f)
        self.cs = z(12, 64, d=f)
        self.x = x = z(6, 5120)
        self.xs = xs = z(2560)
        self.hidden = hidden = z(6, 5120, d=bf)
        self.res = res = z(6, 4, 5120, d=bf)
        self.comb = comb = z(6, 32, d=f)
        self.maps = z(3, 24, d=q)
        self.request: Any = None
        self.generation = 0
        self.reload = False
        self.zero_output = z(6, 5120, d=bf)
        self.zero_post = z(6, 4, d=f)
        self.unit_mix = torch.eye(4, dtype=f, device=dev).repeat(6, 1, 1)
        self.scratch: dict[Any, Any] = {}
        self.pos32 = z(6, d=i)
        self.identity = arr([1.0] * 64 + [0.0] * 64, f)
        self.bindings = z(46, 12, d=q)
        self.ca = ca = z(8, 128, d=q)
        self.idx = idx = {layer_idx: z(6, 512, d=i) for layer_idx in LAYERS}
        self.cand = z(6, 2048, d=i)
        self.lens = z(6, d=i)
        self.cu = arr([0, 6])
        self.dummy = arr([-1] * 6, q)
        self.ffn_mix = comb2 = comb.clone()
        pt, buf = self.peers, self.buf
        keep = self.owners
        packed = z(6, 512, 512, d=bf)
        rows = []
        for layer_idx in range(40):
            a = weights[layer_idx] + [packed]
            a[7] = swa[layer_idx]
            if layer_idx >= 2:
                src = max(v for v in LAYERS if v <= layer_idx)
                a.extend([pages[min(20, src)].kv, idx[src], 5 if layer_idx == src else 1, 0])
            else:
                a.extend([0, 0, 2, 0])
            assert len(a) == 36
            keep.extend(a)
            rows.append(list(map(ptr, a)))
        desc = arr(rows, q)

        tmp = [z(262144) for _ in range(25)]
        args = [
            pt,
            buf,
            131072,
            393216,
            desc,
            x,
            xs,
            res,
            comb,
            comb2,
            cos,
            sin,
            self.pos32,
            self.cs,
            *tmp,
            hidden,
            ca,
        ]
        assert len(args) == 41
        taps = z(6, 3, 5120, d=bf)
        # Retain the 552-byte packet offsets, with the unused W12 pointers null.
        extra = [0, 0, 18 * 65536, 0, tmp[0], tmp[1], taps] + [0] * 13
        raw = struct.pack(
            "<41Q11i4x20Q4i",
            *map(ptr, args),
            40,
            6,
            0x7FDCC811,
            384,
            6,
            rank * 48,
            (rank + 1) * 48,
            36,
            320 if rank < 4 else 256,
            rank,
            8,
            *map(ptr, extra),
            rank * 16160,
            16160,
            129280,
            16384,
        )
        assert len(raw) == 552

        self.owners.extend([*args, *extra])
        self.raw = raw
        self.taps = taps

    def _zeros(self, *shape: int, d: torch.dtype = torch.uint8) -> torch.Tensor:
        return torch.zeros(shape, dtype=d, device=self.device)

    def transfer(self, values: Any, dst: torch.Tensor) -> None:
        host = torch.tensor(values, dtype=q, device="cpu", pin_memory=True)
        if npu().is_current_stream_capturing():
            # Descriptor pointers are capture-specific but constant across replays.
            self.constants[ptr(dst)] = (host, dst)
        else:
            dst.copy_(host, non_blocking=True)
        self.reload = True

    def prepare(self, request: Any, restart: bool) -> None:
        # A changed request may reuse all the same physical blocks. Invalidate
        # before the first replay even when its starting position looks adjacent.
        if self.reload:
            for host, dst in self.constants.values():
                dst.copy_(host, non_blocking=True)
            self.reload = False
            restart = True
        if restart or request != self.request:
            self.request = request
            self.generation = self.generation % 2147483646 + 1
            self.maps[2, :1].view(torch.int32)[:1].fill_(self.generation)

    def expand_lookups(self, lookups: dict[int, torch.Tensor] | None) -> dict[int, torch.Tensor] | None:
        if lookups is None or 1 not in lookups or lookups[1].shape != (6, 768):
            return lookups
        local = torch.cat((lookups[1], lookups[14])).view(12, 3, 256)
        full = self.ctx.all_gather_dim(local, dim=1).view(12, 6144)
        return {1: full[:6], 14: full[6:]}

    def run(
        self,
        model: Any,
        hooks: Any,
        initial: Any,
        positions: torch.Tensor,
        lookups: dict[int, torch.Tensor],
        decoder: Any,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        rank, z = self.rank, self._zeros
        x, xs, cos, sin, hidden, pos = self.x, self.xs, self.cos, self.sin, self.hidden, self.pos
        pages, idx, window, cas, engs = self.pages, self.idx, self.window, self.cas, self.engs
        cand, lens = self.cand, self.lens
        self.pos.copy_(positions)
        self.pos32.copy_(positions)
        (res, _, _), (y, m), (fp8, sf) = initial
        if sf.stride() != (1, 32) or sf.dtype != torch.int16:
            raise ValueError("Unexpected HC boot scale layout")
        if any(not lookups[j].is_contiguous() or lookups[j].dtype != bf for j in (1, 14)):
            raise ValueError("Expected contiguous BF16 Engram rows")
        inputs = [
            lookups[1],
            lookups[14],
            self.wire,
            res,
            self.res,
            y,
            hidden,
            fp8,
            x,
            sf,
            xs,
            m.pre,
            m.post,
            m.comb,
            self.comb,
        ]
        width = lookups[1].shape[1]
        prep = [*map(ptr, inputs), rank if width == 6144 else 0, width] + [0] * 7
        bindings = []
        long = []
        metadata = {}
        for layer_idx, layer in enumerate(model.layers):
            att = layer.self_attn
            hooks.services.wait_kv(att.v41_layer_name)
            ctx, meta = hooks.services.metadata(layer)
            metadata[layer_idx] = meta
            if layer_idx in (0, 2):
                c, s = meta.rope(att.rotary_emb.layername, 6)
                off = 0 if layer_idx == 0 else 6
                cos[off : off + 6].copy_(c.view(6, 64))
                sin[off : off + 6].copy_(s.view(6, 64))
            cache = att.dsa_attn.swa_cache_layer.kv_cache
            bindings.append(
                [
                    ptr(cache),
                    ptr(meta.swa.block_table),
                    ptr(meta.swa.flat_slot_mapping),
                    cache.stride(0),
                    ptr(self.swa[layer_idx]),
                ]
                + [0] * 7
            )
            if layer_idx in pages:
                page = pages[layer_idx]
                cache = ctx.no_compile_layers[att.v41_impl.long_kv_source_prefix].kv_cache
                k, s = att.indexer.k_cache.kv_cache
                index = meta.indexer.cache
                long.append(
                    [
                        ptr(cache),
                        ptr(meta.attention.block_table),
                        ptr(meta.compressor.cache.flat_slot_mapping),
                        cache.stride(0),
                        ptr(page.kv),
                        ptr(k),
                        ptr(s),
                        ptr(index.block_table),
                        ptr(index.flat_slot_mapping),
                        k.stride(0),
                        s.stride(0),
                        ptr(page.plane),
                    ]
                )
        self.cs[:, :32].copy_(cos[:, ::2])
        self.cs[:, 32:].copy_(sin[:, ::2])
        self.transfer(bindings + long + [prep[:12], prep[12:]], self.bindings)
        keep: list[Any] = []
        packets: list[list[int]] = []
        for layer_idx in LAYERS:
            page = pages[min(layer_idx, 20)]
            r = page.ratio
            mode = r if layer_idx <= 20 else 3
            spec = ABI[str(mode)]
            args: list[Any] = []
            off = 0
            layout = self.maps[r - 1]
            flat = layout[:6]
            loc = layout[8:14].view(i).view(6, 2)
            used = layout[16:17].view(i)[:1]
            residual = layout[20:21].view(i)[:1]
            x_fp8 = x.view(torch.float8_e4m3fn).view(6, 5120)
            if mode == 3:
                vals: dict[str, Any] = {
                    "x_fp8": x_fp8,
                    "x_sf": xs,
                    "cos": cos[6:],
                    "sin": sin[6:],
                    "slots": self.dummy,
                    "h_bf16": hidden,
                    "k": page.k,
                    "ks": page.ks,
                    "table": page.table,
                    "pos": pos,
                    "cu": self.cu,
                    "used": used,
                    "cand": cand,
                    "length": lens.view(6, 1),
                    "out": idx[layer_idx],
                }
            else:
                vals = {
                    "x": x_fp8,
                    "xs": xs,
                    "c": cos[6:],
                    "s": sin[6:],
                    "sws": self.dummy,
                    "h": hidden,
                    "cos": cos[6:],
                    "sin": sin[6:],
                    "slots": loc,
                    "flat": flat,
                    "out_key": page.k,
                    "out_sf": page.ks,
                    "fold": page.fold,
                    "kv": page.kv.view(torch.uint8).view(len(page.k), -1),
                    "hidden": hidden,
                    "meta": None,
                    "ring": page.ring,
                    "index_k": page.k,
                    "index_scale": page.ks,
                    "table": page.table,
                    "pos": pos,
                    "cu": self.cu,
                    "used": used,
                    "residual": residual,
                    "out": idx[layer_idx],
                    "cand_out": cand,
                    "cand_lens": lens,
                    "window": window,
                    "rank_id": rank,
                }
            vals.update(cas[layer_idx])
            if mode == 2:
                state = metadata[layer_idx].compressor.state
                if state.c2_metadata_group_id is not None:
                    hooks.services.wait_metadata("COMPRESSOR", state.c2_metadata_group_id)
                vals.update(
                    meta=state.c2_ring_metadata.view(5),
                    ring=model.layers[layer_idx].self_attn.compressor.state_cache.kv_cache.view(-1, 1024),
                    cos=state.c2_source_cos.view(6, 64),
                    sin=state.c2_source_sin.view(6, 64),
                )
            for decl in spec["layout"]:
                name = spec["args"][off]
                # Query-only layers rerank the L20 candidates using the same
                # packed queries, scales and weights produced in this packet.
                if mode == 3 and name in ("q", "qs", "w"):
                    producer = {"q": "iq_out", "qs": "is_out", "w": "iw_out"}[name]
                    a = self.scratch[mode, producer].view(decl[1])
                elif name in vals:
                    a = vals[name]
                elif isinstance(decl, str):
                    a = (
                        1e-6
                        if decl == "float"
                        else {
                            "key_pitch": page.k.stride(0),
                            "scale_pitch": page.ks.stride(0),
                            "fold_pitch": page.fold.stride(0),
                            "cmp_pitch": page.n * 1024,
                        }.get(name, 0)
                    )
                else:
                    ty, shape = decl[:2]
                    shape = [n or {"local_scores": 133120, "local_block_scores": 16640}.get(name, 128) for n in shape]
                    dtype = _DTYPES[ty]
                    # Phase-local scratch is written before consumption.
                    # Each mode can reuse a single allocation across its stages.
                    key = mode, name
                    if key not in self.scratch:
                        self.scratch[key] = z(*shape, d=_STORAGE_DTYPES.get(dtype, dtype)).view(dtype)
                    a = self.scratch[key]
                args.append(a)
                off += 1 if isinstance(decl, str) else 1 + decl[1].count(None) + decl[2].count(None)
            packets.append(packet(spec, args))
            keep.extend(args)

        for j in range(2):
            w, s, g = engs[j]
            if j not in self.scratch:
                # One exchange writes both six-row inputs. Each projection reads from row zero.
                if j == 0:
                    data, scales = z(12, 6144), z(12, 192)
                else:
                    data, scales = (tensor[6:] for tensor in self.scratch[0][:2])
                self.scratch[j] = [data, scales, w, s, z(6, 25600, d=bf), g]
            a = self.scratch[j]
            keep.extend(a)
            packets[0][104 + 4 * j : 108 + 4 * j] = map(ptr, a[:4])
            packets[0][120 + 2 * j : 122 + 2 * j] = map(ptr, a[4:])

        self.transfer(packets, self.ca)
        stream = V(npu().current_stream().npu_stream)
        bridge = (stream, ptr(self.bindings), ptr(pos), ptr(self.identity), ptr(self.maps))
        self.lib.dsv41_resident_bridge(*bridge, 2)
        rc = self.lib.dsv41_resident_verify(self.handle, stream, self.raw, len(self.raw))
        if rc:
            raise RuntimeError(f"Resident Verify launch failed {rc}")
        self.lib.dsv41_resident_bridge(*bridge, 1)
        aux = [self.taps[:, j].contiguous() for j in range(3)]
        if decoder.defer_tail:
            # Verify already applied the final residual update. Use identity
            # mixing so the sharded BF16 head only collapses and normalizes it.
            decoder.pending_tail = DeferredTail(
                self.zero_output,
                self.res,
                self.zero_post,
                self.unit_mix,
                self.ffn_mix[:, :4].contiguous(),
            )
            return torch.empty_like(self.zero_output), aux
        final = model.layers[39].hc_collapse(self.res, self.ffn_mix[:, :4])
        return model.norm(final), aux
