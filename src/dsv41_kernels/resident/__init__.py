# SPDX-License-Identifier: Apache-2.0
"""BS1 Verify. Keep private communication arenas separate from the model collectives."""

from __future__ import annotations

import ctypes as ct
import struct
import weakref
from collections.abc import Sequence
from typing import Any

import torch

from .._internal.ascendc import _library

PAGES = 1024
V = ct.c_void_p
bf, f, i, q = torch.bfloat16, torch.float32, torch.int32, torch.int64
ROWS = 128

DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "ui8": torch.uint8,
    "ui16": torch.uint16,
    "ui32": torch.uint32,
    "f8E4M3FN": torch.float8_e4m3fn,
    "i32": torch.int32,
    "i64": torch.int64,
}
STORAGE_DTYPES: dict[torch.dtype, torch.dtype] = {
    torch.float8_e4m3fn: torch.uint8,
    torch.uint16: torch.int16,
    torch.uint32: torch.int32,
}


def ptr(x: Any) -> int:
    return x.data_ptr() if isinstance(x, torch.Tensor) else int(x)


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


def _qkv_prefix_layout(m: int) -> tuple[Any, ...]:
    return (
        _tensor_decl("f8E4M3FN", (m, 5120)),
        _tensor_decl("ui8", (2560,)),
        _tensor_decl("ui8", (9175040,)),
        _tensor_decl("ui8", (32, 112, 80)),
        _tensor_decl("bf16", (1280,)),
        _tensor_decl("bf16", (512,)),
        _tensor_decl("ui8", (5242880,)),
        _tensor_decl("ui8", (4096, 40)),
        _tensor_decl("f32", (m, 64)),
        _tensor_decl("f32", (m, 64)),
        _tensor_decl("i64", (m,)),
        _tensor_decl("ui8", (None, 32), (32, 1)),
        _tensor_decl("f32", (2, m, 1792)),
        _tensor_decl("ui8", (m, 64)),
        _tensor_decl("f8E4M3FN", (m, 1280)),
        _tensor_decl("ui8", (m, 40)),
        _tensor_decl("bf16", (m, 1280)),
        _tensor_decl("bf16", (m, 4096)),
        "int64_t",
        "float",
        "float",
        _tensor_decl("bf16", (m, 5120)),
        _tensor_decl("ui8", (5242880,)),
        _tensor_decl("ui8", (4096, 40)),
        _tensor_decl("bf16", (32, 5120), fmt="NZ"),
        _tensor_decl("f32", (16 * m, 32)),
        _tensor_decl("ui8", (m, 2048)),
        _tensor_decl("ui8", (m, 128)),
        _tensor_decl("f32", (m, 32)),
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


def _m12_key_prep(m: int) -> tuple[tuple[str, Any], ...]:
    return (
        ("latent", _tensor_decl("bf16", (m, 512))),
        ("w", _tensor_decl("bf16", (128, 512))),
        ("gamma", _tensor_decl("bf16", (128,))),
        ("cos", _tensor_decl("f32", (m, 64))),
        ("sin", _tensor_decl("f32", (m, 64))),
        ("kp", _tensor_decl("bf16", (m, 128))),
        ("knr", _tensor_decl("bf16", (m, 128))),
        ("keys", _tensor_decl("ui8", (m, 64))),
        ("sf", _tensor_decl("ui32", (m,))),
        ("slots", _tensor_decl("i32", (m, 2))),
        ("flat", _tensor_decl("i64", (m,))),
    )


def _m12_tail(m: int) -> tuple[tuple[str, Any], ...]:
    return (
        ("table", _tensor_decl("i32", (1, None), (None, 1))),
        ("pos", _tensor_decl("i64", (m,))),
        ("cu", _tensor_decl("i32", (2,))),
        ("used", _tensor_decl("i32", (1,))),
        ("residual", _tensor_decl("i32", (1,))),
        ("local_scores", _tensor_decl("ui16", (m, None), (None, 1))),
        ("local_block_scores", _tensor_decl("ui16", (m, None), (None, 1))),
        ("out", _tensor_decl("i32", (m, 512))),
        ("lens", _tensor_decl("i32", (m,))),
        ("cand_out", _tensor_decl("i32", (m, 2048))),
        ("cand_lens", _tensor_decl("i32", (m,))),
        ("window", _tensor_decl("ui8", (4203008,))),
        ("rank_id", "int64_t"),
    )


def _m12_fields(ratio: int, m: int = 6) -> list[tuple[str, Any]]:
    k_cols, sf_cols = (8192, 512) if ratio == 1 else (4096, 256)
    fold_cols, kv_cols = (8704, 131072) if ratio == 1 else (4096, 65536)
    fields: list[tuple[str, Any]] = [
        *zip(_M12_PREFIX_NAMES, _qkv_prefix_layout(m), strict=True),
        *_m12_key_prep(m),
        ("out_key", _tensor_decl("ui8", (None, k_cols), (None, 1))),
        ("out_sf", _tensor_decl("ui8", (None, sf_cols), (None, 1))),
        ("fold", _tensor_decl("ui8", (None, fold_cols), (None, 1))),
        ("kv", _tensor_decl("ui8", (None, kv_cols), (None, 1))),
        ("key_pitch", "int64_t"),
        ("scale_pitch", "int64_t"),
        ("fold_pitch", "int64_t"),
        ("cmp_pitch", "int64_t"),
        ("eps", "float"),
        ("hidden", _tensor_decl("bf16", (m, 5120))),
        ("cw", _tensor_decl("bf16", (512 * ratio, 5120))),
        ("scratch", _tensor_decl("bf16", (m, 512)) if ratio == 1 else _tensor_decl("f32", (m, 1024))),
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
            *_m12_tail(m),
        ]
    )
    return fields


def build_abi(m: int = 6) -> dict[str, dict[str, Any]]:
    if m not in (6, 8):
        raise ValueError(f"Unsupported Resident Verify num_tokens={m}; expected 6 or 8")
    return {
        "1": _build_abi("2c5130ed18be00b4cdb942fd29ebc6ea4106231cc315160587d5cab1acd612eb", _m12_fields(1, m)),
        "2": _build_abi("6f5fbf08b30a9d4f72f227e079a18537520762f60977cf1ee994f29aad91b421", _m12_fields(2, m)),
        "3": _build_abi(
            "3f411b4d139b3863a2c9f98078e74e8296ab1dbf5bf4dfc60727b98c3d958a21",
            [
                *zip(_M3_PREFIX_NAMES, _qkv_prefix_layout(m), strict=True),
                ("q", _tensor_decl("ui8", (32 * m, 64))),
                ("qs", _tensor_decl("ui8", (32 * m, 4))),
                ("w", _tensor_decl("f32", (m, 32))),
                ("k", _tensor_decl("ui8", (None, 8192), (None, 1))),
                ("ks", _tensor_decl("ui8", (None, 512), (None, 1))),
                ("table", _tensor_decl("i32", (1, None), (None, 1))),
                ("pos", _tensor_decl("i64", (m,))),
                ("cu", _tensor_decl("i32", (2,))),
                ("used", _tensor_decl("i32", (1,))),
                ("cand", _tensor_decl("i32", (m, 2048))),
                ("length", _tensor_decl("i32", (m, 1))),
                ("scores", _tensor_decl("ui16", (m, 32768))),
                ("out", _tensor_decl("i32", (m, 512))),
                ("lens", _tensor_decl("i32", (m,))),
                ("gather", _tensor_decl("ui8", (128 * m, 8704))),
            ],
        ),
    }


ABI_BY_M: dict[int, dict[str, dict[str, Any]]] = {6: build_abi(6), 8: build_abi(8)}
ABI: dict[str, dict[str, Any]] = ABI_BY_M[6]


def packet(spec: dict[str, Any], args: Sequence[Any]) -> list[int]:
    raw: list[int] = []
    for decl, value in zip(spec["layout"], args, strict=True):
        name = spec["args"][len(raw)]
        if isinstance(decl, str):
            raw.append(struct.unpack("<I", struct.pack("<f", value))[0] if decl == "float" else int(value))
            continue
        typ, shape, stride = decl[:3]
        if value.dtype != DTYPES[typ] or value.ndim != len(shape) or value.data_ptr() % 32:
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
    import torch_npu

    w = torch_npu.npu_format_cast(w.detach(), 2)
    return w.reshape(-1, bn, w.shape[-1] // 16, 16).transpose(1, 2).contiguous()


class ResidentHandle:
    """Own the native program. Callers retain all tensor storage through replay."""

    def __init__(self, m: int, w4a8: bool):
        if m not in ABI_BY_M:
            raise ValueError("Unsupported resident row count")
        self.rows = m
        self.lib = lib = _library()
        lib.dsv41_resident_load.argtypes = [V]
        lib.dsv41_resident_load_m.argtypes = [V, ct.c_int]
        lib.dsv41_resident_load_mode.argtypes = [V, ct.c_int, ct.c_int]
        lib.dsv41_resident_verify.argtypes = [V, V, V, ct.c_size_t]
        lib.dsv41_resident_bridge.argtypes = [V, V, V, V, V, ct.c_int]
        lib.dsv41_resident_bridge.restype = None
        lib.dsv41_resident_bridge_m.argtypes = [V, V, V, V, V, ct.c_int, ct.c_int]
        lib.dsv41_resident_bridge_m.restype = None
        self.handle = (V * 2)()
        rc = lib.dsv41_resident_load_mode(self.handle, m, int(w4a8))
        if rc:
            raise RuntimeError(f"Resident Verify load (w4a8={w4a8}, M={m}) failed {rc}")
        weakref.finalize(self, lib.dsv41_resident_unload, self.handle)

    def launch(
        self,
        stream_ptr: int,
        raw: bytes,
        bindings: torch.Tensor,
        positions: torch.Tensor,
        identity: torch.Tensor,
        maps: torch.Tensor,
    ) -> None:
        if len(raw) != 552:
            raise ValueError("Invalid resident descriptor")
        m = self.rows
        stream = V(stream_ptr)
        bridge = (stream, ptr(bindings), ptr(positions), ptr(identity), ptr(maps))
        self.lib.dsv41_resident_bridge_m(*bridge, 2, m)
        rc = self.lib.dsv41_resident_verify(self.handle, stream, raw, len(raw))
        if rc:
            raise RuntimeError(f"Resident Verify launch failed {rc}")
        self.lib.dsv41_resident_bridge_m(*bridge, 1, m)
