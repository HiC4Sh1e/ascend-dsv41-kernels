"""Package-local AscendC library. Driver initialization is lazy."""

import ctypes
import json
from functools import cache
from pathlib import Path

from .core_grid import CoreGrid, stream_grid

_LIBRARY = Path(__file__).resolve().parents[1] / "libdsv41_ascendc_aot.so"
_SCALARS = {
    "int64_t": ctypes.c_int64,
    "int32_t": ctypes.c_int32,
    "uint64_t": ctypes.c_uint64,
    "uint32_t": ctypes.c_uint32,
    "float": ctypes.c_float,
    "bool": ctypes.c_bool,
}


@cache
def _library():
    try:
        return ctypes.CDLL(str(_LIBRARY))
    except OSError as exc:
        raise RuntimeError(f"Cannot load {_LIBRARY}: {exc}") from exc


def _match(actual, pattern):
    return all(x == y if y is not None else x > 0 for x, y in zip(actual, pattern, strict=True))


@cache
def program(name: str, grid: CoreGrid | None = None):
    """Bind the exact flattened host signature declared by the AOT library."""
    lib = _library()
    if lib is None:
        raise RuntimeError(f"Missing {_LIBRARY}")
    import torch

    symbol = f"dsv41_{name}_aic{grid.num_aic}_v1" if grid is not None else f"dsv41_{name}_v1"
    abi = getattr(lib, symbol + "_abi", None)
    fn = getattr(lib, symbol, None)
    if abi is None or fn is None:
        raise RuntimeError(f"Missing AscendC entry or ABI for {symbol} in {_LIBRARY}")
    abi.argtypes, abi.restype = [], ctypes.c_char_p
    params = []
    layout = []
    dtypes = {
        "bf16": torch.bfloat16,
        "f16": torch.float16,
        "f32": torch.float32,
        "ui8": torch.uint8,
        "ui16": torch.uint16,
        "ui32": torch.uint32,
        "i16": torch.int16,
        "f8E4M3FN": torch.float8_e4m3fn,
        "i32": torch.int32,
        "i64": torch.int64,
        "bool": torch.bool,
    }
    for field in json.loads(abi()):
        if isinstance(field, str):
            params.append(_SCALARS[field])
            layout.append(None)
        else:
            dtype, shape, stride = field[0], field[1], field[2]
            is_nz = len(field) >= 4 and field[3] == "NZ"
            dims = tuple(i for i, item in enumerate(shape) if item is None)
            steps = tuple(i for i, item in enumerate(stride) if item is None)
            layout.append((dtypes[dtype], tuple(shape), tuple(stride), dims, steps, is_nz))
            params.append(ctypes.c_void_p)
            params.extend([ctypes.c_int64] * (len(dims) + len(steps)))
    fn.argtypes = [*params, ctypes.c_void_p]
    fn.restype = None

    def launch(*args):
        stream = torch.npu.current_stream()
        if grid is not None:
            stream_grid(stream, grid)
        device = stream.device
        flat = []
        for index, (arg, spec) in enumerate(zip(args, layout, strict=True)):
            if spec is None:
                flat.append(arg)
                continue
            dtype, shape, stride, dims, steps, is_nz = spec
            if arg.device != device or arg.dtype != dtype or arg.ndim != len(shape):
                raise ValueError(f"{symbol} argument {index} requires {dtype} {shape} on {device}")
            if is_nz:
                valid = _match(arg.shape, shape)
            elif not dims and not steps:
                valid = arg.shape == shape and arg.stride() == stride
            else:
                valid = _match(arg.shape, shape) and _match(arg.stride(), stride)
            if not valid:
                raise ValueError(
                    f"{symbol} argument {index} expected {shape} stride {stride}, got {arg.shape} {arg.stride()}"
                )
            flat.append(arg.data_ptr())
            for i in dims:
                flat.append(arg.size(i))
            for i in steps:
                flat.append(arg.stride(i))
        fn(*flat, stream.npu_stream)

    launch.__name__ = symbol
    if grid is None and not any(layout):
        launch.flat = fn
    return launch
