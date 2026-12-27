"""Exercise the checked-in ABI and the ctypes dispatch without a driver."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from dsv41_kernels import CoreGrid
from dsv41_kernels._internal import ascendc

ROOT = Path(__file__).parents[1] / "ascendc"


def test_standalone_units():
    # Templates share launch sites and ABI constants across multiple wrappers.
    baseline = {name: digest for digest, name in map(str.split, (ROOT / "abi.sha256").read_text().splitlines())}
    track = (ROOT / "aot/track_f/abi.hpp").read_text(encoding="utf-8")
    schemas = {}
    for name in ("TargetAbi", "DraftAbi", "ConsumerAbi"):
        declaration = track.split(f"{name}[] =", 1)[1].split(";", 1)[0]
        schemas[name] = "".join(re.findall(r'R"\((.*?)\)"', declaration))
    assert not list((ROOT / "generated").glob("*.asc"))
    files = [*ROOT.glob("aot/**/*.asc"), *ROOT.glob("aot/**/*.hpp")]

    def signatures(code):
        pairs = re.findall(r"void\s+(dsv41_\w+_v1)\(([^)]+)\)", code)
        assert len(pairs) == len({name for name, _ in pairs})
        return {
            name: tuple(arg.strip().replace("void *", "void* ").split()[0] for arg in args.split(","))
            for name, args in pairs
        }

    sources = []
    for path in files:
        code = path.read_text(encoding="utf-8")
        assert "__cannbotdsl_frame" not in code and "CannBotHost" not in code
        assert not re.search(r"#include .*cannbot", code, re.IGNORECASE)
        if path.name in ("decoder_layer.asc", "exports.hpp"):
            # Expand the two wrapper macro sets without pulling in device headers.
            code = subprocess.check_output(
                [os.getenv("CXX", "c++"), "-E", "-P", "-x", "c++", "-"],
                input=re.sub(r"^#(?:include|pragma).*", "", code, flags=re.M),
                text=True,
            )
        launches = signatures(code)
        constants = dict(re.findall(r'constexpr (?:const )?char\s*\*?(\w+)(?:\[\])?\s*=\s*R"\((.+)\)";', code))
        abis = re.findall(r"const char\s*\*\s*(dsv41_\w+_v1)_abi\((?:void)?\)\s+noexcept\s*{\s*return ([^;]+);", code)
        assert sorted(launches) == sorted(name for name, _ in abis), path
        if path.name == "exports.hpp":
            assert len(launches) == 10
            constants.update(schemas)
        for name, value in abis:
            raw = value[3:-2] if value.startswith('R"(') else constants[value.split("::")[-1]]
            assert isinstance(json.loads(raw), list)
            assert hashlib.sha256(raw.encode()).hexdigest() == baseline[name], name
        sources.append(code)
    declared = (ROOT / "dsv41_ascendc_aot.h").read_text(encoding="utf-8")
    actual = signatures("\n".join(sources))
    assert len(actual) == 156
    assert actual.keys() == baseline.keys()
    assert actual == signatures(declared)
    assert sorted(re.findall(r"const char\* (dsv41_\w+_v1)_abi\(", declared)) == sorted(actual)


@pytest.mark.parametrize("tag, dtype", [("ui8", 3), ("ui32", 15)])
def test_abi_forwards_live_stream_and_noncontiguous_metadata(monkeypatch, tag, dtype):
    current = NS(device="npu:1", npu_stream=300)
    quota = {"cube_core_num": 32, "vector_core_num": 64}
    npu = NS(current_stream=lambda: current, get_stream_limit=lambda stream: quota)
    torch = NS(
        npu=npu,
        bfloat16=1,
        float16=11,
        float32=2,
        uint8=3,
        uint16=12,
        uint32=15,
        int16=13,
        float8_e4m3fn=4,
        int32=5,
        int64=6,
        bool=14,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    symbol = "dsv41_test_aic32_v1"
    lib = Mock()
    abi = [[tag, [None, 1, None], [None, None, 1]], "float", "int64_t"]
    getattr(lib, symbol + "_abi").return_value = json.dumps(abi).encode()
    monkeypatch.setattr(ascendc, "_library", lambda: lib)
    launch = ascendc.program.__wrapped__("test", CoreGrid(32, 64))
    tensor = Mock(device=current.device, dtype=dtype, ndim=3, shape=(6, 1, 128))
    tensor.size.side_effect = lambda i: tensor.shape[i]
    tensor.stride.side_effect = lambda *i: (256, 128, 1)[i[0]] if i else (256, 128, 1)
    tensor.data_ptr.return_value = 0x100000010
    current.npu_stream = 0x100000123
    launch(tensor, 0.5, 0x200000456)
    getattr(lib, symbol).assert_called_once_with(0x100000010, 6, 128, 256, 128, 0.5, 0x200000456, 0x100000123)
    tensor.shape = (6, 2, 128)
    with pytest.raises(ValueError):
        launch(tensor, 0.5, 0)
    quota["cube_core_num"] = 28
    with pytest.raises(RuntimeError):
        launch(tensor, 0.5, 0)
    assert getattr(lib, symbol).call_count == 1


@pytest.mark.parametrize("n", [28, 32, 36])
def test_track_f_only_dispatches_exact_spec(monkeypatch, n):
    from dataclasses import replace

    torch = pytest.importorskip("torch")
    from dsv41_kernels.fused_layer import group_compose as group

    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: None), raising=False)
    monkeypatch.setattr(group, "stream_grid", lambda stream, requested: requested or CoreGrid(n, n * 2))
    monkeypatch.setattr(group, "program", lambda name, grid: (name, grid))
    monkeypatch.setattr(group, "_compile_group_dsl", lambda spec: "dsl")
    for spec, name in group.track_f_variants().items():
        if spec.inline_c1_consumer and n != 32:
            with pytest.raises(ValueError):
                group.compile_fused_decode_group(spec)
            continue
        assert group.compile_fused_decode_group(spec) == (name, CoreGrid(n, 2 * n))
        if n == 32:
            assert group.compile_fused_decode_group(replace(spec, qkv_preload_chunks=4)) == "dsl"
            layer = replace(spec.layer_spec, poll_pause_cycles=16)
            assert group.compile_fused_decode_group(replace(spec, layer_spec=layer)) == "dsl"
        else:
            with pytest.raises(ValueError):
                group.compile_fused_decode_group(replace(spec, qkv_preload_chunks=4))


def test_native_launch_inventory():
    from ascendc.audit import inventory

    sites = [(path, body) for kind, path, _, body in inventory() if kind == "AOT"]
    assert sum(path.endswith("/decoder_layer.asc") for path, _ in sites) == 6
    assert sum(body.startswith("dsv41_track_f_") for _, body in sites) == 10
    assert any(path.startswith("ascendc/vector/") for path, _ in sites)


def test_markov_prepare_fixed_grid(monkeypatch):
    torch = pytest.importorskip("torch")
    from dsv41_kernels.spec_decode import markov

    launch = Mock()
    monkeypatch.setattr(markov, "launch", launch)
    ids = torch.zeros(5, dtype=torch.int32)
    temps = torch.ones(1)
    seeds = ids.long()
    meta, noise = ids.new_empty(8), temps.new_empty(5, 16160)
    markov._prepare[(40,)](
        ids,
        ids,
        ids,
        temps,
        seeds,
        ids,
        meta,
        noise,
        3,
        1,
        1,
        False,
        True,
        2048,
        has_auto_blockify_blacklist_op=True,
    )
    idx = (ids.data_ptr(), 4)
    launch.assert_called_once_with(
        "prepare_markov",
        40,
        idx,
        idx,
        idx,
        (temps.data_ptr(), 4),
        (seeds.data_ptr(), 8),
        (0, 0),
        meta,
        noise,
        3,
        1,
        1,
    )
    with pytest.raises(ValueError):
        markov._prepare[(39,)]


@pytest.mark.parametrize("ratio", [1, 2])
def test_qli_default_selects_aot(monkeypatch, ratio):
    torch = pytest.importorskip("torch")
    from dsv41_kernels.attention.qli_cp8 import compile_qli_cp8

    grid = CoreGrid(32, 64)
    monkeypatch.setattr(ascendc, "program", lambda name, grid: (name, grid))
    monkeypatch.setitem(sys.modules, "cannbotdsl", None)
    for threshold in (None, 4096):
        entry = compile_qli_cp8.__wrapped__(
            6,
            1024,
            8192,
            1028,
            torch.int64,
            ratio=ratio,
            candidate_source=ratio == 1,
            cp8_threshold=threshold,
            grid=grid,
        )
        assert entry == (f"qli_cp8_c{ratio}", grid)
    with pytest.raises(ImportError):
        compile_qli_cp8.__wrapped__(
            6,
            1024,
            8192,
            1028,
            torch.int64,
            ratio=ratio,
            candidate_source=ratio == 1,
            cp8_threshold=2048,
            grid=grid,
        )


def test_capture_can_bind_aot_but_cannot_compile(monkeypatch):
    torch = pytest.importorskip("torch")
    from dsv41_kernels.spec_decode import dspark_glue

    npu = NS(current_device=lambda: 0, is_current_stream_capturing=lambda: True)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(ascendc, "program", lambda name: name if name.endswith("t6") else None)
    assert dspark_glue._compile_tail_post(6) == "dspark_tail_post_t6"
    with pytest.raises(RuntimeError, match="Warm up"):
        dspark_glue._compile_tail_post(5)
