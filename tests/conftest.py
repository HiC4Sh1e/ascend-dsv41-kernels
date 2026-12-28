"""Run the actual A3 flattened exports with host GM and independent CPU goldens."""

import ctypes
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dsv41_kernels._internal import ascendc

ROOT = Path(__file__).resolve().parents[1]
VECTOR = ROOT / "ascendc/vector"


@pytest.fixture(scope="session")
def a3_library(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a3")
    units = [VECTOR / f for f in (VECTOR / "engram_moe.sources").read_text().splitlines()]
    assert len(units) == 9
    units.append(VECTOR / "setup/decode.asc")
    source = directory / "a3.cpp"
    code = "\n".join(p.read_text() for p in units)
    if sys.platform == "win32":
        code = code.replace('__attribute__((visibility("default")))', "__declspec(dllexport)")
    source.write_text(code)
    lib = directory / ("a3.dll" if sys.platform == "win32" else "a3.so")
    compiler = shlex.split(os.getenv("CXX", "c++").replace("\\", "/"))
    subprocess.run(
        [
            *compiler,
            "-std=c++17",
            "-Wall",
            "-Werror",
            "-ffp-contract=off",
            "-DDSV41_HOST_TEST",
            "-I",
            VECTOR / "engram",
            "-I",
            VECTOR / "moe",
            "-shared",
            "-fPIC",
            source,
            "-o",
            lib,
        ],
        check=True,
    )
    return ctypes.CDLL(str(lib))


@pytest.fixture
def a3_cpu(a3_library, monkeypatch):
    torch = pytest.importorskip("torch")
    from dsv41_kernels.engram import embedding, gate, hash, state

    for mod in (embedding, gate, hash, state):
        monkeypatch.setattr(mod, "check_device", lambda *args: None)
    stream = SimpleNamespace(device=torch.device("cpu"), npu_stream=0)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
    monkeypatch.setattr(ascendc, "_library", lambda: a3_library)
    clear_programs = ascendc.program.cache_clear
    clear_programs()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(451)
        yield torch
    clear_programs()
