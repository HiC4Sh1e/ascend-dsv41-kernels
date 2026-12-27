"""Compile all six contracts on the host. No device SDK or driver required."""

import os
import runpy
import shlex
import subprocess
from pathlib import Path

import pytest

from dsv41_kernels._internal.resident_abi import DescCol, RequestCol

ROOT = Path(__file__).resolve().parents[2]


def test_generated_columns():
    generator = runpy.run_path(str(ROOT / "ascendc/abi/generate_python.py"))
    assert generator["OUTPUT"].read_bytes() == generator["render"]().encode()
    assert [int(column) for column in DescCol] == list(range(36))
    assert DescCol.KV_CA_PACKED == 31 and DescCol.AUX_DESC_PTR == 35
    assert [int(column) for column in RequestCol] == [0, 1, 5, 13, 14, 15]


def compile_host(source: Path, output: Path, *flags: str) -> subprocess.CompletedProcess:
    compiler = shlex.split(os.environ.get("CXX", "c++").replace("\\", "/"))
    return subprocess.run(
        [*compiler, *flags, "-std=c++17", "-Wall", "-Werror", "-I", ROOT / "ascendc", "-c", source, "-o", output],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("name", ["resident.cpp", "owner.cpp", "draft.cpp", "verify_positions.cpp"])
def test_host_layouts(tmp_path, name):
    output = tmp_path / "abi.o"
    source = Path(__file__).with_name(name)
    result = compile_host(source, output)
    assert result.returncode == 0, result.stderr
    assert output.stat().st_size > 0


@pytest.mark.parametrize(("args", "reason"), [("1, 32", "multi-request bucket"), ("4, 36", "32-core schedules")])
def test_unsupported_policy(tmp_path, args, reason):
    source = tmp_path / "invalid.cpp"
    source.write_text(
        f'#include "config/kernel_config.hpp"\ndsv41::KernelPolicy<{args}> policy;\n',
        encoding="utf-8",
    )
    result = compile_host(source, tmp_path / "invalid.o")
    assert result.returncode != 0 and reason in result.stderr


@pytest.mark.parametrize("batch", [2, 3, 4])
def test_verify_schedule(tmp_path, batch):
    source = Path(__file__).with_name("verify.cpp")
    result = compile_host(source, tmp_path / "schedule.o", f"-DDSV41_VERIFY_BATCH={batch}")
    assert result.returncode == 0, result.stderr
