"""Unit tests for the standalone AscendC C++ microarchitecture optimizer (ascendc/optimize_asc.py)."""

from __future__ import annotations

import pathlib
import sys
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ascendc"))

import optimize_asc  # noqa: E402

GENERATED = ROOT / "ascendc" / "generated"
GRID24_TAR = ROOT / "dist" / "rsi-r2-grid" / "rsi-r2-grid-source.tar.gz"


def test_track_f_native_sources():
    import re

    assert not list(GENERATED.glob("track_f_*.asc"))
    native = GENERATED.parent / "aot"
    headers = sorted((native / "track_f").glob("*.hpp"))
    assert headers
    total = 0
    for path in [native / "track_f.asc", *headers]:
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"\b(?:v|in_tile|offset|view)\d+\b|\+ 0\b|cannbot", source, re.I)
        lines = len(source.splitlines())
        assert lines <= 600, path
        total += lines
    assert total <= 5000


def test_mix_template_is_clean_and_idempotent():
    assert not list(GENERATED.glob("mix_*_aic*.asc"))
    src = (ROOT / "ascendc/aot/lmhead_mix.asc").read_text(encoding="utf-8")
    assert src.count('extern "C" __attribute__((visibility("default"))) void dsv41_mix_') == 30
    opt, rep = optimize_asc.optimize_source(src)
    assert opt == src
    assert rep["cleared_unroll_warns"] == 0
    assert rep["ubmem_grp1"] == 0
    assert rep["ubmem_grp2"] == 0


def test_raw_unroll_warning_clearing():
    sample = (
        "__simd_vf__ inline void vf_dummy()\n"
        "{\n"
        "  #pragma unroll 4\n"
        "  for (int32_t i = 0; i < 8; i = (int32_t)((uint32_t)i + (uint32_t)1)) {\n"
        "  }\n"
        "}\n"
    )
    opt1, rep1 = optimize_asc.optimize_source(sample)
    assert rep1["cleared_unroll_warns"] == 1
    assert "#pragma unroll 1" in opt1
    opt2, rep2 = optimize_asc.optimize_source(opt1)
    assert opt2 == opt1
    assert rep2["cleared_unroll_warns"] == 0


def test_grid24_archive_all_units_if_present():
    if not GRID24_TAR.is_file():
        return
    with tarfile.open(GRID24_TAR, "r:gz") as tf:
        asc_members = [m for m in tf.getmembers() if m.name.endswith(".asc")]
        assert len(asc_members) == 24
        track_f_count = 0
        for member in asc_members:
            raw = tf.extractfile(member).read().decode("utf-8")
            opt1, rep1 = optimize_asc.optimize_source(raw)
            opt2, _ = optimize_asc.optimize_source(opt1)
            assert opt2 == opt1
            if "track_f_" in member.name:
                track_f_count += 1
                assert rep1["ubmem_grp1"] == 1, member.name
                assert rep1["ubmem_grp2"] == 1, member.name
                assert rep1["g1_mte2_v"] == 1, member.name
                assert rep1["g2_mte2_v"] == 1, member.name
        assert track_f_count == 9
