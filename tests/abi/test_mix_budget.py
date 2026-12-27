"""Exercise the same readelf contract on hosts without CANN or a device."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

AUDIT = Path(__file__).resolve().parents[2] / "ascendc/audit_mix.py"


def audit(monkeypatch, *, aic=16384, rodata=0, aiv=True):
    name = "resident_draft_full_w8a8_bs4_kernel"
    symbols = f"1: 0000 {aic} FUNC GLOBAL DEFAULT 1 {name}_mix_aic\n"
    if aiv:
        symbols += f"2: 4000 21000 FUNC GLOBAL DEFAULT 1 {name}_mix_aiv\n"
    sections = f"[ 1] .text PROGBITS 0000 0040 00A000 AX\n[ 2] .rodata.cst8 PROGBITS 0000 B000 {rodata:06X} A"

    def readelf(command, *, text):
        assert command[0] == "readelf" and command[2] == "draft.o" and text
        return {"-sW": symbols, "-SW": sections}[command[1]]

    monkeypatch.setattr(subprocess, "check_output", readelf)
    monkeypatch.setattr(sys, "argv", [str(AUDIT), name, "draft.o"])
    runpy.run_path(str(AUDIT))


def test_exact_budget(monkeypatch, capsys):
    audit(monkeypatch)
    assert "ZERO_RODATA_OK" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("options", "message"),
    [({"aic": 16385}, "exceeds"), ({"rodata": 8}, "rodata.cst8"), ({"aiv": False}, "expected both")],
)
def test_reject_invalid_mix(monkeypatch, options, message):
    with pytest.raises(SystemExit, match=message):
        audit(monkeypatch, **options)
