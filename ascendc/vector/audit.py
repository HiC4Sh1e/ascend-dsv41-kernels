"""Inspect standalone device ELFs only. Host ABI strings live in host rodata."""

import re
import subprocess
import sys
from pathlib import Path


def audit(path):
    sections = subprocess.check_output(["readelf", "-SW", path], text=True)
    sizes = re.findall(r"\[\s*\d+\]\s+(\.\S+)\s+\S+\s+\w+\s+\w+\s+([0-9a-fA-F]+)\s", sections)
    if not any(name.startswith(".text") and int(size, 16) for name, size in sizes):
        raise SystemExit(f"{path}: missing device text")
    for name, size in sizes:
        if "rodata" in name and int(size, 16):
            raise SystemExit(f"{path}: {name} contains {int(size, 16)} B")
    symbols = subprocess.check_output(["nm", "-C", path], text=True)
    if "cannbot" in symbols.lower():
        raise SystemExit(f"{path}: unexpected cannbot reference")
    required = {
        "plan": ("columnsVF<384,",),
        "lookup": ("TableRow<true>", "TableRow<false>"),
        "hash_lookup": ("TableRow<true>", "TableRow<false>", "engram::HashLookup"),
        "rolling_hash": ("columnsVF<32,", "engram::Hash"),
        "lookback": ("columnsVF<32,", "engram::Lookback"),
        "replay": ("columnsVF<32,", "engram::Replay"),
        "residual_gate": (
            "gateVF(",
            "productsVF(",
        ),
    }
    vector = {
        "combine": ("addRoute<2>", "addRoute<3>", "addRoute<4>", "finishTile("),
        "residual_gate": ("postVF(", "denseVF(", "residualVF("),
    }
    for name in vector.get(path.name.removesuffix(".device.o"), ()):
        if not any(name in line and "[clone .vector] [clone .thread]" in line for line in symbols.splitlines()):
            raise SystemExit(f"{path}: missing SIMD entry {name}")
        print(f"{path}: SIMD_OK {name}")
    entries = [line for line in symbols.splitlines() if ".vector_simt_entry" in line]
    for name in required.get(path.name.removesuffix(".device.o"), ()):
        if not any(name in line for line in entries):
            raise SystemExit(f"{path}: missing SIMT entry {name}")
        print(f"{path}: SIMT_OK {name}")
    print(f"{path}: ZERO_RODATA_OK")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        audit(Path(arg))
