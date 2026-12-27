"""Check raw JSON against SHA-256 fingerprints of 91ca706's 156 ABI strings."""

import ctypes
import hashlib
import json
import sys
from pathlib import Path


def check(library):
    lib = ctypes.CDLL(str(library.resolve()))
    baseline = {name: digest for digest, name in map(str.split, Path("abi.sha256").read_text().splitlines())}
    names = Path("build/names").read_text().splitlines()
    if len(baseline) != 156 or not baseline.keys() <= set(names):
        raise ValueError("Incomplete 91ca706 ABI inventory")
    for name in names:
        abi = getattr(lib, name + "_abi")
        abi.restype = ctypes.c_char_p
        raw = abi()
        if not raw or not isinstance(json.loads(raw), list):
            raise ValueError(f"Invalid ABI for {name}")
        if name in baseline and hashlib.sha256(raw).hexdigest() != baseline[name]:
            raise ValueError(f"ABI bytes changed for {name}")
    print(f"{len(names)} JSON signatures, {len(baseline)} matching 91ca706")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
