"""Audit every embedded device ELF, including the linked image, separately from host strings."""

import ctypes
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def audit(path):
    image = path.read_bytes()
    offsets = [m.start() for m in re.finditer(b"\x7fELF", image) if m.start()]
    if not offsets:
        raise ValueError(f"{path}: missing device ELF")
    for offset in offsets:
        with tempfile.NamedTemporaryFile() as elf:
            elf.write(image[offset:])
            elf.flush()
            sections = subprocess.check_output(["readelf", "-SW", elf.name], text=True)
        sizes = re.findall(r"\[\s*\d+\]\s+(\.\S+)\s+\S+\s+\w+\s+\w+\s+([0-9a-fA-F]+)\s", sections)
        if not any(name == ".text" and int(size, 16) for name, size in sizes):
            raise ValueError(f"{path}:{offset} missing .text")
        for name, size in sizes:
            if "rodata" in name and int(size, 16):
                raise ValueError(f"{path}:{offset} {name} has {int(size, 16)} bytes")
    print(path, len(offsets), "ZERO_RODATA_OK")


def exports(path):
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True)
    lib = ctypes.CDLL(str(path.resolve()))
    names = set(re.findall(r" T (dsv41_\w+_v1(?:_abi)?)$", symbols, re.M))
    launches = {name for name in names if name.endswith("_v1")}
    if not launches or names != launches | {name + "_abi" for name in launches}:
        raise ValueError(f"{path}: unpaired entry points")
    result = {}
    for name in launches:
        abi = getattr(lib, name + "_abi")
        abi.restype = ctypes.c_char_p
        result[name] = abi()
        if not result[name]:
            raise ValueError(f"{name}: empty ABI")
    return result


if __name__ == "__main__":
    before, after, *objects = map(Path, sys.argv[1:])
    old, new = exports(before), exports(after)
    changes = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
    if changes:
        raise ValueError(f"Changed exports or ABI bytes {changes}")
    print(len(old), "matching entry points and ABI byte strings")
    for obj in objects:
        audit(obj)
