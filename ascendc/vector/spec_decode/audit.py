"""Audit every embedded device ELF, including the linked image, separately from host strings."""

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
        if not any(name.startswith(".text") and int(size, 16) for name, size in sizes):
            raise ValueError(f"{path}:{offset} missing .text")
        for name, size in sizes:
            if "rodata" in name and int(size, 16):
                raise ValueError(f"{path}:{offset} {name} has {int(size, 16)} bytes")
    print(path, len(offsets), "ZERO_RODATA_OK")


if __name__ == "__main__":
    for obj in sys.argv[1:]:
        audit(Path(obj))
