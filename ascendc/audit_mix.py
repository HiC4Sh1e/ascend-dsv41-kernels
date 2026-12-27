"""Check the linked AIC instruction budget and reject nonempty rodata."""

import re
import subprocess
import sys

symbol, obj = sys.argv[1:]
entry = symbol + "_mix_"


def readelf(option):
    return subprocess.check_output(["readelf", option, obj], text=True).splitlines()


# Ignore $local aliases with st_size == 0, and unrelated metadata symbols.
sizes = {}
for line in readelf("-sW"):
    fields = line.split()
    if len(fields) < 8 or fields[3:5] != ["FUNC", "GLOBAL"] or fields[6] == "UND":
        continue
    name = fields[7]
    if name in (entry + "aic", entry + "aiv"):
        size = int(fields[2], 0)
        if size <= 0 or sizes.setdefault(name, size) != size:
            sys.exit(f"{obj}: invalid or conflicting size for {name}")
if len(sizes) != 2:
    sys.exit(f"{obj}: expected both global {symbol} MIX functions")
aic, aiv = sizes[entry + "aic"], sizes[entry + "aiv"]
print(f"{obj}: mix_aic={aic} B mix_aiv={aiv} B")
if aic > 16384:
    sys.exit(f"{obj}: mix_aic exceeds 16384 B")

sections = {}
for line in readelf("-SW"):
    match = re.match(r"\s*\[\s*\d+\]\s+(\.\S+)\s+\S+\s+\w+\s+\w+\s+([0-9a-fA-F]+)\s", line)
    if match:
        name, size = match.groups()
        sections[name] = sections.get(name, 0) + int(size, 16)
if not sections.get(".text"):
    sys.exit(f"{obj}: no linked .text section")
for name, size in sections.items():
    if size and "rodata" in name:
        sys.exit(f"{obj}: {name} contains {size} B")
print("ZERO_RODATA_OK")
