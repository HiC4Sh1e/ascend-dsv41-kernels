"""Emit only the stream ABI around typed AIV kernels. Called by the root AscendC Makefile."""

import json
import re
import sys
from pathlib import Path


def export(name, signature):
    params = ["uint32_t grid"]
    abi = ["uint32_t"]
    args = []
    for param in signature.split(","):
        kind, key = param.strip().rsplit(" ", 1)
        if kind.startswith("__gm__"):
            params.append(f"uint64_t {key}")
            args.append(f"reinterpret_cast<{kind}>({key})")
            abi.append("uint64_t")
        elif kind in ("Index", "Score"):
            params.extend([f"uint64_t {key}", f"int32_t {key}_type"])
            args.append(f"{kind}{{{key}, {key}_type}}")
            abi.extend(["uint64_t", "int32_t"])
        else:
            params.append(param.strip())
            args.append(key)
            abi.append(kind)
    symbol = f"dsv41_{name}_v1"
    prefix = 'extern "C" __attribute__((visibility("default")))'
    return f"""
{prefix} const char* {symbol}_abi(void) noexcept {{
    return R"abi({json.dumps(abi)})abi";
}}
{prefix} void {symbol}({", ".join(params)}, void* stream) noexcept {{
    {name}<<<grid, 0, stream>>>({", ".join(args)});
}}
"""


def generate(source, output):
    kernels = re.findall(r"__global__ __aicore__ void (\w+)\(([^)]*)\)", source.read_text())
    if not kernels:
        raise ValueError(f"No kernels found in {source}")
    code = f"#include <{source.name}>\nusing namespace dsv41::vector::spec;\n"
    if output.stem.endswith("_t7"):
        # Give both device symbols and their stream ABI independent names.
        defines = "".join(f"#define {name} {name}_t7\n" for name, _ in kernels)
        code = "#define DSV41_DRAFT7\n#define spec spec_t7\n" + defines + code
        kernels = [(name + "_t7", args) for name, args in kernels]
    output.write_text(code + "".join(export(*kernel) for kernel in kernels))


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))
