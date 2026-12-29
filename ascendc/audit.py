"""Inventory Python kernel launches, scheduling sites and actual AscendC grids without importing torch."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "dsv41_kernels"
SITES = re.compile(
    r"\b(?:get_(?:block_idx|subblock_id|stream_limit|device_properties|platform_info)|"
    r"global_sync_all|cube_sync_all|vec_sync_all|BlockSync|stream_grid|prepare_launch|"
    r"(?:cube|vec)_sync_block_(?:arrive|wait))\b"
    r"|\b(?:NUM_CORES|AI[CV]_CORE_MAX_NUM|NUM_BLOCKS|AIV_BLOCKS|LARGE_AG_AIV_BLOCKS|num_ai[cv]|resident_aic)\s*="
    r"|\b(?:core|aiv|worker|owner|bid|block|cube_core_num|vector_core_num|target_aiv)\s*"
    r"(?:[<>!=]=?|[*/%+-])\s*(?:2[789]|3[0126]|5[6-9]|6[0-4]|72)\b"
)
DEVICE_SITES = re.compile(
    r"\b(?:block_idx|block_num|asc_get_sub_block_(?:id|num)|ffts_cross_core_sync|"
    r"asc_sync_block_wait|asc_sync_wait|asc_sync_notify|asc_sync_data_barrier)\b"
)


def inventory():
    for path in sorted(SOURCE.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        for node in sorted(ast.walk(ast.parse(source)), key=lambda n: getattr(n, "lineno", 0)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                name = ast.unparse(node.func.value)
                if name == "programs":  # dictionary lookup for the precompiled OPT-62 program
                    continue
                kind = "indexed" if isinstance(node.func.slice, ast.Tuple) else "DSL"
                yield kind, rel, node.lineno, ast.unparse(node.func)
        for line, body in enumerate(source.splitlines(), 1):
            if SITES.search(body) and not body.lstrip().startswith("#"):
                yield "site", rel, line, body.strip()
    native = ROOT / "ascendc" / "aot"
    exports = native / "track_f" / "exports.hpp"
    for line, body in enumerate(exports.read_text(encoding="utf-8").splitlines(), 1):
        grid = re.fullmatch(r"TRACK_F_GRID\((\d+)\)", body)
        if grid:
            for mode in ("head", "tail", "draft"):
                symbol = f"dsv41_track_f_{mode}_aic{grid[1]}_v1"
                yield "AOT", exports.relative_to(ROOT).as_posix(), line, f"{symbol}[{grid[1]}]"
        direct = re.match(r"TRACK_F_EXPORT[(](dsv41_track_f_\w+_v1), \w+, (\d+),", body)
        if direct:
            yield "AOT", exports.relative_to(ROOT).as_posix(), line, f"{direct[1]}[{direct[2]}]"
    for tree in (native, native.parent / "vector"):
        for path in sorted(tree.rglob("*")):
            if path.suffix not in {".asc", ".hpp"}:
                continue
            rel = path.relative_to(ROOT).as_posix()
            for line, body in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if body.lstrip().startswith("//"):
                    continue
                if "<<<" in body:
                    yield "AOT", rel, line, body.strip()
                if DEVICE_SITES.search(body):
                    yield "device", rel, line, body.strip()


if __name__ == "__main__":
    for kind, path, line, expression in inventory():
        print(f"{kind}\t{path}:{line}\t{expression}")
