"""Recompute the R1 accuracy and paired latency gates from raw measurements."""

import json
import statistics
import sys
from pathlib import Path

EXPECTED = {
    "draft",
    "pack",
    "unpack",
    "publish",
    "prepare",
    "swa",
    "swa_prep",
    "winners",
    "greedy",
    "rows",
    "finish",
    "ratio",
    "full_ratio",
    "synthetic",
    "dense",
    "entropy",
    "block",
    "residual",
    "embedding",
    "init",
    "collapse",
    "mean",
    "post",
    "padding",
    "counts",
    "rope",
    "target",
}


def verify(results, edges):
    expected_edges = {
        f"{steps}_{blocks}_{mode}"
        for steps, blocks in ((5, 1), (5, 33), (10, 7))
        for mode in ("ratio", "synthetic", "block", "dense")
    }
    if set(results) != EXPECTED or set(edges) != expected_edges:
        raise ValueError("Incomplete A2 coverage")
    failures = [key for key, errors in edges.items() if len(errors) != 4 or any(errors)]
    for key, result in results.items():
        timings = result["triton_aot_us"]
        if len(timings) != (128 if key == "target" else 32):
            raise ValueError(f"{key}: incomplete AB/BA pairs")
        delta = statistics.median(b - a for a, b in timings)
        if delta != result["delta_us"]:
            raise ValueError(f"{key}: inconsistent median")
        for i, (different, error, cosine) in enumerate(result["mismatch_bytes_max_abs_cosine"]):
            reduction = (key == "publish" and i == 0) or (
                key in {"full_ratio", "ratio", "synthetic", "dense", "entropy", "block", "residual"} and i >= 2
            )
            if different and not (reduction and error <= 1e-5 and cosine >= 0.999999):
                failures.append(f"{key}[{i}] precision")
        if not delta <= 0:
            failures.append(f"{key} {delta:+.6f} us")
    return failures


if __name__ == "__main__":
    graph, edges = (json.loads(Path(filename).read_text()) for filename in sys.argv[1:])
    failed = verify(graph, edges)
    if failed:
        sys.exit("R1 FAIL\n" + "\n".join(failed))
    print("R1 PASS")
