"""950DT only, after device release. Run from a Git checkout with CANN 9.3 sourced.

python tests/npu/verify_a3_engram_moe.py --device 0
Build and audit before probing availability. No NPU initialization until the idle check passes.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "91ca706616d5821f5e687f65ed3c41473d396600"


def idle(record=None):
    report = subprocess.check_output(["npu-smi", "info"], text=True)
    print(report, flush=True)
    free = set(re.findall(r"No running processes found in NPU\s+(\d+)", report, re.I))
    busy = re.search(r"\|\s*\d+(?:\s+\d+)?\s*\|\s*\d+\s*\|", report)
    ready = free == set("01234567") and len(re.findall(r"\bOK\b", report)) >= 8 and not busy
    if record:
        record({"status": "ready" if ready else "blocked", "idle_devices": sorted(map(int, free)), "smi": report})
    if not ready:
        raise SystemExit("Cannot confirm all eight NPUs idle. Refusing to initialize a device.")


def baseline(directory, module):
    # Triton needs an inspectable source path. Resolve unchanged relative imports in the live package.
    family, stem = module.split("/")
    path = Path(directory) / f"{stem}.py"
    path.write_bytes(subprocess.check_output(["git", "show", f"{BASE}:src/dsv41_kernels/{module}.py"], cwd=ROOT))
    name = f"dsv41_kernels.{family}._baseline_{stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def compare(t, a, b, reduction):
    passed = len(a) == len(b)
    error, cosine = 0.0, 1.0
    for x, y in zip(a, b, strict=True):
        x, y = x.cpu().contiguous(), y.cpu().contiguous()
        if x.shape != y.shape or x.dtype != y.dtype:
            return False, float("inf"), 0.0
        if reduction and x.is_floating_point():
            x, y = x.double().flatten(), y.double().flatten()
            diff = (x - y).abs().max().item()
            cos = 1.0 if t.equal(x, y) else t.nn.functional.cosine_similarity(x, y, dim=0).item()
            passed &= diff <= 1e-5 and cos >= 0.999999
            error, cosine = max(error, diff), min(cosine, cos)
        else:
            passed &= t.equal(x.view(t.uint8), y.view(t.uint8))
    return passed, error, cosine


def capture(t, fn, calls):
    graph = t.npu.NPUGraph()
    with t.npu.graph(graph, stream=t.npu.current_stream()):
        for _ in range(calls):
            outputs = fn()
    return graph, outputs


def paired(t, name, make, repeats, reduction=False, calls=1):
    # Independent output buffers and identical initialization for in-place calls.
    a, b = make(False), make(True)
    ref, test = a(), b()
    ok, err, cos = compare(t, ref, test, reduction)
    exact = compare(t, ref, test, False)[0]
    for _ in range(5):
        a()
        b()
    t.npu.synchronize()
    if calls > 1:
        ref = tuple(x.clone() for x in ref)
        test = tuple(x.clone() for x in test)
        t.npu.synchronize()
        ga, ya = capture(t, a, calls)
        gb, yb = capture(t, b, calls)
        a, b = ga.replay, gb.replay
        for _ in range(5):
            a()
            b()
        t.npu.synchronize()
        ok_graph, graph_err, graph_cos = compare(t, ya, yb, reduction)
        ok &= ok_graph and compare(t, ref, ya, False)[0] and compare(t, test, yb, False)[0]
        exact &= compare(t, ya, yb, False)[0]
        err, cos = max(err, graph_err), min(cos, graph_cos)
    deltas = []
    samples = []
    for _ in range(repeats):
        pair = []
        for order in ((a, b), (b, a)):
            events = [t.npu.Event(enable_timing=True) for _ in range(3)]
            events[0].record()
            order[0]()
            events[1].record()
            order[1]()
            events[2].record()
            events[2].synchronize()
            first, second = (events[i].elapsed_time(events[i + 1]) * 1000 for i in range(2))
            if not all(math.isfinite(v) and v > 0 for v in (first, second)):
                raise RuntimeError(f"{name}: invalid event duration")
            samples.append({"order": "AB" if order[0] is a else "BA", "us": [first, second]})
            pair.append(second - first if order[0] is a else first - second)
        deltas.append(statistics.mean(pair) / calls)
    delta = statistics.median(deltas)
    print(f"{name} parity={ok} max_abs={err:g} cos={cos:.9f} median_paired_delta_us={delta:+.4f}", flush=True)
    return dict(
        name=name,
        calls_per_event=calls,
        exact=exact,
        parity=ok,
        max_abs=err if reduction else None,
        cosine=cos if reduction else None,
        median_paired_delta_us=delta,
        samples=samples,
        passed=ok and delta <= 0,
    )


def cases(t, directory):
    from dsv41_kernels import engram as new
    from dsv41_kernels._internal.vector import launch
    from dsv41_kernels.moe.local_fp4 import pad_local_ids

    old_hash, old_pair, old_gate, old_state, old_moe, old_pad = [
        baseline(directory, m)
        for m in (
            "engram/hash_triton",
            "engram/embedding_triton",
            "engram/gate_triton",
            "engram/state_triton",
            "moe/prefill",
            "moe/local_fp4",
        )
    ]

    def ints(values, dtype=t.int32):
        return t.tensor(values, dtype=dtype, device="npu")

    def rand(*shape):
        return t.randn(*shape, device="npu")

    qsl = ints([0, 2, 2, 5, 5])
    inputs = (
        ints([1, 2, 3, 4, 5, 6]),
        ints([0, 1, 6, 7, 8, 0], t.int64),
        qsl,
        ints([5]),
        ints([[2, 3, -1]] * 4),
        ints(list(range(32))),
        ints([[7, 11, 13, 23], [5, 7, 3, 9]], t.int64),
        ints([29] * 48, t.int64),
        ints([0] * 48),
    )
    options = dict(pad_id=10, image_id=4, image_pad_id=5)

    def hash_case(use_new):
        mask = t.empty(6, dtype=t.bool, device="npu")
        fn = (new if use_new else old_hash).run_engram_hash
        return lambda: (fn(*inputs, mask, **options), mask)

    yield "hash", hash_case, False
    hashes = hash_case(False)()[0]
    for mx in (False, True):
        tables = []
        for _ in range(2):
            w = t.randint(-32, 32, (24, 256), dtype=t.int8)
            s = t.randint(124, 131, (24, 8), dtype=t.uint8) if mx else t.rand(24, 8)
            tables.extend([(w.float().to(t.float8_e4m3fn) if mx else w).npu(), s.npu()])
        shard = dict(start0=0, start1=4, head=15)

        def lookup(use_new, tables=tables, shard=shard):
            fn = (new if use_new else old_pair).lookup_pair
            return lambda: (fn(hashes, *tables, **shard),)

        def fused(use_new, tables=tables, shard=shard):
            mask = t.empty(6, dtype=t.bool, device="npu")
            fn = (new if use_new else old_pair).run_engram_hash_and_lookup
            return lambda: (*fn(*inputs, mask, *tables, **shard, **options), mask)

        yield f"lookup_mx{mx}", lookup, False
        yield f"hash_lookup_mx{mx}", fused, False

    hidden, kv, q, k = [rand(*shape).bfloat16() for shape in ((6, 4, 5120), (6, 25600), (4, 5120), (4, 5120))]
    active = ints([1, 1, 0, 0, 1, 1], t.bool)
    for post in (None, (rand(6, 5120).bfloat16(), rand(6, 4), rand(6, 4, 4))):

        def gate(use_new, post=post):
            fn = (new if use_new else old_gate).fused_engram_gate
            return lambda: (fn(hidden, kv, q, k, active, 1e-6, hc_post=post),)

        yield f"gate_post{post is not None}", gate, True

    groups, starts = ints([0, 2]), ints([1, 0, 7, 0])

    def replay(use_new):
        slots = ints([list(range(8))] * 3, t.int64)
        fn = (new if use_new else old_state).run_engram_state_update

        def run():
            fn(slots, groups, qsl, inputs[1], starts, num_reqs=4, replay_window=2, pad_slot_id=-1)
            return (slots,)

        return run

    yield "replay", replay, False
    idx, n, ids = ints([1, 0]), ints([0, 3]), ints([[1, 2, 3], [4, 5, 6]])

    def lookback(use_new):
        history, graph, valid = ints([[0] * 3] * 4), ints([0] * 5), ints([0])
        fn = (new if use_new else old_state).gather_lookback

        def run():
            fn(history, idx, n, ids, num_reqs=2, query=qsl, graph_query=graph, valid_count=valid, num_tokens=5)
            return history, graph, valid

        return run

    yield "lookback", lookback, False

    for draft, routes, live in ((True, 15, 9), (False, 36, 30), (False, 36, 12), (False, 36, 6)):

        def pad(use_new, draft=draft, routes=routes, live=live):
            values = list(range(1, routes + 1))
            if live == 6:
                values[:live] = [0, 8, 16, 256, 264, 383]
            tail = ints(values, t.int64)
            fn = (pad_local_ids if use_new else old_pad.pad_local_ids)[(1,)]

            def run():
                fn(tail, live, draft, routes)
                return (tail,)

            return run

        yield f"pad_{routes}_{live}", pad, False
    experts, prob, inv = (
        ints([4] * 5 + [7] * 7 + list(range(24)), t.int64),
        rand(36).abs(),
        ints(list(reversed(range(36)))),
    )

    def plan(use_new):
        result = (t.empty_like(inv), t.empty_like(prob), t.empty_like(inv))
        args = (experts, prob, inv, *result)

        def run():
            if use_new:
                launch("moe_plan", *args, 1)
            else:
                old_moe._plan_routes[(1,)](*args)
            return result

        return run

    yield "plan", plan, False
    base_codes = plan(False)()[2]
    # Each group scatters to arbitrary output rows. Interleave the groups to
    # expose cache-line collisions and cross the 64-block resident grid.
    group_count = 342
    scattered = t.arange(group_count * 36, dtype=t.int32, device="npu")
    scattered = scattered.view(36, group_count).T.contiguous().flatten()
    multi = experts.repeat(group_count), prob.repeat(group_count), scattered

    def large_plan(use_new):
        result = (t.empty_like(scattered), t.empty_like(multi[1]), t.empty_like(scattered))

        def run():
            if use_new:
                launch("moe_plan", *multi, *result, group_count)
            else:
                old_moe._plan_routes[(group_count,)](*multi, *result)
            return result

        return run

    yield "plan_342", large_plan, False
    # The production six-token grouping pads a 2048-token prompt to 2052.
    for tokens in (6, 2052):
        groups = tokens // 6
        row_base = t.arange(groups, device="npu", dtype=t.int32)[:, None] * (36 * 16)
        codes = (base_codes[None, :] + row_base).flatten()
        down = rand(tokens * 6, 4, 5120)

        def combine(use_new, tokens=tokens, down=down, codes=codes):
            result = t.empty((tokens, 5120), dtype=t.bfloat16, device="npu")

            def run():
                if use_new:
                    launch("moe_combine", down, codes, result, tokens)
                else:
                    old_moe._combine[(tokens * 5,)](down, codes, result, BLOCK=1024)
                return (result,)

            return run

        yield f"combine_{tokens}", combine, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", action="store_true", help="Time repeated calls in separate ACLGraphs")
    parser.add_argument("--device", type=int, default=0, choices=range(8))
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--prebuilt", action="store_true", help="Use the package-local audited AOT library")
    parser.add_argument("--json", type=Path, default=Path("a3_results.json"))
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("positive --pairs required")
    if not args.prebuilt:
        subprocess.run(["make", "-C", str(ROOT / "ascendc"), "check-vector", "install"], check=True)
    lib = ROOT / "src/dsv41_kernels/libdsv41_ascendc_aot.so"
    symbols = subprocess.check_output(["nm", "-D", str(lib)], text=True)
    deps = subprocess.check_output(["readelf", "-d", str(lib)], text=True)
    if "cannbot" in (symbols + deps).lower():
        raise SystemExit("Unexpected cannbot dependency")
    units = (ROOT / "ascendc/vector/engram_moe.sources").read_text().splitlines()
    exports = sorted(re.findall(r" T (dsv41_\w+_v1(?:_abi)?)$", symbols, re.M))
    for unit in units:
        symbol = "dsv41_" + unit.removesuffix(".asc").replace("/", "_") + "_v1"
        if symbol not in exports or symbol + "_abi" not in exports:
            raise SystemExit(f"Missing export pair for {symbol}")
    results = dict(
        baseline=BASE,
        device=args.device,
        seed=451,
        graph=args.graph,
        task_queue_enable=os.getenv("TASK_QUEUE_ENABLE"),
        pairs=args.pairs,
        cases=[],
        library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        exports=exports,
        cannbot=False,
        A="Triton",
        B="AscendC",
    )

    def record(fields):
        results.update(fields)
        args.json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")

    idle(record)
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    torch.manual_seed(451)
    failed = []
    record(dict(status="running", torch=torch.__version__, torch_npu=torch_npu.__version__))
    try:
        stream = torch.npu.Stream() if args.graph else torch.npu.current_stream()
        with tempfile.TemporaryDirectory() as directory, torch.npu.stream(stream):
            for name, factory, reduction in cases(torch, directory):
                calls = 8 if name == "combine_2052" else 64
                result = paired(torch, name, factory, args.pairs, reduction, calls if args.graph else 1)
                results["cases"].append(result)
                record({})
                if not result["passed"]:
                    failed.append(name)
    finally:
        torch.npu.synchronize()
        torch.npu.empty_cache()
    record(dict(status="failed" if failed else "passed", failed=failed))
    if failed:
        raise SystemExit(f"A3 failed: {failed}")


if __name__ == "__main__":
    main()
