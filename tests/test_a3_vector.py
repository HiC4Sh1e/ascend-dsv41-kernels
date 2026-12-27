"""A3 host exports against independent PyTorch CPU goldens."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VECTOR = ROOT / "ascendc/vector"


def test_no_jit():
    pkg = ROOT / "src/dsv41_kernels"
    paths = [*pkg.glob("engram/*_triton.py"), pkg / "moe/prefill.py", pkg / "moe/local_fp4.py"]
    assert len(paths) == 6
    for path in paths:
        code = path.read_text()
        assert "@triton.jit" not in code and "import triton" not in code


def test_exports(a3_library):
    for unit in (VECTOR / "engram_moe.sources").read_text().splitlines():
        p = VECTOR / unit
        name = f"dsv41_{p.parent.name}_{p.stem}_v1"
        assert getattr(a3_library, name) and getattr(a3_library, name + "_abi")


@pytest.mark.parametrize("mx", [True, False])
@pytest.mark.parametrize("head", [0, 6, 15, 21])
def test_lookup(a3_cpu, mx, head):
    from dsv41_kernels.engram import lookup_pair, run_engram_hash, run_engram_hash_and_lookup

    t = a3_cpu
    ids = t.tensor([2, 3, 8, 4, 9, 1], dtype=t.int32)
    positions = t.tensor([0, 1, 2, 7, 8, 9])
    query = t.tensor([0, 3, 3, 5, 5], dtype=t.int32)
    prior = t.full((4, 3), -1, dtype=t.int32)
    prior[2] = t.tensor([6, -1, 2])
    mapping = t.arange(10, dtype=t.int32) + 1
    mapping[3] = -1
    mult = t.arange(1, 9).reshape(2, 4)
    primes = t.full((2, 3, 8), 13)
    offsets = t.arange(48, dtype=t.int32) % 3
    active = t.empty(6, dtype=t.bool)
    args = (ids, positions, query, t.tensor([5], dtype=t.int32), prior, mapping, mult, primes, offsets, active)
    options = dict(pad_id=11, image_id=8, image_pad_id=9)
    expected = t.empty((6, 2, 24), dtype=t.int32)
    # Explicit compressed contexts include map rejection, image stops and a missing middle predecessor.
    for i, context in enumerate([[3], [], [], [5, 7, 11, 3], [], []]):
        for layer in range(2):
            r = 0
            for j, value in enumerate(context + [11] * (4 - len(context))):
                r ^= value * int(mult[layer, j])
                if j:
                    a = (j - 1) * 8
                    expected[i, layer, a : a + 8] = r % 13 + offsets[layer * 24 + a : layer * 24 + a + 8]
    mask = t.tensor([True, True, False, True, False, False])
    for invert in (True, None):
        hashes = run_engram_hash(*args, **options, blocked_mask=invert)
        assert t.equal(hashes, expected) and t.equal(active, ~mask if invert else mask)
    tables, golden = [], []
    for layer, start in enumerate([2, 5]):
        w = t.randint(-100, 100, (8, 256), dtype=t.int8)
        s = t.rand(8, 8)
        if mx:
            w = w.float().to(t.float8_e4m3fn)
            s = t.tensor([0, 124, 126, 127, 128, 129, 130, 131], dtype=t.uint8).repeat(8, 1)
        tables.extend([w, s])
        factors = 2.0 ** (s.float() - 127) if mx else s
        values = (w.float() * factors.repeat_interleave(32, 1)).bfloat16()
        idx = expected[:, layer, head : head + 3] - start
        golden.append(t.where(((idx >= 0) & (idx < 8)).unsqueeze(-1), values[idx.clamp(0, 7)], 0))
    shard = dict(head=head, start0=2, start1=5)
    assert t.equal(lookup_pair(hashes, *tables, **shard), t.cat(golden))
    active.fill_(False)
    fused = run_engram_hash_and_lookup(*args, *tables, **shard, **options)
    assert t.equal(t.cat(fused), t.cat(golden)) and t.equal(active, mask)


def test_state(a3_cpu):
    from dsv41_kernels.engram import gather_lookback, run_engram_state_update

    t = a3_cpu
    slots = t.arange(36).reshape(3, 12)
    expected = slots.clone()
    expected[::2, 4:6] = -2
    q = t.tensor([0, 3, 7], dtype=t.int32)
    run_engram_state_update(
        slots[:, :7],
        t.tensor([0, 2]),
        q,
        t.arange(7),
        t.tensor([0, 4], dtype=t.int32),
        num_reqs=2,
        replay_window=2,
        pad_slot_id=-2,
    )
    assert t.equal(slots, expected)
    history = t.empty(4, 3, dtype=t.int32)
    graph, valid = t.empty(5, dtype=t.int32), t.empty(1, dtype=t.int32)
    args = (history, t.tensor([1, 0]), t.tensor([0, 2], dtype=t.int32), slots[:, :7])
    gather_lookback(*args, num_reqs=2, query=q, graph_query=graph, valid_count=valid, num_tokens=9)
    assert graph.tolist() == [0, 3, 7, 9, 9] and valid.item() == 9
    assert history.tolist() == [[13, 12, -1]] + [[-1] * 3] * 3
    gather_lookback(*args, num_reqs=0)
    assert (history == -1).all()


@pytest.mark.parametrize("post", [False, True])
@pytest.mark.parametrize("d", [127, 513, 5120])
def test_gate(a3_cpu, post, d):
    from dsv41_kernels.engram import fused_engram_gate

    t = a3_cpu
    h = t.randint(-3, 4, (2, 4, d)).bfloat16()
    kv = t.randint(-3, 4, (2, 5 * d)).bfloat16()
    q, k = [t.randint(-2, 3, (d, 4)).bfloat16().T for _ in range(2)]
    mask = t.tensor([False, False, True, False])[::2]
    x = t.ones(2, d, dtype=t.bfloat16)
    coeff = t.arange(32).reshape(2, 4, 4).float() / 8
    extra = (x, t.ones(2, 4), coeff) if post else None
    src = (t.einsum("tsd,tsb->tbd", h.float(), coeff) + 1).bfloat16().float() if post else h.float()
    key, value = kv.float().reshape(2, 5, d).split([4, 1], dim=1)
    dot = (src * (q.float() * k.float()) * key).sum(-1)
    dot *= t.rsqrt(src.square().mean(-1) + 1e-6) * t.rsqrt(key.square().mean(-1) + 1e-6)
    dot *= d**-0.5
    g = t.sigmoid(t.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    expected = (src + (g * mask[:, None]).unsqueeze(-1) * value).bfloat16()
    result = fused_engram_gate(h, kv, q, k, mask, 1e-6, writeback=not post, hc_post=extra)
    assert (result is h) == (not post)
    t.testing.assert_close(result, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("draft", "blocks", "free"),
    [
        (False, [0, *range(1, 30)], 30),
        (False, [0, 1, 2, 32, 33, 47], 3),
        (False, [*range(33, 45)], 1),
        (True, [*range(1, 13)], 13),
        (True, [0, 1, 15], 2),
    ],
)
def test_pad_block_bounds(a3_cpu, draft, blocks, free):
    from dsv41_kernels.moe.local_fp4 import pad_local_ids

    routes = 15 if draft else 36
    live = len(blocks)
    ids = a3_cpu.full((routes,), -1, dtype=a3_cpu.int64)
    ids[:live] = a3_cpu.tensor(blocks) * 8
    pad_local_ids[(1,)](ids, live, draft, routes)
    assert ids[:live].tolist() == [block * 8 for block in blocks]
    tail = ids[live:].tolist()
    if not draft and 0 not in blocks:
        assert tail.pop(0) == 0
    assert {expert // 8 for expert in tail} == {free}


@pytest.mark.parametrize("draft", [True, False])
def test_pad(a3_cpu, draft):
    from dsv41_kernels.moe.local_fp4 import pad_local_ids

    t = a3_cpu
    rows, k = (5, 3) if draft else (6, 6)
    for live in range(k, rows * k, k):
        for zero in (True, False):
            ids = t.arange(rows * k) + 8
            if zero:
                ids[0] = 0
            want = ids.tolist()
            block = min(set(range(1, 33)) - {v // 8 for v in want[:live]})
            for i in range(rows * k - live):
                use_zero = not draft and not zero and (live == 30 or not i)
                offset = i % 8 if draft else i % 4 + i // 6 % 2 * 4
                want[live + i] = 0 if use_zero else 8 * block + offset
            pad_local_ids[(1,)](ids, live, draft, rows * k)
            assert ids.tolist() == want


def test_plan_combine(a3_cpu):
    from dsv41_kernels._internal.vector import launch

    t = a3_cpu
    ids = t.tensor(([4] * 5 + [1] * 7 + [2, 3, 6, 8, 9, 10] * 4) * 2)
    prob = t.rand(72)
    prob[:4] = 0.25
    inv = t.randperm(72, dtype=t.int32)
    counts, ordered, plan = t.empty_like(inv), t.empty_like(prob), t.empty_like(inv)
    launch("moe_plan", ids, prob, inv, counts, ordered, plan, 2)
    assert t.equal(ordered[inv], prob)
    expected = []
    for base in (0, 36):
        experts = ids[base : base + 36].tolist()
        unique = sorted(set(experts))

        def key(i, experts=experts, base=base):
            return experts[i], -(int(prob[base + i].view(t.int32)) >> 15), i

        for start in range(0, 36, 6):
            for i in sorted(range(start, start + 6), key=key):
                group = sorted([j for j, e in enumerate(experts) if e == experts[i]], key=key)
                rank = group.index(i)
                ns = 4 if len(group) < 5 or (len(group) == 5 and not rank) else 3 if len(group) == 5 or rank < 4 else 2
                row = int(inv[base + i])
                assert counts[row] == ns
                expected.append(row * 16 + unique.index(experts[i]) % 4 * 4 + ns - 2)
    assert plan.tolist() == expected
    down = t.randn(72, 4, 5120)
    result = t.empty(12, 5120, dtype=t.bfloat16)
    launch("moe_combine", down, plan, result, 12)
    for token, codes in enumerate(plan.reshape(-1, 6).tolist()):
        lanes = t.zeros(4, 5120)
        for code in codes:
            a, b, c, d = down[code // 16]
            lanes[code // 4 % 4] += [a + b, a + b + c, (a + b) + (c + d)][code % 4]
        a, b, c, d = lanes.bfloat16().float()
        assert t.equal(result[token], (a + b + c + d).bfloat16())


def test_combine_grid_stride(a3_cpu):
    from dsv41_kernels._internal.vector import launch

    t = a3_cpu
    # Reuse six input rows so the CPU test crosses the resident grid boundary
    # without allocating a full prefill buffer.
    down = t.randn(6, 4, 5120)
    codes = t.tensor([0, 21, 42, 62, 66, 88], dtype=t.int32)
    result = t.empty(30, 5120, dtype=t.bfloat16)
    launch("moe_combine", down, codes.repeat(30), result, 30)
    assert t.equal(result, result[:1].expand_as(result))
    assert result[0].count_nonzero()


def test_mx_extremes(a3_cpu):
    from dsv41_kernels.engram import lookup_pair

    t = a3_cpu
    codes = t.arange(256, dtype=t.uint8).reshape(1, 256).view(t.float8_e4m3fn)
    scales = t.tensor([[0, 1, 126, 127, 128, 129, 254, 255]], dtype=t.uint8)
    hashes = t.zeros(6, 2, 24, dtype=t.int32)
    out = lookup_pair(hashes, codes, scales, codes, scales, start0=0, start1=1, head=0)
    factors = 2.0 ** (scales.float() - 127)
    factors[0, -1] = float("nan")
    expected = (codes.float() * factors.repeat_interleave(32, 1)).bfloat16()
    t.testing.assert_close(out[:6], expected.expand(6, 3, 256), atol=0, rtol=0, equal_nan=True)
    assert not out[6:].count_nonzero()


def test_silicon_guard(monkeypatch):
    import runpy
    import subprocess

    script = runpy.run_path(str(ROOT / "tests/npu/verify_a3_engram_moe.py"))

    def check(report):
        monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: report)
        script["idle"]()

    lines = [f"| {n} 950DT | OK | No running processes found in NPU {n} |" for n in range(8)]
    check("\n".join(lines))
    with pytest.raises(SystemExit):
        check("\n".join(lines[:-1]))
    with pytest.raises(SystemExit):
        check("\n".join([*lines, "| 0 0 | 433 | python |"]))
