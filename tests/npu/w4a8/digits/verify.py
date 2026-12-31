# SPDX-License-Identifier: Apache-2.0
"""Compare independent Resident routed layers with BF16 CANN quant matmuls."""

import argparse
import ctypes as C
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu as tn

HERE = Path(__file__).resolve().parent
# This diagnostic also spawns workers by filename outside a Python package.
sys.path.insert(0, str(HERE.parent))
from bench import FP8, check, measure_acl  # noqa: E402
from rotated import pack, project  # noqa: E402


def prepare(m, rank, count, layer):
    torch.manual_seed(1300 + layer * 100 + count)
    x = torch.randn(m, 5120, dtype=torch.bfloat16).npu()
    ids = torch.zeros((m, 8), dtype=torch.int32)
    ids[:, :6] = torch.arange(m * 6).view(m, 6) % count
    probs = torch.zeros((m, 8))
    probs[:, :6] = torch.rand(m, 6).softmax(1)
    probs[0, 0] = 0
    base = torch.zeros(46 * 65536, dtype=torch.uint8, device=x.device)
    q, sx = tn.npu_dynamic_mx_quant(x, dst_type=FP8)
    offset = (31 if m == 8 else 30) * 65536
    base[offset : offset + m * 5120].copy_(q.view(torch.uint8).flatten())
    sp = torch.zeros((80, 16, 2), dtype=torch.uint8)
    sp[:, :m] = sx.cpu().view(torch.uint8).transpose(0, 1)
    start = offset + (40960 if m == 8 else 32768)
    base[start : start + sp.numel()].copy_(sp.flatten().npu())
    # Three replicas feed the production per-AIV route compaction.
    for j in range(3):
        start = 44 * 65536 + j * 8192
        for pos, t in [(start, ids), (start + 256, probs)]:
            base[pos : pos + m * 32].copy_(t.view(torch.uint8).flatten().npu())

    ref = torch.zeros(m, 5120)
    packs = []
    for eid in range(count):
        up = (
            torch.randint(256, (640, 2560), dtype=torch.uint8),
            torch.randint(117, 121, (640, 160), dtype=torch.uint8),
        )
        down = (
            torch.randint(256, (5120, 160), dtype=torch.uint8),
            torch.randint(119, 123, (5120, 10), dtype=torch.uint8),
        )
        packs.append((*pack(*up, 128), *pack(*down, 160)))
        n = [5, 4, 4, 5][(rank ^ (2 * (eid & 1))) % 4]
        first = int(rank % 2 and n == 4)
        live = slice(first, first + n)
        gu = project(x, *(a.reshape(5, 128, -1)[live].flatten(0, 1) for a in up))
        gate, val = gu.float().view(m, n, 128).chunk(2, -1)
        p = (probs * (ids == eid)).sum(1).npu()[:, None, None]
        mid = (F.silu(gate.clamp_max(10)) * val.clamp(-10, 10) * p).flatten(1).bfloat16()
        ref += project(mid, *(a.reshape(5120, 5, -1)[:, live].flatten(1) for a in down)).float().cpu()
    out = torch.full((40, m, 128), float("nan"), device=x.device, dtype=torch.bfloat16)
    scratch = [torch.full((524288 if m == 8 else 262144,), 0xCD, dtype=torch.uint8, device=x.device) for _ in range(2)]
    params = (base, *(torch.cat(z, 0) for z in zip(*packs)), probs.npu(), ids.npu(), out, *scratch)
    return params, ref, out


def worker(device, layers, bench):
    torch.set_num_threads(2)
    torch.npu.set_device(device)
    stream = C.c_void_p(torch.npu.current_stream().npu_stream)
    acl = C.CDLL("libascendcl.so")
    for m in (6, 8):
        data = (HERE / "build" / f"routed_{m}.o").read_bytes()
        binary, fn = C.c_void_p(), C.c_void_p()
        check(acl.aclrtBinaryLoadFromData(data, C.c_size_t(len(data)), None, C.byref(binary)))
        try:
            check(acl.aclrtBinaryGetFunction(binary, b"routed", C.byref(fn)))
            for layer in range(layers):
                rank = layer % 8
                # Each physical device replays the same logical rank and seed.
                count = (6, 7, 8, 23, 6 * m)[(layer // 8 + 3) % 5]
                params, ref, out = prepare(m, rank, count, layer)
                packet = (C.c_uint64 * 11)(*[z.data_ptr() for z in params], rank)

                def launch(fn=fn, packet=packet):
                    check(
                        acl.aclrtLaunchKernelWithHostArgs(
                            fn, 32, stream, None, packet, C.c_size_t(C.sizeof(packet)), None, 0
                        )
                    )

                torch.npu.synchronize()
                launch()
                torch.npu.synchronize()
                got = out.cpu().transpose(0, 1).reshape(m, -1)
                elapsed = measure_acl(launch, acl, stream) if bench else None
                launch()
                torch.npu.synchronize()
                repeat = out.cpu().transpose(0, 1).reshape(m, -1)
                cosine = F.cosine_similarity(ref.double(), got.double()).min().item()
                sha = hashlib.sha256(got.view(torch.uint8).numpy().tobytes()).hexdigest()
                mismatch = int((repeat.view(torch.int16) != got.view(torch.int16)).sum())
                row = dict(
                    device=device,
                    m=m,
                    rank=rank,
                    u=count,
                    layer=layer,
                    us=elapsed,
                    cos_min=cosine,
                    max_abs=(got.float() - ref).abs().max().item(),
                    repeat_err=mismatch,
                    sha=sha,
                )
                print(json.dumps(row), flush=True)
                if not cosine >= 0.9999 or mismatch:
                    raise RuntimeError(row)
        finally:
            check(acl.aclrtBinaryUnLoad(binary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, choices=(1, 40), default=1)
    parser.add_argument("--bench", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device", type=int, default=0)
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if not args.all:
        worker(args.device, args.layers, args.bench)
        return
    cmd = [sys.executable, "-B", __file__, "--layers", str(args.layers)]
    if args.bench:
        cmd.append("--bench")
    jobs = []
    for device in range(8):
        with (HERE / "build" / f"rank{device}.log").open("w") as log:
            jobs.append(subprocess.Popen([*cmd, "--device", str(device)], stdout=log))
    codes = [job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(f"Worker failures {codes}")
    cases = {}
    for device in range(8):
        for line in (HERE / "build" / f"rank{device}.log").read_text().splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                cases.setdefault((row["m"], row["layer"]), []).append(row)
    if len(cases) != args.layers * 2:
        raise RuntimeError("Missing layer output")
    for key, rows in cases.items():
        if sorted(r["device"] for r in rows) != list(range(8)) or len({r["sha"] for r in rows}) != 1:
            raise RuntimeError(f"Device mismatch for {key}")
    for m in (6, 8):
        rows = [r for k, case in cases.items() if k[0] == m for r in case]
        print(
            json.dumps(
                dict(
                    m=m,
                    records=len(rows),
                    cos_min=min(r["cos_min"] for r in rows),
                    max_abs=max(r["max_abs"] for r in rows),
                    identical_devices=8,
                )
            )
        )


if __name__ == "__main__":
    main()
