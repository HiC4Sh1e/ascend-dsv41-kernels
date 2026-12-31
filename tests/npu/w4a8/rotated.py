# SPDX-License-Identifier: Apache-2.0
"""Native 5-tile storage, both 4- and 5-tile arithmetic, one expert."""

import ctypes as C
import json
import sys
from pathlib import Path

import torch
import torch_npu as tn
from bench import FP4, FP8, check, measure_acl, read_tensor


def pack(w, scale, width):
    a = w.reshape(-1, width, w.size(-1) // 32, 32).transpose(1, 2)
    b = scale.reshape(-1, width // 16, 16, scale.size(-1) // 2, 2).transpose(2, 3)
    return a.contiguous().npu(), b.contiguous().npu()


def project(x, weight, scale):
    q, sx = tn.npu_dynamic_mx_quant(x, dst_type=FP8)
    w = tn.npu_format_cast(weight.contiguous().view(torch.int8).npu(), 29, customize_dtype=FP8, input_dtype=FP4).T
    sw = scale.contiguous().view(weight.size(0), -1, 2).npu().transpose(0, 1)
    return tn.npu_quant_matmul(
        q,
        w,
        sw,
        scale_dtype=tn.float8_e8m0fnu,
        pertoken_scale=sx,
        pertoken_scale_dtype=tn.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[0, 0, 32],
        x2_dtype=FP4,
    )


def run(x, up, down, rank):
    n = [5, 4, 4, 5][rank % 4]
    start = int(rank % 2 and n == 4)
    live = slice(start, start + n)
    uw, us = pack(*up, 128)
    dw, ds = pack(*down, 160)
    gu = project(x, *(a.reshape(5, 128, -1)[live].flatten(0, 1) for a in up))
    g, u = gu.float().view(6, n, 128).chunk(2, -1)
    prob = torch.tensor([1.0, 0.75, 0.25, 0.0, 0.125, 0.5, 0.0, 0.0], device=x.device)
    mid = (torch.nn.functional.silu(g.clamp_max(10)) * u.clamp(-10, 10) * prob[:6, None, None]).flatten(1).bfloat16()
    ref = project(mid, *(a.reshape(5120, 5, -1)[:, live].flatten(1) for a in down))
    mq, ms = tn.npu_dynamic_mx_quant(mid, dst_type=FP8)
    q, sx = tn.npu_dynamic_mx_quant(x, dst_type=FP8)
    base = torch.zeros(32 * 65536, dtype=torch.uint8, device=x.device)
    off = 30 * 65536
    base[off : off + 6 * 5120].copy_(q.view(torch.uint8).flatten())
    sp = torch.zeros((80, 16, 2), dtype=torch.uint8)
    sp[:, :6] = sx.cpu().view(torch.uint8).transpose(0, 1)
    base[off + 32768 : off + 32768 + sp.numel()].copy_(sp.flatten().npu())
    out = torch.full((64, 6, 80), float("nan"), device=x.device)
    stream = C.c_void_p(torch.npu.current_stream().npu_stream)
    acl = C.CDLL("libascendcl.so")
    data = Path("build/rotated.o").read_bytes()
    binary, fn = C.c_void_p(), C.c_void_p()
    packet = (C.c_uint64 * 8)(*[z.data_ptr() for z in (base, uw, us, dw, ds, prob, out)], rank)
    check(acl.aclrtBinaryLoadFromData(data, C.c_size_t(len(data)), None, C.byref(binary)))
    try:
        check(acl.aclrtBinaryGetFunction(binary, b"rotated", C.byref(fn)))

        def launch():
            check(acl.aclrtLaunchKernelWithHostArgs(fn, 32, stream, None, packet, C.c_size_t(64), None, 0))

        elapsed = measure_acl(launch, acl, stream)
        got = out.cpu().transpose(0, 1).reshape(6, -1).bfloat16()
        tmp = base.cpu()
        quant = tmp[31 * 65536 : 31 * 65536 + 6 * n * 64].view(6, -1)
        scales = tmp[off + 40960 : off + 40960 + n * 32].reshape(n, 16, 2)[:, :6].transpose(0, 1)
        qe = (quant != mq.cpu().view(torch.uint8)).sum(1).tolist()
        se = (scales != ms.cpu().view(torch.uint8)).sum((1, 2)).tolist()
        err = (ref.cpu() != got).sum(1).tolist()
        print(json.dumps(dict(rank=rank, n=n, us=elapsed, q=qe, sf=se, err=err)), flush=True)
        return sum(qe + se + err)
    finally:
        check(acl.aclrtBinaryUnLoad(binary))


if __name__ == "__main__":
    root, device = Path(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(2)
    torch.npu.set_device(device)
    torch.manual_seed(66 + device)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    errors = 0
    first = (device // 2) * 9 + (device % 2) * 4
    for expert in (device, device + 8):

        def load(name, kind, expert=expert):
            return read_tensor(root, index, f"layers.0.ffn.experts.{expert}.{name}.{kind}")

        up = [
            torch.stack([load(name, kind).reshape(36, 64, -1)[first : first + 5] for name in ("w1", "w3")], 1).reshape(
                640, -1
            )
            for kind in ("weight", "scale")
        ]
        down = [
            load("w2", kind).reshape(5120, 36, -1)[:, first : first + 5].reshape(5120, -1)
            for kind in ("weight", "scale")
        ]
        x = torch.randn(6, 5120, dtype=torch.bfloat16).npu()
        for rank in (device, device ^ 2):
            errors += run(x, up, down, rank)
    if errors:
        raise RuntimeError(f"{errors} mismatches")
