# SPDX-License-Identifier: Apache-2.0
"""One complete expert with unit routing weights and two asynchronous launches."""

import argparse
import ctypes as C
import json
from pathlib import Path

import torch
import torch_npu as tn
from bench import FP8, check, measure_acl, projection, read_tensor


def pack(weight, scale, width):
    n, k = weight.shape[0], 2 * weight.shape[1]
    if scale.max().item() > 248:
        raise ValueError("UE8M0 +6 cannot represent this scale")
    w = weight.reshape(n // width, width, k // 32, 16).transpose(1, 2)
    s = (scale + 6).view(n, -1, 2).transpose(0, 1)
    return w.contiguous().npu(), s.contiguous().npu()


def layer(x, up, down, expected, mid):
    m = x.shape[0]
    # W13 tiles contain 64 gate columns followed by 64 up columns.
    uw, us = pack(*(a.reshape(2, 36, 64, -1).transpose(0, 1).reshape(4608, -1) for a in up), 128)
    dw, ds = pack(*down, 160)
    q, sx = tn.npu_dynamic_mx_quant(x, dst_type=FP8)
    mq, ms = tn.npu_dynamic_mx_quant(mid, dst_type=FP8)
    base = torch.zeros(32 * 65536, dtype=torch.uint8, device=x.device)
    off = 30 * 65536
    base[off : off + m * 5120].copy_(q.view(torch.uint8).flatten())
    sp = torch.zeros((80, 16, 2), dtype=torch.uint8)
    sp[:, :m] = sx.cpu().view(torch.uint8).transpose(0, 1)
    base[off + 40960 : off + 40960 + sp.numel()].copy_(sp.flatten().npu())
    probs = torch.ones(8, device=x.device)
    out = torch.full((64, m, 80), float("nan"), device=x.device)
    stream = C.c_void_p(torch.npu.current_stream().npu_stream)
    acl = C.CDLL("libascendcl.so")
    handles = []
    try:
        for stage, params, cores in (("gate", (base, uw, us, probs), 36), ("down", (base, dw, ds, out), 32)):
            data = Path(f"build/m{m}_{stage}.o").read_bytes()
            binary, function = C.c_void_p(), C.c_void_p()
            packet = (C.c_uint64 * 4)(*[z.data_ptr() for z in params])
            check(acl.aclrtBinaryLoadFromData(data, C.c_size_t(len(data)), None, C.byref(binary)))
            handles.append((binary, function, packet, cores, data))
            check(acl.aclrtBinaryGetFunction(binary, b"stream", C.byref(function)))

        def launch():
            for _, fn, args, blocks, _ in handles:
                check(acl.aclrtLaunchKernelWithHostArgs(fn, blocks, stream, None, args, C.c_size_t(32), None, 0))

        elapsed = measure_acl(launch, acl, stream)
        got = out.cpu().transpose(0, 1).reshape(m, -1).bfloat16()
        tmp = base[31 * 65536 :].cpu()
        quant = tmp[: m * 2304].reshape(m, -1)
        scales = tmp[18432 : 18432 + 36 * 32].reshape(36, 16, 2)[:, :m].transpose(0, 1)
        qerr = int((quant != mq.cpu().view(torch.uint8)).sum())
        serr = int((scales != ms.cpu().view(torch.uint8)).sum())
        err = int((expected.cpu() != got).sum())
        print(json.dumps(dict(m=m, layer_us=elapsed, qerr=qerr, serr=serr, errors=err)), flush=True)
        return qerr + serr + err
    finally:
        torch.npu.synchronize()
        for binary, *_ in handles:
            check(acl.aclrtBinaryUnLoad(binary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.npu.set_device(args.device)
    torch.manual_seed(66 + args.device)
    index = json.loads((args.root / "model.safetensors.index.json").read_text())["weight_map"]
    errors = 0
    for expert in (args.device, args.device + 8):

        def load(*names, expert=expert):
            return tuple(
                torch.cat(
                    [read_tensor(args.root, index, f"layers.0.ffn.experts.{expert}.{name}.{kind}") for name in names]
                )
                for kind in ("weight", "scale")
            )

        up, down = load("w1", "w3"), load("w2")
        for m in (6, 8):
            x = torch.randn(m, 5120, dtype=torch.bfloat16).npu()
            gate, value = projection(x, *up, False).float().chunk(2, dim=-1)
            mid = (torch.nn.functional.silu(gate.clamp_max(10)) * value.clamp(-10, 10)).bfloat16()
            ref = projection(mid, *down, True)
            errors += layer(x, up, down, ref, mid)
    if errors:
        raise RuntimeError(f"{errors} mismatched values")


if __name__ == "__main__":
    main()
