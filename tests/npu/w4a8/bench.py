# SPDX-License-Identifier: Apache-2.0
"""Full-expert W7 microbenchmark. No TP sharding, routing or collective."""

import ctypes as C
import json
import statistics
from pathlib import Path

import torch
import torch_npu as tn

FP8 = torch.float8_e4m3fn
FP4 = tn.float4_e2m1fn_x2


def read_tensor(root, index, key):
    # Preserve raw UE8M0 bits even on PyTorch versions without an E8M0 dtype.
    with (root / index[key]).open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        item = header[key]
        assert item["dtype"] in ("I8", "F8_E8M0")
        lo, hi = item["data_offsets"]
        f.seek(lo, 1)
        return torch.frombuffer(bytearray(f.read(hi - lo)), dtype=torch.uint8).view(item["shape"])


def measure_acl(fn, acl, stream):
    # Torch events may be enqueued by a different host thread after a direct
    # ACL launch. Submit both timestamps and kernels through the same API.
    torch.npu.synchronize()
    for _ in range(10):
        fn()
    times = []
    for _ in range(9):
        a, b = C.c_void_p(), C.c_void_p()
        check(acl.aclrtCreateEvent(C.byref(a)))
        check(acl.aclrtCreateEvent(C.byref(b)))
        try:
            check(acl.aclrtRecordEvent(a, stream))
            for _ in range(50):
                fn()
            check(acl.aclrtRecordEvent(b, stream))
            check(acl.aclrtSynchronizeEvent(b))
            ms = C.c_float()
            check(acl.aclrtEventElapsedTime(C.byref(ms), a, b))
            times.append(ms.value * 1000 / 50)
        finally:
            check(acl.aclrtDestroyEvent(a))
            check(acl.aclrtDestroyEvent(b))
    return statistics.median(times)


def measure(fn):
    for _ in range(10):
        fn()
    times = []
    for _ in range(9):
        a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(50):
            fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000 / 50)
    return statistics.median(times)


def check(rc):
    if rc:
        raise RuntimeError(f"ACL status {rc}")


def projection(x, weight, scale, down):
    m, k = x.shape
    n = 5120 if down else 4608
    assert weight.shape == (n, k // 2) and scale.shape == (n, k // 32)
    if scale.max().item() > 248:
        raise ValueError("UE8M0 +6 would overflow or become NaN")
    q, sx = tn.npu_dynamic_mx_quant(x, dst_type=FP8)
    sw = scale.view(n, k // 64, 2)
    b4 = tn.npu_format_cast(weight.view(torch.int8).npu(), 29, customize_dtype=FP8, input_dtype=FP4).T
    s4 = sw.npu().transpose(0, 1)

    def reference():
        return tn.npu_quant_matmul(
            q,
            b4,
            s4,
            scale_dtype=tn.float8_e8m0fnu,
            pertoken_scale=sx,
            pertoken_scale_dtype=tn.float8_e8m0fnu,
            output_dtype=torch.bfloat16,
            group_sizes=[0, 0, 32],
            x2_dtype=FP4,
        )

    cols = 80 if down else 128
    width = 160 if down else 128
    base = torch.zeros(32 * 65536, dtype=torch.uint8, device=q.device)
    offset = (30 + down) * 65536
    base[offset : offset + m * k].copy_(q.view(torch.uint8).flatten())
    sp = torch.zeros((k // 64, 16, 2), dtype=torch.uint8)
    sp[:, :m] = sx.cpu().view(torch.uint8).transpose(0, 1)
    offset += 8 * k
    base[offset : offset + sp.numel()].copy_(sp.flatten().npu())
    raw = weight.reshape(n // width, width, k // 32, 16).transpose(1, 2).contiguous().npu()
    ss = (sw + 6).transpose(0, 1).contiguous().npu()
    out = torch.full((n // cols, m, cols), float("nan"), device=q.device)
    packet = (C.c_uint64 * 4)(*[z.data_ptr() for z in (base, raw, ss, out)])
    stream = C.c_void_p(torch.npu.current_stream().npu_stream)
    acl = C.CDLL("libascendcl.so")
    binary, function = C.c_void_p(), C.c_void_p()
    data = Path(f"build/m{m}_{'down' if down else 'up'}.o").read_bytes()
    check(acl.aclrtBinaryLoadFromData(data, C.c_size_t(len(data)), None, C.byref(binary)))
    try:
        check(acl.aclrtBinaryGetFunction(binary, b"stream", C.byref(function)))

        def launch():
            check(
                acl.aclrtLaunchKernelWithHostArgs(
                    function,
                    32 if down else 36,
                    stream,
                    None,
                    packet,
                    C.c_size_t(32),
                    None,
                    0,
                )
            )

        ref = reference()
        torch.npu.synchronize()
        launch()
        got = out.cpu().transpose(0, 1).reshape(m, n).bfloat16()
        torch.testing.assert_close(got, ref.cpu(), rtol=0, atol=0)
        native_us, cann_us = measure_acl(launch, acl, stream), measure(reference)
        got = out.cpu().transpose(0, 1).reshape(m, n).bfloat16()
        torch.testing.assert_close(got, ref.cpu(), rtol=0, atol=0)
        print(json.dumps(dict(m=m, n=n, native_us=native_us, cann_us=cann_us, errors=0)), flush=True)
        return got.npu()
    finally:
        torch.npu.synchronize()
        check(acl.aclrtBinaryUnLoad(binary))
