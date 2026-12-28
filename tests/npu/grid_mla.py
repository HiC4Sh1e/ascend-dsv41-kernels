"""Verify the packed six-row N8 plan and five-plan AOT replay across stream quotas.

python tests/npu/grid_mla.py --plans-only   # CPU
python tests/npu/grid_mla.py --cores 32 28                     # NPU
"""

import argparse
import statistics
import time

import torch

from dsv41_kernels.attention.decode_plan import _decode_plan_kernel, build_decode_plan, build_five_decode_plans


def check_plans():
    count = 0
    for ratio in (0, 1, 2):
        for start in (0, 123, 251, 379, 382, 384, 508, 765, 768, 1020, 4090):
            for live in range(7):
                pos = torch.arange(start, start + 6)
                lengths = torch.where(torch.arange(6) < live, 128, 0).int()
                lens = torch.tensor([start + live], dtype=torch.int32)
                cu = torch.tensor([0, live], dtype=torch.int32)
                old, new = (torch.empty(1024, dtype=torch.int32) for _ in range(2))
                for plan, packed in ((old, False), (new, True)):
                    _decode_plan_kernel[(4,)](plan, pos, lengths, lens, cu, RATIO=ratio, PACKED=packed)
                assert torch.equal(old[324:], new[324:]) and not new[28 * 9 : 324].any()
                src = [row for row in old[:324].view(-1, 9).tolist() if row[0]]
                dst = []
                for row in new[:324].view(-1, 9).tolist():
                    if not row[0]:
                        continue
                    if row[3] == 4 and (row[6] == 1 or row[5] == row[2] + 2):
                        # Expand the shared FA interval back to individual FD slots.
                        dst.append([1, 0, row[2], 4, 0, row[2] + 1, 0, row[7], 0])
                        row[2] += 1
                        row[3] = 0
                        row[7] += 1
                    dst.append(row)
                assert src == dst, (ratio, start, live, src, dst)
                count += 1
    print("MLA CPU plans", count, "exact logical coverage and FD order")


def run(cores):
    from torch_npu import npu

    npu.set_device(0)
    torch.manual_seed(720)
    stream = npu.Stream()
    device = "npu:0"

    ori_len = torch.full((6, 1), 128, dtype=torch.int32, device=device)
    cu = torch.tensor([0, 6], dtype=torch.int32, device=device)
    plans = [torch.empty(1024, dtype=torch.int32, device=device) for _ in range(3)]
    control = torch.empty_like(plans[0])
    lookup = (
        torch.zeros(7 * 32769, dtype=torch.int32, device=device),
        torch.arange(1024, dtype=torch.int32, device=device),
    )
    for ratio, start in ((0, 4090), (1, 382), (1, 4090), (2, 766), (2, 4090)):
        pos = torch.arange(start, start + 6, device=device)
        lens = torch.tensor([start + 6], dtype=torch.int32, device=device)
        pair = {
            1: (torch.empty_like(control), lookup, cu, lens, None, None),
            2: (torch.empty_like(control), lookup, cu, lens // 2, lens % 2, None),
        }

        def launch(pos=pos, lens=lens, pair=pair):
            build_five_decode_plans(plans, pos, ori_len, lens, cu, pair)

        npu.synchronize()
        for n in cores:
            if n > npu.get_device_properties(0).cube_core_num:
                raise ValueError("Requested quota exceeds device")
            npu.set_stream_limit(stream, n, 2 * n)
            try:
                with npu.stream(stream):
                    build_decode_plan(control, pos, ori_len, lens, cu, ratio)
                    launch()
                    stream.synchronize()
                    assert torch.equal(plans[ratio].cpu(), control.cpu())
                    graph = npu.NPUGraph()
                    with npu.graph(graph, stream=stream):
                        launch()
                    samples = []
                    for _ in range(5):
                        plans[ratio].zero_()
                        stream.synchronize()
                        before = time.perf_counter()
                        for _ in range(100):
                            graph.replay()
                        stream.synchronize()
                        samples.append((time.perf_counter() - before) * 1e4)
                        assert torch.equal(plans[ratio].cpu(), control.cpu()), (ratio, start, n, "replay")
                    graph.reset()
                    print(
                        "MLA plans",
                        ratio,
                        start,
                        n,
                        "bit-exact replay_us",
                        round(statistics.median(samples), 2),
                        flush=True,
                    )
            finally:
                npu.reset_stream_limit(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans-only", action="store_true")
    parser.add_argument("--cores", type=int, nargs="+", default=[32, 28])
    args = parser.parse_args()
    if args.plans_only:
        check_plans()
    else:
        run(args.cores)
