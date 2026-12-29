# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 BF16 vocabulary shard. Optionally publish directly to the TP8 window."""

import torch

from .._internal.checks import check_device, check_tensor
from ..comm import UbMemWindowContext


def pack_lmhead(weight: torch.Tensor) -> torch.Tensor:
    """Pack a contiguous BF16 [16160,5120] ND shard once, before capture."""
    check_tensor(weight, (16160, 5120), torch.bfloat16)
    if weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("Prepare LMHead weight before capture")
    # 128 tiles of 128 columns, the last two contain 32 and 0 real columns.
    # [N-tile, K-chunk, K1, N-rows, K0] puts each 64 KiB NZ transfer in one span.
    tmp = weight.new_zeros((16384, 5120))
    tmp[:16160].copy_(weight)
    return tmp.view(128, 128, 20, 16, 16).permute(0, 2, 3, 1, 4).contiguous().view(-1)


def pack_draft_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Make an independent MXFP8 NZ draft projection and E8M0 scale tensor."""
    import torch_npu

    check_device(weight)
    check_tensor(weight, (16160, 5120), torch.bfloat16)
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Pack MXFP8 draft weights before capture")
    quant, scales = torch_npu.npu_dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn, scale_alg=1)
    nz = torch_npu.npu_format_cast(quant.T.contiguous(), 29, customize_dtype=torch.float8_e4m3fn)
    return nz, scales.transpose(0, 1).contiguous()


def run_tp8_lmhead(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    ubmem_ctx: UbMemWindowContext | None = None,
    scales: torch.Tensor | None = None,
    greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project contiguous BF16 [M,5120] using prepacked per-rank weights.

    A context publishes BF16 shards directly and returns 129280 columns.
    With no context, return 16160 local columns and optionally [1,M*16] FP32
    greedy statistics. Draft MXFP8 uses the two tensors from pack_draft_mxfp8.
    """
    check_device(x, weight, scales)
    if x.ndim != 2 or x.shape[0] not in (5, 6, 7, 8):
        raise ValueError("LMHead accepts five or seven draft rows or six or eight target rows")
    rows = x.shape[0]
    check_tensor(x, (rows, 5120), torch.bfloat16)
    if greedy and (ubmem_ctx is not None or rows not in (6, 8) or scales is not None):
        raise ValueError("Greedy fusion requires six or eight local BF16 rows")
    if scales is not None:
        import torch_npu

        if ubmem_ctx is not None:
            raise ValueError("MXFP8 returns a local draft shard")
        check_tensor(weight, (5120, 16160), torch.float8_e4m3fn, contiguous=False)
        check_tensor(scales, (80, 16160, 2))
        q, sf = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=1)
        return torch_npu.npu_quant_matmul(
            q,
            weight,
            scales,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=sf,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.bfloat16,
            group_sizes=[1, 1, 32],
        ), None
    raise RuntimeError("Standalone BF16 LMHead has no AscendC AOT entry")
