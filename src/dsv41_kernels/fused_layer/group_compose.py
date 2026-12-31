# SPDX-License-Identifier: Apache-2.0
"""Track F multi-layer TP8 decode with a GM pointer descriptor table."""

from dataclasses import dataclass
from functools import cache

from .._internal.ascendc import program
from .._internal.core_grid import TRACK_F_GRID, CoreGrid, stream_grid
from .spec import BackEndKind, FrontEndKind, FusedLayerSpec

# Per-layer GM int64 descriptor table columns (34 pointers per layer = 272 B/layer).
DESC_WQKV = 0
DESC_WQKV_SF = 1
DESC_Q_GAMMA = 2
DESC_KV_GAMMA = 3
DESC_WQB = 4
DESC_WQB_SF = 5
DESC_ORI = 6
DESC_SINKS = 7
DESC_WA = 8
DESC_SA = 9
DESC_WB = 10
DESC_SB = 11
DESC_FN = 12
DESC_SC = 13
DESC_BS = 14
DESC_GAMMA = 15
DESC_N1_GW = 16
DESC_N1_TEXT = 17
DESC_N1_VISUAL = 18
DESC_N1_A = 19
DESC_N1_SA = 20
DESC_W13 = 21
DESC_S13 = 22
DESC_W2 = 23
DESC_S2 = 24
DESC_Z = 25
DESC_SZ = 26
DESC_FN2 = 27
DESC_SC2 = 28
DESC_BS2 = 29
DESC_GAMMA2 = 30
DESC_ORI_STRIDE = 31
DESC_ORI_TABLE = 32
DESC_P_SLOTS = 33
DESC_COLS = 34
DESC_STAGE1_KIND = 34  # 0: normal R21, 1: C1 source consumer, 2: skip head
DESC_IQ_NZ = 35
DESC_IQ_SF = 36
DESC_IW_NZ = 37
CONSUMER_DESC_COLS = 38


@dataclass(frozen=True, slots=True)
class FusedGroupSpec:
    """Compile-time specialization for a multi-layer fused decode group."""

    layer_spec: FusedLayerSpec
    head_mla_only: bool = True
    qkv_preload_chunks: int = 5
    tail_boundary_moe: bool = False
    inline_c1_consumer: bool = False
    consumer_pages: int = 0
    consumer_pitch: int = 0
    consumer_capacity: int = 0
    consumer_dtype: object = None
    w4a8: bool = False

    def __post_init__(self) -> None:
        s = self.layer_spec
        if self.qkv_preload_chunks not in (4, 5):
            raise ValueError(f"Unsupported qkv_preload_chunks={self.qkv_preload_chunks}")
        valid_target = s.num_tokens == 6 and not s.swa_only and s.projection_stride == 6 and s.w4b_gsf_stride == 6
        valid_draft = (
            s.num_tokens in (5, 7)
            and s.swa_only
            and not self.head_mla_only
            and s.projection_stride in (5, 32)
            and s.w4b_gsf_stride == s.projection_stride
        )
        if (
            not (valid_target or valid_draft)
            or (self.w4a8 and not (valid_draft and self.tail_boundary_moe))
            or s.front_end is not FrontEndKind.R21_MLA
            or s.back_end is not BackEndKind.W4A_N1_FULL
            or s.w4b_mhc_mode != 2
        ):
            raise ValueError(f"Unsupported FusedGroupSpec base layer_spec: {s}")
        if self.inline_c1_consumer:
            import torch

            if not valid_target or not self.head_mla_only:
                raise ValueError("inline_c1_consumer requires six-row target Track F with head_mla_only=True")
            if min(self.consumer_pages, self.consumer_pitch, self.consumer_capacity) <= 0:
                raise ValueError("inline_c1_consumer requires positive consumer cache layout")
            if self.consumer_dtype not in (torch.int32, torch.int64):
                raise ValueError("inline_c1_consumer requires INT32 or INT64 positions")


@cache
def track_f_variants(*, w4a8: bool = False) -> dict[FusedGroupSpec, str]:
    target = FusedLayerSpec(6, FrontEndKind.R21_MLA, BackEndKind.W4A_N1_FULL, swa_only=False)
    draft = FusedLayerSpec(
        5,
        FrontEndKind.R21_MLA,
        BackEndKind.W4A_N1_FULL,
        swa_only=True,
        quant_mode=0,
        projection_stride=32,
        w4b_gsf_stride=32,
    )
    draft7 = FusedLayerSpec(
        7,
        FrontEndKind.R21_MLA,
        BackEndKind.W4A_N1_FULL,
        swa_only=True,
        quant_mode=0,
        projection_stride=32,
        w4b_gsf_stride=32,
    )
    if w4a8:
        return {
            FusedGroupSpec(draft, head_mla_only=False, tail_boundary_moe=True, w4a8=True): "track_f_draft_w4a8",
            FusedGroupSpec(draft7, head_mla_only=False, tail_boundary_moe=True, w4a8=True): "track_f_draft7_w4a8",
        }
    import torch

    return {
        FusedGroupSpec(target): "track_f_head",
        FusedGroupSpec(target, tail_boundary_moe=True): "track_f_tail",
        FusedGroupSpec(draft, head_mla_only=False, tail_boundary_moe=True): "track_f_draft",
        FusedGroupSpec(draft7, head_mla_only=False, tail_boundary_moe=True): "track_f_draft7",
        FusedGroupSpec(
            target,
            tail_boundary_moe=True,
            inline_c1_consumer=True,
            consumer_pages=1,
            consumer_pitch=69632,
            consumer_capacity=1,
            consumer_dtype=torch.int64,
        ): "track_f_m1_20l",
    }


def compile_fused_decode_group(group_spec: FusedGroupSpec, grid: CoreGrid | None = None):
    """Dispatch only exact, fully matched specializations to the standalone library."""
    import torch

    active_grid = stream_grid(torch.npu.current_stream(), grid)
    if (group_spec.inline_c1_consumer or group_spec.w4a8) and active_grid != TRACK_F_GRID:
        raise RuntimeError("Inline C1 and W4A8 draft require the 32/64 Track F grid")
    name = track_f_variants(w4a8=group_spec.w4a8).get(group_spec)
    if name is None:
        raise RuntimeError(f"Unsupported AscendC Track F specialization {group_spec}")
    return program(name, active_grid)
