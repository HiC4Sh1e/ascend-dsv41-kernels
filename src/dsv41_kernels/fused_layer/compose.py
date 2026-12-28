# SPDX-License-Identifier: Apache-2.0
"""Single-launch native composition of TP8 decode stages."""

from dataclasses import fields
from functools import cache
from typing import TYPE_CHECKING

from .spec import (
    BackEndKind,
    ConsumerShortFrontBundle,
    FrontEndKind,
    FusedAttentionBundle,
    FusedLayerResult,
    FusedLayerSpec,
    FusedMHCBundle,
    FusedMoEBundle,
    MHCInputs,
    R21FrontBundle,
)

if TYPE_CHECKING:
    from ..comm import UbMemWindowContext


def _tensor_fields(bundle) -> tuple:
    return tuple(getattr(bundle, field.name) for field in fields(bundle))


_LAYER_TAGS = {
    (FrontEndKind.R21_MLA, True, 6, -1): "layer_l0_swa_bnd",
    (FrontEndKind.R21_MLA, True, 32, -1): "layer_l0_swa_bnd_s32",
    (FrontEndKind.R21_MLA, True, 6, 2): "layer_l1_swa_s6",
    (FrontEndKind.R21_MLA, True, 32, 2): "layer_l1_swa_s32",
    (FrontEndKind.R21_MLA, False, 6, -1): "layer_r21_mla_bnd_s6",
    (FrontEndKind.R21_MLA, False, 32, -1): "layer_r21_mla_bnd_s32",
    (FrontEndKind.R21_MLA, False, 6, 2): "layer_r21_mla_cont_s6",
    (FrontEndKind.R21_MLA, False, 32, 2): "layer_r21_mla_cont_s32",
    (FrontEndKind.MLA_ONLY, False, 6, 2): "layer_mla_only_cont",
    (FrontEndKind.MLA_ONLY, False, 6, -1): "layer_mla_only_bnd",
    (FrontEndKind.SOURCE_CONSUMER_SHORT, False, 6, 2): "layer_c1_short",
}


@cache
def compile_fused_decode_layer(spec: FusedLayerSpec):
    """Resolve a fixed six-row decoder ABI before launch."""
    import torch

    from .._internal import ascendc
    from ..moe.config import FP4MoEConfig

    # MLA-only receives a materialized query and no projection scales.
    stride = 6 if spec.front_end is FrontEndKind.MLA_ONLY else spec.projection_stride
    tag = _LAYER_TAGS.get((spec.front_end, spec.swa_only, stride, spec.w4b_mhc_mode))
    if (
        tag is None
        or spec.num_tokens != 6
        or spec.back_end is not BackEndKind.W4A_N1_FULL
        or spec.quant_mode != 1
        or spec.w4b_gsf_stride != 6
        or spec.n1_sh_early
        or spec.fp4_moe != FP4MoEConfig()
        or spec.poll_pause_cycles != 8
        or (spec.front_end is FrontEndKind.SOURCE_CONSUMER_SHORT and spec.consumer_dtype != torch.int64)
    ):
        raise RuntimeError(f"Unsupported AscendC decoder specialization {spec}")
    return ascendc.program(tag)


def _mhc_weights(inputs: MHCInputs) -> tuple:
    return inputs.projection, inputs.scale, inputs.base, inputs.gamma


def fused_decode_layer(
    spec: FusedLayerSpec,
    ubmem_ctx: "UbMemWindowContext",
    attn_bundle: FusedAttentionBundle,
    mhc_bundle: FusedMHCBundle,
    moe_bundle: FusedMoEBundle | None = None,
    front_bundle: R21FrontBundle | ConsumerShortFrontBundle | None = None,
) -> FusedLayerResult:
    """Launch with preallocated device buffers and return views of written outputs.

    The caller owns all tensor lifetimes for ACLGraph replay. Short C1 replay
    must recheck the scheduler's CPU visibility bound on every dispatch.
    """
    from ..comm import wait_for_ubmem_producer

    if ubmem_ctx.world_size != 8:
        raise ValueError("Fused decode requires eight UbMem peers")
    if (spec.front_end is FrontEndKind.NONE) != (attn_bundle.mla is None):
        raise ValueError("MLA buffers must match the selected front-end stage")
    m = mhc_bundle.inputs
    y = mhc_bundle.outputs
    args = (
        *_tensor_fields(attn_bundle.w4a),
        ubmem_ctx.window,
        ubmem_ctx.rank,
        m.residual,
        m.pre,
        m.post,
        m.comb,
        *_mhc_weights(m),
        mhc_bundle.scratch,
        *_tensor_fields(y),
        m.norm_eps,
        m.hc_eps,
    )
    if (spec.back_end is BackEndKind.W4A_ONLY) != (moe_bundle is None):
        raise ValueError("MoE bindings must match the selected back-end stage")
    if moe_bundle is not None:
        args += _tensor_fields(moe_bundle.head)
    else:
        args += (0.0,)
    expert_output = None
    next_mhc = None
    if spec.back_end is BackEndKind.W4A_N1_FULL:
        if (
            moe_bundle is None
            or moe_bundle.body is None
            or moe_bundle.next_inputs is None
            or moe_bundle.next_outputs is None
        ):
            raise ValueError("N1-Full requires the body and following mHC tensor slots")
        next_m = moe_bundle.next_inputs
        next_y = moe_bundle.next_outputs
        args += (
            *_tensor_fields(moe_bundle.body),
            *_mhc_weights(next_m),
            *_tensor_fields(next_y),
            next_m.norm_eps,
            next_m.hc_eps,
        )
        if spec.w4b_mhc_mode >= 0:
            next_mhc = next_y
        else:
            expert_output = moe_bundle.body.out
    else:
        args += (0.0, 0.0)

    if spec.front_end is FrontEndKind.R21_MLA:
        if not isinstance(front_bundle, R21FrontBundle):
            raise ValueError("R21 projection requires its tensor bindings")
    elif spec.front_end is FrontEndKind.SOURCE_CONSUMER_SHORT:
        if not isinstance(front_bundle, ConsumerShortFrontBundle):
            raise ValueError("Short C1 requires projection and scheduler proof")
    elif front_bundle is not None:
        raise ValueError("This specialization does not consume a projection bundle")

    mla_args = attn_bundle.mla
    if mla_args is not None:
        is_short = isinstance(front_bundle, ConsumerShortFrontBundle)
        if mla_args.cmp_kv is not None and spec.swa_only:
            raise ValueError("SWA specialization cannot receive compressed KV")
        if spec.swa_only and any(
            x is not None for x in (mla_args.cmp_indices, mla_args.cmp_table, mla_args.cmp_lengths)
        ):
            raise ValueError("SWA specialization cannot receive compressed metadata")
        if not spec.swa_only and (mla_args.cmp_kv is None or mla_args.cmp_table is None):
            raise ValueError("Full MLA requires compressed KV and its block table")
        if not is_short and (
            mla_args.query is None
            or (not spec.swa_only and (mla_args.cmp_indices is None or mla_args.cmp_lengths is None))
        ):
            raise ValueError("The selected MLA stage requires materialized Q and compressed indices")
        args += tuple(
            getattr(mla_args, field.name)
            for field in fields(mla_args)
            if getattr(mla_args, field.name) is not None
            and not (is_short and field.name in ("query", "cmp_indices", "cmp_lengths"))
        )
    else:
        args += (0.0, 0)
    if isinstance(front_bundle, R21FrontBundle):
        args += _tensor_fields(front_bundle)
    elif isinstance(front_bundle, ConsumerShortFrontBundle):
        args += (
            *_tensor_fields(front_bundle.projection),
            front_bundle.positions,
            front_bundle.cu,
            front_bundle.used,
            front_bundle.indices,
            front_bundle.lengths,
        )
    else:
        args += (0, 0.0, 0.0)

    import torch

    from .._internal.core_grid import TRACK_F_GRID, stream_grid

    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    wait_for_ubmem_producer()
    compile_fused_decode_layer(spec)(*args)
    return FusedLayerResult(attn_bundle.w4a.attention, y, expert_output, next_mhc)
