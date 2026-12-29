# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused decoder-layer strategy, group launcher, and HC boot."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, cast

import torch

from dsv41_kernels import attention
from dsv41_kernels._internal.core_grid import TRACK_F_GRID, stream_grid
from dsv41_kernels._internal.owners import cache_for
from dsv41_kernels.fused_layer import (
    BackEndKind,
    FrontEndKind,
    FusedGroupSpec,
    FusedLayerSpec,
    MHCInputs,
    MLATensors,
    R21FrontBundle,
    bind_c1_consumer_context,
    bind_w4a_inputs,
    build_fused_group_descriptor,
    engram_gate_hc,
    initial_hc_pre_norm,
    is_valid_engram_post,
    launch_fused_decode_group,
    launch_fused_layer,
    prepare_fused_layer_launch,
    try_hc_boot,
    validate_engram_gate_inputs,
)
from dsv41_kernels.spec_decode import collapse_with_aux, post_collapse_hc, run_draft_embedding_hc5

from .attention import (
    _prepare_index_weights,
    prepare_decode_qkv_weights,
    publish_source_layer,
    try_prepare_qkv,
    try_project_consumer,
)
from .contracts import AttentionView, DecodeConsts, DecoderLayerView, DeferredTail, DraftModelView, TargetModelView, npu


@dataclass
class TargetEmbedBootSlot:
    use_table_flag: torch.Tensor
    dummy_embeds_ptr: int
    captured_input_ids_ptr: int | None = None
    active: bool = False


@dataclass(frozen=True)
class DeferredEngramPost:
    output: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


@dataclass(frozen=True, slots=True)
class FrameworkServices:
    metadata: Callable[[DecoderLayerView], tuple[Any, Any] | None]
    gather: Callable[[torch.Tensor], torch.Tensor]
    window: Callable[[torch.Tensor], Any]
    save_kv: Callable[[str, Any], None]
    wait_kv: Callable[[str], None]
    wait_metadata: Callable[[str, int], None]
    full_graph: Callable[[], bool]
    cpu_group: Callable[[], object]


@dataclass(frozen=True, slots=True)
class ModelOps:
    index_inputs: Callable[..., tuple]
    cast: Callable[..., tuple]
    bind_moe: Callable[[object, torch.Tensor, torch.Tensor | None], Any]
    run_moe: Callable[..., torch.Tensor]
    index: Callable[..., tuple]
    image_mask: Callable[[torch.Tensor, object], torch.Tensor | None]
    wait_lookup: Callable[..., None]


@dataclass(frozen=True, slots=True)
class LayerHooks:
    consts: DecodeConsts
    services: FrameworkServices
    ops: ModelOps


class Mixes(NamedTuple):
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


@dataclass(slots=True)
class LayerState:
    image_token_mask: torch.Tensor | None
    attention_inputs: tuple[torch.Tensor, Mixes] | None = None
    attention_qkv: tuple[torch.Tensor, torch.Tensor] | None = None
    fuse_next_engram_post: bool = False
    engram_post: DeferredEngramPost | None = None
    fuse_tail_post_collapse: bool = False
    tail_post_collapsed: bool = False
    tail_aux: Any = None
    defer_tail_lmhead: bool = False
    deferred_tail_lmhead: DeferredTail | None = None


_STANDALONE_MOE_LAYERS = frozenset({0, 13, 39})


def select_layer_front(role: Any) -> str | None:
    if role.is_kv_source:
        return "mla_only"
    if role.is_index_source:
        return "mla_only" if role.compress_ratio == 1 and role.uses_candidate_filter else None
    return "r21_mla"


def _mhc_weights(
    layer: DecoderLayerView, *, attn: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn:
        return layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.input_layernorm.weight
    return layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, layer.post_attention_layernorm.weight


def _cached_sinks_f32(attn: AttentionView) -> torch.Tensor:
    sinks = cache_for(attn).get("sinks")
    if sinks is None:
        sinks = attn.attn_sink.detach().float().contiguous()
        cache_for(attn)["sinks"] = sinks
    return sinks


def try_hc_boot_layer(
    hooks,
    model: TargetModelView | DraftModelView,
    first_layer: DecoderLayerView,
    input_ids: torch.Tensor | None,
    *,
    rows: int,
    hidden_states=None,
    inputs_embeds=None,
):
    """Fused initial embedding/residual -> HC-Pre -> RMSNorm -> QKV MXFP8 boot for Target (6) or Draft (5)."""

    image_base = (
        getattr(model.config, "image_sentinel_base_id", hooks.consts.image_base)
        if getattr(model.config, "vision_n_layers", 0)
        else None
    )
    if rows == hooks.consts.shape.draft_rows:
        if not cast(DraftModelView, model).tp8_draft_embedding or input_ids is None or input_ids.shape != (rows,):
            return None
        source, initial_mode, supplied, use_table = model.embed_tokens.weight, 2, None, None
    else:
        if hidden_states is None or hidden_states.shape != (rows, 5120) or first_layer.engram is not None:
            return None
        source, initial_mode, supplied, use_table = hidden_states, 1, None, None
        slot: TargetEmbedBootSlot | None = cache_for(model).get("embed")
        if (
            slot is not None
            and inputs_embeds is not None
            and inputs_embeds.data_ptr() == slot.dummy_embeds_ptr
            and cast(TargetModelView, model).tp8_target_embedding
        ):
            source, initial_mode, supplied, use_table = model.embed_tokens.weight, 3, inputs_embeds, slot.use_table_flag

    boot = try_hc_boot(
        source,
        input_ids,
        _mhc_weights(first_layer, attn=True),
        first_layer.norm_eps,
        first_layer.hc_eps,
        num_tokens=rows,
        emit_qkv=True,
        initial_mode=initial_mode,
        supplied=supplied,
        use_table=use_table,
        image_base=image_base or 0,
        image_count=hooks.consts.image_count if image_base is not None else 0,
    )
    if boot is None:
        if rows == hooks.consts.shape.draft_rows and input_ids is not None:
            return (
                run_draft_embedding_hc5(
                    input_ids,
                    model.embed_tokens.weight.detach(),
                    image_base=image_base,
                    image_count=hooks.consts.image_count,
                ),
                None,
                None,
            )
        return None
    if initial_mode == 3 and input_ids is not None and npu().is_current_stream_capturing():
        assert slot is not None
        slot.captured_input_ids_ptr = input_ids.data_ptr()
    res, pre_mix, mask, y, new_pre, new_post, new_comb, fp8, gemm_sf = boot
    return (
        (res, pre_mix, mask if image_base is not None else None),
        (y, Mixes(pre=new_pre, post=new_post, comb=new_comb)),
        (fp8, gemm_sf),
    )


def finish_tail_handoff(
    hooks, layer, output, y_res, y_post, y_comb, y_pre, state, *, draft: bool, aux_res=None, aux_out=None
):
    """Unified tail collapse or deferred MIX BF16 LMHead handoff."""
    if state.defer_tail_lmhead:
        if draft:
            state.deferred_tail_lmhead = DeferredTail(output, y_res, y_post, y_comb, y_pre, None)
            state.tail_post_collapsed = True
            return output, y_pre
        if aux_res is not None and len(aux_res) == 3:
            state.deferred_tail_lmhead = DeferredTail(output, y_res, y_post, y_comb, y_pre, tuple(aux_res))
            state.tail_aux = None
            state.tail_post_collapsed = True
            return output, y_pre

    vc = hooks.consts.vector_cores
    if not draft and aux_res is not None and len(aux_res) == 3:
        fused = collapse_with_aux(output, y_res, y_post, y_comb, y_pre, tuple(aux_res), vector_cores=vc)
        if fused is not None:
            if aux_out is not None:
                aux_out.extend(fused[1])
            state.tail_aux = None
            state.tail_post_collapsed = True
            return fused[0], y_pre
    if not draft and aux_res and aux_out is not None:
        aux_out.extend(t.mean(dim=1) for t in aux_res)
        state.tail_aux = None
    collapsed = post_collapse_hc(output, y_res, y_post, y_comb, y_pre, vector_cores=vc)
    if collapsed is not None:
        state.tail_post_collapsed = True
        return collapsed, y_pre
    return layer.hc_post(output, y_res, y_post, y_comb), y_pre


class FusedDecodeLayerStrategy:
    """Single-layer fused strategy for L0, L1, and fallbacks."""

    def __init__(self, hooks: LayerHooks, *, draft: bool) -> None:
        self.hooks = hooks
        self.draft = draft

    def prepare_input(self, layer: DecoderLayerView, residual: torch.Tensor, pre_mix: torch.Tensor):
        if self.hooks.services.metadata(layer) is None:
            return None

        out = initial_hc_pre_norm(residual, pre_mix, *_mhc_weights(layer, attn=True), layer.norm_eps, layer.hc_eps)
        return None if out is None else (out[0], Mixes(pre=out[3], post=out[1], comb=out[2]))

    def try_engram_boundary(self, layer: DecoderLayerView, hidden, pre_mix, lookup, mask, state):
        engram = layer.engram
        if (
            engram is None
            or not engram._tp8_wkv
            or state.attention_inputs is not None
            or self.hooks.services.metadata(layer) is None
        ):
            return None

        weights = (engram.q_weight, engram.k_weight, *_mhc_weights(layer, attn=True))
        if not validate_engram_gate_inputs(hidden, pre_mix, lookup, mask, weights):
            return None
        kv = self.hooks.services.gather(lookup)
        deferred: DeferredEngramPost | None = state.engram_post
        post_tuple = (deferred.output, deferred.post, deferred.comb) if deferred is not None else None
        post_ok = is_valid_engram_post(post_tuple, hidden.device)
        if deferred is not None and not post_ok:
            hidden = layer.hc_post(deferred.output, hidden, deferred.post, deferred.comb)
        state.engram_post = None
        residual, x, pre, post, comb, fp8, scale = engram_gate_hc(
            hidden,
            pre_mix,
            kv,
            mask,
            *weights,
            engram.eps,
            layer.norm_eps,
            layer.hc_eps,
            post_inputs=post_tuple if post_ok else None,
        )
        state.attention_inputs = (x, Mixes(pre=pre, post=post, comb=comb))
        state.attention_qkv = fp8, scale.view(torch.int16).view(80, 32).T[: self.hooks.consts.shape.target_rows]
        return residual

    def bind_layer_operands(
        self, layer, following, x, residual, mixes, packed, state, context, metadata, rows, *, grouped=False
    ):
        attn, impl, swa = layer.self_attn, layer.self_attn.v41_impl, metadata.swa
        kind = "r21_mla" if self.draft else select_layer_front(impl.role)
        ratio = impl.role.compress_ratio if impl.role.has_long_context else 0
        plans = swa.native_smla_plans
        if kind is None or not plans or ratio not in plans:
            return None
        cos, sin = metadata.rope(attn.rotary_emb.layername, rows)
        a, b = attn.wo_a, attn.wo_b
        w4a = bind_w4a_inputs(x, cos, sin, a.weight, a.weight_scale, b.weight, b.weight_scale, cache_owner=attn)
        window = self.hooks.services.window(x)
        weights = (
            self.hooks.ops.bind_moe(layer.mlp, x, state.image_token_mask)
            if w4a is not None and window is not None
            else None
        )
        # Standalone draft accepts W4A4 only. Decline before preparing an
        # unpacked QKV input, which has no standalone draft MX entry.
        if weights is None or (weights.w4a8 and not grouped):
            return None
        if weights.w4a8:
            # The HC boot pack uses ceil scales. Match the standalone W4A8
            # max-exponent quantizer and the 32-row Track F scale pitch.
            import torch_npu

            q, sf = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            scales = x.new_empty((80, 32), dtype=torch.int16).T[:rows]
            scales.copy_(sf.view(torch.int16).reshape(rows, 80))
            packed = q, scales
        qkv_plan = try_prepare_qkv(self.hooks, attn, x, swa, cos, sin, packed)
        if qkv_plan is None:
            return None
        plan = plans[ratio]
        self.hooks.services.wait_metadata("ATTENTION", id(plan))
        shared = attn.shared_state if ratio else None
        prepared = prepare_fused_layer_launch(
            rows=rows,
            kind=kind,
            ratio=ratio,
            plan=plan,
            original_cache=attn.dsa_attn.swa_cache_layer.kv_cache,
            compressed_cache=None if not ratio else context.no_compile_layers[impl.long_kv_source_prefix].kv_cache,
            ori_sparse_indices=swa.ori_sparse_indices,
            ori_topk_length=swa.ori_topk_length,
            swa_block_table=swa.block_table,
            swa_query_start_loc=swa.query_start_loc,
            cmp_indices=None if shared is None else shared.topk_indices,
            cmp_lengths=None if shared is None else shared.topk_lengths,
            cmp_table=None if not ratio else metadata.attention.block_table,
            attn_sink=attn.attn_sink,
            softmax_scale=float(attn.softmax_scale),
            args=qkv_plan.args,
            stride=qkv_plan.scale_stride,
            residual=residual,
            pre=mixes.pre,
            post=mixes.post,
            comb=mixes.comb,
            cur_mhc_weights=_mhc_weights(layer, attn=False),
            cur_eps=(layer.norm_eps, layer.hc_eps),
            next_mhc_weights=None if following is None else _mhc_weights(following, attn=True),
            next_eps=None if following is None else (following.norm_eps, following.hc_eps),
            consumer_info=None,
            fuse_boundary_moe=following is None,
        )
        if prepared is None:
            return None
        return (
            prepared[0],
            window,
            w4a,
            prepared[1],
            prepared[2],
            prepared[3],
            weights,
            prepared[4],
            kind,
            qkv_plan,
        )

    def try_forward(
        self, layer: DecoderLayerView, next_layer, x, residual, mixes, packed, state
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        shape = self.hooks.consts.shape
        rows = shape.draft_rows if self.draft else shape.target_rows
        # The combined layer has its own fixed HC wire and scratch layout.
        if rows != (5 if self.draft else 6):
            return None
        boundary = (next_layer is None) if self.draft else (layer.layer_idx in _STANDALONE_MOE_LAYERS)
        following = None if boundary else next_layer
        if (
            state is None
            or layer.mlp.tp8_decode_shard is None
            or (not boundary and (following is None or following.engram is not None))
        ):
            return None
        runtime = self.hooks.services.metadata(layer)
        if runtime is None or runtime[1].swa.num_actual_tokens != rows:
            return None
        context, metadata = runtime
        bound = self.bind_layer_operands(layer, following, x, residual, mixes, packed, state, context, metadata, rows)
        if bound is None:
            return None
        spec, window, w4a, mla, current_mhc, next_mhc, weights, front, kind, qkv_plan = bound

        attn = layer.self_attn
        mla = _prepare_mla(self.hooks, layer, x, metadata, qkv_plan, mla, kind)
        if mla is None:
            return None

        result = launch_fused_layer(
            spec,
            window,
            w4a,
            mla,
            current_mhc,
            next_mhc,
            weights,
            front,
            x,
            cpu_group=self.hooks.services.cpu_group(),
            return_expert_output=True,
        )
        if len(result) != 3:
            raise RuntimeError("Expected decoder expert output slot")
        y, next_out, expert_output = result
        self.hooks.services.save_kv(attn.v41_layer_name, attn.dsa_attn.swa_cache_layer.kv_cache)
        if next_out is not None:
            _store_next_inputs(self.hooks, state, next_out, rows)
            return next_out.residual, y.pre

        output = (
            expert_output
            if expert_output is not None
            else self.hooks.ops.run_moe(y.hidden, weights, window, draft=self.draft, packed=(y.fp8, y.fp8_scale))
        )
        if state.fuse_next_engram_post:
            state.engram_post = DeferredEngramPost(output=output, post=y.post, comb=y.comb)
            return y.residual, y.pre
        if state.fuse_tail_post_collapse:
            ta = state.tail_aux
            return finish_tail_handoff(
                self.hooks,
                layer,
                output,
                y.residual,
                y.post,
                y.comb,
                y.pre,
                state,
                draft=self.draft,
                aux_res=None if ta is None else list(ta.residuals),
                aux_out=None if ta is None else ta.outputs,
            )
        return layer.hc_post(output, y.residual, y.post, y.comb), y.pre


def _prepare_mla(hooks, layer, x, metadata, plan, mla, kind, rope=None):
    attn = layer.self_attn
    impl = attn.v41_impl
    if kind == "mla_only" and impl.role.is_kv_source:
        if rope is None:
            rope = metadata.rope(attn.rotary_emb.layername, x.shape[0])
        return mla if publish_source_layer(hooks, layer, x, metadata, plan, *rope) else None
    hooks.services.wait_kv(attn.v41_layer_name)
    if kind != "mla_only":
        return mla
    query = try_project_consumer(hooks, impl, attn, x, metadata, plan)
    return None if query is None else replace(mla, query=query)


def _store_next_inputs(hooks, state, output, rows):
    state.attention_inputs = (output.hidden, Mixes(output.pre, output.post, output.comb))
    state.attention_qkv = (output.fp8, output.fp8_scale.view(torch.int16).view(80, rows).T)


def _entry_identity(entry) -> tuple[int, ...]:
    w4a, mla, _, nxt_mhc, moe, front = entry
    return (
        front.qkv_weight.data_ptr(),
        mla.ori_kv.data_ptr(),
        mla.ori_table.data_ptr(),
        front.slots.data_ptr(),
        w4a.woa.data_ptr(),
        moe.w13.data_ptr(),
        0 if nxt_mhc is None else nxt_mhc.projection.data_ptr(),
    )


def _is_inline_c1_consumer(layer_obj: Any, metadata: Any) -> bool:
    attn = layer_obj.self_attn
    impl, role = attn.v41_impl, attn.v41_impl.role
    return (
        select_layer_front(role) == "mla_only"
        and role.uses_candidate_filter
        and not role.is_kv_source
        and role.compress_ratio == 1
        and not impl.use_deepselect_indexer
        and metadata.indexer is not None
        and attn.shared_state is not None
    )


def _bind_inline_c1_consumers(
    group_layers: list[Any], stage1_kinds: list[int], metadata: Any, head_cu: torch.Tensor | None = None
):
    slots: list[tuple[Any, Any, Any, Any, Any] | None] = []
    for layer_obj, kind in zip(group_layers, stage1_kinds, strict=True):
        if kind != 1:
            slots.append(None)
            continue
        attn = layer_obj.self_attn
        if attn.shared_state is None or metadata.indexer is None:
            return None
        cache, read = attn.v41_impl._read_index_cache(attn, metadata.indexer.cache)
        slots.append((cache, read, attn.shared_state, _prepare_index_weights(attn.indexer), read.qli_metadata))
    return bind_c1_consumer_context(slots, metadata.positions, head_cu)


def _get_or_build_group_desc(model, key, entries, identity, kinds=None, weights=None):
    descs = cache_for(model).setdefault("groups", {})
    cached = descs.get(key)
    if cached is not None and cached[0] == identity:
        return cached[1]
    if npu().is_current_stream_capturing():
        return None

    device = entries[0][0].woa.device
    desc = build_fused_group_descriptor(entries, device, stage1_kinds=kinds, consumer_weights=weights)
    descs[key] = (identity, desc)
    return desc


def _bind_group_entries(hooks, layers, next_for, context, rope, image_mask, x, residual, mixes, head_entry=None):
    rows = x.shape[0]
    cos, sin = rope
    head_mla = head_entry[1] if head_entry is not None else None
    head_front = head_entry[-1] if head_entry is not None else None
    dummy_t = None if head_mla is not None else torch.empty((1,), dtype=torch.uint8, device=x.device)

    def bind_mhc(layer, *, attn):
        weights = (w.detach() for w in _mhc_weights(layer, attn=attn))
        return MHCInputs(residual, *mixes, *weights, float(layer.norm_eps), float(layer.hc_eps))

    scratch = None
    entries = []
    for pos, (layer_obj, nxt_layer) in enumerate(zip(layers, next_for, strict=True)):
        if pos == 0 and head_entry is not None:
            entries.append(head_entry)
            continue
        l_attn = layer_obj.self_attn
        l_meta = l_attn.v41_impl._get_layer_metadata(context.attn_metadata)
        if l_meta is None or l_meta.swa.flat_slot_mapping is None:
            return None
        a, b = l_attn.wo_a, l_attn.wo_b
        l_w4a = bind_w4a_inputs(x, cos, sin, a.weight, a.weight_scale, b.weight, b.weight_scale, cache_owner=l_attn)
        l_moe = hooks.ops.bind_moe(layer_obj.mlp, x, image_mask) if l_w4a is not None else None
        qkv_w = prepare_decode_qkv_weights(l_attn) if l_moe is not None else None
        ori_kv = l_attn.dsa_attn.swa_cache_layer.kv_cache
        cv = attention.swa_cache_view_and_gap(ori_kv) if qkv_w is not None else None
        if l_w4a is None or l_moe is None or qkv_w is None or cv is None:
            return None
        l_mla = (
            replace(head_mla, ori_kv=ori_kv, ori_table=l_meta.swa.block_table, sinks=_cached_sinks_f32(l_attn))
            if head_mla is not None
            else MLATensors(
                None,
                ori_kv,
                dummy_t,
                l_meta.swa.block_table,
                dummy_t,
                _cached_sinks_f32(l_attn),
                dummy_t,
                dummy_t,
                dummy_t,
                None,
                None,
                None,
                None,
                1.0,
                1,
                dummy_t,
            )
        )
        l_cur_mhc = bind_mhc(layer_obj, attn=False)
        l_nxt_mhc = None if nxt_layer is None else bind_mhc(nxt_layer, attn=True)
        if scratch is None:
            if head_front is not None and rows == hooks.consts.shape.draft_rows:
                scratch = (
                    head_front.activation,
                    head_front.activation_scale,
                    head_front.combined,
                    head_front.scale_staging,
                    head_front.quantized_q,
                    head_front.q_scale,
                    head_front.normalized_q,
                    head_front.query,
                )
            elif head_front is not None:
                scratch = (
                    head_front.activation,
                    head_front.activation_scale,
                    x.new_empty((2, rows, 1792), dtype=torch.float32),
                    x.new_empty((rows, 64), dtype=torch.uint8),
                    x.new_empty((rows, 1280), dtype=torch.float8_e4m3fn),
                    x.new_empty((rows, 40), dtype=torch.uint8),
                    x.new_empty((rows, 1280)),
                    x.new_empty((rows, 4096)),
                )
            else:
                scratch = (dummy_t,) * 8
        l_front = R21FrontBundle(
            *scratch[:2],
            *qkv_w[:2],
            l_attn.q_norm.weight.detach(),
            l_attn.kv_norm.weight.detach(),
            *qkv_w[2:4],
            cos.view(rows, 64),
            sin.view(rows, 64),
            l_meta.swa.flat_slot_mapping,
            cv[0],
            *scratch[2:],
            cv[1],
            float(l_attn.q_norm.variance_epsilon),
            float(l_attn.kv_norm.variance_epsilon),
        )
        entry = (l_w4a, l_mla, l_cur_mhc, l_nxt_mhc, l_moe, l_front)
        entries.append(entry)
    return entries


def _group_descriptor(model, key, entries, layers, metadata, kinds=None, head_cu=None):
    """Build both target layouts during warmup so capture never allocates a descriptor."""
    identity = tuple(map(_entry_identity, entries))
    weights = context = metadata_id = None
    if kinds is not None:
        bound = _bind_inline_c1_consumers(layers, kinds, metadata, head_cu)
        if bound is None:
            return None
        weights, weight_ids, context, metadata_id = bound
        if not npu().is_current_stream_capturing():
            _get_or_build_group_desc(model, (*key[:3], False), entries, identity)
        identity += (tuple(kinds), weight_ids)
    desc = _get_or_build_group_desc(model, key, entries, identity, kinds, weights)
    return None if desc is None else (desc, context, metadata_id)


def _launch_fused_group(
    strategy, model, group_layers, next_for, hidden_states, mhc_state, runtime, desc_key, stage1_kinds=None
):
    """Bind the head and reuse the group descriptor across target or draft replays."""
    context, metadata = runtime
    rows = metadata.swa.num_actual_tokens
    tail_boundary_moe = next_for[-1] is None
    head_layer = group_layers[0]
    head_attn = head_layer.self_attn
    rope = metadata.rope(head_attn.rotary_emb.layername, rows)
    head_eps = (float(head_layer.norm_eps), float(head_layer.hc_eps))
    x, mixes = mhc_state.attention_inputs
    head_bound = strategy.bind_layer_operands(
        head_layer,
        group_layers[1],
        x,
        hidden_states,
        mixes,
        mhc_state.attention_qkv,
        mhc_state,
        context,
        metadata,
        rows,
        grouped=True,
    )
    if head_bound is None:
        return None
    _, window, head_w4a, head_mla, head_mhc, head_next_mhc, head_moe, _, _, head_qkv_plan = head_bound
    if head_next_mhc is None or (strategy.draft and head_qkv_plan.scale_stride not in (rows, 32)):
        return None

    if head_moe.w4a8 and (
        not strategy.draft
        or len(group_layers) != 3
        or head_qkv_plan.scale_stride != 32
        or stream_grid(torch.npu.current_stream(x.device)) != TRACK_F_GRID
    ):
        return None
    head_front = R21FrontBundle(*head_qkv_plan.args)
    head_entry = (
        head_w4a,
        replace(head_mla, sinks=_cached_sinks_f32(head_attn)),
        head_mhc,
        head_next_mhc,
        head_moe,
        head_front,
    )
    built = _bind_group_entries(
        strategy.hooks,
        group_layers,
        next_for,
        context,
        rope,
        mhc_state.image_token_mask,
        x,
        hidden_states,
        mixes,
        head_entry,
    )
    if built is None:
        return None
    if any(entry[4].w4a8 != head_moe.w4a8 for entry in built[1:]):
        return None
    descriptor = _group_descriptor(model, desc_key, built, group_layers, metadata, stage1_kinds, head_mla.cu)
    if descriptor is None:
        return None
    desc_gm, c1_ctx, c1_meta_id = descriptor

    if not strategy.draft:
        head_mla = _prepare_mla(strategy.hooks, head_layer, x, metadata, head_qkv_plan, head_mla, "mla_only", rope)
        if head_mla is None:
            return None
    for layer in group_layers[1:] if not strategy.draft else group_layers:
        strategy.hooks.services.wait_kv(layer.self_attn.v41_layer_name)

    mhc_state.attention_inputs = mhc_state.attention_qkv = None
    stride = head_qkv_plan.scale_stride if strategy.draft else rows
    layer_spec = FusedLayerSpec(
        rows,
        FrontEndKind.R21_MLA,
        BackEndKind.W4A_N1_FULL,
        swa_only=(strategy.draft),
        quant_mode=(0 if strategy.draft else 1),
        projection_stride=stride,
        w4b_mhc_mode=2,
        w4b_gsf_stride=stride,
    )
    if c1_meta_id is not None:
        strategy.hooks.services.wait_metadata("INDEXER", c1_meta_id)
    group_spec = FusedGroupSpec(
        layer_spec,
        head_mla_only=(not strategy.draft),
        w4a8=head_moe.w4a8,
        tail_boundary_moe=tail_boundary_moe,
        inline_c1_consumer=stage1_kinds is not None,
        consumer_pages=1 if c1_ctx is not None else 0,
        consumer_pitch=int(c1_ctx.key.stride(0)) if c1_ctx is not None else 0,
        consumer_capacity=1 if c1_ctx is not None else 0,
        consumer_dtype=c1_ctx.positions.dtype if c1_ctx is not None else None,
    )
    res = launch_fused_decode_group(
        group_spec,
        desc_gm,
        len(group_layers),
        window,
        head_w4a,
        head_mla,
        head_mhc,
        head_eps,
        head_moe,
        built[1][-1] if not strategy.draft else head_front,
        x,
        cpu_group=strategy.hooks.services.cpu_group(),
        consumer_context=c1_ctx,
    )
    for layer in group_layers:
        attn = layer.self_attn
        strategy.hooks.services.save_kv(attn.v41_layer_name, attn.dsa_attn.swa_cache_layer.kv_cache)
    return res


def try_forward_target_group(
    strategy: FusedDecodeLayerStrategy,
    model: TargetModelView,
    start_idx: int,
    fusion_end: int,
    hidden_states,
    mhc_state,
    aux_hidden_states,
    pre_mix,
):
    """Fuse contiguous target layers sharing the same KV source and rotary tables."""
    if mhc_state is None or start_idx + 1 >= fusion_end:
        return None
    rows = strategy.hooks.consts.shape.target_rows
    if rows != 6:
        return None
    head_layer = model.layers[start_idx]
    if head_layer.layer_idx in _STANDALONE_MOE_LAYERS or head_layer.mlp.tp8_decode_shard is None:
        return None
    runtime = strategy.hooks.services.metadata(head_layer)
    if runtime is None or runtime[1].swa.num_actual_tokens != rows:
        return None
    context, metadata = runtime
    head_attn, head_impl = head_layer.self_attn, head_layer.self_attn.v41_impl
    head_ratio = head_impl.role.compress_ratio if head_impl.role.has_long_context else 0
    if select_layer_front(head_impl.role) != "mla_only" or head_ratio <= 0 or head_attn.shared_state is None:
        return None

    head_cos, head_sin = metadata.rope(head_attn.rotary_emb.layername, rows)
    idx_bt = metadata.indexer.cache.block_table if metadata.indexer is not None else None
    allow_inline_c1 = (
        head_impl.role.is_kv_source
        and head_ratio == 1
        and idx_bt is not None
        and idx_bt.ndim == 2
        and idx_bt.shape[1] <= 8208
    )
    group_layers, stage1_kinds, tail_boundary_moe, first_aux_off = [head_layer], [2], False, None
    for j in range(start_idx + 1, fusion_end):
        cand = model.layers[j]
        nxt = model.layers[j + 1] if j + 1 < fusion_end else None
        is_tail = cand.layer_idx in _STANDALONE_MOE_LAYERS
        if (
            cand.engram is not None
            or cand.mlp.tp8_decode_shard is None
            or (not is_tail and (nxt is None or nxt.engram is not None))
        ):
            break
        c_attn, c_impl = cand.self_attn, cand.self_attn.v41_impl
        c_cos, c_sin = metadata.rope(c_attn.rotary_emb.layername, rows)
        if (
            (c_impl.role.compress_ratio if c_impl.role.has_long_context else 0) != head_ratio
            or c_attn.shared_state is not head_attn.shared_state
            or c_impl.long_kv_source_prefix != head_impl.long_kv_source_prefix
            or c_cos.data_ptr() != head_cos.data_ptr()
            or c_sin.data_ptr() != head_sin.data_ptr()
        ):
            break
        front_kind = select_layer_front(c_impl.role)
        if front_kind == "r21_mla":
            s1_kind = 0
        elif allow_inline_c1 and _is_inline_c1_consumer(cand, metadata):
            s1_kind = 1
        else:
            break
        off = j - start_idx
        if cand.layer_idx in model.aux_hidden_state_layers and first_aux_off is None:
            first_aux_off = off
        if first_aux_off is not None and (off - first_aux_off) > (2 if is_tail else 1):
            break
        group_layers.append(cand)
        stage1_kinds.append(s1_kind)
        if is_tail:
            tail_boundary_moe = True
            break
        if (
            first_aux_off is not None
            and (off - first_aux_off) == 1
            and not (j + 1 < fusion_end and model.layers[j + 1].layer_idx in _STANDALONE_MOE_LAYERS)
        ):
            break

    n_layers = len(group_layers)
    if n_layers < 2:
        return None
    has_inline_c1 = 1 in stage1_kinds
    inline_kinds = stage1_kinds if has_inline_c1 else None
    successor = None if tail_boundary_moe else model.layers[start_idx + n_layers]
    next_for = [*group_layers[1:], successor]
    desc_key = (start_idx, n_layers, tail_boundary_moe, has_inline_c1)

    # Ordinary Engram leaves no packed input at the L14 group boundary.
    # Prepare it once after eligibility checks. A declined group leaves the
    # same input for the single-layer executor to consume.
    if mhc_state.attention_inputs is None:
        prepared = strategy.prepare_input(head_layer, hidden_states, pre_mix)
        if prepared is None:
            return None
        mhc_state.attention_inputs = prepared
        mhc_state.attention_qkv = None

    res = _launch_fused_group(
        strategy, model, group_layers, next_for, hidden_states, mhc_state, runtime, desc_key, inline_kinds
    )
    if res is None:
        return None

    def collect_aux(residual):
        if mhc_state.tail_aux is not None:
            mhc_state.tail_aux.residuals.append(residual)
        else:
            aux_hidden_states.append(residual.mean(dim=1))

    if tail_boundary_moe:
        tail_y, expert_output, res_ping, res_pong, out_res = res
        last_obj = group_layers[-1]
        even_base = (n_layers - 4) % 2 == 0
        tail_bufs = (
            (n_layers - 3, res_ping if even_base else res_pong),
            (n_layers - 2, res_pong if even_base else res_ping),
            (n_layers - 1, out_res),
        )
        aux_res = [
            r
            for off, r in tail_bufs
            if 0 < off < n_layers and group_layers[off].layer_idx in model.aux_hidden_state_layers
        ]
        next_after = model.layers[last_obj.layer_idx + 1] if last_obj.layer_idx + 1 < fusion_end else None
        if next_after is None:
            all_aux = (list(mhc_state.tail_aux.residuals) if mhc_state.tail_aux is not None else []) + aux_res
            out_h, out_pre = finish_tail_handoff(
                strategy.hooks,
                last_obj,
                expert_output,
                tail_y.residual,
                tail_y.post,
                tail_y.comb,
                tail_y.pre,
                mhc_state,
                draft=False,
                aux_res=all_aux,
                aux_out=aux_hidden_states,
            )
            return n_layers, out_h, out_pre
        for inter_res in aux_res:
            collect_aux(inter_res)
        if next_after.engram is not None:
            mhc_state.engram_post = DeferredEngramPost(output=expert_output, post=tail_y.post, comb=tail_y.comb)
            return n_layers, tail_y.residual, tail_y.pre
        return n_layers, last_obj.hc_post(expert_output, tail_y.residual, tail_y.post, tail_y.comb), tail_y.pre

    next_out, last_y_pre, res_ping, res_pong = res
    for off, inter_res in ((1, res_ping), (2, res_pong)):
        if off < n_layers and group_layers[off].layer_idx in model.aux_hidden_state_layers:
            collect_aux(inter_res)
    _store_next_inputs(strategy.hooks, mhc_state, next_out, rows)
    return n_layers, next_out.residual, last_y_pre


def try_forward_draft_group(
    strategy: FusedDecodeLayerStrategy,
    model: DraftModelView,
    layers: tuple[Any, ...],
    hidden_states,
    mhc_state,
):
    """Execute all 3 DSpark draft layers (L0..L2, T in {5, 7} SWA) in a single superkernel."""
    if (
        strategy.hooks.consts.shape.draft_rows not in (5, 7)
        or len(layers) < 2
        or mhc_state is None
        or mhc_state.attention_inputs is None
        or mhc_state.attention_qkv is None
        or any(layer.mlp.tp8_decode_shard is None for layer in layers)
    ):
        return None
    runtime = strategy.hooks.services.metadata(layers[0])
    if runtime is None or runtime[1].swa.num_actual_tokens != strategy.hooks.consts.shape.draft_rows:
        return None
    next_for = [*layers[1:], None]
    res = _launch_fused_group(strategy, model, layers, next_for, hidden_states, mhc_state, runtime, len(layers))
    if res is None:
        return None
    tail_y, expert_output, _, _, _ = res
    return finish_tail_handoff(
        strategy.hooks,
        layers[-1],
        expert_output,
        tail_y.residual,
        tail_y.post,
        tail_y.comb,
        tail_y.pre,
        mhc_state,
        draft=True,
    )
