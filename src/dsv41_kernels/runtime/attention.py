# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 specialized attention weight packing, source/consumer publish, and metadata builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch

from dsv41_kernels._internal.owners import cache_for
from dsv41_kernels.attention import (
    bind_c2_decode_tensors,
    can_use_qli_decode_table,
    get_or_build_qli_table,
    prepare_decode_index_weights_cached,
    prepare_decode_qkv_buffers,
    prepare_decode_qkv_weights_cached,
    run_draft_swa_inputs_checked,
    run_native_smla_plan_checked,
    run_qkv_source_consumer_checked,
    run_source_cache_publish_checked,
    try_copy_qli_plan,
    try_publish_full_index,
    validate_c1_source_projection,
)
from dsv41_kernels.attention.long_consumer import project_indexed
from dsv41_kernels.attention.qli_cp8 import run_qli_cp8_for_layer

from .contracts import AttentionView, DecoderLayerView, DraftStepPlan, MetadataBuilderView, SourceAttentionView, npu


@dataclass(slots=True)
class PreparedIndexer:
    query: torch.Tensor
    weights: torch.Tensor
    quantized_query: torch.Tensor
    query_scale: torch.Tensor
    quantize_done: Any = None
    dense_mqa_inputs: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(frozen=True)
class QKVLaunchPlan:
    args: tuple[Any, ...]
    scale_stride: int


def prepare_decode_qkv_weights(attn: AttentionView) -> tuple[torch.Tensor, ...] | None:
    impl = attn.dsa_attn.dsa_attn.impl
    modules = (impl.cv_wq_a, impl.cv_wkv, impl.cv_wq_b)
    if any(
        w._has_communication or w._mxfp8_quant_method is None or w._mxfp8_quant_method.group_size != 32 for w in modules
    ):
        return None
    return prepare_decode_qkv_weights_cached(
        [(w.linear.weight, w.linear.weight_scale) for w in modules], cache_owner=attn
    )


def _prepare_index_weights(indexer: Any):
    if indexer.fused_prologue_qw is None or (indexer.n_heads, indexer.width, indexer.rope_width) != (
        32,
        128,
        64,
    ):
        return None
    return prepare_decode_index_weights_cached(
        indexer.wq_b.weight, indexer.wq_b.weight_scale, indexer.weights_proj.weight, cache_owner=indexer
    )


def _bind_source_projection(compressor: Any, hidden: torch.Tensor, state: Any):
    if state is not None:
        weights = compressor.wgate.weight, compressor.wkv.weight
        identity = tuple((id(w), w.device, w.data_ptr(), None if w.is_inference() else w._version) for w in weights)
        if cache_for(compressor).get("decode_c2_weight_identity") != identity:
            if npu().is_current_stream_capturing():
                return None
            compressor.refresh_c2_projection_weight()
            cache_for(compressor)["decode_c2_weight_identity"] = identity
        bound = bind_c2_decode_tensors(
            hidden,
            state.max_query_len,
            state.c2_ring_metadata,
            compressor.state_cache.kv_cache.squeeze(-2),
            compressor.norm.weight,
            compressor.c2_projection_weight,
            float(compressor.norm.variance_epsilon),
        )
        if bound is None:
            return None
        weight, gamma, meta, ring, eps = bound
        return (
            weight,
            hidden.new_empty((hidden.shape[0], 1024), dtype=torch.float32),
            gamma,
            (meta, ring),
            ring.shape[0] // 32,
            eps,
        )

    return validate_c1_source_projection(
        hidden, compressor.wkv.weight, compressor.norm.weight, float(compressor.norm.variance_epsilon)
    )


def try_prepare_qkv(
    hooks, attn: AttentionView, hidden: torch.Tensor, swa: Any, cos: torch.Tensor, sin: torch.Tensor, packed_input=None
) -> QKVLaunchPlan | None:
    rows = hidden.shape[0]
    if (
        rows not in (hooks.consts.shape.draft_rows, hooks.consts.shape.target_rows)
        or attn.packed_cache_ops is None
        or (attn.n_local_heads, attn.nope_head_dim, attn.head_dim) != (8, 448, 512)
    ):
        return None
    weights = prepare_decode_qkv_weights(attn)
    if weights is None:
        return None
    cast_fn = None
    if packed_input is None and rows == hooks.consts.shape.target_rows:
        cast_fn = hooks.ops.cast
    prepared = prepare_decode_qkv_buffers(
        hidden,
        attn.dsa_attn.swa_cache_layer.kv_cache,
        swa.flat_slot_mapping,
        cos,
        sin,
        attn.q_norm.weight,
        float(attn.q_norm.variance_epsilon),
        attn.kv_norm.weight,
        float(attn.kv_norm.variance_epsilon),
        weights,
        packed_input=packed_input,
        per_token_cast_fn=cast_fn,
    )
    return None if prepared is None else QKVLaunchPlan(args=prepared[0], scale_stride=prepared[1])


def try_project_consumer(
    hooks, impl: Any, attn: AttentionView, hidden: torch.Tensor, metadata: Any, plan: QKVLaunchPlan
) -> torch.Tensor | None:
    role = impl.role
    if (
        not role.uses_candidate_filter
        or role.is_kv_source
        or role.compress_ratio != 1
        or impl.use_deepselect_indexer
        or metadata.indexer is None
    ):
        return None
    shared = attn.shared_state
    tensors = shared.candidates, shared.candidate_lengths, shared.topk_indices, shared.topk_lengths
    cache, read = impl._read_index_cache(attn, metadata.indexer.cache)
    weights = (
        _prepare_index_weights(attn.indexer)
        if read.qli_metadata is not None and all(t is not None for t in tensors)
        else None
    )
    if weights is None:
        return None
    if read.block_table.shape[1] > 8208:
        query, iq, scales, head = project_indexed(plan.args, plan.scale_stride, hidden, weights)
        impl._select_sparse_indices(
            attn,
            metadata.positions[: hidden.shape[0]],
            metadata,
            prepared_indexer=PreparedIndexer(query=iq, weights=head, quantized_query=iq, query_scale=scales),
        )
        return query
    return run_qkv_source_consumer_checked(
        plan.args,
        plan.scale_stride,
        hidden,
        weights,
        cache,
        read.block_table,
        metadata.positions[: hidden.shape[0]],
        read.query_start_loc,
        read.cache_seq_lens,
        *(t[: hidden.shape[0]] for t in tensors),
        wait_fn=lambda: hooks.services.wait_metadata("INDEXER", id(read.qli_metadata)),
    )


def publish_source_layer(
    hooks, layer: DecoderLayerView, hidden: torch.Tensor, metadata: Any, plan: QKVLaunchPlan, cos, sin
) -> bool:
    """Publish source C1/C2 KV cache and sparse indices (C2 reindex, or L20 QLI)."""

    attn = layer.self_attn
    impl, role, indexer = attn.v41_impl, attn.v41_impl.role, attn.indexer
    hooks.services.wait_kv(attn.v41_layer_name)
    ratio = role.compress_ratio
    if (
        not role.is_kv_source
        or ratio not in (1, 2)
        or metadata.indexer is None
        or metadata.compressor is None
        or not indexer.owns_k
    ):
        return False
    state = metadata.compressor.state if ratio == 2 else None
    if ratio == 2:
        if state is None:
            return False
        cos, sin = state.c2_source_cos, state.c2_source_sin
    index_weights = _prepare_index_weights(indexer)
    source = _bind_source_projection(attn.compressor, hidden, state) if index_weights is not None else None
    if index_weights is None or source is None:
        return False
    read, shared = metadata.indexer.cache, attn.shared_state
    key, scale = indexer.k_cache.kv_cache
    fold = indexer.k_cache_folded.kv_cache if indexer.k_cache_folded is not None else None

    reindex_info = None
    cp8 = (
        256 < read.block_table.shape[1] <= 8208
        and (ratio == 2 or role.is_candidate_source)
        and not impl.use_deepselect_indexer
    )
    if (
        not cp8
        and read.block_table.shape[1] <= 256
        and ratio == 2
        and read.max_cache_seq_len > 0
        and read.qli_metadata is not None
        and shared is not None
        and shared.candidates is not None
    ):
        reindex_info = (
            metadata.positions[: hidden.shape[0]],
            read.block_table,
            read.query_start_loc,
            read.cache_seq_lens,
            read.cmp_residual,
            shared.candidates[: hidden.shape[0]],
            shared.topk_indices[: hidden.shape[0]],
            shared.topk_lengths[: hidden.shape[0]],
        )
    raw = run_source_cache_publish_checked(
        plan.args,
        plan.scale_stride,
        hidden,
        ratio,
        index_weights,
        indexer.wk.weight,
        indexer.k_norm.weight,
        float(indexer.k_norm.variance_epsilon),
        cos,
        sin,
        read.slot_mapping[: hidden.shape[0]],
        metadata.compressor.cache.flat_slot_mapping,
        key,
        scale,
        fold,
        cast(SourceAttentionView, attn).long_kv_cache.kv_cache,
        source,
        reindex_info=reindex_info,
        wait_compressor_fn=(lambda: hooks.services.wait_metadata("COMPRESSOR", state.c2_metadata_group_id))
        if state is not None and state.c2_metadata_group_id is not None
        else None,
        wait_reindex_fn=(lambda: hooks.services.wait_metadata("INDEXER", id(read.qli_metadata)))
        if reindex_info is not None
        else None,
    )
    if raw is None:
        return False
    _, idx_q, idx_s, idx_w, indexed = raw
    if indexed:
        return True
    if cp8:
        ctx = hooks.services.window(hidden)
        if ctx is None:
            raise RuntimeError("QLI-CP8 requires a TP8 window")
        hooks.services.wait_metadata("INDEXER", id(read.qli_metadata))
        run_qli_cp8_for_layer(
            idx_q,
            idx_s,
            idx_w,
            key,
            scale,
            read.block_table,
            metadata.positions[: hidden.shape[0]],
            read.query_start_loc,
            read.cache_seq_lens,
            read.cmp_residual if ratio == 2 else None,
            shared.topk_indices[: hidden.shape[0]].view(hidden.shape[0], 512),
            shared.topk_lengths[: hidden.shape[0]],
            ratio=ratio,
            cand_out=shared.candidates[: hidden.shape[0]] if ratio == 1 else None,
            cand_lengths=shared.candidate_lengths[: hidden.shape[0]] if ratio == 1 else None,
            ubmem_window=ctx.window,
            rank=ctx.rank,
        )
        return True
    if role.is_candidate_source and ratio == 1 and not impl.use_deepselect_indexer:
        source_cache, read_meta = impl._read_index_cache(attn, metadata.indexer.cache)
        q, qs, w, k, ks, common = hooks.ops.index_inputs(idx_q, idx_w, source_cache, read_meta, 1, idx_q, idx_s)
        common["layout_k"] = "PA_BBND"
        indices, _, cand_out, cand_len = hooks.ops.index(
            q, k, w, qs, ks, 512, 5, candidate_topk_blocks=2048, candidate_block_size=8, **common
        )
        if try_publish_full_index(
            indices,
            metadata.positions[: hidden.shape[0]],
            cand_out,
            cand_len,
            common,
            shared.topk_indices[: hidden.shape[0]],
            shared.topk_lengths[: hidden.shape[0]],
            shared.candidates[: hidden.shape[0]],
            shared.candidate_lengths[: hidden.shape[0]],
            short=False,
        ):
            return True
    impl._select_sparse_indices(
        attn,
        metadata.positions[: hidden.shape[0]],
        metadata,
        prepared_indexer=PreparedIndexer(query=idx_q, weights=idx_w, quantized_query=idx_q, query_scale=idx_s),
    )
    return True


def maybe_build_draft_swa_inputs(
    collect_rope_pairs, plan: DraftStepPlan, builder: MetadataBuilderView, common: Any, req: Any, **kwargs
) -> bool:
    """Fused 5-row DSpark SWA metadata + RoPE + plan + Markov RNG/meta preparation."""
    if (
        not builder._uses_a5_packed_cache
        or not plan.full_graph
        or builder._window_size != 128
        or builder._dspark_num_query_per_req != req.num_actual_tokens
        or req.storage_block_size <= 0
        or kwargs.get("replay_start") is not None
        or kwargs.get("rope_views") is not None
        or kwargs.get("ori_sparse_indices") is not None
        or builder.common_v41_batch_metadata.get("rope") is not None
        or req.positions is None
        or req.positions.device.type != "npu"
    ):
        return False
    rows = req.num_actual_tokens
    if builder._dspark_swa_indices is None or builder._dspark_swa_lengths is None:
        if npu().is_current_stream_capturing():
            return False
        builder._dspark_swa_indices = torch.empty(
            (builder._max_tokens, 1, 256), dtype=torch.int32, device=req.positions.device
        )
        builder._dspark_swa_lengths = torch.empty(
            (builder._max_tokens, 1), dtype=torch.int32, device=req.positions.device
        )
    cache = cache_for(builder)
    if "draft_rope" not in cache:
        if npu().is_current_stream_capturing():
            return False
        rope_views = collect_rope_pairs(rows)
        if rope_views is None:
            return False
        proxy, sources, views = rope_views
        if (
            len(sources) != 4
            or len(views) != 4
            or any(
                t.dtype != torch.float32 or t.device != req.positions.device or not t.is_contiguous()
                for t in (*sources, *views)
            )
            or any(t.ndim != 4 or t.shape[1:] != (1, 1, 64) or t.shape != sources[0].shape for t in sources)
            or any(t.shape != (rows, 1, 1, 64) for t in views)
        ):
            return False
        cache["draft_rope"] = (proxy, [t.view(-1, 64) for t in sources], [t.view(rows, 64) for t in views])
    rope, tables, outputs = cache["draft_rope"]
    indices, lengths = builder._dspark_swa_indices[:rows], builder._dspark_swa_lengths[:rows]
    prepared: list[Any] = []
    coords, flat = builder._packed_slot_replay_views.get(
        (builder._slot_mapping_2d, builder._flat_slot_mapping), req.num_actual_tokens
    )
    ok, native_plan = run_draft_swa_inputs_checked(
        req.positions,
        common.slot_mapping[: req.num_actual_tokens],
        req.query_start_loc,
        req.seq_lens,
        coords,
        flat,
        indices,
        lengths,
        tables,
        outputs,
        req.storage_block_size,
        device_metadata_enabled=builder._device_metadata_enabled,
        a5_smla_metadata=builder._a5_smla_metadata,
        native_smla_buffers=cache_for(builder).setdefault("smla", {}),
        cache_owner=builder,
        markov_prep=plan.markov,
        prepared_out=prepared,
    )
    if not ok:
        return False
    plan.prepared |= bool(prepared)
    if native_plan is not None:
        req.a5_smla_plans, req.native_smla_plans, req.smla_metadata = {}, {0: native_plan}, native_plan
        builder.common_v41_smla_metadata[f"smla:a5:native:w{builder._window_size}:mask{id(lengths)}:c0"] = native_plan
    suffix = f"c{req.compress_ratio}:b{req.storage_block_size}"
    builder.common_v41_metadata[f"slot:coordinates:{suffix}"] = req.slot_mapping = coords
    builder.common_v41_metadata[f"slot:flat:{suffix}"] = req.flat_slot_mapping = flat
    builder.common_v41_batch_metadata["rope"] = rope
    req.cos, req.sin = rope
    req.ori_sparse_indices, req.ori_topk_length = indices, lengths
    req.ori_mask_mode, req.ori_win_left, req.ori_win_right = 0, 127, 0
    return True


def build_native_smla_plans(
    attention_stage,
    get_device_metadata_submission,
    builder: MetadataBuilderView,
    common: Any,
    req: Any,
    ratios: tuple[int, ...],
    *,
    metadata_tokens: int,
    noncausal: bool,
    index_topk: int,
    mask_key: int,
) -> None:
    req.native_smla_plans, owned_plans = {}, {}
    five_batch = (
        builder.common_v41_batch_metadata
        if builder._device_metadata_in_graph
        and builder._device_metadata_enabled
        and not noncausal
        and metadata_tokens == req.num_actual_tokens
        and req.causal
        and builder.common_v41_smla_metadata is builder.common_v41_batch_metadata
        and builder._window_size == 128
        and index_topk == 512
        else None
    )
    for plan_ratio in ratios:
        native_key = f"smla:a5:native:w{builder._window_size}:mask{mask_key}:c{plan_ratio}"
        if native_key in builder.common_v41_smla_metadata:
            req.native_smla_plans[plan_ratio] = builder.common_v41_smla_metadata[native_key]
            continue
        buffer_key = (plan_ratio, metadata_tokens)
        native_plan = cache_for(builder).setdefault("smla", {}).get(buffer_key)
        if native_plan is None:
            native_plan = torch.empty_like(builder._a5_smla_metadata)
            cache_for(builder).setdefault("smla", {})[buffer_key] = native_plan
        if five_batch is not None and native_plan.numel() == 1024:
            owned_plans[plan_ratio] = native_plan

        def build_native_plan(plan_ratio=plan_ratio, native_plan=native_plan) -> None:
            run_native_smla_plan_checked(
                native_plan,
                plan_ratio,
                metadata_tokens,
                noncausal,
                builder._window_size,
                index_topk,
                req.num_reqs,
                req.num_prefills,
                req.positions,
                req.ori_topk_length,
                req.seq_lens,
                common.query_start_loc,
                req.query_start_loc,
                builder._a5_smla_length_rows[:metadata_tokens],
                five_batch=five_batch,
                owned_plans=owned_plans,
                submission=get_device_metadata_submission(),
                cache_owner=builder,
            )

        req.native_smla_plans[plan_ratio] = builder._publish_task(
            builder.common_v41_smla_metadata, native_key, native_plan, attention_stage, build_native_plan
        )
    if req.smla_metadata is None:
        req.smla_metadata = req.native_smla_plans.get(0)


def prepare_qli_decode_table_hook(
    get_device_metadata_submission,
    builder: MetadataBuilderView,
    common: Any,
    req: Any,
    index_topk: int,
    candidate_blocks: int,
    candidate_block_size: int,
    residual: torch.Tensor | None,
):
    if index_topk != 512:
        return None

    if not can_use_qli_decode_table(
        builder._qli_metadata,
        req.cache_seq_lens,
        common.query_start_loc,
        req.compress_ratio,
        candidate_blocks,
        candidate_block_size,
        residual,
    ):
        return None
    batch_meta = builder.common_v41_batch_metadata
    if builder._device_metadata_in_graph and builder._device_metadata_enabled:
        table = get_or_build_qli_table(
            builder._qli_metadata.device,
            req.compress_ratio,
            builder._device_backend.quant_lightning_indexer_metadata,
            cache_owner=builder,
        )
        if table is not None:
            batch_meta.setdefault("qli:decode_table_inputs", {})[req.compress_ratio] = (
                builder._qli_metadata,
                table,
                common.query_start_loc,
                req.cache_seq_lens,
                residual,
                None,
            )

    def _try_copy() -> bool:
        sub = get_device_metadata_submission()
        if sub is not None and batch_meta.get("qli:decode_table_submission") is sub:
            return True
        return try_copy_qli_plan(
            builder._qli_metadata,
            req.compress_ratio,
            builder._device_backend.quant_lightning_indexer_metadata,
            common.query_start_loc,
            req.cache_seq_lens,
            residual,
            cache_owner=builder,
        )

    return _try_copy
