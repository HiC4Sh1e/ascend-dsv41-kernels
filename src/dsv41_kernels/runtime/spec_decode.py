# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeGuard, cast

import torch

from dsv41_kernels.spec_decode import (
    DraftStage,
    collapse_with_aux,
    post_collapse_hc,
    prepare_markov_weights_cached,
    restore_draft_cache,
    run_tp8_dspark_markov_chain,
    run_tp8_verify_and_sample,
    try_project_draft_context,
    try_store_draft_context_kv,
    try_tp8_lmhead_projection,
    try_tp8_mix_lmhead_projection,
)
from dsv41_kernels.spec_decode import run_opt41_draft_staging as stage_draft
from dsv41_kernels.spec_decode import run_opt41_target_staging as stage_target
from dsv41_kernels.spec_decode.markov import _prepare_markov

from .contracts import (
    BatchView,
    BufferView,
    CompiledDraftOwner,
    DecodeShape,
    DeferredTail,
    DraftAttentionView,
    DraftOwner,
    DraftStepPlan,
    LogitsView,
    MetadataBuilderView,
    NormView,
    RequestView,
    RunnerStateView,
    npu,
    verify_draft_attention,
)


@dataclass(frozen=True, slots=True)
class SamplingHooks:
    shape: DecodeShape
    window: Callable[[torch.Tensor], Any]
    lmhead_ok: Callable[[object, object], bool]
    draft_owner: Callable[[object], DraftOwner | None]
    rope: Callable[..., tuple]
    output: Callable[..., object]
    single_batch: Callable[[BatchView], bool]
    full_mode: Any
    vector_cores: int
    pad_slot_id: int
    entropy_verify: bool


def _supports_draft_logits(cache: LogitsView | None, shape: DecodeShape) -> TypeGuard[LogitsView]:
    return (
        cache is not None
        and cache.row_mapping is None
        and cache.values.dtype == torch.bfloat16
        and cache.values.shape[1:] == (shape.draft_rows, 129280)
    )


@dataclass(frozen=True)
class CachedDecodeIndices:
    idx_mapping: torch.Tensor
    cu_num_logits: torch.Tensor
    expanded_idx_mapping: torch.Tensor
    expanded_local_pos: torch.Tensor
    query_start_loc: torch.Tensor


@dataclass
class ActiveDecodeStep:
    batch: BatchView
    slot: int
    num_spec_tokens: int
    aux_hidden_states: list[torch.Tensor] | None = None
    counts: tuple[torch.Tensor, torch.Tensor] | None = None
    staged_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def prepare_indices(
    cache: dict[int, CachedDecodeIndices], slot: int, mapping_np, r: RunnerStateView, shape: DecodeShape
):
    """One blocking host copy per request slot, bounded by runner capacity."""
    if slot not in cache:
        mapping = torch.from_numpy(mapping_np).to(r.device, copy=True)
        query = torch.full_like(r.input_buffers.query_start_loc, shape.target_rows)
        query[0].zero_()
        positions = torch.arange(shape.target_rows, device=r.device, dtype=torch.int32)
        cache[slot] = CachedDecodeIndices(mapping, query[:2], mapping.repeat(shape.target_rows), positions, query)
    cached = cache[slot]
    logits = try_stage_target(r.input_buffers, r.req_states, cached.idx_mapping)
    if logits is None:
        return None
    r.input_buffers.query_start_loc.copy_(cached.query_start_loc)
    return cached, logits


def try_stage_target(buffers: BufferView, states: RequestView, mapping: torch.Tensor):
    return stage_target(
        mapping,
        states.num_computed_tokens.gpu,
        states.last_sampled_tokens,
        states.draft_tokens,
        states.prefill_len.gpu,
        buffers.positions,
        buffers.seq_lens,
        buffers.input_ids,
        buffers.is_padding,
    )


def _build_draft_stage(hooks: SamplingHooks, runner: RunnerStateView, aux: list[torch.Tensor] | None):
    draft = runner.speculator
    if (
        draft.num_speculative_steps != hooks.shape.num_spec
        or not 1 <= draft.max_num_reqs <= 7
        or not hooks.shape.num_spec + 1 <= draft.max_num_tokens <= 2048
        or draft.temperature is None
        or draft.seeds is None
        or draft._aux_staging is None
        or aux is None
        or len(aux) != 3
        or len(draft.draft_kv_cache_group_ids) != 1
        or runner.sampler.penalties_state.output_bin_counts is None
    ):
        return None

    states, gid, query = runner.req_states, draft.draft_kv_cache_group_ids[0], draft.input_buffers
    group, page = draft.attn_groups[gid][0], draft.block_tables.block_sizes[gid]
    return DraftStage(
        computed=states.num_computed_tokens.gpu,
        last=states.last_sampled_tokens,
        bins=runner.sampler.penalties_state.output_bin_counts,
        history=states.all_token_ids.gpu,
        total=states.total_len.gpu,
        next_prefill=states.next_prefill_tokens,
        temperature=runner.sampler.sampling_states.temperature.gpu,
        block_table=draft.block_tables.input_block_tables[gid],
        aux=(aux[0][: hooks.shape.target_rows], aux[1][: hooks.shape.target_rows], aux[2][: hooks.shape.target_rows]),
        query_ids=query.input_ids,
        query_pos=query.positions,
        query_start=query.query_start_loc,
        query_lens=query.seq_lens,
        query_slots=draft.block_tables.slot_mappings[gid],
        query_padding=query.is_padding,
        context_pos=draft.context_positions,
        context_slots=draft._context_slot_mappings[0],
        sample_idx=draft.sample_indices,
        sample_pos=draft.sample_pos,
        sample_req=draft.sample_idx_mapping,
        out_temp=draft.temperature,
        out_seeds=draft.seeds,
        staging=draft._aux_staging,
        mask_id=draft.parallel_drafting_token_id,
        page_size=page,
        block_stride=group.kernel_block_stride * group.kernel_block_size if group.kernel_block_stride else page,
        max_len=draft.max_model_len,
        max_reqs=draft.max_num_reqs,
        max_tokens=draft.max_num_tokens,
        pad_slot_id=hooks.pad_slot_id,
    )


def try_stage_draft(
    hooks: SamplingHooks,
    runner: RunnerStateView,
    batch: BatchView,
    aux: list[torch.Tensor],
    sampled,
    num_sampled,
    num_rejected,
) -> bool:
    stage = _build_draft_stage(hooks, runner, aux)
    if stage is None:
        return False

    stage_draft(
        batch.idx_mapping,
        sampled,
        num_sampled,
        num_rejected,
        runner.sampler.sampling_states.seeds.gpu,
        batch.positions,
        stage=stage,
    )
    return True


class LowLatencyDSparkController:
    """Cohesive helper owned by ``AscendDSparkSpeculator`` for TP8 low-latency drafting."""

    def __init__(self, speculator: DraftAttentionView, hooks: SamplingHooks) -> None:
        self.hooks = hooks
        self.speculator = speculator
        self.sharded_vocab_cache: Any | None = None
        self.sharded_cache_ctx: Any | None = None
        self._prepared_markov: tuple[torch.Tensor, torch.Tensor] | None = None
        self._markov_meta: torch.Tensor | None = None
        self._markov_noise: torch.Tensor | None = None

    def verify_attention(self) -> None:
        verify_draft_attention(self.speculator)

    def bind_draft_cache(self, runner: RunnerStateView) -> None:
        spec = self.speculator
        cache = spec.draft_logits
        if (
            runner.batch_sharder is None
            and spec._sharded_sequential_comm is None
            and _supports_draft_logits(cache, self.hooks.shape)
            and cache.values.is_contiguous()
        ):
            self.sharded_vocab_cache = cache

    def restore_draft_rows(self, batch: BatchView) -> None:
        spec = self.speculator
        if (
            self.sharded_cache_ctx is not None
            and batch.num_draft_tokens
            and self.sharded_vocab_cache is not None
            and spec.draft_logits is self.sharded_vocab_cache
        ):
            restore_draft_cache(spec.draft_logits.values, batch.idx_mapping, self.sharded_cache_ctx)

    def _is_single_anchor(self, num_reqs: int) -> bool:
        spec = self.speculator
        return (
            num_reqs == self.hooks.shape.max_reqs
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and spec.sample_from_anchor is True
            and spec.num_query_per_req == spec.num_speculative_steps == self.hooks.shape.draft_rows
            and not spec.context_kv_only
        )

    def _plain_markov_ok(self, num_reqs: int) -> bool:
        s = self.speculator
        return (
            self._is_single_anchor(num_reqs)
            and s._draft_topk is None
            and s._sharded_sequential_comm is None
            and s._d2t_scatter_index is None
            and s.draft_watermarker is None
            and s.acceptance_estimator is None
            and not s.use_fp64_gumbel
        )

    def try_prepare_graph_forward(self, num_reqs: int, attn_metadata: Any) -> bool:
        spec = self.speculator
        owner = (
            self.hooks.draft_owner(spec.model)
            if (
                self._is_single_anchor(num_reqs)
                and spec._aux_staging is not None
                and spec._layer_group_idx is not None
                and len(spec._layer_group_idx) == 3
                and spec._num_graph_context_tokens(num_reqs) == self.hooks.shape.target_rows
            )
            else None
        )
        if owner is None:
            return False

        model = owner.model
        layers = [layer.self_attn for layer in model.layers.values()]
        if len(layers) != 3 or model.num_dspark_layers != 3:
            return False
        assert spec._aux_staging is not None and spec._layer_group_idx is not None
        fc, aux = model.main_proj, spec._aux_staging[: self.hooks.shape.target_rows]
        fc_ctx = (
            self.hooks.window(
                aux.view(-1)[: self.hooks.shape.target_rows * 640].view(self.hooks.shape.target_rows, 640)
            )
            if aux.numel() >= self.hooks.shape.target_rows * 640
            else None
        )
        kv = try_project_draft_context(
            aux,
            spec.hidden_states[: self.hooks.shape.target_rows],
            model.main_norm.weight,
            model.main_norm.variance_epsilon,
            model.context_wkv_proj.weight,
            model.context_wkv_proj.weight_scale,
            fc_tensors=(fc.weight, fc.weight_scale) if fc_ctx is not None else None,
            fc_ctx=fc_ctx,
            fc_owner=fc,
            fallback_proj=fc,
        )
        if kv is None:
            return False
        spec.prepare_context_anchor(num_reqs, spec.target_input_buffers.query_start_loc, spec._num_rejected)
        positions = spec.context_positions[: self.hooks.shape.target_rows]
        slots = tuple(spec._context_slot_mappings[idx][: self.hooks.shape.target_rows] for idx in spec._layer_group_idx)
        first = layers[0].rotary_emb
        if not try_store_draft_context_kv(
            kv,
            positions,
            slots,
            tuple(a.kv_norm.weight for a in layers),
            tuple(a.dsa_attn.swa_cache_layer.kv_cache for a in layers),
            first.full_rope_cos,
            first.full_rope_sin,
            vector_cores=self.hooks.vector_cores,
        ):
            rope = self.hooks.rope(positions, layer_names=[a.rotary_emb.layername for a in layers])
            for a, rows, mapping in zip(layers, kv.unbind(1), slots, strict=True):
                model._store_standard_swa_kv(model._project_shared_kv(rows, positions, a, rope=rope), mapping, a)
        if attn_metadata is not None and spec.supports_decode_metadata_update:
            spec._update_draft_decode_metadata(attn_metadata, num_reqs)
        return True

    def _ensure_markov_buffers(self, device: torch.device):
        if self._markov_meta is not None:
            return self._markov_meta, self._markov_noise
        if npu().is_current_stream_capturing():
            return None
        self._markov_meta = torch.empty(8, dtype=torch.int32, device=device)
        self._markov_noise = torch.empty((self.hooks.shape.draft_rows, 16160), dtype=torch.float32, device=device)
        return self._markov_meta, self._markov_noise

    def _can_fuse_markov_prep(self, num_reqs: int) -> bool:
        s, cache = self.speculator, self.speculator.draft_logits
        return (
            self._plain_markov_ok(num_reqs)
            and _supports_draft_logits(cache, self.hooks.shape)
            and s.temperature is not None
            and s.seeds is not None
        )

    @contextmanager
    def markov_prep_scope(self, num_reqs: int, batch_desc: Any):
        self._prepared_markov = None
        plan = DraftStepPlan(batch_desc.cg_mode == self.hooks.full_mode)
        builders: list[MetadataBuilderView] = []
        spec, armed = self.speculator, None
        try:
            is_full = batch_desc.cg_mode == self.hooks.full_mode
            for gl in spec.attn_groups:
                for g in gl if isinstance(gl, (list, tuple)) else (gl,):
                    b = g.get_metadata_builder(0)
                    b.set_draft_step_plan(plan)
                    builders.append(b)
            if batch_desc.num_tokens == self.hooks.shape.draft_rows and self._can_fuse_markov_prep(num_reqs):
                ctx = self.hooks.window(spec.hidden_states[: self.hooks.shape.draft_rows])
                bufs = self._ensure_markov_buffers(spec.hidden_states.device) if ctx is not None else None
                if is_full and ctx is not None and bufs is not None:
                    assert spec.draft_logits is not None and spec.temperature is not None and spec.seeds is not None
                    armed = (
                        spec.sample_idx_mapping[: self.hooks.shape.draft_rows],
                        spec.sample_pos[: self.hooks.shape.draft_rows],
                        spec.input_buffers.input_ids[:1],
                        spec.temperature,
                        spec.seeds,
                        ctx.rank,
                        spec.draft_logits.values.shape[0],
                        bufs[0],
                        bufs[1],
                    )
                    plan.markov = armed
            yield
        finally:
            for b in builders:
                b.set_draft_step_plan(None)
        if plan.prepared and self._markov_meta is not None and self._markov_noise is not None:
            self._prepared_markov = (self._markov_meta, self._markov_noise)
        elif armed is not None and not npu().is_current_stream_capturing():
            idx_m, s_pos, prev_tok, temps, seeds, rank, nrow, m_meta, m_noise = armed
            _prepare_markov(
                idx_m,
                s_pos,
                prev_tok,
                temps,
                seeds,
                None,
                m_meta,
                m_noise,
                rank,
                min(nrow, temps.numel(), seeds.numel()),
                nrow,
            )
            self._prepared_markov = (m_meta, m_noise)

    @contextmanager
    def run_model_scope(self, num_tokens: int, cg_mode: Any):
        owner = None
        if (
            num_tokens == self.hooks.shape.draft_rows
            and cg_mode == self.hooks.full_mode
            and self._is_single_anchor(self.hooks.shape.max_reqs)
        ):
            cand = self.hooks.draft_owner(self.speculator.model)
            if cand is not None and getattr(cand, "do_not_compile", None) is False and cand.model.tp8_draft_embedding:
                owner = cast(CompiledDraftOwner, cand)
        defer = num_tokens == self.hooks.shape.draft_rows and self._plain_markov_ok(self.hooks.shape.max_reqs)
        defer_owner = owner if owner is not None else (self.hooks.draft_owner(self.speculator.model) if defer else None)
        if owner is not None:
            owner.do_not_compile = True
        if defer_owner is not None:
            defer_owner.model._specialized_decoder.pending_tail = None
            defer_owner.model._specialized_decoder.defer_tail = defer
        try:
            yield
        except BaseException:
            if defer_owner is not None:
                defer_owner.model._specialized_decoder.pending_tail = None
            raise
        finally:
            if defer_owner is not None:
                defer_owner.model._specialized_decoder.defer_tail = False
            if owner is not None:
                owner.do_not_compile = False

    def try_sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        owner = self.hooks.draft_owner(self.speculator.model)
        decoder = owner.model._specialized_decoder if owner is not None else None
        tail = decoder.pending_tail if decoder is not None else None
        if decoder is not None:
            decoder.pending_tail = None
        if self._try_sequential(num_reqs, head_hidden, owner, tail):
            return True
        if tail is not None:
            restored = post_collapse_hc(*tail.operands, vector_cores=self.hooks.vector_cores)
            if restored is None:
                raise RuntimeError("Cannot materialize deferred draft tail")
            head_hidden.copy_(restored)
        return False

    def _try_sequential(
        self, num_reqs: int, head_hidden: torch.Tensor, owner: DraftOwner | None, deferred: DeferredTail | None
    ) -> bool:
        spec = self.speculator
        if not (
            self._plain_markov_ok(num_reqs)
            and head_hidden.shape == (self.hooks.shape.draft_rows, 5120)
            and head_hidden.dtype == torch.bfloat16
        ):
            return False

        ctx = self.hooks.window(head_hidden) if owner is not None else None
        if owner is None or ctx is None or not self.hooks.lmhead_ok(owner.logits_processor, owner.lm_head):
            return False
        head = owner.model.markov_head
        weights = prepare_markov_weights_cached(
            head.markov_w1.weight, head.markov_w2.weight, ctx.rank, head_hidden.device, cache_owner=head
        )
        if weights is None:
            return False

        projected = None
        if deferred is not None:
            dx, dres, dpost, dcomb, dpre = deferred.operands
            mix_res = try_tp8_mix_lmhead_projection(
                dx,
                dres,
                dpost,
                dcomb,
                dpre,
                owner.model.norm.weight,
                float(owner.model.norm.variance_epsilon),
                owner.lm_head.weight,
                cache_owner=owner.lm_head,
            )
            if mix_res is not None:
                projected = (mix_res[0], mix_res[1])
            else:
                collapsed = post_collapse_hc(dx, dres, dpost, dcomb, dpre, vector_cores=self.hooks.vector_cores)
                if collapsed is None:
                    return False
                head_hidden = collapsed
        if projected is None:
            projected = try_tp8_lmhead_projection(
                owner.model.norm(head_hidden),
                owner.lm_head.weight,
                gather=False,
                greedy=False,
                ubmem_ctx=None,
                cache_owner=owner.lm_head,
            )
        if projected is None:
            return False

        cache = spec.draft_logits
        sharded = cache is not None and self.sharded_vocab_cache is cache
        prepared, self._prepared_markov = self._prepared_markov, None
        if prepared is None and self._can_fuse_markov_prep(num_reqs) and npu().is_current_stream_capturing():
            prepared = self._ensure_markov_buffers(head_hidden.device)
        embeds = run_tp8_dspark_markov_chain(
            projected[0],
            *weights,
            spec.sample_idx_mapping[: self.hooks.shape.draft_rows],
            spec.sample_pos[: self.hooks.shape.draft_rows],
            spec.input_buffers.input_ids[:1],
            spec.draft_tokens[0, : self.hooks.shape.draft_rows],
            ctx,
            draft_logits=cache.values if cache is not None else None,
            temperature=spec.temperature if cache is not None else None,
            seeds=spec.seeds if cache is not None else None,
            sharded=sharded,
            prepared=prepared
            if (cache is not None and spec.temperature is not None and spec.seeds is not None)
            else None,
        )
        if sharded:
            self.sharded_cache_ctx = ctx
        if embeds is not None:
            confidence = spec._confidence(head_hidden, embeds, spec.draft_tokens[:1].shape)
            if confidence is not None:
                spec.draft_token_confidence_probs[:1] = confidence
        return True


def try_tp8_sample(
    hooks: SamplingHooks,
    runner: RunnerStateView,
    hidden_states: torch.Tensor,
    batch: BatchView,
    grammar_output: Any,
    *,
    step: ActiveDecodeStep | None = None,
    deferred: DeferredTail | None = None,
):
    """Verify one 6-row target group via sharded MIX BF16 LMHead + UbMem."""
    if (
        step is None
        or step.batch is not batch
        or grammar_output is not None
        or not hooks.single_batch(batch)
        or batch.num_draft_tokens != hooks.shape.num_spec
        or hidden_states.shape != (hooks.shape.target_rows, 5120)
        or hidden_states.dtype != torch.bfloat16
        or batch.logits_indices.shape != (hooks.shape.target_rows,)
        or step.slot != batch.idx_mapping_np[0]
    ):
        return None
    rej = runner.rejection_sampler
    if (
        runner.masked_token_ids is not None
        or rej is None
        or rej.synthetic_conditional_rates is not None
        or rej.use_block_verification
        or rej.fly_window_size
        or rej.watermark_key is not None
        or rej.num_speculative_steps != hooks.shape.num_spec
        or npu().is_current_stream_capturing()
    ):
        return None
    sampler = rej.sampler
    if (
        sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.use_fp64_gumbel
        or sampler.trace_replay_state is not None
        or sampler.needs_logits_processing[step.slot]
        or sampler.get_logprobs_dims(batch.idx_mapping_np) is not None
        or hooks.entropy_verify is not False
    ):
        return None
    temperature = sampler.sampling_states.temperature.np[step.slot]
    if temperature not in (0.0, 1.0):
        return None
    greedy = bool(temperature == 0.0)
    cache = seeds = None
    if not greedy:
        draft = runner.speculator.draft_logits
        if not _supports_draft_logits(draft, hooks.shape) or step.slot >= draft.values.shape[0]:
            return None
        cache, seeds = draft.values, sampler.sampling_states.seeds.gpu

    model = getattr(runner.model_state.model, "language_model", runner.model_state.model)
    ctx = hooks.window(hidden_states)
    if ctx is None or not hooks.lmhead_ok(model.logits_processor, model.lm_head):
        return None
    if deferred is not None:
        dx, dres, dpost, dcomb, dpre = deferred.operands
        mix_res = try_tp8_mix_lmhead_projection(
            dx,
            dres,
            dpost,
            dcomb,
            dpre,
            model.model.norm.weight,
            float(model.model.norm.variance_epsilon),
            model.lm_head.weight,
            aux_inputs=deferred.aux_in,
            aux_outputs=deferred.aux_out,
            replay_cache=deferred.replay_cache,
            greedy=greedy,
            cache_owner=model.lm_head,
        )
        projected = (mix_res[0], mix_res[1]) if mix_res is not None else None
    else:
        projected = try_tp8_lmhead_projection(
            hidden_states, model.lm_head.weight, gather=False, greedy=greedy, ubmem_ctx=None, cache_owner=model.lm_head
        )
    if projected is None:
        return None
    shard, pairs = projected
    table, cu = runner.req_states.draft_tokens, batch.cu_num_logits
    stage = None
    if not greedy and step.aux_hidden_states is not None and table.dtype == torch.int64 and cu.dtype == torch.int32:
        cand = _build_draft_stage(hooks, runner, step.aux_hidden_states)
        if cand is not None and (cand.max_reqs, cand.max_tokens, cand.pad_slot_id) == (4, 2048, -1) and cand.max_len > 0:
            stage = cand
    res = run_tp8_verify_and_sample(
        shard,
        batch.idx_mapping,
        batch.input_ids,
        batch.positions,
        batch.logits_indices,
        batch.expanded_local_pos,
        sampler.req_states.prefill_len.gpu,
        batch.seq_lens,
        ubmem_ctx=ctx,
        greedy=greedy,
        cache=cache,
        seeds=seeds,
        table=table,
        cu=cu,
        pairs=pairs,
        stage=stage,
    )
    if res is None:
        return None
    if res.num_drafted is not None and res.num_verified is not None:
        step.counts = (res.num_drafted, res.num_verified)
    if res.staged is True:
        step.staged_buffers = (res.sampled_token_ids, res.num_sampled, res.num_rejected)
    return hooks.output(
        sampled_token_ids=res.sampled_token_ids,
        num_sampled=res.num_sampled,
        num_rejected=res.num_rejected,
        logprobs_tensors=None,
        num_nans=None,
    )


def resolve_deferred_tail(tail: DeferredTail | None, hidden: torch.Tensor, norm: NormView, vector_cores: int) -> None:
    """Materialize a captured tail before the ordinary sampler reads its outputs."""
    if tail is None:
        return
    if tail.aux_in is None and tail.aux_out is None:
        # Resident Verify has already published its three auxiliary rows.
        collapsed = (tail.pre.unsqueeze(-1) * tail.res.float()).sum(1).to(tail.res.dtype)
        hidden.copy_(norm(collapsed))
        return
    if tail.aux_in is None or tail.aux_out is None:
        raise RuntimeError("Captured target tail requires three auxiliary inputs and outputs")
    result = collapse_with_aux(*tail.operands, tail.aux_in, vector_cores=vector_cores)
    if result is None:
        raise RuntimeError("Cannot materialize captured target tail")
    for dst, src in zip(tail.aux_out, result[1], strict=True):
        dst.copy_(src)
    hidden.copy_(norm(result[0]))
