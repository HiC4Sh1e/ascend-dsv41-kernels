# SPDX-License-Identifier: Apache-2.0
"""Structural adapter ABI. Validate the object graph at its two construction boundaries."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import Tensor

FRAMEWORK_CONTRACT = 2


def npu() -> Any:
    """Resolve the backend registered by torch-npu only when a device call is needed."""
    backend = vars(torch).get("npu")
    if backend is None:
        raise RuntimeError("torch-npu is not registered")
    return backend


class DecodeShape(Protocol):
    max_reqs: int
    num_spec: int
    target_rows: int
    draft_rows: int


@dataclass(frozen=True, slots=True)
class DecodeConsts:
    shape: DecodeShape
    vector_cores: int
    image_base: int
    image_count: int


@dataclass(slots=True)
class DraftStepPlan:
    full_graph: bool
    markov: tuple[Any, ...] | None = None
    prepared: bool = False


@dataclass(frozen=True, slots=True)
class DeferredTail:
    x: Tensor
    res: Tensor
    post: Tensor
    comb: Tensor
    pre: Tensor
    aux_in: tuple[Tensor, Tensor, Tensor] | None = None
    aux_out: tuple[Tensor, Tensor, Tensor] | None = None
    replay_cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def operands(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.x, self.res, self.post, self.comb, self.pre


class WeightView(Protocol):
    weight: Tensor


class NormView(WeightView, Protocol):
    variance_epsilon: float

    def __call__(self, hidden: Tensor) -> Tensor: ...


class AttentionView(Protocol):
    attn_sink: Tensor
    v41_layer_name: str
    rotary_emb: Any
    v41_impl: Any
    dsa_attn: Any
    kv_norm: NormView
    shared_state: Any
    wo_a: Any
    wo_b: Any
    softmax_scale: float
    q_norm: NormView
    n_local_heads: int
    head_dim: int
    nope_head_dim: int
    packed_cache_ops: Any
    compressor: Any
    indexer: Any
    role: Any


class SourceAttentionView(AttentionView, Protocol):
    long_kv_cache: Any


class DecoderLayerView(Protocol):
    def __call__(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]: ...

    layer_idx: int
    self_attn: AttentionView
    mlp: Any
    engram: Any
    hc_attn_fn: Tensor
    hc_attn_scale: Tensor
    hc_attn_base: Tensor
    hc_ffn_fn: Tensor
    hc_ffn_scale: Tensor
    hc_ffn_base: Tensor
    hc_eps: float
    norm_eps: float
    input_layernorm: WeightView
    post_attention_layernorm: WeightView
    hc_post: Callable[..., Tensor]
    hc_collapse: Callable[..., Tensor]


class DecoderView(Protocol):
    pending_tail: DeferredTail | None
    defer_tail: bool


class EngramHashView(Protocol):
    ensure_cache: Callable[[], bool]
    token_map: Tensor
    multipliers: Tensor
    primes: Tensor
    offsets: Tensor
    pad_id: int


class EncoderView(Protocol):
    is_realtime: bool
    inputs_embeds: Tensor


class EngramStateView(Protocol):
    model: Any
    _cg_mode: Any
    supports_mm_inputs: bool
    prompt_embeds_state: object | None
    max_num_reqs: int

    @property
    def encoder_runner(self) -> EncoderView: ...


class TargetModelView(Protocol):
    engram_hash: EngramHashView | None
    layers: Sequence[DecoderLayerView]
    _specialized_decoder: DecoderView
    _mtp_hidden_buffer: Tensor | None
    start_layer: int
    end_layer: int
    decoder_replay_layers: Any
    embed_input_ids: Callable[[Tensor], Tensor]
    prepare_engram: Callable[..., Any]
    shared_attention_state: Any
    hc_mult: int
    config: Any
    aux_hidden_state_layers: tuple[int, ...]
    engram_rotated: bool
    engram_rotation: Any
    norm: NormView
    tp8_target_embedding: bool
    embed_tokens: WeightView


class DraftModelView(Protocol):
    layers: Mapping[str, DecoderLayerView]
    _specialized_decoder: DecoderView
    use_sequence_parallel_moe: bool
    tp8_draft_embedding: bool
    config: Any
    embed_tokens: WeightView
    num_dspark_layers: int
    main_proj: Any
    main_norm: NormView
    context_wkv_proj: Any
    _store_standard_swa_kv: Callable[..., None]
    _project_shared_kv: Callable[..., Tensor]
    norm: NormView
    markov_head: Any


class DraftOwner(Protocol):
    model: DraftModelView
    logits_processor: Any
    lm_head: WeightView


class CompiledDraftOwner(DraftOwner, Protocol):
    """Only decorated draft models expose the compilation bypass."""

    do_not_compile: bool


class BufferView(Protocol):
    positions: Tensor
    seq_lens: Tensor
    input_ids: Tensor
    is_padding: Tensor
    query_start_loc: Tensor


class BatchView(BufferView, Protocol):
    idx_mapping: Tensor
    idx_mapping_np: Any
    cu_num_logits: Tensor
    num_draft_tokens: int
    expanded_local_pos: Tensor
    logits_indices: Tensor
    num_tokens: int
    num_reqs: int


class DeviceRows(Protocol):
    gpu: Tensor


class RequestView(Protocol):
    num_computed_tokens: DeviceRows
    last_sampled_tokens: Tensor
    draft_tokens: Tensor
    prefill_len: DeviceRows
    all_token_ids: DeviceRows
    total_len: DeviceRows
    next_prefill_tokens: Tensor


class LogitsView(Protocol):
    row_mapping: Tensor | None
    values: Tensor


class DraftSpeculatorView(Protocol):
    model: DraftOwner
    _aux_staging: Tensor | None
    _sharded_sequential_comm: object | None
    _draft_topk: int | None
    _d2t_scatter_index: Tensor | None
    _num_rejected: Tensor | None
    _confidence: Callable[..., Tensor | None]
    _num_graph_context_tokens: Callable[[int], int]
    _update_draft_decode_metadata: Callable[..., None]
    prepare_context_anchor: Callable[..., None]
    num_speculative_steps: int
    num_query_per_req: int
    hidden_states: Tensor
    draft_logits: LogitsView | None
    context_positions: Tensor
    sample_from_anchor: bool
    context_kv_only: bool
    draft_watermarker: object | None
    acceptance_estimator: object | None
    use_fp64_gumbel: bool
    sample_idx_mapping: Tensor
    sample_pos: Tensor
    sample_indices: Tensor
    temperature: Tensor | None
    seeds: Tensor | None
    draft_tokens: Tensor
    draft_token_confidence_probs: Tensor
    parallel_drafting_token_id: int
    max_model_len: int
    max_num_reqs: int
    max_num_tokens: int
    input_buffers: BufferView
    supports_decode_metadata_update: bool


class BlockTablesView(Protocol):
    input_block_tables: Sequence[Tensor]
    block_sizes: Sequence[int]
    slot_mappings: Tensor


class DraftAttentionView(DraftSpeculatorView, Protocol):
    _context_slot_mappings: Tensor
    _layer_group_idx: list[int] | None
    attn_groups: Sequence[Sequence[Any]]
    draft_kv_cache_group_ids: Sequence[int]
    block_tables: BlockTablesView
    target_input_buffers: BufferView


class MetadataBuilderView(Protocol):
    set_draft_step_plan: Callable[[DraftStepPlan | None], None]
    _uses_a5_packed_cache: bool
    _window_size: int
    _dspark_num_query_per_req: int
    _max_tokens: int
    _dspark_swa_indices: Tensor | None
    _dspark_swa_lengths: Tensor | None
    _packed_slot_replay_views: Any
    _slot_mapping_2d: Tensor
    _flat_slot_mapping: Tensor
    _device_metadata_enabled: bool
    _device_metadata_in_graph: bool
    _a5_smla_metadata: Tensor
    _a5_smla_length_rows: Tensor
    _qli_metadata: Tensor
    _device_backend: Any
    _publish_task: Callable[..., Tensor]
    common_v41_batch_metadata: dict
    common_v41_smla_metadata: dict
    common_v41_metadata: dict


class HostDeviceRows(DeviceRows, Protocol):
    np: Any


class SamplingState(Protocol):
    temperature: HostDeviceRows
    seeds: DeviceRows


class Penalties(Protocol):
    output_bin_counts: Tensor | None


class SamplerView(Protocol):
    penalties_state: Penalties
    sampling_states: SamplingState
    req_states: RequestView
    compute_nans: bool
    return_sampling_mask: bool
    use_fp64_gumbel: bool
    trace_replay_state: object | None
    needs_logits_processing: Sequence[bool]
    get_logprobs_dims: Callable[..., Any]


class RejectionView(Protocol):
    sampler: SamplerView
    synthetic_conditional_rates: object | None
    use_block_verification: bool
    fly_window_size: int
    watermark_key: object | None
    num_speculative_steps: int


class RunnerStateView(Protocol):
    device: Any
    speculator: DraftAttentionView
    sampler: SamplerView
    req_states: RequestView
    input_buffers: BufferView
    rejection_sampler: RejectionView
    model_state: EngramStateView
    masked_token_ids: object | None
    batch_sharder: object | None


def missing(view: type, obj: object, path: str) -> list[str]:
    return [f"{path}.{key}" for key in view.__annotations__ if not hasattr(obj, key)]


def verify_framework_contract(model: TargetModelView, runner: RunnerStateView) -> list[str]:
    errors = missing(TargetModelView, model, "model") + missing(RunnerStateView, runner, "runner")
    state = getattr(runner, "model_state", None)
    if getattr(state, "supports_mm_inputs", False):
        encoder = getattr(state, "encoder_runner", None)
        if encoder is None:
            errors.append("runner.model_state.encoder_runner")
        else:
            errors.extend(missing(EncoderView, encoder, "runner.model_state.encoder_runner"))
    spec = getattr(runner, "speculator", None)
    draft = getattr(spec, "model", None)
    sampler = getattr(runner, "sampler", None)
    for view, obj, path in (
        (EngramStateView, getattr(runner, "model_state", None), "runner.model_state"),
        (DecoderView, getattr(model, "_specialized_decoder", None), "model.decoder"),
        (DraftSpeculatorView, spec, "speculator"),
        (DraftOwner, draft, "draft"),
        (DecoderView, getattr(getattr(draft, "model", None), "_specialized_decoder", None), "draft.decoder"),
        (DraftModelView, getattr(draft, "model", None), "draft.model"),
        (RequestView, getattr(runner, "req_states", None), "runner.req_states"),
        (BufferView, getattr(runner, "input_buffers", None), "runner.input_buffers"),
        (BufferView, getattr(spec, "input_buffers", None), "speculator.input_buffers"),
        (RejectionView, getattr(runner, "rejection_sampler", None), "runner.rejection_sampler"),
        (SamplerView, sampler, "runner.sampler"),
        (Penalties, getattr(sampler, "penalties_state", None), "penalties_state"),
        (SamplingState, getattr(sampler, "sampling_states", None), "sampling_states"),
    ):
        errors.extend(missing(view, obj, path))
    for path, parent, names in (
        (
            "runner.req_states",
            getattr(runner, "req_states", None),
            ("num_computed_tokens", "prefill_len", "all_token_ids", "total_len"),
        ),
        ("sampling_states", getattr(sampler, "sampling_states", None), ("temperature", "seeds")),
    ):
        for name in names:
            errors.extend(missing(DeviceRows, getattr(parent, name, None), f"{path}.{name}"))
    errors.extend(
        missing(
            HostDeviceRows,
            getattr(getattr(sampler, "sampling_states", None), "temperature", None),
            "sampling_states.temperature",
        )
    )
    for i, layer in enumerate(getattr(model, "layers", ())):
        errors.extend(missing(DecoderLayerView, layer, f"model.layers[{i}]"))
        if getattr(getattr(getattr(layer, "self_attn", None), "role", None), "is_kv_source", False):
            errors.extend(missing(SourceAttentionView, layer.self_attn, f"model.layers[{i}].self_attn"))
        errors.extend(missing(AttentionView, getattr(layer, "self_attn", None), f"model.layers[{i}].self_attn"))
    draft_layers = getattr(getattr(draft, "model", None), "layers", {})
    if not callable(getattr(draft_layers, "items", None)):
        return [*errors, "draft.model.layers.items"]
    for key, layer in draft_layers.items():
        errors.extend(missing(DecoderLayerView, layer, f"draft.layers[{key}]"))
    return errors


def verify_draft_attention(spec: DraftAttentionView) -> None:
    errors = missing(DraftAttentionView, spec, "speculator")
    errors += missing(BlockTablesView, getattr(spec, "block_tables", None), "speculator.block_tables")
    for group in getattr(spec, "attn_groups", ()):
        for entry in group:
            builder = entry.get_metadata_builder(0)
            errors += missing(MetadataBuilderView, builder, "builder")
    if errors:
        raise RuntimeError("Incomplete draft attention contract: " + ", ".join(errors))
