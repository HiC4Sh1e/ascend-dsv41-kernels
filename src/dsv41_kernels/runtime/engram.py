# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

from typing import Any

import torch

from dsv41_kernels._internal.owners import cache_for
from dsv41_kernels.engram import (
    gather_lookback,
    lookup_pair,
    project_wkv,
    quantize_rows,
    run_engram_hash,
    run_engram_hash_and_lookup,
    validate_engram_pair_storage,
    validate_engram_wkv_weights,
    validate_six_token_hash_tensors,
)

from .contracts import DecodeShape, EngramStateView, TargetModelView, npu
from .fused_layer import TargetEmbedBootSlot


def pair_storage(tables: tuple[Any, ...], device: torch.device):
    return validate_engram_pair_storage(
        tuple((t.weight, t.weight_scale_inv, t.vocab_end_idx - t.vocab_start_idx) for t in tables), device
    )


def engram_wkv_weights(engram: Any, rows: torch.Tensor):
    if not engram._tp8_wkv or hasattr(engram, "hbm_gate_weight"):
        return None

    return validate_engram_wkv_weights(rows, engram.wkv.weight, engram.wkv.weight_scale)


class TP8DeviceEngramRuntime:
    """Strategy object owned by ``EngramModelState`` for TP8 6-row FULL-graph Engram."""

    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        *,
        shape: DecodeShape,
        tables,
        prefix_caching,
        full_mode,
        gather,
        window,
        graph_inputs: dict[str, torch.Tensor] | None,
    ):
        self.shape = shape
        self.tables = tables
        self.prefix_caching = prefix_caching
        self.full_mode = full_mode
        self.gather = gather
        self.window = window
        self.max_num_reqs = max_num_reqs
        self.device = device
        self.graph_inputs = graph_inputs
        self.projection_stream: torch.Stream | None = None
        self.embed_slot: TargetEmbedBootSlot | None = None

    def finish(self, *, failed: bool) -> None:
        if failed and self.projection_stream is not None:
            npu().current_stream().wait_stream(self.projection_stream)

    def prepare(self, window, tokens, batch=None, states=None, dummy=True):
        graph = self.graph_inputs
        if graph is None or tokens != self.shape.target_rows:
            return None
        if dummy:
            window.fill_(-1)
            for buffer in graph.values():
                buffer.zero_()
        else:
            gather_lookback(
                window,
                batch.idx_mapping,
                states.num_computed_tokens.gpu,
                states.all_token_ids.gpu,
                num_reqs=batch.num_reqs,
                num_tokens=batch.num_tokens,
                query=batch.query_start_loc,
                graph_query=graph["engram_query_start_loc"],
                valid_count=graph["engram_valid_token_count"],
            )
        return dict(graph, lookback_token_ids=window)

    def before_forward(self, model: Any, cg_mode: Any | None, args: tuple, kwargs: dict) -> None:
        graph = self.graph_inputs
        if graph is None or kwargs.get("engram_query_start_loc") is not graph["engram_query_start_loc"]:
            return
        inner = getattr(model, "language_model", model).model
        if cg_mode != self.full_mode:
            kwargs.pop("engram_query_start_loc")
            kwargs.pop("engram_valid_token_count")
            kwargs.update(model.prepare_engram_graph_inputs(self.shape.target_rows))
            # Eager graph warmup must exercise the same projection/gate without mutating static buffers.
            buffers = kwargs["engram_lookups"]
            if all(isinstance(buffers.get(i), torch.Tensor) for i in (1, 14)):
                lookups = {i: rows[: self.shape.target_rows] for i, rows in buffers.items()}
                kwargs.update(engram_lookups=lookups, engram_pending=self._project_pair(inner, lookups))
            return
        lookups, mask = self._lookup_pair(
            inner,
            args[0] if args else kwargs.get("input_ids"),
            args[1] if len(args) > 1 else kwargs.get("positions"),
            kwargs.pop("engram_query_start_loc"),
            kwargs.pop("engram_valid_token_count", None),
            kwargs.get("lookback_token_ids"),
        )
        kwargs.update(engram_lookups=lookups, engram_mask=mask, engram_pending=self._project_pair(inner, lookups))

    def _lookup_pair(self, model: TargetModelView, ids, positions, query, valid, history):
        tables, state = self.tables, model.engram_hash
        if tables is None or ids is None or state is None or not state.ensure_cache():
            raise RuntimeError("TP8 Engram lookup became ineligible during FULL capture.")
        image = model.config.image_token_id
        image_pad = getattr(model.config, "image_pad_token_id", image + 1)
        mask = ids.new_empty((self.shape.target_rows,), dtype=torch.bool)
        storage = pair_storage(tables, ids.device)
        if storage is None or not validate_six_token_hash_tensors(
            ids, positions, query, history, valid, mask, state.token_map, state.multipliers, state.primes, state.offsets
        ):
            raise RuntimeError("TP8 Engram lookup became ineligible during FULL capture.")

        first, second = tables
        shard = dict(start0=first.vocab_start_idx, start1=second.vocab_start_idx, head=first.head_start)
        decoder = getattr(model, "_specialized_decoder", None)
        use_shard = (
            getattr(decoder, "resident", None) is not None
            and not model.engram_rotated
            and model.start_layer == 0
            and model.end_layer == 40
            and model.aux_hidden_state_layers == (37, 38, 39)
        )
        if query.numel() == 5 and npu().is_current_stream_capturing():
            ctx = self.window()
            # Verify exchanges the quantized local heads itself. Gathering
            # BF16 here would serialize ranks before HC boot and page preparation.
            pair = run_engram_hash_and_lookup(
                ids,
                positions,
                query,
                valid,
                history,
                state.token_map,
                state.multipliers,
                state.primes,
                state.offsets,
                mask,
                *storage,
                **shard,
                pad_id=state.pad_id,
                image_id=image,
                image_pad_id=image_pad,
                ubmem_ctx=None if use_shard else ctx,
            )
            if use_shard:
                return {1: pair[0].view(self.shape.target_rows, 768), 14: pair[1].view(self.shape.target_rows, 768)}, mask
            if ctx is not None:
                return {
                    1: pair[0].view(self.shape.target_rows, 6144),
                    14: pair[1].view(self.shape.target_rows, 6144),
                }, mask
            local = torch.cat(pair)
        else:
            hashes = run_engram_hash(
                ids,
                positions,
                query,
                valid,
                history,
                state.token_map,
                state.multipliers,
                state.primes,
                state.offsets,
                mask,
                pad_id=state.pad_id,
                image_id=image,
                image_pad_id=image_pad,
                blocked_mask=False,
            )
            local = lookup_pair(hashes, *storage, **shard)
        if use_shard:
            rows = local.view(2 * self.shape.target_rows, 768)
        else:
            rows = self.gather(local, dim=1).view(2 * self.shape.target_rows, 6144)
        return {1: rows[: self.shape.target_rows], 14: rows[self.shape.target_rows :]}, mask

    def _project_pair(self, model: TargetModelView, lookups: dict[int, torch.Tensor]) -> dict[int, torch.Event] | None:
        # Verify consumes the two unprojected table rows in its own window.
        if hasattr(getattr(model, "_specialized_decoder", None), "resident"):
            return None
        if model.engram_rotated or model.start_layer != 0 or model.end_layer <= 14:
            return None
        weights = {i: engram_wkv_weights(model.layers[i].engram, lookups[i]) for i in (1, 14)}
        if any(v is None for v in weights.values()):
            return None

        main = npu().current_stream()
        if self.projection_stream is None:
            self.projection_stream = npu().Stream(device=lookups[1].device)
        stream = self.projection_stream
        stream.wait_stream(main)
        events, projected = {}, {}
        try:
            with npu().stream(stream):
                for idx, (w, sf) in weights.items():
                    rows = lookups[idx]
                    rows.record_stream(stream)
                    q, s = quantize_rows(rows)
                    shard = project_wkv(q, s, w, sf, packed=False)
                    shard.record_stream(main)
                    projected[idx] = shard
                    events[idx] = npu().Event()
                    events[idx].record(stream)
        except Exception:
            main.wait_stream(stream)
            raise
        lookups.update(projected)
        return events

    def on_dummy_inputs_embeds(
        self, state: EngramStateView, supplied: torch.Tensor, num_tokens: int, input_ids
    ) -> None:
        slot = self.embed_slot
        if slot is not None and slot.active:
            slot.use_table_flag.zero_()
            slot.active = False
        if num_tokens == self.shape.target_rows and slot is not None:
            slot.captured_input_ids_ptr = None
        if (
            num_tokens == self.shape.target_rows
            and input_ids is None
            and state.supports_mm_inputs
            and state.prompt_embeds_state is None
            and not state.encoder_runner.is_realtime
            and state.max_num_reqs > 1
            and not self.prefix_caching
        ):
            inner = getattr(state.model, "language_model", state.model).model
            if inner.tp8_target_embedding and slot is None:
                self.embed_slot = cache_for(inner)["embed"] = TargetEmbedBootSlot(
                    supplied.new_zeros((1,), dtype=torch.int32), supplied.data_ptr()
                )

    def try_prepare_inputs_embeds(
        self, state: EngramStateView, scheduled_encoder_inputs, input_batch
    ) -> torch.Tensor | None:
        slot = self.embed_slot
        if slot is None:
            return None
        use_table = bool(
            state._cg_mode == self.full_mode
            and not input_batch.is_dummy
            and not input_batch.has_prefill
            and not scheduled_encoder_inputs
            and not self.prefix_caching
            and (input_batch.num_reqs, input_batch.num_tokens, input_batch.num_draft_tokens)
            == (self.shape.max_reqs, self.shape.target_rows, self.shape.draft_rows)
            and input_batch.num_computed_tokens_np[0] >= input_batch.prefill_len_np[0]
            and slot.captured_input_ids_ptr == input_batch.input_ids.data_ptr()
            and slot.dummy_embeds_ptr == state.encoder_runner.inputs_embeds.data_ptr()
        )
        if use_table != slot.active:
            slot.use_table_flag.fill_(int(use_table))
            slot.active = use_table
        if not use_table:
            return None
        publish = getattr(state.model, "set_embedding_num_tokens_padded", None)
        if publish is not None:
            publish(self.shape.target_rows)
        return state.encoder_runner.inputs_embeds[: self.shape.target_rows]
