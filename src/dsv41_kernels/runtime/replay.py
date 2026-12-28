# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import Any

from dsv41_kernels import attention

from .contracts import DecodeShape


class DecodeMetadataReplay:
    """Caches one worker's compatible single-request T=6 metadata layout for device replay."""

    def __init__(self, shape: DecodeShape, overlap: Callable, rope: Callable):
        self.overlap, self.rope, self.shape = overlap, rope, shape
        self.required = (
            ("full_graph_mode", True),
            ("num_reqs", shape.max_reqs),
            ("num_actual_reqs", shape.max_reqs),
            ("num_tokens", shape.target_rows),
            ("num_actual_tokens", shape.target_rows),
            ("num_input_tokens", shape.target_rows),
            ("max_query_len", shape.target_rows),
        )

    key: Any
    metadata: dict[str, Any] | None = None
    _args: tuple[Any, ...]
    _options: dict[str, Any]
    _FORBIDDEN = ("for_cudagraph_capture", "offload_dummy", "copy_sfa_restore_tails", "draft_layer_names")
    _ABSENT = (
        "pcp_context",
        "dcp_local_seq_lens",
        "model_specific_attn_metadata",
        "common_metadata_callback",
        "pre_step_metadata_callback",
        "req_ids_tensor",
        "token_to_req",
        "req_topk_buffer_slots",
        "req_topk_buffer_active",
        "req_topk_buffer_stable_prefixes",
        "copy_sfa_draft_index",
    )

    def new_plan(self, key):
        plan = copy(self)
        plan.key = key
        plan.metadata = None
        return plan

    def key_for(self, inputs: dict[str, Any]):
        if (
            inputs.get("causal", True) is not True
            or inputs.get("draft_index", 0) != 0
            or any(inputs.get(k) != v for k, v in self.required)
            or any(inputs.get(k) for k in self._FORBIDDEN)
            or any(inputs.get(k) is not None for k in self._ABSENT)
        ):
            return None

        pos, query, seq = inputs.get("positions"), inputs["query_start_loc_gpu"], inputs["seq_lens"]
        if pos is None or not attention.validate_opt41_replay_key_tensors(
            inputs.get("is_prefilling"), inputs["query_start_loc_cpu"], pos, query, seq
        ):
            return None
        rows = inputs.get("slot_mapping_rows")
        slots = rows if rows is not None else (inputs["slot_mappings"],)
        tensors = (pos, query, seq, *inputs["block_tables"], *slots)
        return (
            id(inputs["kv_cache_config"]),
            inputs.get("attn_state"),
            inputs["max_seq_len"],
            tuple(tuple(id(g) for g in group) for group in inputs["attn_groups"]),
            tuple((t.data_ptr(), t.dtype, t.shape, t.stride()) for t in tensors),
        )

    def bind(self, metadata, groups, shared, tables, jobs, positions, query, seq) -> None:

        if "batch" not in shared or not jobs or self.overlap(jobs):
            return
        window, ring_candidates = None, []
        for gid, group in enumerate(groups):
            for entry in group:
                b = entry.get_metadata_builder(0)
                if not hasattr(b, "replay_descriptor") or (info := b.replay_descriptor()) is None:
                    return
                kind, size, source_rope = info
                if kind == "swa":
                    views = shared.get(f"a5-causal-swa:w{size}")
                    if views is None or (window is not None and size != window[0]):
                        return
                    window = (size, views[0], views[1])
                if kind == "compressor_state" and entry.layer_names:
                    meta = metadata.get(entry.layer_names[0])
                    if meta is not None and meta.c2_ring_metadata is not None:
                        if source_rope is None:
                            return
                        ring_candidates.append(
                            (
                                tables[gid],
                                meta.block_table,
                                *source_rope,
                                meta.c2_ring_metadata,
                                meta.c2_complete_mask,
                                meta.c2_source_positions,
                                meta.c2_source_cos,
                                meta.c2_source_sin,
                            )
                        )
        rope_res = self.rope(self.shape.target_rows) if "rope" in shared else (None, None, None)
        if rope_res is None:
            return
        built = attention.build_opt41_replay_plan(
            seq,
            shared["batch"]["seq_lens"],
            shared.get("lengths:c2"),
            window,
            ring_candidates,
            rope_res[1],
            rope_res[2],
            jobs,
            positions,
            query,
        )
        if built is not None:
            self._args, self._options, self.metadata = built[0], built[1], metadata

    def replay(self) -> dict[str, Any]:
        assert self.metadata is not None
        attention.run_opt41_attn_meta(*self._args, **self._options)
        return self.metadata
