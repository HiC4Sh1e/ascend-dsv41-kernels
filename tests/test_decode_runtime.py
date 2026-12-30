"""CPU regressions for decode startup, per-layer tail dispatch and graph cleanup."""

import weakref
from types import SimpleNamespace as NS

import pytest
import torch

import dsv41_kernels as kernels
from dsv41_kernels import runtime
from dsv41_kernels._internal.owners import cache_for
from dsv41_kernels.runtime import fused_layer, spec_decode
from dsv41_kernels.runtime.contracts import DeferredTail
from dsv41_kernels.runtime.replay import DecodeMetadataReplay


def test_contract_rejects_incompatible_or_incomplete_wheel(monkeypatch):
    report = NS(abi_version="1.0", eligible_950dt_tp8=True)
    monkeypatch.setattr(kernels, "check_compatibility", lambda: report)
    with pytest.raises(RuntimeError, match="ABI"):
        kernels.verify_runtime_contract("1.1")
    monkeypatch.setattr(runtime, "_library", lambda: None)
    with pytest.raises(RuntimeError, match="libdsv41"):
        kernels.verify_runtime_contract("1.0")


@pytest.mark.parametrize("tail", [False, True])
def test_boundary_before_engram_does_not_collapse_early(monkeypatch, tail):
    metadata = NS(swa=NS(num_actual_tokens=6))
    hooks = NS(
        metadata=lambda layer: (None, metadata), cpu_group=lambda: None, save_kv=lambda *args: None, vector_cores=64
    )
    hooks = NS(services=hooks, consts=NS(vector_cores=64, shape=NS(target_rows=6)))
    strategy = fused_layer.FusedDecodeLayerStrategy(hooks, draft=False)
    layer = NS(
        layer_idx=13,
        mlp=NS(tp8_decode_shard=object()),
        hc_post=lambda *args: "residual",
        self_attn=NS(v41_layer_name="L13", dsa_attn=NS(swa_cache_layer=NS(kv_cache=None))),
    )
    state = NS(
        fuse_next_engram_post=False,
        fuse_tail_post_collapse=tail,
        tail_aux=None,
        tail_post_collapsed=False,
        defer_tail_lmhead=False,
    )
    monkeypatch.setattr(strategy, "bind_layer_operands", lambda *args: (None,) * 10)
    monkeypatch.setattr(fused_layer, "_prepare_mla", lambda *args: object())
    y = NS(residual=1, post=2, comb=3, pre=4)
    monkeypatch.setattr(fused_layer, "launch_fused_layer", lambda *args, **kw: (y, None, 5))
    monkeypatch.setattr(fused_layer, "post_collapse_hc", lambda *args, **kw: "collapsed")
    result = strategy.try_forward(layer, None, None, None, None, None, state)
    assert result == ("collapsed" if tail else "residual", 4)
    assert state.tail_post_collapsed is tail


def test_failed_draft_metadata_does_not_leak_capture_state():
    builder = NS(set_draft_step_plan=lambda plan: setattr(builder, "plan", plan))
    spec = NS(attn_groups=[[NS(get_metadata_builder=lambda index: builder)]])
    controller = spec_decode.LowLatencyDSparkController(spec, NS(full_mode="full", shape=NS(draft_rows=5)))
    with (
        pytest.raises(RuntimeError, match="metadata"),
        controller.markov_prep_scope(1, NS(cg_mode="full", num_tokens=1)),
    ):
        assert builder.plan.full_graph
        raise RuntimeError("metadata")
    assert builder.plan is None


def test_framework_contract_rejects_stale_adapter():
    with pytest.raises(RuntimeError, match="framework"):
        kernels.verify_runtime_contract(framework_contract=0)
    errors = runtime.contracts.verify_framework_contract(NS(), NS())
    assert "model.layers" in errors and "runner.speculator" in errors


def test_owner_cache_releases_without_mutating_module():
    owner = torch.nn.Module()
    fields = set(vars(owner))
    payload = torch.ones(2)
    ref = weakref.ref(payload)
    cache_for(owner)["weights"] = payload
    del payload
    assert set(vars(owner)) == fields and cache_for(owner)["weights"] is ref()
    del owner
    assert ref() is None


def test_deferred_fallback_materializes_all_outputs(monkeypatch):
    hidden = torch.zeros(2)
    aux = tuple(torch.zeros(2) for _ in range(3))
    inputs = tuple(torch.full((2,), i + 1.0) for i in range(3))
    tail = DeferredTail(*([torch.ones(2)] * 5), inputs, aux)
    monkeypatch.setattr(spec_decode, "collapse_with_aux", lambda x, *args, **kw: (x + 1, args[-1]))
    spec_decode.resolve_deferred_tail(tail, hidden, lambda x: x * 3, 64)
    torch.testing.assert_close(hidden, torch.full_like(hidden, 6))
    torch.testing.assert_close(aux, inputs)
    monkeypatch.setattr(spec_decode, "collapse_with_aux", lambda *args, **kw: None)
    with pytest.raises(RuntimeError, match="materialize"):
        spec_decode.resolve_deferred_tail(tail, hidden, lambda x: x, 64)


def test_draft_defer_scope_and_fallback(monkeypatch):
    decoder = NS(defer_tail=False, pending_tail=None)
    owner = NS(do_not_compile=False, model=NS(tp8_draft_embedding=True, _specialized_decoder=decoder))
    hooks = NS(shape=NS(draft_rows=5, max_reqs=1), draft_owner=lambda m: owner, full_mode="full", vector_cores=64)
    ctrl = spec_decode.LowLatencyDSparkController(NS(model=owner), hooks)
    monkeypatch.setattr(ctrl, "_is_single_anchor", lambda n: True)
    monkeypatch.setattr(ctrl, "_plain_markov_ok", lambda n: True)
    hidden = torch.zeros(1)
    for fail in (True, False):
        try:
            with ctrl.run_model_scope(5, "full"):
                assert owner.do_not_compile and decoder.defer_tail
                decoder.pending_tail = DeferredTail(*([torch.ones(1)] * 5))
                if fail:
                    raise ValueError
        except ValueError:
            assert fail and decoder.pending_tail is None
        assert not owner.do_not_compile and not decoder.defer_tail
    monkeypatch.setattr(ctrl, "_try_sequential", lambda *args: False)
    monkeypatch.setattr(spec_decode, "post_collapse_hc", lambda x, *args, **kwargs: x * 4)
    assert not ctrl.try_sample_sequential(1, hidden)
    assert decoder.pending_tail is None and hidden.item() == 4


def test_metadata_replay_matches_rebuild(monkeypatch):
    # Keep the real plan builder and packed-slot ABI. Replace device validation and launch only.
    shape = NS(target_rows=6, max_reqs=1)
    replay = DecodeMetadataReplay(shape, lambda jobs: False, None)
    query = torch.tensor([0, 6], dtype=torch.int32)
    pos = torch.arange(6)
    seq = torch.tensor([6], dtype=torch.int32)
    dst = torch.zeros_like(seq)
    job = NS(
        batch_key=lambda: (),
        num_tokens=6,
        num_actual_reqs=1,
        num_actual_tokens=6,
        compress_ratio=1,
        page_size=64,
        slots=torch.arange(6),
        positions=pos,
        query_start_loc=query,
        coordinates=torch.zeros(6, 2, dtype=torch.int32),
        flat_slots=torch.zeros(6, dtype=torch.int32),
        skip_update=False,
    )
    inputs = dict(
        replay.required,
        positions=pos,
        query_start_loc_gpu=query,
        query_start_loc_cpu=query,
        seq_lens=seq,
        block_tables=[],
        slot_mappings=job.slots,
        kv_cache_config=object(),
        attn_groups=[],
        max_seq_len=128,
    )
    metadata = {
        "seq": dst,
        "positions": pos,
        "query": query,
        "slots": job.flat_slots,
        "coordinates": job.coordinates,
        "max_seq_len": 128,
    }
    monkeypatch.setattr(kernels.attention, "validate_opt41_replay_key_tensors", lambda *args: True)

    def launch(src, out, *args, **kw):
        assert kw["num_packed_rows"] == 1 and kw["num_tokens"] == 6
        out.copy_(src)
        job.flat_slots.copy_(job.slots)
        job.coordinates[:, 0] = job.slots // 64
        job.coordinates[:, 1] = job.slots % 64

    monkeypatch.setattr(kernels.attention, "run_opt41_attn_meta", launch)
    plan = replay.new_plan(replay.key_for(inputs))
    plan.bind(metadata, [], {"batch": {"seq_lens": dst}}, [], [(None, job)], pos, query, seq)
    for offset in (0, 7, 61, 77):
        pos.copy_(torch.arange(offset, offset + 6))
        job.slots.copy_(pos + 64)
        seq.fill_(offset + 6)
        assert replay.key_for(inputs) == plan.key
        slots = torch.arange(offset + 64, offset + 70, dtype=torch.int32)
        rebuilt = dict(
            seq=torch.tensor([offset + 6], dtype=torch.int32),
            positions=torch.arange(offset, offset + 6),
            query=torch.tensor([0, 6], dtype=torch.int32),
            slots=slots,
            coordinates=torch.stack((torch.div(slots, 64, rounding_mode="floor"), torch.remainder(slots, 64)), dim=1),
            max_seq_len=128,
        )
        torch.testing.assert_close(plan.replay(), rebuilt)
    assert replay.key_for(dict(inputs, max_seq_len=256)) != plan.key
    assert replay.key_for(dict(inputs, positions=pos.clone())) != plan.key
    assert replay.key_for(dict(inputs, for_cudagraph_capture=True)) is None


def test_layer_boot_coefficients_support_group_unpack():
    tensors = tuple(torch.tensor([x]) for x in (1, 2, 3))
    mixes = fused_layer.Mixes(*tensors)
    assert tuple(mixes) == (mixes.pre, mixes.post, mixes.comb) == tensors


def test_encoder_contract_only_applies_to_multimodal_runners():
    state = NS(supports_mm_inputs=False)
    path = "runner.model_state.encoder_runner"

    def errors():
        return runtime.contracts.verify_framework_contract(NS(), NS(model_state=state))

    assert path not in errors()
    state.supports_mm_inputs = True
    assert path in errors()
    state.encoder_runner = NS(is_realtime=False, inputs_embeds=None)
    assert not any(item.startswith(path) for item in errors())


def test_undecorated_draft_owner_contract():
    draft = NS(model=NS(), logits_processor=NS(), lm_head=NS())
    assert not runtime.contracts.missing(runtime.contracts.DraftOwner, draft, "draft")


def test_standalone_bf16_lmhead_returns_none_for_framework_fallback():
    x = torch.empty((5, 5120), dtype=torch.bfloat16)
    w = torch.empty((16160, 5120), dtype=torch.bfloat16)
    assert kernels.spec_decode.try_tp8_lmhead_projection(x, w) is None


def test_draft_stage_rejects_oversized_batch_tokens_cleanly():
    hooks = NS(shape=NS(num_spec=5))
    draft = NS(
        num_speculative_steps=5,
        max_num_reqs=1,
        max_num_tokens=4096,
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        _aux_staging=torch.zeros((6, 15360)),
        draft_kv_cache_group_ids=[0],
    )
    runner = NS(speculator=draft, sampler=NS(penalties_state=NS(output_bin_counts=torch.zeros((1, 129280)))))
    assert runtime.spec_decode._build_draft_stage(hooks, runner, [torch.zeros((6, 5120))] * 3) is None


def test_draft_swa_inputs_reuse_builder_static_buffers(monkeypatch):
    pos = NS(device=NS(type="npu"))
    req = NS(
        num_actual_tokens=5,
        storage_block_size=128,
        positions=pos,
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens=torch.tensor([133], dtype=torch.int32),
        compress_ratio=0,
    )
    existing_idx = torch.zeros((128, 1, 256), dtype=torch.int32)
    existing_len = torch.zeros((128, 1), dtype=torch.int32)
    rope_src = [torch.zeros((16, 1, 1, 64), dtype=torch.float32) for _ in range(4)]
    rope_out = [torch.zeros((5, 1, 1, 64), dtype=torch.float32) for _ in range(4)]
    captured = {}

    class Builder:
        _uses_a5_packed_cache = True
        _window_size = 128
        _dspark_num_query_per_req = 5
        _max_tokens = 128
        _dspark_swa_indices = existing_idx
        _dspark_swa_lengths = existing_len
        _slot_mapping_2d = torch.zeros((128, 2), dtype=torch.int32)
        _flat_slot_mapping = torch.zeros((128,), dtype=torch.int32)
        _packed_slot_replay_views = NS(get=lambda pair, rows: (pair[0][:rows], pair[1][:rows]))
        _device_metadata_enabled = False
        _a5_smla_metadata = torch.zeros((1024,), dtype=torch.int32)
        common_v41_batch_metadata = {}
        common_v41_smla_metadata = {}
        common_v41_metadata = {}

    builder = Builder()
    req.positions = torch.zeros((5,), dtype=torch.int32)
    monkeypatch.setattr(runtime.attention, "npu", lambda: NS(is_current_stream_capturing=lambda: False))
    monkeypatch.setattr(
        runtime.attention,
        "run_draft_swa_inputs_checked",
        lambda _p, _s, _q, _sl, _c, _f, idx, lens, *_a, **_kw: (captured.update(idx=idx, lens=lens) or True, None),
    )

    class FakeDevice:
        type = "npu"

        def __eq__(self, other):
            return True

    # Bypass CPU tensor device.type check cleanly using proxy object
    req.positions = NS(device=FakeDevice())
    common = NS(slot_mapping=torch.zeros((16,), dtype=torch.int32))
    plan = runtime.contracts.DraftStepPlan(full_graph=True)
    ok = runtime.attention.maybe_build_draft_swa_inputs(
        lambda rows: (("cos", "sin"), rope_src, rope_out), plan, builder, common, req
    )
    assert ok
    assert captured["idx"].data_ptr() == existing_idx.data_ptr()
    assert captured["lens"].data_ptr() == existing_len.data_ptr()
    assert req.ori_sparse_indices.data_ptr() == existing_idx.data_ptr()
    assert req.ori_topk_length.data_ptr() == existing_len.data_ptr()


@pytest.mark.parametrize(("max_reqs", "expect_fused_stage"), [(1, False), (4, True)])
def test_try_tp8_sample_gates_fused_stage_to_fixed_4x2048_layout(monkeypatch, max_reqs, expect_fused_stage):
    seen: dict[str, object] = {}
    fake_stage = NS(max_reqs=max_reqs, max_tokens=2048, pad_slot_id=-1, max_len=131072)
    monkeypatch.setattr(spec_decode, "npu", lambda: NS(is_current_stream_capturing=lambda: False))
    monkeypatch.setattr(spec_decode, "_supports_draft_logits", lambda draft, shape: True)
    monkeypatch.setattr(spec_decode, "_build_draft_stage", lambda hooks, runner, aux: fake_stage)
    monkeypatch.setattr(spec_decode, "try_tp8_lmhead_projection", lambda *a, **kw: (torch.zeros(6, 16), None))
    monkeypatch.setattr(
        spec_decode,
        "run_tp8_verify_and_sample",
        lambda *a, **kw: (
            seen.update(stage=kw["stage"])
            or NS(
                num_drafted=None,
                num_verified=None,
                staged=kw["stage"] is not None,
                sampled_token_ids=torch.zeros(1, 6, dtype=torch.int64),
                num_sampled=torch.ones(1, dtype=torch.int32),
                num_rejected=torch.zeros(1, dtype=torch.int32),
            )
        ),
    )
    sampler = NS(
        req_states=NS(prefill_len=NS(gpu=torch.zeros(1, dtype=torch.int32))),
        sampling_states=NS(
            temperature=NS(np=[1.0]),
            top_p=NS(np=[1.0]),
            top_k=NS(np=[0]),
            seeds=NS(gpu=torch.zeros(1, dtype=torch.int64)),
        ),
        needs_logits_processing=[False],
        trace_replay_state=None,
        compute_nans=False,
        return_sampling_mask=False,
        use_fp64_gumbel=False,
        get_logprobs_dims=lambda idx: None,
    )
    runner = NS(
        req_states=NS(draft_tokens=torch.zeros(1, 5, dtype=torch.int64)),
        speculator=NS(draft_logits=NS(values=torch.zeros(1, 5, 16))),
        rejection_sampler=NS(
            sampler=sampler,
            num_speculative_steps=5,
            synthetic_conditional_rates=None,
            watermark_key=None,
            use_block_verification=False,
            fly_window_size=False,
        ),
        masked_token_ids=None,
        model_state=NS(model=NS(logits_processor=object(), lm_head=NS(weight=torch.zeros(1)))),
    )
    hooks = NS(
        shape=NS(num_spec=5, target_rows=6),
        single_batch=lambda b: True,
        entropy_verify=False,
        window=lambda h: object(),
        lmhead_ok=lambda lp, lh: True,
        output=lambda **kw: kw,
    )
    batch = NS(
        idx_mapping_np=[0],
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        input_ids=torch.zeros(6, dtype=torch.int32),
        positions=torch.zeros(6, dtype=torch.int64),
        logits_indices=torch.arange(6, dtype=torch.int64),
        expanded_local_pos=torch.arange(6, dtype=torch.int32),
        seq_lens=torch.ones(1, dtype=torch.int32),
        cu_num_logits=torch.tensor([0, 6], dtype=torch.int32),
        num_draft_tokens=5,
    )
    step = NS(batch=batch, slot=0, aux_hidden_states=[torch.zeros(6, 5120)] * 3, counts=None, staged_buffers=None)
    out = spec_decode.try_tp8_sample(hooks, runner, torch.zeros(6, 5120, dtype=torch.bfloat16), batch, None, step=step)
    assert out is not None
    assert (seen["stage"] is fake_stage) is expect_fused_stage
