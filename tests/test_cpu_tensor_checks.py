"""CPU tensor checks against PyTorch and the host C++17 AOT fixture."""

import sys
from types import SimpleNamespace

import pytest
import torch

from dsv41_kernels.engram import pack_wkv
from dsv41_kernels.engram import state as es
from dsv41_kernels.fused_layer.spec import BackEndKind, FrontEndKind, FusedLayerSpec
from dsv41_kernels.moe import FP4MoEWeights, TP8FP4MoERunner, local_fp4, tp8_fp4_runner
from dsv41_kernels.spec_decode import pack_draft_fc, pack_lmhead


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    with torch.device("cpu"):
        yield


def test_fusion_configs():
    front = FrontEndKind.R21_MLA
    back = BackEndKind.W4A_N1_FULL
    target = FusedLayerSpec(6, front, back, False)
    draft = FusedLayerSpec(5, front, back, True, quant_mode=0, projection_stride=5, w4b_gsf_stride=5)
    assert len({target, draft}) == 2 and not hasattr(target, "__dict__")
    with pytest.raises(ValueError):
        FusedLayerSpec(5, front, back, False)
    with pytest.raises(ValueError):
        FusedLayerSpec(6, FrontEndKind.SOURCE_CONSUMER_SHORT, back, False)


@pytest.mark.parametrize(
    ("draft", "tokens", "capturing"),
    [(False, n, False) for n in (1, 5, 6, 7, 8, 35, 2048, 2049)] + [(True, 1, False), (True, 5, False), (True, 7, True)],
)
@pytest.mark.parametrize("n", [28, 32, 36])
def test_tp8_fp4_local_padding_and_dispatch(a3_cpu, monkeypatch, draft, tokens, capturing, n):
    rows, experts, topk = (5, 128, 3) if draft else (6, 384, 6)
    if tokens == (7 if draft else 8):
        rows = tokens
    cols = 5120
    groups = (tokens + rows - 1) // rows
    batched = not draft and rows < tokens <= 2048 and not capturing
    sizes = (
        experts * 576 * cols // 2,
        experts * 576 * 160,
        experts * cols * 160,
        experts * cols * 10,
    )
    weights = FP4MoEWeights(*(torch.empty(size, device="meta", dtype=torch.uint8) for size in sizes))
    x = torch.ones(tokens, cols, dtype=torch.bfloat16)
    ids = (torch.arange(tokens)[:, None] % 4 + torch.arange(topk)).to(torch.int32)
    prob = torch.full((tokens, topk), 0.25, dtype=torch.float32)
    launch_sizes = []
    seen_ids = []
    seen_prob = []

    def compile_local(config, *, draft: bool, batched: bool, grid, **kwargs):
        assert kwargs.get("rows", rows) == rows
        assert (grid.num_aic, grid.num_aiv) == (n, 2 * n)
        assert draft == runner.draft
        assert config.pramp_mode == 0

        def launch(*args):
            group_ids = args[0]
            probabilities, out, hidden, factor = args[11], *args[-3:]
            assert group_ids.shape[1] == rows * topk and hidden.shape[1:] == (rows, cols)
            assert group_ids.shape[0] == (groups if batched else 1)
            assert args[3] is weights.w13 and args[8] is weights.w2
            assert factor == 1.5
            launch_sizes.append(group_ids.shape[0])
            seen_ids.extend(group_ids.tolist())
            seen_prob.extend(probabilities.tolist())
            out.copy_(hidden * 2)

        return launch

    from dsv41_kernels.moe import prefill

    # Large prompts or smaller stream quotas select eager prefill. Mock the
    # expert computation after the real tail padding on both runner paths.
    eager = not draft and tokens > rows and not capturing and (tokens > 256 or n < 32)

    def prefill_chunk(hidden, routes, probabilities, planes, factor, output, cores):
        assert eager and cores == n and planes is weights and factor == 1.5
        assert hidden.shape == (groups * rows, cols)
        launch_sizes.append(groups)
        seen_ids.extend(routes.view(groups, -1).tolist())
        seen_prob.extend(probabilities.view(groups, -1).tolist())
        output.copy_(hidden * 2)

    monkeypatch.setattr(prefill, "_prefill_chunk", prefill_chunk)
    quota = {"cube_core_num": 28, "vector_core_num": 55}
    npu = SimpleNamespace(
        is_current_stream_capturing=lambda: capturing,
        current_stream=torch.npu.current_stream,
        get_stream_limit=lambda stream: quota,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(tp8_fp4_runner, "check_device", lambda *args: None)
    monkeypatch.setattr(local_fp4, "compile_local_fp4", compile_local)
    runner = TP8FP4MoERunner(draft=draft)
    with pytest.raises(RuntimeError, match="Insufficient MIX stream quota"):
        runner.run_local(x, ids, prob, weights, routed_scaling_factor=1.5)
    assert not launch_sizes
    quota.update(cube_core_num=n, vector_core_num=2 * n)
    if capturing:
        with pytest.raises(ValueError, match="capture token"):
            runner.run_local(x, ids, prob, weights)
    out = runner.run_local(x, ids, prob, weights, routed_scaling_factor=1.5, capture=object() if capturing else None)
    torch.testing.assert_close(out, x * 2)
    assert launch_sizes == ([groups] if batched or eager else [1] * groups)
    assert torch.tensor(seen_ids).view(-1, topk)[:tokens].tolist() == ids.tolist()
    assert torch.tensor(seen_prob).view(-1, topk)[:tokens].tolist() == prob.tolist()
    if tokens % rows:
        live = tokens % rows * topk
        tail = seen_ids[-1][live:]
        assert set(tail).isdisjoint(seen_ids[-1][:live])
        assert len(tail) == rows * topk - live and all(0 <= expert < experts for expert in tail)
        assert max(tail.count(expert) for expert in tail) <= rows
        assert seen_prob[-1][live:] == [0.0] * len(tail)


def test_weight_packing():
    for shape, pack, tiles, order in [
        ((3200, 6144), pack_wkv, (25, 192, 8, 16, 32), (0, 2, 3, 1, 4)),
        ((640, 15360), pack_draft_fc, (20, 24, 20, 32, 32), (0, 3, 1, 2, 4)),
    ]:
        encoded = torch.randint(0, 256, shape, dtype=torch.uint8)
        packed = pack(encoded.view(torch.float8_e4m3fn))
        assert packed.is_contiguous() and packed.dtype == torch.uint8
        assert torch.equal(packed.view(tiles).permute(order).reshape(shape), encoded)


def test_vocab_pack():
    w = torch.empty(16160, 5120, dtype=torch.bfloat16).random_(-128, 128)
    packed = pack_lmhead(w)
    restored = packed.view(128, 20, 16, 128, 16).permute(0, 3, 1, 2, 4).reshape(16384, 5120)
    assert torch.equal(restored[:16160], w)
    assert torch.count_nonzero(restored[16160:]) == 0


def test_state(a3_cpu):
    i32 = torch.int32
    hist = torch.empty(4, 3, dtype=i32)
    graph = torch.empty(5, dtype=i32)
    valid = torch.empty(1, dtype=i32)
    es.gather_lookback(
        hist,
        torch.tensor([1, 0]),
        torch.tensor([0, 4]),
        torch.arange(16).view(2, 8),
        num_reqs=2,
        query=torch.tensor([0, 2, 5]),
        graph_query=graph,
        valid_count=valid,
        num_tokens=5,
    )
    assert hist.tolist() == [[11, 10, 9], [-1] * 3, [-1] * 3, [-1] * 3]
    assert graph.tolist() == [0, 2, 5, 5, 5] and valid.item() == 5
    slots = torch.arange(18).reshape(3, 6)
    es.run_engram_state_update(
        slots,
        torch.tensor([0, 2]),
        torch.tensor([0, 4, 6]),
        torch.tensor([9, 10, 11, 12, 3, 4]),
        torch.tensor([10, 0]),
        num_reqs=2,
        replay_window=2,
        pad_slot_id=-1,
    )
    assert slots.tolist() == [[0, -1, -1, 3, 4, 5], [6, 7, 8, 9, 10, 11], [12, -1, -1, 15, 16, 17]]


def test_hash_lookup(a3_cpu):
    from dsv41_kernels.engram import lookup_pair, run_engram_hash, run_engram_hash_and_lookup

    i32 = torch.int32
    inp = (
        torch.tensor([5, 3, 20, 1, 6, 7], dtype=i32),
        torch.tensor([7, 8, 2, 3, 4, 5]),
        torch.tensor([0, 2, 2, 5, 5], dtype=i32),
        torch.tensor([5], dtype=i32),
        torch.tensor([[8, 3, 4], [-1, -1, -1], [9, 7, -1], [-1, -1, -1]], dtype=i32),
        torch.arange(32, dtype=i32),
        torch.tensor([[7, 11, 13, 17], [19, 23, 29, 31]]),
        torch.full((2, 24), 13, dtype=torch.int64),
        torch.arange(48).view(2, 24) % 3,
    )
    options = dict(pad_id=0, image_id=20, image_pad_id=21)
    active = torch.zeros(6, dtype=torch.bool)
    hashes = run_engram_hash(*inp, active, **options)
    assert active.tolist() == [True, True, False, True, True, False]
    w = torch.arange(14 * 256).remainder(117).to(torch.int8).reshape(14, 256)
    s = torch.ones((14, 8), dtype=torch.float32)
    for head in (0, 6, 15, 21):
        mask = torch.empty_like(active)
        shard = dict(start0=0, start1=1, head=head)
        split = lookup_pair(hashes, w, s, -w, s, **shard)
        fused = torch.cat(run_engram_hash_and_lookup(*inp, mask, w, s, -w, s, **shard, **options))
        assert torch.equal(mask, active) and torch.equal(split, fused)
        for layer, lower in enumerate((0, 1)):
            h = hashes[:, layer, head : head + 3] - lower
            owned = (h >= 0) & (h < 14)
            ref = torch.where(owned[:, :, None], (w if not layer else -w)[h.clamp(0, 13)], 0)
            assert torch.equal(fused[6 * layer : 6 * (layer + 1)], ref.to(torch.bfloat16))


def test_rejection_prefix(monkeypatch):
    """Run the prefix ABI with two requests and a one-hot draft on CPU."""
    from unittest.mock import Mock

    from dsv41_kernels.spec_decode import rejection_sampler as sampler

    launch = Mock()
    monkeypatch.setattr(sampler, "launch", launch)

    def check_cpu(*operands):
        assert all(t is None or t.device.type == "cpu" for t in operands)

    monkeypatch.setattr(sampler, "check_device", check_cpu)
    inputs = dict(
        target_logits=torch.zeros(6, 8),
        target_argmax=torch.tensor([[2], [3], [4], [5], [6], [7]]),
        target_max=torch.ones(6, 1),
        target_sumexp=torch.ones(6, 1),
        draft_sampled=torch.tensor([-1, 2, 3, -1, 4, 6]),
        cu_num_logits=torch.tensor([0, 3, 6], dtype=torch.int32),
        positions=torch.arange(6),
        idx_mapping=torch.tensor([1, 0], dtype=torch.int32),
        temperature=torch.zeros(2),
        seeds=torch.tensor([31, 32]),
        steps=2,
    )
    sampled, accepted, target_lse, draft_lse = sampler.run_rejection_prefix(**inputs)
    args = launch.call_args.args
    assert args[:2] == ("rejection_prefix", 2)
    assert all(a is b for a, b in zip(args[2:6], (sampled, accepted, target_lse, draft_lse), strict=True))
    assert args[6] == (inputs["target_logits"].data_ptr(), 4)
    assert args[10] == (inputs["draft_sampled"].data_ptr(), 8)
    assert args[11:14] == ((0, 0), 0, 0)
    stats = torch.full((6, 1), 8.0)
    dense = dict(
        inputs,
        temperature=torch.ones(2),
        target_max=torch.zeros(6, 1),
        target_sumexp=stats,
        draft_logits=torch.zeros(2, 2, 8),
        draft_max=torch.zeros(6, 1),
        draft_sumexp=stats,
        draft_sampled=torch.tensor([-1, 2, 3, -1, 4, -1]),
    )
    sampled, accepted, target_lse, draft_lse = sampler.run_rejection_prefix(**dense)
    args = launch.call_args.args
    assert args[11:14] == ((dense["draft_logits"].data_ptr(), 4), 16, 8)
    assert args[16] == (inputs["cu_num_logits"].data_ptr(), 4)
    assert args[17] == (inputs["idx_mapping"].data_ptr(), 4)
    with pytest.raises(ValueError):
        sampler.run_rejection_prefix(**inputs, draft_logits=torch.zeros(2, 2, 8))
    with pytest.raises(ValueError):
        sampler.run_rejection_prefix(**inputs, synthetic_rates=torch.ones(2), cumulative_log_p=torch.zeros(6))


@pytest.mark.parametrize("rows", [6, 7, 8])
def test_draft_projection_adapter(monkeypatch, rows):
    from dsv41_kernels.moe import mxfp8_linear, packing

    x = SimpleNamespace(
        ndim=2, shape=(rows, 15360), dtype=torch.bfloat16,
        device=SimpleNamespace(type="npu"), is_contiguous=lambda: True,
    )
    monkeypatch.setattr(packing, "_is_internal_npu_format", lambda x: False)
    monkeypatch.setattr(mxfp8_linear, "run_mxfp8_odd_k_linear", lambda x: x)
    assert packing.try_mxfp8_odd_k_linear(x) is (None if rows == 7 else x)


@pytest.mark.parametrize("rows", [7, 8])
def test_wide_decode_skips_fixed_hc_wire(rows):
    from dsv41_kernels.fused_layer.adapters import try_hc_boot
    from dsv41_kernels.runtime.fused_layer import FusedDecodeLayerStrategy

    shape = SimpleNamespace(draft_rows=7, target_rows=8)
    hooks = SimpleNamespace(consts=SimpleNamespace(shape=shape))
    strategy = FusedDecodeLayerStrategy(hooks, draft=rows == 7)
    assert strategy.try_forward(None, None, None, None, None, None, object()) is None
    assert try_hc_boot(object(), object(), (), 0, 0, num_tokens=rows, emit_qkv=True, initial_mode=2) is None
