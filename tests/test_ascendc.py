"""Exercise the checked-in ABI and the ctypes dispatch without a driver."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from dsv41_kernels import CoreGrid
from dsv41_kernels._internal import ascendc

ROOT = Path(__file__).parents[1] / "ascendc"


def test_standalone_units():
    # Templates share launch sites and ABI constants across multiple wrappers.
    baseline = {name: digest for digest, name in map(str.split, (ROOT / "abi.sha256").read_text().splitlines())}
    track = (ROOT / "aot/track_f/abi.hpp").read_text(encoding="utf-8")
    schemas = {}
    for name in ("TargetAbi", "DraftAbi", "Draft7Abi", "ConsumerAbi"):
        declaration = track.split(f"{name}[] =", 1)[1].split(";", 1)[0]
        schemas[name] = "".join(re.findall(r'R"\((.*?)\)"', declaration))
    assert not list((ROOT / "generated").glob("*.asc"))
    files = [*ROOT.glob("aot/**/*.asc"), *ROOT.glob("aot/**/*.hpp")]

    def signatures(code):
        pairs = re.findall(r"void\s+(dsv41_\w+_v1)\(([^)]+)\)", code)
        assert len(pairs) == len({name for name, _ in pairs})
        return {
            name: tuple(arg.strip().replace("void *", "void* ").split()[0] for arg in args.split(","))
            for name, args in pairs
        }

    sources = []
    for path in files:
        code = path.read_text(encoding="utf-8")
        assert "__cannbotdsl_frame" not in code and "CannBotHost" not in code
        assert not re.search(r"#include .*cannbot", code, re.IGNORECASE)
        if path.name in ("decoder_layer.asc", "exports.hpp"):
            # Expand the two wrapper macro sets without pulling in device headers.
            modes = ([], ["-DDSV41_TRACK_F_DRAFT_W4A8"]) if path.name == "exports.hpp" else ([],)
            code = "\n".join(
                subprocess.check_output(
                    [os.getenv("CXX", "c++"), *flags, "-E", "-P", "-x", "c++", "-"],
                    input=re.sub(r"^#(?:include|pragma).*", "", code, flags=re.M),
                    text=True,
                )
                for flags in modes
            )
        launches = signatures(code)
        constants = dict(re.findall(r'constexpr (?:const )?char\s*\*?(\w+)(?:\[\])?\s*=\s*R"\((.+)\)";', code))
        abis = re.findall(r"const char\s*\*\s*(dsv41_\w+_v1)_abi\((?:void)?\)\s+noexcept\s*{\s*return ([^;]+);", code)
        assert sorted(launches) == sorted(name for name, _ in abis), path
        if path.name == "exports.hpp":
            assert len(launches) == 15
            constants.update(schemas)
        for name, value in abis:
            raw = value[3:-2] if value.startswith('R"(') else constants[value.split("::")[-1]]
            fields = json.loads(raw)
            assert isinstance(fields, list)
            if path.name in ("decoder_layer.asc", "markov.asc"):
                types = []
                for field in fields:
                    if isinstance(field, str):
                        types.append(field)
                    else:
                        types.append("void*")
                        types.extend(["int64_t"] * (field[1].count(None) + field[2].count(None)))
                assert launches[name] == (*types, "void*"), name
            assert hashlib.sha256(raw.encode()).hexdigest() == baseline[name], name
        sources.append(code)
    declared = (ROOT / "dsv41_ascendc_aot.h").read_text(encoding="utf-8")
    actual = signatures("\n".join(sources))
    assert len(actual) == 308
    assert actual.keys() == baseline.keys()
    assert actual == signatures(declared)
    assert sorted(re.findall(r"const char\* (dsv41_\w+_v1)_abi\(", declared)) == sorted(actual)


@pytest.mark.parametrize("tag, dtype", [("ui8", 3), ("ui32", 15)])
def test_abi_forwards_live_stream_and_noncontiguous_metadata(monkeypatch, tag, dtype):
    current = NS(device="npu:1", npu_stream=300)
    quota = {"cube_core_num": 32, "vector_core_num": 64}
    npu = NS(current_stream=lambda: current, get_stream_limit=lambda stream: quota)
    torch = NS(
        npu=npu,
        bfloat16=1,
        float16=11,
        float32=2,
        uint8=3,
        uint16=12,
        uint32=15,
        int16=13,
        float8_e4m3fn=4,
        int32=5,
        int64=6,
        bool=14,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    symbol = "dsv41_test_aic32_v1"
    lib = Mock()
    abi = [[tag, [None, 1, None], [None, None, 1]], "float", "int64_t"]
    getattr(lib, symbol + "_abi").return_value = json.dumps(abi).encode()
    monkeypatch.setattr(ascendc, "_library", lambda: lib)
    launch = ascendc.program.__wrapped__("test", CoreGrid(32, 64))
    tensor = Mock(device=current.device, dtype=dtype, ndim=3, shape=(6, 1, 128))
    tensor.size.side_effect = lambda i: tensor.shape[i]
    tensor.stride.side_effect = lambda *i: (256, 128, 1)[i[0]] if i else (256, 128, 1)
    tensor.data_ptr.return_value = 0x100000010
    current.npu_stream = 0x100000123
    launch(tensor, 0.5, 0x200000456)
    getattr(lib, symbol).assert_called_once_with(0x100000010, 6, 128, 256, 128, 0.5, 0x200000456, 0x100000123)
    tensor.shape = (6, 2, 128)
    with pytest.raises(ValueError):
        launch(tensor, 0.5, 0)
    quota["cube_core_num"] = 28
    with pytest.raises(RuntimeError):
        launch(tensor, 0.5, 0)
    assert getattr(lib, symbol).call_count == 1


@pytest.mark.parametrize("n", [28, 32, 36])
def test_track_f_only_dispatches_exact_spec(monkeypatch, n):
    from dataclasses import replace

    torch = pytest.importorskip("torch")
    from dsv41_kernels.fused_layer import group_compose as group

    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: None), raising=False)
    monkeypatch.setattr(group, "stream_grid", lambda stream, requested: requested or CoreGrid(n, n * 2))
    monkeypatch.setattr(group, "program", lambda name, grid: (name, grid))
    variants = group.track_f_variants() | group.track_f_variants(w4a8=True)
    for spec, name in variants.items():
        if (spec.inline_c1_consumer or spec.w4a8) and n != 32:
            with pytest.raises(RuntimeError):
                group.compile_fused_decode_group(spec)
            continue
        assert group.compile_fused_decode_group(spec) == (name, CoreGrid(n, 2 * n))
        with pytest.raises(RuntimeError):
            group.compile_fused_decode_group(replace(spec, qkv_preload_chunks=4))
        layer = replace(spec.layer_spec, poll_pause_cycles=16)
        with pytest.raises(RuntimeError):
            group.compile_fused_decode_group(replace(spec, layer_spec=layer))


def test_native_launch_inventory():
    from ascendc.audit import inventory

    sites = [(path, body) for kind, path, _, body in inventory() if kind == "AOT"]
    assert sum(path.endswith("/decoder_layer.asc") for path, _ in sites) == 11
    assert sum(body.startswith("dsv41_track_f_") for _, body in sites) == 12
    assert any(path.startswith("ascendc/vector/") for path, _ in sites)


def test_markov_prepare_fixed_grid(monkeypatch):
    torch = pytest.importorskip("torch")
    from dsv41_kernels.spec_decode import markov

    launch = Mock()
    monkeypatch.setattr(markov, "launch", launch)
    ids = torch.zeros(5, dtype=torch.int32)
    temps = torch.ones(1)
    seeds = ids.long()
    meta, noise = ids.new_empty(8), temps.new_empty(5, 16160)
    markov._prepare[(40,)](
        ids,
        ids,
        ids,
        temps,
        seeds,
        ids,
        meta,
        noise,
        3,
        1,
        1,
        False,
        True,
        2048,
        has_auto_blockify_blacklist_op=True,
    )
    idx = (ids.data_ptr(), 4)
    launch.assert_called_once_with(
        "prepare_markov",
        40,
        idx,
        idx,
        idx,
        (temps.data_ptr(), 4),
        (seeds.data_ptr(), 8),
        (0, 0),
        meta,
        noise,
        3,
        1,
        1,
    )
    with pytest.raises(ValueError):
        markov._prepare[(39,)]


@pytest.mark.parametrize("ratio", [1, 2])
def test_qli_default_selects_aot(monkeypatch, ratio):
    torch = pytest.importorskip("torch")
    from dsv41_kernels.attention.qli_cp8 import compile_qli_cp8

    grid = CoreGrid(32, 64)
    monkeypatch.setattr(ascendc, "program", lambda name, grid: (name, grid))
    monkeypatch.setitem(sys.modules, "cannbotdsl", None)
    for threshold in (None, 4096):
        entry = compile_qli_cp8.__wrapped__(
            6,
            1024,
            8192,
            1028,
            torch.int64,
            ratio=ratio,
            candidate_source=ratio == 1,
            cp8_threshold=threshold,
            grid=grid,
        )
        assert entry == (f"qli_cp8_c{ratio}", grid)
    with pytest.raises(RuntimeError, match="compile_qli_cp8"):
        compile_qli_cp8.__wrapped__(
            6,
            1024,
            8192,
            1028,
            torch.int64,
            ratio=ratio,
            candidate_source=ratio == 1,
            cp8_threshold=2048,
            grid=grid,
        )


def test_capture_can_bind_aot_but_cannot_compile(monkeypatch):
    torch = pytest.importorskip("torch")
    from dsv41_kernels.spec_decode import dspark_glue

    npu = NS(current_device=lambda: 0, is_current_stream_capturing=lambda: True)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    lib = NS(dsv41_dspark_tail_post_t6_v1=Mock(), dsv41_dspark_tail_post_t6_v1_abi=Mock(return_value=b"[]"))
    monkeypatch.setattr(ascendc, "_library", lambda: lib)
    monkeypatch.setattr(ascendc, "program", ascendc.program.__wrapped__)
    assert dspark_glue._compile_tail_post(6).__name__ == "dsv41_dspark_tail_post_t6_v1"
    with pytest.raises(RuntimeError, match="dspark_tail_post_t5"):
        dspark_glue._compile_tail_post(5)


@pytest.mark.parametrize("stride", [6, 32])
@pytest.mark.parametrize("mode", [-1, 2])
@pytest.mark.parametrize("swa", [True, False])
def test_r21_single_layer(monkeypatch, stride, mode, swa):
    from dsv41_kernels.fused_layer import compose as layer

    spec = layer.FusedLayerSpec(
        6, layer.FrontEndKind.R21_MLA, layer.BackEndKind.W4A_N1_FULL, swa, projection_stride=stride, w4b_mhc_mode=mode
    )
    tag = "bnd" if mode == -1 else "cont"
    expected = f"layer_r21_mla_{tag}_s{stride}"
    if swa:
        expected = ("layer_l0_swa_bnd" + ("_s32" if stride == 32 else "")) if mode == -1 else f"layer_l1_swa_s{stride}"
    monkeypatch.setattr(ascendc, "program", lambda name: name)
    assert layer.compile_fused_decode_layer.__wrapped__(spec) == expected


def test_pod60_decode_routes(monkeypatch):
    """Reconstruct the observed T6 target and T5 draft dispatches, including ungrouped L14-19."""
    import torch

    from dsv41_kernels.fused_layer import compose as layer
    from dsv41_kernels.fused_layer import group_compose as group
    from dsv41_kernels.runtime.fused_layer import select_layer_front

    grid = CoreGrid(32, 64)
    symbols = {line.split()[1] for line in (ROOT / "abi.sha256").read_text().splitlines()}
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: None), raising=False)
    monkeypatch.setattr(group, "stream_grid", lambda stream, requested: grid)
    monkeypatch.setattr(group, "program", lambda name, grid: f"dsv41_{name}_aic{grid.num_aic}_v1")
    monkeypatch.setattr(ascendc, "program", lambda name: f"dsv41_{name}_v1")
    full = layer.BackEndKind.W4A_N1_FULL

    def single(i):
        role = NS(is_kv_source=i == 14, is_index_source=False)
        spec = layer.FusedLayerSpec(
            6,
            layer.FrontEndKind(select_layer_front(role)),
            full,
            i < 2,
            projection_stride=32 if i == 0 else 6,
            w4b_mhc_mode=-1 if i == 0 else 2,
        )
        return layer.compile_fused_decode_layer.__wrapped__(spec)

    target = layer.FusedLayerSpec(6, layer.FrontEndKind.R21_MLA, full, False)
    draft = layer.FusedLayerSpec(
        5, layer.FrontEndKind.R21_MLA, full, True, quant_mode=0, projection_stride=32, w4b_gsf_stride=32
    )
    head = group.compile_fused_decode_group(group.FusedGroupSpec(target))
    tail = group.compile_fused_decode_group(group.FusedGroupSpec(target, tail_boundary_moe=True))
    inline = group.compile_fused_decode_group(
        group.FusedGroupSpec(
            target,
            tail_boundary_moe=True,
            inline_c1_consumer=True,
            consumer_pages=1,
            consumer_pitch=69632,
            consumer_capacity=1,
            consumer_dtype=torch.int64,
        )
    )
    dspark = group.compile_fused_decode_group(group.FusedGroupSpec(draft, head_mla_only=False, tail_boundary_moe=True))
    for middle in ([head] * 6, [single(i) for i in range(14, 20)]):
        routes = [single(0), single(1)] + [head] * 6 + [tail] * 6 + middle + [inline] * 20 + [dspark] * 3
        assert len(routes) == 43 and set(routes) <= symbols


@pytest.mark.parametrize("rows,mode", [(5, 2), (6, 1), (6, 3)])
@pytest.mark.parametrize("wide", [True, False])
def test_hc_boot_image_mask(monkeypatch, rows, mode, wide, a3_cpu):
    import torch

    from dsv41_kernels.fused_layer import hc_pre_norm as hc

    bind = Mock(return_value=Mock())
    real = ascendc.program
    monkeypatch.setattr(ascendc, "program", lambda tag: bind(tag) if tag.startswith("hc_boot") else real(tag))
    monkeypatch.setattr(hc, "compile_initial_hc_pre_norm", hc.compile_initial_hc_pre_norm.__wrapped__)
    ids = torch.tensor(
        [129263, 129264, 129265, 129268, 129269, 129270][:rows], dtype=torch.int64 if wide else torch.int32
    )
    x = torch.empty(1, dtype=torch.bfloat16)
    *_, mask, _, _, _, _, _, sf = hc.run_hc_boot(
        x,
        ids,
        x,
        x,
        x,
        x,
        1e-6,
        1e-6,
        num_tokens=rows,
        emit_qkv=True,
        initial_mode=mode,
        scratch=x,
        image_base=129264,
        image_count=5,
    )
    bind.assert_called_once_with(f"hc_boot_t{rows}_m{mode}_{'i64' if wide else 'i32'}")
    assert mask.tolist() == [False, True, True, True, False, False][:rows]
    assert sf.stride() == (1, 32)


@pytest.mark.parametrize("ratio,short,tag", [(1, False, "c1_folded"), (2, False, "c2_plain"), (1, True, "l20_short")])
@pytest.mark.parametrize("tokens", [6, 8])
def test_source_publish_routes(monkeypatch, ratio, short, tag, tokens):
    import torch

    from dsv41_kernels.attention import source_cache as source

    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: None), raising=False)
    monkeypatch.setattr(source, "stream_grid", lambda *args: None)
    for name in ("compile_source_cache", "compile_l20_source"):
        monkeypatch.setattr(source, name, getattr(source, name).__wrapped__)
    bind = Mock(return_value=Mock())
    monkeypatch.setattr(ascendc, "program", bind)
    source.run_source_cache_publish(
        torch.empty((tokens, 5120), device="meta"),
        projection_stride=tokens, cache_page_rows=128 // ratio, folded=ratio == 1, ratio=ratio, ring_pages=4, short_l20=short
    )
    bind.assert_called_once_with(f"src_{'' if short else 'cache_'}{tag}_s{tokens}" + ("_t8" if tokens == 8 else ""))


@pytest.mark.parametrize("cu", [[0, 0], [0, 5], [0, 1, 1, 5], [0, 0, 2, 5, 5]])
def test_whole_row_plan(monkeypatch, cu):
    import torch

    from dsv41_kernels.attention import qsmla_n8 as mla

    monkeypatch.setattr(mla, "_get_cube_core_num", lambda device: 32)
    lengths = torch.full((5, 1), 133, dtype=torch.int32)
    actual = mla.build_qsmla_n8_metadata(
        lengths, lengths, cu_seqlens_q=torch.tensor(cu, dtype=torch.int32), has_cmp_kv=False
    )
    ref = NS(rows=5, blocks=32, cu_q=cu, batch=len(cu) - 1, metadata=[0] * 1024)
    mla._md_uniform(ref)
    assert actual.tolist() == ref.metadata


@pytest.mark.parametrize(
    "width,sharded,tag", [(16160, False, "local"), (16160, True, "local_sharded"), (129280, False, "full")]
)
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("n", [28, 32, 36])
def test_markov_layouts(monkeypatch, width, sharded, tag, wide, n):
    from dsv41_kernels.spec_decode import markov

    monkeypatch.setattr(ascendc, "program", lambda name, grid: f"dsv41_{name}_aic{grid.num_aic}_v1")
    symbol = markov._compile(width == markov.C, sharded, wide, 8, CoreGrid(n, 2 * n))
    assert symbol == f"dsv41_markov_{tag}_{'i64' if wide else 'i32'}_aic{n}_v1"
    code = (ROOT / "aot/markov.asc").read_text(encoding="utf-8")
    abi = code.split(symbol + "_abi(void) noexcept {", 1)[1].split(";", 1)[0].split("::")[-1]
    params = json.loads(code.split("constexpr char " + abi + '[] = R"(', 1)[1].split(')";', 1)[0])
    assert params[0][1] == [5, width]
    assert params[8][0] == ("i64" if wide else "i32")


@pytest.mark.parametrize("decline", [True, False])
def test_l14_group_after_ordinary_engram(monkeypatch, decline):
    import torch

    from dsv41_kernels.runtime import fused_layer as rt

    rope = torch.ones(1)
    metadata = NS(indexer=None, swa=NS(num_actual_tokens=6), rope=lambda *args: (rope, rope))
    shared = object()
    layers = [None] * 14
    for i in range(14, 21):
        role = NS(is_kv_source=i in (14, 20), is_index_source=False, has_long_context=True, compress_ratio=2)
        impl = NS(role=role, long_kv_source_prefix=14)
        attn = NS(v41_impl=impl, shared_state=shared, rotary_emb=NS(layername="q"))
        layers.append(NS(layer_idx=i, mlp=NS(tp8_decode_shard=True), engram=None, self_attn=attn))
    model = NS(layers=layers, aux_hidden_state_layers=())
    hooks = NS(consts=NS(shape=NS(target_rows=6)), services=NS(metadata=lambda _: (None, metadata)))
    prepared = (object(), object())
    strategy = NS(hooks=hooks, prepare_input=Mock(return_value=prepared))
    state = rt.LayerState(None)
    nxt = NS(
        hidden=rope,
        residual=rope,
        fp8=rope,
        fp8_scale=torch.empty(960, dtype=torch.uint8),
        pre=rope,
        post=rope,
        comb=rope,
    )
    launch = Mock(return_value=None if decline else (nxt, rope, None, None))
    monkeypatch.setattr(rt, "_launch_fused_group", launch)
    result = rt.try_forward_target_group(strategy, model, 14, 21, rope, state, [], rope)
    strategy.prepare_input.assert_called_once_with(layers[14], rope, rope)
    assert launch.call_args.args[2] == layers[14:20]
    if decline:
        assert result is None and state.attention_inputs is prepared
    else:
        assert result[0] == 6 and state.attention_inputs[0] is nxt.hidden


@pytest.mark.parametrize("failure", [None, "export", "import", "remote"])
def test_ipc_registration_before_polling(monkeypatch, failure, a3_cpu):
    import torch
    import torch.distributed as dist
    import torch.multiprocessing.reductions as reductions

    from dsv41_kernels.comm import UbMemWindowContext
    from dsv41_kernels.comm.config import WINDOW_BYTES

    ctx = object.__new__(UbMemWindowContext)
    ctx._device = torch.device("cpu")
    ctx._rank = 2
    ctx._connections = []
    owners = list(torch.empty((8, WINDOW_BYTES), dtype=torch.uint8).unbind())
    monkeypatch.setattr(
        torch, "npu", NS(synchronize=lambda _: None, current_stream=torch.npu.current_stream), raising=False
    )

    def export(t):
        if failure == "export":
            raise RuntimeError("export")
        return None, (ctx.rank, 0, 0, 0, 0, 0, 3)

    def gather(peers, handles, group):
        peers[:] = [[(i, 0, 0, 0, 0, 0, 3)] * 8 for i in range(8)]
        peers[ctx.rank] = handles

    def rebuild(owner, *args):
        assert args[-1] == ctx._device.index
        if failure == "import":
            raise RuntimeError("import")
        return owners[owner]

    monkeypatch.setattr(reductions, "reduce_tensor", export)
    monkeypatch.setitem(sys.modules, "torch_npu.multiprocessing.reductions", NS(rebuild_npu_tensor=rebuild))
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "all_reduce", lambda status, **kw: status.zero_() if failure == "remote" else None)
    if failure:
        with pytest.raises(RuntimeError, match="TP8 IPC"):
            ctx._register(None, object())
        assert not ctx._connections
    else:
        window = ctx._register(None, object())
        owners[ctx.rank] = window
        assert window[:64].view(torch.int64).tolist() == [t.data_ptr() for t in owners]


@pytest.mark.parametrize("ratio,tag", [(1, "c1_folded"), (2, "c2_reidx")])
def test_pod60_source_keys(a3_cpu, monkeypatch, ratio, tag):
    import torch

    from dsv41_kernels.attention import source_cache as source

    monkeypatch.setattr(source, "stream_grid", lambda *args: None)
    monkeypatch.setattr(source, "compile_source_cache", source.compile_source_cache.__wrapped__)
    real = ascendc.program
    publish = Mock()

    def resolve(name):
        if name.startswith("src_cache_"):
            assert name == f"src_cache_{tag}_s6"
            return publish
        return real(name)

    monkeypatch.setattr(ascendc, "program", resolve)
    slots = torch.arange(12, dtype=torch.int32).view(6, 2)
    flat = torch.tensor([-1, 0, 1, 128, 65082 * 64, 65083 * 64 - 1], dtype=torch.int64)
    narrowed = source.source_indices(slots, flat)
    assert narrowed[0] is slots
    assert narrowed[1].dtype == torch.int32 and narrowed[1].tolist() == flat.tolist()
    assert torch.equal(source.source_indices(slots.long(), flat)[0], slots)
    source.run_source_cache_publish(
        *narrowed,
        projection_stride=6,
        cache_page_rows=128 // ratio,
        folded=ratio == 1,
        ratio=ratio,
        ring_pages=65083 if ratio == 2 else 0,
        reindex_layout=(65083, 131072, 256, torch.int64) if ratio == 2 else None,
    )
    publish.assert_called_once_with(*narrowed)
