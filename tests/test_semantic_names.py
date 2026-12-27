"""Compatibility for previously serialized specs and cached kernel factories."""

from dataclasses import fields, replace
from functools import cache
from importlib import import_module
from pathlib import Path

import pytest

from dsv41_kernels import fused_layer as fused
from dsv41_kernels._internal import sync_contract
from dsv41_kernels.fused_layer import compose, moe_epilogue, w4b


def test_old_names_resolve_to_the_same_objects():
    assert Path(fused.__file__).resolve().parents[2] == Path(__file__).resolve().parents[1] / "src"
    assert fused.W4AInputs is fused.AttentionEpilogueInputs
    assert fused.R21FrontBundle is fused.QkvSwaMlaBundle
    assert fused.bind_w4a_inputs is fused.bind_attention_epilogue_inputs
    assert compose._w4b_tensor_specs is compose._moe_epilogue_tensor_specs
    assert w4b.build_w4b_stage is moe_epilogue.build_moe_epilogue_stage
    assert w4b.compile_w4b_standalone is moe_epilogue.compile_moe_epilogue_standalone
    bundle = fused.FusedAttentionBundle(w4a=object())
    assert bundle.attention_epilogue is bundle.w4a


def test_specialization_keys_and_legacy_keywords():
    front = fused.FrontEndKind
    back = fused.BackEndKind
    assert front.QKV_SWA_MLA is front("r21_mla") is front.R21_MLA
    assert back.ATTENTION_ONLY is back("w4a_only") is back.W4A_ONLY
    assert back.ATTENTION_MOE_HEAD is back("w4a_n1_head") is back.W4A_N1_HEAD
    assert back.ATTENTION_MOE_FULL is back("w4a_n1_full") is back.W4A_N1_FULL
    old = fused.FusedLayerSpec(6, front.R21_MLA, back.W4A_N1_FULL, False, w4b_mhc_mode=2)
    new = fused.FusedLayerSpec(6, front.QKV_SWA_MLA, back.ATTENTION_MOE_FULL, False)
    assert old == new and hash(old) == hash(new)
    assert [f.name for f in fields(new)][6:12] == [
        "w4b_mhc_mode",
        "w4b_gsf_stride",
        "w4a_plinear",
        "w4a_front_prefetch",
        "n1_sh_early",
        "w4b_zb_ll",
    ]
    assert replace(old, w4b_gsf_stride=32).moe_gsf_stride == 32
    assert replace(new, w4b_mhc_mode=-1).moe_mhc_mode == -1
    assert new.attention_plinear and new.attention_front_prefetch and not new.moe_zb_ll

    @cache
    def compile_once(spec):
        return object()

    assert compile_once(old) is compile_once(new)
    assert compile_once(replace(new, w4b_mhc_mode=-1)) is not compile_once(new)


def test_sync_aliases_keep_wire_ids():
    for prefix, new_prefix in (("W4A_", "ATTN_"), ("W4B_", "MOE_")):
        flags = {name: value for name, value in vars(sync_contract).items() if name.startswith(prefix)}
        assert flags
        for name, value in flags.items():
            assert getattr(sync_contract, new_prefix + name.removeprefix(prefix)) == value


@pytest.mark.parametrize(
    ("legacy", "semantic", "names"),
    [
        (
            "fused_layer.w4a",
            "fused_layer.attention_epilogue",
            {
                "build_w4a_stage": "build_attention_epilogue_stage",
                "w4a_tensor_specs": "attention_epilogue_tensor_specs",
            },
        ),
        (
            "attention.r21_projection",
            "attention.qkv_swa_mla",
            {
                "build_r21_projection_stage": "build_qkv_swa_mla_stage",
                "r21_projection_tensor_specs": "qkv_swa_mla_tensor_specs",
            },
        ),
    ],
)
def test_device_factory_exports(legacy, semantic, names):
    # Importing either device module requires CANNBotDSL. Check the real
    # module bindings on CPU without running decorators or compiling a kernel.
    import ast
    from importlib.util import find_spec

    def source(module):
        path = Path(find_spec(f"dsv41_kernels.{module}").origin)
        return ast.parse(path.read_text(encoding="utf-8"))

    shim = source(legacy)
    target = source(semantic)
    exports = {n.name for n in target.body if isinstance(n, ast.FunctionDef)}
    assert set(names.values()) <= exports
    assert any(
        isinstance(n, ast.ImportFrom) and n.names[0].name == semantic.split(".")[-1] and n.names[0].asname == "_impl"
        for n in shim.body
    )
    bindings = {n.targets[0].id: ast.unparse(n.value) for n in shim.body if isinstance(n, ast.Assign)}
    assert all(bindings[k] == "_impl." + v for k, v in names.items())
    if find_spec("cannbotdsl"):
        a, b = (import_module("dsv41_kernels." + name) for name in (legacy, semantic))
        for k, v in names.items():
            assert getattr(a, k) is getattr(b, v)
