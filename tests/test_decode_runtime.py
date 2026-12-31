import weakref
from types import SimpleNamespace as NS

import pytest
import torch

import dsv41_kernels as kernels
import dsv41_kernels._internal.ascendc as ascendc
from dsv41_kernels._internal.owners import cache_for


def test_contract_rejects_incompatible_or_incomplete_wheel(monkeypatch):
    report = NS(abi_version="1.0", eligible_950dt_tp8=True)
    monkeypatch.setattr(kernels, "check_compatibility", lambda: report)
    with pytest.raises(RuntimeError, match="ABI"):
        kernels.verify_runtime_contract("1.1")
    monkeypatch.setattr(ascendc, "_library", lambda: None)
    with pytest.raises(RuntimeError, match="libdsv41"):
        kernels.verify_runtime_contract("1.0")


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


def test_standalone_bf16_lmhead_returns_none_for_framework_fallback():
    x = torch.empty((5, 5120), dtype=torch.bfloat16)
    w = torch.empty((16160, 5120), dtype=torch.bfloat16)
    assert kernels.spec_decode.try_tp8_lmhead_projection(x, w) is None


def test_resident_descriptor_rejects_invalid_lengths():
    from dsv41_kernels.resident import ResidentHandle

    with pytest.raises(ValueError, match="descriptor"):
        ResidentHandle.launch(None, 0, b"", None, None, None, None)


def test_no_framework_runtime():
    import importlib.util

    assert importlib.util.find_spec("dsv41_kernels.runtime") is None
