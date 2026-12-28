# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Resolve all decode operations at preflight. No device buffers are allocated here."""

from inspect import signature

from .. import comm, moe
from .._internal.ascendc import _library
from ..attention.source_cache import c2_reindex_specs
from . import attention, contracts, engram, executor, fused_layer, replay, spec_decode

__all__ = ["contracts", "attention", "engram", "executor", "fused_layer", "replay", "spec_decode", "comm", "moe"]


def validate_aot() -> None:
    """Load the installed library before allocating a model or registering a graph."""
    signature(attention.run_source_cache_publish_checked).bind(
        *([None] * 17), reindex_info=None, wait_compressor_fn=None, wait_reindex_fn=None
    )
    specs = tuple(range(15))
    if tuple(c2_reindex_specs(specs)) != specs[3:14]:
        raise ValueError("C2 reindex must omit the C1 gather workspace")
    if _library() is None:
        raise RuntimeError("Missing libdsv41_ascendc_aot.so in kernel wheel")
