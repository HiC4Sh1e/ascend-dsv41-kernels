"""Public ABI. Probing is opt-in, including on hosts with a driver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._internal.capabilities import probe
from .version import __version__

if TYPE_CHECKING:
    import torch

ABI_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """Local runtime eligibility. TP topology is checked separately on group creation."""

    abi_version: str
    package_version: str
    aot_available: bool
    torch_npu_available: bool
    cube_cores: int
    vector_cores: int
    eligible_950dt_tp8: bool
    reason: str


def check_compatibility(device: torch.device | int | None = None) -> CapabilityReport:
    """Check the requested NPU and runtime before graph capture, without creating groups."""
    return CapabilityReport(ABI_VERSION, __version__, *probe(device))


def validate_aot() -> None:
    """Check the operator ABI before any rank enters model construction."""
    from ._internal.ascendc import _library

    lib = _library()
    if lib is None:
        raise RuntimeError("Missing libdsv41_ascendc_aot.so in kernel wheel")
    for symbol in ("load_mode", "unload", "verify", "bridge_m"):
        getattr(lib, "dsv41_resident_" + symbol)
