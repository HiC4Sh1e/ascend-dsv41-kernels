"""DeepSeek-V4.1 kernels. Importing this package does not initialize an NPU."""

from importlib import import_module
from types import ModuleType

from ._internal.core_grid import TRACK_F_GRID as DECODE_GRID
from ._internal.core_grid import CoreGrid, stream_grid
from ._internal.owners import cache_for
from .abi import ABI_VERSION, CapabilityReport, check_compatibility
from .version import CHAMPION_BASELINE, __version__

_SUBPACKAGES = ("resident", "attention", "comm", "engram", "fused_layer", "moe", "spec_decode")
__all__ = [
    "ABI_VERSION",
    "CHAMPION_BASELINE",
    "CapabilityReport",
    "CoreGrid",
    "DECODE_GRID",
    "stream_grid",
    "cache_for",
    "__version__",
    "check_compatibility",
    "verify_runtime_contract",
    *_SUBPACKAGES,
]


def __getattr__(name: str) -> ModuleType:
    if name not in _SUBPACKAGES:
        raise AttributeError(name)
    return import_module(f".{name}", __name__)


def verify_runtime_contract(min_abi: str = "1.0") -> CapabilityReport:
    """Validate device support and resolve the complete decode runtime before packing."""
    from .abi import validate_aot

    report = check_compatibility()
    major, minor = map(int, min_abi.split("."))
    current, revision = map(int, ABI_VERSION.split("."))
    if current != major or revision < minor or report.abi_version != ABI_VERSION:
        raise RuntimeError(f"Expected ABI {min_abi}, found {report.abi_version}")
    if not report.eligible_950dt_tp8:
        raise RuntimeError(report.reason)
    validate_aot()
    return report
