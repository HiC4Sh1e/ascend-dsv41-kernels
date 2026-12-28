"""DeepSeek-V4.1 kernels. Importing this package does not initialize an NPU."""

from importlib import import_module
from types import ModuleType

from ._internal.core_grid import CoreGrid
from .abi import ABI_VERSION, CapabilityReport, check_compatibility
from .version import CHAMPION_BASELINE, __version__

_SUBPACKAGES = ("attention", "comm", "engram", "fused_layer", "moe", "spec_decode")
__all__ = [
    "ABI_VERSION",
    "CHAMPION_BASELINE",
    "CapabilityReport",
    "CoreGrid",
    "__version__",
    "check_compatibility",
    "verify_runtime_contract",
    *_SUBPACKAGES,
]


def __getattr__(name: str) -> ModuleType:
    if name not in _SUBPACKAGES:
        raise AttributeError(name)
    return import_module(f".{name}", __name__)


def verify_runtime_contract(min_abi: str = "1.0", framework_contract: int = 1) -> CapabilityReport:
    """Validate device support and resolve the complete decode runtime before packing."""
    runtime = import_module(".runtime", __name__)
    if framework_contract != runtime.contracts.FRAMEWORK_CONTRACT:
        raise RuntimeError(f"Unsupported framework contract {framework_contract}")
    report = check_compatibility()
    major, minor = map(int, min_abi.split("."))
    current, revision = map(int, ABI_VERSION.split("."))
    if current != major or revision < minor or report.abi_version != ABI_VERSION:
        raise RuntimeError(f"Expected ABI {min_abi}, found {report.abi_version}")
    if not report.eligible_950dt_tp8:
        raise RuntimeError(report.reason)
    runtime.validate_aot()
    return report
