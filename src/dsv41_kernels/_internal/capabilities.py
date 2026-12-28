"""Local package and 950DT resource checks. No eager driver initialization."""

from importlib import import_module
from importlib.util import find_spec

_PROBE_ERRORS = (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError)


def _available(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except _PROBE_ERRORS:
        return False


def probe(device: object) -> tuple[bool, bool, int, int, bool, str]:
    """Return package visibility, hardware quotas, eligibility and a diagnostic."""
    from .ascendc import _LIBRARY

    aot = _LIBRARY.is_file()
    extension = _available("torch_npu")
    missing = [
        name
        for name, ok in (
            ("libdsv41_ascendc_aot.so", aot),
            ("torch", _available("torch")),
            ("torch_npu", extension),
        )
        if not ok
    ]
    if missing:
        return aot, extension, 0, 0, False, "Missing runtime packages: " + ", ".join(missing)
    cube = vector = 0
    try:
        torch = import_module("torch")
        npu_extension = import_module("torch_npu")
        if not torch.npu.is_available():
            return aot, extension, 0, 0, False, "No NPU is available"
        with torch.npu.device(device if device is not None else torch.npu.current_device()):
            name = torch.npu.get_device_name()
            props = torch.npu.get_device_properties(torch.npu.current_device())
            cube, vector = int(props.cube_core_num), int(props.vector_core_num)
            if not name.startswith("Ascend950") or "950PR" in name or (cube, vector) not in ((32, 64), (36, 72)):
                return (
                    aot,
                    extension,
                    cube,
                    vector,
                    False,
                    f"Full TP8 requires 950DT 32/64 or 36/72, found {name} {cube}/{vector}",
                )
            version = npu_extension.utils.get_cann_version()
            if not version or str(version).split(".")[:2] != ["9", "3"]:
                return aot, extension, cube, vector, False, f"Expected CANN 9.3, found {version or 'unknown version'}"
            quota = torch.npu.get_stream_limit(torch.npu.current_stream())
            if quota["cube_core_num"] < cube or quota["vector_core_num"] < vector:
                return aot, extension, cube, vector, False, "Insufficient stream core quota for resident grid barriers"
    except _PROBE_ERRORS as exc:
        return aot, extension, cube, vector, False, f"NPU probe failed: {exc}"
    return aot, extension, cube, vector, True, "Ascend 950DT with CANN 9.3 and full core quota"
