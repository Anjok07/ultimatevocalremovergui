"""Compute device selection.

UVR5 decided this at import time in lib_v5/verify_gpu_availability.py and
again inside SeperateAttributes.__init__. UVR6 keeps the same rules in one
place and adds a backend name so the UI and the packaging can tell the
flavors apart:

    cuda      NVIDIA CUDA, and AMD ROCm builds of torch (torch reports both as cuda)
    directml  torch-directml on Windows (legacy AMD and Intel GPUs)
    mps       Apple Silicon
    cpu

The selection rules are UVR5's: GPU Conversion off means CPU. On macOS MPS
wins. On Windows without CUDA, DirectML is used when available. A device
index from the "device_set" setting is honored for CUDA and DirectML.
"""
from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from functools import lru_cache

from uvr6 import constants as c
from uvr6.translate import tr_noop

log = logging.getLogger(__name__)


def _torch():
    """torch, imported on first use. Importing it takes seconds and half a gigabyte, so the
    window (which imports this module for the device names) must not pay for it before its first
    paint: the device probe worker is the first caller, a few hundred milliseconds after launch."""
    import torch

    from uvr6.inference import amd_setup

    amd_setup.configure_torch(torch)    # the AMD build on Windows: MIOpen off, plain math attention
    return torch

CUDA = "cuda"
DIRECTML = "directml"
MPS = "mps"
CPU = "cpu"


@lru_cache(maxsize=1)
def _directml_module():
    """torch_directml is optional and Windows only. Import once, lazily."""
    if not c.IS_WINDOWS:
        return None
    try:
        import torch_directml  # type: ignore
    except Exception:
        return None
    try:
        from uvr6.archs.device_ops import use_math_attention_on_directml

        use_math_attention_on_directml()     # the Roformers' attention, on DirectML tensors only
    except Exception as e:
        log.debug("DirectML attention wrapper not installed: %s", e)
    return torch_directml


# A graphics driver or device failure in this session (recovery.GPU_FAILURE). After a driver reset
# the process cannot use the device again, and trying can take the display down a second time, so
# every later run of this session goes to the CPU and says so. A restart of UVR clears it.
_gpu_failed: list = []


def mark_gpu_failed(reason: str = "") -> None:
    if not _gpu_failed:
        _gpu_failed.append(str(reason or "the GPU stopped responding"))
        log.warning("the GPU is not used again in this session: %s", _gpu_failed[0])


def gpu_failed() -> str:
    """The reason the GPU is out of use for this session, "" while it is in use."""
    return _gpu_failed[0] if _gpu_failed else ""


def reset_gpu_failed() -> None:
    """Clear the failure mark, so the GPU is in use again."""
    _gpu_failed.clear()


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    try:
        return bool(_torch().cuda.is_available())
    except Exception:
        return False


# A card the torch in this copy of UVR was not built for. torch still lists such
# a card and says CUDA is available, and the first model then fails with "no kernel image is
# available". The CUDA 12.8 build of torch runs on the RTX 20 series, the GTX 16 series and newer
# (sm_75 and up). A GTX 1060 or 1080 is sm_61. The CUDA 12.6 build runs on those and not on the RTX
# 50 series (sm_120). An unsupported card is never chosen: the run goes to the CPU and says why.
def card_is_supported(capability, arch_list) -> bool:
    """Whether a card of this compute capability (major, minor) can run a torch built for
    ``arch_list`` (torch.cuda.get_arch_list()). The rule is torch's own: the build must carry the
    card's generation (the major number) at the card's level or below. A build that names no
    architectures (ROCm, or a torch that will not say) makes no claim: the card counts as supported."""
    try:
        built = [int(str(arch).split("_")[1]) for arch in (arch_list or []) if str(arch).startswith("sm_")]
        major, minor = int(capability[0]), int(capability[1])
    except (TypeError, ValueError, IndexError):
        return True
    if not built:
        return True
    return any(sm // 10 == major and sm <= major * 10 + minor for sm in built)


@lru_cache(maxsize=1)
def unsupported_cuda() -> dict:
    """{device index: name} of the CUDA cards this copy of UVR cannot compute on."""
    found: dict = {}
    if not cuda_available() or is_rocm_build():
        return found
    try:
        torch = _torch()
        arch_list = list(torch.cuda.get_arch_list())
        for index in range(torch.cuda.device_count()):
            try:
                if not card_is_supported(torch.cuda.get_device_capability(index), arch_list):
                    found[index] = str(torch.cuda.get_device_name(index))
            except Exception as e:  # noqa: BLE001 (a card that will not answer: no claim)
                log.debug("capability of CUDA device %s unavailable: %s", index, e)
    except Exception as e:  # noqa: BLE001
        log.debug("the CUDA architectures of this torch are unavailable: %s", e)
    if found:
        log.warning("not supported by this build of torch, the CPU is used in their place: %s", found)
    return found


def _cuda_index(device_set: str = c.DEFAULT) -> int:
    text = str(device_set)
    index = text.split(":")[-1].strip() if ":" in text else text
    try:
        return int(index)
    except ValueError:
        return 0


def _cuda_index_exists(device_set: str = c.DEFAULT) -> bool:
    try:
        return 0 <= _cuda_index(device_set) < int(_torch().cuda.device_count())
    except Exception:  # noqa: BLE001 (a torch that will not say: leave the choice as it is)
        return True


def backend_label(backend: str) -> str:
    """The backend as the logs name it. AMD's ROCm build of torch works through torch's CUDA
    interface and calls itself cuda, which reads like a mistake on a Radeon card."""
    backend = str(backend)
    try:
        if backend.lower() == CUDA and is_rocm_build():
            return "rocm (AMD ROCm, through torch's CUDA interface)"
    except Exception:  # noqa: BLE001
        pass
    return backend


def directml_installed() -> bool:
    """Whether this copy of UVR carries DirectML, asked without loading it (or torch)."""
    import importlib.util

    try:
        return importlib.util.find_spec("torch_directml") is not None
    except (ImportError, ValueError):
        return False


def unsupported_card(is_gpu_conversion: bool, device_set: str = c.DEFAULT, is_use_directml: bool = False) -> str:
    """The name of the CUDA card these settings ask for when this copy of UVR cannot compute on
    it, "" otherwise."""
    if not is_gpu_conversion or mps_available() or not cuda_available() or (is_use_directml and directml_available()):
        return ""
    return unsupported_cuda().get(_cuda_index(device_set), "")


UNSUPPORTED_CARD_TEXT = tr_noop("This version of UVR cannot use the {0} graphics card, so this run uses the CPU. "
                                 "UVR has a second installer for NVIDIA cards that supports it.")


@lru_cache(maxsize=1)
def mps_available() -> bool:
    if not c.IS_MACOS:
        return False
    try:
        return bool(_torch().backends.mps.is_available())
    except Exception:
        return False


@lru_cache(maxsize=1)
def directml_available() -> bool:
    # UVR5 only considered DirectML when CUDA was absent.
    if cuda_available():
        return False
    mod = _directml_module()
    try:
        return bool(mod and mod.is_available())
    except Exception:
        return False


def is_directml_only() -> bool:
    return directml_available() and not cuda_available()


def is_gpu_available() -> bool:
    return cuda_available() or directml_available() or mps_available()


def is_rocm_build() -> bool:
    """True for AMD ROCm builds of torch. They expose the CUDA API (torch.cuda,
    device type "cuda", torch.cuda.empty_cache) over HIP, so everything that
    works on CUDA works unchanged. Only the ONNX Runtime providers differ."""
    return getattr(_torch().version, "hip", None) is not None


@lru_cache(maxsize=1)
def onnx_available_providers() -> tuple:
    """Execution providers the installed onnxruntime offers, or () when it is absent."""
    try:
        import onnxruntime as ort  # type: ignore

        return tuple(ort.get_available_providers())
    except Exception:
        return ()


# Preferred GPU providers per backend. onnxruntime-gpu (CUDA build) has the
# CUDA provider, the ROCm build has ROCM and MIGraphX, Windows DirectML builds
# have DML. CPUExecutionProvider is always appended as the fallback UVR5 used.
_PREFERRED_PROVIDERS = {
    CUDA: ("CUDAExecutionProvider",),
    "rocm": ("ROCMExecutionProvider", "MIGraphXExecutionProvider"),
    DIRECTML: ("DmlExecutionProvider",),
    MPS: ("CoreMLExecutionProvider",),
    CPU: (),
}


def onnx_providers_for(backend: str, available: tuple | None = None, rocm: bool | None = None) -> tuple:
    """ONNX Runtime providers for ``backend`` in preference order.

    When onnxruntime is importable, providers it does not offer are dropped so
    the session does not start with a warning and a silent CPU fallback. When
    it is not importable (the torch path is in use) the UVR5 list is returned.
    """
    rocm = is_rocm_build() if rocm is None else rocm
    key = "rocm" if backend == CUDA and rocm else backend
    preferred = _PREFERRED_PROVIDERS.get(key, ())
    available = onnx_available_providers() if available is None else tuple(available)
    chosen = tuple(p for p in preferred if not available or p in available)
    return chosen + ("CPUExecutionProvider",)


@dataclass(frozen=True)
class DeviceChoice:
    device: object          # what to pass to .to()
    backend: str            # cuda, directml, mps, cpu
    is_other_gpu: bool      # UVR5 flag: MPS or DirectML (not CUDA)
    is_using_directml: bool
    onnx_providers: tuple   # ONNX Runtime execution providers for this device

    @property
    def is_gpu(self) -> bool:
        return self.backend != CPU

    def __str__(self) -> str:
        return str(self.device)


def select_device(is_gpu_conversion: bool, device_set: str = c.DEFAULT, is_use_directml: bool = False) -> DeviceChoice:
    """UVR5 SeperateAttributes device logic and check_gpu_availability, merged."""
    device_set = str(device_set)
    device_index = device_set.split(":")[-1].strip() if ":" in device_set else device_set
    # Use DirectML only counts in a copy of UVR that has DirectML: ticked without it, the setting
    # is ignored, so the run does not go to the CPU while a card is there
    use_directml = True if is_directml_only() else (bool(is_use_directml) and directml_available())

    if not is_gpu_conversion or gpu_failed():
        return DeviceChoice(_torch().device(CPU), CPU, False, False, onnx_providers_for(CPU))

    if mps_available():
        return DeviceChoice(MPS, MPS, True, False, onnx_providers_for(MPS))

    device_prefix = None
    if device_index != c.DEFAULT:
        device_prefix = c.DIRECTML_DEVICE if use_directml and directml_available() else c.CUDA_DEVICE

    if directml_available() and use_directml:
        mod = _directml_module()
        device = mod.device() if not device_prefix else f"{device_prefix}:{device_index}"
        return DeviceChoice(device, DIRECTML, True, True, onnx_providers_for(DIRECTML))

    if cuda_available() and not use_directml:
        if _cuda_index(device_set) in unsupported_cuda():
            # a card this torch was not built for: the CPU, and the pipeline says why
            return DeviceChoice(_torch().device(CPU), CPU, False, False, onnx_providers_for(CPU))
        device = c.CUDA_DEVICE if not device_prefix else f"{device_prefix}:{device_index}"
        if device_prefix and not _cuda_index_exists(device_set):
            # the card that was picked is no longer there (taken out, hidden, another machine's
            # settings): the default card, not an "invalid device ordinal" and the CPU
            device = c.CUDA_DEVICE
        return DeviceChoice(device, CUDA, False, False, onnx_providers_for(CUDA))

    return DeviceChoice(_torch().device(CPU), CPU, False, False, onnx_providers_for(CPU))


def list_gpu_devices() -> list[tuple[str, str]]:
    """(device_set value, label) pairs for the GPU device dropdown."""
    devices: list[tuple[str, str]] = [(c.DEFAULT, "Default")]
    if cuda_available():
        for i in range(_torch().cuda.device_count()):
            try:
                name = _torch().cuda.get_device_name(i)
            except Exception:
                name = f"GPU {i}"
            devices.append((f"{name}:{i}", f"{name} ({i})"))
    elif directml_available():
        mod = _directml_module()
        try:
            for i in range(mod.device_count()):
                name = mod.device_name(i)
                devices.append((f"{name}:{i}", f"{name} ({i})"))
        except Exception:
            pass
    return devices


def clear_gpu_cache() -> None:
    """Collect garbage and hand the device allocator's cached blocks back to the driver.

    This is the purge of the resource policy (``uvr6.inference.resources``): the cache calls it
    once per model switch, and at a job's end only when the policy decides a purge or a release
    (memory pressure, the Conservative Memory profile, a failure). Nothing calls it per chunk or
    per file. On the CPU there is no device allocator and the call is the garbage collection
    alone. The ``empty_cache`` of each backend is feature detected: a torch without the one for
    the device in use (an old torch on Apple Silicon) collects and moves on."""
    from uvr6.inference import timing

    with timing.stage(timing.CACHE_CLEAR):
        gc.collect()
        try:
            if mps_available():
                empty = getattr(getattr(_torch(), "mps", None), "empty_cache", None)
            elif cuda_available():
                empty = getattr(_torch().cuda, "empty_cache", None)
            else:
                empty = None
            if callable(empty):
                empty()
        except Exception as e:
            log.debug("cache clear failed: %s", e)


def spectral_summary(device) -> str:
    """One line saying which spectral operations ``device`` runs natively.

    CUDA and ROCm run everything, so the line is omitted for them (empty
    string). For MPS and DirectML it names the operations that detour to the
    CPU.
    """
    from uvr6.inference import capabilities as caps

    table = caps.matrix(device)
    if caps.device_type(device) in caps.ALWAYS:
        return ""
    fallbacks = [op for op, ok in table.items() if not ok]
    if not fallbacks:
        return "spectral ops on device"
    if len(fallbacks) == len(table):
        return "spectral ops on CPU"
    return "CPU fallback for " + ", ".join(fallbacks)


def describe() -> str:
    parts = [f"torch {_torch().__version__}"]
    if cuda_available():
        kind = "ROCm" if is_rocm_build() else "CUDA"
        unsupported = unsupported_cuda()
        names = ", ".join(_torch().cuda.get_device_name(i) + (" (not supported by this version of UVR)" if i in unsupported else "")
                          for i in range(_torch().cuda.device_count()))
        parts.append(f"{kind}: {names}")
    elif mps_available():
        parts.append("MPS (Apple Silicon)")
        parts.append(spectral_summary(MPS))
    elif directml_available():
        parts.append("DirectML")
        parts.append(spectral_summary("privateuseone"))
    else:
        parts.append("CPU only")
    return " | ".join(p for p in parts if p)
