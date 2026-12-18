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
import os
import platform
import re
import sys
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


# Why DirectML did not load although this copy of UVR carries it (_directml_module), empty when it did
_directml_refused: list = []


@lru_cache(maxsize=1)
def _directml_module():
    """torch_directml is optional and Windows only. Import once, lazily."""
    if not c.IS_WINDOWS:
        return None
    try:
        import torch_directml  # type: ignore
    except ModuleNotFoundError:
        return None             # a copy of UVR without DirectML
    except Exception as e:
        # carried, but Windows could not load it. torch-directml links to dxcore.dll, which Windows 10 has
        # since version 2004 (build 19041): on an older one the card is never found, and the log says why
        log.warning("DirectML is in this copy of UVR but did not load (it needs Windows 10 version 2004 or newer): %s", e)
        _directml_refused.append(str(e))
        return None
    try:
        from uvr6.archs.device_ops import use_math_attention_on_directml

        use_math_attention_on_directml()     # the Roformers' attention, on DirectML tensors only
    except Exception as e:
        log.debug("DirectML attention wrapper not installed: %s", e)
    try:
        from uvr6.archs import directml_pace

        directml_pace.install()             # the card finishes its work in steps, see there
    except Exception as e:
        log.warning("DirectML runs without its steps: %s", e)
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


# The line the console shows when the window has looked for a graphics card at start (start_line)
CARD_FOUND_TEXT = tr_noop("GPU found: {0}.")
OLD_WINDOWS_TEXT = tr_noop("UVR needs Windows 10 version 2004 or newer to use your graphics card, so UVR will use the CPU.")
NO_CARD_TEXT = tr_noop("No supported graphics card was found, so UVR will use the CPU.")
CARD_NOT_USABLE_TEXT = tr_noop("This version of UVR cannot use the {0} graphics card, so UVR will use the CPU. "
                               "UVR has a second installer for NVIDIA cards that supports it.")


def tidy_card_name(name: str) -> str:
    """A card's name as a person says it: no trademark signs, no padding."""
    text = re.sub(r"\((?:TM|R|C)\)|[\u2122\u00ae\u00a9]", " ", str(name or ""), flags=re.IGNORECASE)
    return " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())


@lru_cache(maxsize=1)
def apple_chip_name() -> str:
    """The chip of a Mac with Apple silicon as macOS names it ("Apple M2 Pro"), "" anywhere else or when macOS
    does not say."""
    if not c.IS_MACOS:
        return ""
    try:
        import subprocess

        from uvr6.platform import subprocess_no_window_flags

        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3,
                             creationflags=subprocess_no_window_flags()).stdout
    except Exception as e:  # noqa: BLE001 (the name is a nicety: without it the Mac is "Apple Silicon")
        log.debug("the name of the Apple chip is unavailable: %s", e)
        return ""
    name = tidy_card_name(out)
    return name if name.lower().startswith("apple m") and len(name) <= 40 else ""


def card_name(device_set: str = c.DEFAULT, is_use_directml: bool = False) -> str:
    """The short name of the graphics card a run with GPU Conversion on uses, "" when that is the CPU."""
    choice = select_device(True, device_set, is_use_directml)
    if choice.backend == MPS:
        # an Intel Mac says Metal whatever card it has: macOS does not tell which one Metal uses without a slow scan
        return (apple_chip_name() or "Apple Silicon") if platform.machine().lower() in ("arm64", "aarch64") else "Metal"
    if choice.backend not in (CUDA, DIRECTML):
        return ""
    name, index = "", _cuda_index(str(choice.device))
    try:
        name = tidy_card_name(_torch().cuda.get_device_name(index) if choice.backend == CUDA
                              else _directml_module().device_name(index))
    except Exception as e:  # noqa: BLE001 (a card that will not say its name is still there)
        log.debug("the name of the graphics card is unavailable: %s", e)
    if name:
        return name
    return "DirectML" if choice.backend == DIRECTML else "AMD Radeon" if is_rocm_build() else "NVIDIA"


def start_line(device_set: str = c.DEFAULT, is_use_directml: bool = False) -> tuple[str, str]:
    """(text, card name) of the start's one line about the graphics card, the text untranslated."""
    name = card_name(device_set, is_use_directml)
    if name:
        return CARD_FOUND_TEXT, name
    if old_windows():
        return OLD_WINDOWS_TEXT, ""
    blocked = unsupported_card(True, device_set, is_use_directml)
    return (CARD_NOT_USABLE_TEXT, tidy_card_name(blocked)) if blocked else (NO_CARD_TEXT, "")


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


# The Windows 10 releases before version 2004 by their build numbers. None of them has dxcore.dll.
WINDOWS_10_RELEASES = {10240: "1507", 10586: "1511", 14393: "1607", 15063: "1703", 16299: "1709", 17134: "1803",
                       17763: "1809", 18362: "1903", 18363: "1909"}


def _windows_build() -> int:
    version = sys.getwindowsversion()
    return int((getattr(version, "platform_version", None) or version)[2])


def old_windows() -> str:
    """The release of a Windows that is too old for the DirectML this copy of UVR carries ("1709", or "build
    17074" for one without a name), "" when Windows is not the reason. torch-directml links to dxcore.dll,
    a part of Windows since Windows 10 version 2004: without it no graphics card can be found."""
    if not c.IS_WINDOWS or cuda_available() or directml_available() or not _directml_refused:
        return ""
    if os.path.exists(os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32", "dxcore.dll")):
        return ""               # Windows is new enough: DirectML did not load for another reason (the log has it)
    build = _windows_build()
    return WINDOWS_10_RELEASES.get(build, f"build {build}")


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
                # the name can end in a NUL (an RX 580 does): the saved value keeps it, what is shown does not
                devices.append((f"{name}:{i}", f"{tidy_card_name(name) or 'GPU'} ({i})"))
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
