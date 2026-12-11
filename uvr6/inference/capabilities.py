"""What each compute device can do, probed once instead of assumed.

UVR5 moved spectral work to the CPU for every device that was not CUDA
("other gpu"), because the MPS backend of 2022 had no complex tensors or
FFT. Current PyTorch runs torch.stft, torch.istft, complex multiplication
and the FFT family on MPS, while torch-directml still cannot. So the
vendored networks ask here, per operation, and only fall back when the
device really lacks it:

    supports(device, "stft")      torch.stft with return_complex=True
    supports(device, "istft")     torch.istft from a complex tensor
    supports(device, "complex")   view_as_complex, complex multiply, torch.complex
    supports(device, "fft")       torch.fft.rfft / irfft
    supports(device, "float64")   float64 tensors: creation, a transfer from a float64
                                  numpy array, double arithmetic (MPS has none of it:
                                  "Cannot convert a MPS Tensor to float64 dtype")

CPU and CUDA (which is also what a ROCm build of torch reports) always
support everything. DirectML (device type "privateuseone") supports none
of the spectral operations, and is probed for float64 like any other
device. MPS is probed with tiny tensors the first time it is asked, and
the answer is cached for the process. UVR_FORCE_CPU_FFT=1 forces every
spectral fallback on and UVR_FORCE_NO_FLOAT64=1 the float64 one, which
exercises the fallback paths on a machine without an MPS device.
``pretend`` does the same for one block of code.

The question is asked before a backend's hot loop, never inside it, and
the answer never changes within a process, so a backend decides its path
once per demix and keeps it.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from functools import lru_cache

import torch

log = logging.getLogger(__name__)

SPECTRAL_OPS = ("stft", "istft", "complex", "fft")
DTYPE_OPS = ("float64",)
OPS = SPECTRAL_OPS + DTYPE_OPS
ALWAYS = ("cpu", "cuda")
NEVER = ("privateuseone",)   # torch-directml, for the spectral operations

# answers forced for the process: op -> supported
_pretend: dict[str, bool] = {}


def device_type(device) -> str:
    """The torch device type ("cpu", "cuda", "mps", "privateuseone", ...) of a device,
    a device string such as "cuda:1", or a tensor."""
    if isinstance(device, torch.Tensor):
        return device.device.type
    if isinstance(device, torch.device):
        return device.type
    try:
        return torch.device(device).type
    except Exception:
        return str(device).split(":")[0]


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "") not in ("", "0", "false", "no")


def forced_fallback() -> bool:
    """UVR_FORCE_CPU_FFT: every spectral operation answers unsupported."""
    return _env_flag("UVR_FORCE_CPU_FFT")


def forced_no_float64() -> bool:
    """UVR_FORCE_NO_FLOAT64: float64 answers unsupported, the way MPS does."""
    return _env_flag("UVR_FORCE_NO_FLOAT64")


@contextmanager
def pretend(**answers: bool):
    """Force capability answers for a block: ``with pretend(float64=False): ...`` makes every
    device look like MPS for that operation. Used to simulate hardware that lacks an operation."""
    for op in answers:
        if op not in OPS:
            raise ValueError(f"unknown op {op!r}")
    saved = dict(_pretend)
    _pretend.update(answers)
    try:
        yield
    finally:
        _pretend.clear()
        _pretend.update(saved)


# The probe sizes: a power of two like the RoFormer and Demucs windows, and
# MDX-Net's 6144 (3 * 2048), so a backend that only handles power of two
# transforms is caught before it produces wrong spectra for an MDX model.
_PROBE_FFTS = (1024, 6144)
_PROBE_SAMPLES = 32768


def _reference(op: str, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Run ``op`` on ``x`` (which lives on ``device``) and return a real tensor."""
    if op == "stft":
        outs = []
        for n_fft in _PROBE_FFTS:
            z = torch.stft(x, n_fft=n_fft, hop_length=n_fft // 4, window=torch.hann_window(n_fft, device=device),
                           return_complex=True)
            outs.append(torch.view_as_real(z).flatten())
        return torch.cat(outs)
    if op == "istft":
        outs = []
        for n_fft in _PROBE_FFTS:
            window = torch.hann_window(n_fft, device=device)
            z = torch.stft(x, n_fft=n_fft, hop_length=n_fft // 4, window=window, return_complex=True)
            outs.append(torch.istft(z, n_fft=n_fft, hop_length=n_fft // 4, window=window, length=x.shape[-1]))
        return torch.cat(outs)
    if op == "complex":
        a = torch.view_as_complex(x.reshape(-1, 2).contiguous())
        b = torch.complex(x.reshape(-1, 2)[:, 1].contiguous(), x.reshape(-1, 2)[:, 0].contiguous())
        return torch.view_as_real(a * b + a.abs())
    if op == "fft":
        z = torch.fft.rfft(x.reshape(2, -1), dim=1, norm="ortho")
        return torch.cat([torch.view_as_real(z).flatten(), torch.fft.irfft(z, dim=1, norm="ortho").flatten()])
    if op == "float64":
        # what the backends do with float64: a float64 window built by numpy goes to the device,
        # a float32 tensor is promoted, multiplied and added in double and rounded back
        window = torch.from_numpy(_probe_window()).to(device)
        w = x[: window.shape[0]]
        return ((w.double() * window).float() + (w.double() + window).float()).flatten()
    raise ValueError(op)


def _probe_window():
    import numpy as np

    return np.hanning(256)


def _device_result(dev_type: str, op: str, x_cpu: torch.Tensor) -> torch.Tensor:
    """``_reference`` run on the device, result brought back to the CPU."""
    device = torch.device(dev_type)
    return _reference(op, x_cpu.to(device), device).to("cpu")


@lru_cache(maxsize=None)
def _probe(dev_type: str, op: str) -> bool:
    """Run the operation on a small signal on the device and compare with the CPU.

    Any exception means the device cannot run it. A result that differs from
    the CPU (beyond float32 noise) also counts as unsupported, because a
    backend that silently returns wrong spectra is worse than a slow one.
    """
    try:
        generator = torch.Generator().manual_seed(1234)
        x_cpu = torch.randn(_PROBE_SAMPLES, generator=generator)
        expected = _reference(op, x_cpu, torch.device("cpu"))
        got = _device_result(dev_type, op, x_cpu)
        if got.shape != expected.shape or not torch.isfinite(got).all():
            log.info("%s runs %s but returns an unexpected result, using the CPU for it", dev_type, op)
            return False
        if not torch.allclose(got, expected, rtol=1e-3, atol=1e-3):
            log.info("%s runs %s but disagrees with the CPU, using the CPU for it", dev_type, op)
            return False
        return True
    except Exception as e:  # unsupported op, missing backend, out of memory on a probe
        log.info("%s does not support %s on this build: %s", dev_type, op, e)
        return False


def supports(device, op: str) -> bool:
    """True when ``op`` runs natively on ``device``. See the module docstring."""
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}")
    if op in _pretend:
        return _pretend[op]
    if op in SPECTRAL_OPS and forced_fallback():
        return False
    if op == "float64" and forced_no_float64():
        return False
    dev_type = device_type(device)
    if dev_type in ALWAYS:
        return True
    if dev_type in NEVER and op in SPECTRAL_OPS:
        return False
    return _probe(dev_type, op)


def needs_cpu(device, op: str) -> bool:
    return not supports(device, op)


def matrix(device) -> dict[str, bool]:
    return {op: supports(device, op) for op in OPS}


def missing(device) -> list[str]:
    """The operations ``device`` lacks, in OPS order (empty for CPU and CUDA)."""
    return [op for op in OPS if not supports(device, op)]


def reset_cache() -> None:
    _probe.cache_clear()
