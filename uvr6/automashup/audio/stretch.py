"""Time-stretching and pitch-shifting (AutoMashup, ported to UVR6).

Preferred backend: UVR's own Rubber Band runner (uvr6.audio.pyrb), the binary every
UVR build carries, with tempo and pitch in one render. Fallback: AutoMashup's
deterministic numpy phase vocoder, for the moderate ratios this tool allows.
A Stop of the tool reaches a running Rubber Band render through ``set_cancel``.
"""
from __future__ import annotations

import threading

import numpy as np

from ..utils.logging_setup import get_logger
from . import dsp

log = get_logger(__name__)

_N_FFT = 2048
_HOP = 512

_local = threading.local()


def set_cancel(cancel) -> None:
    """The calling thread's Stop check (raises when the user stopped), passed to Rubber Band."""
    _local.cancel = cancel


def _cancel():
    return getattr(_local, "cancel", None)


def set_options(options) -> None:
    """The calling thread's Rubber Band options (uvr6.audio.pyrb.RubberBandOptions),
    None for AutoMashup's default command."""
    _local.options = options


def _options():
    return getattr(_local, "options", None)


def set_engine(engine) -> None:
    """The calling thread's engine: None for Rubber Band, or Signalsmith's own
    choices as a dict (``cheaper``, ``formant``) when AutoMashup's Engine is Signalsmith."""
    _local.engine = engine


def _engine():
    return getattr(_local, "engine", None)


def rubberband_available() -> bool:
    from uvr6.audio import pyrb

    return bool(pyrb.rubberband_available())


def backend_name() -> str:
    return "rubberband" if rubberband_available() else "phase-vocoder (built-in)"


def _use_rubberband(backend: str) -> bool:
    """Resolve the backend choice: 'auto' | 'rubberband' | 'builtin'."""
    if backend == "builtin":
        return False
    return rubberband_available()


def _rubberband(y: np.ndarray, sr: int, *, time_ratio: float | None = None, semitones: float = 0.0) -> np.ndarray:
    """One Rubber Band render of (n,) or (n, ch) audio, returned in the same layout."""
    from uvr6.audio import pyrb

    y = np.asarray(y, dtype=np.float32)
    mono = y.ndim == 1
    engine = _engine()
    if engine is not None:
        from uvr6.audio import signalsmith

        out = signalsmith.render(y[:, None] if mono else y, sr, time_ratio=time_ratio, semitones=semitones,
                                 cancel=_cancel(), cheaper=bool(engine.get("cheaper")), formant=bool(engine.get("formant")))
        out = np.asarray(out, dtype=np.float32)
        return out[:, 0] if mono else out
    out = pyrb.render(y[:, None] if mono else y, sr, time_ratio=time_ratio, semitones=semitones, cancel=_cancel(),
                      options=_options())
    out = np.asarray(out, dtype=np.float32)
    return out[:, 0] if mono else out


def time_stretch(y: np.ndarray, sr: int, rate: float,
                 backend: str = "auto") -> np.ndarray:
    """Stretch audio to ``1/rate`` times its original duration.

    ``rate > 1`` speeds up (shorter output); ``rate < 1`` slows down.
    Accepts (n,) or (n, ch); returns the same layout.
    ``backend``: 'auto' (Rubber Band when installed), 'rubberband' (forced,
    with fallback + warning when unavailable), or 'builtin' (phase vocoder).
    """
    if abs(rate - 1.0) < 1e-4:
        return np.asarray(y, dtype=np.float32)
    if rate <= 0:
        raise ValueError("stretch rate must be positive")
    if _use_rubberband(backend):
        return _rubberband(y, sr, time_ratio=1.0 / rate)
    return _pv_stretch_any(y, rate)


def pitch_shift(y: np.ndarray, sr: int, semitones: float,
                backend: str = "auto") -> np.ndarray:
    """Pitch-shift without changing duration (backend as in time_stretch)."""
    if abs(semitones) < 1e-3:
        return np.asarray(y, dtype=np.float32)
    if _use_rubberband(backend):
        return _rubberband(y, sr, semitones=semitones)
    factor = 2.0 ** (semitones / 12.0)
    stretched = _pv_stretch_any(y, 1.0 / factor)          # lengthen/shorten
    fake_sr = max(1000, int(round(sr * factor)))
    out = dsp.resample(stretched, sr_from=fake_sr, sr_to=sr)  # ratio sr/(sr*factor) = 1/factor
    # Match original length exactly
    n = np.asarray(y).shape[0]
    if out.shape[0] >= n:
        return out[:n].astype(np.float32)
    pad = [(0, n - out.shape[0])] + [(0, 0)] * (out.ndim - 1)
    return np.pad(out, pad).astype(np.float32)


# ---------------------------------------------------------------------------
# Phase vocoder fallback
# ---------------------------------------------------------------------------

def _pv_stretch_any(y: np.ndarray, rate: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        return _pv_stretch_mono(y, rate)
    chans = [_pv_stretch_mono(np.ascontiguousarray(y[:, c]), rate) for c in range(y.shape[1])]
    n = min(len(c) for c in chans)
    return np.stack([c[:n] for c in chans], axis=1)


def _pv_stretch_mono(y: np.ndarray, rate: float) -> np.ndarray:
    D = dsp.stft(y, _N_FFT, _HOP)
    n_bins, n_frames = D.shape
    if n_frames < 2:
        return y.copy()

    time_steps = np.arange(0.0, n_frames - 1, rate)
    expected = 2.0 * np.pi * _HOP * np.arange(n_bins) / _N_FFT  # per-hop phase advance

    D_out = np.zeros((n_bins, len(time_steps)), dtype=np.complex64)
    phase_acc = np.angle(D[:, 0]).astype(np.float64)

    mags = np.abs(D)
    phases = np.angle(D)

    for i, step in enumerate(time_steps):
        j = int(step)
        frac = step - j
        # Linear magnitude interpolation between neighbor frames
        mag = (1.0 - frac) * mags[:, j] + frac * mags[:, min(j + 1, n_frames - 1)]
        D_out[:, i] = mag * np.exp(1j * phase_acc)
        # Phase advance from measured inter-frame phase difference
        dphi = phases[:, min(j + 1, n_frames - 1)] - phases[:, j] - expected
        dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        phase_acc += expected + dphi

    out_len = int(round(len(y) / rate))
    return dsp.istft(D_out, _N_FFT, _HOP, length=out_len)


# ---------------------------------------------------------------------------
# Combined tempo/pitch alignment with a resampling-first strategy
# ---------------------------------------------------------------------------

def align_audio(y: np.ndarray, sr: int, tempo_ratio: float,
                pitch_semitones: float, backend: str = "auto",
                resample_tolerance_st: float = 0.35):
    """Apply a tempo ratio and pitch shift, preferring clean resampling.

    A pure resample changes tempo by ``r`` and pitch by ``12*log2(r)``
    semitones *together*, with zero stretching artifacts.  When the needed
    pitch shift is consistent with the needed tempo ratio (within
    ``resample_tolerance_st`` semitones), including the everyday case of a
    small tempo nudge with no pitch shift, a single resample does the whole
    job more naturally than stretch + shift processing.

    Returns ``(audio, method)`` where method is one of
    ``none | resample | rubberband | phase-vocoder``.
    """
    y = np.asarray(y, dtype=np.float32)
    r = float(tempo_ratio)
    p = float(pitch_semitones)
    if abs(r - 1.0) < 1e-4 and abs(p) < 1e-3:
        return y, "none"
    if r <= 0:
        raise ValueError("tempo_ratio must be positive")

    incidental = 12.0 * np.log2(r)
    if abs(p - incidental) <= resample_tolerance_st:
        return dsp.rate_change(y, r), "resample"

    if _use_rubberband(backend):
        # tempo and pitch in one Rubber Band render (UVR's Key & Tempo Match does the same)
        return _rubberband(y, sr, time_ratio=1.0 / r, semitones=p), "rubberband"
    out = time_stretch(y, sr, r, backend=backend)
    if abs(p) > 1e-3:
        out = pitch_shift(out, sr, p, backend=backend)
    return out, "phase-vocoder"


def predict_alignment(tempo_ratio: float, pitch_semitones: float,
                      tolerance_st: float = 0.35) -> str:
    """Human-readable prediction of how (ratio, pitch) will be applied.
    Mirrors align_audio's decision so UIs can report it up front."""
    r, p = float(tempo_ratio), float(pitch_semitones)
    if abs(r - 1.0) < 1e-4 and abs(p) < 1e-3:
        return "none needed"
    if abs(p - 12.0 * np.log2(max(r, 1e-9))) <= tolerance_st:
        return "clean resample (varispeed)"
    return "time-stretch + pitch-shift"
