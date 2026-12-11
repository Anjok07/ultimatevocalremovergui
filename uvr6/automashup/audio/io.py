"""Audio file loading and saving (AutoMashup, ported to UVR6).

Decoding goes through UVR's own decoder (uvr6.audio.io.load_audio): every format UVR
reads, FFmpeg included, with no extra libraries. Everything is decoded to float32,
shape (n_samples, n_channels).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..utils.logging_setup import get_logger

log = get_logger(__name__)


class AudioLoadError(Exception):
    """Raised when a file cannot be decoded by any available backend."""


@dataclass
class LoadedAudio:
    samples: np.ndarray      # float32, shape (n, channels)
    sample_rate: int
    path: str

    @property
    def duration(self) -> float:
        return self.samples.shape[0] / float(self.sample_rate)

    @property
    def channels(self) -> int:
        return self.samples.shape[1]


MIN_DURATION_S = 3.0


def load_audio(path: str) -> LoadedAudio:
    """Decode an audio file to float32 PCM. Raises AudioLoadError on failure."""
    if not os.path.isfile(path):
        raise AudioLoadError(f"File not found: {path}")

    errors: list[str] = []
    for loader in (_load_uvr,):
        try:
            result = loader(path)
        except AudioLoadError:
            raise
        except Exception as exc:  # try next backend
            errors.append(f"{loader.__name__}: {exc}")
            continue
        if result is not None:
            _validate(result, path)
            return result
    raise AudioLoadError(
        f"Could not decode '{os.path.basename(path)}'. "
        f"Tried backends: {'; '.join(errors) if errors else 'none available for this format'}. "
    )


def _validate(a: LoadedAudio, path: str) -> None:
    if a.samples.size == 0:
        raise AudioLoadError(f"'{os.path.basename(path)}' decoded to zero samples (corrupt file?).")
    if a.duration < MIN_DURATION_S:
        raise AudioLoadError(
            f"'{os.path.basename(path)}' is only {a.duration:.1f}s long; "
            f"at least {MIN_DURATION_S:.0f}s is required for analysis."
        )
    if not np.isfinite(a.samples).all():
        a.samples = np.nan_to_num(a.samples)
        log.warning("Non-finite samples replaced with zeros in %s", path)


def _load_uvr(path: str) -> Optional[LoadedAudio]:
    from uvr6.audio.io import load_audio as uvr_load

    y, sr = uvr_load(path, sr=None, mono=False)
    y = np.asarray(y, dtype=np.float32)
    data = y[:, None] if y.ndim == 1 else y.T
    return LoadedAudio(np.ascontiguousarray(data, dtype=np.float32), int(sr), path)
