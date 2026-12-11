"""Track preparation for the renderers (AutoMashup, ported to UVR6).

The original module also rendered transitions and playlists and exported files. UVR6
keeps only what Remix mode uses: the render result, the preparation of a track at the
output rate and channel layout, and the tempo and pitch alignment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..audio import dsp, stretch
from ..audio.io import LoadedAudio
from ..models.core import ExportMetadata, RenderSettings
from ..utils.logging_setup import get_logger

log = get_logger(__name__)

ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _t: str = "") -> None:
    pass


@dataclass
class RenderResult:
    samples: np.ndarray            # (n, ch) float32
    sample_rate: int
    metadata: ExportMetadata = field(default_factory=ExportMetadata)


# ---------------------------------------------------------------------------
# Track preparation
# ---------------------------------------------------------------------------

def _prepare(audio: LoadedAudio, settings: RenderSettings) -> np.ndarray:
    """Resample to output rate and set channel layout, (n, ch) float32."""
    x = dsp.resample(audio.samples, audio.sample_rate, settings.output_sr)
    if x.ndim == 1:
        x = x[:, None]
    if settings.stereo:
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        elif x.shape[1] > 2:
            x = x[:, :2]
    else:
        x = dsp.to_mono(x)[:, None]
    return dsp.remove_dc(x)


def _stretch_track(x: np.ndarray, sr: int, ratio: float, pitch: float,
                   allow_pitch: bool, backend: str = "auto"):
    """Align a track's tempo/pitch. Prefers a clean single resample whenever
    the needed pitch is consistent with the tempo ratio (see
    ``stretch.align_audio``). Returns ``(audio, method)``."""
    p = pitch if allow_pitch else 0.0
    x, method = stretch.align_audio(x, sr, ratio, p, backend=backend)
    if method not in ("none",):
        log.info("alignment: %s (x%.4f, %+.1f st)", method, ratio, p)
    return (np.atleast_2d(x.T).T if x.ndim == 1 else x), method
