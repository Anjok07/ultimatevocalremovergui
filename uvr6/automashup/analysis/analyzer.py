"""Full-track analysis orchestration plus a simple JSON disk cache.

In UVR6 there is no disk cache: an analysis is kept in memory for the session
by the tool (``use_cache`` is accepted and ignored).
"""
from __future__ import annotations

import hashlib
from typing import Callable, Optional

import numpy as np

from ..audio import dsp
from ..audio.io import LoadedAudio, load_audio
from ..models.core import AnalysisResult, Track
from ..utils.config import AnalysisConfig
from ..utils.files import file_hash
from ..utils.logging_setup import get_logger, timed
from . import beats, chroma, features, onsets, structure, tempo

log = get_logger(__name__)

ProgressFn = Callable[[float, str], None]


def _noop_progress(_p: float, _t: str = "") -> None:
    pass


def analyze_file(path: str, cfg: Optional[AnalysisConfig] = None,
                 progress: ProgressFn = _noop_progress,
                 use_cache: bool = False, tempo_bpm: Optional[float] = None) -> Track:
    """Load + analyze one file, returning a populated Track. ``tempo_bpm``: a tempo found
    elsewhere (UVR6's detector), which the beat tracking follows instead of this module's."""
    cfg = cfg or AnalysisConfig()
    fhash = file_hash(path)
    progress(0.02, "Decoding audio…")
    audio = load_audio(path)
    track = Track(path=path, duration=audio.duration,
                  sample_rate=audio.sample_rate, channels=audio.channels,
                  file_hash=fhash)
    track.analysis = analyze_audio(audio, cfg, progress, tempo_bpm=tempo_bpm)
    return track


def analyze_audio(audio: LoadedAudio, cfg: Optional[AnalysisConfig] = None,
                  progress: ProgressFn = _noop_progress, tempo_bpm: Optional[float] = None) -> AnalysisResult:
    """Run the deterministic analysis pipeline on decoded audio."""
    cfg = cfg or AnalysisConfig()
    sr, hop, n_fft = cfg.sample_rate, cfg.hop_length, cfg.n_fft
    warnings: list[str] = []

    progress(0.05, "Preparing analysis signal…")
    mono = dsp.to_mono(audio.samples)
    y = dsp.resample(mono, audio.sample_rate, sr)
    y = dsp.remove_dc(y)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 0.05:
        warnings.append("Very low signal level; analysis confidence may suffer.")
    if peak > 0:
        y = (y / peak).astype(np.float32)  # analysis-domain normalization only

    with timed(log, "onset envelope"):
        progress(0.15, "Onset detection…")
        env = onsets.onset_envelope(y, sr, n_fft, hop)

    with timed(log, "tempo estimation"):
        progress(0.30, "Tempo estimation…")
        t = tempo.estimate_tempo(env, sr, hop, cfg)
        if tempo_bpm is not None and tempo_bpm > 0:
            # UVR6's tempo detector is the more accurate one (this module's estimate tends to
            # land at 2:3, a grid off the beat). The beats, downbeats and sections still come
            # from this module, tracked at that tempo.
            t = tempo.TempoEstimate(bpm=float(tempo_bpm), confidence=max(t.confidence, 0.5),
                                    alternates=[float(tempo_bpm) / 2.0, float(tempo_bpm) * 2.0])
    if t.confidence < 0.25:
        warnings.append(f"Tempo estimate is uncertain (confidence {t.confidence:.2f}). "
                        f"Alternates: {t.alternates}")

    with timed(log, "beat tracking"):
        progress(0.45, "Beat tracking…")
        grid = beats.track_beats(env, sr, hop, t, cfg)
    if grid.n_beats < 16:
        warnings.append("Few beats detected; transitions may be unreliable.")

    with timed(log, "chroma & key"):
        progress(0.60, "Key analysis…")
        C = chroma.chromagram(y, sr, n_fft, hop, cfg)
        key = chroma.estimate_key(C)
    if key.confidence < 0.25:
        warnings.append(f"Key estimate is weak ({key.name}, confidence {key.confidence:.2f}).")

    with timed(log, "feature extraction"):
        progress(0.75, "Texture features…")
        ff = features.frame_features(y, sr, n_fft, hop)

    bt = grid.beat_times
    energy_sync = features.beat_sync(ff["energy"], sr, hop, bt)
    centroid_sync = features.beat_sync(ff["centroid"], sr, hop, bt)
    chroma_sync = features.beat_sync(C, sr, hop, bt)
    density = onsets.onset_density_per_beat(env, sr, hop, bt)

    energy_norm = features.normalize_curve(energy_sync)
    centroid_norm = features.normalize_curve(centroid_sync)

    with timed(log, "segmentation"):
        progress(0.90, "Structure segmentation…")
        segments = structure.segment_track(grid, chroma_sync, energy_norm,
                                           centroid_norm, density,
                                           duration=len(y) / sr, cfg=cfg)

    result = AnalysisResult(
        analysis_sr=sr,
        hop_length=hop,
        duration=len(y) / sr,
        rms=dsp.rms(y),
        beat_grid=grid,
        key=key,
        segments=segments,
        energy_curve=[float(v) for v in energy_norm],
        centroid_curve=[float(v) for v in centroid_norm],
        onset_density_curve=[float(v) for v in density],
        chroma_mean=[float(v) for v in C.mean(axis=1)],
        warnings=warnings,
        params_fingerprint=_params_hash(cfg),
    )
    progress(1.0, "Analysis complete")
    return result


def _params_hash(cfg: AnalysisConfig) -> str:
    return hashlib.sha1(cfg.fingerprint().encode()).hexdigest()[:12]
