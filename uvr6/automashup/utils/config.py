"""Centralized configuration.

All tunable constants live here so DSP modules stay free of magic numbers.
In UVR6 nothing is saved here: the tool's settings live in UVR's own settings.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Dict

APP_NAME = "AutoMashup"
APP_VERSION = "1.0"


@dataclass
class AnalysisConfig:
    """Parameters of the analysis pipeline. Changing these invalidates caches."""

    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    # Tempo
    bpm_min: float = 60.0
    bpm_max: float = 200.0
    bpm_prior_center: float = 120.0   # log-normal prior center
    bpm_prior_width: float = 1.0      # in octaves (std of log2 distance)
    beat_tightness: float = 400.0     # DP beat tracker transition penalty
    # Chroma / key
    chroma_min_freq: float = 55.0
    chroma_max_freq: float = 4000.0
    # Segmentation
    novelty_kernel_beats: int = 16
    min_segment_beats: int = 16
    max_segments: int = 24
    beats_per_bar: int = 4

    def fingerprint(self) -> str:
        d = dataclasses.asdict(self)
        return json.dumps(d, sort_keys=True)


@dataclass
class MatchWeights:
    """Transparent weights of the compatibility scoring model."""

    tempo: float = 0.20
    stretch_penalty: float = 0.10
    harmonic: float = 0.20
    phrase: float = 0.10
    energy: float = 0.15
    spectral: float = 0.10
    rhythm_confidence: float = 0.10
    artifact_risk: float = 0.05

    def as_dict(self) -> Dict[str, float]:
        return dataclasses.asdict(self)
