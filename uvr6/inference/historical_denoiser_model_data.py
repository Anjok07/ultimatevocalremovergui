"""HistoricalDenoiserModelData: one historical recording denoiser checkpoint and its one setting.

Like MedleyVoxModelData: the file through the registry (display names and aliases), the hash
through the hash cache, the ``{"sample_rate": 22050}`` record through the metadata tables
(``Historical_Denoiser_Models/model_data/<hash>.json``, bundled for the published checkpoint).
Everything else about the network is read from the weights. A file without a record still runs:
the sample rate then follows the STFT size the weights imply (1024 points is the author's
22.05 kHz port, 2048 the paper's 44.1 kHz network), and Model Settings can change it.
"""
from __future__ import annotations

import os
from pathlib import Path

from uvr6 import constants as c
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings

SAMPLE_RATE_KEY = "sample_rate"
RATE_BY_NFFT = {1024: 22050, 2048: 44100}


def sample_rate_for_nfft(n_fft: int) -> int:
    return RATE_BY_NFFT.get(int(n_fft), 22050)


class HistoricalDenoiserModelData:
    def __init__(self, model_name: str, settings: Settings, paths: AppPaths, registry: ModelRegistry,
                 metadata: MetadataTables, is_dry_check: bool = False):
        self.settings = settings
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.is_dry_check = is_dry_check
        self.denoiser_model_name = model_name
        self.model_path = self._model_path()
        self.model_hash, self.is_model_found = self._model_hash()
        self.model_params = metadata.lookup(c.HISTORICAL_DENOISER_TYPE, self.model_hash) if self.model_hash else None
        self.recorded_sample_rate: int | None = None
        if self.model_params and self.model_params.get(SAMPLE_RATE_KEY):
            try:
                self.recorded_sample_rate = int(self.model_params[SAMPLE_RATE_KEY])
            except (TypeError, ValueError):
                self.recorded_sample_rate = None
        self.model_status = self.is_model_found

    @property
    def model_basename(self) -> str:
        return Path(self.model_path).stem if self.model_path else ""

    def sample_rate(self, n_fft: int) -> int:
        """The recorded rate, else the one the network's STFT size implies."""
        return self.recorded_sample_rate or sample_rate_for_nfft(n_fft)

    def _model_path(self) -> str:
        name = self.denoiser_model_name
        if name in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return ""
        found = self.registry.find(c.HISTORICAL_DENOISER_TYPE, name)
        if found is not None:
            return str(found.path)
        return str(self.registry.resolve_path(c.HISTORICAL_DENOISER_TYPE, name))

    def _model_hash(self) -> tuple:
        if self.model_path and os.path.isfile(self.model_path):
            return self.registry.hash_of(self.model_path), True
        return None, False
