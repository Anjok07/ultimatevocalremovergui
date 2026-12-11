"""AudioSRModelData: one AudioSR checkpoint and the run's options.

Like UniverSRModelData: the file through the registry (display names and aliases), the hash
through the hash cache, the record through the metadata tables (``AudioSR_Models/model_data/
<hash>.json``, written by Install Model or bundled for the two published checkpoints). AudioSR
carries no config file: the record only says which published model the file is, and the
network's sizes are read from the weights when it loads. An unknown hash leaves ``model_status``
False and nothing here asks the user anything. The options come from the settings: the DDIM
steps, the guidance scale, the seed, the cutoff (Auto or a frequency), the processing mode and
what a stereo file's channels are.
"""
from __future__ import annotations

import os
from pathlib import Path

from uvr6 import constants as c
from uvr6.inference.backends.audiosr import (
    CHANNELS_EACH, DEFAULT_GUIDANCE, DEFAULT_SEED, DEFAULT_STEPS, MODE_CHUNKED, UpscaleOptions,
)
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings


def cutoff_hz(choice) -> float | None:
    """The Cutoff setting as Hz: None for Auto, else the frequency ("12 kHz", "12000" or 12000)."""
    text = str(choice or "").strip().lower()
    if not text or text.startswith("auto"):
        return None
    digits = "".join(ch for ch in text.split("k")[0] if ch.isdigit() or ch == ".")
    if not digits:
        return None
    value = float(digits)
    return value * 1000.0 if "khz" in text.replace(" ", "") else value


def options_from_settings(settings: Settings) -> UpscaleOptions:
    """The run's options, each setting read defensively (the schema's defaults otherwise)."""
    try:
        steps = max(1, int(float(getattr(settings, "audiosr_steps", DEFAULT_STEPS))))
    except (TypeError, ValueError):
        steps = DEFAULT_STEPS
    try:
        guidance = float(getattr(settings, "audiosr_guidance", DEFAULT_GUIDANCE))
    except (TypeError, ValueError):
        guidance = DEFAULT_GUIDANCE
    try:
        seed = int(float(getattr(settings, "audiosr_seed", DEFAULT_SEED)))
    except (TypeError, ValueError):
        seed = DEFAULT_SEED
    mode = str(getattr(settings, "audiosr_mode", MODE_CHUNKED) or MODE_CHUNKED)
    if mode not in c.AUDIOSR_MODES:
        mode = MODE_CHUNKED
    channels = str(getattr(settings, "audiosr_channels", CHANNELS_EACH) or CHANNELS_EACH)
    if channels not in c.AUDIOSR_CHANNEL_MODES:
        channels = CHANNELS_EACH
    return UpscaleOptions(steps=steps, guidance=guidance, seed=seed,
                          cutoff_hz=cutoff_hz(getattr(settings, "audiosr_cutoff", c.AUDIOSR_CUTOFFS[0])),
                          mode=mode, channels=channels)


class AudioSRModelData:
    def __init__(self, model_name: str, settings: Settings, paths: AppPaths, registry: ModelRegistry,
                 metadata: MetadataTables, is_dry_check: bool = False):
        self.settings = settings
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.is_dry_check = is_dry_check
        self.audiosr_model_name = model_name
        self.options = options_from_settings(settings)

        self.model_path = self._model_path()
        self.model_hash, self.is_model_found = self._model_hash()
        self.model_params = metadata.lookup(c.AUDIOSR_TYPE, self.model_hash) if self.model_hash else None
        self.variant = str((self.model_params or {}).get("audiosr_variant", "")) if self.model_params else ""
        self.model_status = self.is_model_found and self.model_params is not None

    @property
    def model_basename(self) -> str:
        return Path(self.model_path).stem if self.model_path else ""

    def _model_path(self) -> str:
        name = self.audiosr_model_name
        if name in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return ""
        found = self.registry.find(c.AUDIOSR_TYPE, name)
        if found is not None:
            return str(found.path)
        return str(self.registry.resolve_path(c.AUDIOSR_TYPE, name))

    def _model_hash(self) -> tuple:
        if self.model_path and os.path.isfile(self.model_path):
            return self.registry.hash_of(self.model_path), True
        return None, False
