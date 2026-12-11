"""UniverSRModelData: one UniverSR upscaling model, its yaml config and the run's sampling options.

Like MedleyVoxModelData: the file through the registry (display names and aliases), the hash
through the hash cache, the ``{"config_yaml": "<name>.yaml"}`` record through the metadata tables
(``UniverSR_Models/model_data/<hash>.json``), and the yaml's ``model``, ``transform`` and ``path``
sections give the network. The sampling options come from the settings: the input bandwidth
(Auto, or one of the model's rates), the ODE method and steps, the guidance scale and the seed.
An unknown hash leaves ``model_status`` False and nothing here asks the user anything.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from uvr6 import constants as c
from uvr6.archs.universr import model_config_from_yaml
from uvr6.inference.backends.universr import (
    DEFAULT_GUIDANCE, DEFAULT_METHOD, DEFAULT_SEED, DEFAULT_STEPS, UpscaleOptions,
)
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings

log = logging.getLogger(__name__)


def bandwidth_hz(choice) -> int | None:
    """The Input Bandwidth setting as Hz: None for Auto, else the rate ("16 kHz" or 16000)."""
    text = str(choice or "").strip().lower()
    if not text or text.startswith("auto"):
        return None
    digits = "".join(ch for ch in text.split("k")[0] if ch.isdigit() or ch == ".")
    if not digits:
        return None
    value = float(digits)
    return int(round(value * 1000)) if "khz" in text.replace(" ", "") else int(round(value))


def options_from_settings(settings: Settings) -> UpscaleOptions:
    """The run's sampling options, each setting read defensively (the schema's defaults otherwise)."""
    method = str(getattr(settings, "universr_ode_method", DEFAULT_METHOD) or DEFAULT_METHOD).strip().lower()
    if method not in c.UNIVERSR_ODE_METHODS:
        method = DEFAULT_METHOD
    try:
        steps = max(1, int(float(getattr(settings, "universr_ode_steps", DEFAULT_STEPS))))
    except (TypeError, ValueError):
        steps = DEFAULT_STEPS
    try:
        guidance = float(getattr(settings, "universr_guidance", DEFAULT_GUIDANCE))
    except (TypeError, ValueError):
        guidance = DEFAULT_GUIDANCE
    try:
        seed = int(float(getattr(settings, "universr_seed", DEFAULT_SEED)))
    except (TypeError, ValueError):
        seed = DEFAULT_SEED
    return UpscaleOptions(bandwidth=bandwidth_hz(getattr(settings, "universr_bandwidth", c.UNIVERSR_BANDWIDTHS[0])),
                          method=method, steps=steps, guidance=guidance, seed=seed)


class UniverSRModelData:
    def __init__(self, model_name: str, settings: Settings, paths: AppPaths, registry: ModelRegistry,
                 metadata: MetadataTables, is_dry_check: bool = False):
        self.settings = settings
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.is_dry_check = is_dry_check
        self.universr_model_name = model_name
        self.model_config: dict | None = None
        self.config_name: str | None = None
        self.options = options_from_settings(settings)

        self.model_path = self._model_path()
        self.model_hash, self.is_model_found = self._model_hash()
        self.model_params = metadata.lookup(c.UNIVERSR_TYPE, self.model_hash) if self.model_hash else None
        if self.model_params:
            self.config_name = self.model_params.get("config_yaml")
            if self.config_name:
                self.model_config = self.extract_model_config(metadata.universr_config_path(self.config_name))
        self.model_status = bool(self.model_config)

    @property
    def model_basename(self) -> str:
        return Path(self.model_path).stem if self.model_path else ""

    def _model_path(self) -> str:
        name = self.universr_model_name
        if name in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return ""
        found = self.registry.find(c.UNIVERSR_TYPE, name)
        if found is not None:
            return str(found.path)
        return str(self.registry.resolve_path(c.UNIVERSR_TYPE, name))

    def _model_hash(self) -> tuple:
        if self.model_path and os.path.isfile(self.model_path):
            return self.registry.hash_of(self.model_path), True
        return None, False

    @staticmethod
    def extract_model_config(config_path) -> dict | None:
        """The checked sections of the repository's yaml, None when the file is missing or not one."""
        try:
            if config_path is None or not Path(config_path).is_file():
                return None
            return model_config_from_yaml(config_path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("could not read UniverSR config %s: %s", config_path, e)
            return None
