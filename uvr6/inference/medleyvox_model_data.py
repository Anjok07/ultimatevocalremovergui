"""MedleyVoxModelData: one MedleyVox voice separation model and its network arguments.

Like ApolloModelData: the file through the registry (display names and aliases), the hash through
the hash cache, the ``{"config_yaml": "<name>.json"}`` record through the metadata tables
(``MedleyVox_Models/model_data/<hash>.json``, the key is the one UVR5 used for a model's config
file whatever its format), and the json's ``args`` give the network. An unknown hash leaves
``model_status`` False and nothing here asks the user anything.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from uvr6 import constants as c
from uvr6.archs.medleyvox import model_args_from_json
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings

log = logging.getLogger(__name__)

MODE_WHOLE = "Whole file"
MODE_CHUNKED = "Chunked"
MODES = (MODE_WHOLE, MODE_CHUNKED)


class MedleyVoxModelData:
    def __init__(self, model_name: str, settings: Settings, paths: AppPaths, registry: ModelRegistry,
                 metadata: MetadataTables, is_dry_check: bool = False):
        self.settings = settings
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.is_dry_check = is_dry_check
        self.medleyvox_model_name = model_name
        self.model_args: dict | None = None
        self.config_name: str | None = None
        # an unset or unknown mode is the default, Chunked
        self.mode = str(getattr(settings, "medleyvox_mode", MODE_CHUNKED) or MODE_CHUNKED)
        if self.mode not in MODES:
            self.mode = MODE_CHUNKED

        self.model_path = self._model_path()
        self.model_hash, self.is_model_found = self._model_hash()
        self.model_params = metadata.lookup(c.MEDLEYVOX_TYPE, self.model_hash) if self.model_hash else None
        if self.model_params:
            self.config_name = self.model_params.get("config_yaml")
            if self.config_name:
                config_path = metadata.medleyvox_config_path(self.config_name)
                self.model_args = self.extract_model_args(config_path)
        self.model_status = bool(self.model_args)

    @property
    def model_basename(self) -> str:
        return Path(self.model_path).stem if self.model_path else ""

    def _model_path(self) -> str:
        name = self.medleyvox_model_name
        if name in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return ""
        found = self.registry.find(c.MEDLEYVOX_TYPE, name)
        if found is not None:
            return str(found.path)
        return str(self.registry.resolve_path(c.MEDLEYVOX_TYPE, name))

    def _model_hash(self) -> tuple:
        if self.model_path and os.path.isfile(self.model_path):
            return self.registry.hash_of(self.model_path), True
        return None, False

    @staticmethod
    def extract_model_args(config_path) -> dict | None:
        """The ``args`` of the repository's json, None when the file is missing or not one."""
        try:
            if config_path is None or not Path(config_path).is_file():
                return None
            return model_args_from_json(config_path)
        except (OSError, ValueError, KeyError) as e:
            log.warning("could not read MedleyVox config %s: %s", config_path, e)
            return None
