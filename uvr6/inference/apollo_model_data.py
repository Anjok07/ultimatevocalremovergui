"""ApolloModelData: one Apollo restoration model and its network parameters.

UVR5's ApolloModelData read the Tk root for the alias mapper and opened the
parameter dialog for an unknown hash. UVR6 resolves the file through the
registry (display names and .uvralias aliases), the hash through the hash
cache, and the ``{"config_yaml": ...}`` record through the metadata tables
(``Apollo_Models/model_data/<hash>.json``). The yaml's ``model`` section
gives the four constructor arguments. When the hash is unknown
``model_status`` is False and the UI offers the setup dialog, nothing here
asks the user anything.
"""
from __future__ import annotations

import logging
import os

import yaml

from uvr6 import constants as c
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings

log = logging.getLogger(__name__)

PARAM_KEYS = ("sr", "win", "feature_dim", "layer")


class ApolloModelData:
    def __init__(self, apollo_model: str, settings: Settings, paths: AppPaths, registry: ModelRegistry,
                 metadata: MetadataTables, is_dry_check: bool = False):
        self.settings = settings
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.is_dry_check = is_dry_check
        self.is_model_status = False
        self.apollo_model_name = apollo_model
        self.extracted_params, self.config = None, None
        self.config_yaml: str | None = None
        self.is_param_changed = False
        self.apollo_overlap = int(float(settings.apollo_overlap))
        self.apollo_chunk_size = int(float(settings.apollo_chunk_size))

        self.get_model_path()
        self.model_path = self.apollo_model_location
        self.model_hash, self.is_model_found = self.get_model_hash()
        self.model_hash_dir = str(metadata.override_path(c.APOLLO_TYPE, self.model_hash)) if self.model_hash else None
        self.model_params = self.get_model_data()

        if self.model_params:
            self.config_yaml = self.model_params.get("config_yaml")
            config_path = metadata.apollo_config_path(self.config_yaml) if self.config_yaml else None
            if config_path is not None:
                self.extracted_params, self.config = self.extract_model_params(config_path)

        self.is_model_status = True if self.extracted_params else False
        # UVR5 kept the file check in model_status and the parameter check in is_model_status.
        # One flag is enough for the runner and the UI: the model runs only when both hold.
        self.model_status = self.is_model_status

    # ------------------------------------------------------------------ UVR5 steps
    def get_model_path(self) -> None:
        name = self.apollo_model_name
        if name in (c.CHOOSE_MODEL, c.NO_MODEL, ""):
            self.apollo_model_location = ""
            return
        found = self.registry.find(c.APOLLO_TYPE, name)
        if found is not None:
            self.apollo_model_location = str(found.path)
        else:
            self.apollo_model_location = str(self.registry.resolve_path(c.APOLLO_TYPE, name))

    def get_model_hash(self) -> tuple[str | None, bool]:
        """(hash, file found). The registry's hash cache uses UVR5's scheme."""
        if self.apollo_model_location and os.path.isfile(self.apollo_model_location):
            return self.registry.hash_of(self.apollo_model_location), True
        return None, False

    def get_model_data(self) -> dict | None:
        if not self.is_model_found:
            return None
        return self.metadata.lookup(c.APOLLO_TYPE, self.model_hash)

    @staticmethod
    def extract_model_params(config_path) -> tuple[dict | None, dict | None]:
        """UVR5 extract_model_params: the four network arguments from the yaml's model section."""
        extracted_params, config = None, None
        try:
            with open(config_path, "r", encoding="utf-8") as file:
                config = yaml.safe_load(file)
            model_params = config.get("model", {})
            extracted_params = {key: model_params.get(key) for key in PARAM_KEYS}
        except Exception as e:
            log.warning("could not read Apollo config %s: %s", config_path, e)
            return None, None
        if any(extracted_params[key] is None for key in PARAM_KEYS):
            # A half empty dict would only fail later, inside the network constructor.
            log.warning("Apollo config %s has no usable model section", config_path)
            return None, config
        return extracted_params, config

    # ------------------------------------------------------------------ helpers
    @property
    def model_basename(self) -> str:
        return os.path.splitext(os.path.basename(self.model_path))[0] if self.model_path else self.apollo_model_name

    def __repr__(self) -> str:
        return f"ApolloModelData({self.apollo_model_name!r}, status={self.model_status})"
