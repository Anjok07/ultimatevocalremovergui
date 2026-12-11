"""MidiModelData: the transcription model the Audio to MIDI tool runs with.

The file comes through the registry (display names and aliases), like the other tool models. A
MuScriptor file describes itself (the network's sizes are read from its tensors when it loads), so
there is no config to look up: the model is usable when its file is there. Nothing here asks the
user anything.
"""
from __future__ import annotations

import os
from pathlib import Path

from uvr6 import constants as c
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import Settings


class MidiModelData:
    def __init__(self, model_name: str, settings: Settings, paths: AppPaths, registry: ModelRegistry,
                 metadata: MetadataTables, is_dry_check: bool = False):
        self.settings = settings
        self.paths = paths
        self.registry = registry
        self.metadata = metadata
        self.is_dry_check = is_dry_check
        self.midi_model_name = model_name
        self.model_path = self._model_path()
        self.is_model_found = bool(self.model_path) and os.path.isfile(self.model_path)
        self.model_status = self.is_model_found

    @property
    def model_basename(self) -> str:
        return Path(self.model_path).stem if self.model_path else ""

    def _model_path(self) -> str:
        name = self.midi_model_name
        if name in (c.CHOOSE_MODEL, c.NO_MODEL, "", None):
            return ""
        found = self.registry.find(c.MIDI_TYPE, name)
        if found is not None:
            return str(found.path)
        return str(self.registry.resolve_path(c.MIDI_TYPE, name))
