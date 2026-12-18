"""What every panel and dialog needs from the window."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from PySide6.QtCore import QObject, Signal

from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths
from uvr6.settings import PresetStore, Settings, SettingsStore
from uvr6.ui.binding import SettingsBinder
from uvr6.ui.widgets.common import HoverHint


class UISignals(QObject):
    models_changed = Signal()          # registry rescanned
    metadata_changed = Signal()        # the model data tables changed: every family is looked up again
    presets_changed = Signal()         # saved settings or ensembles changed
    process_method_changed = Signal(str)
    online_state_changed = Signal(bool)
    theme_changed = Signal()           # theme or UI scale re-applied
    advanced_changed = Signal(bool)    # Basic / Advanced controls on the main window
    process_log_changed = Signal()     # a run began or ended in the Process Log (emitted from the worker, queued)
    profile_changed = Signal()         # the performance profile, the device choice or the probed device changed:
                                       # every box a profile may decide (the drawers, the Settings Guide pages) relocks


@dataclass
class UIContext:
    paths: AppPaths
    settings: Settings
    settings_store: SettingsStore
    presets: PresetStore
    registry: ModelRegistry
    metadata: MetadataTables
    binder: SettingsBinder
    hints: HoverHint
    signals: UISignals = field(default_factory=UISignals)
    is_online: bool = False
    is_gpu_available: bool | None = None     # None until the window's device probe has asked torch
    is_processing: Callable[[], bool] = lambda: False
    adding_models: Callable[[], str] = lambda: ""     # "download" or "install" while a model comes in (Delete Models waits)
    waveforms: object = None     # the WaveformCache every window shares, made on first use
    favorites: object = None     # the FavoriteStore (uvr6.models.favorites), made by build_context
    gpu_device_info: object = None   # the probed GPU (uvr6.inference.performance.DeviceInfo), None until probed or absent
    models_loaded: object = None     # the one ModelCache of the application: the last network stays loaded
    process_log_listening: bool = False   # the Process Log tells signals.process_log_changed at run boundaries

    def model_cache(self):
        """The ModelCache every job shares: a job on the model the last one used skips the load."""
        if self.models_loaded is None:
            from uvr6.inference.model_cache import ModelCache

            self.models_loaded = ModelCache()
        return self.models_loaded

    def waveform_cache(self):
        """The one WaveformCache (peaks and durations off the GUI thread) of this application."""
        if self.waveforms is None:
            from uvr6.ui.waveform.cache import WaveformCache

            self.waveforms = WaveformCache()
        return self.waveforms

    def save_settings(self) -> None:
        try:
            self.settings_store.save(self.settings)
        except OSError:
            pass
