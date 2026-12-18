"""Where UVR6 keeps things.

UVR5 kept everything next to UVR.py: models, settings (data.pkl), temp
folders, saved presets. UVR6 separates the application files (read only
once installed) from user data, but keeps the model folder layout and
every file name so an existing UVR5 models folder works unchanged.

    base_dir        the application (repo checkout or frozen bundle)
    resources_dir   fonts, images, chimes, bundled JSON tables
    models_dir      models/ with VR_Models, MDX_Net_Models, Demucs_Models, Apollo_Models
    user_data_dir   settings, hash cache, logs, saved presets, saved ensembles
    temp_dir        ensemble temps and sample clips

Override the models folder with the UVR_MODELS_DIR environment variable or
the --models-dir flag. Override user data with UVR_USER_DATA_DIR or --user-data-dir.

The built Mac app is the one exception to "models in the application": a Mac app is replaced
as a whole when a newer one is dragged over it, and models kept inside it would go with the
old one. So the built Mac app keeps its models folder beside the settings, in the user data
folder (``models_beside_settings``). Windows and a source checkout are as they were.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from uvr6.constants import IS_MACOS, IS_WINDOWS


def _frozen_base() -> Path | None:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return None


def default_base_dir() -> Path:
    frozen = _frozen_base()
    if frozen:
        return frozen
    return Path(__file__).resolve().parent.parent


def models_beside_settings() -> bool:
    """Whether the models folder belongs in the user data folder: only in the built Mac app.

    Dragging a newer UVR over the one in Applications replaces the whole app, so a models folder
    inside it (Contents/Frameworks/models) would be thrown away with every update, and each
    model's own settings file with it. Beside the settings (~/Library/Application Support/UVR/models)
    every model outlives the app. The Windows installer updates its folder in place and keeps
    <app>/models, and a source checkout keeps <checkout>/models, on a Mac as well."""
    return IS_MACOS and _frozen_base() is not None


def default_user_data_dir(app_name: str = "UVR") -> Path:
    env = os.environ.get("UVR_USER_DATA_DIR")
    if env:
        return Path(env)
    if IS_WINDOWS:
        root = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif IS_MACOS:
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return root / app_name


@dataclass
class AppPaths:
    base_dir: Path = field(default_factory=default_base_dir)
    user_data_dir: Path = field(default_factory=default_user_data_dir)
    models_dir: Path | None = None

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir)
        self.user_data_dir = Path(self.user_data_dir)
        if self.models_dir is None:
            env = os.environ.get("UVR_MODELS_DIR")
            self.models_dir = Path(env) if env else self.base_dir / "models"
            if not env and models_beside_settings():
                self.models_dir = self.user_data_dir / "models"      # the built Mac app only
        self.models_dir = Path(self.models_dir)

    # --- application files -------------------------------------------------
    @property
    def package_dir(self) -> Path:
        return Path(__file__).resolve().parent

    @property
    def resources_dir(self) -> Path:
        return self.package_dir / "ui" / "resources"

    @property
    def vr_modelparams_dir(self) -> Path:
        return self.package_dir / "archs" / "vr_network" / "modelparams"

    @property
    def bundled_data_dir(self) -> Path:
        """Bundled copies of the model tables, name mappers and MDX23C configs.

        UVR5 shipped these inside the models folder and refreshed them from
        GitHub. UVR6 bundles a copy with the package so a fresh install with
        an empty models folder still recognizes every known model. Files in
        the models folder take priority when both exist.
        """
        return self.package_dir / "data"

    @property
    def bundled_vr_hash_json(self) -> Path:
        return self.bundled_data_dir / "vr_model_data.json"

    @property
    def bundled_mdx_hash_json(self) -> Path:
        return self.bundled_data_dir / "mdx_model_data.json"

    @property
    def bundled_medleyvox_hash_json(self) -> Path:
        return self.bundled_data_dir / "medleyvox_model_data.json"

    @property
    def bundled_universr_hash_json(self) -> Path:
        return self.bundled_data_dir / "universr_model_data.json"

    @property
    def bundled_apollo_hash_json(self) -> Path:
        return self.bundled_data_dir / "apollo_model_data.json"

    @property
    def bundled_apollo_config_dir(self) -> Path:
        """The configs of the Apollo models in the Download Center (data/apollo_configs)."""
        return self.bundled_data_dir / "apollo_configs"

    @property
    def bundled_historical_denoiser_hash_json(self) -> Path:
        return self.bundled_data_dir / "historical_denoiser_model_data.json"

    @property
    def bundled_audiosr_hash_json(self) -> Path:
        return self.bundled_data_dir / "audiosr_model_data.json"

    @property
    def bundled_mdx_name_mapper_json(self) -> Path:
        return self.bundled_data_dir / "mdx_model_name_mapper.json"

    @property
    def bundled_demucs_name_mapper_json(self) -> Path:
        return self.bundled_data_dir / "demucs_model_name_mapper.json"

    @property
    def bundled_mdx_c_config_dir(self) -> Path:
        return self.bundled_data_dir / "mdx_c_configs"

    # --- model folders (UVR5 layout) --------------------------------------
    @property
    def vr_models_dir(self) -> Path:
        return self.models_dir / "VR_Models"

    @property
    def mdx_models_dir(self) -> Path:
        return self.models_dir / "MDX_Net_Models"

    @property
    def demucs_models_dir(self) -> Path:
        return self.models_dir / "Demucs_Models"

    @property
    def demucs_newer_repo_dir(self) -> Path:
        return self.demucs_models_dir / "v3_v4_repo"

    @property
    def apollo_models_dir(self) -> Path:
        return self.models_dir / "Apollo_Models"

    @property
    def apollo_config_dir(self) -> Path:
        return self.apollo_models_dir / "model_configs"

    @property
    def medleyvox_models_dir(self) -> Path:
        return self.models_dir / "MedleyVox_Models"

    @property
    def medleyvox_config_dir(self) -> Path:
        return self.medleyvox_models_dir / "model_configs"

    @property
    def medleyvox_hash_dir(self) -> Path:
        return self.medleyvox_models_dir / "model_data"

    @property
    def medleyvox_alias_dir(self) -> Path:
        return self.medleyvox_hash_dir / "model_alias_data"

    @property
    def historical_denoiser_models_dir(self) -> Path:
        return self.models_dir / "Historical_Denoiser_Models"

    @property
    def historical_denoiser_hash_dir(self) -> Path:
        return self.historical_denoiser_models_dir / "model_data"

    @property
    def historical_denoiser_alias_dir(self) -> Path:
        return self.historical_denoiser_hash_dir / "model_alias_data"

    @property
    def audiosr_models_dir(self) -> Path:
        return self.models_dir / "AudioSR_Models"

    @property
    def audiosr_hash_dir(self) -> Path:
        return self.audiosr_models_dir / "model_data"

    @property
    def audiosr_alias_dir(self) -> Path:
        return self.audiosr_hash_dir / "model_alias_data"

    @property
    def universr_models_dir(self) -> Path:
        return self.models_dir / "UniverSR_Models"

    @property
    def universr_config_dir(self) -> Path:
        return self.universr_models_dir / "model_configs"

    @property
    def universr_hash_dir(self) -> Path:
        return self.universr_models_dir / "model_data"

    @property
    def universr_alias_dir(self) -> Path:
        return self.universr_hash_dir / "model_alias_data"

    @property
    def midi_models_dir(self) -> Path:
        """The music to MIDI transcription models: MuScriptor's .safetensors files."""
        return self.models_dir / "MIDI_Models"

    @property
    def midi_hash_dir(self) -> Path:
        return self.midi_models_dir / "model_data"

    @property
    def midi_alias_dir(self) -> Path:
        return self.midi_hash_dir / "model_alias_data"

    @property
    def vr_hash_dir(self) -> Path:
        return self.vr_models_dir / "model_data"

    @property
    def mdx_hash_dir(self) -> Path:
        return self.mdx_models_dir / "model_data"

    @property
    def apollo_hash_dir(self) -> Path:
        return self.apollo_models_dir / "model_data"

    @property
    def mdx_c_config_dir(self) -> Path:
        return self.mdx_hash_dir / "mdx_c_configs"

    @property
    def vr_hash_json(self) -> Path:
        return self.vr_hash_dir / "model_data.json"

    @property
    def mdx_hash_json(self) -> Path:
        return self.mdx_hash_dir / "model_data.json"

    @property
    def mdx_name_mapper_json(self) -> Path:
        return self.mdx_hash_dir / "model_name_mapper.json"

    @property
    def demucs_name_mapper_json(self) -> Path:
        return self.demucs_models_dir / "model_data" / "model_name_mapper.json"

    @property
    def vr_alias_dir(self) -> Path:
        return self.vr_hash_dir / "model_alias_data"

    @property
    def mdx_alias_dir(self) -> Path:
        return self.mdx_hash_dir / "model_alias_data"

    @property
    def apollo_alias_dir(self) -> Path:
        return self.apollo_hash_dir / "model_alias_data"

    @property
    def denoiser_model_path(self) -> Path:
        return self.vr_models_dir / "UVR-DeNoise-Lite.pth"

    @property
    def deverber_model_path(self) -> Path:
        return self.vr_models_dir / "UVR-DeEcho-DeReverb.pth"

    @property
    def mdx_mixer_path(self) -> Path:
        return self.mdx_models_dir / "mixer_val.ckpt"

    # --- user data ----------------------------------------------------------
    @property
    def settings_file(self) -> Path:
        return self.user_data_dir / "settings.json"

    @property
    def legacy_settings_pickle(self) -> Path:
        """UVR5's data.pkl, read once for migration and never written."""
        return self.base_dir / "data.pkl"

    @property
    def hash_cache_file(self) -> Path:
        return self.user_data_dir / "model_hash_cache.json"

    @property
    def favorites_file(self) -> Path:
        return self.user_data_dir / "favorites.json"

    @property
    def saved_settings_dir(self) -> Path:
        return self.user_data_dir / "saved_settings"

    @property
    def saved_ensembles_dir(self) -> Path:
        return self.user_data_dir / "saved_ensembles"

    @property
    def legacy_saved_settings_dir(self) -> Path:
        return self.base_dir / "gui_data" / "saved_settings"

    @property
    def legacy_saved_ensembles_dir(self) -> Path:
        return self.base_dir / "gui_data" / "saved_ensembles"

    @property
    def packs_dir(self) -> Path:
        """Signed network packs (``uvr6.packs``). The loader makes the folder when it first needs it."""
        return self.user_data_dir / "packs"

    @property
    def languages_dir(self) -> Path:
        """The installed language packs (``uvr6.ui.language_packs``). Made when the first one is installed."""
        return self.user_data_dir / "languages"

    @property
    def logs_dir(self) -> Path:
        return self.user_data_dir / "logs"

    @property
    def temp_dir(self) -> Path:
        return self.user_data_dir / "temp"

    # The two working folders below belong to one process: each running UVR (a window, a second
    # window, the command line) works in a folder named after its process id and removes only that
    # one when it closes, so a window that closes never removes the per model stems and the clips
    # of another window's run in progress.
    @property
    def ensemble_temp_root(self) -> Path:
        return self.temp_dir / "ensemble_temps"

    @property
    def sample_clip_root(self) -> Path:
        return self.temp_dir / "temp_sample_clips"

    @property
    def alternates_root(self) -> Path:
        """Second versions of outputs for the results player (the instrumental before the De-mudder)."""
        return self.temp_dir / "alternates"

    @property
    def alternates_dir(self) -> Path:
        return self.alternates_root / str(os.getpid())

    @property
    def ensemble_temp_dir(self) -> Path:
        return self.ensemble_temp_root / str(os.getpid())

    @property
    def sample_clip_dir(self) -> Path:
        return self.sample_clip_root / str(os.getpid())

    @property
    def download_temp_dir(self) -> Path:
        return self.temp_dir / "downloads"

    @property
    def default_export_dir(self) -> Path:
        return Path.home() / "UVR Conversions"

    def ensure_dirs(self) -> None:
        for d in (
            self.user_data_dir, self.saved_settings_dir, self.saved_ensembles_dir, self.logs_dir,
            self.temp_dir, self.ensemble_temp_dir, self.sample_clip_dir, self.download_temp_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        self.remove_stale_temp()
        for d in (
            self.vr_models_dir, self.mdx_models_dir, self.demucs_models_dir, self.demucs_newer_repo_dir,
            self.apollo_models_dir, self.apollo_config_dir, self.vr_hash_dir, self.mdx_hash_dir,
            self.apollo_hash_dir, self.mdx_c_config_dir, self.vr_alias_dir, self.mdx_alias_dir,
            self.apollo_alias_dir, self.demucs_models_dir / "model_data",
            self.medleyvox_models_dir, self.medleyvox_config_dir, self.medleyvox_hash_dir, self.medleyvox_alias_dir,
            self.universr_models_dir, self.universr_config_dir, self.universr_hash_dir, self.universr_alias_dir,
            self.historical_denoiser_models_dir, self.historical_denoiser_hash_dir, self.historical_denoiser_alias_dir,
            self.audiosr_models_dir, self.audiosr_hash_dir, self.audiosr_alias_dir,
            self.midi_models_dir, self.midi_hash_dir, self.midi_alias_dir,
        ):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                # A read only install location is fine, the registry copes with missing folders.
                pass

    def remove_stale_temp(self, now: float | None = None) -> list[Path]:
        """Remove what processes that no longer exist left in the two working folders (a crash, a
        kill, a command line run, which has no window to close). Returns what was removed.

        Only entries directly inside ``<user data>/temp/ensemble_temps`` and
        ``<user data>/temp/temp_sample_clips`` are ever looked at, and never this process's own.
        A folder named after a process id goes when that process is gone. One whose process cannot
        be asked about stays unless it is older than ``STALE_TEMP_SECONDS``, and so does anything
        an older build left there under another name. A link is never followed or removed."""
        import shutil
        import time

        now = time.time() if now is None else now
        own = str(os.getpid())
        removed: list[Path] = []
        for root in (self.ensemble_temp_root, self.sample_clip_root, self.alternates_root):
            if root.parent != self.temp_dir or root.is_symlink():
                continue
            try:
                entries = list(root.iterdir())
            except OSError:
                continue
            for entry in entries:
                try:
                    if entry.name == own or entry.is_symlink() or getattr(entry, "is_junction", lambda: False)():
                        continue
                    state = process_state(int(entry.name)) if entry.name.isdigit() and entry.is_dir() else PROCESS_UNKNOWN
                    if state == PROCESS_ALIVE:
                        continue
                    if state == PROCESS_UNKNOWN and now - entry.stat().st_mtime < STALE_TEMP_SECONDS:
                        continue
                    if entry.is_dir():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink()
                    removed.append(entry)
                except (OSError, ValueError):
                    continue
        return removed


STALE_TEMP_SECONDS = 24 * 3600       # how old a working folder nobody can vouch for must be before it goes
PROCESS_ALIVE, PROCESS_GONE, PROCESS_UNKNOWN = "alive", "gone", "unknown"


def process_state(pid: int) -> str:
    """Whether a process with this id exists: alive, gone, or unknown when the system will not say."""
    if pid <= 0:
        return PROCESS_UNKNOWN
    if IS_WINDOWS:
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                error = ctypes.get_last_error()
                if error == 87:                                      # ERROR_INVALID_PARAMETER: no such process
                    return PROCESS_GONE
                return PROCESS_ALIVE if error == 5 else PROCESS_UNKNOWN     # 5: it exists and is not ours to open
            try:
                code = wintypes.DWORD()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return PROCESS_UNKNOWN
                return PROCESS_ALIVE if code.value == 259 else PROCESS_GONE   # 259: STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:  # noqa: BLE001 (no answer is an answer: the folder then waits out its age)
            return PROCESS_UNKNOWN
    try:
        os.kill(pid, 0)
        return PROCESS_ALIVE
    except ProcessLookupError:
        return PROCESS_GONE
    except PermissionError:
        return PROCESS_ALIVE
    except OSError:
        return PROCESS_UNKNOWN
