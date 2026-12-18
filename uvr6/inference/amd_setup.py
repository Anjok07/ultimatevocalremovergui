"""The AMD ROCm build on Windows: what it needs to run on a user's Radeon card.

Three things apply to a Radeon card that sits beside a processor's integrated graphics:

1. Two different AMD graphics devices in one process end it. AMD's runtime lists the integrated
   graphics first, so UVR's Default would use it, and the first use of the real card after that
   is an access violation inside AMD's library. With the integrated device hidden from the process
   (``HIP_VISIBLE_DEVICES``) the real card works. ``hide_integrated`` does that before torch is
   loaded, from what AMD's own ``hipInfo.exe`` reports (``isIntegrated``).
2. AMD's MIOpen library compiles its kernels on the user's machine and needs the C++ standard
   headers of a developer's installation (``type_traits`` not found): without them every
   convolution, batch norm and LSTM fails with ``miopenStatusUnknownError``. With it off (torch's switch for cuDNN,
   which the ROCm build reuses for MIOpen) torch's own precompiled kernels do the same work.
3. torch's fast attention kernels on ROCm do not run float32 on Windows ("No available kernel",
   or "invalid argument" from the memory efficient one). The plain math kernel does.

``configure_torch`` applies 2 and 3. It reads flags and sets flags, nothing per chunk.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

VISIBLE = "HIP_VISIBLE_DEVICES"
CACHE_FILE = "amd_devices.json"
PROBE_TIMEOUT_SECONDS = 30
_configured = False


# ------------------------------------------------------------------ the integrated graphics
def hipinfo_path(base_dir=None) -> Path | None:
    """AMD's device lister inside this copy of UVR, None in a build without ROCm."""
    roots = []
    if base_dir:
        roots.append(Path(base_dir))
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).parent)
        if getattr(sys, "_MEIPASS", None):
            roots.append(Path(sys._MEIPASS))
    else:
        try:
            import importlib.util

            spec = importlib.util.find_spec("_rocm_sdk_core")
            if spec is not None and spec.submodule_search_locations:
                roots.append(Path(list(spec.submodule_search_locations)[0]).parent)
        except (ImportError, ValueError):
            pass
    for root in roots:
        exe = root / "_rocm_sdk_core" / "bin" / "hipInfo.exe"
        if exe.is_file():
            return exe
    return None


def parse_hipinfo(text: str) -> list[dict]:
    """The devices of a hipInfo report: [{"index": 0, "name": ..., "integrated": bool}, ...]."""
    devices: list[dict] = []
    for line in str(text).splitlines():
        key, _, value = line.partition(":") if ":" in line else (line, "", "")
        key, value = key.strip(), value.strip()
        if line.strip().startswith("device#"):
            try:
                devices.append({"index": int(line.split()[-1]), "name": "", "integrated": False})
            except ValueError:
                continue
        elif devices and key == "Name":
            devices[-1]["name"] = value
        elif devices and key == "isIntegrated":
            devices[-1]["integrated"] = value.strip() not in ("0", "")
    return devices


def visible_devices(devices: list[dict]) -> str:
    """What HIP_VISIBLE_DEVICES should be for these devices: the real cards when integrated
    graphics sit beside them, "" when nothing needs hiding (one kind only, or nothing found)."""
    real = [d["index"] for d in devices if not d.get("integrated")]
    integrated = [d for d in devices if d.get("integrated")]
    if not real or not integrated:
        return ""
    return ",".join(str(i) for i in real)


def _adapter_names() -> list[str]:
    """The display adapters Windows knows, as a key for the cache: a card put in or taken out
    asks AMD's lister again."""
    names: list[str] = []
    try:
        import winreg

        root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as key:
            for i in range(64):
                try:
                    sub = winreg.EnumKey(key, i)
                except OSError:
                    break
                try:
                    with winreg.OpenKey(key, sub) as device:
                        names.append(str(winreg.QueryValueEx(device, "DriverDesc")[0]))
                except OSError:
                    continue
    except (ImportError, OSError):
        pass
    return sorted(names)


def _driver_versions() -> list[str]:
    """The display drivers' versions, the second key of the cache: a driver put in or updated can
    change what AMD's lister sees (a card it did not list before), though no adapter's name changes."""
    found: list[str] = []
    try:
        import winreg

        root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as key:
            for i in range(64):
                try:
                    sub = winreg.EnumKey(key, i)
                except OSError:
                    break
                try:
                    with winreg.OpenKey(key, sub) as device:
                        name = str(winreg.QueryValueEx(device, "DriverDesc")[0])
                        try:
                            version = str(winreg.QueryValueEx(device, "DriverVersion")[0])
                        except OSError:
                            version = ""
                        found.append(f"{name}={version}")
                except OSError:
                    continue
    except (ImportError, OSError):
        pass
    return sorted(found)


def _kept_answer_holds(saved: dict, adapters: list[str], drivers: list[str]) -> bool:
    """Whether the answer kept from an earlier start still stands. Not after a change of the adapters or
    of a driver. And never an answer that hides nothing while Windows shows two AMD adapters: AMD's lister
    may not have seen the card yet (its driver not in, the computer not restarted), and with both devices
    in one process every run ends in an access violation. Asking again costs under a second."""
    if saved.get("adapters") != adapters or saved.get("drivers") != drivers or not isinstance(saved.get("visible"), str):
        return False
    amd = [name for name in adapters if "radeon" in name.lower() or "amd" in name.lower()]
    return bool(saved["visible"]) or len(amd) < 2


# The installed app's folder holds an old C++ runtime (msvcp140.dll 14.16, from the Python that
# PyInstaller packed). The frozen app tells Windows to look for DLLs in that folder
# (SetDllDirectory), and a child process inherits it, so hipInfo.exe, built with a newer compiler,
# would load the old runtime and die with an access violation inside msvcp140.dll. While
# hipInfo is started, the DLL folder is put back to Windows' own, hipInfo runs in its own folder
# and the app folder is left out of its PATH: it then loads the system's current runtime.
def _app_dirs() -> list[str]:
    dirs = []
    if getattr(sys, "frozen", False):
        dirs.append(os.path.normcase(os.path.normpath(str(Path(sys.executable).parent))))
        if getattr(sys, "_MEIPASS", None):
            dirs.append(os.path.normcase(os.path.normpath(str(sys._MEIPASS))))
    return dirs


def _child_env(exe: Path) -> dict:
    env = dict(os.environ)
    env.pop(VISIBLE, None)
    leave_out = set(_app_dirs())
    parts = [p for p in env.get("PATH", "").split(os.pathsep)
             if p and os.path.normcase(os.path.normpath(p)) not in leave_out]
    env["PATH"] = os.pathsep.join([str(exe.parent)] + parts)
    return env


class _WindowsDllFolder:
    """Puts the DLL folder of this process back to Windows' own while a child starts, and restores
    the app's afterwards. Nothing happens outside Windows or when no folder was set."""

    def __enter__(self):
        self.previous = None
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            buffer = ctypes.create_unicode_buffer(32768)
            if kernel32.GetDllDirectoryW(32768, buffer) and buffer.value:
                self.previous = buffer.value
                kernel32.SetDllDirectoryW(None)
        except Exception:  # noqa: BLE001 (not Windows, or no ctypes: start the child as it is)
            self.previous = None
        return self

    def __exit__(self, *exc):
        if self.previous:
            try:
                import ctypes

                ctypes.windll.kernel32.SetDllDirectoryW(self.previous)
            except Exception as e:  # noqa: BLE001
                log.warning("the DLL folder could not be restored: %s", e)
        return False


def _ask_hipinfo(exe: Path) -> list[dict]:
    from uvr6.platform import subprocess_no_window_flags

    with _WindowsDllFolder():
        done = subprocess.run([str(exe)], capture_output=True, text=True, errors="replace", timeout=PROBE_TIMEOUT_SECONDS,
                              env=_child_env(exe), cwd=str(exe.parent), creationflags=subprocess_no_window_flags(), stdin=subprocess.DEVNULL)
    devices = parse_hipinfo(done.stdout)
    if not devices and done.returncode:
        log.warning("AMD's device lister ended with code %s and listed no device", done.returncode)
    return devices


def hide_integrated(paths=None) -> str:
    """Before torch is loaded: when this is the AMD build and integrated graphics sit beside a real
    Radeon card, hide the integrated device from this process. Returns what HIP_VISIBLE_DEVICES
    was set to ("" when nothing was done). A value the user set is never touched, and a failure
    changes nothing."""
    try:
        if sys.platform != "win32" or os.environ.get(VISIBLE) is not None or "torch" in sys.modules:
            return ""
        exe = hipinfo_path(getattr(paths, "base_dir", None))
        if exe is None:
            return ""
        adapters = _adapter_names()
        drivers = _driver_versions()
        cache = Path(getattr(paths, "user_data_dir", "") or "") / CACHE_FILE if paths is not None else None
        value = None
        if cache is not None and adapters and cache.is_file():
            try:
                saved = json.loads(cache.read_text(encoding="utf-8"))
                if _kept_answer_holds(saved, adapters, drivers):
                    value = saved["visible"]
            except (OSError, ValueError):
                value = None
        if value is None:
            devices = _ask_hipinfo(exe)
            value = visible_devices(devices)
            log.info("AMD devices: %s, visible to UVR: %s", ", ".join(
                f"{d['index']} {d['name']}{' (integrated)' if d['integrated'] else ''}" for d in devices) or "none found",
                value or "all")
            from uvr6.inference import amd_older

            hint = amd_older.driver_hint(adapters, devices)     # "" unless an RX 5000 or RX 6000 card went unseen
            if hint:
                log.warning(hint)
            if cache is not None and adapters and devices:
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps({"adapters": adapters, "drivers": drivers, "visible": value, "devices": devices}, indent=1),
                                     encoding="utf-8")
                except OSError:
                    pass
        if value:
            os.environ[VISIBLE] = value
        return value
    except Exception as e:  # noqa: BLE001 (never a reason not to start)
        log.warning("the AMD devices could not be sorted: %s", e)
        return ""


# ------------------------------------------------------------------ MIOpen and attention
def applies(torch=None) -> bool:
    """Whether this is torch's ROCm build on Windows."""
    if sys.platform != "win32":
        return False
    try:
        if torch is None:
            import torch
        return getattr(torch.version, "hip", None) is not None
    except Exception:  # noqa: BLE001
        return False


def configure_torch(torch=None, force: bool = False) -> bool:
    """Once per process, on the ROCm build on Windows: MIOpen off and attention through plain
    math (see the module text). True when the switches were set by this call."""
    global _configured
    if _configured and not force:
        return False
    try:
        if torch is None:
            import torch
        if not applies(torch):
            _configured = True
            return False
        torch.backends.cudnn.enabled = False
        for switch in ("enable_flash_sdp", "enable_mem_efficient_sdp"):
            setter = getattr(torch.backends.cuda, switch, None)
            if setter is not None:
                setter(False)
        setter = getattr(torch.backends.cuda, "enable_math_sdp", None)
        if setter is not None:
            setter(True)
        _configured = True
        log.info("AMD ROCm on Windows: MIOpen off, attention through plain math")
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("the AMD build could not be set up: %s", e)
        return False


def math_attention_only() -> bool:
    """Whether attention must use the plain math kernel (asked by ``archs.device_ops.sdp_kernel``,
    whose callers would otherwise ask for the flash kernel by name)."""
    return applies()
