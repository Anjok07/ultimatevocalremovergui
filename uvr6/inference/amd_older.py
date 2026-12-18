"""Older AMD Radeon cards on the AMD ROCm build: experimental, and kept apart from everything else.

AMD's ROCm for Windows carries GPU code for the RX 5000 series (RDNA 1, gfx1010 to gfx1012) and the
RX 6000 series (RDNA 2, gfx1030 to gfx1032 and gfx1034), and UVR's AMD build ships it, but AMD does not list
either series as supported (14 December 2026: its compatibility list names the RX 7000 and RX 9000
series and two professional RDNA 2 cards). A user ran separations on an RX 6000 card with AMD's
torch on Windows, so UVR tries these cards, as an experiment.

Everything here acts only when the graphics cards torch sees are older Radeon cards and nothing
newer: one RX 7000 or RX 9000 card in the computer turns all of it off, and a processor's built-in
Radeon graphics never count. On NVIDIA, DirectML, Apple and the processor every function answers
"nothing to do", so the paths that work today never change:

- ``note`` names the chip for the Process Log and the log file.
- ``kernel_failure`` recognizes the errors of GPU code missing for the chip (HIP's "invalid device
  function" and its relatives). The model then runs once more on the CPU, the way a DirectML
  limitation does (uvr6.inference.recovery), instead of ending the job with an error.
- ``driver_hint`` says, in the log file, when Windows has an older Radeon card that AMD's runtime
  does not list.

Nothing here changes a sample of the output: no setting, no precision, no kernel choice. torch is
never imported here: only a torch that is already loaded is asked.
"""
from __future__ import annotations

import logging
import re
import sys

log = logging.getLogger(__name__)

# the chip names (gcnArchName) of the RX 5000 series (gfx1010 to gfx1012) and the RX 6000 series
# (gfx1030 to gfx1032 and gfx1034)
OLDER_CHIPS = ("gfx101", "gfx103")
# RDNA 2 chips that are a processor's built-in graphics (Steam Deck, Ryzen 6000 mobile, Ryzen 7000
# and 9000 desktop and their relatives): never an older card. hide_integrated hides them beside a
# real card, but not when the user set HIP_VISIBLE_DEVICES or AMD's lister failed.
INTEGRATED_CHIPS = ("gfx1033", "gfx1035", "gfx1036", "gfx1037")

# HIP's words when the GPU code a step needs was not built for the chip. Checked only on an older
# Radeon card (see kernel_failure).
KERNEL_MARKERS = (
    "invalid device function",
    "hipErrorInvalidDeviceFunction",
    "hipErrorNoBinaryForGpu",
    "Cannot find Symbol",
    "HIPBLAS_STATUS_NOT_SUPPORTED",
)
KERNEL_KIND = "older_radeon_kernel"

# the names Windows gives the older Radeon cards ("AMD Radeon RX 6800 XT", "AMD Radeon PRO W6800",
# "AMD Radeon RX 5700XT", "AMD Radeon RX 6800M", "AMD Radeon (TM) RX 5500 XT"). Four digits, so the
# RX 640 (an older chip still) and the integrated "Radeon Graphics" and "Radeon 680M" never match.
_OLDER_NAME = re.compile(r"\bRadeon(?:\s*\(TM\))?\s+(?:RX|PRO|Pro)\s+W?[56]\d{3}[A-Z]{0,2}\b")

_cache: dict = {}


def reset() -> None:
    """Forget what was found (the tests, and nothing else)."""
    _cache.clear()


def _on_windows() -> bool:
    return sys.platform == "win32"


def base_chip(arch) -> str:
    """"gfx1030" from "gfx1030" or "gfx1030:sramecc-:xnack-", lower case, "" for nothing."""
    return str(arch or "").split(":", 1)[0].strip().lower()


def is_integrated_chip(arch) -> bool:
    """Whether ``arch`` is an RDNA 2 chip that only exists as a processor's built-in graphics."""
    return base_chip(arch) in INTEGRATED_CHIPS


def is_older_chip(arch) -> bool:
    """Whether ``arch`` (a gcnArchName) is an RX 5000 or RX 6000 series card's chip."""
    chip = base_chip(arch)
    return bool(chip) and chip.startswith(OLDER_CHIPS) and not is_integrated_chip(chip)


def older_devices(torch=None) -> list:
    """(index, name, chip) of each older Radeon card torch sees, on torch's ROCm build on Windows,
    when every card it sees is an older one (built-in graphics left out). Empty everywhere else:
    beside an RX 7000 or RX 9000 card, on every other build, and while torch is not loaded yet
    (nothing here loads it). Found once per process."""
    if "devices" in _cache:
        return _cache["devices"]
    if torch is None:
        torch = sys.modules.get("torch")
    if torch is None or not _on_windows():
        return []
    version = getattr(torch, "version", None)
    if version is None:                 # torch still loading in another thread: ask again later
        return []
    found = []
    try:
        if getattr(version, "hip", None) is None or not torch.cuda.is_available():
            _cache["devices"] = found
            return found
        for index in range(int(torch.cuda.device_count())):
            props = torch.cuda.get_device_properties(index)
            chip = base_chip(getattr(props, "gcnArchName", ""))
            if getattr(props, "is_integrated", False) or is_integrated_chip(chip):
                continue
            if not is_older_chip(chip):
                # a newer card (or one UVR can't name) in the computer: the experiment stays off
                found = []
                break
            found.append((index, str(getattr(props, "name", "") or ""), chip))
        _cache["devices"] = found
        if found:
            log.info("older Radeon card on ROCm (experimental): %s",
                     ", ".join(f"{index} {name} ({chip})" for index, name, chip in found))
    except Exception as e:  # noqa: BLE001 (a question that fails answers "no older card")
        log.debug("the chips of the AMD cards could not be read: %s", e)
        return []
    return found


def active(torch=None) -> bool:
    """Whether an older Radeon card is in use on the ROCm build (see older_devices)."""
    return bool(older_devices(torch))


def note(torch=None) -> str:
    """One line naming the older Radeon chips UVR sees, "" when there are none."""
    found = older_devices(torch)
    if not found:
        return ""
    chips = ", ".join(sorted({chip for _index, _name, chip in found}))
    return f"older Radeon ({chips}): ROCm on this card is experimental"


def kernel_failure(text) -> str | None:
    """KERNEL_KIND when ``text`` (an error's message) says the GPU code for a step is missing and
    an older Radeon card is in use, None otherwise (on every other card this leaves the error to
    UVR's usual handling)."""
    text = str(text or "")
    if not any(marker in text for marker in KERNEL_MARKERS):
        return None
    return KERNEL_KIND if active() else None


def older_adapters(adapters) -> list:
    """The adapter names (as Windows lists them) that are older Radeon cards."""
    return [str(name) for name in adapters or () if _OLDER_NAME.search(str(name))]


def driver_hint(adapters, devices) -> str:
    """For the log file, when Windows lists an older Radeon card and AMD's runtime (hipInfo) lists
    no card UVR can use: what that means. "" in every other case (an RX 7000 or RX 9000 card, a
    card the runtime found, no AMD card)."""
    older = older_adapters(adapters)
    if not older or any(not d.get("integrated") for d in devices or ()):
        return ""
    return (f"Windows lists {', '.join(older)}, and AMD's ROCm runtime found no card UVR can use. "
            "ROCm on the RX 5000 and RX 6000 series is experimental, and an older AMD driver is the usual "
            "reason. UVR runs on the processor. The DirectML build of UVR6 is the supported choice for this card.")
