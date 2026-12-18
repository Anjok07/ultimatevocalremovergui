"""A cutoff frequency as the settings keep it: a word (Auto, Off) or a text such as "12.5 kHz".

The Cutoff boxes of AudioSR and Apollo offer a list and take any typed frequency. This module reads
what was typed or saved and writes it back one way, with no Qt and no torch, so the settings file, a
preset, the command line and the box agree. "12 kHz", the only form the older builds saved, is read
and written unchanged.
"""
from __future__ import annotations

import math
import re

LOWEST_HZ = 1000
HIGHEST_HZ = 22000
_SHAPE = re.compile(r"([0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)\s*(k|kh|khz|h|hz)?", re.IGNORECASE)


def parse_frequency(text) -> int | None:
    """The frequency ``text`` names, in Hz, None when it names none. "12500", "12500 Hz", "12.5 kHz",
    "12,5k" and "12.5" are the same one: with no unit, a number under 100 is in kHz (nobody cuts a
    song at 12 Hz). A number of 1000 or more is in Hz whatever its unit says ("12500" typed over the
    number of a box that shows kHz)."""
    if isinstance(text, bool) or text is None:
        return None
    match = _SHAPE.fullmatch(str(text).strip())
    if match is None:
        return None
    digits, unit = match.group(1), (match.group(2) or "").casefold()
    if unit.startswith("h") and re.fullmatch(r"[0-9]+,[0-9]{3}", digits):
        digits = digits.replace(",", "")        # "12,500 Hz"
    number = float(digits.replace(",", ".") if digits.strip(".,") else "0")
    if not math.isfinite(number):
        return None
    if number < 1000 and (unit.startswith("k") or (not unit and number < 100)):
        number *= 1000.0
    return int(round(min(number, 1e9)))


def frequency_text(hz) -> str:
    """``hz`` as the settings and the boxes write it: "12 kHz", "12.5 kHz"."""
    return f"{float(hz) / 1000.0:.3f}".rstrip("0").rstrip(".") + " kHz"


def held(hz: int) -> int:
    """``hz`` brought into the range a Cutoff takes."""
    return min(HIGHEST_HZ, max(LOWEST_HZ, int(hz)))


def cutoff_hz(choice) -> float | None:
    """A Cutoff setting as Hz for the run: None for its word (Auto, Off) and for anything that names no
    frequency."""
    hz = parse_frequency(choice)
    return float(held(hz)) if hz else None


__all__ = ["LOWEST_HZ", "HIGHEST_HZ", "parse_frequency", "frequency_text", "held", "cutoff_hz"]
