"""Matchering's options.

matchering is
GPL-3.0 and runs inside UVR as a library: it is called, never copied. Two kinds of
option:

- Plain settings of the library (Output Ceiling, Tone Match Detail, Limiter Release), passed as
  ``matchering.Config(**changed)``. "Standard" means "not passed": the library's own default is
  never written as a number, and the library's shared default objects are never changed.
- Stage options (What to Match, Keep Stereo Width, Tone Match Amount): one of the helpers that
  ``matchering.stages`` imported is wrapped by a small function of UVR's own for the length of one
  ``matchering.process`` call, under a lock, and put back in ``finally``. The wrapper calls the
  library's helper and changes its inputs or its result. Loading, checking, the level correction,
  the limiter and the writing stay the library's own code.

Output Ceiling defaults to -1.0 dB, so a default run passes
``Config(threshold=10 ** (-1 / 20))``. With Output Ceiling on Standard and every other option on its
default, ``plan_for`` returns no config and no replacement, and ``matchering_tool.match_inputs``
makes the library's plain call with no config argument.
"""
from __future__ import annotations

import math
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

from uvr6.translate import tr_noop

# the version whose structure these options were built on (the stage helper names, the order of
# the get_fir calls). The requirements pin it.
MATCHERING_VERSION = "2.0.6"

STANDARD = "Standard"

# Output Ceiling: the sample peak the result never goes above, in dB below full scale
CEILING_KEY = "matchering_ceiling"
CEILINGS = {"-0.1 dB": -0.1, "-0.3 dB": -0.3, "-0.5 dB": -0.5, "-1.0 dB": -1.0}
CEILING_CHOICES = (STANDARD, *CEILINGS)
# the default: one dB of headroom, so an MP3, AAC or streaming
# encode of the result does not clip. "Standard" is the library's own ceiling.
DEFAULT_CEILING = "-1.0 dB"

# Tone Match Detail: Config.lowess_frac, the width of the smoothing of the tone curve. Half and
# double of the library's 0.0375.
DETAIL_KEY = "matchering_tone_detail"
DETAIL_SMOOTH, DETAIL_DETAILED = "Smooth", "Detailed"
DETAILS = {DETAIL_SMOOTH: 0.075, DETAIL_DETAILED: 0.01875}
DETAIL_CHOICES = (DETAIL_SMOOTH, STANDARD, DETAIL_DETAILED)

# Limiter Release: LimiterConfig.release (the library's 3000). Not milliseconds: the release is a
# low pass at 800 / release Hz.
RELEASE_KEY = "matchering_release"
RELEASE_FAST, RELEASE_SLOW = "Fast", "Slow"
RELEASES = {RELEASE_FAST: 1000.0, RELEASE_SLOW: 9000.0}
RELEASE_CHOICES = (RELEASE_FAST, STANDARD, RELEASE_SLOW)

WHAT_KEY = "matchering_what"
WHAT_BOTH = "Loudness and Tone"
WHAT_LOUDNESS = "Loudness only"
WHAT_TONE = "Tone only"
WHAT_CHOICES = (WHAT_BOTH, WHAT_LOUDNESS, WHAT_TONE)

WIDTH_KEY = "matchering_keep_width"
AMOUNT_KEY = "matchering_tone_amount"
AMOUNT_RANGE = (0, 100)

OPTION_KEYS = (WHAT_KEY, AMOUNT_KEY, CEILING_KEY, WIDTH_KEY, DETAIL_KEY, RELEASE_KEY)

# the three helper names the stage options wrap, as matchering.stages imported them
STAGE_HELPERS = ("get_fir", "get_rms_c_and_amplify_pair", "normalize_reference")

MATCHERING_CHANGED_TEXT = tr_noop("This version of Matchering is not the one UVR was built with, so the options on the "
                                  "Matchering settings can't be used with it. Please reinstall UVR. To run it anyway, "
                                  "set What to Match back to Loudness and Tone, Tone Match Amount to 100% and turn "
                                  "Keep Stereo Width off.")

# the plain sentences the console shows when an option is set aside by another one
CEILING_NOT_USED_TEXT = tr_noop("Output Ceiling is not used with Use Limiter and Normalize Result both off")
NORMALIZE_NOT_USED_TEXT = tr_noop("Normalize Result is off in Tone only with the limiter off, so the loudness stays the target's")


def _text(settings, key: str, default: str) -> str:
    value = settings.get(key, default) if hasattr(settings, "get") else getattr(settings, key, default)
    return str(value) if value is not None else default


def _flag(settings, key: str, default: bool) -> bool:
    """A switch: True, False, or the 1 and 0 an older file may hold. Anything else is the default."""
    value = settings.get(key, default) if hasattr(settings, "get") else getattr(settings, key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return default


def tone_amount(settings) -> int:
    """Tone Match Amount as a whole percent from 0 to 100. Anything that is not a number (an old
    or hand edited settings file) is 100, the full match."""
    value = settings.get(AMOUNT_KEY, 100) if hasattr(settings, "get") else getattr(settings, AMOUNT_KEY, 100)
    if isinstance(value, bool):
        return 100
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 100
    if math.isnan(number):
        return 100
    return int(round(min(max(number, AMOUNT_RANGE[0]), AMOUNT_RANGE[1])))


def what_to_match(settings) -> str:
    what = _text(settings, WHAT_KEY, WHAT_BOTH)
    return what if what in WHAT_CHOICES else WHAT_BOTH


def ceiling_choice(settings) -> str:
    """Output Ceiling as one of its choices. Anything else (an old or hand edited settings file) is
    the default, -1.0 dB, never Standard: a value nobody chose must not take the headroom away."""
    ceiling = _text(settings, CEILING_KEY, DEFAULT_CEILING)
    return ceiling if ceiling in CEILING_CHOICES else DEFAULT_CEILING


def effective_switches(settings, switches: dict) -> dict:
    """The Result switches after the rule of Tone only: with the limiter off, Normalize Result is
    off too, because normalizing moves the peak to the ceiling and so changes the loudness the user
    asked to keep. Everything else is the switches as set."""
    out = dict(switches)
    if what_to_match(settings) == WHAT_TONE and not out.get("use_limiter", True):
        out["normalize"] = False
    return out


def config_changes(settings, switches: dict) -> dict:
    """Only the Config settings the user moved away from the library's defaults. Empty means the
    call passes no config at all. ``switches`` are the effective Result switches:
    the ceiling is not passed with the limiter and Normalize both off (it would only change the
    loudness there), and the release is not passed with the limiter off (nothing uses it)."""
    changed: dict = {}
    limiter = bool(switches.get("use_limiter", True))
    normalize = bool(switches.get("normalize", True))
    ceiling = ceiling_choice(settings)
    if ceiling in CEILINGS and (limiter or normalize):
        changed["threshold"] = 10.0 ** (CEILINGS[ceiling] / 20.0)
    detail = _text(settings, DETAIL_KEY, STANDARD)
    if detail in DETAILS and what_to_match(settings) != WHAT_LOUDNESS:
        changed["lowess_frac"] = DETAILS[detail]
    release = _text(settings, RELEASE_KEY, STANDARD)
    if release in RELEASES and limiter:
        from matchering.defaults import LimiterConfig

        # a new LimiterConfig: the library's default one is shared by every Config() of the process
        changed["limiter"] = LimiterConfig(release=RELEASES[release])
    return changed


# --- the stage options: UVR's wrappers around the library's own helpers ---------------------------
def _unit_filter(length: int):
    """A filter that changes nothing, centred where the library's filters are centred
    (np.fft.ifftshift puts the centre on index length // 2), so the result lines up with the target
    exactly as a normal Matchering result does."""
    import numpy as np

    fir = np.zeros(int(length))
    fir[int(length) // 2] = 1.0
    return fir


def unit_fir(target_pieces, reference_pieces, name, config):
    """Loudness only: get_fir's place is taken by the unit filter. The tone and the width stay the
    target's, the level steps still match the loudness."""
    return _unit_filter(config.fft_size)


def make_blended(original, amount: float):
    """Tone Match Amount under 100%: the library's filter blended with the unit filter. Both share
    one centre, so the response is (1 - amount) + amount * H, with no comb effect."""
    def blended(target_pieces, reference_pieces, name, config):
        fir = original(target_pieces, reference_pieces, name, config)
        return amount * fir + (1.0 - amount) * _unit_filter(len(fir))
    return blended


def make_same_filter_for_side(original):
    """Keep Stereo Width: the side signal gets the mid's filter, so left and right take the same
    tone change and the balance of side and mid stays the target's at every frequency. The library
    asks for "mid" before "side", and this wrapper depends on that order."""
    kept: dict = {}

    def same_for_side(target_pieces, reference_pieces, name, config):
        if name == "side" and "mid" in kept:
            return kept["mid"]
        fir = original(target_pieces, reference_pieces, name, config)
        kept[name] = fir
        return fir
    return same_for_side


def make_keep_loudness(original):
    """Tone only, the level: the target is still brought to the reference's loudness for the tone
    measure (the "target" call), then the four correction rounds (the "result" calls) aim at the
    target's own loudness in place of the reference's."""
    seen: dict = {}

    def keep_loudness(array_main, array_additional, main_match_rms, reference_match_rms, epsilon, name):
        if str(name).upper() == "TARGET":
            seen["target"] = main_match_rms
        elif "target" in seen:
            reference_match_rms = seen["target"]
        return original(array_main, array_additional, main_match_rms, reference_match_rms, epsilon, name)
    return keep_loudness


def make_no_reference_gain(original):
    """Tone only, the reference: normalized as the library does, with a final amplitude factor of
    exactly 1, so a quiet reference does not pull the result down by its own headroom (a loudness
    match through the back door)."""
    def no_reference_gain(reference, config):
        reference, _coefficient = original(reference, config)
        return reference, 1.0
    return no_reference_gain


@dataclass
class MatchPlan:
    """What one Matchering run passes: the effective Result switches, the Config settings that
    differ from the library's (empty: no config argument) and the stage options to install (none:
    the helpers are not touched)."""

    switches: dict
    config: dict = field(default_factory=dict)
    what: str = WHAT_BOTH
    amount: int = 100
    keep_width: bool = False
    notes: list = field(default_factory=list)

    @property
    def stage_options(self) -> bool:
        return self.what != WHAT_BOTH or self.amount < 100 or self.keep_width

    @property
    def is_default(self) -> bool:
        return not self.config and not self.stage_options

    def replacements(self, stages) -> dict:
        """The wrappers for ``stages`` (the matchering.stages module), built on its current helpers.
        Raises AttributeError before anything is built when a helper name is missing."""
        if not self.stage_options:
            return {}
        originals = {name: getattr(stages, name) for name in STAGE_HELPERS}
        out: dict = {}
        if self.what == WHAT_LOUDNESS:
            out["get_fir"] = unit_fir
        else:
            fir = originals["get_fir"]
            if self.amount < 100:
                fir = make_blended(fir, self.amount / 100.0)
            if self.keep_width:
                fir = make_same_filter_for_side(fir)
            if fir is not originals["get_fir"]:
                out["get_fir"] = fir
        if self.what == WHAT_TONE:
            out["get_rms_c_and_amplify_pair"] = make_keep_loudness(originals["get_rms_c_and_amplify_pair"])
            out["normalize_reference"] = make_no_reference_gain(originals["normalize_reference"])
        return out


def plan_for(settings, switches: dict) -> MatchPlan:
    """The run's plan from the settings and the Result switches of the Settings Guide."""
    what = what_to_match(settings)
    effective = effective_switches(settings, switches)
    amount = 100 if what == WHAT_LOUDNESS else tone_amount(settings)
    keep_width = what != WHAT_LOUDNESS and _flag(settings, WIDTH_KEY, False)
    notes = []
    ceiling = ceiling_choice(settings)
    # said only for a ceiling the user chose: the default would put the line under every such run
    if ceiling in CEILINGS and ceiling != DEFAULT_CEILING and not effective["use_limiter"] and not effective["normalize"]:
        notes.append(CEILING_NOT_USED_TEXT)
    if effective != dict(switches):
        notes.append(NORMALIZE_NOT_USED_TEXT)
    return MatchPlan(switches=effective, config=config_changes(settings, effective), what=what, amount=amount,
                     keep_width=keep_width, notes=notes)


# One lock for every Matchering call of the process. A run with stage options holds it while the
# helpers are replaced, and a run without them holds it too, so it can never meet a helper another
# thread replaced. The helpers are module globals of matchering.stages, so this is the only safe way.
_STAGE_LOCK = threading.RLock()


@contextmanager
def _locked(cancel=None):
    """The Matchering lock. While another run holds it, Stop is still checked four times a second."""
    while not _STAGE_LOCK.acquire(timeout=0.25):
        if cancel is not None:
            cancel.check()
    try:
        yield
    finally:
        _STAGE_LOCK.release()


@contextmanager
def matchering_call(plan: MatchPlan, cancel=None):
    """Hold the Matchering lock for one call and, when the plan has stage options, put UVR's
    wrappers in place of the library's helpers until the call ends. The originals are back in place
    afterwards, also after an error or a Stop (the cancel check raises inside the library's message
    handlers). A missing helper name (another matchering version) raises the plain error before
    anything is changed: what the user chose is never silently replaced by the default."""
    with _locked(cancel):
        if not plan.stage_options:
            yield {}
            return
        from matchering import stages

        try:
            originals = {name: getattr(stages, name) for name in STAGE_HELPERS}
            replacements = plan.replacements(stages)
        except AttributeError as e:
            from uvr6.inference.recovery import MISSING_DEPENDENCY, plain_error

            raise plain_error(RuntimeError, MATCHERING_CHANGED_TEXT, MISSING_DEPENDENCY) from e
        installed = {}
        try:
            for name, function in replacements.items():
                installed[name] = originals[name]
                setattr(stages, name, function)
            yield originals
        finally:
            for name, function in installed.items():
                setattr(stages, name, function)


def describe(plan: MatchPlan) -> list[str]:
    """English lines for the Process Log (never translated, so a log a user sends can be read)."""
    lines = [f"Matchering options: what={plan.what}, tone amount={plan.amount}%, keep width={plan.keep_width}"]
    if plan.config:
        shown = {k: (round(v, 6) if isinstance(v, float) else getattr(v, "release", v)) for k, v in plan.config.items()}
        lines.append(f"Matchering config changes: {shown}")
    return lines
