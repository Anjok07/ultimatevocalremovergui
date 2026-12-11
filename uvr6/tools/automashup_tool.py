"""AutoMashup: one main track remixed with parts of other songs.

The engine is AutoMashup (uvr6.automashup), its Remix mode: the main track plays from
start to finish with its own structure, and bar-aligned parts of the remix tracks are layered
into its choruses and drops (and verses when asked) wherever they fit in key, tempo, energy
and sound. Every remix track is brought to the main track's tempo, and to its key when Match
Key is on, before anything is placed.

The songs and their per track controls come from the AutoMashup window (settings key
``automashup_tracks``): which one is the main track, what kind of track each is (found from the
file name when left on Auto), Mute (left out), Solo (only the soloed remix tracks are used) and
Level. The few choices that shape the result are the tool's own settings (Remix Amount, Remix
Verses, Section Length, Layers in Choruses, Match Key, the variation). Everything else keeps
AutoMashup's defaults.

The output goes through the run's finisher like every tool's: the output levels, the format,
the conflict policy and the safe write. The input files are only read. Nothing in this module
imports Qt.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import re
import threading
from dataclasses import dataclass, field

import numpy as np

from uvr6.inference import timing
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions
from uvr6.translate import tr, tr_noop

log = logging.getLogger(__name__)

# Remix Amount: the share of the main track's choruses and drops (and verses, when on) that get a part
AMOUNT_LIGHT = "Light"
AMOUNT_MEDIUM = "Medium"
AMOUNT_FULL = "Full"
AMOUNTS = (AMOUNT_LIGHT, AMOUNT_MEDIUM, AMOUNT_FULL)
AMOUNT_SHARE = {AMOUNT_LIGHT: 0.35, AMOUNT_MEDIUM: 0.6, AMOUNT_FULL: 0.9}
SECTION_BARS = ("4", "8", "16")
CHORUS_LAYERS = ("1", "2", "3")

# the kinds of track, as the window shows them, and AutoMashup's own names for them
KIND_AUTO = "Auto"
KINDS = (KIND_AUTO, "Full Mix", "Instrumental", "Vocals", "Drums", "Bass", "Other")
_KIND_STEM = {"Full Mix": "mixture", "Instrumental": "instrumental", "Vocals": "vocals", "Drums": "drums",
              "Bass": "bass", "Other": "other"}
STEM_KIND = {v: k for k, v in _KIND_STEM.items()}
LEVEL_MIN_DB, LEVEL_MAX_DB = -12.0, 6.0
# a song's key and tempo, when the user sets them by hand (the analysis
# reads one key for a song that changes key, and the user must be able to correct it)
KEY_AUTO = "Automatic"
_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEY_NAMES = tuple(f"{note} {mode}" for note in _NOTES for mode in ("major", "minor"))
BPM_MIN, BPM_MAX = 40.0, 250.0

OUTPUT_SUFFIX = "(AutoMashup)"

# Remix Drums: with it off, a remix track that is a whole song gives its vocals,
# bass and other parts only. Its drums still set its beat, and the main song keeps its own drums
FULL_SONG_STEMS = ("mixture", "instrumental", "unassigned")     # unassigned: a song on Auto, the usual case
DRUMS_SEPARATING_TEXT = tr_noop("Separating {name} so its drums stay out of the remix...")
DRUMS_NO_MODEL_TEXT = tr_noop("No 4 stem model is installed, so AutoMashup thinned the remix tracks' drums with a "
                              "simple filter instead. Some drums may still come through. Install a 4 stem model "
                              "such as htdemucs from the Download Center for a clean result.")
DRUMS_FAILED_TEXT = tr_noop("AutoMashup could not split {name} into stems, so its drums were thinned with a simple "
                            "filter instead.")
# Remix Drums: three choices
DRUMS_ON = "On"
DRUMS_MAIN = "Main drums"
DRUMS_OFF = "Off"
DRUMS_CHOICES = (DRUMS_ON, DRUMS_MAIN, DRUMS_OFF)
DRUMS_DEFAULT = DRUMS_MAIN     # the main track's own drums stay in charge where it has them
DRUMS_LABELS = (tr_noop("On"), tr_noop("Main drums"), tr_noop("Off"))
DRUMS_MAIN_SEPARATING_TEXT = tr_noop("Separating {name} to find where it has drums of its own...")
DRUMS_MAIN_NO_MODEL_TEXT = tr_noop("No 4 stem model is installed, so AutoMashup listened for the main track's drums "
                                   "with a simple filter instead. Install a 4 stem model such as htdemucs from the "
                                   "Download Center for a cleaner result.")
DRUMS_MAIN_FAILED_TEXT = tr_noop("AutoMashup could not split {name} into stems, so it listened for its drums with a "
                                 "simple filter instead.")
BEAT_LOCK_TEXT = tr_noop("AutoMashup lined {name} up with the main track's beat.")
DRUMS_MAIN_NONE_TEXT = tr_noop("The main track has no drums of its own, so the remix drums play all the way through.")
DRUMS_MAIN_ALL_TEXT = tr_noop("The main track has drums all the way through, so the remix drums stay out everywhere.")
DRUMS_MAIN_BARS_TEXT = tr_noop("The remix drums play in {bars} of the main track's {total} bars, where it has no "
                               "drums of its own.")
# Stem-aware as AutoMashup's Quality: the same choice as Time Stretch's
STEM_AWARE_QUALITY = "Stem-aware"
STEM_AWARE_SEPARATING_TEXT = tr_noop("Separating {name} into stems for Stem-aware...")
STEM_AWARE_NO_MODEL_TEXT = tr_noop("Stem-aware needs a model that makes 4 or more stems, and none is installed, so "
                                   "AutoMashup used Finer instead. Download one in the Download Center.")
STEM_AWARE_FAILED_TEXT = tr_noop("AutoMashup could not split {name} into stems, so it was stretched with Finer instead.")
NEEDS_TRACKS_TEXT = tr_noop("AutoMashup needs a main track and at least one remix track. Open the AutoMashup "
                            "window, add your songs, and choose which one is the main track.")
ALL_MUTED_TEXT = tr_noop("Every remix track is muted, so there is nothing to add to the main track. Unmute at "
                         "least one remix track in the AutoMashup window.")
NO_PARTS_TEXT = tr_noop("AutoMashup found no part of the remix tracks that fits the main track well enough. "
                        "Try Remix Verses, a higher Remix Amount, another variation, or other remix tracks.")
SHORT_MAIN_TEXT = tr_noop("AutoMashup found no chorus, drop or verse in the main track to add parts to. The main "
                          "track should be a whole song, not a short clip or a quiet intro.")
SHORT_SONG_TEXT = tr_noop("{name} is shorter than 3 seconds, too short for AutoMashup to find its beat and key. "
                          "Please use a longer song.")
SHORT_SONG_RUN_TEXT = tr_noop("One of the songs is shorter than 3 seconds, too short for AutoMashup to find its beat "
                              "and key. Please use a longer song.")
SILENT_MAIN_TEXT = tr_noop("The main track is silent, so AutoMashup has nothing to remix. Please choose another "
                           "main track.")
SHORT_REMIX_TEXT = tr_noop("The remix tracks are too short to fill even one section of the main track. Use longer "
                           "remix tracks, or a shorter Section Length in the Advanced Controls.")
SILENT_REMIX_TEXT = tr_noop("{name} was left out: it is silent.")
ALL_SILENT_TEXT = tr_noop("Every remix track is silent, so there is nothing to add to the main track.")
FAR_TEMPO_TEXT = tr_noop("{name} was left out: its tempo ({bpm:.0f} BPM) is too far from the main track's "
                         "({main:.0f} BPM) to stay on the beat. Raise Max Tempo Change in Fine Tuning to use it.")
NONE_IN_TEMPO_TEXT = tr_noop("Every remix track is too far from the main track's tempo to stay on the beat. Choose "
                             "songs with a closer tempo, or raise Max Tempo Change in Fine Tuning.")
# nothing is within Max Tempo Change: the closest song is used anyway, and the user is told
CLOSEST_TEMPO_TEXT = tr_noop("{name} is not close to the main track's tempo ({bpm:.0f} against {main:.0f} BPM), so "
                             "AutoMashup stretched it further than usual to make this remix. Songs closer in tempo "
                             "sound better.")
# no part passed the fit AutoMashup asks for: the best fitting parts are placed anyway
LOOSE_FIT_TEXT = tr_noop("These songs do not fit each other closely, so AutoMashup placed the parts that fit best. "
                         "Songs in a closer key and tempo sound better.")
MISSING_FILE_TEXT = tr_noop("AutoMashup cannot find this file: {name}. It may have been moved or deleted.")
NO_OTHER_TEXT = tr_noop("AutoMashup found no other version with these songs and settings. Try a different Remix "
                        "Amount, Remix Verses, or other remix tracks.")


@dataclass
class MashupTrack:
    """One song of the AutoMashup window."""
    path: str
    main: bool = False
    kind: str = KIND_AUTO           # one of KINDS
    level_db: float = 0.0           # a remix track's level against AutoMashup's own (0: as AutoMashup sets it)
    muted: bool = False
    solo: bool = False
    key: str = KEY_AUTO             # KEY_AUTO (what the analysis finds) or one of KEY_NAMES, set by hand
    bpm: float = 0.0                # 0: the tempo the analysis finds. Otherwise the tempo set by hand

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_value(cls, value) -> "MashupTrack | None":
        """A settings entry (a dict, or a bare path) as a track, None when it is not one."""
        if isinstance(value, str) and value:
            return cls(path=value)
        if not isinstance(value, dict) or not value.get("path"):
            return None
        kind = str(value.get("kind", KIND_AUTO))
        try:
            level = float(value.get("level_db", 0.0))
        except (TypeError, ValueError):
            level = 0.0
        key = str(value.get("key", KEY_AUTO))
        return cls(path=str(value["path"]), main=bool(value.get("main", False)),
                   kind=kind if kind in KINDS else KIND_AUTO,
                   level_db=float(min(max(level, LEVEL_MIN_DB), LEVEL_MAX_DB)),
                   muted=bool(value.get("muted", False)), solo=bool(value.get("solo", False)),
                   key=key if key in KEY_NAMES else KEY_AUTO, bpm=bpm_set(value.get("bpm", 0.0)))


def bpm_set(value) -> float:
    """A tempo set by hand, within what a song can be, or 0 (the analysis's own) for anything else."""
    try:
        bpm = float(value)
    except (TypeError, ValueError):
        return 0.0
    if isinstance(value, bool) or bpm != bpm or bpm < BPM_MIN - 1e-9:
        return 0.0
    return float(round(min(bpm, BPM_MAX), 1))


def tempo_followed(found_bpm: float, bpm: float) -> bool:
    """Whether the beats that were found run at the tempo the user set (half and double time count).
    The tempo set by hand guides the beat finder, and the grid always sits on the beats that are in
    the audio, so a tempo the song does not have is not followed."""
    bpm = bpm_set(bpm)
    if not bpm or not found_bpm or found_bpm <= 0:
        return True
    return any(abs(found_bpm / (bpm * k) - 1.0) <= 0.04 for k in (0.5, 1.0, 2.0))


def tracks_from_settings(settings: Settings) -> list[MashupTrack]:
    """The window's songs, with exactly one main track when there is any song (the first, when the
    settings name none or several)."""
    tracks = [t for t in (MashupTrack.from_value(v) for v in (getattr(settings, "automashup_tracks", None) or [])) if t]
    seen: set[str] = set()
    unique = []
    for t in tracks:
        key = os.path.normcase(os.path.abspath(t.path))
        if key not in seen:
            seen.add(key)
            unique.append(t)
    mains = [t for t in unique if t.main]
    for t in unique:
        t.main = False
    if unique:
        (mains[0] if mains else unique[0]).main = True
    return unique


def main_track(tracks: list[MashupTrack]) -> MashupTrack | None:
    return next((t for t in tracks if t.main), None)


def remix_tracks(tracks: list[MashupTrack]) -> list[MashupTrack]:
    """The remix tracks the run uses: not the main one, not muted, and only the soloed ones when any is."""
    others = [t for t in tracks if not t.main and not t.muted]
    soloed = [t for t in others if t.solo]
    return soloed or others


def stem_of(track: MashupTrack) -> str:
    """AutoMashup's stem type: the chosen kind, or the one the file name says (UVR's own outputs, such
    as "(Vocals)" or "(Instrumental)", are recognized)."""
    if track.kind in _KIND_STEM:
        return _KIND_STEM[track.kind]
    return _stem_from_name(track.path)


# "song_(Vocals).wav", "song_(No Drums)_2.flac": the name UVR gives a stem it made
_UVR_TAG = re.compile(r"_\(([^()]+)\)(?:_\d+)?$")


def _stem_from_name(path: str) -> str:
    """AutoMashup's stem type for a file by its name: only the stem name UVR itself wrote at the end
    of the name is believed, as Finished Results reads it. Any other name says nothing: a song's
    title is full of stem words ("Beat It", "All About That Bass"), so key words in a file name
    are never trusted. The user sets the kind of a track in its row."""
    name = os.path.splitext(os.path.basename(path))[0]
    tag = _UVR_TAG.search(name)
    if tag is not None:
        from uvr6.tools.automashup_results import kind_of_stem

        kind = kind_of_stem(tag.group(1))
        if kind in _KIND_STEM:
            return _KIND_STEM[kind]
    return "unassigned"


def kind_found(path: str) -> str:
    """What Auto finds for ``path``, as the window names it ("" when the file name says nothing)."""
    return STEM_KIND.get(_stem_from_name(path), "")


# ------------------------------------------------------------------ analysis, kept for the session
_ANALYSES: dict[tuple, object] = {}
_ANALYSES_LOCK = threading.Lock()
_ANALYSES_MAX = 64


def _file_key(path: str) -> tuple:
    st = os.stat(path)
    return (os.path.normcase(os.path.abspath(path)), st.st_size, int(st.st_mtime_ns))


def _analysis_key(path: str, bpm: float = 0.0) -> tuple:
    """What an analysis is kept under: the file, and the tempo it was made with when set by hand."""
    bpm = bpm_set(bpm)
    return _file_key(path) + ((bpm,) if bpm else ())


def cached_analysis(path: str, bpm: float = 0.0):
    """The analysis of ``path`` made this session (an AutoMashup Track), or None. ``bpm``: the one
    made with that tempo set by hand."""
    try:
        key = _analysis_key(path, bpm)
    except OSError:
        return None
    with _ANALYSES_LOCK:
        return _ANALYSES.get(key)


def forget_analysis(path: str) -> None:
    """Drop every analysis kept for ``path``, in memory and on disk, so the next one is made again
    (the Analyze button)."""
    try:
        key = _file_key(path)
    except OSError:
        return
    with _ANALYSES_LOCK:
        for kept in [k for k in _ANALYSES if k[:3] == key]:
            _ANALYSES.pop(kept, None)
    folder = _ANALYSIS_DIR
    if folder:
        start = _disk_stem(key) + "_"
        try:
            for name in os.listdir(folder):
                if name.startswith(start):
                    os.remove(os.path.join(folder, name))
        except OSError:
            pass


# ------------------------------------------------------------------ analysis, kept on disk
# A song is analysed once (the analysis is slow): the analysis is written
# beside UVR's settings and read back the next time the same file is added, in this session or a
# later one. The file is known by its path, size and time of change, so an edited file is analysed
# again. What is read back is exactly what was written (JSON keeps every number), so a remix made
# from a kept analysis is the same remix.
ANALYSIS_STAMP = 1              # raise when the analysis itself changes: older files are then not used
ANALYSIS_KEEP = 600             # the most files kept on disk (about 60 KB each), the oldest go first
_ANALYSIS_DIR: str = ""         # "" until the app names the folder: nothing is written or read


def set_analysis_dir(folder) -> None:
    """Where analyses are kept on disk ("" or None: nowhere)."""
    global _ANALYSIS_DIR
    _ANALYSIS_DIR = str(folder) if folder else ""


def _disk_stem(file_key: tuple) -> str:
    import hashlib

    return hashlib.sha1(repr(tuple(file_key[:3])).encode("utf-8")).hexdigest()[:24]


def _disk_path(key: tuple) -> str:
    bpm = key[3] if len(key) > 3 else 0.0
    return os.path.join(_ANALYSIS_DIR, "%s_%s.json.gz" % (_disk_stem(key), ("%.1f" % bpm).replace(".", "-")))


def _disk_mark(key: tuple) -> list:
    return [ANALYSIS_STAMP, KEY_PROFILE, key[0], int(key[1]), int(key[2]), float(key[3]) if len(key) > 3 else 0.0]


def _read_kept(key: tuple):
    """The analysis kept on disk under ``key`` (an AutoMashup Track), or None. A file that cannot be
    read, is from another version, or is not of this song is not used."""
    if not _ANALYSIS_DIR:
        return None
    import gzip
    import json

    try:
        with gzip.open(_disk_path(key), "rt", encoding="utf-8") as f:
            kept = json.load(f)
        if kept.get("mark") != _disk_mark(key):
            return None
        from uvr6.automashup.models.core import Track

        track = Track.from_dict(kept["track"])
        return track if track.analysis is not None and track.analysis.beat_grid.beat_times else None
    except Exception:  # noqa: BLE001 (a damaged file: the song is analysed again)
        return None


def _write_kept(key: tuple, track) -> None:
    if not _ANALYSIS_DIR:
        return
    import gzip
    import json

    path = _disk_path(key)
    part = "%s.%d.part" % (path, threading.get_ident())
    try:
        os.makedirs(_ANALYSIS_DIR, exist_ok=True)
        text = json.dumps({"mark": _disk_mark(key), "track": track.to_dict()}, allow_nan=False,
                          default=lambda value: value.item())     # a numpy number as Python's own
        with gzip.open(part, "wt", encoding="utf-8", compresslevel=5) as f:
            f.write(text)
        os.replace(part, path)
        _trim_kept()
    except Exception:  # noqa: BLE001 (a full disk, a folder that cannot be written: nothing is kept)
        try:
            os.remove(part)
        except OSError:
            pass


def _trim_kept() -> None:
    try:
        names = [n for n in os.listdir(_ANALYSIS_DIR) if n.endswith(".json.gz")]
        if len(names) <= ANALYSIS_KEEP:
            return
        paths = sorted((os.path.join(_ANALYSIS_DIR, n) for n in names), key=os.path.getmtime)
        for old in paths[:len(paths) - ANALYSIS_KEEP]:
            os.remove(old)
    except OSError:
        pass


def key_of(text: str):
    """(tonic 0 to 11, "major" or "minor") for one of KEY_NAMES, None for Automatic or anything else."""
    if text not in KEY_NAMES:
        return None
    note, mode = str(text).split(" ")
    return _NOTES.index(note), mode


def with_key(analysed, key: str):
    """``analysed`` (an AutoMashup Track) in the key the user set by hand, or as it is on Automatic.
    A copy: the analysis kept for the session stays the analysis's own."""
    found = key_of(key)
    if found is None or getattr(analysed, "analysis", None) is None:
        return analysed
    return dataclasses.replace(analysed, analysis=dataclasses.replace(
        analysed.analysis, key_override_tonic=found[0], key_override_mode=found[1]))


def analysis_for(track: "MashupTrack"):
    """The analysis of one of the window's songs as a remix uses it: made with the tempo the user
    set, in the key the user set. None until it was made."""
    found = cached_analysis(track.path, track.bpm)
    return None if found is None else with_key(found, track.key)


def analyze_track(path: str, cancel=None, progress=None, bpm: float = 0.0):
    """AutoMashup's analysis of one song (tempo, beat grid, key, sections), kept in memory for the
    session so the window and the run never analyse the same file twice. ``cancel()`` raises to stop.
    ``bpm``: the tempo the user set by hand. The beat grid and the sections are then found for that
    tempo, so the parts land on the beat the user hears (0: UVR's detector reads the tempo)."""
    bpm = bpm_set(bpm)
    found = cached_analysis(path, bpm)
    if found is not None:
        return found
    key = _analysis_key(path, bpm)
    kept = _read_kept(key)
    if kept is not None:
        kept.path = path
        with _ANALYSES_LOCK:
            if len(_ANALYSES) >= _ANALYSES_MAX:
                _ANALYSES.pop(next(iter(_ANALYSES)))
            _ANALYSES[key] = kept
        if progress is not None:
            progress(1.0)
        return kept
    from uvr6.automashup.analysis.analyzer import analyze_file

    def step(fraction: float, _text: str = "") -> None:
        if cancel is not None:
            cancel()
        if progress is not None:
            progress(fraction)

    reading = _uvrs_reading(path, cancel)
    read = reading.tempo.bpm if reading is not None and reading.tempo is not None and reading.tempo.bpm > 0 else None
    track = analyze_file(path, progress=step, tempo_bpm=bpm or read)
    _use_uvrs_key(track, path, cancel, reading=reading)
    with _ANALYSES_LOCK:
        if len(_ANALYSES) >= _ANALYSES_MAX:
            _ANALYSES.pop(next(iter(_ANALYSES)))
        _ANALYSES[key] = track
    _write_kept(key, track)
    return track


KEY_PROFILE = "shaath"          # the key profile AutoMashup asks uvr6.audio.key_tempo for


def _uvrs_reading(path: str, cancel=None):
    """UVR's own detector's key and tempo of a song (uvr6.audio.key_tempo, the one Key & Tempo Match
    uses), in one pass, or None when it cannot read the file (AutoMashup's own readings are kept).
    The key is read with Sha'ath's profile, which reads minor songs better than the default
    profile. Key & Tempo Match and Practice keep the default profile."""
    from uvr6.audio import key_tempo as kt

    try:
        return kt.analyze_file(path, want_key=True, want_tempo=True, cancel=cancel, key_profile=KEY_PROFILE)
    except Exception as e:  # noqa: BLE001 (a stop is raised again, anything else keeps AutoMashup's own)
        from uvr6.inference.progress import CancelledError

        if isinstance(e, CancelledError):
            raise
        return None


def _use_uvrs_key(track, path: str, cancel=None, reading=None) -> None:
    """The key and the tempo of a song are UVR's own detector's, which reads both more reliably
    than AutoMashup's. The tempo is handed to the analysis, whose beat grid and sections stay
    AutoMashup's own (see analyze_track). When UVR's detector finds no key, AutoMashup's is kept."""
    analysis = getattr(track, "analysis", None)
    if analysis is None:
        return
    from uvr6.automashup.models.core import KeyEstimate

    if reading is None:
        reading = _uvrs_reading(path, cancel)
    found = reading.key if reading is not None else None
    if found is None:
        return
    mode = "minor" if str(found.mode).lower().startswith("min") else "major"
    analysis.key = KeyEstimate(tonic=int(found.pitch_class) % 12, mode=mode,
                               confidence=float(min(max(found.confidence / 100.0, 0.0), 1.0)))


def describe(track) -> str:
    """"C minor, 128.0 BPM" for an analysed AutoMashup Track ("" before the analysis)."""
    analysis = getattr(track, "analysis", None)
    if analysis is None:
        return ""
    return tr("{key}, {bpm:.1f} BPM").format(key=key_text(analysis.effective_key), bpm=analysis.effective_bpm)


_NOTE_NAMES = _NOTES


def key_text(key) -> str:
    """A key in UVR's words: "C# major", "A minor"."""
    mode = tr("major") if key.mode == "major" else tr("minor")
    return f"{_NOTE_NAMES[int(key.tonic) % 12]} {mode}"


# ------------------------------------------------------------------ the run
def output_path(main_path: str, export_dir: str, options: ToolOptions, variation: int) -> str:
    base = f"{options.is_testing_audio}{os.path.splitext(os.path.basename(main_path))[0]}"
    suffix = OUTPUT_SUFFIX if variation <= 0 else f"(AutoMashup {variation + 1})"
    return os.path.join(export_dir, f"{base}_{suffix}.wav")


def settings_of(settings: Settings):
    """AutoMashup's own settings objects for this run: (RenderSettings, RemixSettings, MashupSettings)."""
    from uvr6.automashup.models.core import MashupSettings, RemixSettings, RenderSettings

    amount = str(getattr(settings, "automashup_amount", AMOUNT_MEDIUM))
    try:
        bars = int(str(getattr(settings, "automashup_section_bars", "8")))
    except ValueError:
        bars = 8
    try:
        layers = int(str(getattr(settings, "automashup_chorus_layers", "2")))
    except ValueError:
        layers = 2
    match_key = bool(getattr(settings, "automashup_match_key", True))
    shift = _number(settings, "automashup_max_shift")
    rs = RenderSettings(trim_silence=False, normalize_output=False, allow_pitch_shift=match_key and shift > 0,
                        max_pitch_semitones=shift if match_key else 0.0,
                        max_stretch_pct=_number(settings, "automashup_max_stretch"))
    keep_phrases = bool(getattr(settings, "automashup_keep_phrases", True))
    rxs = RemixSettings(section_bars=bars if bars in (4, 8, 16) else 8,
                        intensity=AMOUNT_SHARE.get(amount, AMOUNT_SHARE[AMOUNT_MEDIUM]),
                        enhance_verses=bool(getattr(settings, "automashup_verses", False)),
                        min_score=_number(settings, "automashup_min_score"),
                        max_layers_strong=layers if layers in (1, 2, 3) else 2,
                        prefer_continuity=keep_phrases)
    ms = MashupSettings(overlay_gain_db=_number(settings, "automashup_part_level"),
                        duck_db=_number(settings, "automashup_main_dip"),
                        overlay_hp_hz=_number(settings, "automashup_low_cut"),
                        edge_fade_bars=_number(settings, "automashup_fade_bars"),
                        edge_fades=bool(getattr(settings, "automashup_auto_fades", True)),
                        prefer_continuity=keep_phrases)
    return rs, rxs, ms


def is_automatic(settings: Settings, key: str) -> bool:
    """Whether a Fine Tuning number is left to AutoMashup: "Automatic", or anything that is not a
    number the knob can take (a number under the knob's lowest value is the box's Automatic too)."""
    from uvr6.settings.schema import AUTOMASHUP_AUTOMATIC

    _start, low, _high, step = AUTOMASHUP_AUTOMATIC[key]
    value = getattr(settings, key, None)
    if isinstance(value, bool):
        return True
    try:
        number = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return True
    return number != number or number < low - step / 2.0


def _number(settings: Settings, key: str) -> float:
    """A Fine Tuning number for the run: the one the user set, within the knob's range, or the value
    Automatic starts from (what the analysis then does with it is the plan's, see plan_version)."""
    from uvr6.settings.schema import AUTOMASHUP_AUTOMATIC

    start, low, high, _step = AUTOMASHUP_AUTOMATIC[key]
    if is_automatic(settings, key):
        return float(start)
    return float(min(max(float(str(getattr(settings, key)).strip().replace(",", ".")), low), high))


# ------------------------------------------------------------------ a remix, step by step
@dataclass
class RemixRecipe:
    """Everything one remix is made from, read from the settings at one moment: the songs as the
    run uses them, AutoMashup's own settings objects and the variation. Two recipes with the same
    ``signature`` give the same audio."""
    main: MashupTrack
    donors: list
    rs: object
    rxs: object
    ms: object
    variation: int = 0
    base: tuple = ()                # everything that shapes the remix, but the variation
    auto_stretch: bool = True       # Max Tempo Change is Automatic: a song is stretched as far as it needs
    rb_options: object = None       # the Rubber Band options of the Settings Guide, None: the plain command
    remix_drums: bool = True        # Remix Drums: the remix tracks' drums in the mix (off: left out)
    main_drums: bool = False        # Remix Drums is Main drums: left out only where the main track has drums
    gpu: bool = True                # GPU Conversion, for the separation Remix Drums off needs
    stem_aware: bool = False        # Quality is Stem-aware: each stem with its own settings
    stem_model: object = None       # the model that separates for it (stem_cache.StemModel), None: none installed
    signalsmith: bool = False       # Engine is Signalsmith, Rubber Band otherwise
    ss_cheaper: bool = False        # Signalsmith's quick preset (Quality is Faster)
    ss_formant: bool = False        # Signalsmith keeps the formants (Preserve Formants)

    @property
    def signature(self) -> tuple:
        return (self.base, int(self.variation))


def recipe_of(settings: Settings, variation: int | None = None) -> RemixRecipe:
    """The recipe of the remix the settings describe now (``variation``: instead of the settings'
    own). Raises, in UVR's words, when there is nothing to remix or a file is gone."""
    from uvr6.inference.recovery import plain_error

    tracks = tracks_from_settings(settings)
    main = main_track(tracks)
    if main is None or not [t for t in tracks if not t.main]:
        raise plain_error(RuntimeError, NEEDS_TRACKS_TEXT)
    donors = remix_tracks(tracks)
    if not donors:
        raise plain_error(RuntimeError, ALL_MUTED_TEXT)
    for t in [main] + donors:
        if not os.path.isfile(t.path):
            raise plain_error(RuntimeError, MISSING_FILE_TEXT.format(name=os.path.basename(t.path)))
    if variation is None:
        variation = max(0, int(getattr(settings, "automashup_variation", 0) or 0))
    rs, rxs, ms = settings_of(settings)
    auto_stretch = is_automatic(settings, "automashup_max_stretch")
    main = dataclasses.replace(main)
    donors = [dataclasses.replace(t) for t in donors]
    # AutoMashup's own Rubber Band options (automashup_..., the Time Stretch & Pitch page).
    # Quality defaults to Finer. Faster with every option off is the plain command
    from uvr6.audio import pyrb

    quality = getattr(settings, "automashup_quality", None)
    stem_aware_on = quality == STEM_AWARE_QUALITY
    stem_model = None
    if stem_aware_on:
        from uvr6.tools import stem_aware_tool

        stem_model = stem_aware_tool.chosen(settings)
        quality = pyrb.ENGINE_FINER     # what a remix track gets when it cannot be separated
    rb_options = pyrb.RubberBandOptions.from_settings(settings, "automashup_",
                                                      engine=quality,
                                                      formant=bool(getattr(settings, "automashup_formant", False)))
    base = (_file_key(main.path), stem_of(main), main.key, float(main.bpm),
            tuple((_file_key(t.path), stem_of(t), float(t.level_db), t.key, float(t.bpm)) for t in donors),
            repr(rs), repr(rxs), repr(ms), auto_stretch, repr(rb_options))
    # Remix Drums: On, Main drums or Off, part of what a remix is
    drums = drums_mode(getattr(settings, "automashup_remix_drums", DRUMS_DEFAULT))
    remix_drums = drums != DRUMS_OFF
    main_drums = drums == DRUMS_MAIN
    base = base + (("remix_drums", remix_drums),) + ((("main_drums", True),) if main_drums else ())
    if stem_aware_on:               # another Quality is another remix, and so is another model
        base = base + (("stem_aware", getattr(stem_model, "model_id", None)),)
    # AutoMashup's Engine: another engine is another remix. Rubber Band adds nothing here
    from uvr6.audio import signalsmith

    ss_on = signalsmith.chosen(settings, "automashup_engine")
    ss_cheaper = getattr(settings, "automashup_quality", None) == pyrb.ENGINE_FASTER
    ss_formant = bool(getattr(settings, "automashup_formant", False))
    if ss_on:
        base = base + (("engine", signalsmith.SIGNALSMITH, ss_cheaper, ss_formant),)
    return RemixRecipe(main=main, donors=donors, rs=rs, rxs=rxs, ms=ms, variation=max(0, int(variation)), base=base,
                       auto_stretch=auto_stretch, rb_options=rb_options, remix_drums=remix_drums,
                       main_drums=main_drums,
                       gpu=bool(getattr(settings, "is_gpu_conversion", True)),
                       stem_aware=stem_aware_on, stem_model=stem_model,
                       signalsmith=ss_on, ss_cheaper=ss_cheaper, ss_formant=ss_formant)


@dataclass(eq=False)
class RemixVersion:
    """One remix that was made: its plan (which part of which song went where) and, while it is
    kept, its audio. The AutoMashup window plays it, and the run writes it."""
    recipe: RemixRecipe
    plan: object                    # AutoMashup's RemixPlan
    analysed: dict                  # path -> AutoMashup Track, as the plan was made from them
    sample_rate: int = 0
    samples: np.ndarray | None = None   # (frames, channels) float32, None once the audio was let go
    lines: list = field(default_factory=list)   # what the console says about it
    notice: str = ""        # what the user should know about this remix (songs far apart: it may sound loose)
    stem_note: str = ""     # Stem-aware was asked for and Finer was used: the line that says why ("" otherwise)
    saved_path: str = ""            # where it was written, "" while it was not
    picked: dict = field(default_factory=dict)  # Fine Tuning key -> the value this remix was made with
    peaks: object = None            # the window's picture of it (kept here so it is made once)

    @property
    def variation(self) -> int:
        return int(self.recipe.variation)

    @property
    def signature(self) -> tuple:
        return self.recipe.signature

    @property
    def main_path(self) -> str:
        return self.recipe.main.path

    @property
    def parts(self) -> list:
        """The placed parts in the order they are heard (AutoMashup's RemixPlacements)."""
        return sorted(self.plan.placements, key=lambda p: (p.base_start, p.donor_path))

    @property
    def donor_names(self) -> list:
        return sorted({os.path.basename(p.donor_path) for p in self.plan.placements})

    def same_parts(self, other: "RemixVersion") -> bool:
        """Whether ``other`` placed the same parts of the same songs in the same places."""
        def key(v):
            return [(round(p.base_start, 3), round(p.base_end, 3), p.donor_path, round(p.donor_start, 3))
                    for p in v.parts]
        return self.recipe.base == other.recipe.base and key(self) == key(other)


def _in_uvrs_words(e: ValueError):
    """AutoMashup's own "nothing fits" answers, said in UVR's words (None: not one of them)."""
    from uvr6.inference.recovery import plain_error

    if "eligible" in str(e) or "too short" in str(e):
        return plain_error(RuntimeError, SHORT_MAIN_TEXT)
    if "long enough" in str(e):
        # the remix tracks are shorter than one section of the main track
        return plain_error(RuntimeError, SHORT_REMIX_TEXT)
    if "compatibility gate" in str(e):
        return plain_error(RuntimeError, NO_PARTS_TEXT)
    return None


def plan_version(recipe: RemixRecipe, check=None, progress=None, say=None) -> RemixVersion:
    """Steps one and two: every song analysed (from the session's memory when it already was), then
    the plan. ``check()`` raises to stop, ``progress`` takes 0 to 1, ``say`` a console line."""
    from uvr6.automashup.matching.remix import plan_remix
    from uvr6.inference import process_log

    lines: list[str] = []

    def tell(text: str) -> None:
        lines.append(text)
        if say is not None:
            say(text)

    def step(fraction: float) -> None:
        if progress is not None:
            progress(float(fraction))

    everyone = [recipe.main] + list(recipe.donors)
    analysed = {}
    for i, t in enumerate(everyone):
        if check is not None:
            check()
        try:
            track = analyze_track(t.path, cancel=check, progress=lambda f, i=i: step((i + f) / len(everyone)),
                                  bpm=t.bpm)
        except Exception as e:
            from uvr6.automashup.audio.io import AudioLoadError
            from uvr6.inference.recovery import plain_error

            # AutoMashup needs 3 seconds to find a beat and a key: said in UVR's words, not as an
            # unexpected error
            if isinstance(e, AudioLoadError) and "required for analysis" in str(e):
                raise plain_error(RuntimeError, SHORT_SONG_RUN_TEXT) from e
            raise
        track = dataclasses.replace(with_key(track, t.key), stem_type=stem_of(t))
        # a vocal remix track runs in order, so its lyrics never jump around (Linear Vocal Mode)
        track.linear_vocal = not t.main and track.stem_type == "vocals"
        analysed[t.path] = track
        role = tr("Main track") if t.main else tr("Remix track")
        tell(tr("{role}: {name} ({values})").format(role=role, name=os.path.basename(t.path), values=describe(track)))
    if check is not None:
        check()
    base = analysed[recipe.main.path]
    if base.analysis is not None and float(base.analysis.rms) < 1e-5:
        from uvr6.inference.recovery import plain_error

        raise plain_error(RuntimeError, SILENT_MAIN_TEXT)
    # a remix track whose tempo cannot be brought to the main track's within Max Tempo Change would
    # play its parts off the beat: it is left out, and the console says so.
    # A silent remix track has nothing to give and is left out too.
    audible = []
    for t in recipe.donors:
        found = analysed[t.path].analysis
        if found is not None and float(found.rms) < 1e-5:
            tell(tr(SILENT_REMIX_TEXT).format(name=os.path.basename(t.path)))
        else:
            audible.append(t)
    if not audible:
        from uvr6.inference.recovery import plain_error

        raise plain_error(RuntimeError, ALL_SILENT_TEXT)
    usable = [t for t in audible if in_tempo_reach(base, analysed[t.path], recipe.rs.max_stretch_pct)]
    far = [t for t in audible if t not in usable]
    rs = recipe.rs
    notice = ""
    if far:
        # Every song the user added belongs in the remix (a remix must audibly contain parts of
        # the other songs). With Max Tempo Change as it comes (Automatic), a song further away is
        # stretched as far as it needs, half and double time counting as a match, so never beyond
        # 41%, and a line says it may sound loose. A Max Tempo Change the user set is kept: songs
        # beyond it are left out and said, unless that leaves none, when the closest is used.
        needs = {id(t): tempo_need_pct(base, analysed[t.path]) for t in far}
        automatic = bool(getattr(recipe, "auto_stretch", True))
        if automatic:
            stretched = list(far)
        elif not usable:
            closest = min(needs.values())
            stretched = [t for t in far if needs[id(t)] <= closest + 3.0]
        else:
            stretched = []
        if stretched:
            reach = max(needs[id(t)] for t in stretched) + 0.5
            rs = dataclasses.replace(recipe.rs, max_stretch_pct=max(reach, float(recipe.rs.max_stretch_pct)))
            usable = [t for t in audible if t in usable or t in stretched]
            far = [t for t in audible if t not in usable]
            for t in stretched:
                line = tr(CLOSEST_TEMPO_TEXT).format(name=os.path.basename(t.path), bpm=analysed[t.path].analysis.effective_bpm,
                                                     main=base.analysis.effective_bpm)
                notice = notice or line
                tell(line)
    for t in far:
        tell(tr(FAR_TEMPO_TEXT).format(name=os.path.basename(t.path), bpm=analysed[t.path].analysis.effective_bpm,
                                       main=base.analysis.effective_bpm))
    try:
        # never a refusal because nothing fits well enough, and never a remix that leaves the other
        # songs nearly out (see plan_with_presence)
        used: dict = {}
        plan, loose = plan_with_presence(plan_remix, base, [analysed[t.path] for t in usable], rs, recipe.rxs,
                                         recipe.variation, used=used)
        if loose:
            notice = notice or tr(LOOSE_FIT_TEXT)
            tell(tr(LOOSE_FIT_TEXT))
    except ValueError as e:
        said = _in_uvrs_words(e)
        if said is None:
            raise
        raise said from e
    tell(tr("{count} parts placed in the main track.").format(count=len(plan.placements)))
    # the plan names each song by the path its analysis was made under. The same file added again
    # under another spelling (a drag after a file dialog, / and \) is found in the analyses kept for
    # the session under the first spelling, so both spellings lead to the song.
    analysed = {**{track.path: track for track in analysed.values()}, **analysed}
    # what the plan was made with, for the knobs left on Automatic (the window shows it in the knob)
    shifts = [abs(float(v)) for k, v in plan.donor_pitches.items() if k != plan.base_path]
    picked = {"automashup_max_stretch": max([tempo_need_pct(base, analysed[t.path]) for t in usable], default=0.0),
              "automashup_max_shift": max(shifts, default=0.0),
              "automashup_min_score": float(getattr(used.get("rxs", recipe.rxs), "min_score", recipe.rxs.min_score)),
              "automashup_part_level": float(recipe.ms.overlay_gain_db), "automashup_main_dip": float(recipe.ms.duck_db),
              "automashup_low_cut": float(recipe.ms.overlay_hp_hz), "automashup_fade_bars": float(recipe.ms.edge_fade_bars)}
    version = RemixVersion(recipe=recipe, plan=plan, analysed=analysed, lines=lines, notice=notice, picked=picked,
                           sample_rate=int(base.sample_rate) if base.sample_rate else int(recipe.rs.output_sr))
    # where each part went: the Process Log always (the console with Verbose Mode on, see the run)
    for p in version.parts:
        process_log.LOG.line(f"automashup: {part_line(p)} ({p.section_label}, score {p.score:.2f})")
    for note in plan.notes[1:]:
        process_log.LOG.line(f"automashup: {note}")
    return version


# The share of the main track that carries parts of the other songs, at least, by Remix Amount. With
# AutoMashup's own rules (choruses only, six in ten of them) a remix of three songs can be the main
# track with half a minute of the others in it, or miss a song altogether. A remix must audibly
# hold the other songs.
PRESENCE_WANTED = {0.35: 0.2, 0.6: 0.5, 0.9: 0.7}
AUTO_MAX_STRETCH = 8.0      # Max Tempo Change as it comes: AutoMashup decides how far a song may be stretched


def presence(plan, base, donors) -> tuple[float, int]:
    """(the share of the main track's length with a part of another song over it, how many of the
    other songs have a part)."""
    spans = sorted((float(p.base_start), float(p.base_end)) for p in plan.placements)
    covered, end = 0.0, 0.0
    for start, stop in spans:
        start = max(start, end)
        if stop > start:
            covered += stop - start
            end = stop
    length = float(getattr(base.analysis, "duration", 0.0) or 0.0)
    used = {p.donor_path for p in plan.placements}
    return (covered / length if length > 0 else 0.0), sum(1 for d in donors if d.path in used)


def plan_with_presence(plan_remix, base, donors, rs, rxs, variation: int = 0, used: dict | None = None):
    """The remix plan with the user's settings, or, when it leaves the other songs nearly out, the
    first of a few wider plans that holds them: verses too, more of the sections, then parts that fit
    less closely. Returns (plan, whether the fit had to be loosened). A plan that already holds
    every song over enough of the main track is AutoMashup's own, untouched."""
    wanted = PRESENCE_WANTED.get(round(float(rxs.intensity), 2), 0.5)
    tries = [(rxs, False),
             (dataclasses.replace(rxs, enhance_verses=True), False),
             (dataclasses.replace(rxs, enhance_verses=True, intensity=1.0), False),
             (dataclasses.replace(rxs, enhance_verses=True, intensity=1.0, min_score=min(rxs.min_score, 0.3)), True),
             (dataclasses.replace(rxs, enhance_verses=True, intensity=1.0, min_score=0.0), True)]
    best, first_error = None, None
    for settings, loose in tries:
        try:
            plan = plan_remix(base, donors, rs, settings, variation=variation)
        except ValueError as e:
            if "compatibility gate" not in str(e):
                raise
            first_error = first_error or e
            continue
        share, songs = presence(plan, base, donors)
        rank = (songs, share)
        if best is None or rank > best[0]:
            best = (rank, plan, loose)
        if best[1] is plan and used is not None:
            used["rxs"] = settings          # the settings the plan that is kept was made with
        if songs == len(donors) and share >= wanted:
            return plan, loose
    if best is None:
        raise first_error
    return best[1], best[2]


# ------------------------------------------------------------------ what the analysis says, in plain words
SUMMARY_TEXT = tr_noop("Main track: {main}. Adding {others}.")
# what is added, by the kind of track ("vocals from B, drums from C")
PART_FROM = {"vocals": tr_noop("vocals from {name}"), "drums": tr_noop("drums from {name}"),
             "bass": tr_noop("bass from {name}"), "other": tr_noop("other parts from {name}"),
             "instrumental": tr_noop("the instrumental of {name}")}
PART_OF_TEXT = tr_noop("parts of {name}")
AND_MORE_TEXT = tr_noop("and {count} more")
SUMMARY_FAR_TEXT = tr_noop("{name} is far from the main track in tempo, so it may sound loose.")
BEST_MAIN_TEXT = tr_noop("{name} suits best as the main track, so AutoMashup chose it. Click Main on another song "
                         "to change that.")
PART_KINDS = ("Vocals", "Drums", "Bass", "Other")


def short_name(path: str, limit: int = 26) -> str:
    """A song's name for a one line summary: no folder, no extension, cut in the middle when long."""
    name = os.path.splitext(os.path.basename(path))[0]
    return name if len(name) <= limit else f"{name[:limit - 9]}...{name[-6:]}"


def song_name(path: str, limit: int = 26) -> str:
    """A song's short name without the stem name UVR wrote at its end: "Song", not "Song_(Vocals)"."""
    name = os.path.splitext(os.path.basename(path))[0]
    tag = _UVR_TAG.search(name)
    if tag is not None and name[:tag.start()].strip(" _-"):
        name = name[:tag.start()].rstrip(" _-")
    return name if len(name) <= limit else f"{name[:limit - 9]}...{name[-6:]}"


def parts_text(items, most: int = 4) -> str:
    """"vocals from B, drums from C, parts of D" for (AutoMashup stem type, path) pairs, each said
    once, in the order given. Past ``most`` of them the rest is counted ("and 3 more")."""
    said: list[str] = []
    for stem, path in items:
        name = song_name(path)
        text = tr(PART_FROM.get(str(stem), PART_OF_TEXT)).format(name=name)
        if text not in said:
            said.append(text)
    if len(said) > most:
        said = said[:most - 1] + [tr(AND_MORE_TEXT).format(count=len(said) - (most - 1))]
    return ", ".join(said)


def _kind(track: "MashupTrack") -> str:
    return (kind_found(track.path) or "") if track.kind == KIND_AUTO else track.kind


def summary_of(tracks, max_stretch_pct: float = 8.0) -> str:
    """After the analysis, what a remix of these songs will be: "Main track: A. Adding parts of B, C."
    and, when a song is far in tempo, that it may sound loose. A warning, never a refusal. "" until
    there is a main track and another song to add."""
    main = main_track(tracks)
    others = remix_tracks(tracks) if main is not None else []
    if main is None or not others:
        return ""
    text = tr(SUMMARY_TEXT).format(main=short_name(main.path), others=parts_text((stem_of(t), t.path) for t in others))
    base = analysis_for(main)
    if base is not None and base.analysis is not None:
        for t in others:
            found = analysis_for(t)
            if found is not None and found.analysis is not None and not in_tempo_reach(base, found, max_stretch_pct):
                text += " " + tr(SUMMARY_FAR_TEXT).format(name=short_name(t.path))
                break
    return text


def best_main(tracks, max_stretch_pct: float = 8.0):
    """The song that suits best as the main track, or None to keep the one there is: a whole song or
    an instrumental before a single part (vocals, drums...), then the one whose tempo the most other
    songs can follow. The main track stays unless another is clearly better."""
    def rank(candidate):
        base = analysis_for(candidate)
        if base is None or base.analysis is None:
            return None
        reach = 0
        for t in tracks:
            if t is candidate:
                continue
            found = analysis_for(t)
            if found is not None and found.analysis is not None and in_tempo_reach(base, found, max_stretch_pct):
                reach += 1
        return (0 if _kind(candidate) in PART_KINDS else 1, reach)

    current = main_track(tracks)
    ranked = [(rank(t), t) for t in tracks if not t.muted]
    ranked = [(r, t) for r, t in ranked if r is not None]
    if current is None or not ranked:
        return None
    now = rank(current)
    best_rank, best = max(ranked, key=lambda item: item[0])
    return best if now is not None and best is not current and best_rank > now else None


def tempo_need_pct(main, other) -> float:
    """The tempo change in percent that brings ``other`` to the main track's tempo, half and double
    time counting as a match (0 when a tempo is unknown)."""
    import math

    a, b = float(main.analysis.effective_bpm), float(other.analysis.effective_bpm)
    if a <= 0 or b <= 0:
        return 0.0
    need = min(abs(math.log2(a / (b * m))) for m in (0.5, 1.0, 2.0))
    return (2.0 ** need - 1.0) * 100.0


def in_tempo_reach(main, other, max_stretch_pct: float) -> bool:
    """Whether ``other`` (an analysed AutoMashup Track) can be brought to the main track's tempo
    within ``max_stretch_pct``, half and double time counting as a match."""
    import math

    a, b = float(main.analysis.effective_bpm), float(other.analysis.effective_bpm)
    if a <= 0 or b <= 0:
        return True
    need = min(abs(math.log2(a / (b * m))) for m in (0.5, 1.0, 2.0))
    return 2.0 ** need <= (1.0 + max(float(max_stretch_pct), 0.0) / 100.0) * 1.005


def part_line(part) -> str:
    """"1:04 to 1:20: song.wav" for one placed part."""
    return tr("{start} to {end}: {name}").format(start=_clock(part.base_start), end=_clock(part.base_end),
                                                name=os.path.basename(part.donor_path))


def drumless_donors(recipe: RemixRecipe, check=None, progress=None, say=None) -> dict:
    """With Remix Drums off: each remix track that is a whole song, without its drums ({path: LoadedAudio}).
    Separated once with the installed 4 stem model and kept in the shared stem cache (vocals, bass and other
    and anything else the model makes, summed), or, with no such model, thinned by the harmonic and percussive filter. A track that is already
    a part (vocals, drums, bass, other) is left as the user chose it."""
    from uvr6.audio import percussive, stem_cache
    from uvr6.automashup.audio.io import LoadedAudio, load_audio
    from uvr6.inference.progress import CancelledError

    def tell(text: str) -> None:
        if say is not None:
            say(text)

    needed = [t for t in recipe.donors if stem_of(t) in FULL_SONG_STEMS]
    if not needed:
        return {}
    model = stem_cache.find_model()
    if model is None:
        tell(tr(DRUMS_NO_MODEL_TEXT))
    out = {}
    for i, t in enumerate(needed):
        def part(f: float, i=i) -> None:
            if progress is not None:
                progress((i + min(max(float(f), 0.0), 1.0)) / len(needed))

        audio = None
        if model is not None:
            try:
                if stem_cache.lookup(t.path, model) is None:
                    tell(tr(DRUMS_SEPARATING_TEXT).format(name=os.path.basename(t.path)))
                stems, rate = stem_cache.separate(t.path, model, check, part, gpu=recipe.gpu)
                mixed = stem_cache.without(stems, "drums")      # vocals, bass and other (guitar, piano too)
                audio = LoadedAudio(samples=np.ascontiguousarray(mixed, dtype=np.float32), sample_rate=int(rate),
                                    path=t.path)
            except CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 (the filter is the fallback, and the console says so)
                log.warning("AutoMashup could not separate %s: %s", t.path, e, exc_info=True)
                tell(tr(DRUMS_FAILED_TEXT).format(name=os.path.basename(t.path)))
        if audio is None:
            if check is not None:
                check()
            source = load_audio(t.path)
            audio = LoadedAudio(samples=percussive.without_drums(source.samples, source.sample_rate, check),
                                sample_rate=int(source.sample_rate), path=t.path)
            part(1.0)
        out[t.path] = audio
    return out


def stem_aware_stretcher(recipe: RemixRecipe, rs, check=None, say=None, fell_back=None, signalsmith_on: bool = False):
    """Stem-aware as AutoMashup's Quality: what stretches a remix track for the renderer
    (``render_remix``'s ``donor_stretch``).

    A whole song is separated once (the shared stem cache, so Remix Drums and the next remix use the
    same stems) and each stem goes through Rubber Band with its own settings, balanced and lined up
    (``uvr6.audio.stem_aware``). With Remix Drums off the drums stem is left out, as the song was given
    without it. A remix track that is already a part gets that part's setting. With no model, or when
    the separation fails, None is answered: the renderer stretches the track with Finer, and the
    console says so. ``fell_back(text)`` gets that line too, for the window that made the remix.
    ``signalsmith_on``: AutoMashup's Engine is Signalsmith and it works, so every stem but the drums
    goes through it (``stem_aware.by_signalsmith``)."""
    from uvr6.audio import pyrb, signalsmith, stem_aware, stem_cache
    from uvr6.automashup.audio.io import LoadedAudio
    from uvr6.automashup.mixing.render import _prepare
    from uvr6.inference.progress import CancelledError
    from uvr6.tools import stem_aware_tool

    by_path = {t.path: t for t in recipe.donors}
    said: set = set()

    def tell(text: str) -> None:
        if text not in said:
            said.add(text)
            if say is not None:
                say(text)

    def stretched(path, x, sr, ratio, semitones, progress=None):
        t = by_path.get(path)
        if t is None:
            return None
        time_ratio = 1.0 / float(ratio)
        pitched = abs(float(semitones)) > 1e-3
        kind = stem_of(t)
        if kind not in FULL_SONG_STEMS:
            if stem_aware.by_signalsmith(stem_aware.kind_of(kind), signalsmith_on):
                return signalsmith.render(x, int(sr), time_ratio=time_ratio, semitones=float(semitones),
                                          formant=bool(stem_aware.settings_for(kind, pitched).formant), cancel=check)
            return pyrb.render(x, int(sr), time_ratio=time_ratio, semitones=float(semitones),
                               options=stem_aware.settings_for(kind, pitched), cancel=check)
        model = recipe.stem_model
        if model is None:
            text = tr(STEM_AWARE_NO_MODEL_TEXT)
            tell(text)
            if fell_back is not None:
                fell_back(text)
            return None

        def half(start: float):
            return None if progress is None else (lambda f: progress(start + 0.5 * min(max(float(f), 0.0), 1.0)))

        try:
            if stem_cache.lookup(path, model) is None:
                tell(tr(STEM_AWARE_SEPARATING_TEXT).format(name=os.path.basename(path)))
            stems, rate = stem_cache.separate(path, model, check, half(0.0), gpu=recipe.gpu)
        except CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 (Finer is the fallback, and the console says so)
            log.warning("AutoMashup could not separate %s for Stem-aware: %s", path, e, exc_info=True)
            text = tr(STEM_AWARE_FAILED_TEXT).format(name=os.path.basename(path))
            tell(text)
            if fell_back is not None:
                fell_back(text)
            return None
        stems = stem_aware_tool.plain_stems(stems)
        if not getattr(recipe, "remix_drums", True):
            stems = {name: stem for name, stem in stems.items() if name != "drums"}
        # each stem the way the renderer prepared the song itself (rate, channels), so they still add up to it
        ready = {name: _prepare(LoadedAudio(samples=np.asarray(stem, dtype=np.float32), sample_rate=int(rate), path=path), rs)
                 for name, stem in stems.items()}
        return stem_aware.render(x, ready, int(sr), time_ratio=time_ratio, semitones=float(semitones),
                                 progress=half(0.5), cancel=check, signalsmith_on=signalsmith_on)

    return stretched


def render_version(version: RemixVersion, check=None, progress=None, say=None) -> RemixVersion:
    """Step three: the main track whole, the parts layered in. Fills ``version.samples``. The same
    plan and songs always give the same audio, so a version whose audio was let go is made again.
    With Remix Drums off the remix tracks are placed exactly as with it on, without their drums."""
    from uvr6.automashup.audio import stretch
    from uvr6.automashup.mixing.remix_render import render_remix

    recipe = version.recipe
    levels = {t.path: float(t.level_db) for t in recipe.donors if t.level_db}
    rs = dataclasses.replace(recipe.rs, output_sr=int(version.sample_rate))
    donor_audio = None
    version.stem_note = ""

    def lines(text: str) -> None:
        version.lines.append(text)
        if say is not None:
            say(text)

    def share(low: float, high: float):
        def to(fraction: float, _text: str = "") -> None:
            if check is not None:
                check()
            if progress is not None:
                progress(low + (high - low) * min(max(float(fraction), 0.0), 1.0))
        return to

    plan = version.plan
    if getattr(recipe.ms, "beat_lock", False):
        # Beat lock first (it can separate both songs, which the drums below then read from the cache)
        locked = beat_locked_plan(version, check, share(0.0, 0.25), lines)
        if locked is not None:
            plan = locked
        outer = progress

        def progress(fraction: float) -> None:        # noqa: F811 (the rest of the render after the lock)
            if outer is not None:
                outer(0.25 + 0.75 * float(fraction))

    mode = recipe_drums(recipe)
    whole = any(stem_of(t) in FULL_SONG_STEMS for t in recipe.donors)
    if not whole:
        mode = DRUMS_ON                 # no remix track is a whole song: nothing to take drums out of
    split = {DRUMS_ON: 0.0, DRUMS_OFF: 0.5, DRUMS_MAIN: 0.4}[mode]
    if mode != DRUMS_ON:
        donor_audio = drumless_donors(recipe, check, share(0.0, split if mode == DRUMS_OFF else split / 2), lines)
    found = None
    if mode == DRUMS_MAIN:
        found = main_drum_bars(version, check, share(split / 2, split), lines)
        if not any(found[0]):
            lines(tr(DRUMS_MAIN_NONE_TEXT))
            mode, donor_audio = DRUMS_ON, None
        elif all(found[0]):
            lines(tr(DRUMS_MAIN_ALL_TEXT))
            mode = DRUMS_OFF
        else:
            lines(tr(DRUMS_MAIN_BARS_TEXT).format(bars=sum(1 for a in found[0] if not a), total=len(found[0])))

    # the Engine: Signalsmith when chosen and working, else Rubber Band, and the console says so
    ss_engine = None
    if getattr(recipe, "signalsmith", False):
        from uvr6.audio import signalsmith

        if signalsmith.available():
            ss_engine = {"cheaper": bool(recipe.ss_cheaper), "formant": bool(recipe.ss_formant)}
        else:
            lines(tr(signalsmith.FELL_BACK_TEXT))

    def render(audio, drums_on: bool, step):
        stretch.set_cancel(check)
        stretch.set_options(getattr(recipe, "rb_options", None))
        stretch.set_engine(ss_engine)
        once = dataclasses.replace(recipe, remix_drums=drums_on, main_drums=False)
        try:
            return render_remix(plan, version.analysed, rs, recipe.ms, progress=step, donor_gain_db=levels,
                                donor_audio=audio,
                                donor_stretch=stem_aware_stretcher(once, rs, check, lines,
                                                                   fell_back=lambda text: setattr(version, "stem_note", text),
                                                                   signalsmith_on=ss_engine is not None)
                                if getattr(recipe, "stem_aware", False) else None)
        except ValueError as e:
            said = _in_uvrs_words(e)
            if said is None:
                raise
            raise said from e
        finally:
            stretch.set_cancel(None)
            stretch.set_options(None)
            stretch.set_engine(None)

    if mode == DRUMS_MAIN:
        # the remix made twice, with and without the remix drums, the same parts in the same places, and
        # the one without them used in the bars where the main track has drums of its own
        middle = split + (1.0 - split) / 2
        result = render(None, True, share(split, middle))
        less = render(donor_audio, False, share(middle, 1.0))
        samples = blend_drums(result.samples, less.samples, found[0], found[1], int(result.sample_rate),
                              drum_fade_s(recipe, found[1]))
    else:
        result = render(donor_audio, mode == DRUMS_ON, share(split, 1.0))
        samples = result.samples
    version.samples = np.ascontiguousarray(samples, dtype=np.float32)
    version.sample_rate = int(result.sample_rate)
    return version


# ------------------------------------------------------------------ Remix Drums: Main drums
MAIN_DRUMS_FADE_S = 0.06        # each change is a short fade that ends on the bar line, so a downbeat lands whole
MAIN_DRUMS_RATIO = 0.15         # a bar has drums when its drum stem is at least this part of the song (about -16 dB)
MAIN_DRUMS_RATIO_FILTER = 0.3   # the same with the filter, which hears some drums in any song
MAIN_DRUMS_FLOOR = 0.003        # and is louder than this (about -50 dB), so silence is no drums
MAIN_DRUMS_WINDOW_S = 2.0       # the bar length when the main track has no beat grid


def beat_locked_plan(version, check=None, progress=None, say=None):
    """Beat lock (a remix track can drift up to 20 ms off the main beat within a part):
    the plan with each remix track's stretch corrected from the drift
    its drum hits show against the main track's, and each part moved onto the beat. From the drum stems in
    the shared stem cache. None when there is nothing to lock (no 4 stem model, a main track without drums,
    no remix track with drums), and the plan is used as it is."""
    from uvr6.audio import drum_clash, stem_cache
    from uvr6.automashup.audio.io import load_audio
    from uvr6.inference.progress import CancelledError

    recipe = version.recipe
    plan = version.plan
    model = stem_cache.find_model()
    if model is None or not plan.placements:
        return None

    def drum_hits(track, part):
        kind = stem_of(track)
        if kind == "drums":
            audio = load_audio(track.path)
            return drum_clash.onsets(audio.samples, int(audio.sample_rate))
        if kind not in FULL_SONG_STEMS:
            return None
        stems, rate = stem_cache.separate(track.path, model, check, part, gpu=recipe.gpu)
        return drum_clash.onsets(stems["drums"], int(rate)) if "drums" in stems else None

    tracks = [recipe.main] + [t for t in recipe.donors if t.path in {p.donor_path for p in plan.placements}]

    def part(i):
        return None if progress is None else (lambda f: progress((i + min(max(float(f), 0.0), 1.0)) / len(tracks)))

    try:
        main_hits = drum_hits(recipe.main, part(0))
        if main_hits is None or main_hits.size < drum_clash.LOCK_MIN_HITS:
            return None
        ratios = dict(plan.donor_ratios)
        placements = list(plan.placements)
        changed = False
        for n, t in enumerate(tracks[1:], 1):
            hits = drum_hits(t, part(n))
            if hits is None or hits.size < drum_clash.LOCK_MIN_HITS:
                continue
            ratio, starts, report = drum_clash.lock_donor(main_hits, hits, placements, t.path,
                                                          ratios.get(t.path, 1.0))
            if not starts:
                continue
            ratios[t.path] = ratio
            changed = True
            for i, start in starts.items():
                placements[i] = dataclasses.replace(placements[i], donor_start=start)
            log.info("Beat lock %s: tempo %+.3f %%, parts moved %s ms (%d of %d)", os.path.basename(t.path),
                     report["drift"] * 100.0, report["shifts_ms"], report["locked"], report["parts"])
            if say is not None:
                say(tr(BEAT_LOCK_TEXT).format(name=os.path.basename(t.path)))
    except CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 (the plan as it is, a remix is still made)
        log.warning("AutoMashup could not beat lock: %s", e, exc_info=True)
        return None
    if progress is not None:
        progress(1.0)
    if not changed:
        return None                 # nothing was locked: the plan as it is
    return dataclasses.replace(plan, donor_ratios=ratios, placements=placements)


def drum_fade_s(recipe, edges) -> float:
    """How long a Main drums change takes: a beat with seamless edges (the default),
    else MAIN_DRUMS_FADE_S."""
    if not getattr(getattr(recipe, "ms", None), "seamless_edges", False):
        return MAIN_DRUMS_FADE_S
    bars = np.diff(np.asarray(edges, dtype=np.float64))
    return max(MAIN_DRUMS_FADE_S, float(np.median(bars)) / 4.0) if bars.size else MAIN_DRUMS_FADE_S


def drums_mode(value) -> str:
    """The Remix Drums choice a stored value stands for: a bool from an older build (On or Off, what
    it meant), the English choice, or anything else as the default (Main drums)."""
    if isinstance(value, bool):
        return DRUMS_ON if value else DRUMS_OFF
    text = str(value).strip().lower()
    for choice in DRUMS_CHOICES:
        if text == choice.lower():
            return choice
    if text in ("false", "0", "no"):
        return DRUMS_OFF
    if text in ("true", "1", "yes"):
        return DRUMS_ON
    return DRUMS_DEFAULT


def recipe_drums(recipe) -> str:
    if not getattr(recipe, "remix_drums", True):
        return DRUMS_OFF
    return DRUMS_MAIN if getattr(recipe, "main_drums", False) else DRUMS_ON


def bar_edges(downbeats, duration: float) -> list:
    """The main track cut into bars: 0, every downbeat inside it, its end. With fewer than two downbeats,
    even windows instead."""
    inside = sorted(float(d) for d in downbeats or () if 0.0 < float(d) < duration)
    if len(inside) < 2:
        count = max(1, int(np.ceil(duration / MAIN_DRUMS_WINDOW_S)))
        return [min(i * MAIN_DRUMS_WINDOW_S, duration) for i in range(count)] + [duration]
    edges = [0.0] + inside + [duration]
    return [a for i, a in enumerate(edges) if i == 0 or a - edges[i - 1] > 1e-3]


def drum_activity(drums, mix, sample_rate: int, edges, ratio: float = MAIN_DRUMS_RATIO) -> list:
    """Per bar (between two edges, in seconds): whether the drums play there. A single bar without drums
    between two bars with drums is a fill or a stop, so it counts as with drums (no flicker)."""
    d = np.asarray(drums, dtype=np.float32)
    m = np.asarray(mix, dtype=np.float32)
    active = []
    for a, b in zip(edges[:-1], edges[1:]):
        i0, i1 = int(round(a * sample_rate)), int(round(b * sample_rate))
        seg_d, seg_m = d[i0:i1], m[i0:i1]
        if seg_d.size == 0 or seg_m.size == 0:
            active.append(False)
            continue
        level_d = float(np.sqrt(np.mean(np.square(seg_d, dtype=np.float64))))
        level_m = float(np.sqrt(np.mean(np.square(seg_m, dtype=np.float64))))
        active.append(level_d > MAIN_DRUMS_FLOOR and level_d > ratio * level_m)
    for i in range(1, len(active) - 1):
        if not active[i] and active[i - 1] and active[i + 1]:
            active[i] = True
    return active


def drum_mask(active, edges, length: int, sample_rate: int, fade_s: float = MAIN_DRUMS_FADE_S) -> np.ndarray:
    """Per sample, 1 where the remix drums stay out and 0 where they play, with a short ramp ending on each
    bar line where it changes."""
    hard = np.zeros(int(length), dtype=np.float32)
    for on, a, b in zip(active, edges[:-1], edges[1:]):
        if on:
            hard[int(round(a * sample_rate)):int(round(b * sample_rate))] = 1.0
    if len(edges) and edges[-1] * sample_rate < length and active and active[-1]:
        hard[int(round(edges[-1] * sample_rate)):] = 1.0       # a rendered tail past the last bar line
    mask = hard.copy()
    fade = max(1, int(round(fade_s * sample_rate)))
    for c in np.flatnonzero(np.diff(hard)) + 1:
        low = max(0, int(c) - fade)
        old, new = float(hard[c - 1]), float(hard[c])
        mask[low:c] = old + (new - old) * (np.arange(1, c - low + 1, dtype=np.float32) / float(c - low))
    return mask


def blend_drums(full, less, active, edges, sample_rate: int, fade_s: float = MAIN_DRUMS_FADE_S) -> np.ndarray:
    """The remix with its remix drums (``full``) where the main track has none, the one without them
    (``less``) where it has drums. The two are the same remix but for the remix drums."""
    full = np.asarray(full, dtype=np.float32)
    less = np.asarray(less, dtype=np.float32)
    n = min(len(full), len(less))
    mask = drum_mask(active, edges, n, sample_rate, fade_s)
    if full.ndim > 1:
        mask = mask[:, None]
    out = full.copy()
    out[:n] = full[:n] * (1.0 - mask) + less[:n] * mask
    return out


def main_drum_bars(version, check=None, progress=None, say=None):
    """Where the main track has drums of its own, bar by bar: ([bool per bar], [edges in seconds]). From
    its drum stem in the shared stem cache (the installed 4 stem model), else from the filter."""
    from uvr6.audio import percussive, stem_cache
    from uvr6.automashup.audio.io import load_audio
    from uvr6.inference.progress import CancelledError

    def tell(text: str) -> None:
        if say is not None:
            say(text)

    recipe = version.recipe
    main = recipe.main
    base = (version.analysed or {}).get(version.plan.base_path)
    grid = getattr(getattr(base, "analysis", None), "beat_grid", None)
    downbeats = grid.downbeats() if grid is not None else []
    kind = stem_of(main)
    if kind not in FULL_SONG_STEMS:
        # a main track that is a part: drums all through when it is the drums, none when it is another part
        source = load_audio(main.path)
        duration = len(source.samples) / float(source.sample_rate)
        edges = bar_edges(downbeats, duration)
        if progress is not None:
            progress(1.0)
        return [kind == "drums"] * (len(edges) - 1), edges
    drums = mix = None
    rate = 0
    ratio = MAIN_DRUMS_RATIO
    model = stem_cache.find_model()
    if model is not None:
        try:
            if stem_cache.lookup(main.path, model) is None:
                tell(tr(DRUMS_MAIN_SEPARATING_TEXT).format(name=os.path.basename(main.path)))
            stems, rate = stem_cache.separate(main.path, model, check, progress, gpu=recipe.gpu)
            if "drums" not in stems:
                raise KeyError("drums")
            drums, mix = stems["drums"], stem_cache.without(stems)
        except CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 (the filter is the fallback, and the console says so)
            log.warning("AutoMashup could not separate the main track %s: %s", main.path, e, exc_info=True)
            tell(tr(DRUMS_MAIN_FAILED_TEXT).format(name=os.path.basename(main.path)))
    else:
        tell(tr(DRUMS_MAIN_NO_MODEL_TEXT))
    if drums is None:
        if check is not None:
            check()
        source = load_audio(main.path)
        mix = np.asarray(source.samples, dtype=np.float32)
        drums = mix - percussive.without_drums(mix, source.sample_rate, check)
        rate = int(source.sample_rate)
        ratio = MAIN_DRUMS_RATIO_FILTER
    n = min(len(drums), len(mix))
    duration = n / float(rate)
    edges = bar_edges(downbeats, duration)
    active = drum_activity(drums[:n], mix[:n], int(rate), edges, ratio)
    if progress is not None:
        progress(1.0)
    return active, edges


def make_version(recipe: RemixRecipe, check=None, progress=None, say=None) -> RemixVersion:
    """The whole remix of ``recipe``: analysed, planned and rendered."""
    def part(low: float, high: float):
        return None if progress is None else (lambda f: progress(low + (high - low) * min(max(f, 0.0), 1.0)))

    version = plan_version(recipe, check, part(0.0, 0.35), say)
    return render_version(version, check, part(0.4, 1.0), say)


def plan_another(recipe: RemixRecipe, others: list, check=None, progress=None, say=None, tries: int = 8) -> RemixVersion:
    """Try Another: the next variation of ``recipe`` whose parts differ from every version in
    ``others``. AutoMashup picks among the parts that fit almost as well as the best ones, so two
    variations can come out the same. Those are passed over. Raises when no other version is found."""
    from uvr6.inference.recovery import plain_error

    same = [v for v in others if v.recipe.base == recipe.base]
    variation = max([v.variation for v in same], default=-1) + 1
    for _ in range(max(1, int(tries))):
        quiet: list[str] = []
        version = plan_version(dataclasses.replace(recipe, variation=variation), check, progress, quiet.append)
        if not any(version.same_parts(v) for v in same):
            if say is not None:
                for line in version.lines:
                    say(line)
            return version
        variation += 1
    raise plain_error(RuntimeError, NO_OTHER_TEXT)


class RemixStore:
    """The remixes made this session, for the AutoMashup window to go back and forth between.

    Every version keeps its plan. The audio of the last few that were made or heard is kept too
    (a remix is as large in memory as its song). An older one is rendered again when it is asked
    for. Nothing is kept unless the window is there to show it (``listening``)."""

    AUDIO_KEPT = 3
    MAX_VERSIONS = 12

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.versions: list[RemixVersion] = []
        self._recent: list[RemixVersion] = []
        self._pending: RemixVersion | None = None
        self.listening = False

    def add(self, version: RemixVersion) -> RemixVersion:
        with self._lock:
            if version not in self.versions:
                self.versions.append(version)
                while len(self.versions) > self.MAX_VERSIONS:
                    old = self.versions.pop(0)
                    old.samples = None
                    if old in self._recent:
                        self._recent.remove(old)
        self.touch(version)
        return version

    def touch(self, version: RemixVersion) -> None:
        """``version`` was made or heard: its audio is kept, the audio of the one unused longest goes."""
        with self._lock:
            if version in self._recent:
                self._recent.remove(version)
            self._recent.append(version)
            while len(self._recent) > self.AUDIO_KEPT:
                old = self._recent.pop(0)
                if old is not self._pending:
                    old.samples = None

    def find(self, signature: tuple) -> RemixVersion | None:
        with self._lock:
            return next((v for v in self.versions if v.signature == signature), None)

    def remove(self, version: RemixVersion) -> None:
        with self._lock:
            for group in (self.versions, self._recent):
                if version in group:
                    group.remove(version)
            version.samples = None

    def clear(self) -> None:
        with self._lock:
            for v in self.versions:
                v.samples = None
            self.versions = []
            self._recent = []
            self._pending = None

    # the hand off of Save Remix: the window names the version, the run that starts next writes it
    def set_pending(self, version: RemixVersion | None) -> None:
        with self._lock:
            self._pending = version

    def pending(self) -> RemixVersion | None:
        with self._lock:
            return self._pending

    def take_pending(self) -> RemixVersion | None:
        with self._lock:
            version, self._pending = self._pending, None
            return version


STORE = RemixStore()


# ------------------------------------------------------------------ Select Input and the main track
# The first song chosen in Select Input
# becomes the main track when the AutoMashup window opens or a run starts from the main window. The
# user can still pick another main track in the window. False would leave Select Input unused.
SELECT_INPUT_IS_MAIN = True


def selected_main(settings: Settings) -> str:
    """The song Select Input names as the main track ("" when the rule is off or it names none)."""
    # AutoMashup's row writes its main song straight into
    # automashup_tracks, and no other list may name it: the single-file tools' files never change
    # AutoMashup's songs. Nothing outside AutoMashup's own keys is read here.
    return ""


def adopt_selected_main(settings: Settings) -> bool:
    """With the rule on: put Select Input's song into the AutoMashup songs as the main track.
    Returns whether the songs changed."""
    path = selected_main(settings)
    if not path:
        return False
    tracks = tracks_from_settings(settings)
    key = os.path.normcase(os.path.abspath(path))
    found = next((t for t in tracks if os.path.normcase(os.path.abspath(t.path)) == key), None)
    if found is not None and found.main:
        return False
    if found is None:
        found = MashupTrack(path=path)
        tracks.insert(0, found)
    for t in tracks:
        t.main = t is found
    found.muted = found.solo = False
    settings.automashup_tracks = [t.to_dict() for t in tracks]
    return True


# ------------------------------------------------------------------ the run
def write_version(version: RemixVersion, export_dir: str, options: ToolOptions) -> list[StemOutput]:
    """Write a remix as the tool's output: the one way a remix reaches the disk, whichever way it
    was asked for (Start Processing, or Save Remix in the AutoMashup window)."""
    save_path = output_path(version.main_path, export_dir, options, version.variation)
    samples = np.ascontiguousarray(version.samples, dtype=np.float32)
    final = options.write(save_path, samples, int(version.sample_rate), label="AutoMashup", source_path=version.main_path)
    if not final:
        return []
    version.saved_path = final
    return [StemOutput(source_path=version.main_path, stem="AutoMashup", path=final,
                       detail=tr("Remixed with {names}").format(names=", ".join(version.donor_names)))]


def automashup_run(settings: Settings, export_dir: str, reporter: ProgressReporter, cancel: CancelToken,
                   options: ToolOptions | None = None) -> list[StemOutput]:
    """The AutoMashup tool: the remix of the window's main track, written to ``export_dir``.

    Save Remix in the AutoMashup window hands over the version being heard (``STORE``), and it is
    written as it is. Otherwise the remix the settings describe is made, or taken from the session
    when the window already made exactly that one. Every way writes through ``write_version``."""
    options = options or ToolOptions.from_settings(settings)

    def say(text: str) -> None:
        reporter.write_to_console(f"{text}\n", "")

    def progress(fraction: float) -> None:
        reporter.set_progress_bar(0.02 + 0.88 * fraction)

    version = STORE.take_pending()
    made = False
    if version is None:
        adopt_selected_main(settings)
        recipe = recipe_of(settings)
        version = STORE.find(recipe.signature) if STORE.listening else None
        if version is None:
            with timing.stage(timing.PROCESS):
                version = make_version(recipe, cancel.check, progress, say)
            made = True
            if STORE.listening:
                STORE.add(version)
    if not made:
        for line in version.lines:
            say(line)
    if bool(getattr(settings, "is_show_timings", False)):
        for p in version.parts:
            say(f"  {part_line(p)}")
    if version.samples is None:
        # the session let this version's audio go: the same plan gives the same audio again
        with timing.stage(timing.PROCESS):
            render_version(version, cancel.check, lambda f: progress(0.4 + 0.6 * f), say)
        STORE.touch(version)
    cancel.check()
    reporter.set_progress_bar(0.92)
    outputs = write_version(version, export_dir, options)
    reporter.set_progress_bar(0.98)
    return outputs


def _clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


__all__ = ["MashupTrack", "tracks_from_settings", "main_track", "remix_tracks", "stem_of", "kind_found",
           "analyze_track", "cached_analysis", "describe", "key_text", "automashup_run", "settings_of",
           "output_path", "RemixRecipe", "RemixVersion", "RemixStore", "STORE", "recipe_of", "plan_version",
           "render_version", "make_version", "plan_another", "write_version", "part_line", "selected_main",
           "adopt_selected_main", "KEY_AUTO", "KEY_NAMES", "BPM_MIN", "BPM_MAX",
           "bpm_set", "key_of", "with_key", "analysis_for", "AMOUNTS", "SECTION_BARS", "CHORUS_LAYERS", "KINDS", "KIND_AUTO",
           "LEVEL_MIN_DB", "LEVEL_MAX_DB"]
