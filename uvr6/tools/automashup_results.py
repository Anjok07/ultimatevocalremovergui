"""From Finished Results to AutoMashup: which stems of a run go into a remix.

After a separation the stems are in Finished Results. This module is the list behind the Choose
Stems step, without Qt: the songs of the run, each with its stems, which of them are ticked, the
quick ways to tick one kind of stem in every song, the search by song name, the count, and what
the chosen stems become in the AutoMashup window.

UVR already knows what every stem is, so a stem arrives as that kind of track (Vocals, Drums,
Bass, Instrumental ...) and nothing is separated again. The volume a stem has in the Finished
Results player is the level its row starts at in AutoMashup, and a stem that is silent in the
player (muted, or left out by another stem's Solo) starts unticked.

The files are only ever read. Nothing here writes or changes a result.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from uvr6.audio import midi_preview
from uvr6.tools import automashup_tool as am
from uvr6.translate import tr_noop

GOOD_MIN, GOOD_MAX = 2, 8       # how many songs and stems make a good remix (a guide, never a limit)
MIME = "application/x-uvr6-stems"       # a stem row dragged out of Finished Results
MAX_DRAGGED = 64
REMIX_STEM = "AutoMashup"       # the stem name of a remix the AutoMashup tool wrote

# The line under the list. {count} is what is ticked, {total} what the remix would have with the
# songs that are already in the AutoMashup window.
GUIDE_NONE = tr_noop("No stems selected yet. Select the stems you want to remix.")
# nothing new is selected, but AutoMashup already has songs (the stems sent earlier): the button
# still opens it (or a user who closed the window could not get back to it)
GUIDE_NONE_WITH = tr_noop("No new stems selected. AutoMashup already has your songs: open it as it is, or select "
                          "more stems to add.")
GUIDE_ONE = tr_noop("1 stem selected. A remix needs at least 2, so select another one or add more later.")
# every selected stem is from one song, and AutoMashup has no song yet: a remix needs a second one
GUIDE_ONE_SONG = tr_noop("{count} stems of one song selected. A remix needs a second song: select it here or add it "
                         "in AutoMashup.")
GUIDE_ONLY_SONG = tr_noop("A remix needs a second song. Send these stems, then click Add Songs in the AutoMashup "
                          "window.")
GUIDE_GOOD = tr_noop("{count} stems selected (2 to 8 works best)")
GUIDE_MANY = tr_noop("{count} stems selected (2 to 8 works best, more takes longer)")
GUIDE_GOOD_WITH = tr_noop("{count} selected, {total} with the songs already in AutoMashup (2 to 8 works best)")
GUIDE_MANY_WITH = tr_noop("{count} selected, {total} with the songs already in AutoMashup (2 to 8 works best, "
                          "more takes longer)")

# UVR's stem names, in the order the quick buttons show them, and the kind of track each one is
STEM_ORDER = ("Vocals", "Instrumental", "Drums", "Bass", "Other")
_KIND_OF = {"vocals": "Vocals", "instrumental": "Instrumental", "drums": "Drums", "bass": "Bass", "other": "Other"}
# the parts of a drum kit a drum splitter (DrumSep) makes are drums to AutoMashup
# (the file name alone does not say so)
_KIND_OF.update({name: "Drums" for name in ("kick", "snare", "hi-hat", "hihat", "hi hat", "hh", "toms", "tom",
                                           "cymbals", "ride", "crash", "overheads", "percussion")})


def kind_of_stem(stem: str) -> str:
    """The AutoMashup kind of track for one of UVR's stem names. ``Auto`` when the name does not
    say (Restored, Aligned, No Reverb ...): the row then reads the file name."""
    name = " ".join(str(stem or "").lower().replace("_", " ").split())
    if name in _KIND_OF:
        return _KIND_OF[name]
    from uvr6.automashup.utils.stems import detect_stem_from_filename

    if name.startswith("no "):
        # the song without one part: without the vocals it is the instrumental, without an
        # instrument it is still the song with its singer, so the whole mix is the closest kind
        rest = am.STEM_KIND.get(detect_stem_from_filename(f"x_({name[3:]}).wav"), "")
        if rest == "Vocals":
            return "Instrumental"
        return "Full Mix" if rest in ("Drums", "Bass", "Other") else am.KIND_AUTO
    found = am.STEM_KIND.get(detect_stem_from_filename(f"x_({name}).wav"), "")
    return found if found in am.KINDS else am.KIND_AUTO


def level_of_gain(gain: float) -> float:
    """A volume of the Finished Results player (1.0 is 100%) as a remix track's Level in whole
    dB, kept within the Level slider's range."""
    try:
        gain = float(gain)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(gain):
        return 0.0
    if gain <= 0.0:
        return float(am.LEVEL_MIN_DB)
    db = float(round(20.0 * math.log10(gain)))
    return float(min(max(db, am.LEVEL_MIN_DB), am.LEVEL_MAX_DB)) + 0.0


def _same_file(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


@dataclass
class StemMix:
    """How a stem stands in the Finished Results player."""
    gain: float = 1.0
    silent: bool = False        # muted, or another stem of its song is soloed


@dataclass
class StemChoice:
    """One saved stem of the run."""
    path: str
    stem: str
    source_path: str = ""
    group: str = ""
    kind: str = am.KIND_AUTO
    level_db: float = 0.0
    silent: bool = False        # silent in the player: it starts unticked
    present: bool = False       # already a song of the AutoMashup window: it cannot be added twice
    primary: bool = True        # part of the song's output on screen (the quick buttons tick these)
    ticked: bool = False

    @property
    def label(self) -> str:
        return f"{self.stem} ({self.group})" if self.group else self.stem


@dataclass
class SongChoice:
    """One song of the run and its stems."""
    source_path: str
    name: str
    stems: list[StemChoice] = field(default_factory=list)
    current: bool = False       # the song Finished Results is showing

    def open_stems(self) -> list[StemChoice]:
        """The stems that can still be ticked."""
        return [s for s in self.stems if not s.present]

    def ticked(self) -> list[StemChoice]:
        return [s for s in self.stems if s.ticked and not s.present]


class StemPicker:
    """The songs of a run and what is ticked."""

    def __init__(self, songs: list[SongChoice] | None = None, existing: int = 0):
        self.songs: list[SongChoice] = list(songs or [])
        self.existing = max(0, int(existing))   # the songs the AutoMashup window already has

    # ------------------------------------------------------------------ from a run
    @classmethod
    def from_results(cls, bundle, current_source: str = "", current_group: str = "", mixes: dict | None = None,
                     present=(), existing: int | None = None) -> "StemPicker":
        """The picker of a finished run. ``bundle`` is its ResultBundle, ``current_source`` and
        ``current_group`` the song and the output Finished Results is showing (its stems start
        ticked), ``mixes`` the player's mix by file (``{path: StemMix}``), ``present`` the files
        the AutoMashup window already has."""
        mixes = {_same_file(p): m for p, m in (mixes or {}).items()}
        there = {_same_file(p) for p in present}
        songs: list[SongChoice] = []
        sources = bundle.sources() if bundle is not None else []
        for source in sources:
            groups = bundle.groups(source)
            shown = current_group if current_group in groups else (groups[0] if groups else "")
            song = SongChoice(source_path=source, name=os.path.basename(source) or source,
                              current=bool(current_source) and source == current_source)
            seen: set[str] = set()
            for output in bundle.for_source(source):
                key = _same_file(output.path)
                if key in seen or midi_preview.is_copy(output.path) or not os.path.isfile(output.path):
                    continue
                seen.add(key)
                mix = mixes.get(key) or StemMix()
                song.stems.append(StemChoice(
                    path=output.path, stem=str(output.stem), source_path=source, group=str(output.group or ""),
                    kind=kind_of_stem(output.stem), level_db=level_of_gain(mix.gain), silent=bool(mix.silent),
                    present=key in there, primary=(output.group or "") == shown))
            if song.stems:
                songs.append(song)
        if len(songs) == 1 and not current_source:
            songs[0].current = True
        picker = cls(songs, len(there) if existing is None else existing)
        for song in songs:
            if song.current:
                for stem in song.stems:
                    stem.ticked = stem.primary and not stem.silent and not stem.present
        return picker

    # ------------------------------------------------------------------ reading
    def is_empty(self) -> bool:
        return not self.songs

    def stems(self) -> list[StemChoice]:
        return [stem for song in self.songs for stem in song.stems]

    def chosen(self) -> list[StemChoice]:
        """What is ticked, in the order of the run."""
        return [stem for song in self.songs for stem in song.ticked()]

    def count(self) -> int:
        return len(self.chosen())

    def songs_chosen(self) -> int:
        """How many songs of the run have a stem ticked."""
        return sum(1 for song in self.songs if song.ticked())

    def total(self) -> int:
        """What the remix would have: the ticked stems and the songs AutoMashup already has."""
        return self.count() + self.existing

    def visible(self, search: str = "") -> list[SongChoice]:
        """The songs whose name has every word of ``search`` in it (all of them when it is empty)."""
        words = str(search or "").lower().split()
        if not words:
            return list(self.songs)
        return [song for song in self.songs if all(word in song.name.lower() for word in words)]

    def stem_names(self) -> list[str]:
        """The stem names of the run for the quick buttons: UVR's usual ones first, in their usual
        order, then the others as they come."""
        names: list[str] = []
        for stem in self.stems():
            if stem.primary and stem.stem not in names:
                names.append(stem.stem)
        usual = [name for name in STEM_ORDER if name in names]
        return usual + [name for name in names if name not in usual]

    def _named(self, stem_name: str, songs=None) -> list[StemChoice]:
        songs = self.songs if songs is None else songs
        return [s for song in songs for s in song.stems if s.primary and not s.present and s.stem == stem_name]

    def all_ticked(self, stem_name: str, songs=None) -> bool:
        """Whether that stem is ticked in every one of ``songs`` that has it (and at least one has)."""
        found = self._named(stem_name, songs)
        return bool(found) and all(s.ticked for s in found)

    def can_open_empty(self) -> bool:
        """Whether sending nothing new still makes sense: AutoMashup already has songs to open."""
        return self.count() == 0 and self.existing > 0

    def guide(self, adding: bool = False) -> tuple[str, dict]:
        """The line under the list: (text to translate, its numbers). Never a limit. ``adding``:
        the dialog was opened from the AutoMashup window itself (Add from Results), where there is
        nothing to open."""
        count, total = self.count(), self.total()
        values = {"count": count, "total": total}
        if count == 0:
            return (GUIDE_NONE_WITH if self.can_open_empty() and not adding else GUIDE_NONE), values
        if self.existing:
            return (GUIDE_MANY_WITH if total > GOOD_MAX else GUIDE_GOOD_WITH), values
        if len(self.songs) == 1:
            return GUIDE_ONLY_SONG, values      # the run has one song: the second one is added in AutoMashup
        if count == 1:
            return GUIDE_ONE, values
        if self.songs_chosen() == 1:
            return GUIDE_ONE_SONG, values
        return (GUIDE_MANY if count > GOOD_MAX else GUIDE_GOOD), values

    # ------------------------------------------------------------------ ticking
    def set_ticked(self, stem: StemChoice, on: bool) -> bool:
        on = bool(on) and not stem.present
        changed = stem.ticked != on
        stem.ticked = on
        return changed

    def tick_all(self, stem_name: str, on: bool = True, songs=None) -> int:
        """Tick (or untick) that stem in every one of ``songs`` (every song when None). Returns how
        many changed."""
        return sum(1 for stem in self._named(stem_name, songs) if self.set_ticked(stem, on))

    def tick_song(self, song: SongChoice, on: bool = True) -> int:
        """Tick the stems of a song the player lets you hear (all of them when every one is
        silent), or untick the whole song."""
        if not on:
            return sum(1 for stem in song.stems if self.set_ticked(stem, False))
        wanted = [s for s in song.open_stems() if s.primary]
        heard = [s for s in wanted if not s.silent]
        return sum(1 for stem in (heard or wanted) if self.set_ticked(stem, True))

    def clear(self) -> int:
        return sum(1 for stem in self.stems() if self.set_ticked(stem, False))


def is_remix(bundle) -> bool:
    """Whether everything in ``bundle`` is a remix AutoMashup itself wrote (Finished Results shows
    one after Save Remix): that is not something to remix with."""
    outputs = getattr(bundle, "outputs", None) or []
    return bool(outputs) and all(str(o.stem).startswith(REMIX_STEM) for o in outputs)


def is_listening_only(bundle) -> bool:
    """Whether everything in ``bundle`` is the listening copy of a MIDI file: nothing to remix with."""
    outputs = getattr(bundle, "outputs", None) or []
    return bool(outputs) and all(midi_preview.is_copy(o.path) for o in outputs)


def stems_bundle(result):
    """The outputs of a finished run as the stems Add from Results can offer, or None when the run
    wrote nothing, or wrote a remix AutoMashup itself made (that is not something to remix with).
    A MIDI file (the Audio to MIDI tool) is a score and not a stem, so it is never offered."""
    from uvr6.inference.outputs import ResultBundle

    outputs = getattr(result, "outputs", None)
    files = [path for path in (getattr(result, "written_files", None) or [])
             if not str(path).lower().endswith((".mid", ".midi"))]
    bundle = outputs if outputs is not None and outputs.outputs else ResultBundle.from_files(files)
    if not bundle.outputs or all(str(o.stem).startswith(REMIX_STEM) for o in bundle.outputs):
        return None
    return bundle


# ------------------------------------------------------------------ into the AutoMashup window
def tracks_of(stems, has_songs: bool) -> list[am.MashupTrack]:
    """The chosen stems as AutoMashup songs. With no song in the window yet, one of them has to be
    the main track: the first instrumental, because that is what parts of other songs are usually
    laid over, or the first stem when there is none. The others are remix tracks at their player
    volume. The Main button in the window changes it at any time."""
    stems = list(stems)
    main = None
    if not has_songs and stems:
        main = next((s for s in stems if s.kind == "Instrumental"), stems[0])
    tracks = []
    for stem in stems:
        is_main = stem is main
        kind = stem.kind if stem.kind in am.KINDS else am.KIND_AUTO
        level = 0.0 if is_main else float(min(max(stem.level_db, am.LEVEL_MIN_DB), am.LEVEL_MAX_DB))
        tracks.append(am.MashupTrack(path=stem.path, main=is_main, kind=kind, level_db=level))
    return tracks


# ------------------------------------------------------------------ a stem dragged out of Finished Results
def encode(stems) -> bytes:
    """Stems as the data of a drag (the file, UVR's name for it, its kind and its level)."""
    return json.dumps([{"path": s.path, "stem": s.stem, "kind": s.kind, "level_db": s.level_db,
                        "source": s.source_path} for s in stems]).encode("utf-8")


def decode(data) -> list[StemChoice]:
    """The stems of a drag. Anything that is not what ``encode`` writes gives an empty list."""
    try:
        items = json.loads(bytes(data).decode("utf-8"))
    except (TypeError, ValueError, UnicodeDecodeError):
        return []
    if not isinstance(items, list):
        return []
    stems: list[StemChoice] = []
    for item in items[:MAX_DRAGGED]:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"]:
            continue
        kind = item.get("kind")
        try:
            level = float(item.get("level_db", 0.0))
        except (TypeError, ValueError):
            level = 0.0
        if not math.isfinite(level):
            level = 0.0
        source = item.get("source")
        stems.append(StemChoice(path=item["path"], stem=str(item.get("stem", "")),
                                source_path=source if isinstance(source, str) else "",
                                kind=kind if kind in am.KINDS else am.KIND_AUTO,
                                level_db=float(min(max(level, am.LEVEL_MIN_DB), am.LEVEL_MAX_DB)), ticked=True))
    return stems


__all__ = ["GOOD_MIN", "GOOD_MAX", "MIME", "STEM_ORDER", "StemMix", "StemChoice", "SongChoice", "StemPicker",
           "is_remix", "kind_of_stem", "level_of_gain", "tracks_of", "encode", "decode"]
