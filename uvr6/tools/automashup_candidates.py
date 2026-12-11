"""AutoMashup's suggestions: which of the songs and stems in the window go well together.

From a pile of songs or stems AutoMashup says which ones work together, as an
option, and fast. Nothing is rendered here and no audio is read: the songs
were analysed once (the analysis is kept on disk, see automashup_tool), and the pairings are ranked
from the analyses alone, which takes milliseconds. Only the remix the user
then asks for is made.

A fit is a number from 0 to 1 made of three things a musician would name: how close the tempos are
(half and double time count as a match), how well the keys go together (within the two semitones
Match Key may move a song), and whether the parts complete each other (a vocal over an instrumental
is the classic). No Qt.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

from uvr6.tools import automashup_tool as am
from uvr6.ui.i18n import tr, tr_noop

FIT_GOOD = 0.72         # "fits well"
FIT_FAIR = 0.5          # below this a song is only suggested when nothing better is there
GROUP_MOST = 3          # the songs added to a main track in one suggestion
SUGGESTIONS_MOST = 3
PITCH_REACH = 2.0       # the semitones Match Key may move a song (its default range)

TEMPO_SAME = tr_noop("the same tempo")
TEMPO_CLOSE = tr_noop("close in tempo")
TEMPO_HALF = tr_noop("close in tempo at half or double time")
TEMPO_FAR = tr_noop("far in tempo")
KEY_SAME = tr_noop("the same key")
KEY_FITS = tr_noop("a key that fits")
KEY_SHIFT = tr_noop("a key that fits after a small shift")
KEY_FAR = tr_noop("a different key")
PAIR_TEXT = tr_noop("{name}: {tempo}, {key}")
PAIR_DRUMS_TEXT = tr_noop("{name}: {tempo}")
GROUP_TEXT = tr_noop("{main} with {others}")
WORD_WELL = tr_noop("fits well")
WORD_FAIR = tr_noop("fits fairly")
WORD_LOOSE = tr_noop("a loose fit")
NEEDS_THREE_TEXT = tr_noop("Suggestions need three or more songs to choose from. Add more songs or stems.")
ONE_SONG_TEXT = tr_noop("These are all parts of one song, so there is nothing to suggest. Add songs or stems of "
                        "other songs.")
NOT_READY_TEXT = tr_noop("AutoMashup could not analyze enough of these songs to suggest anything.")

_PARTS = ("vocals", "drums", "bass", "other")
_NUMBERED = re.compile(r"^\d+_")


def song_key(path: str) -> str:
    """The song a file belongs to, by its name: UVR's stems of one song share it ("1_song_(Vocals)"
    and "1_song_(Drums)" are both "song"). A file UVR did not name is its own song."""
    name = os.path.splitext(os.path.basename(str(path)))[0]
    tag = am._UVR_TAG.search(name)
    if tag is None:
        return os.path.normcase(os.path.abspath(str(path)))
    return os.path.normcase(os.path.join(os.path.dirname(os.path.abspath(str(path))),
                                         _NUMBERED.sub("", name[:tag.start()])))


@dataclass
class Pairing:
    """One song against a main track."""
    track: object               # the MashupTrack
    fit: float                  # 0 to 1
    tempo_pct: float            # the tempo change it needs, after half or double time
    folded: bool                # half or double time is the closer match
    semitones: int              # the shift Match Key would use
    key_fit: float              # 0 to 1 after that shift
    drums: bool = False         # a drum part: its key does not matter

    def tempo_words(self) -> str:
        if self.tempo_pct <= 1.0 and not self.folded:
            return tr(TEMPO_SAME)
        if self.tempo_pct <= am.AUTO_MAX_STRETCH:
            return tr(TEMPO_HALF) if self.folded else tr(TEMPO_CLOSE)
        return tr(TEMPO_FAR)

    def key_words(self) -> str:
        if self.key_fit >= 0.84:
            if self.semitones:
                return tr(KEY_SHIFT)
            return tr(KEY_SAME) if self.key_fit >= 0.999 else tr(KEY_FITS)
        return tr(KEY_FAR)

    def text(self) -> str:
        name = am.short_name(self.track.path)
        if self.drums:
            return tr(PAIR_DRUMS_TEXT).format(name=name, tempo=self.tempo_words())
        return tr(PAIR_TEXT).format(name=name, tempo=self.tempo_words(), key=self.key_words())


@dataclass
class Suggestion:
    main: object                            # the MashupTrack that is the main track
    others: list = field(default_factory=list)      # Pairings, the best first
    fit: float = 0.0

    def tracks(self) -> list:
        return [self.main] + [p.track for p in self.others]

    def word(self) -> str:
        return tr(WORD_WELL if self.fit >= FIT_GOOD else WORD_FAIR if self.fit >= FIT_FAIR else WORD_LOOSE)

    def title(self) -> str:
        """"A with vocals from B, drums from C"."""
        others = am.parts_text([(am.stem_of(p.track), p.track.path) for p in self.others], most=GROUP_MOST)
        return tr(GROUP_TEXT).format(main=am.short_name(self.main.path), others=others)

    def reasons(self) -> str:
        return ". ".join(p.text() for p in self.others) + "."


def _tempo_fit(pct: float) -> float:
    """1 at the same tempo, 0.6 at Max Tempo Change as it comes (8%), 0 from 25% on."""
    if pct <= am.AUTO_MAX_STRETCH:
        return 1.0 - 0.4 * pct / am.AUTO_MAX_STRETCH
    return max(0.0, 0.6 * (1.0 - (pct - am.AUTO_MAX_STRETCH) / (25.0 - am.AUTO_MAX_STRETCH)))


def _role_fit(main_stem: str, other_stem: str) -> float:
    """How well the kinds of track complete each other."""
    if other_stem == main_stem and other_stem in _PARTS:
        return 0.35                 # two vocals, two drum parts: they fight for the same room
    if main_stem == "instrumental" and other_stem == "vocals":
        return 1.0
    if main_stem == "vocals" and other_stem == "instrumental":
        return 1.0
    if other_stem in _PARTS:
        return 0.9 if main_stem not in _PARTS else 0.8
    if main_stem in _PARTS:
        return 0.75                 # a single part as the main track under a whole song
    return 0.7                      # whole song with whole song: it works, parts sound cleaner


def pair(main, main_found, other, other_found) -> Pairing:
    """How ``other`` fits ``main`` as its main track (both analysed AutoMashup Tracks)."""
    from uvr6.automashup.analysis import chroma

    a, b = main_found.analysis, other_found.analysis
    bpm_a, bpm_b = float(a.effective_bpm), float(b.effective_bpm)
    pct, folded = 0.0, False
    if bpm_a > 0 and bpm_b > 0:
        needs = [(abs(math.log2(bpm_a / (bpm_b * m))), m) for m in (1.0, 0.5, 2.0)]
        need, fold = min(needs, key=lambda item: item[0])
        pct, folded = (2.0 ** need - 1.0) * 100.0, fold != 1.0
    stem = am.stem_of(other)
    drums = stem == "drums" or am.stem_of(main) == "drums"
    if drums:
        shift, key_fit, harmonic = 0, 1.0, 1.0
    else:
        shift, key_fit = chroma.best_transposition(a.effective_key, b.effective_key, PITCH_REACH)
        harmonic = float(key_fit)
        trust = float(min(max(min(a.effective_key.confidence, b.effective_key.confidence), 0.0), 1.0))
        if not shift and len(a.chroma_mean) == 12 and len(b.chroma_mean) == 12:
            # a key the detector is unsure of counts for less, and what the songs' notes say for more
            # (the engine's own blend, compat.score_pair)
            alike = float(chroma.chroma_similarity(a.chroma_mean, b.chroma_mean))
            harmonic = trust * harmonic + (1.0 - trust) * min(max(alike, 0.0), 1.0)
    role = _role_fit(am.stem_of(main), stem)
    fit = 0.45 * _tempo_fit(pct) + 0.35 * harmonic + 0.20 * role
    return Pairing(track=other, fit=float(min(max(fit, 0.0), 1.0)), tempo_pct=float(pct), folded=folded,
                   semitones=int(shift), key_fit=float(key_fit), drums=drums)


def suggest(tracks, same_song=None, most: int = SUGGESTIONS_MOST) -> list:
    """The best groups among ``tracks`` (MashupTracks), the best first: a main track and up to three
    songs that fit it. Songs that are not analysed are passed over. Stems of the main track's own
    song are never suggested with it (``same_song(a, b)``, by the file names when not given).
    Muted songs count too: a suggestion is about the whole pile."""
    if same_song is None:
        def same_song(x, y):
            return song_key(x.path) == song_key(y.path)

    found = [(t, am.analysis_for(t)) for t in tracks]
    found = [(t, f) for t, f in found if f is not None and getattr(f, "analysis", None) is not None]
    out: list[Suggestion] = []
    for main, main_found in found:
        pairs = [pair(main, main_found, t, f) for t, f in found if t is not main and not same_song(main, t)]
        if not pairs:
            continue
        pairs.sort(key=lambda p: -p.fit)
        chosen: list[Pairing] = []
        for p in pairs:
            if len(chosen) >= GROUP_MOST:
                break
            if chosen and p.fit < FIT_FAIR:
                break
            # a song beside the best one has to fit well by itself, at a tempo AutoMashup will use,
            # so a group that "fits well" never holds a song that is "far in tempo"
            if chosen and (p.fit < FIT_GOOD or p.tempo_pct > am.AUTO_MAX_STRETCH):
                continue
            # one vocal leads: a second vocal part is not put in the same suggestion
            stem = am.stem_of(p.track)
            if stem in _PARTS and any(am.stem_of(c.track) == stem for c in chosen):
                continue
            chosen.append(p)
        # the best song counts most, and a part as the main track is a weaker start than a song
        weights = (0.6, 0.25, 0.15)[:len(chosen)]
        fit = sum(w * p.fit for w, p in zip(weights, chosen)) / sum(weights)
        if am.stem_of(main) in _PARTS:
            fit -= 0.08
        out.append(Suggestion(main=main, others=chosen, fit=float(max(fit, 0.0))))
    out.sort(key=lambda s: -s.fit)
    picked: list[Suggestion] = []
    seen: list[frozenset] = []
    for s in out:
        members = frozenset(id(t) for t in s.tracks())
        # the same songs with another one as the main track say nothing new, and neither does a
        # group that is a part of one already shown
        if any(members <= other or other <= members for other in seen):
            continue
        seen.append(members)
        picked.append(s)
        if len(picked) >= most:
            break
    return picked


def why_none(tracks, same_song=None) -> str:
    """What to say when ``suggest`` has nothing, in UVR's words."""
    if same_song is None:
        def same_song(x, y):
            return song_key(x.path) == song_key(y.path)

    tracks = list(tracks)
    if len(tracks) < 3:
        return tr(NEEDS_THREE_TEXT)
    if all(same_song(tracks[0], t) for t in tracks[1:]):
        return tr(ONE_SONG_TEXT)
    return tr(NOT_READY_TEXT)
