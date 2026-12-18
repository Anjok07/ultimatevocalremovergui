"""The names UVR gives DeFormer's stems.

The checkpoint lists its sources in the order of the network's output. Each name is matched without
case, spaces, hyphens or underscores against the table below and shown under UVR's name. UVR's own
stem names are used where UVR has one (Drums, Bass, Vocals, Piano, Strings), so the Instrumental
complement, the vocal splitter chain and the ensembles treat them as they treat any model's stems.
A name the table does not know is named the way UVR names any yaml model's stems: a lowercase name
with underscores as spaces in title case ("my_odd_stem" is "My Odd Stem"), any other as it is written,
and "other" beside "vocals" in a two stem model is the Instrumental.
"""
from __future__ import annotations

from uvr6 import constants as c

ACOUSTIC_GUITAR = "Acoustic Guitar"
ELECTRIC_GUITAR = "Electric Guitar"
WIND = "Wind"
PITCHED_PERCUSSION = "Pitched Percussion"
KEYS = "Keys"
SITAR = "Sitar"
SFX = "SFX"

# the twelve stems of the published models, in the order UVR lists them
DISPLAY_NAMES = (c.DRUM_STEM, c.BASS_STEM, c.VOCAL_STEM, c.PIANO_STEM, ACOUSTIC_GUITAR, ELECTRIC_GUITAR, WIND,
                 PITCHED_PERCUSSION, KEYS, SITAR, SFX, c.STRINGS_STEM)

_SYNONYMS = {
    "drums": c.DRUM_STEM, "drum": c.DRUM_STEM,
    "bass": c.BASS_STEM,
    "vocals": c.VOCAL_STEM, "vocal": c.VOCAL_STEM, "voice": c.VOCAL_STEM, "vox": c.VOCAL_STEM,
    "piano": c.PIANO_STEM,
    "acousticguitar": ACOUSTIC_GUITAR, "guitaracoustic": ACOUSTIC_GUITAR, "acguitar": ACOUSTIC_GUITAR,
    "electricguitar": ELECTRIC_GUITAR, "guitarelectric": ELECTRIC_GUITAR, "eguitar": ELECTRIC_GUITAR,
    "wind": WIND, "winds": WIND,
    "pitchedpercussion": PITCHED_PERCUSSION, "percussionpitched": PITCHED_PERCUSSION, "pitchedperc": PITCHED_PERCUSSION,
    "keys": KEYS, "keyboards": KEYS, "keyboard": KEYS, "otherkeys": KEYS,
    "sitar": SITAR,
    "sfx": SFX, "fx": SFX, "soundeffects": SFX,
    "strings": c.STRINGS_STEM, "bowedstrings": c.STRINGS_STEM,
}


def _key(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def display_name(source: str, sources=()) -> str:
    """UVR's name for one of the checkpoint's sources (``sources``: all of them, for the "other"
    rule of two stem vocal models)."""
    known = _SYNONYMS.get(_key(source))
    if known:
        return known
    from uvr6.inference.variants import canonical_stem

    return canonical_stem(str(source), tuple(str(s) for s in sources))


def display_names(sources) -> list[str]:
    """UVR's names for the checkpoint's sources, in the network's output order. Two sources that
    would read the same keep their own names, so no stem ever replaces another."""
    names = [display_name(s, sources) for s in sources]
    if len({n.lower() for n in names}) != len(names):
        names = [str(s) for s in sources]
    return names
