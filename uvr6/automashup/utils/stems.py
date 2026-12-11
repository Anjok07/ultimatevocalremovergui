"""Stem-type detection from filenames (Mashup mode helper).

Deliberately conservative: only clear, token-level matches assign a stem;
anything ambiguous stays "unassigned", which means the app behaves exactly
as it does without stem awareness.  Users can always correct the type in
the track list.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

from ..models.core import (STEM_BASS, STEM_DRUMS, STEM_INSTRUMENTAL,
                           STEM_MIXTURE, STEM_OTHER, STEM_TYPES,
                           STEM_UNASSIGNED, STEM_VOCALS)

# Priority-ordered: if a filename matches several categories, the first wins
# (e.g. "song_vocals_only_instrumental_removed" -> vocals).
_TOKEN_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    (STEM_VOCALS, ("vocals", "vocal", "vox", "acapella", "acappella",
                   "voice", "voices", "topline")),
    (STEM_INSTRUMENTAL, ("instrumental", "instrumentals", "instr", "inst",
                         "karaoke", "backing", "beat")),
    (STEM_DRUMS, ("drums", "drum", "percussion", "perc", "breakbeat",
                  "drumloop", "kicks", "hats")),
    (STEM_BASS, ("bass", "sub", "808")),
    (STEM_OTHER, ("synth", "synths", "guitar", "guitars", "keys", "piano",
                  "strings", "pads", "brass", "horns", "lead", "melody",
                  "fx", "sfx", "other")),
    (STEM_MIXTURE, ("mixture", "fullmix", "mixdown", "fulltrack")),
]

# Multi-word phrases checked against the normalized name ("full mix" etc.)
_PHRASE_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    (STEM_MIXTURE, ("full mix", "full song", "original mix")),
    (STEM_INSTRUMENTAL, ("no vocals",)),
]


def detect_stem_from_filename(path: str) -> str:
    """Return a stem type for a file path, or ``unassigned`` if unclear."""
    name = os.path.splitext(os.path.basename(path))[0].lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", name).strip()

    # Phrases first (they can contain negations like "no vocals"); a matched
    # phrase is removed from the name so its words don't also fire as tokens.
    phrase_hit = None
    for stem, phrases in _PHRASE_RULES:
        for p in phrases:
            if p in normalized:
                phrase_hit = stem
                normalized = normalized.replace(p, " ")
    tokens = set(normalized.split())

    for stem, words in _TOKEN_RULES:
        if tokens & set(words):
            return stem
    return phrase_hit or STEM_UNASSIGNED


def stem_display_name(stem: str) -> str:
    return {STEM_UNASSIGNED: ", "}.get(stem, stem.capitalize())


def is_assigned(stem: str) -> bool:
    return stem in STEM_TYPES and stem != STEM_UNASSIGNED
