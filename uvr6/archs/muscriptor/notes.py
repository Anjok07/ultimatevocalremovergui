"""Note types, the event vocabulary and the note clean up (MuScriptor, MIT License, see LICENSE in
this folder). Adapted by MuScriptor from YourMT3+ (https://github.com/mimbres/YourMT3).
"""
from __future__ import annotations

from dataclasses import dataclass

DRUM_PROGRAM = 128
MINIMUM_NOTE_DURATION_SEC = 0.01


@dataclass
class Note:
    is_drum: bool
    program: int  # MIDI program number (0 to 127), 128 for drums
    onset: float  # onset time in seconds
    offset: float  # offset time in seconds
    pitch: int  # MIDI note number (0 to 127)
    # UVR's addition: the MuScriptor instrument group the note was decoded into ("electric_bass",
    # "drums", or "program_<n>" for a program outside the named groups). The clean up ignores it.
    instrument: str = ""


@dataclass
class EventRange:
    type: str
    min_value: int
    max_value: int  # inclusive


@dataclass
class Event:
    type: str
    value: int


def sort_notes(notes: list):
    if len(notes) > 0:
        notes.sort(key=lambda n: (n.onset, n.is_drum, n.program, n.pitch, n.offset))


def validate_notes(notes: list, minimum_offset: float | None = MINIMUM_NOTE_DURATION_SEC, fix: bool = True) -> list:
    if len(notes) > 0:
        for note in list(notes):
            if note.onset is None and fix:
                notes.remove(note)
            elif note.offset is None and fix:
                note.offset = note.onset + minimum_offset
            elif note.onset > note.offset:
                if fix:
                    note.offset = max(note.offset, note.onset + minimum_offset)
            elif note.is_drum is False and note.offset - note.onset < 0.01 and fix:
                note.offset = note.onset + minimum_offset
    return notes


def trim_overlapping_notes(notes: list, sort: bool = True) -> list:
    if len(notes) <= 1:
        return notes
    trimmed_notes = []
    channels = set((note.program, note.pitch, note.is_drum) for note in notes)
    for program, pitch, is_drum in channels:
        channel_notes = [
            n
            for n in notes
            if n.pitch == pitch and n.program == program and n.is_drum == is_drum
        ]
        sorted_notes = sorted(channel_notes, key=lambda n: n.onset)
        for i in range(1, len(sorted_notes)):
            if sorted_notes[i - 1].offset > sorted_notes[i].onset:
                sorted_notes[i - 1].offset = sorted_notes[i].onset
        valid_notes = [n for n in sorted_notes if n.onset < n.offset]
        trimmed_notes.extend(valid_notes)
    if sort:
        sort_notes(trimmed_notes)
    return trimmed_notes


# Special tokens occupy the first indices of the vocabulary, in this order.
SPECIAL_TOKENS = ("PAD", "EOS", "UNK")


def build_event_vocab(max_shift_steps: int) -> list:
    """Return the token index to :class:`Event` decode table.

    Index ``i`` maps to the event the model emits at token ``i``. The layout is fixed: special
    tokens, then ``shift``, then the note event ranges.
    """
    ranges = (
        [EventRange(token, 0, 0) for token in SPECIAL_TOKENS]
        + [EventRange("shift", 0, max_shift_steps - 1)]
        + [
            EventRange("pitch", 0, 127),
            EventRange("velocity", 0, 1),
            EventRange("tie", 0, 0),
            EventRange("program", 0, 129),
            EventRange("drum", 0, 127),
        ]
    )
    vocab: list = []
    for er in ranges:
        for value in range(er.min_value, er.max_value + 1):
            vocab.append(Event(type=er.type, value=value))
    return vocab
