"""A small Standard MIDI File writer for transcribed notes (UVR's own, no dependency).

``write_midi`` turns notes into the bytes of a format 1 file: track 0 holds the tempo (and the
time signature when one is given), then one track per instrument with its name, its program
change and its notes. Drums are on channel 10 (index 9). The other instruments take the fifteen
remaining channels in the order they first appear, and when there are more instruments than
channels the channels are used again in turn (each instrument still has its own track and name,
which is what a DAW splits by).

The model gives no velocity, so every note on carries the fixed velocity the MuScriptor package
writes (100), at the same resolution (480 ticks per beat). Times are seconds turned into ticks at
one constant tempo.

``read_midi`` reads such a file back. The tests use it to check what was written.
"""
from __future__ import annotations

import struct

TICKS_PER_BEAT = 480
VELOCITY = 100
DEFAULT_BPM = 120.0
DRUM_CHANNEL = 9
MELODIC_CHANNELS = tuple(range(0, 9)) + tuple(range(10, 16))
DRUM_PROGRAM = 128
# How long a drum hit is written, in beats (a hit has no length of its own): the package's value.
DRUM_HIT_BEATS = 1 / 32


def variable_length(value: int) -> bytes:
    """A number as a MIDI variable length quantity (seven bits per byte, most significant first)."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + variable_length(len(data)) + data


def _tempo_event(bpm: float) -> bytes:
    micros = int(round(60_000_000 / bpm))
    micros = min(max(micros, 1), 0xFFFFFF)
    return _meta(0x51, micros.to_bytes(3, "big"))


def _time_signature_event(time_signature) -> bytes:
    numerator, denominator = (int(n) for n in time_signature)
    power = max(0, denominator.bit_length() - 1)
    if numerator < 1 or numerator > 255 or denominator < 1 or (1 << power) != denominator:
        raise ValueError("The time signature needs a count from 1 to 255 over a power of two.")
    return _meta(0x58, bytes([numerator, power, 24, 8]))


def _track(events: list) -> bytes:
    """A track chunk from (tick, order, bytes) events: sorted, written as deltas, closed."""
    body = bytearray()
    last = 0
    for tick, _, data in sorted(events, key=lambda e: (e[0], e[1])):
        body += variable_length(tick - last) + data
        last = tick
    body += variable_length(0) + _meta(0x2F, b"")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def _is_drum(note) -> bool:
    return bool(getattr(note, "is_drum", False)) or int(getattr(note, "program", 0)) == DRUM_PROGRAM


def _instrument_name(note) -> str:
    name = str(getattr(note, "instrument", "") or "").replace("_", " ").strip()
    if name:
        return name
    return "drums" if _is_drum(note) else f"program {int(note.program)}"


def _as_groups(notes, groups) -> list:
    if groups is None:
        return [("", list(notes or []))]
    if isinstance(groups, dict):
        groups = groups.items()
    return [(str(label or ""), list(group)) for label, group in groups]


def write_midi(notes=None, *, groups=None, bpm: float = DEFAULT_BPM, time_signature=None,
               ticks_per_beat: int = TICKS_PER_BEAT, velocity: int = VELOCITY) -> bytes:
    """The bytes of a format 1 MIDI file.

    ``notes``: objects with ``program`` (0 to 127, or 128 for drums), ``is_drum``, ``pitch``,
    ``onset`` and ``offset`` in seconds, and optionally ``instrument`` (the track name, underscores
    shown as spaces. Without one the track is named "drums" or "program <n>").

    ``groups``, given in place of ``notes``: a list of ``(label, notes)`` pairs (or a dict), for
    example one pair per stem. Every pair gets its own tracks, named "label: instrument", or by
    the instrument alone when the label is empty.

    ``time_signature``: a ``(count, unit)`` pair such as ``(4, 4)``, or None to write none.
    """
    try:
        bpm = float(bpm)
    except (TypeError, ValueError):
        bpm = DEFAULT_BPM
    if not (bpm == bpm) or bpm <= 0 or bpm == float("inf"):
        bpm = DEFAULT_BPM
    ticks_per_beat = min(max(int(ticks_per_beat), 1), 0x7FFF)
    velocity = min(max(int(velocity), 1), 127)
    ticks_per_second = ticks_per_beat * bpm / 60.0
    drum_ticks = max(1, int(round(ticks_per_beat * DRUM_HIT_BEATS)))

    def to_tick(seconds: float) -> int:
        return max(0, int(round(float(seconds) * ticks_per_second)))

    tempo = _tempo_event(bpm)
    conductor = []
    if time_signature is not None:
        conductor.append((0, 0, _time_signature_event(time_signature)))
    conductor.append((0, 1, tempo))

    # One track per (group, instrument), in the order of first appearance.
    tracks: dict = {}
    channels: dict = {}
    for label, group in _as_groups(notes, groups):
        for note in group:
            drum = _is_drum(note)
            program = DRUM_PROGRAM if drum else min(max(int(note.program), 0), 127)
            name = _instrument_name(note)
            key = (label, program, name)
            if key not in tracks:
                if drum:
                    channel = DRUM_CHANNEL
                else:
                    # The same program shares one channel across groups, a new program takes
                    # the next channel, in turn once all fifteen are taken.
                    if program not in channels:
                        channels[program] = MELODIC_CHANNELS[len(channels) % len(MELODIC_CHANNELS)]
                    channel = channels[program]
                title = f"{label}: {name}" if label else name
                tracks[key] = {"channel": channel, "program": 0 if drum else program, "name": title, "events": []}
            track = tracks[key]
            channel = track["channel"]
            pitch = min(max(int(note.pitch), 0), 127)
            start = to_tick(note.onset)
            end = start + drum_ticks if drum else max(start + 1, to_tick(note.offset))
            # At one tick a note off comes before a note on, so a note played again is not cut.
            track["events"].append((end, 2, bytes([0x80 | channel, pitch, 0])))
            track["events"].append((start, 3, bytes([0x90 | channel, pitch, velocity])))

    chunks = [_track(conductor)]
    for track in tracks.values():
        head = [
            (0, 0, _meta(0x03, track["name"].encode("utf-8", errors="replace"))),
            (0, 0, bytes([0xC0 | track["channel"], track["program"]])),
            # Some score editors ignore a tempo in a track without notes, so it is repeated
            # here, as the package does. Harmless for hosts that read track 0.
            (0, 1, tempo),
        ]
        chunks.append(_track(head + track["events"]))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ticks_per_beat)
    return header + b"".join(chunks)


# --- reading a file back (for the tests) ------------------------------------------------------------

def _read_variable_length(data: bytes, pos: int) -> tuple:
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def read_midi(data: bytes) -> dict:
    """What a Standard MIDI File holds, as plain data::

        {"format": 1, "ticks_per_beat": 480, "tempo": 500000, "bpm": 120.0,
         "time_signature": (4, 4) or None,
         "tracks": [{"name": str, "program": int or None, "channel": int or None,
                     "tempos": [(tick, microseconds per beat)],
                     "notes": [{"pitch", "velocity", "channel", "start_tick", "end_tick",
                                "start", "end"}],
                     "ended": bool}]}

    ``start`` and ``end`` are seconds at the file's first tempo. Raises ValueError for bytes that
    are not a MIDI file.
    """
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Not a MIDI file.")
    length, fmt, count, division = struct.unpack(">IHHH", data[4:14])
    pos = 8 + length
    result = {"format": fmt, "ticks_per_beat": division, "tempo": None, "bpm": None, "time_signature": None, "tracks": []}
    for _ in range(count):
        if data[pos:pos + 4] != b"MTrk":
            raise ValueError("A track of the MIDI file is missing.")
        size = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 8
        end = pos + size
        if end > len(data):
            raise ValueError("The MIDI file ends inside a track.")
        track = {"name": "", "program": None, "channel": None, "tempos": [], "notes": [], "ended": False}
        tick = 0
        status = 0
        sounding: dict = {}
        while pos < end:
            delta, pos = _read_variable_length(data, pos)
            tick += delta
            byte = data[pos]
            if byte == 0xFF:
                kind = data[pos + 1]
                size_meta, pos = _read_variable_length(data, pos + 2)
                payload = data[pos:pos + size_meta]
                pos += size_meta
                if kind == 0x03:
                    track["name"] = payload.decode("utf-8", errors="replace")
                elif kind == 0x51:
                    micros = int.from_bytes(payload, "big")
                    track["tempos"].append((tick, micros))
                    if result["tempo"] is None:
                        result["tempo"] = micros
                        result["bpm"] = 60_000_000 / micros
                elif kind == 0x58 and result["time_signature"] is None:
                    result["time_signature"] = (payload[0], 1 << payload[1])
                elif kind == 0x2F:
                    track["ended"] = True
                continue
            if byte in (0xF0, 0xF7):
                size_sysex, pos = _read_variable_length(data, pos + 1)
                pos += size_sysex
                continue
            if byte & 0x80:
                status = byte
                pos += 1
            kind, channel = status & 0xF0, status & 0x0F
            if kind in (0xC0, 0xD0):
                value = data[pos]
                pos += 1
                if kind == 0xC0:
                    track["program"] = value
                    track["channel"] = channel
                continue
            first, second = data[pos], data[pos + 1]
            pos += 2
            if kind == 0x90 and second > 0:
                sounding.setdefault((channel, first), []).append((tick, second))
            elif kind == 0x80 or kind == 0x90:
                open_notes = sounding.get((channel, first))
                if open_notes:
                    start_tick, velocity = open_notes.pop(0)
                    track["notes"].append({"pitch": first, "velocity": velocity, "channel": channel,
                                           "start_tick": start_tick, "end_tick": tick})
        pos = end
        result["tracks"].append(track)
    tempo = result["tempo"] or 500000
    seconds_per_tick = tempo / 1_000_000 / max(1, division)
    for track in result["tracks"]:
        track["notes"].sort(key=lambda n: (n["start_tick"], n["pitch"]))
        for note in track["notes"]:
            note["start"] = note["start_tick"] * seconds_per_tick
            note["end"] = note["end_tick"] * seconds_per_tick
    return result
