"""The inputs an Audio Tools result is compared with in the Finished Results player.

Every result of these tools carries the files it came from as references (StemOutput.references). The player
shows each as a row of its own under the result, muted at first, so the result plays alone and the input
is one click away (unmute it, or hold Alt or Ctrl and click S to hear it alone). A reference is never an output:
it is not counted, listed, written or moved, and a De-mudder version save leaves it out.

- Align Inputs: Track A and Track B, beside Aligned (play Track A with Aligned to hear them line up, or Track B
  against Aligned to hear what moved) and beside Inverted.
- Key & Tempo Match: Track A as it was, and Track B, which the result was matched to.
- Matchering and Phase Swapper: the Target Audio as it was, and the Reference Audio.
- Time Stretch, Change Pitch, Apollo, the upscalers, the denoiser and MedleyVox: the Original.

A processing range or Sample Mode ran the tool on a part of the track: the reference plays that same part
(Reference.start and Reference.end, in seconds), so it lines up with the result."""
from __future__ import annotations

from uvr6 import constants as c
from uvr6.inference.outputs import Reference, StemOutput
from uvr6.translate import tr_noop

TRACK_A = tr_noop("Track A")
TRACK_B = tr_noop("Track B")
TARGET = tr_noop("TARGET AUDIO")         # the tool's own button names (strings.FILE_ONE_MATCH_MAIN_LABEL), title cased
REFERENCE = tr_noop("REFERENCE AUDIO")
ORIGINAL = tr_noop("Original")

ONE_FILE_TOOLS = (c.TIME_STRETCH, c.CHANGE_PITCH, c.APOLLO_RESTORE, c.MEDLEYVOX_SEPARATE, c.UNIVERSR_UPSCALE,
                  c.HISTORICAL_DENOISE, c.AUDIOSR_UPSCALE)
LABELS = {c.ALIGN_INPUTS: (TRACK_A, TRACK_B), c.KEY_TEMPO_MATCH: (TRACK_A, TRACK_B),
          c.MATCH_INPUTS: (TARGET, REFERENCE), c.PHASE_REPAIR: (TARGET, REFERENCE)}


def _window(windows: dict, path: str) -> tuple[float | None, float | None]:
    part = windows.get(path) if windows else None
    if not part:
        return None, None
    return float(part[0]), float(part[1])


def references_for(tool: str, source, windows: dict | None = None) -> list[Reference]:
    """The references of a result of ``tool`` made from ``source`` (a path, or the pair of a two file tool).
    ``windows`` maps an input to the (start, end) seconds the tool ran on, when it ran on a part."""
    if tool in LABELS:
        if not isinstance(source, (tuple, list)) or len(source) != 2:
            return []
        out = []
        for label, path in zip(LABELS[tool], source):
            if path:
                start, end = _window(windows or {}, str(path))
                out.append(Reference(label=label, path=str(path), start=start, end=end))
        return out
    if tool in ONE_FILE_TOOLS and isinstance(source, str) and source:
        start, end = _window(windows or {}, source)
        return [Reference(label=ORIGINAL, path=source, start=start, end=end)]
    return []


def attach(tool: str, outputs: list[StemOutput], source, windows: dict | None = None) -> None:
    """Give every output of one file (or pair) its references, unless it has some already."""
    refs = references_for(tool, source, windows)
    if not refs:
        return
    for output in outputs:
        if not output.references:
            output.references = list(refs)


def display_name(label: str) -> str:
    """A reference's name on its row, in the language on screen ("TARGET AUDIO" reads "Target Audio",
    as on the tool's button)."""
    from uvr6.translate import tr

    text = tr(label)
    return text.title() if label.isupper() else text
