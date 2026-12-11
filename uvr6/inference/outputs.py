"""What a job produced, in a form the results player and the console can use.

Every backend and every audio tool records one StemOutput per file it
writes. ``source_path`` is the input the stem came from, ``stem`` is the
UVR stem label as written into the file name (``"Vocals"``,
``"Instrumental"``, ``"Drums"``, ``"Restored"``, ``"Aligned"`` ...), ``path``
is the final file on disk (after FLAC or MP3 conversion). ``group`` lets a
job that produces several result sets for one input (an ensemble keeping
every model's outputs, a vocal splitter) keep them apart in the player.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# {n}_{name}_({Stem}) possibly followed by suffixes and the extension
_STEM_RE = re.compile(r"^(?P<prefix>.*?)_\((?P<stem>[^()]+)\)(?P<suffix>.*)\.(?P<ext>wav|flac|mp3|aiff|ogg)$", re.IGNORECASE)


@dataclass
class Reference:
    """An input a result is compared with in the results player (uvr6/tools/references.py): never an output.
    ``label`` is the English name (translated on screen), ``start`` and ``end`` the seconds of the input the
    tool ran on (None: all of it)."""
    label: str
    path: str
    start: float | None = None
    end: float | None = None


@dataclass
class StemOutput:
    source_path: str
    stem: str
    path: str
    group: str = ""          # "" for the main result, else a label such as the model name
    model_name: str = ""
    detail: str = ""         # one line about how the file came to be (an alignment report's summary)
    # A second version of the same stem, kept in UVR's working folder and never in the output
    # folder: the instrumental as it was before the De-mudder. The results player switches between
    # the two and can save this one beside the first. "" when there is none.
    alternate_path: str = ""
    alternate_label: str = ""    # what the version is, for the player ("De-mudder off")
    # the inputs the player offers beside this result, muted at first (Audio Tools)
    references: list = field(default_factory=list)


@dataclass
class ResultBundle:
    """All outputs of one job, grouped per source file in input order."""

    outputs: list[StemOutput] = field(default_factory=list)

    def add(self, output: StemOutput) -> None:
        self.outputs.append(output)

    def sources(self) -> list[str]:
        seen: list[str] = []
        for o in self.outputs:
            if o.source_path not in seen:
                seen.append(o.source_path)
        return seen

    def for_source(self, source_path: str, group: str | None = None) -> list[StemOutput]:
        return [o for o in self.outputs if o.source_path == source_path and (group is None or o.group == group)]

    def groups(self, source_path: str) -> list[str]:
        seen: list[str] = []
        for o in self.for_source(source_path):
            if o.group not in seen:
                seen.append(o.group)
        return seen

    def existing(self) -> "ResultBundle":
        return ResultBundle([o for o in self.outputs if os.path.isfile(o.path)])

    @staticmethod
    def from_files(files: list[str], source_path: str = "") -> "ResultBundle":
        """Best effort grouping of plain file paths by UVR's naming (for logs and old results)."""
        bundle = ResultBundle()
        for f in files:
            m = _STEM_RE.match(os.path.basename(f))
            stem = m.group("stem") if m else os.path.splitext(os.path.basename(f))[0]
            prefix = m.group("prefix") if m else ""
            bundle.add(StemOutput(source_path=source_path or prefix, stem=stem, path=f))
        return bundle


def stem_from_filename(path: str) -> str | None:
    m = _STEM_RE.match(os.path.basename(path))
    return m.group("stem") if m else None
