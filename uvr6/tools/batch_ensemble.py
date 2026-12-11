"""Batch Manual Ensemble: whole folders of stems merged song by song.

A *source* is a group of files, usually one folder: the outputs of one model
for many songs. Two or more sources are matched song by song by name (the
model names, stem tags, UVR time stamps and numbering stripped, then the
closest remaining names paired), the user corrects any pairing by hand, and
every matched song is merged by an *ensemble plan*: one or more stages, each
merging some sources (and the results of earlier stages) with one algorithm.

    Stage 1: Source 1 + Source 2 -> Average Waveform
    Stage 2: Stage 1 + Source 3 + Source 4 -> Maximum Spectrum

The plan is the same for every song. Songs missing a file in a source used
by the plan are reported and skipped, never merged with a hole. Nothing in
here imports Qt: the dialog builds a BatchEnsemblePlan and the runner runs
it with the console, the progress bar, the Stop button and the output
policy every other job has.

UVR5's bulk manual ensemble splits file names at underscores and takes the
second and third parts as the song, which fits one naming scheme only.
The matching here is name based but forgiving.
"""
from __future__ import annotations

import difflib
import logging
import os
import re
from dataclasses import dataclass, field

import numpy as np

from uvr6 import constants as c
from uvr6.audio import ensemble_algorithms as EA
from uvr6.audio.output import remove_quietly, temp_path_beside
from uvr6.inference import timing
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelToken, ProgressReporter
from uvr6.settings import Settings
from uvr6.tools import ToolOptions
from uvr6.translate import tr

log = logging.getLogger(__name__)

# every file the main window's input list takes, a video's audio included
# (.mkv, .mp4 and .webm)
from uvr6.inference.job import INPUT_EXT as AUDIO_EXTENSIONS  # noqa: E402
SOURCE_PREFIX = "Source "
STAGE_PREFIX = "Stage "
MATCH_THRESHOLD = 0.82      # the least similarity (0 to 1) of two names paired without an exact match

_STEM_TAG = re.compile(r"_\(([^()]+)\)$")          # UVR's stem tag: _(Vocals) at the end, possibly chained
_PUNCTUATION = re.compile(r"[()\[\]{}&,'\"]+")
_TIME_STAMP = re.compile(r"^\d{9,11}_")           # UVR's Settings Test Mode prefix
_NUMBERING = re.compile(r"^\d{1,4}_")              # UVR5's bulk numbering (1_, 2_ ...) and MVSEP style numbers
_MODEL_WORDS = re.compile(r"\b(uvr|mdx|mdx23c|mdxnet|mdx_net|htdemucs|demucs|roformer|bs_roformer|mel_band_roformer|"
                          r"scnet|bandit|vr|kim|inst|voc|ft|v\d|epoch|sdr\d+)\b", re.IGNORECASE)
_SEPARATORS = re.compile(r"[\s_\-.]+")


def normalize_name(path: str) -> str:
    """The song a file is probably about: the name without extension, stem tags, UVR time stamps,
    numbering and model words, lower case, separators collapsed."""
    name = os.path.splitext(os.path.basename(path))[0]
    name = _TIME_STAMP.sub("", name)
    name = _NUMBERING.sub("", name)
    name = strip_stem_tags(name)
    name = _PUNCTUATION.sub(" ", name)
    name = _SEPARATORS.sub(" ", name)
    name = _MODEL_WORDS.sub(" ", name)
    name = _SEPARATORS.sub(" ", name).strip().lower()
    return name


def strip_stem_tags(name: str) -> str:
    while True:
        stripped = _STEM_TAG.sub("", name)
        if stripped == name:
            return name
        name = stripped


def stem_tag(path: str) -> str:
    """The UVR stem tag of a file name, "Song_(Vocals).wav" -> "Vocals", or ""."""
    found = _STEM_TAG.search(os.path.splitext(os.path.basename(path))[0])
    return found.group(1) if found else ""


def list_audio_files(folder: str) -> list[str]:
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names if n.lower().endswith(AUDIO_EXTENSIONS)]


@dataclass
class SourceGroup:
    name: str
    files: list[str] = field(default_factory=list)
    folder: str = ""              # the folder the files came from (empty for a hand picked list)

    def describe(self) -> str:
        if self.folder:
            return tr("{folder} ({count} files)").format(folder=self.folder, count=len(self.files))
        return tr("{count} files").format(count=len(self.files))


@dataclass
class MatchRow:
    key: str                                  # the normalized song name
    label: str                                # the song as shown and used for the output name
    files: list[str | None]                   # one entry per source, None when missing
    manual: list[bool] = field(default_factory=list)

    def missing(self) -> list[int]:
        return [i for i, f in enumerate(self.files) if not f]

    def complete(self) -> bool:
        return all(self.files)


@dataclass
class EnsembleStage:
    inputs: list[str]                         # "Source 1", "Stage 1" ...
    algorithm: str                            # a stored algorithm name (ensemble_algorithms)

    def describe(self) -> str:
        return " + ".join(display_ref(ref) for ref in self.inputs) + " → " + EA.label(self.algorithm)


@dataclass
class BatchEnsemblePlan:
    sources: list[SourceGroup]
    rows: list[MatchRow]
    stages: list[EnsembleStage]
    label: str = "Ensembled"                  # the stem tag of the outputs when the files share one

    def describe(self) -> str:
        songs = sum(1 for r in self.rows if self.row_ready(r))
        if len(self.stages) != 1:
            return tr("{sources} sources, {songs} songs, {stages} stages").format(
                sources=len(self.sources), songs=songs, stages=len(self.stages))
        return tr("{sources} sources, {songs} songs, {stages} stage").format(
            sources=len(self.sources), songs=songs, stages=len(self.stages))

    def describe_stages(self) -> list[str]:
        # "Stage 2" is the dialog's heading (translated). The references inside a stage are identifiers
        # ("Source 1"), shown through display_ref in the window's language
        return [tr("Stage {number}: {stage}").format(number=i + 1, stage=stage.describe()) for i, stage in enumerate(self.stages)]

    def sources_used(self) -> set[int]:
        used: set[int] = set()
        for stage in self.stages:
            for ref in stage.inputs:
                index = source_index(ref)
                if index is not None:
                    used.add(index)
        return used

    def row_ready(self, row: MatchRow) -> bool:
        """A song can run when every source the plan uses has its file."""
        return all(row.files[i] for i in self.sources_used() if i < len(row.files))

    def missing_report(self) -> list[str]:
        lines = []
        for row in self.rows:
            holes = [i for i in sorted(self.sources_used()) if i >= len(row.files) or not row.files[i]]
            if holes:
                names = ", ".join(display_ref(self.sources[i].name) for i in holes if i < len(self.sources))
                lines.append(tr("{label}: missing in {names}").format(label=row.label, names=names))
        return lines

    def validate(self) -> str | None:
        if len(self.sources) < 2:
            return tr("A batch ensemble needs at least two sources.")
        if not self.stages:
            return tr("The ensemble plan needs at least one stage.")
        seen_stage = 0
        for number, stage in enumerate(self.stages, start=1):
            if len(stage.inputs) < 2:
                return tr("Stage {number} needs at least two inputs.").format(number=number)
            if stage.algorithm not in EA.ALGORITHMS:
                return tr("Stage {number}: unknown algorithm {algorithm}.").format(number=number, algorithm=stage.algorithm)
            for ref in stage.inputs:
                s = source_index(ref)
                t = stage_index(ref)
                if s is not None and s >= len(self.sources):
                    return tr("Stage {number} refers to {ref}, which does not exist.").format(number=number, ref=display_ref(ref))
                if t is not None and t >= number - 1:
                    return tr("Stage {number} may only use earlier stages.").format(number=number)
                if s is None and t is None:
                    return tr("Stage {number} refers to {ref}, which is neither a source nor a stage.").format(number=number,
                                                                                                             ref=ref)
            seen_stage = number
        if not any(self.row_ready(r) for r in self.rows):
            return tr("No song has a file in every source the plan uses.")
        return None


def display_ref(ref: str) -> str:
    """A source or a stage as the window names it, in the window's language. The reference itself
    ("Source 1", "Stage 2") is the key a plan is stored under and stays English: only what is shown
    is translated."""
    index = source_index(ref)
    if index is not None:
        return tr("Source {0}").format(index + 1)
    index = stage_index(ref)
    if index is not None:
        return tr("Stage {0}").format(index + 1)
    return ref


def source_index(ref: str) -> int | None:
    if ref.startswith(SOURCE_PREFIX) and ref[len(SOURCE_PREFIX):].isdigit():
        return int(ref[len(SOURCE_PREFIX):]) - 1
    return None


def stage_index(ref: str) -> int | None:
    if ref.startswith(STAGE_PREFIX) and ref[len(STAGE_PREFIX):].isdigit():
        return int(ref[len(STAGE_PREFIX):]) - 1
    return None


def source_ref(index: int) -> str:
    return f"{SOURCE_PREFIX}{index + 1}"


def stage_ref(index: int) -> str:
    return f"{STAGE_PREFIX}{index + 1}"


# --- matching ---------------------------------------------------------------------------------------
def match_sources(sources: list[SourceGroup]) -> list[MatchRow]:
    """Pair the files of every source song by song. The first source leads: each of its files
    gets a row, matched in every other source by the normalized name (exact first, then the
    closest name above the threshold, each file used once). Files of the other sources that
    matched nothing get rows of their own, so nothing is silently dropped."""
    if not sources:
        return []
    rows: list[MatchRow] = []
    used: list[set[str]] = [set() for _ in sources]
    lead = sources[0]
    # the names the first source has: a file with one of these names belongs to that song's row, so
    # another song is never paired with it by likeness (otherwise "Track 01" would take "Track 02"
    # when a later source has no Track 01, and every song after it would move up one)
    lead_keys = {normalize_name(p) for p in lead.files}
    for path in lead.files:
        key = normalize_name(path)
        files: list[str | None] = [path] + [None] * (len(sources) - 1)
        used[0].add(path)
        for i, group in enumerate(sources[1:], start=1):
            found = _best_match(key, group.files, used[i], lead_keys)
            files[i] = found
            if found:
                used[i].add(found)
        rows.append(MatchRow(key=key, label=_label_of(path), files=files, manual=[False] * len(sources)))
    for i, group in enumerate(sources[1:], start=1):
        for path in group.files:
            if path in used[i]:
                continue
            key = normalize_name(path)
            row = next((r for r in rows if r.key == key and not r.files[i]), None)
            if row is None:
                files = [None] * len(sources)
                files[i] = path
                row = MatchRow(key=key, label=_label_of(path), files=files, manual=[False] * len(sources))
                rows.append(row)
            else:
                row.files[i] = path
            used[i].add(path)
    return rows


def _best_match(key: str, candidates: list[str], used: set[str], taken_names: set[str] | frozenset = frozenset()) -> str | None:
    """The file of ``candidates`` for the song ``key``: the same name first, else the closest name
    above the threshold. A name of ``taken_names`` is another song of the first source and is never
    taken by likeness."""
    free = [p for p in candidates if p not in used]
    for p in free:
        if normalize_name(p) == key:
            return p
    best, score = None, 0.0
    for p in free:
        name = normalize_name(p)
        if name in taken_names:
            continue
        ratio = difflib.SequenceMatcher(None, key, name).ratio()
        if ratio > score:
            best, score = p, ratio
    return best if best is not None and score >= MATCH_THRESHOLD else None


def _label_of(path: str) -> str:
    """The output name of a song: the file name without extension and without its stem tag."""
    name = os.path.splitext(os.path.basename(path))[0]
    name = _TIME_STAMP.sub("", name)
    name = strip_stem_tags(name).strip(" _-")
    return name or os.path.splitext(os.path.basename(path))[0]


def common_stem_tag(rows: list[MatchRow]) -> str:
    """The stem tag every matched file carries, or ""."""
    tags = {stem_tag(f) for row in rows for f in row.files if f}
    return tags.pop() if len(tags) == 1 and "" not in tags else ""


def build_plan(sources: list[SourceGroup], stages: list[EnsembleStage] | None = None,
               algorithm: str = EA.AVERAGE_WAVE) -> BatchEnsemblePlan:
    """Match the sources and wrap them with a plan: the given stages, or one stage over every source."""
    rows = match_sources(sources)
    if stages is None:
        stages = [EnsembleStage(inputs=[source_ref(i) for i in range(len(sources))], algorithm=algorithm)]
    plan = BatchEnsemblePlan(sources=list(sources), rows=rows, stages=list(stages))
    plan.label = common_stem_tag(rows) or "Ensembled"
    return plan


# --- running -----------------------------------------------------------------------------------------
ENSEMBLE_RATE = 44100


def samplerate_of(_settings: Settings) -> int:
    """The rate the merge runs at: UVR's ensemble rate (every input is resampled to it)."""
    return ENSEMBLE_RATE


BATCH_BUDGET_BYTES = 512 * 1024 ** 2     # the arrays of one song kept for its later stages, at most


def _as_loaded(merged: np.ndarray) -> np.ndarray:
    """What the next stage would read back from the float WAV of ``merged``: float32 samples, the
    channels first, a single channel as a flat vector (load_audio's conventions)."""
    array = np.ascontiguousarray(np.asarray(merged, dtype=np.float32))
    if array.ndim == 2 and array.shape[0] == 1:
        return array[0]
    return array


class _UnreadableFile(Exception):
    """A song's file that could not be decoded (the song is skipped and the file named)."""

    def __init__(self, path: str):
        super().__init__(path)
        self.path = path


def _same_channel_count(waves: list) -> list:
    """Mono beside stereo: each mono input becomes two identical channels (the separation pipeline's
    rule, spec_utils.load_audio). Inputs that are all mono, or all stereo, are returned as they are."""
    if any(np.ndim(w) == 1 for w in waves) and any(np.ndim(w) == 2 and np.shape(w)[0] > 1 for w in waves):
        return [np.asfortranarray([w, w]) if np.ndim(w) == 1 else w for w in waves]
    return waves


def run_batch_plan(plan: BatchEnsemblePlan, settings: Settings, export_dir: str, reporter: ProgressReporter,
                   cancel: CancelToken, options: ToolOptions | None = None,
                   export_dir_for=None, on_output=None) -> list[StemOutput]:
    """Merge every ready song of the plan. An intermediate stage is handed to the next stage in
    memory while the song's arrays fit ``BATCH_BUDGET_BYTES`` (the same float32
    samples the float WAV written beside the output and read back would carry, without the write,
    the read or the scratch file), and spilled to that float WAV beyond the budget; a
    source two stages read is decoded once per song. The final stage goes through the finisher
    (the output levels, the output format, the conflict policy). ``export_dir_for(row)``, when
    given, is the folder of each song's output (Use Input Folder: the folder of that song's own
    first file), otherwise every song goes to ``export_dir``.

    A song that fails (a file that cannot be read, any error while merging) is reported on the
    console as "Skipped, <song>: <reason>" and the batch goes on with the next song. A Stop still
    ends the batch. ``on_output(StemOutput)``, when given, is called for each song's output the
    moment it is written, so a caller can record what landed even when the batch is stopped later
    (the returned list holds the same outputs, but only when the whole plan returns)."""
    from uvr6.audio.io import load_audio
    from uvr6.inference.progress import CancelledError

    options = options or ToolOptions.from_settings(settings)
    is_wave = bool(settings.is_wav_ensemble)
    fft_size = int(settings.get("ensemble_fft_size", EA.DEFAULT_FFT_SIZE) or EA.DEFAULT_FFT_SIZE)
    hop_divisor = int(settings.get("ensemble_hop_divisor", EA.DEFAULT_HOP_DIVISOR) or EA.DEFAULT_HOP_DIVISOR)
    trim = bool(settings.get("ensemble_trim_shortest", False))
    outputs: list[StemOutput] = []
    ready = [row for row in plan.rows if plan.row_ready(row)]
    skipped = [row for row in plan.rows if not plan.row_ready(row)]
    reporter.write_to_console(tr("Batch Manual Ensemble: {plan}\n").format(plan=plan.describe()), "")
    for line in plan.describe_stages():
        reporter.write_to_console(f"  {line}\n", "")
    for line in plan.missing_report():
        reporter.write_to_console(tr("  Skipped, {line}\n").format(line=line), "")
    total = max(1, len(ready))
    samplerate = samplerate_of(settings)
    # how many stages read each input: a source or a stage read again later is worth keeping
    uses: dict[str, int] = {}
    for stage in plan.stages:
        for ref in stage.inputs:
            uses[ref] = uses.get(ref, 0) + 1
    failed = 0
    for number, row in enumerate(ready, start=1):
        cancel.check()
        reporter.base_text = tr("Song {number}/{total} ").format(number=number, total=len(ready))
        reporter.write_to_console(f'"{row.label}"\n')
        final_name = f"{options.is_testing_audio}{row.label}_({plan.label}).wav"
        # the song's own folder, for its output and its scratch files alike: with Use Input Folder the
        # export folder may not exist
        row_dir = export_dir_for(row) if export_dir_for is not None else export_dir
        final_path = os.path.join(row_dir, final_name)
        intermediates: list[str] = []
        held: dict[str, np.ndarray] = {}      # ref -> the array a later stage reads, within the budget
        stage_files: dict[str, str] = {}      # stage ref -> its scratch file, when it was spilled
        remaining = dict(uses)

        def keep(ref: str, array: np.ndarray) -> bool:
            if sum(a.nbytes for a in held.values()) + array.nbytes > BATCH_BUDGET_BYTES:
                return False
            held[ref] = array
            return True

        try:
            for index, stage in enumerate(plan.stages):
                cancel.check()
                waves = []
                inputs = []
                for ref in stage.inputs:
                    remaining[ref] -= 1
                    s = source_index(ref)
                    path = row.files[s] if s is not None else stage_files.get(ref, "")
                    inputs.append(path)
                    if ref in held:
                        wave = held[ref]
                    else:
                        # the files are loaded at the ensemble rate (UVR5's manual ensemble did the same)
                        try:
                            wave = load_audio(path, sr=samplerate, mono=False)[0]
                        except Exception as e:
                            raise _UnreadableFile(path) from e
                        if remaining[ref] > 0:
                            keep(ref, wave)
                    if remaining[ref] <= 0:
                        held.pop(ref, None)
                    waves.append(wave)
                waves = _same_channel_count(waves)
                # merged by the algorithm engine itself: a batch has no UVR5 result to reproduce
                with timing.stage(timing.PROCESS):
                    merged = EA.ensemble_arrays(waves, stage.algorithm, is_wave=is_wave, fft_size=fft_size,
                                                hop_divisor=hop_divisor, trim_shortest=trim)
                del waves
                last = index == len(plan.stages) - 1
                if last:
                    landed = options.write(final_path, merged.T, samplerate, label=plan.label, source_path=row.files[0] or inputs[0])
                    if landed:
                        output = StemOutput(source_path=row.files[0] or inputs[0], stem=plan.label, path=landed,
                                            detail="; ".join(plan.describe_stages()))
                        outputs.append(output)
                        if on_output is not None:
                            on_output(output)
                else:
                    ref = stage_ref(index)
                    if not keep(ref, _as_loaded(merged)):
                        import soundfile as sf

                        scratch = temp_path_beside(os.path.join(row_dir, f"{row.label}_stage{index + 1}.wav"))
                        sf.write(scratch, merged.T, samplerate, subtype="FLOAT")
                        intermediates.append(scratch)
                        stage_files[ref] = scratch
                del merged
                reporter.set_progress_bar(0.02, 0.96 * ((number - 1) + (index + 1) / len(plan.stages)) / total)
        except CancelledError:
            raise
        except Exception as e:
            # one bad song never stops the batch: the songs before it are written, the ones after it run
            failed += 1
            if isinstance(e, _UnreadableFile):
                reason = tr('"{name}" is missing or corrupted.').format(name=os.path.basename(e.path))
            else:
                reason = f"{type(e).__name__}: {e}"
            log.warning("batch ensemble: %s skipped", row.label, exc_info=True)
            reporter.write_to_console(tr("Skipped, {label}: {reason}\n").format(label=row.label, reason=reason), "")
            continue
        finally:
            held.clear()
            for path in intermediates:
                remove_quietly(path)
        reporter.write_to_console(tr("Done") + "\n")
    if skipped:
        reporter.write_to_console(tr("{count} song(s) skipped for missing files.\n").format(count=len(skipped)), "")
    if failed:
        reporter.write_to_console(tr("{failed} song(s) skipped because they could not be merged.\n").format(failed=failed), "")
    reporter.base_text = ""
    return outputs


__all__ = [
    "SourceGroup", "MatchRow", "EnsembleStage", "BatchEnsemblePlan", "normalize_name", "stem_tag", "list_audio_files",
    "match_sources", "common_stem_tag", "build_plan", "run_batch_plan", "source_index", "stage_index", "source_ref",
    "stage_ref", "display_ref", "SOURCE_PREFIX", "STAGE_PREFIX", "MATCH_THRESHOLD",
]
