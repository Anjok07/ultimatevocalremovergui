"""The last stage of every output: levels, then the file.

Every final file a run writes passes through one ``OutputFinisher``: the
backends hand it what they separated, the ensemble hands it what it
merged, the audio tools hand it what they made. It applies the output
levels the user asked for (``LevelSettings``: peak normalization to a
target, one gain per file or per stem, then the limiter), streams the
audio into the output format (WAV, FLAC with its compression level, or
MP3) through ``uvr6.audio.output``, which settles a destination that
already exists with the run's policy and never leaves a half written
file over an old one, and records the file for the results. Nothing
model specific lives here, and nothing here changes audio when both
switches are off: the array the backend made is written as it is.

Scope. The finisher is for outputs whose level is the
run's to set: the stems of a separation, the merged outputs of an
ensemble, a manual ensemble, a time stretch, a pitch change, an Apollo
restoration. Tools whose whole point is a level relationship bypass
the levels on purpose and go through the same writer for the file:
Align Inputs (the aligned track must match file 1, the inverted track
is the difference), Matchering (it sets the level to the reference's
and limits on its own) and Phase Swapper (a phase operation that keeps
the magnitudes it was given). Intermediate files (a model's stems
inside an ensemble) are written raw for the merge and never finished,
so nothing is normalized or limited twice.

Order of a run, for one file:

    inference and the model's own post processing
    secondary models, de-reverb, the vocal splitter, the ensemble merge
    normalization (if on)
    the limiter (if on)
    encoding and writing, with the source's metadata (if on: the title says what the file is)

Linked normalization needs every stem of the file before any is written
(the loudest decides the gain for all), so with it on the finisher
measures each stem as it arrives and holds it until ``flush()``, which
the pipeline calls when the file is done, streams each one through the
gain and the limiter into its final file. A stem waits in memory (the
backend's own array, read only, kept a little longer than it would be)
while the stems held for the file fit a budget (``hold_budget_bytes``:
a quarter of the machine's RAM), and beyond that budget it is parked in
a float WAV beside its destination and read back block by block.
So the memory a long multi stem job
holds is bounded by the budget, the disk takes the rest, and a parking
file is removed as soon as its stem is written (or the run stops).
Otherwise every stem is finished the moment it arrives, streamed the
same way.

The source's tags (one ffprobe per source) can be read ahead on a
thread: the pipeline calls ``prefetch_tags`` once the input is verified,
so the probe overlaps the model load and the first chunks instead of
holding up the first stem's write, and ``tags_for`` waits for it.
"""
from __future__ import annotations

import logging
import os
import threading
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import soundfile as sf

from uvr6 import constants as c
from uvr6.audio import levels as L
from uvr6.audio import output as O
from uvr6.audio.io import write_audio
from uvr6.inference import timing
from uvr6.inference.outputs import ResultBundle, StemOutput
from uvr6.translate import tr

log = logging.getLogger(__name__)

BLOCK_FRAMES = L.DEFAULT_BLOCK      # frames per block when a file streams through the levels
# What one run may keep as second versions for the results player (the instrumental before the
# De-mudder). A long batch stops keeping them when this is reached: the later files then have no
# switch in the player, and nothing else about the run changes.
ALTERNATE_BUDGET_BYTES = 2 * 1024 * 1024 * 1024
HOLD_BUDGET_BYTES = 512 * 1024 * 1024   # what linked normalization holds in memory when the machine's RAM is unknown
HOLD_RAM_SHARE = 0.25                   # otherwise this share of the RAM, up to HOLD_BUDGET_MAX
HOLD_BUDGET_MAX = 2 * 1024 ** 3         # (a 20 minute 6 stem job is 2.4 GB of float32: what passes the budget parks)
TAG_PREFETCH_WORKERS = 2                # tag reads (one ffprobe each) running ahead at the same time


def hold_budget_bytes() -> int:
    """How many bytes of stems linked normalization keeps in memory for one file before it parks
    the rest on disk: a quarter of the machine's RAM up to 2 GB, ``HOLD_BUDGET_BYTES`` when the RAM
    is unknown, and nothing while the host is short of memory (the resource policy's reserve), so
    the stems of one file never push a machine that is already full. Beyond the budget a long
    multi stem job runs in constant memory."""
    from uvr6.inference import resources
    from uvr6.inference.performance import system_ram_bytes

    if resources.under_pressure():
        return 0
    ram = system_ram_bytes()
    return min(int(ram * HOLD_RAM_SHARE), HOLD_BUDGET_MAX) if ram > 0 else HOLD_BUDGET_BYTES


@dataclass(frozen=True)
class LevelSettings:
    """What the user asked for on the General page (or nothing: ``LevelSettings()``)."""
    normalize: bool = False
    target_db: float = 0.0
    mode: str = L.MODE_LINKED
    limiter: bool = False
    ceiling_db: float = 0.0
    true_peak: bool = False

    @classmethod
    def from_settings(cls, s) -> "LevelSettings":
        mode = str(getattr(s, "normalize_mode", L.MODE_LINKED) or L.MODE_LINKED)
        return cls(
            normalize=bool(getattr(s, "is_normalization", False)),
            target_db=float(min(max(float(getattr(s, "normalize_target_db", 0.0) or 0.0), L.MIN_TARGET_DB), L.MAX_TARGET_DB)),
            mode=mode if mode in L.NORMALIZE_MODES else L.MODE_LINKED,
            limiter=bool(getattr(s, "is_limiter", False)),
            ceiling_db=float(min(max(float(getattr(s, "limiter_ceiling_db", 0.0) or 0.0), L.MIN_CEILING_DB), L.MAX_CEILING_DB)),
            true_peak=bool(getattr(s, "limiter_true_peak", False)),
        )

    @property
    def active(self) -> bool:
        return self.normalize or self.limiter

    @property
    def linked(self) -> bool:
        return self.normalize and self.mode == L.MODE_LINKED


@dataclass
class LevelReport:
    """What the levels did to one written file."""
    path: str                       # the destination asked for
    peak: float                     # measured before anything (linear, sample peak)
    normalize_gain: float = 1.0
    limiter_reduction_db: float = 0.0
    replaced: int = 0               # NaN / inf samples silenced
    stats: L.LimiterStats | None = None   # the limiter's own account, when it ran
    written_as: str | None = None   # where the file landed (None: skipped at a conflict)
    levels_applied: bool = True     # False for an output that bypassed the levels on purpose
    written_peak: float = 0.0       # the loudest sample that reached the file (after the levels)
    clipped: bool = False           # the file's format could not hold the peak and clipped it (integer PCM, FLAC)

    @property
    def peak_db(self) -> float:
        return L.gain_to_db(self.peak)

    @property
    def normalize_gain_db(self) -> float:
        return L.gain_to_db(self.normalize_gain)


@dataclass
class _Pending:
    """A stem waiting for the linked gain: measured, and either held in memory (``array``, read
    only) or parked in a float WAV beside its destination (``temp``)."""
    path: str
    temp: str
    samplerate: int
    channels: int
    label: str
    source_path: str
    group: str
    model_name: str
    peak: float
    replaced: int = 0
    array: np.ndarray | None = None
    dtype: np.dtype = np.dtype(np.float32)    # the float type the blocks come in (the gained peak is rounded in it)


def _float_subtype(dtype) -> str:
    return "DOUBLE" if np.dtype(dtype) == np.float64 else "FLOAT"


@dataclass
class OutputFinisher:
    """Finishes and writes the outputs of a run (see the module docstring)."""
    levels: LevelSettings = field(default_factory=LevelSettings)
    save_format: str = c.WAV
    mp3_bit_set: str = "320k"
    wav_subtype: str = "PCM_16"
    flac_compression: int = O.FLAC_DEFAULT_LEVEL
    written: list = field(default_factory=list)
    outputs: ResultBundle = field(default_factory=ResultBundle)
    reporter: object = None             # a ProgressReporter: console lines, and the one to ask at a conflict
    show_details: bool = False          # the timings switch: one detailed line per file
    policy: O.OutputPolicy | None = None
    preserve_metadata: bool = True      # Settings > Output: the source's tags travel to the outputs
    # Where second versions of outputs are kept for the results player ("" : none are kept). See
    # offer_alternate.
    alternate_dir: str = ""
    _alternates: dict = field(default_factory=dict, repr=False)    # (source path, label) -> (array, rate, what it is)
    _alternate_bytes: int = field(default=0, repr=False)           # written for this run so far
    _held: list = field(default_factory=list, repr=False)
    _reports: list = field(default_factory=list, repr=False)   # of the current file, until flush()
    _files: int = field(default=0, repr=False)
    _tag_sources: dict = field(default_factory=dict, repr=False)   # source path -> its TagSet, read once per run
    _tag_futures: dict = field(default_factory=dict, repr=False)   # source path -> the Future of a read in flight
    _tag_queue: deque = field(default_factory=deque, repr=False)   # (source path, Future) waiting for a reader
    _tag_workers: int = field(default=0, repr=False)               # reader threads running (TAG_PREFETCH_WORKERS at most)
    _tag_lock: object = field(default_factory=threading.Lock, repr=False, compare=False)
    _tag_notes: set = field(default_factory=set, repr=False)       # sources whose tags could not be written, told once
    _source_aliases: dict = field(default_factory=dict, repr=False)  # a clip's path -> the track it was cut from
    _hold_budget: int | None = field(default=None, repr=False)     # hold_budget_bytes(), asked once

    def __post_init__(self) -> None:
        if self.policy is None:
            ask = getattr(self.reporter, "resolve_conflict", None)
            self.policy = O.OutputPolicy(ask=ask)

    @classmethod
    def from_settings(cls, s, **kwargs) -> "OutputFinisher":
        """A finisher for ``s``: the levels, the output format, the WAV subtype, the FLAC level."""
        from uvr6.inference.model_data import settings_wav_subtype

        return cls(LevelSettings.from_settings(s), save_format=s.save_format, mp3_bit_set=s.mp3_bit_set,
                   wav_subtype=settings_wav_subtype(s), flac_compression=O.flac_level(getattr(s, "flac_compression_level", O.FLAC_DEFAULT_LEVEL)),
                   preserve_metadata=bool(getattr(s, "is_preserve_metadata", True)), **kwargs)

    # ------------------------------------------------------------------ the source's tags
    def alias_source(self, clip_path: str, source_path: str) -> None:
        """``clip_path`` (a processing range or a sample cut from ``source_path``) carries the tags of
        the track it came from, and the title derived from the track's name."""
        if clip_path and source_path and clip_path != source_path:
            self._source_aliases[str(clip_path)] = str(source_path)

    def origin_of(self, source_path: str) -> str:
        """The track behind a source path: the file itself, or the track a clip was cut from."""
        return self._source_aliases.get(str(source_path), str(source_path))

    def prefetch_tags(self, source_path: str) -> None:
        """Start reading the tags of ``source_path`` (one ffprobe subprocess) on a thread of its own,
        so the probe runs beside the model load, the decode and the first chunks instead of in front
        of the first stem's write. The pipeline calls it once the input is verified; ``tags_for``
        waits for the result. Nothing happens with the setting off, or for a source already read."""
        if not self.preserve_metadata or not source_path:
            return
        origin = self.origin_of(source_path)
        if origin in self._tag_sources or origin in self._tag_futures:
            return
        future: Future = Future()
        self._tag_futures[origin] = future
        # a few reads at a time: a model by model ensemble prepares every file of the batch before
        # its first model runs, and one thread (and one ffprobe) per file would start them all at once
        with self._tag_lock:
            self._tag_queue.append((origin, future))
            if self._tag_workers >= TAG_PREFETCH_WORKERS:
                return
            self._tag_workers += 1
        threading.Thread(target=self._prefetch_worker, name="uvr-tags-prefetch", daemon=True).start()

    def _prefetch_worker(self) -> None:
        """Read the queued sources' tags one after another until the queue is empty."""
        from uvr6.audio import metadata as M

        while True:
            with self._tag_lock:
                if not self._tag_queue:
                    self._tag_workers -= 1
                    return
                origin, future = self._tag_queue.popleft()
            if not future.set_running_or_notify_cancel():
                continue        # tags_for read this one itself before its turn came
            try:
                future.set_result(M.read_tags(origin))
            except Exception as e:      # read_tags never raises, and a tag is never worth a failed output
                log.debug("could not read the tags of %s ahead: %s", origin, e)
                future.set_result(M.TagSet())

    def tags_for(self, source_path: str, label: str):
        """The TagSet an output made from ``source_path`` carries (its title says what the output
        is), or None with the setting off or no source. The source is read once per run: from the
        read started by ``prefetch_tags`` when there is one, else here and now."""
        if not self.preserve_metadata or not source_path:
            return None
        from uvr6.audio import metadata as M

        origin = self.origin_of(source_path)
        source = self._tag_sources.get(origin)
        if source is None:
            with timing.stage(timing.METADATA):
                future = self._tag_futures.pop(origin, None)
                if future is not None and future.cancel():
                    future = None       # still waiting for its turn: read here and now
                source = future.result() if future is not None else M.read_tags(origin)
            self._tag_sources[origin] = source
        tags = source.with_title(M.derived_title(source, origin, label))
        return tags

    def _note_tags(self, result, source_path: str) -> None:
        if result.tag_problem and result.path is not None and source_path not in self._tag_notes:
            self._tag_notes.add(source_path)
            self._say(tr("The metadata of {source} could not be written to {output} ({tag_problem}); the file is "
                         "complete without it.\n").format(source=os.path.basename(source_path),
                                                          output=os.path.basename(result.path),
                                                          tag_problem=result.tag_problem))

    # ------------------------------------------------------------------ the API the run uses
    def submit(self, path: str, source: np.ndarray, samplerate: int, *, label: str = "", source_path: str = "",
               group: str = "", model_name: str = "", final: bool = True, levels: bool = True,
               hold: bool = True) -> str | None:
        """Take one output. ``source`` is (frames, channels) as UVR5 passed to sf.write.

        Intermediate files (``final=False``: a model's stems inside an ensemble) are written at once
        as they are, where they are named, and kept out of the levels and the conflict policy (they
        live in the run's own folder). Final outputs go through the levels (unless ``levels`` is
        False: a tool that sets its own) and the output format, now or at ``flush()``: a stem of a
        file in linked mode waits for the file's other stems unless ``hold`` is False (a tool's one
        output, whose linked gain is its own).

        Returns the path the file landed on, or will land on (the destination before the policy
        has spoken, for a stem held for the linked gain), or None when the user skipped it."""
        path = str(path)
        if not final:
            _write_intermediate(path, source, samplerate, self.wav_subtype)
            self._record(path, label, source_path, group, model_name)
            return path
        source, replaced = L.sanitize(source)        # the peak that decides the gain is a finite one
        peak = L.sample_peak(source)
        if levels and self.levels.linked and hold:
            return self._park(path, source, samplerate, label, source_path, group, model_name, peak, replaced)
        report = LevelReport(path=path, peak=peak, replaced=replaced, levels_applied=levels)
        gain = L.normalize_gain(peak, self.levels.target_db) if (levels and self.levels.normalize) else 1.0
        landed = self._finish(_contiguous_blocks(source), samplerate, _channels(source), report, gain, dtype=source.dtype,
                              limiter=levels and self.levels.limiter, label=label, source_path=source_path,
                              group=group, model_name=model_name)
        return landed

    def offer_alternate(self, label: str, source_path: str, source: np.ndarray, samplerate: int, what: str) -> None:
        """A second version of the stem ``label`` of ``source_path`` that is about to be submitted
        (the instrumental as it was before the De-mudder). When that stem is written, the second
        version is written too, with the same gain, the same limiter settings and the same format,
        into ``alternate_dir``, and the stem's record names it. It is never written to the output
        folder, never counted in the levels, and a failure to write it never touches the run.
        ``source`` is (frames, channels) like the stem."""
        if not self.alternate_dir or self._alternate_bytes >= ALTERNATE_BUDGET_BYTES:
            return
        self._alternates[(str(source_path), str(label))] = (source, int(samplerate), str(what))

    def _write_alternate(self, landed: str, label: str, source_path: str, gain: float, limiter: bool) -> None:
        offered = self._alternates.pop((str(source_path), str(label)), None)
        if offered is None or not landed:
            return
        source, samplerate, what = offered
        try:
            source, _replaced = L.sanitize(source)
            lim = L.Limiter(samplerate, self.levels.ceiling_db, true_peak=self.levels.true_peak,
                            channels=_channels(source)) if limiter else None
            folder = os.path.join(self.alternate_dir, f"{len(self.outputs.outputs):04d}")
            os.makedirs(folder, exist_ok=True)
            base, ext = os.path.splitext(os.path.basename(landed))
            target = os.path.join(folder, f"{base}{ext}")
            result = O.write_output(target, _shaped(_contiguous_blocks(source), gain, lim), samplerate,
                                    channels=_channels(source), save_format=self.save_format, wav_subtype=self.wav_subtype,
                                    mp3_bit_set=self.mp3_bit_set, flac_compression=self.flac_compression,
                                    policy=O.OutputPolicy(), tags=self.tags_for(source_path, label))
            if result.path is None:
                return
            self._alternate_bytes += os.path.getsize(result.path)
            for output in reversed(self.outputs.outputs):
                if output.path == landed:
                    output.alternate_path, output.alternate_label = result.path, what
                    break
        except Exception as e:  # noqa: BLE001 (a convenience of the player: never the run's problem)
            log.warning("the second version of %s could not be kept: %s", os.path.basename(str(landed)), e)

    def flush(self) -> list[LevelReport]:
        """Write what is held (one gain for the stems of the file) and report the file's levels."""
        if self._held:
            gain = L.linked_gain([p.peak for p in self._held], self.levels.target_db)
            try:
                while self._held:
                    p = self._held[0]
                    report = LevelReport(path=p.path, peak=p.peak, replaced=p.replaced)
                    try:
                        self._finish(_held_blocks(p), p.samplerate, p.channels, report, gain, dtype=p.dtype,
                                     limiter=self.levels.limiter, label=p.label, source_path=p.source_path,
                                     group=p.group, model_name=p.model_name)
                    finally:
                        # written, or given up on: either way the stem is no longer pending, and its
                        # parking file (or its hold on the array) goes now
                        self._held.pop(0)
                        _release(p)
            finally:
                # a stop or an error inside one stem's write ends the file: the stems after it are
                # let go here, so nothing waits for a discard() that would find an empty list
                self._release_held()
        reports, self._reports = self._reports, []
        if reports:
            self._files += 1
            self._tell(reports)
        return reports

    def discard(self) -> None:
        """Drop what is held without writing it (a stop, an error): the parking files go, the held
        arrays are let go, a tag read in flight is left to finish on its own and forgotten."""
        self._release_held()
        self._reports = []
        with self._tag_lock:
            self._tag_queue.clear()     # reads not started yet are not started at all
        self._tag_futures.clear()
        self._alternates.clear()

    def mark(self) -> tuple[int, int, int, int]:
        """Where the run's records stand now, for ``rollback``."""
        return len(self.written), len(self.outputs.outputs), len(self._held), len(self._reports)

    def rollback(self, mark: tuple[int, int, int, int]) -> None:
        """Undo what was written since ``mark``: a model is run again from its start (an out of memory
        retry, the CPU fallback), and the rerun writes every stem again. The files the failed attempt
        wrote go, with their records and their second versions, and the stems it held for the linked
        gain are let go, so the rerun ends with the files and the records of a run that never failed
        (its stems would otherwise come out a second time as name_2)."""
        written, outputs, held, reports = mark
        for path in self.written[written:]:
            O.remove_quietly(path)
        del self.written[written:]
        for output in self.outputs.outputs[outputs:]:
            O.remove_quietly(output.path)
            alternate = getattr(output, "alternate_path", None)
            if alternate and os.path.isfile(alternate):
                try:
                    self._alternate_bytes = max(0, self._alternate_bytes - os.path.getsize(alternate))
                except OSError:
                    pass
                O.remove_quietly(alternate)
        del self.outputs.outputs[outputs:]
        dropped, self._held = self._held[held:], self._held[:held]
        for p in dropped:
            _release(p)
        del self._reports[reports:]

    def finish_array(self, source: np.ndarray, samplerate: int, path: str = "") -> tuple[np.ndarray, LevelReport]:
        """The levels alone, in memory, for audio that is not written by the finisher (the player's
        export). The report joins the file's, told at the next ``flush()``."""
        source, replaced = L.sanitize(source)
        report = LevelReport(path=path, peak=L.sample_peak(source), replaced=replaced)
        if self.levels.active:
            with timing.stage(timing.LEVELS):
                if self.levels.normalize:
                    report.normalize_gain = L.normalize_gain(report.peak, self.levels.target_db)
                    source = L.apply_gain(source, report.normalize_gain)
                if self.levels.limiter:
                    source, limited = L.limit(source, samplerate, self.levels.ceiling_db, true_peak=self.levels.true_peak)
                    report.limiter_reduction_db = limited.max_reduction_db
                    report.stats = limited.stats
        self._reports.append(report)
        return source, report

    def write_raw(self, path: str, source: np.ndarray, samplerate: int, *, label: str = "", source_path: str = "",
                  group: str = "", model_name: str = "") -> str | None:
        """A final output that bypasses the levels on purpose (see the scope in the module
        docstring) but takes the output format, the conflict policy and the safe write."""
        return self.submit(path, source, samplerate, label=label, source_path=source_path, group=group,
                           model_name=model_name, final=True, levels=False)

    def publish(self, temp_file: str, path: str, *, label: str = "", source_path: str = "", group: str = "",
                model_name: str = "") -> str | None:
        """A final output some library wrote to ``temp_file`` (a WAV): the output format, the
        policy and the safe move, no levels (the library set them)."""
        result = O.publish(temp_file, path, self.save_format, self.mp3_bit_set, self.flac_compression, self.policy,
                           tags=self.tags_for(source_path, label))
        self._note_policy()
        if result.path is None:
            return None
        if result.clipped:
            self._say_detail(O.clipping_note(result.path, result.peak_db, self.save_format, self.wav_subtype, name=label) + "\n")
        self._note_tags(result, source_path)
        self._record(result.path, label, source_path, group, model_name)
        return result.path

    def temp_path(self, path: str) -> str:
        """Where a library should write the file it will ``publish`` as ``path``."""
        return O.temp_path_beside(O.final_path(path, c.WAV))

    # ------------------------------------------------------------------ the work
    def _park(self, path, source, samplerate, label, source_path, group, model_name, peak, replaced) -> str:
        """Keep a stem for the file's linked gain: in memory while the file's held stems fit the
        budget (the array is the backend's, made read only so a later write into it raises instead
        of changing the output), else in a float WAV beside its destination."""
        pending = _Pending(path, "", samplerate, _channels(source), label, source_path, group, model_name, peak, replaced,
                           dtype=source.dtype)
        if source.dtype in (np.float32, np.float64) and self._held_bytes() + source.nbytes <= self._budget():
            source.flags.writeable = False
            pending.array = source
        else:
            pending.temp = O.temp_path_beside(O.final_path(path, self.save_format))
            with timing.stage(timing.ENCODE):
                sf.write(pending.temp, source, samplerate, subtype=_float_subtype(source.dtype), format="WAV")
        self._held.append(pending)
        return O.final_path(path, self.save_format)

    def _held_bytes(self) -> int:
        return sum(p.array.nbytes for p in self._held if p.array is not None)

    def _budget(self) -> int:
        if self._hold_budget is None:
            self._hold_budget = hold_budget_bytes()
        return self._hold_budget

    def _release_held(self) -> None:
        held, self._held = self._held, []
        for p in held:
            _release(p)

    def _finish(self, blocks: Iterator[np.ndarray], samplerate: int, channels: int, report: LevelReport, gain: float,
                *, dtype, limiter: bool, label: str, source_path: str, group: str, model_name: str) -> str | None:
        """Stream ``blocks`` through the gain and the limiter into the final file. ``dtype`` is the
        float type the blocks come in (the gained peak is rounded the way the blocks are)."""
        report.normalize_gain = gain
        lim = None
        if limiter:
            lim = L.Limiter(samplerate, self.levels.ceiling_db, true_peak=self.levels.true_peak, channels=channels)
            if not lim.true_peak and _gained_peak(report.peak, gain, dtype) <= lim.threshold:
                # the gained signal cannot reach the ceiling, so the limiter would hand every block
                # back exactly as it came (its contract) and report no reduction: it is not run, and
                # the report reads as that of a limiter that never engaged
                lim = None
        stream = _shaped(blocks, gain, lim)
        should_stop = getattr(self.reporter, "check_cancelled", None)
        result = O.write_output(report.path, stream, samplerate, channels=channels, save_format=self.save_format,
                                wav_subtype=self.wav_subtype, mp3_bit_set=self.mp3_bit_set,
                                flac_compression=self.flac_compression, policy=self.policy,
                                should_stop=(lambda: _cancelled(should_stop)) if should_stop else None,
                                tags=self.tags_for(source_path, label))
        if lim is not None:
            report.limiter_reduction_db = lim.max_reduction_db
            report.stats = lim.stats
        report.written_as = result.path
        report.written_peak = result.peak
        report.clipped = result.clipped
        self._reports.append(report)
        self._note_policy()
        if result.note:
            self._say(result.note + "\n")
        if result.clipped and result.path is not None:
            # the format clipped the peaks (the only place UVR lets a signal clip, and never silently: the
            # Process Log always has it, the console in Verbose Mode)
            self._say_detail(O.clipping_note(result.path, result.peak_db, self.save_format, self.wav_subtype, name=label) + "\n")
        self._note_tags(result, source_path)
        if result.path is not None:
            self._record(result.path, label, source_path, group, model_name)
            self._write_alternate(result.path, label, source_path, gain, limiter)
        return result.path

    def _record(self, path: str, label: str, source_path: str, group: str, model_name: str) -> None:
        self.written.append(path)
        self.outputs.add(StemOutput(source_path=source_path, stem=label, path=path, group=group, model_name=model_name))

    def _note_policy(self) -> None:
        """Tell the console what the conflict policy decided since the last time."""
        told = getattr(self, "_told_events", 0)
        for event in self.policy.events[told:]:
            if event.own or event.decision == O.Decision.REPLACE and not self.show_details:
                continue
            self._say(self.policy.describe(event) + "\n")
        self._told_events = len(self.policy.events)

    # ------------------------------------------------------------------ what the user reads
    def _tell(self, reports: list[LevelReport]) -> None:
        written = [r for r in reports if (r.written_as is not None or r.path == "") and r.levels_applied]
        if not written:
            return
        if not self.levels.active:
            if self.show_details and any(r.replaced for r in written):
                self._say(f"Levels: {sum(r.replaced for r in written)} invalid sample(s) silenced\n")
            return
        lines = []
        reduction = max(r.limiter_reduction_db for r in written)
        # The levels were asked for, so with Verbose Mode off the console stays quiet about them.
        # The Process Log has them either way.
        summary = []
        if self.levels.normalize:
            summary.append(f"Normalized output to {self.levels.target_db:.1f} dBFS")
        if self.levels.limiter and reduction > 0.005:
            summary.append(f"Limiter applied at {self.levels.ceiling_db:.1f} dB")
        lines.extend(f"{line}\n" for line in summary)
        peak = max(r.peak for r in written)
        parts = [f"peak {L.gain_to_db(peak):+.1f} dBFS"]
        if self.levels.normalize:
            gains = {round(r.normalize_gain_db, 2) for r in written}
            mode = "linked" if self.levels.linked else "per stem"
            parts.append(f"normalize {min(gains):+.1f} dB" + (f" to {max(gains):+.1f} dB" if len(gains) > 1 else "") + f" ({mode})")
        if self.levels.limiter:
            parts.append(f"limiter {-reduction:.1f} dB at a ceiling of {self.levels.ceiling_db:.1f} dB"
                         + (" (true peak)" if self.levels.true_peak else ""))
        replaced = sum(r.replaced for r in written)
        if replaced:
            parts.append(f"{replaced} invalid sample(s) silenced")
        lines.append("Levels: " + ", ".join(parts) + "\n")
        for r in written:
            if r.stats is not None and r.stats.max_reduction_db > 0.0:
                lines.append(f"Limiter {os.path.basename(r.written_as or r.path)}: {r.stats.line()}\n")
        if self.show_details:
            for line in lines:
                self._say(line)
        else:
            from uvr6.inference import process_log

            for line in lines:
                process_log.LOG.line(line)
        for r in written:
            log.debug("levels %s: peak %.2f dBFS, normalize %+.2f dB, limiter %.2f dB, replaced %d",
                      os.path.basename(r.written_as or r.path), r.peak_db, r.normalize_gain_db, -r.limiter_reduction_db, r.replaced)

    def _say_detail(self, text: str) -> None:
        """A technical note (a format that clipped): the Process Log always gets it, the console in Verbose
        Mode only (with Verbose Mode off the console stays as simple as UVR5's). A
        reporter without a ``verbose`` attribute shows it."""
        try:
            from uvr6.inference import process_log

            process_log.LOG.line(str(text).rstrip("\n"))
        except Exception:  # noqa: BLE001 (the log is never a reason to stop a run)
            pass
        if self.reporter is not None and getattr(self.reporter, "verbose", True):
            self._say(text)

    def _say(self, text: str) -> None:
        if self.reporter is not None:
            note = getattr(self.reporter, "note", None)
            if note is not None:
                note(text)       # on its own line, after the save line it interrupts
            else:
                self.reporter.write_to_console(text, "")


def _channels(source: np.ndarray) -> int:
    a = np.asarray(source)
    return 1 if a.ndim == 1 else int(a.shape[1])


def _cancelled(check) -> bool:
    try:
        check()
    except Exception:
        return True
    return False


def _gained_peak(peak: float, gain: float, dtype) -> float:
    """The largest absolute sample ``apply_gain`` leaves: the peak times the gain, rounded the way
    the samples are (one multiplication in the array's float type, float32 for anything else).
    Rounding to nearest is monotonic, so no gained sample is larger in magnitude than this."""
    dt = np.dtype(dtype)
    if not np.issubdtype(dt, np.floating):
        dt = np.dtype(np.float32)
    if gain == 1.0:
        return float(peak)
    return float(dt.type(peak) * dt.type(gain))


def _release(p: _Pending) -> None:
    """A pending stem is done with (written, or the run stopped): its parking file goes, its hold
    on the array goes."""
    p.array = None
    if p.temp:
        O.remove_quietly(p.temp)
        p.temp = ""


def _held_blocks(p: _Pending) -> Iterator[np.ndarray]:
    """The blocks of a pending stem: from the array it holds, or from its parking file."""
    if p.array is not None:
        return _contiguous_blocks(p.array)
    return _read_blocks(p.temp)


def _write_intermediate(path: str, source: np.ndarray, samplerate: int, subtype: str) -> None:
    """An intermediate stem (a model's output inside an ensemble) written as it is, the way
    ``write_audio`` writes it (libsndfile, the WAV type of the settings), but streamed in
    contiguous blocks: ``sf.write`` of the whole array first gathers the strided view the backend
    handed over into a contiguous copy of the whole stem (60 MB per three minute stem), the
    blocks are half a megabyte each. The same encoder, the same bytes."""
    if not path.lower().endswith(".wav"):
        write_audio(path, source, samplerate, subtype=subtype)
        return
    a = np.asarray(source)
    with timing.stage(timing.ENCODE):
        with sf.SoundFile(path, "w", int(samplerate), _channels(a), subtype=subtype, format="WAV") as out:
            for block in _contiguous_blocks(a):
                out.write(block)


def _read_blocks(path: str, block_frames: int = BLOCK_FRAMES) -> Iterator[np.ndarray]:
    """The parking file, block by block, in the float type it was written in."""
    with sf.SoundFile(path) as source:
        dtype = "float64" if source.subtype == "DOUBLE" else "float32"
        for block in source.blocks(blocksize=block_frames, always_2d=True, dtype=dtype):
            yield block


def _contiguous_blocks(source: np.ndarray, block_frames: int = BLOCK_FRAMES) -> Iterator[np.ndarray]:
    """``L.blocks_of`` with every block C contiguous. The backends hand over ``source.T``, a strided
    view of their (channels, frames) array; soundfile gathers each such block into contiguous
    memory before it writes, the slow way (an inner loop of two elements per frame), and the
    writer's own peak pass reads the strided block too. Copying each block column by column is
    the same gather done once, the fast way (each column is a contiguous run of the backend's
    array). A contiguous source streams as views, nothing copied. The samples are copied, never
    computed with."""
    a = np.asarray(source)
    if a.ndim == 1:
        a = a[:, None]
    if a.flags.c_contiguous:
        yield from L.blocks_of(a, block_frames)
        return
    for block in L.blocks_of(a, block_frames):
        out = np.empty(block.shape, dtype=block.dtype)
        for channel in range(block.shape[1]):
            out[:, channel] = block[:, channel]
        yield out


def _shaped(blocks: Iterator[np.ndarray], gain: float, limiter: L.Limiter | None) -> Iterator[np.ndarray]:
    """The blocks through the gain, then the limiter (aligned, the delay taken out). The time each
    block takes to come out is the levels' time, the writer's own is timed by the writer."""
    if gain != 1.0:
        blocks = (L.apply_gain(block, gain) for block in blocks)
    if limiter is not None:
        blocks = L.limit_stream(blocks, limiter)
    if gain == 1.0 and limiter is None:
        yield from blocks
        return
    it = iter(blocks)
    first = True
    while True:
        with timing.stage(timing.LEVELS, call=first):     # one levels call per file, many blocks
            try:
                block = next(it)
            except StopIteration:
                return
        first = False
        yield block


__all__ = ["LevelSettings", "LevelReport", "OutputFinisher", "BLOCK_FRAMES", "HOLD_BUDGET_BYTES", "hold_budget_bytes"]
