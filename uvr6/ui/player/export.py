"""Export Mix: the mix the Finished Results player plays, written to a file.

``MixSnapshot`` is the mix as it stands when the user clicks: every stem's
gain, pan, mute and solo, the master gain, the limiter and its ceiling.
``render_mix`` plays that snapshot through a mixer and an output stage of
its own, block by block, into the file through ``uvr6.audio.output`` (the
same writer every stem goes through: WAV, FLAC or MP3, a temporary file
beside the destination moved into place when complete, never over one
of the mix's own stems). Nothing of the player's own mixer is touched,
so a slider moved during the export changes nothing in the file, and
the stems the job wrote are only read. The limiter's look ahead is taken
out of the file: it starts with the first frame of the mix and ends with
the last, limited, the same length as the stems.

Overload is never hidden. ``measure_mix`` reads the mix once without
the limiter and reports its peak; with the limiter off and the mix past
full scale, the worker stops and asks the window before it writes
anything (``overload`` signal, ``answer``): enable the limiter for this
export, export as it is, or cancel. Exporting as it is means a clipped
file for PCM WAV and FLAC (those formats hold nothing above full scale)
and an unclipped one for a 32 or 64 bit float WAV or an MP3, which keep
the headroom (``keeps_headroom``: the MP3 encoder is fed the float
samples as they are). The dialog says which.

``render_blend`` writes one stem at a De-mudder amount (the blend of the
saved instrumental and the one kept from before the De-mudder)
in the saved stem's own format, beside it, under a
name of its own.

``MixExportWorker`` runs that on a QThread with progress, a cancel that
removes the partial file, and the result as signals for the window.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field

import soundfile as sf
from PySide6.QtCore import QThread, Signal

from uvr6 import constants as c
from uvr6.audio import output as O
from uvr6.audio.io import find_ffmpeg
from uvr6.audio.levels import FULL_SCALE, gain_to_db
from uvr6.inference.outputs import StemOutput
from uvr6.inference.progress import CancelledError
from uvr6.ui.i18n import tr
from uvr6.ui.player.mixer import StemMixer, build_mixer
from uvr6.ui.player.output_stage import OutputStage

log = logging.getLogger(__name__)

BLOCK_FRAMES = 1 << 16
MIX_SUFFIX = "(UVR Mix)"
FORMATS = (c.WAV, c.FLAC, c.MP3)
EXTENSIONS = O.EXTENSIONS
MEASURE_SHARE = 0.25        # the share of the progress bar the measuring pass takes

# answers to the overload question
EXPORT_LIMITED = "limit"
EXPORT_AS_IS = "as_is"
EXPORT_CANCEL = "cancel"


@dataclass
class MixSnapshot:
    """The mix as the user hears it, frozen for an export."""
    gains: list[float] = field(default_factory=list)
    pans: list[float] = field(default_factory=list)
    mutes: list[bool] = field(default_factory=list)
    solos: list[bool] = field(default_factory=list)
    master_gain: float = 1.0
    limiter: bool = False
    ceiling_db: float = 0.0
    true_peak: bool = False
    paths: list[str] = field(default_factory=list)     # the file of every stem heard, in the order above
    amounts: list[float] = field(default_factory=list)  # the De-mudder amount of every stem (1.0: as saved)

    @classmethod
    def of(cls, mixer: StemMixer, limiter: bool = False, ceiling_db: float = 0.0, true_peak: bool = False) -> "MixSnapshot":
        return cls(gains=[t.gain for t in mixer.tracks], pans=[t.pan for t in mixer.tracks],
                   mutes=[t.muted for t in mixer.tracks], solos=[t.solo for t in mixer.tracks],
                   master_gain=float(mixer.master_gain), limiter=bool(limiter), ceiling_db=float(ceiling_db),
                   true_peak=bool(true_peak), paths=[t.path for t in mixer.tracks],
                   amounts=[float(getattr(t, "amount", 1.0)) for t in mixer.tracks])

    def missing(self, mixer: StemMixer) -> list[str]:
        """The stems of the snapshot that ``mixer`` could not open (a file moved or deleted since)."""
        opened = {t.path for t in mixer.tracks}
        return [path for path in self.paths if path not in opened]

    def apply(self, mixer: StemMixer) -> None:
        """Every stem gets its own mix, found by its file. A stem the snapshot does not know was not
        heard (it could not be opened when the window loaded) and stays silent. A snapshot without
        paths, or with a file twice, is applied in order."""
        if self.paths and len(set(self.paths)) == len(self.paths):
            where = {path: i for i, path in enumerate(self.paths)}
            for index, track in enumerate(mixer.tracks):
                i = where.get(track.path)
                if i is None:
                    mixer.set_muted(index, True)
                    continue
                self._apply_one(mixer, index, i)
        else:
            for i in range(len(mixer.tracks)):
                self._apply_one(mixer, i, i)
        mixer.master_gain = float(self.master_gain)

    def _apply_one(self, mixer: StemMixer, index: int, i: int) -> None:
        """The snapshot's stem ``i`` onto the mixer's track ``index``."""
        if i < len(self.gains):
            mixer.set_gain(index, self.gains[i])
        if i < len(self.pans):
            mixer.set_pan(index, self.pans[i])
        if i < len(self.mutes):
            mixer.set_muted(index, self.mutes[i])
        if i < len(self.solos):
            mixer.set_solo(index, self.solos[i])
        if i < len(self.amounts):
            mixer.set_amount(index, self.amounts[i])


@dataclass
class ExportResult:
    path: str
    frames: int
    samplerate: int
    peak: float                 # of the unlimited mix
    max_reduction_db: float     # the limiter's deepest reduction (0 without one)
    clipped: bool = False       # the file holds a hard clipped mix (over full scale, limiter off, integer format)
    headroom: bool = False      # the file holds samples above full scale (a float WAV)
    renamed: bool = False       # Keep Both: the file got a different name from the one asked for

    @property
    def seconds(self) -> float:
        return self.frames / float(self.samplerate) if self.samplerate else 0.0

    @property
    def peak_db(self) -> float:
        return gain_to_db(self.peak)


class ExportCancelled(Exception):
    pass


def export_formats() -> tuple[str, ...]:
    """WAV and FLAC always, MP3 when FFmpeg is there to make it."""
    return FORMATS if find_ffmpeg() else (c.WAV, c.FLAC)


def mix_name(source_path: str, save_format: str) -> str:
    """``Song Name (UVR Mix).wav`` for the source the stems came from."""
    base = os.path.splitext(os.path.basename(source_path))[0] or "mix"
    return f"{base} {MIX_SUFFIX}{EXTENSIONS.get(save_format, '.wav')}"


def unique_path(path: str) -> str:
    """``path``, or the first free ``name_2.ext``, ``name_3.ext`` (UVR's own Keep Both naming)."""
    return O.unique_path(path)


def wav_subtype_for(wav_type_set: str, save_format: str) -> str:
    """The soundfile subtype for the user's WAV type, within what the format can hold."""
    if save_format == c.FLAC:
        return "PCM_24" if wav_type_set in ("32-bit Float", "64-bit Float", "PCM_32") else (wav_type_set if wav_type_set in ("PCM_16", "PCM_24") else "PCM_24")
    if wav_type_set == "32-bit Float":
        return "FLOAT"
    if wav_type_set == "64-bit Float":
        return "DOUBLE"
    return wav_type_set if wav_type_set in ("PCM_U8", "PCM_16", "PCM_24", "PCM_32") else "PCM_16"


def keeps_headroom(wav_type_set: str, save_format: str) -> bool:
    """Whether the file format keeps samples above full scale: a 32 or 64 bit float WAV does, and
    so does MP3 (the mix goes into the encoder as float, unclipped; what the decoded file plays at
    is the decoder's and the output device's business). Integer PCM and FLAC clip at full scale."""
    return O.holds_headroom(save_format, wav_subtype_for(wav_type_set, save_format))


def _sources_of(outputs: list[StemOutput]) -> set[str]:
    inputs = {os.path.abspath(r.path) for o in outputs for r in (getattr(o, "references", None) or [])}
    return {os.path.abspath(o.path) for o in outputs} | {os.path.abspath(o.source_path) for o in outputs if o.source_path} | inputs


def _open_mixer(outputs: list[StemOutput], snapshot: MixSnapshot) -> StemMixer:
    # an input the user unmuted is in the mix they heard. One that rested muted is not opened at all: it is
    # not decoded again, and it may be gone by now without the export minding
    inputs = {r.path for o in outputs for r in (getattr(o, "references", None) or [])}
    heard = set()
    soloing = any(snapshot.solos)
    for i, path in enumerate(snapshot.paths):
        if path in inputs:
            muted = i < len(snapshot.mutes) and snapshot.mutes[i]
            solo = i < len(snapshot.solos) and snapshot.solos[i]
            gain = snapshot.gains[i] if i < len(snapshot.gains) else 1.0
            if gain > 0 and not muted and (solo or not soloing):
                heard.add(path)
    mixer = build_mixer(outputs, with_references=bool(heard))
    if not mixer.tracks or mixer.frames == 0:
        mixer.close()
        raise ValueError("nothing to export")
    # a stem that was heard and is gone now: the mix would come out without it, so nothing is written
    missing = [path for path in snapshot.missing(mixer) if path not in inputs or path in heard]
    if missing:
        mixer.close()
        raise ValueError(tr("this stem file is missing or cannot be read: {0}").format(
            ", ".join(os.path.basename(path) for path in missing)))
    snapshot.apply(mixer)
    return mixer


def measure_mix(outputs: list[StemOutput], snapshot: MixSnapshot, progress=None, should_stop=None,
                block_frames: int = BLOCK_FRAMES, mixer: StemMixer | None = None) -> float:
    """The sample peak of the mix as ``snapshot`` has it, before any limiter or clamp (linear)."""
    own = mixer is None
    mixer = mixer if mixer is not None else _open_mixer(outputs, snapshot)
    peak = 0.0
    total = max(1, mixer.frames)
    try:
        mixer.seek(0)
        while not mixer.at_end:
            if should_stop is not None and should_stop():
                raise ExportCancelled()
            block = mixer.read(block_frames)
            if block.shape[0] == 0:
                break
            peak = max(peak, float(abs(block).max()))
            if progress is not None:
                progress(min(1.0, mixer.position / float(total)))
    finally:
        if own:
            mixer.close()
    return peak


def mix_source(outputs: list[StemOutput]) -> str:
    """The track the stems came from (the first source among them), for the mix's name and tags."""
    for output in outputs:
        if output.source_path:
            return output.source_path
    return ""


def mix_tags(outputs: list[StemOutput], preserve: bool = True):
    """The source's tags for the mix file, titled "Song Name (UVR Mix)"; None with the setting off."""
    if not preserve:
        return None
    source = mix_source(outputs)
    if not source:
        return None
    from uvr6.audio import metadata as M

    return M.output_tags(source, "UVR Mix")


def render_mix(outputs: list[StemOutput], snapshot: MixSnapshot, path: str, save_format: str = c.WAV,
               wav_type_set: str = "PCM_16", mp3_bit_set: str = "320k", flac_compression=O.FLAC_DEFAULT_LEVEL,
               progress=None, should_stop=None, block_frames: int = BLOCK_FRAMES,
               policy: O.OutputPolicy | None = None, mixer: StemMixer | None = None, tags=None) -> ExportResult:
    """Write the mix of ``outputs`` as ``snapshot`` has it to ``path`` (a .wav, .flac or .mp3 name).

    ``progress`` is called with a fraction, ``should_stop`` is asked between blocks: a True answer
    stops the export, removes the partial file and raises ExportCancelled. The sources are never
    written to: an export aimed at one of them is refused. With the limiter off, a float WAV and
    an MP3 keep whatever passes full scale (``keeps_headroom``) and the integer formats clip it
    (the formats' own limit, and the only clipping on the way to a file)."""
    sources = _sources_of(outputs)
    if os.path.abspath(path) in sources or os.path.abspath(O.final_path(path, save_format)) in sources:
        raise ValueError("the mix cannot be written over one of its own stems")
    own = mixer is None
    mixer = mixer if mixer is not None else _open_mixer(outputs, snapshot)
    headroom = keeps_headroom(wav_type_set, save_format) and not snapshot.limiter
    stage = OutputStage(mixer.samplerate, mixer.channels, snapshot.limiter, snapshot.ceiling_db, snapshot.true_peak,
                        clamp=not headroom)
    total = mixer.frames
    state = {"peak": 0.0, "written": 0}

    def blocks():
        skip = stage.latency        # the limiter's look ahead: the file starts with the first frame of the mix
        mixer.seek(0)
        while not mixer.at_end:
            if should_stop is not None and should_stop():
                raise ExportCancelled()
            block = mixer.read(block_frames)
            if block.shape[0] == 0:
                break
            shaped = stage.process(block)
            state["peak"] = max(state["peak"], stage.peak)
            if skip:
                drop = min(skip, shaped.shape[0])
                shaped = shaped[drop:]
                skip -= drop
            if shaped.shape[0]:
                state["written"] += shaped.shape[0]
                yield shaped
            if progress is not None:
                progress(min(1.0, mixer.position / float(total)))
        tail = stage.flush()
        if skip:
            tail = tail[min(skip, tail.shape[0]):]
        tail = tail[: max(0, total - state["written"])]
        if tail.shape[0]:
            state["written"] += tail.shape[0]
            yield tail

    try:
        result = O.write_output(path, blocks(), mixer.samplerate, channels=mixer.channels, save_format=save_format,
                                wav_subtype=wav_subtype_for(wav_type_set, save_format), mp3_bit_set=mp3_bit_set,
                                flac_compression=flac_compression, policy=policy, tags=tags)
    except CancelledError as e:
        raise ExportCancelled() from e
    finally:
        if own:
            mixer.close()
    if result.path is None:
        raise ExportCancelled()
    if progress is not None:
        progress(1.0)
    peak = state["peak"]
    over = peak > FULL_SCALE and not snapshot.limiter
    return ExportResult(path=result.path, frames=state["written"], samplerate=mixer.samplerate, peak=peak,
                        max_reduction_db=stage.max_reduction_db, clipped=over and not headroom, headroom=over and headroom,
                        renamed=result.renamed)


BLEND_SUFFIX = "(De-mudder {0}%)"
NO_DEMUD_SUFFIX = "(No De-mudder)"


def amount_percent(amount: float) -> int:
    """The De-mudder amount as the slider shows it, a whole percent."""
    return int(round(min(max(float(amount), 0.0), 1.0) * 100))


def blend_name(stem_path: str, amount: float) -> str:
    """``<saved stem>_(De-mudder 60%).<ext>`` beside the saved stem (``(No De-mudder)`` at 0)."""
    base, ext = os.path.splitext(stem_path)
    percent = amount_percent(amount)
    suffix = NO_DEMUD_SUFFIX if percent == 0 else BLEND_SUFFIX.format(percent)
    return f"{base}_{suffix}{ext}"


def stem_format(path: str, mp3_bit_set: str = "320k") -> tuple[str, str]:
    """(save format, WAV type) that write a file like the saved stem at ``path``: its extension's
    format, and for WAV and FLAC its own sample type."""
    ext = os.path.splitext(path)[1].lower()
    save_format = next((f for f, e in EXTENSIONS.items() if e == ext), c.WAV)
    if save_format == c.MP3:
        return save_format, "PCM_16"
    try:
        subtype = sf.info(path).subtype
    except Exception:  # noqa: BLE001 (an unreadable file fails later, when it is read)
        subtype = "PCM_16"
    wav_type = {"FLOAT": "32-bit Float", "DOUBLE": "64-bit Float"}.get(subtype, subtype)
    return save_format, wav_type


def render_blend(output: StemOutput, amount: float, path: str, mp3_bit_set: str = "320k",
                 flac_compression=O.FLAC_DEFAULT_LEVEL, tags=None, progress=None) -> ExportResult:
    """Write ``output`` at the De-mudder ``amount``: ``amount * saved + (1 - amount) * kept``, the
    same blend the player plays, in the saved stem's format (an MP3 at ``mp3_bit_set``). No gain,
    no limiter: both files went through the same ones when the run wrote them, and a blend of the
    two never goes past the louder. The saved stem and the kept one are only read."""
    alternate = getattr(output, "alternate_path", "") or ""
    if not alternate or not os.path.isfile(alternate):
        raise ValueError(tr("the version without the De-mudder is no longer available"))
    save_format, wav_type = stem_format(output.path, mp3_bit_set)
    snapshot = MixSnapshot(gains=[1.0], pans=[0.0], mutes=[False], solos=[False], paths=[output.path],
                           amounts=[float(amount)])
    mixer = build_mixer([output])
    try:
        if not mixer.tracks or mixer.tracks[0].partner is None:
            raise ValueError(tr("the version without the De-mudder is no longer available"))
        snapshot.apply(mixer)
        return render_mix([output], snapshot, path, save_format, wav_type, mp3_bit_set, flac_compression,
                          progress=progress, mixer=mixer, tags=tags)
    finally:
        mixer.close()


class MixExportWorker(QThread):
    """``measure_mix`` then ``render_mix`` on a thread of its own, reporting to the window.

    With the limiter off and the mix past full scale, ``overload`` is emitted with the peak in
    dBFS and the thread waits for ``answer``: EXPORT_LIMITED turns the snapshot's limiter on for
    this export, EXPORT_AS_IS writes the mix as it is, EXPORT_CANCEL stops. The window answers
    from its dialog; a worker nobody answers is cancelled by ``cancel``."""

    progress = Signal(float)
    overload = Signal(float)        # the unlimited mix's peak, dBFS, past full scale with the limiter off
    finished_ok = Signal(object)    # ExportResult
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, outputs: list[StemOutput], snapshot: MixSnapshot, path: str, save_format: str,
                 wav_type_set: str, mp3_bit_set: str, flac_compression=O.FLAC_DEFAULT_LEVEL, parent=None,
                 policy: O.OutputPolicy | None = None, ask_on_overload: bool = True, preserve_metadata: bool = True):
        super().__init__(parent)
        self.outputs = list(outputs)
        self.preserve_metadata = bool(preserve_metadata)
        self.snapshot = snapshot
        self.path = path
        self.save_format = save_format
        self.wav_type_set = wav_type_set
        self.mp3_bit_set = mp3_bit_set
        self.flac_compression = flac_compression
        self.policy = policy
        self.ask_on_overload = ask_on_overload
        self._stop = False
        self._answer: str | None = None
        self._answered = threading.Event()
        self.result: ExportResult | None = None
        self.measured_peak: float | None = None

    def cancel(self) -> None:
        self._stop = True
        self._answered.set()

    def answer(self, decision: str) -> None:
        """The window's answer to ``overload``."""
        self._answer = decision
        self._answered.set()

    def _stopped(self) -> bool:
        return self._stop

    def run(self) -> None:
        started = time.perf_counter()
        try:
            mixer = _open_mixer(self.outputs, self.snapshot)
            try:
                measure = not self.snapshot.limiter
                if measure:
                    peak = measure_mix(self.outputs, self.snapshot, progress=lambda f: self.progress.emit(f * MEASURE_SHARE),
                                       should_stop=self._stopped, mixer=mixer)
                    self.measured_peak = peak
                    if peak > FULL_SCALE and self.ask_on_overload:
                        self._answered.clear()
                        self.overload.emit(gain_to_db(peak))
                        self._answered.wait()
                        if self._stop or self._answer in (None, EXPORT_CANCEL):
                            raise ExportCancelled()
                        if self._answer == EXPORT_LIMITED:
                            self.snapshot.limiter = True
                    share = MEASURE_SHARE
                else:
                    share = 0.0
                self.result = render_mix(self.outputs, self.snapshot, self.path, self.save_format, self.wav_type_set,
                                         self.mp3_bit_set, self.flac_compression,
                                         progress=lambda f: self.progress.emit(share + f * (1.0 - share)),
                                         should_stop=self._stopped, policy=self.policy, mixer=mixer,
                                         tags=mix_tags(self.outputs, self.preserve_metadata))
            finally:
                mixer.close()
        except ExportCancelled:
            log.info("mix export cancelled after %.1f s", time.perf_counter() - started)
            self.cancelled.emit()
        except Exception as e:
            log.warning("mix export failed: %s", e)
            self.failed.emit(f"{e}")
        else:
            r = self.result
            log.info("mix exported in %.1f s: %s (%.1f s of audio, peak %+.1f dBFS, limiter %.1f dB at %+.1f dB%s)",
                     time.perf_counter() - started, r.path, r.seconds, gain_to_db(r.peak), -r.max_reduction_db,
                     self.snapshot.ceiling_db if self.snapshot.limiter else 0.0,
                     ", clipped" if r.clipped else (", headroom kept" if r.headroom else ""))
            self.finished_ok.emit(r)


__all__ = ["MixSnapshot", "ExportResult", "ExportCancelled", "MixExportWorker", "render_mix", "measure_mix",
           "export_formats", "mix_name", "mix_source", "mix_tags", "unique_path", "wav_subtype_for", "keeps_headroom", "MIX_SUFFIX", "FORMATS",
           "EXTENSIONS", "render_blend", "blend_name", "stem_format", "amount_percent", "EXPORT_LIMITED", "EXPORT_AS_IS", "EXPORT_CANCEL", "MEASURE_SHARE"]
