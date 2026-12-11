"""Playback for the Finished Results player.

PlaybackEngine wraps a QAudioSink in pull mode. The sink reads from a
QIODevice whose readData asks the StemMixer for the next block, so the
mixer position is the only timeline: the UI seeks the mixer, the sink
pulls from wherever the mixer is. All mixing rules live in mixer.py, this
module only moves bytes and reports state.

Qt's audio backends pull from the device on a timer in the thread that
owns the sink. PlaybackController gives the engine a thread of its own:
the engine, its timers, the pull device and the sink all live on the
audio thread, the window talks to them through queued signals and hears
back the same way, so a GUI thread busy with painting, resizing, a menu
or the banner never starves the speaker. The controller keeps a mirror of
the state and the position for the window to read at once, and a seek is
reflected in that mirror before the audio thread confirms it.

The engine itself has no thread of its own and can run wherever it is
created.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QIODevice, QMetaObject, QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

from uvr6.ui.i18n import tr
from uvr6.ui.player.mixer import StemMixer
from uvr6.ui.player.output_stage import OutputStage

log = logging.getLogger(__name__)

# the players' own preferences, kept in step with the settings by the main window (the input range
# editor has no settings of its own): "audible_scrub", the sound follows a drag on a waveform
PLAYER_PREFS = {"audible_scrub": False}


def audible_scrub() -> bool:
    return bool(PLAYER_PREFS.get("audible_scrub"))


STOPPED = "stopped"
PLAYING = "playing"
PAUSED = "paused"

POSITION_INTERVAL_MS = 33          # about 30 Hz
BUFFER_SECONDS = 0.2               # what the sink keeps queued ahead of the speaker
DRAIN_MARGIN_MS = 60               # extra wait after the last block before reporting finished


def _name(value) -> str:
    """Enum name of a QtAudio.State or QtAudio.Error (Qt 6.7 renamed the namespace, names are stable)."""
    return getattr(value, "name", str(value))


class MixerDevice(QIODevice):
    """Pull source for QAudioSink: interleaved stereo blocks from the mixer, through the output stage."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.mixer: StemMixer | None = None
        self.stage: OutputStage | None = None
        self.bytes_per_frame = 8
        self._int16 = False
        self._flushed = False

    def set_mixer(self, mixer: StemMixer | None) -> None:
        self.mixer = mixer
        self._flushed = False

    def set_stage(self, stage: OutputStage | None) -> None:
        self.stage = stage
        self._flushed = False

    def restart(self) -> None:
        """The timeline moved (a seek, a start): the stage starts over, the tail is still to come."""
        if self.stage is not None:
            self.stage.reset()
        self._flushed = False

    def set_format(self, fmt: QAudioFormat) -> None:
        self._int16 = fmt.sampleFormat() == QAudioFormat.SampleFormat.Int16
        self.bytes_per_frame = max(fmt.bytesPerFrame(), 1)

    def readData(self, maxlen: int) -> bytes:  # noqa: N802 (Qt name)
        if self.mixer is None:
            return b""
        frames = int(maxlen) // self.bytes_per_frame
        if frames <= 0:
            return b""
        block = self.mixer.read(frames)
        if block.shape[0] == 0:
            if self.stage is None or self._flushed:
                return b""
            self._flushed = True
            block = self.stage.flush()      # the frames the limiter still holds, once
            if block.shape[0] == 0:
                return b""
        elif self.stage is not None:
            block = self.stage.process(block)
        if self._int16:
            return (np.clip(block, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        return np.ascontiguousarray(block, dtype=np.float32).tobytes()

    def writeData(self, data) -> int:  # noqa: N802 (Qt name)
        return 0

    def bytesAvailable(self) -> int:  # noqa: N802 (Qt name)
        remaining = 0
        if self.mixer is not None:
            remaining = max(self.mixer.frames - self.mixer.position, 0) * self.bytes_per_frame
            if self.stage is not None and not self._flushed:
                remaining += self.stage.latency * self.bytes_per_frame
        return remaining + super().bytesAvailable()

    def isSequential(self) -> bool:  # noqa: N802 (Qt name)
        return True


def default_output_device():
    return QMediaDevices.defaultAudioOutput()


def choose_format(device, samplerate: int, channels: int = 2) -> QAudioFormat:
    """Float if the device takes it, else Int16. Either way at the mixer's rate."""
    fmt = QAudioFormat()
    fmt.setSampleRate(int(samplerate))
    fmt.setChannelCount(int(channels))
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
    if device is None or device.isNull() or device.isFormatSupported(fmt):
        return fmt
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    if not device.isFormatSupported(fmt):
        log.warning("audio device %s reports no support for %d Hz stereo, trying Int16 anyway",
                    device.description(), samplerate)
    return fmt


class PlaybackEngine(QObject):
    """Plays a StemMixer through the default output device.

    Signals carry everything the window needs: the position (frames) at
    about 30 Hz while playing, state changes as "playing", "paused" or
    "stopped", finished when the mix runs out, and error text.
    """

    position_changed = Signal(int)
    position_reported = Signal(int, int)   # frames, the epoch of the last timeline command (for a controller)
    peak_reported = Signal(float)          # the loudest sample of the unlimited mix since the last report
    state_changed = Signal(str)
    finished = Signal()
    error = Signal(str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._mixer: StemMixer | None = None
        self._sink: QAudioSink | None = None
        self._sink_key: tuple | None = None
        self._last_sink_state = None  # the sink state _check_sink acted on last
        self._device = MixerDevice(self)
        self._stage: OutputStage | None = None
        self._stage_settings = (False, 0.0, False)   # limiter on, ceiling dB, true peak
        self._floor = 0               # the frame of the last seek: the position never reports before it
        self._floor_wraps = 0         # the mixer's loop wraps at that seek (Practice: after a wrap the floor is gone)
        self._epoch = 0
        self._state = STOPPED
        self._timer = QTimer(self)
        self._timer.setInterval(POSITION_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)
        self._drain = QTimer(self)
        self._drain.setSingleShot(True)
        self._drain.timeout.connect(self._on_drained)

    # ------------------------------------------------------------------ queries
    @property
    def mixer(self) -> StemMixer | None:
        return self._mixer

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_available(self) -> bool:
        """False when the system has no audio output device right now."""
        return not default_output_device().isNull()

    @property
    def device_description(self) -> str:
        device = default_output_device()
        return "" if device.isNull() else device.description()

    @property
    def position(self) -> int:
        """Where the sound is: the mixer's position less what the output stage still holds (the
        limiter's look ahead), never before the last seek."""
        if self._mixer is None:
            return 0
        latency = self._stage.latency if self._stage is not None else 0
        floor = self._floor if getattr(self._mixer, "wraps", 0) == self._floor_wraps else 0
        return max(floor, self._mixer.position - latency)

    @property
    def stage(self) -> OutputStage | None:
        return self._stage

    @property
    def latency(self) -> int:
        return self._stage.latency if self._stage is not None else 0

    # ------------------------------------------------------------------ control
    @Slot(object)
    def load(self, mixer: StemMixer | None) -> None:
        """Bind a mixer (or None to release). Stops whatever was playing. Does not close the old mixer."""
        self._release_sink()
        self._set_state(STOPPED)
        self._mixer = mixer
        self._device.set_mixer(mixer)
        self._floor = 0
        if mixer is not None:
            mixer.seek(0)
            limiter, ceiling, true_peak = self._stage_settings
            self._stage = OutputStage(mixer.samplerate, mixer.channels, limiter, ceiling, true_peak)
        else:
            self._stage = None
        self._device.set_stage(self._stage)
        self.position_changed.emit(0)

    @Slot(bool, float, bool)
    def set_output_stage(self, limiter: bool, ceiling_db: float, true_peak: bool = False) -> None:
        """The limiter on or off, its ceiling, its detector: for this mixer and every one loaded after."""
        self._stage_settings = (bool(limiter), float(ceiling_db), bool(true_peak))
        if self._stage is not None:
            self._stage.configure(*self._stage_settings)

    @Slot()
    def play(self) -> None:
        if self._mixer is None or self._mixer.frames == 0 or self._state == PLAYING:
            return
        if self._state == PAUSED and self._sink is not None:
            self._sink.resume()
            self._timer.start()
            self._set_state(PLAYING)
            return
        if self._mixer.at_end:
            self._mixer.seek(0)
            self._floor = 0
        self._device.restart()
        if not self._start_sink():
            self._set_state(STOPPED)
            return
        self._timer.start()
        self._set_state(PLAYING)

    @Slot()
    def pause(self) -> None:
        if self._state != PLAYING or self._sink is None:
            return
        self._drain.stop()
        self._sink.suspend()
        self._timer.stop()
        self._set_state(PAUSED)
        self._emit_position()

    @Slot()
    def toggle(self) -> None:
        if self._state == PLAYING:
            self.pause()
        else:
            self.play()

    @Slot()
    def stop(self) -> None:
        """Stop and return to the start."""
        self._release_sink()
        if self._mixer is not None:
            self._mixer.seek(0)
        self._floor = 0
        self._device.restart()
        self._set_state(STOPPED)
        self._emit_position()

    @Slot(int)
    def seek(self, frame: int) -> None:
        if self._mixer is None:
            return
        self._drain.stop()
        if self._sink is not None:
            # The sink holds audio already read from the old position. Drop it so
            # the new position is heard at once instead of after the buffer drains.
            self._sink.stop()
        self._mixer.seek(frame)
        self._floor = self._mixer.position
        self._floor_wraps = getattr(self._mixer, "wraps", 0)
        self._device.restart()
        if self._state == PLAYING:
            if self._mixer.at_end:
                self._finish()
                return
            if not self._start_sink():
                self._set_state(STOPPED)
        elif self._state == PAUSED:
            self._release_sink()    # play() then starts fresh from the new position
        self._emit_position()

    @Slot(float)
    def set_master_gain(self, gain: float) -> None:
        if self._mixer is not None:
            self._mixer.master_gain = float(max(gain, 0.0))

    @Slot()
    def release(self) -> None:
        """Drop the sink and forget the mixer (the window is closing)."""
        self._release_sink()
        self._mixer = None
        self._device.set_mixer(None)
        self._set_state(STOPPED)

    # ------------------------------------------------------------------ sink plumbing
    def _start_sink(self) -> bool:
        device = default_output_device()
        if device.isNull():
            self.error.emit(tr("No audio output device"))
            return False
        fmt = choose_format(device, self._mixer.samplerate, self._mixer.channels)
        key = (bytes(device.id()), fmt.sampleRate(), fmt.channelCount(), _name(fmt.sampleFormat()))
        if self._sink is None or self._sink_key != key:
            self._release_sink()
            self._sink = QAudioSink(device, fmt, self)
            self._sink.setBufferSize(fmt.bytesForDuration(int(BUFFER_SECONDS * 1_000_000)))
            # PySide6 6.11 cannot convert QAudio::State for any Python receiver, a method or a
            # lambda alike ("Cannot call meta function slot(QAudio::State)"), so the state would
            # never arrive and a lost device would go unreported.
            # The signal only wakes a slot without arguments that reads the state itself, and
            # _tick reads it too, so nothing depends on PySide delivering the value.
            self._sink.stateChanged.connect(self._check_sink)
            self._last_sink_state = None
            self._sink_key = key
        self._device.set_format(fmt)
        if not self._device.isOpen():
            self._device.open(QIODevice.OpenModeFlag.ReadOnly | QIODevice.OpenModeFlag.Unbuffered)
        self._sink.start(self._device)
        if _name(self._sink.error()) != "NoError" or _name(self._sink.state()) == "StoppedState":
            self.error.emit(f"{tr('Could not open the audio output device')} ({device.description()})")
            self._release_sink()
            return False
        return True

    def _release_sink(self) -> None:
        self._timer.stop()
        self._drain.stop()
        if self._sink is not None:
            try:
                self._sink.stateChanged.disconnect(self._check_sink)
            except (RuntimeError, TypeError):
                pass
            self._sink.stop()
            self._sink.deleteLater()
            self._sink = None
            self._sink_key = None
        if self._device.isOpen():
            self._device.close()

    @Slot()
    def _check_sink(self) -> None:
        """Reads the sink's state and acts on a change (from the sink's signal and from _tick)."""
        if self._sink is None:
            return
        state = self._sink.state()
        if state == self._last_sink_state:
            return
        self._last_sink_state = state
        self._on_sink_state(state)

    def _on_sink_state(self, state) -> None:
        if self._sink is None or self._state != PLAYING:
            return
        name = _name(state)
        if name == "IdleState":
            if self._mixer is not None and self._mixer.at_end:
                # The device delivered its last block. Let the buffer play out, then stop.
                if not self._drain.isActive():
                    self._drain.start(self._drain_ms())
            elif _name(self._sink.error()) == "UnderrunError":
                log.debug("results player: audio underrun, the GUI thread was busy")
        elif name == "StoppedState" and _name(self._sink.error()) != "NoError":
            self.error.emit(f"{tr('Audio output stopped')} ({_name(self._sink.error())})")
            self._release_sink()
            self._set_state(STOPPED)

    def _drain_ms(self) -> int:
        if self._sink is None:
            return DRAIN_MARGIN_MS
        fmt = self._sink.format()
        if fmt.bytesPerFrame() == 0 or fmt.sampleRate() == 0:
            return DRAIN_MARGIN_MS
        buffered = self._sink.bufferSize() / float(fmt.bytesPerFrame() * fmt.sampleRate())
        return int(buffered * 1000) + DRAIN_MARGIN_MS

    def _on_drained(self) -> None:
        if self._state == PLAYING and self._mixer is not None and self._mixer.at_end:
            self._finish()

    def _finish(self) -> None:
        self._release_sink()
        if self._mixer is not None:
            self._mixer.seek(0)
        self._floor = 0
        self._device.restart()
        self._set_state(STOPPED)
        self._emit_position()
        self.finished.emit()

    def _tick(self) -> None:
        self._emit_position()
        self._check_sink()
        if self._sink is None:
            return
        # A backend that never reports Idle at the end of the source still finishes here.
        if self._mixer is not None and self._mixer.at_end and self._sink is not None and not self._drain.isActive():
            self._drain.start(self._drain_ms())

    def _emit_position(self) -> None:
        self.position_changed.emit(self.position)
        self.position_reported.emit(self.position, self._epoch)
        if self._stage is not None:
            self.peak_reported.emit(self._stage.take_peak())

    # --- the same commands with an epoch, for a controller on another thread: every position the
    # engine reports afterwards carries the epoch, so a report that left before a newer command
    # arrived can be told apart from one that came after it
    @Slot(object, int)
    def load_epoch(self, mixer: StemMixer | None, epoch: int) -> None:
        self._epoch = int(epoch)
        self.load(mixer)

    @Slot(int, int)
    def seek_epoch(self, frame: int, epoch: int) -> None:
        if int(epoch) < getattr(self, "latest_seek_epoch", int(epoch)):
            # a newer seek is already on its way: each seek stops and starts the sink, which is
            # slow on Windows, and a burst of them would play one after the other (a drag on the
            # waveform would sound late and echoey)
            return
        self._epoch = int(epoch)
        self.seek(frame)

    @Slot(int)
    def stop_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self.stop()

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.state_changed.emit(state)


class PlaybackController(QObject):
    """The window's handle on a PlaybackEngine that lives on its own thread.

    The same calls and signals as the engine. Commands are queued to the
    audio thread, reports come back queued to the thread of the controller.
    ``state`` and ``position`` are the last reports, except that ``seek``
    and ``load`` move the mirror at once so the window can draw the new
    position before the audio thread has caught up. ``shutdown`` releases
    the sink on the audio thread and joins the thread.
    """

    position_changed = Signal(int)
    peak_changed = Signal(float)           # the loudest sample of the unlimited mix since the last report
    state_changed = Signal(str)
    finished = Signal()
    error = Signal(str)

    _load_requested = Signal(object, int)
    _play_requested = Signal()
    _pause_requested = Signal()
    _toggle_requested = Signal()
    _stop_requested = Signal(int)
    _seek_requested = Signal(int, int)
    _gain_requested = Signal(float)
    _stage_requested = Signal(bool, float, bool)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._mixer: StemMixer | None = None
        self._state = STOPPED
        self._position = 0
        self._peak = 0.0
        self._epoch = 0
        self.limiter_on = False
        self.ceiling_db = 0.0
        self.true_peak = False
        self._thread = QThread()
        self._thread.setObjectName("uvr6-audio")
        self._engine = PlaybackEngine()
        self._engine.moveToThread(self._thread)
        self._load_requested.connect(self._engine.load_epoch)
        self._play_requested.connect(self._engine.play)
        self._pause_requested.connect(self._engine.pause)
        self._toggle_requested.connect(self._engine.toggle)
        self._stop_requested.connect(self._engine.stop_epoch)
        self._seek_requested.connect(self._engine.seek_epoch)
        self._gain_requested.connect(self._engine.set_master_gain)
        self._stage_requested.connect(self._engine.set_output_stage)
        self._engine.position_reported.connect(self._on_position)
        self._engine.peak_reported.connect(self._on_peak)
        self._engine.state_changed.connect(self._on_state)
        self._engine.finished.connect(self._on_finished)
        self._engine.error.connect(self.error)
        self._thread.start()

    # ------------------------------------------------------------------ queries
    @property
    def engine(self) -> PlaybackEngine:
        return self._engine

    @property
    def audio_thread(self) -> QThread:
        return self._thread

    @property
    def mixer(self) -> StemMixer | None:
        return self._mixer

    @property
    def state(self) -> str:
        return self._state

    @property
    def position(self) -> int:
        return self._position

    @property
    def is_available(self) -> bool:
        return not default_output_device().isNull()

    @property
    def device_description(self) -> str:
        device = default_output_device()
        return "" if device.isNull() else device.description()

    def is_running(self) -> bool:
        return self._thread.isRunning()

    def _ensure_thread(self) -> None:
        """The audio thread runs while there is something to play; a shut down controller starts it again."""
        if not self._thread.isRunning():
            self._thread.start()

    # ------------------------------------------------------------------ control
    def load(self, mixer: StemMixer | None) -> None:
        self._ensure_thread()
        self._mixer = mixer
        self._position = 0
        self._epoch += 1
        self._set_state(STOPPED)
        self._load_requested.emit(mixer, self._epoch)
        self.position_changed.emit(0)

    def play(self) -> None:
        self._ensure_thread()
        self._play_requested.emit()

    def pause(self) -> None:
        self._pause_requested.emit()

    def toggle(self) -> None:
        self._toggle_requested.emit()

    def stop(self) -> None:
        self._position = 0
        self._epoch += 1
        self._stop_requested.emit(self._epoch)
        self.position_changed.emit(0)

    def seek(self, frame: int) -> None:
        if self._mixer is None:
            return
        self._position = int(min(max(int(frame), 0), self._mixer.frames))
        self._epoch += 1
        self._engine.latest_seek_epoch = self._epoch     # read on the audio thread (seek_epoch)
        self._seek_requested.emit(self._position, self._epoch)
        self.position_changed.emit(self._position)

    def set_master_gain(self, gain: float) -> None:
        if self._mixer is not None:
            self._mixer.master_gain = float(max(gain, 0.0))
        self._gain_requested.emit(float(gain))

    def set_pan(self, index: int, pan: float) -> None:
        """A stem's pan: a plain float the mixer reads once per block (like its gain)."""
        if self._mixer is not None and 0 <= index < len(self._mixer):
            self._mixer.set_pan(index, pan)

    def set_output_stage(self, limiter: bool, ceiling_db: float, true_peak: bool = False) -> None:
        """The player's own limiter (on, ceiling, detector), applied on the audio thread."""
        self.limiter_on, self.ceiling_db, self.true_peak = bool(limiter), float(ceiling_db), bool(true_peak)
        self._stage_requested.emit(self.limiter_on, self.ceiling_db, self.true_peak)

    @property
    def peak(self) -> float:
        """The loudest sample of the unlimited mix in the last report (above 1.0: the mix is too hot)."""
        return self._peak

    def release(self) -> None:
        """Drop the sink and the mixer on the audio thread, and wait for it."""
        self._mixer = None
        self._set_state(STOPPED)
        if self._thread.isRunning():
            QMetaObject.invokeMethod(self._engine, "release", Qt.BlockingQueuedConnection)

    def shutdown(self) -> None:
        """Release everything and stop the audio thread (the window is closing for good)."""
        self.release()
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(5000)

    # ------------------------------------------------------------------ reports from the audio thread
    def _on_position(self, frames: int, epoch: int) -> None:
        if epoch < self._epoch:
            return     # the report left the audio thread before a newer seek, stop or load
        self._position = int(frames)
        self.position_changed.emit(self._position)

    def _on_peak(self, peak: float) -> None:
        self._peak = float(peak)
        self.peak_changed.emit(self._peak)

    def _on_state(self, state: str) -> None:
        self._set_state(state)

    def _on_finished(self) -> None:
        self._position = 0
        self.finished.emit()

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.state_changed.emit(state)
