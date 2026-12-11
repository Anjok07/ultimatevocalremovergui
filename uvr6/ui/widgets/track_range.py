"""The processing range of one track, as a reusable block.

``TrackRangeEditor`` is the part of the Input Manager that shows the
selected track: its name and length, its waveform with the In and Out
handles, Set In, Set Out and Full Track, the range as text, the
playhead's position. The Input Manager embeds it for the inputs of a
run, and ``TrackDialog`` wraps it for one track of a two file tool
(Track A or Track B of Align Inputs and Key & Tempo Match, the target
or the reference of Matchering and Phase Swapper), so the same waveform,
the same handles and the same words serve every place a range is chosen.

Playback: the editor can play its track, so the
range is chosen by ear. Play and Pause, Back to In (stop and return to
the start of the range), the playhead moving on the waveform and the
position at the top right. With a range, play runs from the In point (or
from the playhead when it is inside the range) and stops at the Out point,
back at In, ready to audition again; Space plays and pauses while the
waveform has the keyboard. ``RangePlayer`` drives the Finished Results
player's engine (PlaybackController: a QAudioSink on its own audio
thread, one StemMixer of the one file), decodes the file off the GUI
thread, and lives in this shared editor, so every place that uses it
(the Input Manager, Track A and Track B of Align Inputs, Key & Tempo
Match, the target and reference of Matchering and Phase Swapper) gets
the same playback.

A range is non destructive: the file is only read, the run processes a
clip of the range and names the outputs after it. Ranges live with the
session, never in a preset. The peaks and the duration come from the
shared WaveformCache off the GUI thread, and a track whose peaks have not
arrived shows its length as soon as that is known.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSpacerItem, QVBoxLayout, QWidget

from uvr6.platform import open_path
from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.waveform.cache import PRIORITY_NOW
from uvr6.ui.waveform.view import RangeWaveformView, format_clock, format_range
from uvr6.ui.widgets.common import IconButton, PathRow, plain_tooltip, section_label, title_label
from uvr6.ui.widgets.play_button import PlayButton

END_MARGIN = 0.02        # seconds before the Out point that count as having reached it


class RangePlayer(QObject):
    """Plays one file for the range editor through the Finished Results player's engine.

    ``play(start, end)`` plays from ``start`` and stops at ``end`` (None: the end of the file),
    returning to ``start``. The file is decoded off the GUI thread the first time it is played;
    the audio thread starts with the first play and stops with ``release``."""

    position_changed = Signal(float)     # seconds, while playing (about 30 Hz) and after a seek
    playing_changed = Signal(bool)
    error = Signal(str)

    def __init__(self, parent: QObject | None = None, controller_factory=None):
        super().__init__(parent)
        self._factory = controller_factory
        self._controller = None
        self._path = ""
        self._mixer_path = ""
        self._mixer = None
        self._rate = 44100
        self._loading = None
        self._pending: tuple[float, float | None] | None = None
        self._start = 0.0
        self._end: float | None = None
        self._playing = False

    # --- state ---------------------------------------------------------------------------------------
    def is_playing(self) -> bool:
        return self._playing

    def path(self) -> str:
        return self._path

    def is_available(self) -> bool:
        from uvr6.ui.player.engine import default_output_device

        try:
            return not default_output_device().isNull()
        except Exception:
            return False

    def set_path(self, path: str) -> None:
        """Another track: whatever plays stops, the decoded file is dropped."""
        if path == self._path:
            return
        self.stop()
        self._path = path or ""
        self._mixer = None
        self._mixer_path = ""
        self._pending = None
        if self._controller is not None:
            self._controller.load(None)

    # --- control -------------------------------------------------------------------------------------
    def play(self, start: float, end: float | None = None) -> None:
        if not self._path:
            return
        self._start, self._end = max(0.0, float(start)), (float(end) if end is not None else None)
        if self._mixer is None or self._mixer_path != self._path:
            self._pending = (self._start, self._end)
            self._decode()
            return
        controller = self._ensure_controller()
        controller.seek(int(round(self._start * self._rate)))
        controller.play()
        self._set_playing(True)

    def pause(self) -> None:
        self._pending = None
        if self._controller is not None and self._playing:
            self._controller.pause()
        self._set_playing(False)

    def stop(self, seconds: float | None = None) -> None:
        """Stop and put the playhead at ``seconds`` (the start of the last play by default)."""
        self._pending = None
        target = self._start if seconds is None else max(0.0, float(seconds))
        if self._controller is not None and self._mixer is not None:
            self._controller.pause()
            self._controller.seek(int(round(target * self._rate)))
        self._set_playing(False)
        self.position_changed.emit(target)

    def seek(self, seconds: float) -> None:
        """The playhead moved by hand (a click, a drag on the waveform): playing goes on from there."""
        if self._controller is not None and self._mixer is not None:
            self._controller.seek(int(round(max(0.0, seconds) * self._rate)))

    def release(self) -> None:
        """Stop and let the audio thread go (the editor was hidden or closed)."""
        self._pending = None
        self._set_playing(False)
        if self._controller is not None:
            controller, self._controller = self._controller, None
            try:
                controller.shutdown()
            except RuntimeError:
                pass
            controller.deleteLater()
        self._mixer = None
        self._mixer_path = ""

    # --- inside ----------------------------------------------------------------------------------------
    def _ensure_controller(self):
        if self._controller is None:
            if self._factory is not None:
                self._controller = self._factory()
            else:
                from uvr6.ui.player.engine import PlaybackController

                self._controller = PlaybackController(self)
            self._controller.position_changed.connect(self._on_position)
            self._controller.finished.connect(self._on_finished)
            self._controller.state_changed.connect(self._on_state)
            self._controller.error.connect(self.error)
        if self._controller.mixer is not self._mixer:
            self._controller.load(self._mixer)
        return self._controller

    def _decode(self) -> None:
        """The file as a one track mixer, opened (or decoded) off the GUI thread."""
        if self._loading is not None:
            return
        path = self._path
        from uvr6.ui.workers import FunctionWorker

        def build():
            from uvr6.ui.player.mixer import StemMixer, StemTrack

            return StemMixer([StemTrack(path)])

        def done(mixer) -> None:
            self._loading = None
            if path != self._path:
                return          # the track changed while it was decoding
            self._mixer, self._mixer_path, self._rate = mixer, path, int(mixer.samplerate or 44100)
            pending, self._pending = self._pending, None
            if pending is not None:
                self.play(*pending)

        def fail(message: str) -> None:
            self._loading = None
            self._pending = None
            self._set_playing(False)
            self.error.emit(message)

        self._loading = FunctionWorker(build, self, on_done=done, on_fail=fail)
        self._loading.start()
        self._set_playing(True)         # the button shows the intent at once, the sound follows

    def _on_position(self, frames: int) -> None:
        seconds = frames / float(self._rate or 44100)
        if self._playing and self._end is not None and seconds >= self._end - END_MARGIN:
            self.stop(self._start)      # the Out point: back to In, ready to play the range again
            return
        self.position_changed.emit(seconds)

    def _on_finished(self) -> None:
        if self._playing:
            self.stop(self._start)

    def _on_state(self, state: str) -> None:
        from uvr6.ui.player.engine import PLAYING

        if state != PLAYING and self._playing and self._pending is None and self._loading is None:
            # the engine stopped on its own (no device, an error): the button follows
            self._set_playing(False)

    def _set_playing(self, playing: bool) -> None:
        if playing != self._playing:
            self._playing = playing
            self.playing_changed.emit(playing)


class TrackRangeEditor(QWidget):
    """The selected track: heading, waveform with handles, the range buttons and the range text."""

    range_changed = Signal(str, object)     # path, (start, end) or None: the range of that track changed
    position_changed = Signal(float)

    def __init__(self, cache, parent: QWidget | None = None, heading: str = tr_noop("Selected Track")):
        super().__init__(parent)
        self.cache = cache
        self._path = ""
        self._track_text = ""
        self._heading_source = heading
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(0, 0, 0, 0)

        head = QHBoxLayout()
        self.track_heading = section_label(heading, inline=True)
        self.track_name = QLabel("")
        self.track_name.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.track_name.setMinimumWidth(theme.pixel(80))
        self.position_label = QLabel("")
        self.position_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.position_label.setProperty("role", "status")
        head.addWidget(self.track_heading)
        head.addWidget(self.track_name, 1)
        head.addWidget(self.position_label)
        self.root.addLayout(head)

        self.wave = RangeWaveformView()
        self.wave.setFocusPolicy(Qt.StrongFocus)
        self.wave.setAccessibleName(tr("Waveform with the In and Out points"))
        self.wave.seek_requested.connect(self._on_playhead)
        self.wave.scrubbed.connect(self._on_scrub)
        self.wave.scrub_started.connect(self._on_scrub_started)
        self.wave.scrub_finished.connect(self._on_scrub_finished)
        self._resume_after_scrub = False
        self.wave.range_changed.connect(self._on_range_changed)
        self.root.addWidget(self.wave)

        range_row = QHBoxLayout()
        self.range_layout = range_row
        # playback: play the range while choosing it
        self.player = RangePlayer(self)
        self.player.position_changed.connect(self._on_play_position)
        self.player.playing_changed.connect(self._on_playing_changed)
        self.player.error.connect(lambda message: self.position_label.setToolTip(message))
        self.play_button = PlayButton()
        i18n.bind(self.play_button, lambda: self._on_playing_changed(self.player.is_playing()))
        self.play_button.clicked.connect(self.toggle_play)
        self.back_button = IconButton("stop.svg")
        i18n.bind_text(self.back_button, "Stop and go back to the In point", "setToolTip")
        i18n.bind_text(self.back_button, "Back to In", "setAccessibleName")
        self.back_button.clicked.connect(self.back_to_in)
        range_row.addWidget(self.play_button)
        range_row.addWidget(self.back_button)
        range_row.addSpacing(theme.pixel(8))
        self.set_in_button = QPushButton()
        i18n.bind_text(self.set_in_button, "Set In")
        i18n.bind_text(self.set_in_button, "Start the range at the playhead (I)", "setToolTip")
        self.set_in_button.clicked.connect(lambda: self.wave.set_in())
        self.set_out_button = QPushButton()
        i18n.bind_text(self.set_out_button, "Set Out")
        i18n.bind_text(self.set_out_button, "End the range at the playhead (O)", "setToolTip")
        self.set_out_button.clicked.connect(lambda: self.wave.set_out())
        self.reset_button = QPushButton()
        i18n.bind_text(self.reset_button, "Full Track")
        i18n.bind_text(self.reset_button, "Process the whole track again", "setToolTip")
        self.reset_button.clicked.connect(lambda: self.wave.set_range(None))
        self.range_label = QLabel("")
        self.range_label.setProperty("role", "value")
        self.range_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        range_row.addWidget(self.set_in_button)
        range_row.addWidget(self.set_out_button)
        range_row.addWidget(self.reset_button)
        range_row.addSpacing(theme.pixel(8))
        range_row.addWidget(self.range_label, 1)
        self.root.addLayout(range_row)

        # the editor's keys belong to the editor (the waveform and the fields beside it), not to the
        # whole window: Space on a focused button clicks the button
        for keys, slot in (("Space", self.toggle_play), ("I", lambda: self.wave.set_in()), ("O", lambda: self.wave.set_out()),
                           # the handles from the keyboard: [ and ] move the In point, Shift with them the Out point
                           ("[", lambda: self.nudge("in", -1.0)), ("]", lambda: self.nudge("in", 1.0)),
                           ("Shift+[", lambda: self.nudge("out", -1.0)), ("Shift+]", lambda: self.nudge("out", 1.0))):
            shortcut = QShortcut(QKeySequence(keys), self, activated=slot)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)

        self.cache.ready.connect(self._on_peaks_ready)
        self.cache.duration_ready.connect(self._on_duration_ready)
        self.cache.failed.connect(self._on_failed)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self.show_track("")

    def rescale(self) -> None:
        t = theme.current()
        self.root.setSpacing(t.inline_gap)
        self.range_layout.setSpacing(t.inline_gap)
        if hasattr(self, "wave") and hasattr(self, "position_label"):
            self._reserve_position_width(force=True)      # the font or the scale changed

    # --- the track ---------------------------------------------------------------------------------
    def path(self) -> str:
        return self._path

    def show_track(self, path: str, track_range=None) -> None:
        """Show ``path`` with ``track_range`` ((start, end) or None); "" shows nothing."""
        self._path = path or ""
        self.player.set_path(self._path)
        self.wave.setEnabled(bool(path))
        if not path:
            self._set_track_text("")
            self.wave.set_peaks(None)
            self.wave.set_duration(0.0)
            self.wave.set_range(None, emit=False)
            self.range_label.setText("")
            self.position_label.setText("")
            self._update_buttons()
            return
        self._set_track_text(path)
        peaks = self.cache.request(path, PRIORITY_NOW)
        duration = self.cache.duration(path)
        self.wave.set_peaks(peaks)
        self.wave.set_duration(duration if duration is not None else (peaks.duration if peaks else 0.0))
        if track_range:
            self.wave.set_range(track_range[0], track_range[1], emit=False)
        else:
            self.wave.set_range(None, emit=False)
        self.wave.set_position(track_range[0] if track_range else 0.0)
        self.wave.set_name(os.path.basename(path))
        self._update_range_label()
        self._update_position_label()
        self._update_buttons()

    def range(self):
        """The range shown ((start, end) or None for the full track)."""
        return self.wave.range()

    def duration(self) -> float:
        return self.wave.duration()

    def is_ready(self) -> bool:
        """True once the track's length is known (the handles can be set)."""
        return bool(self._path) and self.wave.duration() > 0

    def nudge(self, which: str, seconds: float) -> None:
        """Move the In ("in") or Out ("out") point by ``seconds`` from the keyboard."""
        if not self.is_ready():
            return
        start, end = self.wave.effective_range()
        if which == "in":
            self.wave.set_range(max(0.0, start + seconds), end)
        else:
            self.wave.set_range(start, min(self.wave.duration(), end + seconds))

    # --- the cache -------------------------------------------------------------------------------------
    def _on_peaks_ready(self, path: str) -> None:
        if path == self._path:
            peaks = self.cache.peaks(path)
            if peaks is not None:
                self.wave.set_peaks(peaks)
                self._update_range_label()
                self._update_position_label()
                self._update_buttons()
        self._on_duration_ready(path, self.cache.duration(path) or 0.0)

    def _on_duration_ready(self, path: str, seconds: float) -> None:
        if path == self._path and seconds and self.wave.duration() <= 0:
            self.wave.set_duration(float(seconds))
            self._update_range_label()
            self._update_buttons()

    def _on_failed(self, path: str, message: str) -> None:
        if path == self._path:
            self._set_track_text(f"{path}   ({message})")

    # --- the labels ----------------------------------------------------------------------------------------
    def _set_track_text(self, text: str) -> None:
        """The track's path, elided in the middle when the block is narrower than it."""
        self._track_text = text
        self.track_name.setToolTip(plain_tooltip(text))
        self._elide_track_text()

    def _elide_track_text(self) -> None:
        width = max(0, self.track_name.width() - theme.pixel(4))
        self.track_name.setText(self.track_name.fontMetrics().elidedText(self._track_text, Qt.ElideMiddle, width)
                                if self._track_text and width else self._track_text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide_track_text()

    def _on_scrub_started(self) -> None:
        """A drag on the waveform: the sound waits (a seek on every mouse movement would restart the
        audio output each time) and plays on from the release."""
        from uvr6.ui.player.engine import audible_scrub

        self._resume_after_scrub = self.player.is_playing() and not audible_scrub()
        if self._resume_after_scrub:
            self.player.pause()

    def _on_scrub(self, seconds: float) -> None:
        from uvr6.ui.player.engine import audible_scrub

        if audible_scrub():
            self._on_playhead(seconds)      # the option: the sound follows (the engine skips stale seeks)
            return
        self._update_position_label()
        self.position_changed.emit(float(seconds))

    def _on_scrub_finished(self, seconds: float) -> None:
        if self._resume_after_scrub:
            self._resume_after_scrub = False
            _start, end = self.wave.effective_range()
            self.player.play(seconds, end)

    def _on_playhead(self, seconds: float) -> None:
        self._update_position_label()
        if self.player.is_playing():
            self.player.seek(seconds)       # a click or a drag while playing: the sound follows
        self.position_changed.emit(float(seconds))

    # --- playback ---------------------------------------------------------------------------------------
    def play_span(self) -> tuple[float, float | None]:
        """Where a play starts and stops: from the playhead when it is inside the range (and short
        of its end), otherwise from the In point, to the Out point (the end of the track without a
        range)."""
        start, end = self.wave.effective_range()
        here = self.wave.position()
        if start <= here < end - END_MARGIN:
            start = here
        return start, (end if self.wave.has_range() else None)

    def toggle_play(self) -> None:
        if not self.is_ready():
            return
        if self.player.is_playing():
            self.player.pause()
            return
        start, end = self.play_span()
        self.wave.set_position(start)
        self.player.play(start, end)

    def back_to_in(self) -> None:
        """Stop, and the playhead back at the start of the range (of the track without one)."""
        if not self._path:
            return
        start = self.wave.effective_range()[0] if self.is_ready() else 0.0
        self.player.stop(start)

    def _on_play_position(self, seconds: float) -> None:
        self.wave.set_position(seconds)
        self._update_position_label()

    def _on_playing_changed(self, playing: bool) -> None:
        self.play_button.set_playing(playing)
        self.play_button.setToolTip(tr("Pause (Space)") if playing else tr("Play the range (Space)"))
        self.play_button.setAccessibleName(tr("Pause") if playing else tr("Play"))

    def hideEvent(self, event) -> None:  # noqa: N802
        self.player.release()           # a hidden editor never plays on, and gives its audio thread back
        super().hideEvent(event)

    def _on_range_changed(self, _start: float, _end: float) -> None:
        if not self._path:
            return
        self._update_range_label()
        self._update_buttons()
        self.range_changed.emit(self._path, self.wave.range())

    def _update_range_label(self) -> None:
        track_range = self.wave.range()
        if not self._path or self.wave.duration() <= 0:
            self.range_label.setText("")
        elif track_range is None:
            self.range_label.setText(tr("Full Track") + f"   ({format_clock(self.wave.duration(), millis=False)})")
        else:
            length = track_range[1] - track_range[0]
            self.range_label.setText(f"{format_range(*track_range)}   ({format_clock(length, millis=False)})")

    def _update_position_label(self) -> None:
        if not self._path or self.wave.duration() <= 0:
            self.position_label.setText("")
        else:
            self._reserve_position_width()
            self.position_label.setText(format_clock(self.wave.position()))

    def _reserve_position_width(self, force: bool = False) -> None:
        """The label shows milliseconds and the digits of the font differ in width, so without a
        reserved width it would change size on every tick and push the track name about."""
        template = "0:00:00.000" if self.wave.duration() >= 3600 else "00:00.000"
        if not force and getattr(self, "_position_template", None) == template:
            return
        self._position_template = template
        self.position_label.ensurePolished()
        metrics = self.position_label.fontMetrics()
        widest = max("0123456789", key=metrics.horizontalAdvance)
        self.position_label.setFixedWidth(metrics.horizontalAdvance(template.replace("0", widest)) + theme.pixel(6))

    def _update_buttons(self) -> None:
        ready = self.is_ready()
        self.play_button.setEnabled(ready)
        self.back_button.setEnabled(ready)
        self.set_in_button.setEnabled(ready)
        self.set_out_button.setEnabled(ready)
        self.reset_button.setEnabled(ready and self.wave.has_range())

    def range_text(self) -> str:
        return self.range_label.text()


def describe_track(path: str, track_range=None, duration: float | None = None) -> str:
    """One line for a path field: the path, then the range or the length when known."""
    if not path:
        return ""
    path = str(path)        # a settings file can hold a number where a path belongs (it then reads as text)
    if track_range:
        return f"{path}   ({format_range(*track_range)})"
    if duration:
        return f"{path}   ({format_clock(duration, millis=False)})"
    return path


class TrackDialog(QDialog):
    """One track of a two file tool: the file, its waveform and its processing range.

    Opened from the Track A or Track B row (a click on the path). Choose File picks another
    file, Open Location shows it in its folder, the range editor is the Input Manager's own."""

    file_chosen = Signal(str)                   # another file was picked for this track
    range_changed = Signal(str, object)         # path, range or None

    def __init__(self, ctx, label: str, path: str, track_range=None, parent: QWidget | None = None,
                 audio_filter: str = ""):
        super().__init__(parent)
        self.ctx = ctx
        self.label = label
        self.audio_filter = audio_filter
        self._path = path or ""
        self.setModal(False)
        self.setWindowTitle(tr(label))
        root = QVBoxLayout(self)
        self.root = root
        self.title = title_label(label)
        root.addWidget(self.title)
        self.title_gap = QSpacerItem(0, 0)      # the TITLE role's room to the first content (set in rescale)
        root.addItem(self.title_gap)
        self.file_row = PathRow(tr("Choose File..."), accept_drops=True)
        self.file_row.button_clicked.connect(self.choose_file)
        self.file_row.browse_clicked.connect(self._open_location)
        self.file_row.path_dropped.connect(lambda paths: self.set_path(paths[0]) if paths else None)
        self.file_row.button.setToolTip(tr("Pick another audio file for this track"))
        self.file_row.browse.setToolTip(tr("Open the file's folder"))
        root.addWidget(self.file_row)
        self.editor = TrackRangeEditor(ctx.waveform_cache(), self, heading=label)
        self.editor.range_changed.connect(self.range_changed)
        root.addWidget(self.editor)
        root.addStretch(1)          # a taller window leaves the room under the editor, the Done row at the bottom
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.done_button = QPushButton()
        i18n.bind_text(self.done_button, "Done")
        self.done_button.setProperty("role", "primary")
        self.done_button.clicked.connect(self.accept)
        bottom.addWidget(self.done_button)
        root.addLayout(bottom)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self.set_path(self._path, track_range, emit=False)
        from uvr6.ui.windows import fit_minimum, fit_size

        # Enter means Done, never Choose File (Qt's own pick of a default button)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.done_button.setAutoDefault(True)
        self.done_button.setDefault(True)
        # the window opens at its content's height
        fit_minimum(self, theme.pixel(560), theme.pixel(300))
        fit_size(self, theme.pixel(720), max(theme.pixel(300), self.sizeHint().height()))

    def rescale(self) -> None:
        from uvr6.ui.windows import surface_margins

        t = theme.current()
        side, top = surface_margins()
        self.root.setContentsMargins(side, top, side, top)
        self.root.setSpacing(t.inline_gap)
        self.title_gap.changeSize(0, max(0, t.row_gap + 2 - t.inline_gap))
        self.root.invalidate()
        self.done_button.setMinimumWidth(theme.pixel(110))

    def path(self) -> str:
        return self._path

    def set_path(self, path: str, track_range=None, emit: bool = True) -> None:
        self._path = path or ""
        self.file_row.set_text(self._path)
        self.editor.show_track(self._path, track_range)
        if emit and self._path:
            self.file_chosen.emit(self._path)

    def choose_file(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        from uvr6.ui import folder_wake

        start = folder_wake.ready(os.path.dirname(self._path) if self._path else (self.ctx.settings.lastDir or ""))
        path, _ = QFileDialog.getOpenFileName(self, tr("Select Audio File"), start, self.audio_filter)
        if path:
            self.set_path(path)

    def _open_location(self) -> None:
        if self._path and os.path.isfile(self._path):
            open_path(os.path.dirname(self._path))


__all__ = ["TrackRangeEditor", "TrackDialog", "RangePlayer", "describe_track"]
