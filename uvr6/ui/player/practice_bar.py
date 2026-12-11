"""The Practice bar of the Finished Results player and its two rows (GitHub issue 2445).

The bar is UVR's Advanced Controls bar under its own name, in the place of the line between the
stems and the transport. Shut, the player is the plain player. Open, two short rows:

    KEY [A minor (detected) v]   TRANSPOSE [ +2 ]   B minor
    [x] Loop   [Set A] [Set B]   0:42 to 1:10   Clear

Open means Practice is on, shut means off. These widgets only show
and report: the window (results_window.py) decides what plays.

``LoopWaveformView`` is a stem's waveform with the loop shaded on it.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from uvr6.audio import key_tempo as KT
from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr
from uvr6.translate import tr_noop
from uvr6.ui.panels.base import DisclosureBar
from uvr6.ui.player import practice as P
from uvr6.ui.waveform.view import WaveformView
from uvr6.ui.widgets.common import OptionCombo, section_label, separator
from uvr6.ui.widgets.numeric import NumberCombo

DETECTED_MARK = tr_noop("{0} (detected)")
NEEDS_RUBBERBAND = tr_noop("Transpose needs Rubber Band, which was not found")
SHUT_INFO = tr_noop("Change the key or loop a part")       # on the shut bar, dim, at its right end
PRACTICE_OFF = tr_noop("Practice is off. The stems play as they were saved.")
B_NEEDS_A_LATER_SPOT = tr_noop("Play to where the part ends, then click Set B.")


def _help(key: str) -> str:
    from uvr6.ui import help_topics

    text = help_topics.simple(key)
    return tr(text) if text else ""


def _hint(widget: QWidget, key: str) -> None:
    """The control's Help Hint (its tooltip) and what a screen reader says about it, from its topic."""
    from uvr6.ui.widgets.common import tooltip_html

    def apply() -> None:
        text = _help(key)
        widget.setToolTip(tooltip_html([text]) if text else "")
        widget.setAccessibleDescription(text)

    i18n.bind(widget, apply)


def format_point(seconds: float) -> str:
    """0:42, 1:05:09: a loop point as the time reading shows times. Whole seconds, never rounded up:
    the transport reads 0:42 until 0:43 is reached, and Set A clicked then must say 0:42 too."""
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class PracticeBar(DisclosureBar):
    """The bar that opens Practice: UVR's Advanced Controls bar, under its own name. Shut, it says
    in a few dim words what it holds, so someone who has never opened it knows the key and the loop
    are in here. Open, the two rows say it themselves."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.toggled.connect(lambda _on: self.sync_info())
        self.sync_info()

    def _retranslate(self) -> None:
        self._title = tr("Practice")
        self.setAccessibleName(self._title)
        self.sync_info()
        self.update()

    def sync_info(self) -> None:
        """The dim words at the right of the bar: what Practice is for while shut, nothing while open."""
        self.set_info("" if self.isChecked() else tr(SHUT_INFO))


class TransposeBox(NumberCombo):
    """-12 to +12 semitones, shown with their sign ("+2", "0", "-3"). An editable dropdown like every
    number, still typeable. The Up key goes up a semitone and Down goes down,
    as the window's own Up and Down keys do."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(P.MIN_SEMITONES, P.MAX_SEMITONES, range(P.MIN_SEMITONES, P.MAX_SEMITONES + 1), parent=parent)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def textFromValue(self, value: int) -> str:  # noqa: N802 (Qt name)
        return P.semitone_text(value)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt name)
        if event.key() in (Qt.Key_Up, Qt.Key_Down) and not self.view().isVisible() and not event.modifiers() & Qt.AltModifier:
            self.commit()
            self.stepBy(1 if event.key() == Qt.Key_Up else -1)
            event.accept()
            return
        super().keyPressEvent(event)


class PracticePanel(QWidget):
    """The two rows under the Practice bar. Signals report what the user did, setters show what the
    window decided. Nothing here changes the sound."""

    transpose_changed = Signal(int)
    key_chosen = Signal(str)            # the key the user picked as the song's key ("" back to detected)
    loop_toggled = Signal(bool)
    set_a_clicked = Signal()
    set_b_clicked = Signal()
    clear_clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._detected = ""
        self._chosen = ""
        self._finding = False           # UVR is still listening for the key
        self._unavailable = ""          # why Transpose is off ("" when it works)
        self._updating = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # row 1: the key
        self.key_row = QHBoxLayout()
        self.key_heading = section_label("Key", inline=True)
        self.key_combo = OptionCombo()
        self.key_combo.setFocusPolicy(Qt.TabFocus)
        self.key_heading.setBuddy(self.key_combo)
        self.key_combo.currentIndexChanged.connect(self._on_key_combo)
        self.transpose_heading = section_label("Transpose", inline=True)
        self.transpose_box = TransposeBox()
        self.transpose_box.setFocusPolicy(Qt.TabFocus)
        self.transpose_heading.setBuddy(self.transpose_box)
        self.transpose_box.valueChanged.connect(self._on_transpose)
        self.key_reading = QLabel("")
        self.key_reading.setProperty("role", "value")
        self.key_row.addWidget(self.key_heading)
        self.key_row.addWidget(self.key_combo)
        self.key_row.addWidget(self.transpose_heading)
        self.key_row.addWidget(self.transpose_box)
        self.key_row.addWidget(self.key_reading)
        self.key_row.addStretch(1)
        root.addLayout(self.key_row)

        # row 2: the loop
        self.loop_row = QHBoxLayout()
        self.loop_check = QCheckBox()
        i18n.bind_text(self.loop_check, "Loop")
        self.loop_check.setFocusPolicy(Qt.TabFocus)
        self.loop_check.toggled.connect(lambda on: None if self._updating else self.loop_toggled.emit(on))
        self.a_button = QPushButton()
        i18n.bind_text(self.a_button, "Set A")
        self.b_button = QPushButton()
        i18n.bind_text(self.b_button, "Set B")
        for button in (self.a_button, self.b_button):
            button.setProperty("role", "outline")
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.TabFocus)
        self.a_button.clicked.connect(self.set_a_clicked.emit)
        self.b_button.clicked.connect(self.set_b_clicked.emit)
        self.loop_reading = QLabel("")
        self.loop_reading.setProperty("role", "status")
        self.clear_button = QPushButton()
        i18n.bind_text(self.clear_button, "Clear")
        self.clear_button.setCursor(Qt.PointingHandCursor)
        self.clear_button.setFocusPolicy(Qt.TabFocus)
        self.clear_button.clicked.connect(self.clear_clicked.emit)
        self.clear_button.setEnabled(False)     # nothing to clear yet (set_loop turns it on)
        self.loop_row.addWidget(self.loop_check)
        self.loop_row.addWidget(self.a_button)
        self.loop_row.addWidget(self.b_button)
        self.loop_row.addWidget(self.loop_reading)
        self.loop_row.addWidget(self.clear_button)
        self.loop_row.addStretch(1)
        root.addLayout(self.loop_row)
        root.addWidget(separator())     # the thin line over the transport, only while open

        _hint(self.key_combo, "practice_key")
        _hint(self.key_heading, "practice_key")
        _hint(self.transpose_box, "practice_transpose")
        _hint(self.transpose_heading, "practice_transpose")
        _hint(self.loop_check, "practice_loop")
        _hint(self.a_button, "practice_loop_a")
        _hint(self.b_button, "practice_loop_b")
        _hint(self.clear_button, "practice_loop_clear")
        i18n.bind_text(self.key_combo, "Key", "setAccessibleName")
        i18n.bind_text(self.transpose_box, "Transpose", "setAccessibleName")
        # "Clear" alone does not say what it clears to someone who cannot see the row it sits in
        i18n.bind_text(self.clear_button, "Clear Loop", "setAccessibleName")
        i18n.bind(self, self._retranslate)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    # ------------------------------------------------------------------ layout
    def rescale(self) -> None:
        t = theme.current()
        gap = t.inline_gap
        for row in (self.key_row, self.loop_row):
            row.setSpacing(gap)
        self.layout().setSpacing(gap)
        metrics = self.key_combo.fontMetrics()
        widest = max(metrics.horizontalAdvance(tr(DETECTED_MARK).format(name)) for name in KT.all_key_names())
        widest = max(widest, metrics.horizontalAdvance(tr("Not found")), metrics.horizontalAdvance(tr("Finding the key...")))
        self.key_combo.setFixedWidth(widest + theme.pixel(44))
        self.transpose_box.setFixedWidth(self.transpose_box.fontMetrics().horizontalAdvance("-12") + theme.pixel(84))   # the arrows and the frame take about 60
        reading = self.key_reading.fontMetrics()
        self.key_reading.setFixedWidth(max(reading.horizontalAdvance(name) for name in KT.all_key_names()) + theme.pixel(4))
        status = self.loop_reading.fontMetrics()
        self.loop_reading.setMinimumWidth(max(status.horizontalAdvance(tr("{0} to {1}").format("1:00:00", "1:00:00")),
                                              status.horizontalAdvance(tr("Whole song"))) + theme.pixel(4))

    def _retranslate(self) -> None:
        self._fill_keys()
        self.rescale()
        self._show_unavailable()

    # ------------------------------------------------------------------ the key
    def _fill_keys(self) -> None:
        self._updating = True
        try:
            self.key_combo.clear()
            names = KT.all_key_names()
            if not self._detected:
                # while UVR is still listening the list says so: "Not found" is only said once it is true
                self.key_combo.addItem(tr("Finding the key...") if self._finding else tr("Not found"), "")
            for name in names:
                text = tr(DETECTED_MARK).format(name) if name == self._detected else name
                self.key_combo.addItem(text, name)
            shown = self._chosen or self._detected
            index = self.key_combo.findData(shown) if shown else 0
            self.key_combo.setCurrentIndex(max(0, index))
        finally:
            self._updating = False

    def set_keys(self, detected: str, chosen: str = "", finding: bool = False) -> None:
        """The key UVR found ("" when none) and the one the user picked instead ("" for none).
        ``finding``: UVR is still listening, so no key yet does not mean none was found."""
        self._detected = detected or ""
        self._chosen = chosen if chosen and chosen != self._detected else ""
        self._finding = bool(finding) and not self._detected
        self._fill_keys()

    def song_key(self) -> str:
        """The key the song is in, as the user sees it: the chosen one, else the detected one."""
        return self._chosen or self._detected

    def _on_key_combo(self, _index: int) -> None:
        if self._updating:
            return
        name = self.key_combo.currentData() or ""
        self._chosen = name if name and name != self._detected else ""
        self.key_chosen.emit(self._chosen)

    # ------------------------------------------------------------------ transpose
    def set_transpose(self, value: int) -> None:
        self._updating = True
        try:
            self.transpose_box.setValue(P.clamp_semitones(value))
        finally:
            self._updating = False

    def transpose(self) -> int:
        return int(self.transpose_box.value())

    def _on_transpose(self, value: int) -> None:
        if not self._updating:
            self.transpose_changed.emit(int(value))

    def set_reading(self, text: str, waiting: bool = False) -> None:
        """The key the song plays in now ("" at 0 or with no key). ``waiting``: a new key is being
        prepared and ``text`` is how far it is ("45%"), shown dim, right where the user just clicked."""
        from uvr6.ui.widgets.common import set_role

        role = "status" if waiting else "value"
        if self.key_reading.property("role") != role:
            set_role(self.key_reading, role)
        self.key_reading.setText(text)

    def set_transpose_available(self, available: bool, reason: str = "") -> None:
        """Transpose on, or off with the reason as its Help Hint and as what a screen reader says
        about it (``reason`` is the English text: it follows the language)."""
        self.transpose_box.setEnabled(available)
        self.transpose_heading.setEnabled(available)
        self._unavailable = "" if available else (reason or "")
        self._show_unavailable()

    def _show_unavailable(self) -> None:
        from uvr6.ui.widgets.common import tooltip_html

        text = tr(self._unavailable) if self._unavailable else _help("practice_transpose")
        for widget in (self.transpose_box, self.transpose_heading):
            widget.setToolTip(tooltip_html([text]) if text else "")
            widget.setAccessibleDescription(text)

    # ------------------------------------------------------------------ the loop
    def set_loop(self, on: bool, a: float | None, b: float | None, duration: float) -> None:
        """The Loop check box and the reading beside Set B. With only A set, the loop runs from A to
        the end of the song once Loop is on, and the reading says so."""
        self._updating = True
        try:
            self.loop_check.setChecked(bool(on))
        finally:
            self._updating = False
        # Clear is only on when there is something to clear, so a new row reads as "nothing set yet"
        self.clear_button.setEnabled(bool(on) or a is not None or b is not None)
        points = P.loop_span(a, b, duration) if on else P.normalize_loop(a, b, duration)
        if a is None and b is None:
            self.loop_reading.setText(tr("Whole song") if on else "")
        elif points is not None:
            self.loop_reading.setText(tr("{0} to {1}").format(format_point(points[0]), format_point(points[1])))
        elif a is not None:
            self.loop_reading.setText(tr("From {0}").format(format_point(a)))
        else:
            self.loop_reading.setText("")


class LoopWaveformView(WaveformView):
    """A stem's waveform with the Practice loop on it: the stretch tinted in the theme's accent, a one
    pixel line at A and at B. With Loop off but A and B set, the lines stay and the tint goes."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._loop: tuple[float | None, float | None] = (None, None)
        self._loop_on = False
        self._dimmed = False

    def set_dimmed(self, dimmed: bool) -> None:
        """Drawn faint: the stem is not sounding (muted, or another stem is soloed). The waveform
        itself stays on, so a click on it still moves the song and it keeps the keyboard. A disabled
        waveform would take no click, and Qt would hand the keyboard to the next Mute button, where
        Space mutes a stem instead of playing."""
        if bool(dimmed) != self._dimmed:
            self._dimmed = bool(dimmed)
            self.update()

    def is_dimmed(self) -> bool:
        return self._dimmed or not self.isEnabled()

    def set_loop(self, a: float | None, b: float | None, on: bool) -> None:
        loop = (a, b)
        if loop != self._loop or bool(on) != self._loop_on:
            self._loop = loop
            self._loop_on = bool(on)
            self.update()

    def loop(self) -> tuple[tuple[float | None, float | None], bool]:
        return self._loop, self._loop_on

    def paintEvent(self, event) -> None:
        a, b = self._loop
        looped = (a is not None or b is not None) and self._duration > 0
        faint = self.is_dimmed()
        colors = self._colors()
        if faint:
            for name in ("played", "unplayed", "playhead", "center"):
                colors[name].setAlpha(90)
        p = QPainter(self)
        self.paint_frame(p, colors)
        inner = self.inner_rect()
        t = theme.current()
        if looped and a is not None and b is not None and self._loop_on:
            shade = QColor(t.accent)
            shade.setAlpha(27 if faint else 54)
            x0, x1 = sorted((self.x_of(a), self.x_of(b)))
            p.fillRect(QRectF(x0, inner.top(), max(1.0, x1 - x0), inner.height()), shade)
        playhead_x = self.x_of(self._position) if self._duration > 0 else None
        self.paint_envelope(p, colors, playhead_x)
        if looped:
            edge = QColor(t.accent)
            edge.setAlpha(90 if faint else 255)
            p.setPen(QPen(edge, 1.0))
            for point in (a, b):
                if point is not None:
                    x = round(self.x_of(point)) + 0.5
                    p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom() + 1))
        self.paint_markers(p, colors)
        p.end()


# ================================================================================================
# The window's side of Practice: what plays, what the status line says, what Export Mix writes
# ================================================================================================
import threading  # noqa: E402

from PySide6.QtCore import QObject, QTimer  # noqa: E402

RELEASE_MS = 300        # how often a replaced key is asked whether its fade has played out
AT_B_SECONDS = 0.05     # Set B this close to the loop's end (or past it) sends the song back to A


def _blank_state() -> dict:
    return {"semis": 0, "chosen": "", "a": None, "b": None, "loop": False}


class PracticeController(QObject):
    """Practice for one ResultsWindow. The window keeps its own rules and calls in at a few points:
    ``loaded`` (a track's mixer is playing), ``unloading`` (the track goes), ``handle_key``,
    ``export_waits``, ``export_outputs`` and ``export_semitones`` (Export Mix), ``transposed`` (Remix
    in AutoMashup steps aside), ``closing``, ``close`` and ``shutdown``. Each track keeps its own Practice values for the
    session, keyed by its files, like its mix. Nothing goes into saved settings."""

    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.bar = PracticeBar()
        self.panel = PracticePanel()
        self.panel.hide()
        self.panel.setEnabled(False)            # until a track is loaded: there is nothing to practice yet
        self.renderer = P.PracticeRenderer(self)
        self.states: dict[tuple, dict] = {}
        self.detected: dict[str, str] = {}      # song -> the key UVR found ("" when none was found)
        self._detecting: set[str] = set()
        self._detect_stops: list[threading.Event] = []     # one per key being found: set when the window closes
        self.playing = 0                        # the semitones the mixer plays right now
        self._coming: int | None = None         # the semitones asked for and not playing yet (being prepared)
        self._percent = 0                       # how far that key is, shown beside Transpose
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(P.DEBOUNCE_MS)
        self.debounce.timeout.connect(self._render_now)
        # closes the key versions a switch replaced, once their fade has played out (paused, the
        # fade waits for the next Play, so this keeps asking until it has)
        self._release_timer = QTimer(self)
        self._release_timer.setInterval(RELEASE_MS)
        self._release_timer.timeout.connect(self._release)
        self.bar.toggled.connect(self._on_toggled)
        self.panel.transpose_changed.connect(self._on_transpose)
        self.panel.key_chosen.connect(self._on_key_chosen)
        self.panel.loop_toggled.connect(self._on_loop_toggled)
        self.panel.set_a_clicked.connect(self.set_a)
        self.panel.set_b_clicked.connect(self.set_b)
        self.panel.clear_clicked.connect(self.clear_loop)
        self.renderer.progress.connect(self._on_progress)
        self.renderer.ready.connect(self._on_ready)
        self.renderer.failed.connect(self._on_failed)
        _hint(self.bar, "practice")
        try:
            P.sweep_stale()          # keys a crashed session left in the temp folder
        except OSError:
            pass

    # ------------------------------------------------------------------ queries
    def is_on(self) -> bool:
        return self.bar.isChecked()

    def track_key(self) -> tuple:
        """The track on screen and its files (a new run of the same song is another track)."""
        w = self.w
        files = []
        for path in w._row_files():
            try:
                files.append((path, os.path.getmtime(path)))
            except OSError:
                files.append((path, 0.0))
        return (*w._mix_key(), tuple(files))

    def state(self) -> dict:
        return self.states.setdefault(self.track_key(), _blank_state())

    def song_key(self) -> str:
        return self.panel.song_key()

    def transposed(self) -> bool:
        """What is heard is in another key than the saved files."""
        return self.is_on() and self.playing != 0

    def preparing(self) -> bool:
        return self.is_on() and self.renderer.is_rendering()

    def export_semitones(self) -> int:
        return self.playing if self.transposed() else 0

    def _rendered_by_path(self) -> dict[str, tuple[str, str]]:
        """The saved stem's file (as the mixer opened it) -> (its file in the key heard, its partner's)."""
        w = self.w
        if not self.transposed() or w.mixer is None:
            return {}
        # asked of the mixer, not of the kept keys: these are the very files being heard, so the
        # export can never fall back to the saved key under a name that says "+2"
        found: dict[str, tuple[str, str]] = {}
        for track in w.mixer.tracks:
            source = track.practice_source
            if source is not None and source is not track and source.path:
                partner = source.partner
                found[track.path] = (source.path, partner.path if partner is not None else "")
        return found

    def export_outputs(self, outputs: list) -> list:
        """The stems Export Mix reads: the saved ones, or the rendered key being heard (drums as saved)."""
        found = self._rendered_by_path()
        if not found:
            return outputs
        from dataclasses import replace

        out = []
        for output in outputs:
            if output.path in found:
                # the partner in the same key, or none: never the saved partner beside a moved stem
                stem_file, partner_file = found[output.path]
                output = replace(output, path=stem_file, alternate_path=partner_file)
            out.append(output)
        return out

    def export_waits(self) -> bool:
        """Export Mix was asked for while a key is being prepared: say so (True) before any file is
        chosen. The key asked for is not the one playing yet, so which one to save is not clear."""
        if not self.preparing():
            return False
        self.w._say(tr("Export Mix is available as soon as the new key is ready"))
        return True

    def export_snapshot(self, snapshot):
        """The snapshot with the files of the key heard, so its mix finds every stem by its file."""
        found = self._rendered_by_path()
        if snapshot is not None and found:
            snapshot.paths = [found[p][0] if p in found else p for p in snapshot.paths]
        return snapshot

    # ------------------------------------------------------------------ the window's moments
    def loaded(self) -> None:
        """A track's mixer is in place (and plays its saved files)."""
        self.playing = 0
        self.panel.setEnabled(self.w.mixer is not None and bool(self.w.rows))
        if self.is_on():
            self._enter()

    def unloading(self) -> None:
        """The track on screen goes (another track, another job, the window closes). The rows are
        off until the next track is in: a value changed while it loads would belong to no track."""
        self.debounce.stop()
        self._release_timer.stop()      # the mixer closes its own key versions when it goes
        self.renderer.cancel()
        self.playing = 0
        self._coming = None
        self.panel.set_reading("")
        # the loop row shows nothing until the next track brings its own: a track that then cannot
        # be opened would otherwise leave the last song's loop on screen, greyed
        self.panel.set_loop(False, None, None, 0.0)
        self.panel.setEnabled(False)

    def closing(self) -> None:
        """The window is about to close, before it waits for its workers: the render's Rubber Band
        and a key still being found are told to stop now, so the wait is short."""
        self.debounce.stop()
        self.renderer.cancel()
        for stop in self._detect_stops:
            stop.set()

    def close(self) -> None:
        """The window closes: renders stopped, every rendered file deleted, the bar shut again (the
        next time the window opens it is the plain player). The values per track stay for the session."""
        self.closing()
        self.unloading()
        self.renderer.shutdown()
        self.bar.blockSignals(True)
        self.bar.setChecked(False)
        self.bar.blockSignals(False)
        self.bar.sync_info()        # the shut bar's own words again (the signal was held back)
        self.bar.update()
        self.panel.hide()
        self.w._fit_mix_row()       # the smallest height of the shut player again (the signal was held back)

    def shutdown(self) -> None:
        """UVR closes (the audio thread has stopped): the rendered files are closed, then deleted."""
        self.closing()
        self.unloading()
        mixer = self.w.mixer
        if mixer is not None:
            for track in mixer.tracks:
                source, track.practice_source = track.practice_source, None
                if source is not None:
                    source.close()
            for track in mixer._retired or []:
                track.close()
            mixer._retired = None
            mixer._fade = None
        self.renderer.shutdown()

    # ------------------------------------------------------------------ on and off
    def _on_toggled(self, on: bool) -> None:
        self.panel.setVisible(on)
        self.w._fit_mix_row()
        if on:
            self._enter()
        else:
            self._leave()

    def _enter(self) -> None:
        w = self.w
        if w.mixer is None or not w.rows:
            return
        state = self.state()
        song = w.current_source()
        self.panel.set_keys(self.detected.get(song, ""), state["chosen"], finding=bool(song) and song not in self.detected)
        self.panel.set_transpose(state["semis"])
        self._coming = None
        self._show_reading()
        available = P.PracticeRenderer.available()
        self.panel.set_transpose_available(available, NEEDS_RUBBERBAND)
        self._apply_loop()
        self._detect_if_needed()
        if state["semis"] and available:
            self._render_now()

    def _leave(self) -> None:
        w = self.w
        # what shutting the bar just turned off: another key, a key on its way, a loop
        active = bool(self.playing) or self._coming is not None or self.renderer.is_rendering() \
            or (w.mixer is not None and w.mixer.loop is not None)
        self.debounce.stop()
        self.renderer.cancel()
        self.playing = 0
        self._coming = None
        if w.mixer is not None:
            w.mixer.set_alternates({i: None for i in range(len(w.mixer.tracks))})
            w.mixer.set_loop(None)
            self._release_later()
        for row in w.rows:
            row.wave.set_loop(None, None, False)
        self.panel.set_reading("")
        if active:
            # in UVR's other bars shut only hides. Here it turns Practice off, so the line says so:
            # someone who shut the bar to see more stems knows why the key or the loop went
            w._say(tr(PRACTICE_OFF))
        elif w.hint.text() == tr("Finding the key..."):
            w._say("")      # nobody says "Key: ..." to a shut bar, so the line would never change
        w._refresh_save_version()

    # ------------------------------------------------------------------ the key
    def _detect_if_needed(self) -> None:
        from uvr6.ui.workers import FunctionWorker

        w = self.w
        song = w.current_source()
        if not song or song in self.detected or song in self._detecting:
            return
        stems = [(row.output.path if row.output is not None else track.path, track.name)
                 for row, track in zip(w.rows, w.mixer.tracks)]
        self._detecting.add(song)
        w._say(tr("Finding the key..."))
        stop = threading.Event()        # set when the window closes: the listening ends at its next step
        self._detect_stops.append(stop)

        def cancel() -> None:
            if stop.is_set():
                raise P.RenderCancelled()

        def ended() -> None:
            self._detecting.discard(song)
            if stop in self._detect_stops:
                self._detect_stops.remove(stop)

        def done(estimate) -> None:
            ended()
            if stop.is_set():
                # the window closed while UVR listened: not "no key", it is found the next time (now,
                # when the window is already open again on this song)
                if self.is_on() and w.current_source() == song and w.mixer is not None:
                    self._detect_if_needed()
                return
            self.detected[song] = estimate.name if estimate is not None else ""
            if self.is_on() and w.current_source() == song and w.mixer is not None:
                self.panel.set_keys(self.detected[song], self.state()["chosen"])
                self._show_reading()
                if self.renderer.is_rendering():
                    return       # the render's progress owns the line
                if self.detected[song]:
                    w._say(tr("Key: {0}").format(self.detected[song]))
                else:
                    w._say(tr("Could not find the key. You can pick it from the Key list."))

        def fail(_message: str) -> None:
            done(None)

        worker = FunctionWorker(lambda: P.detect_track_key(song, stems, cancel), w, on_done=done, on_fail=fail)
        worker.finished.connect(w._reap_workers)
        w._workers.append(worker)      # the window waits for it when it closes
        worker.start()

    def _on_key_chosen(self, name: str) -> None:
        self.state()["chosen"] = name
        self._show_reading()

    def _show_reading(self) -> None:
        """Beside Transpose: the key that plays, or how far the key being prepared is. The new key's
        name only appears once it is the one playing."""
        if self._coming is not None:
            self.panel.set_reading(f"{self._percent}%", waiting=True)
            return
        key = self.song_key()
        self.panel.set_reading(P.transposed_key_name(key, self.playing) if key and self.playing else "")

    def _key_words(self, semis: int) -> str:
        """"B minor (+2)", or "+2 semitones" when the key is not known."""
        key = self.song_key()
        if key:
            return f"{P.transposed_key_name(key, semis)} ({P.semitone_text(semis)})"
        return tr("{0} semitones").format(P.semitone_text(semis))

    # ------------------------------------------------------------------ transpose
    def step(self, delta: int) -> None:
        self.panel.transpose_box.setValue(P.clamp_semitones(self.panel.transpose() + delta))

    def reset_key(self) -> None:
        """Back to the original key (the 0 key). Nothing has to be prepared for it and one key press
        is not a value on its way somewhere, so it does not wait for the value to settle."""
        self.panel.transpose_box.setValue(0)
        if self.debounce.isActive():
            self.debounce.stop()
            self._render_now()

    def _on_transpose(self, value: int) -> None:
        value = int(value)
        self.state()["semis"] = value
        if value == self.playing:
            # back at the key that plays: nothing to wait for, and nothing else is wanted
            self.debounce.stop()
            if self.renderer.is_rendering():
                self.renderer.cancel()
            self._coming = None
            self._show_reading()
            self._say_playing()
            return
        self.debounce.start()
        # Said at the click, not when the value has settled: the line names the key that is coming
        # while the arrows are still being clicked, and the number beside Transpose starts to count.
        # 0 and a kept key need no preparing: they play as soon as the value has settled.
        kept = value == 0 or value in self.renderer.cache.keys_of(self.track_key())
        if kept or not P.PracticeRenderer.available():
            self._coming = None
            self._show_reading()
            return
        pending = self.renderer.pending()
        if pending is None or pending[1] != value:
            self._percent = 0
        self._coming = value
        self._show_reading()
        self.w._say(tr("Preparing {0}...").format(self._key_words(value)))

    def _specs(self) -> list:
        w = self.w
        specs = []
        for row, track in zip(w.rows, w.mixer.tracks):
            if getattr(track, "reference", False):
                continue        # an input to compare with plays as it is (a part of a file cannot be rendered whole)
            output = row.output
            path = output.path if output is not None else track.path
            partner = output.alternate_path if output is not None and track.partner is not None else ""
            specs.append(P.StemSpec(row.index, path, track.name, partner_path=partner or ""))
        return specs

    def _render_now(self) -> None:
        w = self.w
        if not self.is_on() or w.mixer is None:
            return
        semis = int(self.state()["semis"])
        if semis == self.playing:
            # back at the key that plays: another one on its way is not wanted, and the line says
            # what is heard instead of a "Preparing" that will never finish
            if self.renderer.is_rendering():
                self.renderer.cancel()
                self._say_playing()
            self._coming = None
            self._show_reading()
            return
        if semis == 0:
            self.renderer.cancel()
            self._switch(None)
            return
        if not P.PracticeRenderer.available():
            self._coming = None
            self._show_reading()
            w._say(tr(NEEDS_RUBBERBAND), condition=True)
            return
        was_pending = self.renderer.pending()
        rendered = self.renderer.request(self.track_key(), self._specs(), semis, w.mixer.samplerate, w.mixer.frames)
        if rendered is not None:
            self._switch(rendered)
            return
        if was_pending is None or was_pending[1] != semis or self._coming != semis:
            self._percent = 0       # a new render (the same key already on its way keeps its count)
            w._say(tr("Preparing {0}...").format(self._key_words(semis)))
        self._coming = semis
        self._show_reading()

    def _on_progress(self, fraction: float) -> None:
        pending = self.renderer.pending()
        if pending is None or not self.is_on():
            return
        if self.w.mixer is None or pending[1] != int(self.state()["semis"]):
            return      # the value has moved on: the line and the count belong to the key asked for now
        self._percent = max(0, min(100, int(fraction * 100)))
        self._coming = pending[1]
        self._show_reading()
        self.w._say(tr("Preparing {0}...").format(self._key_words(pending[1])) + f" {self._percent}%")

    def _on_ready(self, rendered) -> None:
        if not self.is_on() or tuple(rendered.track) != self.track_key() or rendered.semitones != self.state()["semis"]:
            return      # kept for later: going back to that key is instant
        self._switch(rendered)

    def _on_failed(self, message: str) -> None:
        self._could_not(message)

    def _could_not(self, reason: str) -> None:
        """The key could not be changed: the line says why, and Transpose goes back to the key that
        is playing, so what is on screen is what is heard (and the key that failed is not tried
        again every time the bar or the track is opened)."""
        self._coming = None
        if self.w.mixer is not None:
            self.state()["semis"] = self.playing
            self.panel.set_transpose(self.playing)
        self._show_reading()
        self.w._say(tr("Could not change the key: {0}").format(reason), condition=True)

    def _say_playing(self) -> None:
        """The status line: the key that plays now."""
        w = self.w
        if not self.playing:
            w._say(tr("Playing in the original key"))
            return
        key = self.song_key()
        if key:
            w._say(tr("Playing in {0} ({1} semitones)").format(P.transposed_key_name(key, self.playing),
                                                               P.semitone_text(self.playing)))
        else:
            w._say(tr("Playing {0} semitones from the original key").format(P.semitone_text(self.playing)))

    def _switch(self, rendered) -> None:
        """Every stem to the rendered key at the same frame (None: back to the saved files)."""
        from uvr6.ui.player.mixer import StemTrack

        w = self.w
        mixer = w.mixer
        if mixer is None:
            return
        sources = {}
        try:
            for index, track in enumerate(mixer.tracks):
                stem_file, partner_file = rendered.files.get(index, ("", "")) if rendered is not None else ("", "")
                if not stem_file:
                    sources[index] = None
                    continue
                source = StemTrack(stem_file, name=track.name, group=track.group)
                sources[index] = source     # listed at once: closed below if its partner cannot be opened
                source.conform(mixer.samplerate)
                if partner_file:
                    source.partner = StemTrack(partner_file, name=track.name, group=track.group)
                    source.partner.conform(mixer.samplerate)
        except Exception as e:  # noqa: BLE001 (a file the render wrote that cannot be opened)
            for source in sources.values():
                if source is not None:
                    source.close()
            self._could_not(str(e) or type(e).__name__)
            return
        mixer.set_alternates(sources)
        self._release_later()
        self.playing = rendered.semitones if rendered is not None else 0
        self._coming = None
        self._show_reading()
        self._say_playing()
        w._refresh_save_version()

    def _release_later(self) -> None:
        self._release_timer.start()

    def _release(self) -> None:
        """Close the key versions no track plays any more, once the switch's fade has played out.
        Paused, the fade waits for the next Play, so this asks again until nothing is left."""
        mixer = self.w.mixer
        if mixer is None:
            self._release_timer.stop()
            return
        mixer.release_retired()
        if not mixer._retired:
            self._release_timer.stop()

    # ------------------------------------------------------------------ the loop
    def _now(self) -> float:
        w = self.w
        rate = w._rate()
        return w.engine.position / rate if rate else 0.0

    def set_a(self) -> None:
        state = self.state()
        state["a"] = self._now()
        if state["b"] is not None and state["b"] < state["a"]:
            state["a"], state["b"] = state["b"], state["a"]
        if state["b"] is None:
            # the first of the two clicks: the line says what comes next
            self.w._say(tr("Loop start: {0}. Click Set B where the part ends.").format(format_point(state["a"])))
        else:
            self.w._say(tr("Loop start: {0}").format(format_point(state["a"])))
        self._apply_loop()

    def set_b(self) -> None:
        w = self.w
        state = self.state()
        now = self._now()
        # B at the spot of A (both clicked with the song stopped, or Set B first at the very start)
        # would be widened to a quarter of a second that buzzes. Nothing is set, the line says what to do.
        start = state["a"] if state["a"] is not None else 0.0
        if abs(now - start) < P.MIN_LOOP_SECONDS:
            w._say(tr(B_NEEDS_A_LATER_SPOT))
            return
        state["b"] = now
        if state["a"] is None:
            state["a"] = 0.0        # Set B first: the loop starts at the beginning of the song
        if state["b"] < state["a"]:
            state["a"], state["b"] = state["b"], state["a"]
        state["loop"] = True
        self._apply_loop()
        points = self._points()
        if points is None:
            return
        w._say(tr("Loop: {0} to {1}").format(format_point(points[0]), format_point(points[1])))
        # The song is at B, which is the end of the loop, and the mixer is already a little past it
        # (what the device has buffered). The loop only catches the song from inside, so without
        # this the song would play on to its end and the new loop would seem not to work. Back to A,
        # as every A/B loop does.
        if now >= points[1] - AT_B_SECONDS:
            w.seek_seconds(points[0])

    def clear_loop(self) -> None:
        state = self.state()
        state["a"] = state["b"] = None
        state["loop"] = False
        self.w._say(tr("Loop cleared"))
        self._apply_loop()

    def toggle_loop(self) -> None:
        self._on_loop_toggled(not self.state()["loop"])

    def _on_loop_toggled(self, on: bool) -> None:
        self.state()["loop"] = bool(on)
        self._apply_loop()

    def _points(self) -> tuple[float, float] | None:
        w = self.w
        state = self.state()
        duration = w.mixer.duration_seconds if w.mixer is not None else 0.0
        return P.normalize_loop(state["a"], state["b"], duration)

    def _apply_loop(self) -> None:
        w = self.w
        mixer = w.mixer
        if mixer is None:
            return
        state = self.state()
        duration = mixer.duration_seconds
        points = self._points()
        on = self.is_on() and bool(state["loop"])
        # what Loop repeats: A to B, from A to the end with only A set, the whole song with neither
        span = P.loop_span(state["a"], state["b"], duration) if on else None
        if span is not None:
            mixer.set_loop(w._frames_of(span[0]), w._frames_of(span[1]))
        else:
            mixer.set_loop(None)
        marked = state["a"] is not None or state["b"] is not None
        if not self.is_on():
            shown_a, shown_b, shaded = None, None, False
        elif span is not None and marked:
            shown_a, shown_b, shaded = span[0], span[1], True      # the part that repeats (not the whole song)
        elif points is not None:
            shown_a, shown_b, shaded = points[0], points[1], False  # Loop off: the two lines stay
        else:
            shown_a, shown_b, shaded = state["a"], state["b"], False
        for row in w.rows:
            row.wave.set_loop(shown_a, shown_b, shaded)
        self.panel.set_loop(bool(state["loop"]), state["a"], state["b"], duration)

    # ------------------------------------------------------------------ keys
    def handle_key(self, event) -> bool:
        """The Practice keys, only while the bar is open: Up and Down transpose, 0 goes back to the
        original key, A and B set the loop, L turns it on or off, 1 to 9 mute or unmute stem n."""
        if not self.is_on() or self.w.mixer is None:
            return False
        modifiers = event.modifiers() & ~Qt.KeypadModifier
        if modifiers & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            return False
        key = event.key()
        if key in (Qt.Key_Up, Qt.Key_Down) and not modifiers & Qt.ShiftModifier:
            if self.panel.transpose_box.isEnabled():
                self.step(1 if key == Qt.Key_Up else -1)
            return True
        if event.isAutoRepeat():
            return False
        digit = self._digit(event)
        if digit == 0:
            if self.panel.transpose_box.isEnabled():
                self.reset_key()
            return True
        if digit is not None and 1 <= digit <= 9:
            if digit <= len(self.w.rows):
                self.w.rows[digit - 1].mute.toggle()
            return True
        if key == Qt.Key_A:
            self.set_a()
            return True
        if key == Qt.Key_B:
            self.set_b()
            return True
        if key == Qt.Key_L:
            self.toggle_loop()
            return True
        return False

    @staticmethod
    def _digit(event) -> int | None:
        key = event.key()
        if Qt.Key_0 <= key <= Qt.Key_9:
            return int(key - Qt.Key_0)
        if os.name == "nt":
            # the physical key: a French keyboard gives the top row's digits only with Shift
            vk = int(event.nativeVirtualKey() or 0)
            if 0x30 <= vk <= 0x39:
                return vk - 0x30
            if 0x60 <= vk <= 0x69:
                return vk - 0x60
        return None
