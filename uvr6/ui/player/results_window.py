"""The Finished Results window.

A top level window that opens the stems of a finished job and plays them
together: one row per stem with its name, mute, solo and volume over its
own waveform, every waveform on the same timeline with one playhead, the
shared transport under them, and a way to move between the source tracks
and the output groups of a batch. It is an audition tool, not an editor:
the files on disk are only ever read.

The waveforms are the way to move around: a click seeks there, a drag
scrubs. While a drag runs every playhead and the clock follow the mouse at
once and the audio seeks at most every ``SCRUB_INTERVAL_MS`` so the
backend is never flooded; the release seeks once more, exactly. Left and
Right step five seconds (thirty with Shift), Home and End go to the ends,
Space plays and pauses.

Stem files are opened on a FunctionWorker so the window stays responsive,
then handed to a StemMixer and the PlaybackController, whose engine and
QAudioSink live on the audio thread: painting, resizing and the rest of
the interface cannot starve the speaker. The peak envelopes come from the
shared WaveformCache, off the GUI thread too. Switching the track or the
output group stops playback and rebuilds the mixer.

The mix: every stem has a gain, a pan (a constant power placement for a
mono stem, a balance for a stereo one, center unchanged either way),
Mute and Solo; the mix has a master gain and the player's own limiter
(on or off, and a ceiling), which is the limiter UVR writes stems with,
with a session state of its own: the General page's limiter says what
happens to the stems Separation writes, this one says what happens to
the stereo mix being auditioned and exported, and the two are not tied
(the player starts from the General page's values). The mix is never
clipped on its way to the limiter, and a small CLIP mark turns red and stays
red once what is heard has passed full scale with the limiter off, to say
this mix would distort. Export Mix writes the mix as it is heard, with every gain,
pan, mute, solo, the master and the limiter, as WAV, FLAC or MP3, on a
worker with progress and a Cancel, never touching the stems. An instrumental
the De-mudder made has a De-mudder amount under its volume: it blends the
saved file with the one the run kept from before the De-mudder, live, and
Save De-mudder Blend writes that blend as a new file beside the saved one. The mix of
a track (gains, pans, mutes, solos) is remembered for the session, so
coming back to it in a batch finds it as it was left; the master and the
limiter belong to the window. None of it goes into saved settings.
"""
from __future__ import annotations

import os
import shutil
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSpacerItem, QVBoxLayout, QWidget,
)

from uvr6 import constants as c
from uvr6.audio import levels as L
from uvr6.inference.outputs import ResultBundle, StemOutput
from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr
from uvr6.ui.player.engine import PLAYING, PlaybackController
from uvr6.audio import output as O
from uvr6.ui.dialogs.output_conflict import ask_conflict, ask_overload
from uvr6.ui.player.export import (
    EXPORT_CANCEL, EXTENSIONS, MixExportWorker, MixSnapshot, amount_percent, blend_name, export_formats, keeps_headroom,
    mix_name, render_blend, unique_path,
)
from uvr6.ui.player.mixer import MAX_PAN, MIN_PAN, StemMixer, build_mixer
from uvr6.ui.player.practice import transposed_mix_name
from uvr6.ui.player.practice_bar import LoopWaveformView, PracticeController
from uvr6.ui.player.stem_picker import StemDragLabel
from uvr6.ui.waveform.cache import PRIORITY_NOW, WaveformCache
from uvr6.ui.waveform.view import BIG_STEP_SECONDS, STEP_SECONDS, WaveformView
from uvr6.ui.widgets.common import plain_tooltip
from uvr6.ui.widgets.common import (
    IconButton, OptionCombo, group_heading, section_label, separator, set_flag, set_role, still_label, title_label,
)
from uvr6.ui.widgets.numeric import number_box
from uvr6.ui.widgets.play_button import PlayButton
from uvr6.ui.workers import FunctionWorker, still_running

GAIN_SLIDER_MAX = 200       # percent, the mixer's 0.0 .. 2.0
DEMUD_SLIDER_MAX = 100      # percent, the De-mudder amount 0.0 .. 1.0
MASTER_SLIDER_MAX = 100     # percent, 1.0 at the top
PAN_STEPS = 100             # the pan slider runs -100 .. 100 for the mixer's -1.0 .. 1.0
PAN_DETENT = 4              # steps either side of center that snap to it
SCRUB_INTERVAL_MS = 40      # the audio follows a drag at most this often


def format_time(seconds: float) -> str:
    """0:00, 3:45, 1:02:03."""
    total = max(int(seconds), 0)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _inline_section(source: str) -> QLabel:
    """An inline FIELD LABEL beside its control (Track, Output, Master, Ceiling)."""
    return section_label(source, inline=True)


def _icon_button(image: str, tooltip: str) -> IconButton:
    button = IconButton(image)
    i18n.bind_text(button, tooltip, "setToolTip")
    button.setFocusPolicy(Qt.TabFocus)
    return button


def _toggle(text: str, tooltip: str) -> QPushButton:
    """The one letter Mute and Solo buttons: the theme's "toggle" role, a square like the icon buttons."""
    button = QPushButton(text)
    i18n.bind_text(button, tooltip, "setToolTip")
    button.setProperty("role", "toggle")
    button.setCheckable(True)
    button.setToolTip(tooltip)
    button.setCursor(Qt.PointingHandCursor)
    button.setFocusPolicy(Qt.TabFocus)
    return button


def _text_width(widget: QWidget, sample: str) -> int:
    """Room for ``sample`` in the widget's font, plus a little air."""
    return widget.fontMetrics().horizontalAdvance(sample) + theme.pixel(6)


class PanSlider(QSlider):
    """A compact pan: left to right with a detent at the center, a double click to center it."""

    pan_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Horizontal, parent)
        self.setProperty("role", "pan")
        self.setRange(-PAN_STEPS, PAN_STEPS)
        self.setValue(0)
        self.setSingleStep(1)
        self.setPageStep(10)
        self.setFocusPolicy(Qt.TabFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.valueChanged.connect(self._on_value)
        i18n.bind(self, self._retranslate)      # now, and after a language switch

    def pan(self) -> float:
        return self.value() / float(PAN_STEPS)

    def set_pan(self, pan: float) -> None:
        self.setValue(int(round(float(min(max(pan, MIN_PAN), MAX_PAN)) * PAN_STEPS)))

    def _on_value(self, value: int) -> None:
        if value != 0 and abs(value) <= PAN_DETENT and self.isSliderDown():
            self.setValue(0)       # the detent: a drag near the center lands on it
            return
        self._retranslate()
        self.pan_changed.emit(self.pan())

    def _retranslate(self) -> None:
        value = self.value()
        if value == 0:
            self.setToolTip(tr("Pan: center (double click to center)"))
        elif value < 0:
            self.setToolTip(tr("Pan: left {0}").format(-value))
        else:
            self.setToolTip(tr("Pan: right {0}").format(value))

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(0)
        event.accept()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        # the center mark under the groove, and a faint L and R at the ends: enough to read the
        # control at a glance, small enough to stay out of the way (the slider keeps its width)
        from PySide6.QtGui import QColor, QFont, QPainter

        t = theme.current()
        p = QPainter(self)
        p.setPen(QColor(t.text_faint))
        x = self.width() // 2
        p.drawLine(x, self.height() - theme.pixel(3), x, self.height())
        font = QFont(self.font())
        font.setPointSizeF(max(5.0, self.font().pointSizeF() * 0.6))
        p.setFont(font)
        band = max(theme.pixel(6), p.fontMetrics().horizontalAdvance("R") + 1)
        bottom = self.rect().adjusted(0, 0, 0, 0)
        p.drawText(bottom.adjusted(0, 0, -(self.width() - band), 0), Qt.AlignLeft | Qt.AlignBottom, "L")
        p.drawText(bottom.adjusted(self.width() - band, 0, 0, 0), Qt.AlignRight | Qt.AlignBottom, "R")
        p.end()


GAIN_DETENT = 3         # percent either side of 100 that a drag lands on 100


class GainSlider(QSlider):
    """A stem's volume, 0 to 200 percent. The slider is narrower than its range, so a drag moves
    more than one percent per pixel and could pass 100 without ever showing it. A drag near 100
    therefore lands on it, and a double click sets it. The
    arrow keys still move one percent at a time, so every value can be reached."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Horizontal, parent)
        self.setRange(0, GAIN_SLIDER_MAX)
        self.setValue(100)
        self.setSingleStep(1)
        self.setPageStep(10)
        self.setFocusPolicy(Qt.TabFocus)
        self.valueChanged.connect(self._on_value)

    def _on_value(self, value: int) -> None:
        if value != 100 and abs(value - 100) <= GAIN_DETENT and self.isSliderDown():
            self.setValue(100)

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(100)
        event.accept()


class DemudSlider(QSlider):
    """The De-mudder amount of an instrumental the De-mudder made, 0 to 100 percent:
    100 is the saved instrumental, with the De-mudder, 0 is the one the run kept
    from before it, and between the two are blended. A double click goes back to 100. The arrow
    keys move one percent, Page Up and Page Down ten, Home and End go to the ends."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Horizontal, parent)
        self.setRange(0, DEMUD_SLIDER_MAX)
        self.setValue(DEMUD_SLIDER_MAX)
        self.setSingleStep(1)
        self.setPageStep(10)
        self.setFocusPolicy(Qt.TabFocus)

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(DEMUD_SLIDER_MAX)
        event.accept()


CLIP_SETTLE_SECONDS = 0.4   # after the mix changes, what is still in the device's buffer is not counted


class ClipIndicator(QLabel):
    """CLIP: red once what the user hears has passed full scale, and it stays red, so that a
    glance before Export Mix says whether this mix needs the limiter. With the limiter on it
    stays off, because nothing that reaches the ear clips. The window rests it when the mix changes (a volume, a pan, Mute, Solo,
    the master, the limiter, another track), and a click rests it."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__("CLIP", parent)
        self.setProperty("role", "clip")
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)
        self.peak_db = -float("inf")        # the loudest over seen since the reset
        i18n.bind(self, self._retranslate)      # now, and after a language switch

    def is_lit(self) -> bool:
        return self.property("lit") == "true"

    def report(self, peak: float) -> None:
        """The loudest sample of what was heard in the last report."""
        if peak > L.FULL_SCALE:
            self.peak_db = max(self.peak_db, L.gain_to_db(peak))
            set_flag(self, "lit", True)
            self._retranslate()

    def reset(self) -> None:
        self.peak_db = -float("inf")
        self._unlight()

    def _unlight(self) -> None:
        set_flag(self, "lit", False)
        self._retranslate()

    def _retranslate(self) -> None:
        if self.peak_db > -float("inf"):
            self.setToolTip(tr("This mix went over full scale: peak {0:+.1f} dB. It will distort unless you turn it down "
                               "or turn the limiter on. Click to reset.").format(self.peak_db))
        else:
            self.setToolTip(tr("Turns red when what you hear goes over full scale, and stays red until the mix changes "
                               "or you click it. With the limiter on it stays off."))
        self.setAccessibleName(tr("Clip indicator"))
        self.setAccessibleDescription(tr("Clipping: peak {0:+.1f} dB").format(self.peak_db) if self.is_lit()
                                      else tr("No clipping"))

    def mousePressEvent(self, event) -> None:
        self.reset()
        event.accept()


REFERENCE_TIP = i18n.tr_noop("Your input, to compare with the result. It starts muted. Hold Alt or Ctrl and click S to hear it alone.")


class StemRow(QWidget):
    """[name] [M] [S] [pan] [volume slider] [100%] over the stem's waveform. An instrumental the
    De-mudder made has a second line, [De-mudder] [amount slider] [100%], under the volume."""

    gain_changed = Signal(int, float)
    pan_changed = Signal(int, float)
    mute_toggled = Signal(int, bool)
    solo_toggled = Signal(int, bool)
    amount_changed = Signal(int, float)        # the De-mudder amount, 0.0 (without it) .. 1.0 (as saved)

    reference = False               # the row of an input to compare with: it rests muted (set by the window)
    _muted_before_solo = False

    def __init__(self, index: int, name: str, tooltip: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.index = index
        self.output: StemOutput | None = None      # the saved stem this row stands for
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.header = QHBoxLayout()

        self.stem_name = name
        # the name can be dragged into the AutoMashup window, which adds the stem to the remix
        self.name = StemDragLabel(name)
        self.name.setTextFormat(Qt.PlainText)       # a stem's name comes from the model's config
        self.name.setToolTip(plain_tooltip(tooltip))
        self.mute = _toggle("M", "Mute")
        self.solo = _toggle("S", "Solo")
        # the exclusive solo (Practice) has no control of its own: the hint is where it is found
        i18n.bind_text(self.solo, "Solo. Hold Alt or Ctrl and click to hear this stem alone.", "setToolTip")
        self.slider = GainSlider()
        i18n.bind_text(self.slider, "Volume (double click for 100%)", "setToolTip")
        self.percent = QLabel("100%")
        self.percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.pan = PanSlider()
        self.header.addWidget(self.name, 1)
        self.header.addWidget(self.mute)
        self.header.addWidget(self.solo)
        self.header.addWidget(self.pan)
        self.header.addWidget(self.slider)
        self.header.addWidget(self.percent)
        self.layout_.addLayout(self.header)

        # The De-mudder amount, a slider between none and all of it:
        # only on an instrumental the De-mudder made, when the run kept the version from before it.
        # It sits under the volume, the same width, and blends the two versions live.
        self.demud_line = QWidget()
        self.demud_layout = QHBoxLayout(self.demud_line)
        self.demud_layout.setContentsMargins(0, 0, 0, 0)
        self.demud_label = QLabel()
        i18n.bind_text(self.demud_label, "De-mudder")
        self.demud_slider = DemudSlider()
        self.demud_label.setBuddy(self.demud_slider)
        i18n.bind(self.demud_slider, self._retranslate_demud)
        self.demud_percent = QLabel("100%")
        self.demud_percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.demud_layout.addStretch(1)
        self.demud_layout.addWidget(self.demud_label)
        self.demud_layout.addWidget(self.demud_slider)
        self.demud_layout.addWidget(self.demud_percent)
        self.demud_line.hide()
        self.demud_slider.valueChanged.connect(self._on_demud_slider)
        self.layout_.addWidget(self.demud_line)

        self.wave = LoopWaveformView()      # a WaveformView that can shade the Practice loop
        self.wave.set_name(name)
        self.layout_.addWidget(self.wave)
        # what a screen reader says: the stem's name on every control of its row
        i18n.bind(self, self._retranslate_names)

        # Mute and Solo are never both on for one stem:
        # turning one on turns the other off, and the mixer hears both changes
        self.mute.toggled.connect(lambda on: on and self.solo.setChecked(False))
        self.solo.toggled.connect(self._solo_changed)
        self.mute.toggled.connect(lambda on: self.mute_toggled.emit(self.index, on))
        self.solo.toggled.connect(lambda on: self.solo_toggled.emit(self.index, on))
        self.slider.valueChanged.connect(self._on_slider)
        self.pan.pan_changed.connect(lambda pan: self.pan_changed.emit(self.index, pan))
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def rescale(self) -> None:
        """Widths follow the font: the name column and the percent column never clip at any scale."""
        t = theme.current()
        self.header.setSpacing(t.panel_gap - 2)
        self.layout_.setSpacing(t.label_gap)
        self.name.setMinimumWidth(theme.pixel(110))
        self.pan.setFixedWidth(theme.pixel(64))
        self.slider.setFixedWidth(theme.pixel(140))
        self.percent.setFixedWidth(_text_width(self.percent, "200%"))
        self.demud_layout.setSpacing(t.panel_gap - 2)
        self.demud_slider.setFixedWidth(theme.pixel(140))
        self.demud_percent.setFixedWidth(_text_width(self.percent, "200%"))
        self.wave.rescale()

    def _on_slider(self, _value: int) -> None:
        # the slider's own value, not the signal's: a drag that lands on 100 sends the value it
        # passed after the 100 it landed on
        value = self.slider.value()
        self.percent.setText(f"{value}%")
        self.gain_changed.emit(self.index, value / 100.0)

    def _on_demud_slider(self, _value: int) -> None:
        value = self.demud_slider.value()
        self.demud_percent.setText(f"{value}%")
        self.amount_changed.emit(self.index, value / float(DEMUD_SLIDER_MAX))

    def offer_versions(self, amount: float = 1.0) -> None:
        """Show the De-mudder amount, set to ``amount`` (1.0: the saved instrumental) without
        sending it (the window already plays it)."""
        value = int(round(min(max(float(amount), 0.0), 1.0) * DEMUD_SLIDER_MAX))
        self.demud_slider.blockSignals(True)
        self.demud_slider.setValue(value)
        self.demud_slider.blockSignals(False)
        self.demud_percent.setText(f"{value}%")
        self.demud_line.show()

    def has_amount(self) -> bool:
        return not self.demud_line.isHidden()

    def demud_amount(self) -> float:
        return self.demud_slider.value() / float(DEMUD_SLIDER_MAX)

    def _retranslate_demud(self) -> None:
        from uvr6.ui import help_topics

        hint = tr(help_topics.simple("demud_amount"))
        self.demud_slider.setToolTip(plain_tooltip(hint + "\n" + tr("Double click for 100%.")))
        self.demud_slider.setAccessibleDescription(hint)

    def _solo_changed(self, on: bool) -> None:
        if on:
            self.solo_began()
        else:
            self.solo_ended()

    def solo_began(self) -> None:
        """Solo went on: never muted too. An input's row remembers that it was resting muted."""
        self._muted_before_solo = self.mute.isChecked()
        if self.mute.isChecked():
            self.mute.setChecked(False)

    def solo_ended(self) -> None:
        """Solo went off. An input heard alone goes back to muted (left on, it would play
        over the result at twice the level). An input the user had unmuted by hand stays as they left it."""
        if self.reference and self._muted_before_solo and not self.mute.isChecked():
            self.mute.setChecked(True)
        self._muted_before_solo = False

    def reset_mix(self) -> None:
        """Back to how the stem came up: 100 percent, center, not muted, not soloed, and the
        De-mudder at 100 percent. An input to compare with came up muted."""
        if self.has_amount():
            self.demud_slider.setValue(DEMUD_SLIDER_MAX)
        self.slider.setValue(100)
        self.pan.set_pan(0.0)
        self.solo.setChecked(False)
        self._muted_before_solo = False
        self.mute.setChecked(bool(self.reference))

    def _retranslate_names(self) -> None:
        self.mute.setAccessibleName(tr("Mute {0}").format(self.stem_name))
        self.solo.setAccessibleName(tr("Solo {0}").format(self.stem_name))
        self.slider.setAccessibleName(tr("{0} volume").format(self.stem_name))
        self.pan.setAccessibleName(tr("{0} pan").format(self.stem_name))
        self.wave.setAccessibleName(tr("{0} waveform").format(self.stem_name))
        self.demud_slider.setAccessibleName(tr("{0} De-mudder amount").format(self.stem_name))
        self._refresh_name()

    def _refresh_name(self) -> None:
        """The name says when the stem is not sounding, in words as well as in its dimmed colour."""
        if self.is_silenced():
            self.name.setText(tr("{0} (silent)").format(self.stem_name))
        else:
            self.name.setText(self.stem_name)

    def set_silenced(self, silenced: bool) -> None:
        """Dim the name when the stem is not sounding (muted, or another stem is soloed)."""
        set_flag(self.name, "silenced", silenced)
        # drawn faint, never switched off: a click on a muted stem's waveform still moves the song,
        # and the waveform keeps the keyboard
        self.wave.set_dimmed(silenced)
        self._refresh_name()

    def is_silenced(self) -> bool:
        return self.name.property("silenced") == "true"


class StemScroll(QScrollArea):
    """The list of stems. A click on a waveform leaves the keyboard on that waveform, inside this
    list, and a scroll area takes Up and Down for itself, so with more stems than fit the arrows
    would scroll the list and never reach Transpose. While ``pass_arrows()`` says so
    (Practice is open) Up and Down go on to the window. Otherwise they scroll."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.pass_arrows = lambda: False

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt name)
        if event.key() in (Qt.Key_Up, Qt.Key_Down) and self.pass_arrows():
            event.ignore()
            return
        super().keyPressEvent(event)


class ResultsWindow(QWidget):
    """Audition the stems a job wrote. One instance per main window, reused across jobs."""

    open_folder_requested = Signal(str)
    automashup_requested = Signal()     # Remix in AutoMashup: the main window asks which stems, then opens AutoMashup

    def __init__(self, parent: QWidget | None = None, cache: WaveformCache | None = None, settings=None):
        super().__init__(parent, Qt.Window)
        i18n.bind_text(self, "Finished Results", "setWindowTitle")
        self.setFocusPolicy(Qt.StrongFocus)

        self.bundle = ResultBundle()
        self.sources: list[str] = []
        self.source_index = 0
        self.groups: list[str] = []
        self.group = ""
        self.mixer: StemMixer | None = None
        self.rows: list[StemRow] = []
        self.settings = settings             # the General page: the export format and the limiter's first values
        self._mix_states: dict[tuple[str, str], dict] = {}   # (source, group) -> the stems' mix, for the session
        self._mix_files: dict[tuple[str, str], list[str]] = {}   # (source, group) -> the saved stems that mix is for
        self._clip_settle = 0.0             # until then (monotonic) a peak report is of the mix before a change
        # the De-mudder amount: every stem (source, group, stem) set below 100 percent this job, and
        # the saved stem behind every path on screen
        self._amounts: dict[tuple[str, str, str], float] = {}
        self._shown: dict[str, StemOutput] = {}
        self.last_saved_version = ""
        self._saving_version = False        # Save De-mudder Blend is writing (the link waits for it)
        self._loaded_key: tuple[str, str] | None = None       # the track the mixer on screen belongs to
        self._export: MixExportWorker | None = None
        self._export_headroom = False
        self._export_format = ""
        self._conflict_asker = None
        self._overload_asker = None
        self.last_export = None             # the ExportResult of the last Export Mix
        self.engine = PlaybackController(self)
        self.cache = cache if cache is not None else WaveformCache(self)
        self._own_cache = cache is None
        self._workers: list[FunctionWorker] = []
        self._load_serial = 0
        self._loading = False
        self._scrubbing = False
        self._scrub_pending: int | None = None
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(SCRUB_INTERVAL_MS)
        self._scrub_timer.timeout.connect(self._flush_scrub)
        self.seeks: int = 0    # audio seeks issued

        self._build()
        self.engine.position_changed.connect(self._on_position)
        self.engine.peak_changed.connect(self._on_peak)
        self.engine.state_changed.connect(self._on_state)
        self.engine.error.connect(self._on_error)
        self.cache.ready.connect(self._on_peaks_ready)
        from uvr6.ui.dialogs.window_fit import TextSizeFit

        # the window's size follows the Text Size the way the Settings Guide's does, growing and
        # shrinking with it
        self._fit = TextSizeFit(self, 760, 620, 640, self._least_height())
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self._apply_limiter_defaults()
        self._show_empty()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.root = QVBoxLayout(self)

        self.title = title_label("Finished Results", translate=False)
        self._title_text = ""
        i18n.bind(self.title, lambda: self.title.setText(self._title_text or tr("Finished Results")))
        self.root.addWidget(self.title)
        self.title_gap = QSpacerItem(0, 0)      # the TITLE role's room to the first content (set in rescale)
        self.root.addItem(self.title_gap)

        self.track_heading = _inline_section("Track")
        self.group_heading = _inline_section("Output")

        self.track_row = QHBoxLayout()
        self.track_row.addWidget(self.track_heading)
        self.prev_button = _icon_button("chevron_left.svg", "Previous track")
        self.prev_button.clicked.connect(lambda: self.select_source(self.source_index - 1))
        self.track_combo = OptionCombo()
        self.track_combo.currentIndexChanged.connect(self._on_track_combo)
        self.next_button = _icon_button("chevron_right.svg", "Next track")
        self.next_button.clicked.connect(lambda: self.select_source(self.source_index + 1))
        self.track_label = QLabel("")
        self.track_label.setProperty("role", "status")       # "Track 1 of 3": a reading, at its own width
        self.track_row.addWidget(self.prev_button)
        self.track_row.addWidget(self.track_combo, 1)
        self.track_row.addWidget(self.next_button)
        self.track_row.addWidget(self.track_label)
        self.root.addLayout(self.track_row)

        self.group_row = QWidget()
        self.group_layout = QHBoxLayout(self.group_row)
        self.group_layout.setContentsMargins(0, 0, 0, 0)
        self.group_layout.addWidget(self.group_heading)
        self.group_combo = OptionCombo()
        self.group_combo.currentIndexChanged.connect(self._on_group_combo)
        self.group_layout.addWidget(self.group_combo, 1)
        self.root.addWidget(self.group_row)
        self.group_row.hide()

        self.stems_heading = group_heading("Stems")      # the GROUP HEADING: its rule is the separator
        self.root.addWidget(self.stems_heading)

        self.scroll = StemScroll()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        i18n.bind_text(self.scroll, "Stems", "setAccessibleName")
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.rows_host = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_host)
        self.rows_layout.addStretch(1)
        self.scroll.setWidget(self.rows_host)
        self.root.addWidget(self.scroll, 1)

        # Practice (GitHub issue 2445): a bar in the separator's place, shut by
        # default. Open, its two rows (key and loop) appear under it. Open means on, shut means off.
        self.practice = PracticeController(self)
        self.scroll.pass_arrows = self.practice.is_on      # Up and Down are Transpose while Practice is open
        self.root.addWidget(self.practice.bar)
        self.root.addWidget(self.practice.panel)

        self.transport = QHBoxLayout()
        self.play_button = PlayButton()
        self.play_button.setFocusPolicy(Qt.TabFocus)
        i18n.bind(self.play_button, self._retranslate_play)
        self.play_button.clicked.connect(lambda: self.engine.toggle())
        self.stop_button = _icon_button("stop.svg", "Stop")
        self.stop_button.clicked.connect(lambda: self.engine.stop())
        self.position_label = QLabel("0:00 / 0:00")
        self.position_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.position_label.setProperty("role", "value")
        self.master_heading = _inline_section("Master")
        self.master_slider = QSlider(Qt.Horizontal)
        self.master_slider.setRange(0, MASTER_SLIDER_MAX)
        self.master_slider.setValue(MASTER_SLIDER_MAX)
        self.master_slider.setFocusPolicy(Qt.TabFocus)
        i18n.bind_text(self.master_slider, "Master volume", "setToolTip")
        self.master_slider.valueChanged.connect(self._on_master)
        self.master_label = QLabel("100%")
        self.master_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.clip = ClipIndicator()
        # every stem back to 100 percent, center, Mute and Solo off
        self.reset_button = QPushButton()
        i18n.bind_text(self.reset_button, "Reset Mix")
        i18n.bind_text(self.reset_button, "Sets every stem back to 100% volume and center pan, turns Mute and Solo off, and "
                                          "sets the De-mudder back to 100%. "
                                          "The master volume and the limiter stay as they are set.", "setToolTip")
        self.reset_button.setCursor(Qt.PointingHandCursor)
        self.reset_button.clicked.connect(self.reset_mix)
        self.transport.addWidget(self.play_button)
        self.transport.addWidget(self.stop_button)
        self.transport.addWidget(self.position_label)
        self.transport.addWidget(self.clip)
        self.transport.addWidget(self.reset_button)
        self.transport.addStretch(1)
        self.transport.addWidget(self.master_heading)
        self.transport.addWidget(self.master_slider)
        self.transport.addWidget(self.master_label)
        self.root.addLayout(self.transport)

        # the mix row: the player's own limiter, and the export of the mix as it sounds
        self.mix_row = QHBoxLayout()
        self.limiter_check = QCheckBox()
        i18n.bind_text(self.limiter_check, "Limiter")
        i18n.bind_text(self.limiter_check, "Keep the mix under the ceiling, the way the stems are limited (the "
                                           "General page's limiter is for the stems Separation writes, this one "
                                           "is for the mix you hear and export)", "setToolTip")
        self.limiter_check.toggled.connect(self._on_limiter_changed)
        self.ceiling_heading = _inline_section("Ceiling")
        self.ceiling_spin = number_box(L.MIN_CEILING_DB, L.MAX_CEILING_DB, "limiter_ceiling_db", step=0.5, decimals=1, suffix=" dB")
        self.ceiling_spin.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        i18n.bind_text(self.ceiling_spin, "The loudest the limited mix gets, in dB below full scale", "setToolTip")
        self.ceiling_spin.valueChanged.connect(self._on_limiter_changed)
        self.export_button = QPushButton()
        i18n.bind_text(self.export_button, "Export Mix...")
        i18n.bind_text(self.export_button, "Write the mix as you hear it (every gain, pan, mute, solo, the master and "
                                           "the limiter) to a new file. The stems are never changed.", "setToolTip")
        self.export_button.setProperty("role", "outline")
        self.export_button.setCursor(Qt.PointingHandCursor)
        self.export_button.clicked.connect(self._on_export_clicked)
        self.export_progress = QProgressBar()
        self.export_progress.setRange(0, 1000)
        self.export_progress.setTextVisible(False)
        self.export_progress.setProperty("role", "download")
        self.export_progress.hide()
        self.mix_row.addWidget(self.limiter_check)
        self.mix_row.addWidget(self.ceiling_heading)
        self.mix_row.addWidget(self.ceiling_spin)
        # shown while a stem's De-mudder amount is under 100 percent: the blend being heard, saved
        # as a new file
        self.save_version_button = QPushButton()
        i18n.bind_text(self.save_version_button, "Save De-mudder Blend")
        i18n.bind_text(self.save_version_button, "Saves the instrumental you are hearing, at the De-mudder amount "
                                                 "you set, as a new file next to the saved one. The amount is in "
                                                 "its name. Nothing is replaced.", "setToolTip")
        self.save_version_button.setCursor(Qt.PointingHandCursor)
        self.save_version_button.clicked.connect(self._on_save_version_clicked)
        self.save_version_button.hide()
        self.mix_row.addStretch(1)
        self.mix_row.addWidget(self.save_version_button)
        self.mix_row.addWidget(self.export_progress, 1)
        # the stems of this run, straight into AutoMashup: the main window
        # asks which ones (Choose Stems) and opens the AutoMashup window with them
        self.mashup_button = QPushButton()
        i18n.bind_text(self.mashup_button, "Remix in AutoMashup")
        i18n.bind(self.mashup_button, self._retranslate_mashup)
        self.mashup_button.setProperty("role", "outline")
        self.mashup_button.setCursor(Qt.PointingHandCursor)
        self.mashup_button.clicked.connect(self.automashup_requested.emit)
        self.mix_row.addWidget(self.mashup_button)
        self.mix_row.addWidget(self.export_button)
        self.root.addLayout(self.mix_row)

        # the one line under the transport: a STATUS (loading, exporting, exported) or a CONDITION
        # (no audio output device, a file that could not be opened), never moving the row
        self.bottom = QHBoxLayout()
        self.hint = still_label("", lines=1)
        self.hint.setProperty("role", "status")
        self.open_folder_button = QPushButton()
        i18n.bind_text(self.open_folder_button, "Open Output Folder")
        self.open_folder_button.setProperty("role", "outline")
        self.open_folder_button.setCursor(Qt.PointingHandCursor)
        self.open_folder_button.clicked.connect(self._open_folder)
        self.bottom.addWidget(self.hint, 1)
        self.bottom.addWidget(self.open_folder_button)
        self.root.addLayout(self.bottom)

    def rescale(self) -> None:
        """Every hand set size follows the theme: margins (the shared surface rule), gaps, the
        heading column, the time and percent columns (from the font) and the master slider."""
        from uvr6.ui.windows import surface_margins

        t = theme.current()
        gap = t.inline_gap
        side, top = surface_margins()
        # never more than the screen has. 640 wide: a stem's row fits beside the
        # scroll bar. The size follows a new Text Size here, before anything below can grow it
        self._fit.least = (640, self._least_height())
        self._fit.rescale()
        self.root.setContentsMargins(side, top, side, top)
        self.root.setSpacing(gap)
        self.title_gap.changeSize(0, max(0, t.row_gap + 2 - gap))    # the title sits row_gap + 2 over the first row
        self.root.invalidate()
        for layout in (self.track_row, self.group_layout, self.transport, self.mix_row, self.bottom):
            layout.setSpacing(gap)
        # measured in the font its role gives it: before the first polish the window's plain font is
        # narrower
        self.clip.ensurePolished()
        self.clip.setFixedWidth(_text_width(self.clip, "CLIP") + theme.pixel(4))
        self.ceiling_spin.setFixedWidth(_text_width(self.ceiling_spin, "-20.0 dB") + theme.pixel(44))
        self.export_progress.setFixedWidth(theme.pixel(140))
        self.export_progress.setFixedHeight(theme.pixel(6))
        self.rows_layout.setContentsMargins(0, 2, 0, 2)
        self.rows_layout.setSpacing(t.panel_gap)
        for heading in (self.track_heading, self.group_heading):
            heading.ensurePolished()
        heading_width = max(self.track_heading.sizeHint().width(), self.group_heading.sizeHint().width())
        self.track_heading.setFixedWidth(heading_width)
        self.group_heading.setFixedWidth(heading_width)
        self.position_label.setMinimumWidth(_text_width(self.position_label, "00:00 / 00:00"))
        self.master_slider.setFixedWidth(theme.pixel(110))
        self.master_label.setFixedWidth(_text_width(self.master_label, "100%"))
        self._match_action_buttons()
        self._fit_mix_row()
        for row in self.rows:
            row.rescale()

    def _fit_mix_row(self) -> None:
        """The window is never narrower than its mix row needs. In English that is under the 640 the
        window keeps anyway. A language with longer words gets a wider smallest size, so Remix in
        AutoMashup and Export Mix are never cut."""
        from uvr6.ui.windows import surface_margins

        side, _top = surface_margins()
        for widget in (self.limiter_check, self.ceiling_heading, self.mashup_button, self.save_version_button):
            widget.ensurePolished()
        # one thing sits to the left of Export Mix at a time: Remix in AutoMashup, Save De-mudder
        # Blend or the export's progress
        slot = max(self.mashup_button.sizeHint().width(), self.save_version_button.sizeHint().width(),
                   self.export_progress.maximumWidth())
        needed = (2 * side + self.limiter_check.sizeHint().width() + self.ceiling_heading.sizeHint().width()
                  + self.ceiling_spin.maximumWidth() + slot + max(self.export_button.minimumWidth(), self.export_button.sizeHint().width())
                  + 5 * self.mix_row.spacing())
        self._fit.least = (640, self._least_height())
        self._fit.raise_minimum(max(theme.pixel(640), needed), theme.pixel(self._least_height()))

    def _least_height(self) -> int:
        """420, or 500 while Practice is open, so a stem and its waveform stay in view over its rows."""
        practice = getattr(self, "practice", None)
        return 500 if practice is not None and practice.is_on() else 420

    # ------------------------------------------------------------------ public API
    def show_results(self, bundle: ResultBundle, title: str = "", activate: bool = True) -> None:
        """Load a job's outputs and bring the window up. The first source is selected. A window that
        opens by itself at a job's end (``activate`` False) comes up without taking the keyboard
        from whatever the user is doing."""
        self.bundle = bundle
        self.sources = bundle.sources()
        self._title_text = title or ""
        self.title.setText(title or tr("Finished Results"))
        self.track_combo.blockSignals(True)
        self.track_combo.clear()
        for source in self.sources:
            self.track_combo.addItem(os.path.basename(source) or tr("Untitled"))
        self.track_combo.blockSignals(False)
        self.source_index = 0
        self.group = ""
        self._amounts.clear()
        self._load_current()
        if not activate:
            # results arriving by themselves never take the keyboard, whether the window comes up
            # now or was up already with the last run's stems
            if not self.isVisible():
                self.setAttribute(Qt.WA_ShowWithoutActivating, True)
                self.show()
                self.setAttribute(Qt.WA_ShowWithoutActivating, False)
                self.raise_()
            return
        if self.isMinimized():
            # on the taskbar: the button brings it back, as the Settings Guide's does
            self.setWindowState((self.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus(Qt.OtherFocusReason)    # the window takes the keys (Space, the arrows), no control lights up

    def holds_files(self) -> bool:
        """Whether stems are loaded or on their way (their files are open while they are)."""
        return self.mixer is not None or self._loading

    def release_files(self) -> None:
        """Stop playing and close the stems: a run is about to replace them, and Windows cannot
        replace a file that is open. The window stays up with nothing to play until ``reload`` or
        the next results."""
        self.practice.unloading()
        self._end_scrub()
        self._remember_mix()
        self.engine.load(None)
        self._drop_mixer()
        self._clear_rows()
        self._show_time(0)
        self._load_serial += 1          # a load still on its way is not shown (it would open the files again)
        self._loading = False
        self._set_transport_enabled(False)
        self._say(tr("No output files to play"))      # Play is off, and the line says why (as with empty stems)

    def reload(self) -> None:
        """Load the track on show again (after ``release_files``)."""
        if self.sources and self.mixer is None and not self._loading:
            self._load_current()

    def select_source(self, index: int) -> None:
        if not self.sources or not 0 <= index < len(self.sources) or index == self.source_index:
            return
        self.source_index = index
        self._load_current()

    def select_group(self, group: str) -> None:
        if group not in self.groups or group == self.group:
            return
        self.group = group
        self._load_current()

    def is_loading(self) -> bool:
        return self._loading

    @property
    def current_outputs(self) -> list[StemOutput]:
        if not self.sources:
            return []
        return self.bundle.for_source(self.sources[self.source_index], self.group)

    @staticmethod
    def _version_key(output: StemOutput) -> tuple[str, str, str]:
        return (output.source_path, output.group, output.stem)

    @staticmethod
    def has_alternate(output: StemOutput) -> bool:
        path = getattr(output, "alternate_path", "")
        return bool(path) and os.path.isfile(path)

    def playing_outputs(self) -> list[StemOutput]:
        """The outputs the player opens: the saved stems, each with the version its run kept from
        before the De-mudder, which the mixer blends in at the stem's De-mudder amount."""
        playing = list(self.current_outputs)
        self._shown = {output.path: output for output in playing}
        return playing

    def _amount_row(self, stem: str) -> StemRow | None:
        for row in self.rows:
            if row.stem_name == stem and row.has_amount():
                return row
        return None

    def demudder_amount(self, stem: str) -> float | None:
        """The De-mudder amount of the stem on screen, 0.0 to 1.0. None when it has no slider."""
        row = self._amount_row(stem)
        return row.demud_amount() if row is not None else None

    def set_demudder_amount(self, stem: str, amount: float) -> bool:
        """Set the stem's De-mudder amount (0.0 to 1.0), as the slider would. False when it has none."""
        row = self._amount_row(stem)
        if row is None:
            return False
        row.demud_slider.setValue(int(round(min(max(float(amount), 0.0), 1.0) * DEMUD_SLIDER_MAX)))
        return True

    def _blend_row(self) -> int:
        """The row on screen whose De-mudder amount is under 100 percent (-1: none)."""
        for row in self.rows:
            if row.has_amount() and row.demud_slider.value() < DEMUD_SLIDER_MAX:
                return row.index
        return -1

    def _refresh_save_version(self) -> None:
        # not while a mix is exported: the export's progress takes the place
        self.save_version_button.setVisible(self._blend_row() >= 0 and self._export is None)
        # Remix in AutoMashup shares that place: it sends the saved stems, so it steps aside while a
        # blend that is not a file yet is being heard, and while a mix is exported
        # and while Practice plays the song in another key: AutoMashup takes the saved files, which
        # are in the original key
        self.mashup_button.setVisible(self._blend_row() < 0 and self._export is None and not self.practice.transposed())

    def _on_save_version_clicked(self) -> None:
        self.save_version(self._blend_row())

    def _on_row_amount(self, index: int, amount: float) -> None:
        """The De-mudder slider moved: the mixer blends the two versions from the next block on,
        without stopping or reloading."""
        if not 0 <= index < len(self.rows) or self.rows[index].output is None:
            return
        key = self._version_key(self.rows[index].output)
        if amount >= 1.0:
            self._amounts.pop(key, None)
        else:
            self._amounts[key] = float(amount)
        if self.mixer is not None and index < len(self.mixer.tracks):
            self.mixer.set_amount(index, amount)
        self._mix_changed()
        self._refresh_save_version()

    def save_version(self, index: int) -> str:
        """Save the instrumental at its De-mudder amount next to the saved one, under a name of its
        own that says the amount (``(De-mudder 60%)``, ``(No De-mudder)`` at 0). The path it is
        being written to, or "" when there is nothing to save."""
        if not 0 <= index < len(self.rows) or self.rows[index].output is None:
            return ""
        if self._saving_version:
            return ""       # one save at a time: a second click would pick the same free name
        row = self.rows[index]
        output = row.output
        if not self.has_alternate(output):
            self._say(tr("The version without the De-mudder is no longer available"), condition=True)
            return ""
        amount = row.demud_amount()
        if amount_percent(amount) >= DEMUD_SLIDER_MAX:
            return ""       # that is the saved file
        target = O.unique_path(blend_name(output.path, amount))
        source = output.alternate_path
        bitrate = str(getattr(self.settings, "mp3_bit_set", "320k") or "320k") if self.settings is not None else "320k"
        flac_level = O.flac_level(getattr(self.settings, "flac_compression_level", O.FLAC_DEFAULT_LEVEL)) \
            if self.settings is not None else O.FLAC_DEFAULT_LEVEL
        preserve = bool(getattr(self.settings, "is_preserve_metadata", True)) if self.settings is not None else True

        def copy() -> str:
            if amount_percent(amount) == 0:
                # without the De-mudder: the kept file itself, not encoded again
                shutil.copyfile(source, target)
                return target
            tags = None
            if preserve and output.source_path:
                from uvr6.audio import metadata as M

                tags = M.output_tags(output.source_path, output.stem)
            return render_blend(output, amount, target, bitrate, flac_level, tags=tags).path

        def done(path: str) -> None:
            self._end_version_save()
            self.last_saved_version = path
            self._say(tr("Saved: {0}").format(os.path.basename(path)))

        def fail(message: str) -> None:
            self._end_version_save()
            self._say(tr("Could not save: {0}").format(message), condition=True)

        self._saving_version = True
        self.save_version_button.setEnabled(False)
        worker = FunctionWorker(copy, self, on_done=done, on_fail=fail)
        worker.finished.connect(self._reap_workers)
        self._workers.append(worker)
        worker.start()
        return target

    def _end_version_save(self) -> None:
        self._saving_version = False
        self.save_version_button.setEnabled(True)

    @property
    def output_folder(self) -> str:
        outputs = self.current_outputs or self.bundle.outputs
        if not outputs:
            return ""
        # the listening copy of a MIDI file lives in the temporary folder: the folder that is
        # opened, and where the player saves, is the one the MIDI file itself is in
        from uvr6.audio import midi_preview

        path = midi_preview.made_from(outputs[0].path) or outputs[0].path
        return os.path.dirname(os.path.abspath(path))

    def waveforms(self) -> list[WaveformView]:
        return [row.wave for row in self.rows]

    # ------------------------------------------------------------------ Remix in AutoMashup
    def _retranslate_mashup(self) -> None:
        from uvr6.ui import help_topics
        from uvr6.ui.widgets.common import tooltip_html

        hint = tr(help_topics.simple("automashup_from_results"))
        self.mashup_button.setToolTip(tooltip_html([hint]))     # as rich text, so a long hint wraps
        self.mashup_button.setAccessibleDescription(hint)

    def current_source(self) -> str:
        """The song on screen ("" when there is none)."""
        return self.sources[self.source_index] if self.sources and 0 <= self.source_index < len(self.sources) else ""

    def mix_by_file(self) -> dict:
        """How every stem stands in the player, by its saved file: its volume, and whether it is
        silent (muted, or another stem of its track is soloed). Only tracks that were shown have a
        mix. AutoMashup's Choose Stems starts from it."""
        from uvr6.tools.automashup_results import StemMix

        self._remember_mix()
        found: dict[str, StemMix] = {}
        for key, state in self._mix_states.items():
            files = self._mix_files.get(key) or []
            soloed = any(state["solos"][:len(files)])
            for i, path in enumerate(files):
                if i < len(state["gains"]):
                    silent = bool(state["mutes"][i]) or (soloed and not state["solos"][i])
                    found[path] = StemMix(gain=float(state["gains"][i]), silent=silent)
        return found

    # ------------------------------------------------------------------ loading
    def _load_current(self) -> None:
        self.practice.unloading()
        self._end_scrub()
        self._remember_mix()
        self.engine.load(None)
        self._drop_mixer()
        self._clear_rows()
        self._show_time(0)
        # a peak report of the mix before the switch can still be on its way from the audio thread
        self._clip_settle = time.monotonic() + CLIP_SETTLE_SECONDS
        self.clip.reset()
        self._load_serial += 1
        if not self.sources:
            self._show_empty()
            return
        source = self.sources[self.source_index]
        self.groups = self.bundle.groups(source)
        if self.group not in self.groups:
            self.group = self.groups[0] if self.groups else ""
        self._fill_group_combo()
        self._update_nav()
        outputs = self.playing_outputs()
        self._set_transport_enabled(False)
        self._say(tr("Loading..."))
        self._loading = True
        serial = self._load_serial
        worker = FunctionWorker(lambda: build_mixer(outputs, with_references=True), self,
                                on_done=lambda mixer: self._on_loaded(serial, mixer),
                                on_fail=lambda message: self._on_load_failed(serial, message))
        worker.finished.connect(self._reap_workers)
        self._workers.append(worker)
        worker.start()

    def _on_loaded(self, serial: int, mixer: StemMixer) -> None:
        if serial != self._load_serial:
            mixer.close()      # the user moved on while this one was opening
            return
        self._loading = False
        self.mixer = mixer
        self._loaded_key = self._mix_key()
        self.engine.load(mixer)
        self.engine.set_master_gain(self.master_slider.value() / float(MASTER_SLIDER_MAX))
        duration = mixer.duration_seconds
        for index, track in enumerate(mixer.tracks):
            tooltip = track.path if not track.group else f"{track.group}\n{track.path}"
            if getattr(track, "detail", ""):
                tooltip = f"{tooltip}\n{track.detail}"
            if getattr(track, "reference", False):
                tooltip = f"{tooltip}\n{tr(REFERENCE_TIP)}"
            row = StemRow(index, track.name, tooltip)
            row.output = self._shown.get(track.path)
            if row.output is not None and track.partner is not None:
                amount = self._amounts.get(self._version_key(row.output), 1.0)
                row.offer_versions(amount)
                mixer.set_amount(index, amount)
                row.amount_changed.connect(self._on_row_amount)
            row.gain_changed.connect(self._on_row_gain)
            row.pan_changed.connect(self._on_row_pan)
            row.mute_toggled.connect(self._on_row_mute)
            row.solo_toggled.connect(self._on_row_solo)
            row.solo.clicked.connect(lambda *_checked, row=row: self._on_solo_clicked(row.index))   # Alt or Ctrl: that stem alone
            # every waveform on the mixer's timeline, so the playheads line up across stems: a
            # shorter stem's envelope covers only its part of the row
            row.wave.set_duration(duration, fixed=True)
            row.wave.set_peaks(self._row_peaks(track, self.cache.request(track.path, PRIORITY_NOW)))
            row.wave.seek_requested.connect(self._on_wave_seek)
            row.wave.scrubbed.connect(self._on_wave_scrub)
            row.wave.scrub_started.connect(self._on_scrub_started)
            row.wave.scrub_finished.connect(self._on_scrub_finished)
            self.rows_layout.insertWidget(self.rows_layout.count() - 1, row)
            self.rows.append(row)
            if getattr(track, "reference", False):
                row.reference = True
                row.mute.setChecked(True)       # the result plays alone, the input is one click away
        self._restore_mix()
        self._on_position(0)
        self._set_transport_enabled(mixer.frames > 0)
        self._refresh_save_version()
        if mixer.errors:
            self._say(tr("Could not open: {0}").format(", ".join(mixer.errors)), condition=True)
        elif not mixer.tracks or mixer.frames == 0:
            # files with no audio in them open, and Play, Stop and Export Mix are off: the line
            # says why
            self._say(tr("No output files to play"), condition=True)
        elif not self.engine.is_available:
            self._say(tr("No audio output device"), condition=True)
        else:
            self._say("")
        self.practice.loaded()      # Practice open: this track's key, transpose and loop

    def _on_load_failed(self, serial: int, message: str) -> None:
        if serial != self._load_serial:
            return
        self._loading = False
        self._set_transport_enabled(False)
        self._say(tr("Could not open the results: {0}").format(message), condition=True)

    def _on_peaks_ready(self, path: str) -> None:
        if self.mixer is None:
            return
        for row, track in zip(self.rows, self.mixer.tracks):
            if track.path == path:
                row.wave.set_peaks(self._row_peaks(track, self.cache.peaks(path)))

    def _row_peaks(self, track, peaks):
        """The picture a row shows. An input to compare with shows the part of its file it plays (a processing
        range, Sample Mode) and never more than the results' length, so the picture and the playhead agree
        with what is heard."""
        if peaks is None or not getattr(track, "reference", False) or self.mixer is None:
            return peaks
        try:
            from dataclasses import replace

            window = getattr(track, "window", None)
            start = float(window[0]) if window else 0.0
            end = float(window[1]) if window else float(peaks.duration)
            end = min(end, start + self.mixer.duration_seconds, float(peaks.duration))
            if start <= 0.0 and end >= float(peaks.duration):
                return peaks
            if end <= start or peaks.bins == 0 or peaks.duration <= 0:
                return peaks
            first = int(min(max(start / peaks.duration, 0.0), 1.0) * peaks.bins)
            last = max(first + 1, int(min(max(end / peaks.duration, 0.0), 1.0) * peaks.bins + 0.5))
            last = min(last, peaks.bins)
            return replace(peaks, mins=peaks.mins[first:last], maxs=peaks.maxs[first:last], duration=end - start,
                           frames=int(round((end - start) * peaks.samplerate)))
        except Exception:  # noqa: BLE001 (the whole file's picture then)
            import logging

            logging.getLogger(__name__).exception("the picture of an input's part could not be made")
            return peaks

    def _reap_workers(self) -> None:
        self._workers = [w for w in self._workers if still_running(w)]

    def _show_empty(self) -> None:
        self._loading = False
        self.groups = []
        self.group_row.hide()
        self.track_label.setText("")
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self._show_time(0)
        self._set_transport_enabled(False)
        self.open_folder_button.setEnabled(bool(self.bundle.outputs))
        self.mashup_button.setEnabled(bool(self.bundle.outputs))
        self._say(tr("No output files to play"))

    def _drop_mixer(self) -> None:
        if self.mixer is not None:
            self.mixer.close()
            self.mixer = None
        self._loaded_key = None

    def _clear_rows(self) -> None:
        for row in self.rows:
            self.rows_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self.rows = []
        self.save_version_button.hide()
        self.mashup_button.setVisible(self._export is None)

    def _fill_group_combo(self) -> None:
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        for group in self.groups:
            # the English name: the box shows its translation and follows a language switch
            self.group_combo.addItem(group or i18n.tr_noop("Main Output"))
        self.group_combo.setCurrentIndex(self.groups.index(self.group) if self.group in self.groups else 0)
        self.group_combo.blockSignals(False)
        self.group_row.setVisible(len(self.groups) > 1)

    def _update_nav(self) -> None:
        total = len(self.sources)
        self.track_combo.blockSignals(True)
        self.track_combo.setCurrentIndex(self.source_index)
        self.track_combo.blockSignals(False)
        self.track_label.setText(tr("Track {0} of {1}").format(self.source_index + 1, total) if total > 1 else "")
        self.prev_button.setEnabled(self.source_index > 0)
        self.next_button.setEnabled(self.source_index < total - 1)
        self.track_combo.setEnabled(total > 0)
        self.open_folder_button.setEnabled(bool(self.output_folder))
        self.mashup_button.setEnabled(bool(self.bundle.outputs))

    def _set_transport_enabled(self, enabled: bool) -> None:
        for widget in (self.play_button, self.stop_button):
            widget.setEnabled(enabled)
        self.export_button.setEnabled(enabled or self._export is not None)

    # ------------------------------------------------------------------ the mix of a track, for the session
    def _match_action_buttons(self) -> None:
        """Export Mix and Open Output Folder sit one over the other at the right edge: they are the
        same width, the wider label's. Export Mix keeps it while it reads
        Cancel."""
        buttons = (self.export_button, self.open_folder_button)
        for button in buttons:
            button.setMinimumWidth(0)
            button.ensurePolished()
        width = 0
        for button, text in ((self.export_button, tr("Export Mix...")), (self.open_folder_button, tr("Open Output Folder"))):
            shown = button.text()
            button.setText(text)
            width = max(width, button.sizeHint().width())
            button.setText(shown)
        for button in buttons:
            button.setMinimumWidth(width)

    def _mix_key(self) -> tuple[str, str]:
        return (self.sources[self.source_index] if self.sources else "", self.group)

    def _remember_mix(self) -> None:
        """Keep the stems' gains, pans, mutes and solos of the track on screen (the master and the
        limiter belong to the window)."""
        if self.mixer is None or not self.rows or self._loaded_key is None:
            return
        self._mix_states[self._loaded_key] = {
            "gains": [t.gain for t in self.mixer.tracks], "pans": [t.pan for t in self.mixer.tracks],
            "mutes": [t.muted for t in self.mixer.tracks], "solos": [t.solo for t in self.mixer.tracks]}
        # an input heard alone was resting muted before its Solo: kept beside the mix, so Solo off mutes it
        # again after a visit to another track too
        rested = self.__dict__.setdefault("_mix_rested", {})
        rested[self._loaded_key] = {row.index: bool(getattr(row, "_muted_before_solo", False)) for row in self.rows}
        self._mix_files[self._loaded_key] = self._row_files()

    def _row_files(self) -> list[str]:
        """The saved stem behind every row, in order. The inputs to compare with are left out: one that is
        gone at the next visit does not make the stems forget their mix."""
        return [row.output.path if row.output is not None else track.path
                for row, track in zip(self.rows, self.mixer.tracks)
                if not getattr(track, "reference", False)] if self.mixer is not None else []

    def _restore_mix(self) -> None:
        state = self._mix_states.get(self._mix_key())
        if state is None or self.mixer is None:
            return
        if self._mix_files.get(self._mix_key()) != self._row_files():
            # another job on the same song wrote other files: the mix remembered for the last job's
            # stems does not belong to these, they start at 100 percent, center, not muted
            return
        for row, track in zip(self.rows, self.mixer.tracks):
            i = row.index
            if i < len(state["gains"]):
                row.slider.setValue(int(round(state["gains"][i] * 100)))
                row.pan.set_pan(state["pans"][i])
                row.mute.setChecked(bool(state["mutes"][i]))
                row.solo.setChecked(bool(state["solos"][i]))
                if self.__dict__.get("_mix_rested", {}).get(self._mix_key(), {}).get(i):
                    row._muted_before_solo = True
        self._refresh_row_states()

    def mix_state(self, source: str, group: str = "") -> dict | None:
        """The remembered mix of a track (None when it was never touched or shown)."""
        return self._mix_states.get((source, group))

    # ------------------------------------------------------------------ track and group pickers
    def _on_track_combo(self, index: int) -> None:
        self.select_source(index)

    def _on_group_combo(self, index: int) -> None:
        if 0 <= index < len(self.groups):
            self.select_group(self.groups[index])

    # ------------------------------------------------------------------ stem rows
    def _on_row_gain(self, index: int, gain: float) -> None:
        if self.mixer is not None and index < len(self.mixer.tracks):
            self.mixer.set_gain(index, gain)
        self._mix_changed()

    def _on_row_pan(self, index: int, pan: float) -> None:
        self.engine.set_pan(index, pan)
        self._mix_changed()

    def _on_row_mute(self, index: int, muted: bool) -> None:
        if self.mixer is not None and index < len(self.mixer.tracks):
            self.mixer.set_muted(index, muted)
            self._refresh_row_states()
        self._mix_changed()

    def _on_row_solo(self, index: int, solo: bool) -> None:
        if self.mixer is not None and index < len(self.mixer.tracks):
            self.mixer.set_solo(index, solo)
            self._refresh_row_states()
        self._mix_changed()

    def _on_solo_clicked(self, index: int) -> None:
        """A Solo button was clicked by hand (after ``_on_row_solo`` took its new state): with Alt or
        Ctrl held, that stem alone. Asked on the click, not on the toggle: a mix put back for a
        track, or Reset Mix, sets the buttons too, and a Ctrl or Alt that happens to be down at that
        moment (a shortcut of another program) must not turn that into an exclusive solo."""
        from PySide6.QtGui import QGuiApplication

        exclusive = QGuiApplication.keyboardModifiers() & (Qt.AltModifier | Qt.ControlModifier | Qt.MetaModifier)
        if exclusive and self.mixer is not None and 0 <= index < len(self.rows):
            self.solo_only(index, self.rows[index].solo.isChecked())

    def solo_only(self, index: int, solo: bool = True) -> None:
        """Exclusive solo (Alt+click or Ctrl+click on S, Practice): this stem alone,
        every other Solo off. The same click on the only soloed stem turns its Solo off."""
        others = [row for row in self.rows if row.index != index and row.solo.isChecked()]
        keep = solo or bool(others)
        for row in self.rows:
            want = keep and row.index == index
            if row.solo.isChecked() != want:
                row.solo.blockSignals(True)
                row.solo.setChecked(want)
                row.solo.blockSignals(False)
            if self.mixer is not None and row.index < len(self.mixer.tracks):
                self.mixer.set_solo(row.index, want)
            if want:
                if row.mute.isChecked():
                    row.solo_began()            # a soloed stem is never muted too (StemRow), the mixer told
            else:
                row.solo_ended()                # an input that was heard alone rests muted again
        self._refresh_row_states()
        self._mix_changed()

    def reset_mix(self) -> None:
        """Every stem of the track on screen back to 100 percent, center, Mute and Solo off."""
        for row in self.rows:
            row.reset_mix()
        self._refresh_row_states()
        self._remember_mix()

    def _refresh_row_states(self) -> None:
        if self.mixer is None:
            return
        for row in self.rows:
            row.set_silenced(self.mixer.effective_gain(row.index) == 0.0)

    # ------------------------------------------------------------------ the timeline
    def _rate(self) -> float:
        return float(self.mixer.samplerate) if self.mixer is not None and self.mixer.samplerate else 0.0

    def _frames_of(self, seconds: float) -> int:
        return int(round(seconds * self._rate()))

    def _show_playheads(self, frames: int) -> None:
        rate = self._rate()
        seconds = frames / rate if rate else 0.0
        for row in self.rows:
            row.wave.set_position(seconds)
        self._show_time(frames)

    def _on_position(self, frames: int) -> None:
        if self.mixer is None or self._scrubbing:
            return     # while a drag runs the mouse owns the playheads
        self._show_playheads(frames)

    def _show_time(self, frames: int) -> None:
        if self.mixer is None or self.mixer.samplerate == 0:
            self.position_label.setText("0:00 / 0:00")
            return
        self.position_label.setText(f"{format_time(frames / self._rate())} / {format_time(self.mixer.duration_seconds)}")

    def seek_seconds(self, seconds: float) -> None:
        """An exact seek (a click, a key, a release) that every playhead shows at once."""
        if self.mixer is None:
            return
        frames = max(0, min(self._frames_of(seconds), self.mixer.frames))
        self.seeks += 1
        self.engine.seek(frames)
        self._show_playheads(frames)

    def _on_wave_seek(self, seconds: float) -> None:
        self.seek_seconds(seconds)

    def _on_scrub_started(self) -> None:
        self._scrubbing = True
        # the audio waits while the mouse drags (a seek every 40 ms would restart the audio device
        # each time) and plays on from the release
        from uvr6.ui.player.engine import audible_scrub

        self._resume_after_scrub = self.engine.state == "playing" and not audible_scrub()
        if self._resume_after_scrub:
            self.engine.pause()

    def _on_wave_scrub(self, seconds: float) -> None:
        """The mouse moved during a drag: the picture follows, the audio waits for the release."""
        if self.mixer is None:
            return
        frames = max(0, min(self._frames_of(seconds), self.mixer.frames))
        self._show_playheads(frames)
        from uvr6.ui.player.engine import audible_scrub

        if audible_scrub():
            # the option: the sound follows, at most every 40 ms (the engine skips a seek a newer one replaced)
            self._scrub_pending = frames
            if not self._scrub_timer.isActive():
                self._scrub_timer.start()

    def _flush_scrub(self) -> None:
        if self._scrub_pending is not None and self.mixer is not None:
            frames = self._scrub_pending
            self._scrub_pending = None
            self.seeks += 1
            self.engine.seek(frames)

    def _on_scrub_finished(self, seconds: float) -> None:
        self._end_scrub()
        # the release lands exactly where the mouse let go (seek_requested follows and does it)

    def _end_scrub(self) -> None:
        self._scrubbing = False
        self._scrub_timer.stop()
        self._scrub_pending = None
        if getattr(self, "_resume_after_scrub", False):
            self._resume_after_scrub = False
            # after the release's own seek (seek_requested comes right after scrub_finished)
            QTimer.singleShot(0, self.engine.play)

    def _on_master(self, value: int) -> None:
        self.master_label.setText(f"{value}%")
        self.engine.set_master_gain(value / float(MASTER_SLIDER_MAX))
        self._mix_changed()

    # ------------------------------------------------------------------ the limiter, the overs, the export
    def _apply_limiter_defaults(self) -> None:
        """The player's limiter starts from the General page's values, then lives its own life."""
        s = self.settings
        on = bool(getattr(s, "is_limiter", False)) if s is not None else False
        ceiling = float(getattr(s, "limiter_ceiling_db", 0.0) or 0.0) if s is not None else 0.0
        self.limiter_check.blockSignals(True)
        self.ceiling_spin.blockSignals(True)
        self.limiter_check.setChecked(on)
        self.ceiling_spin.setValue(min(max(ceiling, L.MIN_CEILING_DB), L.MAX_CEILING_DB))
        self.limiter_check.blockSignals(False)
        self.ceiling_spin.blockSignals(False)
        self._on_limiter_changed()

    def _true_peak(self) -> bool:
        return bool(getattr(self.settings, "limiter_true_peak", False)) if self.settings is not None else False

    def _on_limiter_changed(self, *_args) -> None:
        self.engine.set_output_stage(self.limiter_check.isChecked(), self.ceiling_spin.value(), self._true_peak())
        self.ceiling_spin.setEnabled(self.limiter_check.isChecked())
        self._mix_changed()

    @property
    def limiter_on(self) -> bool:
        return self.limiter_check.isChecked()

    @property
    def ceiling_db(self) -> float:
        return float(self.ceiling_spin.value())

    def _on_peak(self, peak: float) -> None:
        """The loudest sample of the mix before the limiter. With the limiter on, what reaches the
        ear is held under the ceiling: nothing clips, the mark stays off."""
        if self.limiter_on or time.monotonic() < self._clip_settle:
            return
        self.clip.report(peak)

    def _mix_changed(self) -> None:
        """A volume, a pan, Mute, Solo, the master or the limiter changed: the clip mark starts over
        for the new mix. What is still in the device's buffer belongs to the old one."""
        self._clip_settle = time.monotonic() + CLIP_SETTLE_SECONDS
        self.clip.reset()

    def snapshot(self) -> MixSnapshot | None:
        """The mix as it is right now, frozen (None without a mixer)."""
        if self.mixer is None:
            return None
        return MixSnapshot.of(self.mixer, self.limiter_on, self.ceiling_db, self._true_peak())

    def export_formats(self) -> tuple[str, ...]:
        return export_formats()

    def default_export_format(self) -> str:
        wanted = str(getattr(self.settings, "save_format", c.WAV) or c.WAV) if self.settings is not None else c.WAV
        formats = self.export_formats()
        return wanted if wanted in formats else formats[0]

    def default_export_path(self, save_format: str | None = None) -> str:
        """``<output folder>/<source> (UVR Mix).<ext>``, a name no file has yet."""
        save_format = save_format or self.default_export_format()
        source = self.sources[self.source_index] if self.sources else ""
        # in another key (Practice): "Song (UVR Mix +2).wav"; at 0 or shut, mix_name's own name
        name = transposed_mix_name(source, save_format, self.practice.export_semitones())
        return unique_path(os.path.join(self.output_folder or os.getcwd(), name))

    def _on_export_clicked(self) -> None:
        if self._export is not None:
            self.cancel_export()
            return
        if self.mixer is None or not self.mixer.tracks:
            return
        if self.practice.export_waits():     # a key is being prepared: said now, not after a file was chosen
            return
        formats = self.export_formats()
        filters = {f: f"{f} (*{EXTENSIONS[f]})" for f in formats}
        default_format = self.default_export_format()
        # the file dialog's own replace question is off: an existing file is UVR's question (Replace,
        # Keep Both, Cancel), asked by export_mix the same way every other output asks
        path, chosen = QFileDialog.getSaveFileName(self, tr("Export Mix"), self.default_export_path(default_format),
                                                   ";;".join(filters.values()), filters[default_format],
                                                   QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        save_format = next((f for f, text in filters.items() if text == chosen), default_format)
        ext = os.path.splitext(path)[1].lower()
        by_extension = next((f for f, e in EXTENSIONS.items() if e == ext), None)
        if by_extension in formats:
            save_format = by_extension
        elif by_extension is None:
            # no extension, or a dot inside the name ("Song feat. Artist", "Mix v1.2"): the name is
            # kept whole and the chosen format's extension goes after it
            path += EXTENSIONS[save_format]
        self.export_mix(path, save_format)

    def export_policy(self) -> O.OutputPolicy:
        """How an existing file at the export's destination is handled: asked here, on the GUI
        thread, before the worker starts (one file, so Replace, Keep Both or Cancel)."""
        asker = self._conflict_asker if self._conflict_asker is not None else (lambda conflict: ask_conflict(conflict, self))
        return O.OutputPolicy(ask=asker, single=True)

    def set_conflict_asker(self, asker) -> None:
        """A stand in for the conflict dialog: ``asker(conflict) -> Decision``."""
        self._conflict_asker = asker

    def set_overload_asker(self, asker) -> None:
        """A stand in for the overload dialog: ``asker(peak_db, ceiling_db, headroom) -> answer``."""
        self._overload_asker = asker

    def export_mix(self, path: str, save_format: str | None = None) -> bool:
        """Write the mix as it is to ``path`` on a worker. False when nothing could start, or the
        user cancelled at an existing file."""
        if self._export is not None or self.mixer is None or not self.mixer.tracks:
            return False
        if self.practice.export_waits():
            return False
        save_format = save_format or self.default_export_format()
        if save_format not in self.export_formats():
            self._say(tr("{0} export is not available here").format(save_format), condition=True)
            return False
        # the mix is never written over one of its own stems or sources, whatever the policy would say
        sources = {os.path.abspath(o.path) for o in self.current_outputs} | {os.path.abspath(o.source_path) for o in self.current_outputs if o.source_path}
        sources |= {os.path.abspath(r.path) for o in self.current_outputs for r in (getattr(o, "references", None) or [])}    # nor over an input
        if os.path.abspath(path) in sources or os.path.abspath(O.final_path(path, save_format)) in sources:
            self._say(tr("Could not export the mix: {0}").format(tr("the mix cannot be written over one of its own stems")), condition=True)
            return False
        # an existing file at the destination is asked about now, on this thread; the worker then
        # writes to the answer (the same name to replace, a Keep Both name) beside it and moves it in
        try:
            target = self.export_policy().resolve(O.final_path(path, save_format))
        except O.OutputCancelled:
            target = None
        if target is None:
            self._say(tr("Export cancelled"))
            return False
        path = target
        snapshot = self.practice.export_snapshot(self.snapshot())
        wav_type = str(getattr(self.settings, "wav_type_set", "PCM_16") or "PCM_16") if self.settings is not None else "PCM_16"
        bitrate = str(getattr(self.settings, "mp3_bit_set", "320k") or "320k") if self.settings is not None else "320k"
        flac_level = O.flac_level(getattr(self.settings, "flac_compression_level", O.FLAC_DEFAULT_LEVEL)) if self.settings is not None else O.FLAC_DEFAULT_LEVEL
        preserve = bool(getattr(self.settings, "is_preserve_metadata", True)) if self.settings is not None else True
        # what is heard: the saved stems, or the stems in the key Practice plays (never written to)
        worker = MixExportWorker(self.practice.export_outputs(self.playing_outputs()), snapshot, path, save_format, wav_type, bitrate, flac_level, self,
                                 policy=O.OutputPolicy(default=O.Decision.REPLACE), preserve_metadata=preserve)
        worker.progress.connect(self._on_export_progress)
        worker.overload.connect(self._on_export_overload)
        worker.finished_ok.connect(self._on_export_done)
        worker.failed.connect(self._on_export_failed)
        worker.cancelled.connect(self._on_export_cancelled)
        self._export = worker
        self._refresh_save_version()
        self._export_headroom = keeps_headroom(wav_type, save_format)
        self._export_format = save_format
        self.export_button.setText(tr("Cancel"))
        self.export_progress.setValue(0)
        self.export_progress.show()
        self._say(tr("Exporting the mix..."))
        worker.start()
        return True

    def _on_export_overload(self, peak_db: float) -> None:
        """The worker measured the mix past full scale with the limiter off, and waits."""
        worker = self._export
        if worker is None:
            return
        asker = self._overload_asker if self._overload_asker is not None else (
            lambda p, c_, h: ask_overload(p, c_, h, self, save_format=self._export_format))
        answer = asker(peak_db, self.ceiling_db, self._export_headroom)
        if worker is not self._export:
            return
        worker.answer(answer or EXPORT_CANCEL)
        if answer != EXPORT_CANCEL:
            self._say(tr("Exporting the mix..."))

    def is_exporting(self) -> bool:
        return self._export is not None

    def cancel_export(self) -> None:
        if self._export is not None:
            self._export.cancel()

    def _end_export(self) -> None:
        worker = self._export
        self._export = None
        self._refresh_save_version()
        if worker is not None:
            worker.wait(5000)
            if worker.isRunning():
                # a long final encode: the thread is deleted when it ends, never while it runs
                worker.finished.connect(worker.deleteLater)
            else:
                worker.deleteLater()
        self.export_progress.hide()
        self.export_button.setText(tr("Export Mix..."))
        self.export_button.setEnabled(self.mixer is not None and bool(self.mixer.tracks))

    def _on_export_progress(self, fraction: float) -> None:
        self.export_progress.setValue(int(round(fraction * 1000)))

    def _on_export_done(self, result) -> None:
        self._end_export()
        self.last_export = result
        text = tr("Mix exported: {0}").format(os.path.basename(result.path))
        if result.max_reduction_db > 0.005:
            text += "   " + tr("(limiter {0:.1f} dB)").format(-result.max_reduction_db)
        elif result.clipped:
            text += "   " + tr("(the mix passed full scale by {0:+.1f} dB: clipped, the limiter was off)").format(result.peak_db)
        elif result.headroom and result.path.lower().endswith(".mp3"):
            text += "   " + tr("(the mix passed full scale by {0:+.1f} dB: encoded without clipping, the playback level depends "
                               "on the player)").format(result.peak_db)
        elif result.headroom:
            text += "   " + tr("(the mix passed full scale by {0:+.1f} dB: kept, because a float WAV can store it)").format(result.peak_db)
        self._say(text)

    def _on_export_failed(self, message: str) -> None:
        self._end_export()
        self._say(tr("Could not export the mix: {0}").format(message), condition=True)

    def _on_export_cancelled(self) -> None:
        self._end_export()
        self._say(tr("Export cancelled"))

    def _say(self, text: str, condition: bool = False) -> None:
        """The line under the transport: a reading (the STATUS role) or something wrong (CONDITION)."""
        role = "condition" if condition and text else "status"
        if self.hint.property("role") != role:
            set_role(self.hint, role)
        self.hint.setText(text)

    def _retranslate_play(self) -> None:
        text = tr("Pause") if self.play_button.is_playing() else tr("Play")
        self.play_button.setToolTip(text)
        self.play_button.setAccessibleName(text)

    def retranslate(self) -> None:
        """Texts follow the language through i18n bindings; headings may need a new width."""
        self.rescale()

    def _on_state(self, state: str) -> None:
        playing = state == PLAYING
        reduce = bool(getattr(self.settings, "is_reduce_motion", False)) if self.settings is not None else False
        self.play_button.set_playing(playing, animate=not reduce)
        self._retranslate_play()

    def _on_error(self, message: str) -> None:
        self._say(message, condition=True)

    def _open_folder(self) -> None:
        folder = self.output_folder
        if folder:
            self.open_folder_requested.emit(folder)

    # ------------------------------------------------------------------ Qt events
    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Escape:
            self.close()            # the way the dialogs close
            event.accept()
            return
        if key == Qt.Key_Space and not event.isAutoRepeat():
            self.engine.toggle()
            event.accept()
            return
        if self.mixer is not None and key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End):
            step = BIG_STEP_SECONDS if event.modifiers() & Qt.ShiftModifier else STEP_SECONDS
            current = self.engine.position / self._rate() if self._rate() else 0.0
            target = {Qt.Key_Left: current - step, Qt.Key_Right: current + step, Qt.Key_Home: 0.0,
                      Qt.Key_End: self.mixer.duration_seconds}[key]
            self.seek_seconds(max(0.0, min(target, self.mixer.duration_seconds)))
            event.accept()
            return
        if self.practice.handle_key(event):      # only while the Practice bar is open
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._load_serial += 1
        self._loading = False
        self._end_scrub()
        self.practice.closing()      # a render's Rubber Band and a key being found stop now: the waits below are short
        if self._export is not None:
            self._export.cancel()
            self._end_export()
        self._remember_mix()
        self.engine.stop()
        self.engine.shutdown()    # the audio thread stops with the window and starts again with the next results
        self._drop_mixer()
        self._clear_rows()
        for worker in self._workers:
            if still_running(worker):
                worker.wait()
        self._workers = []
        self._end_version_save()     # the copy has ended (waited for above)
        self.practice.close()        # after the mixer: its rendered files are closed, so they can go
        if self._own_cache:
            self.cache.stop()
        self._show_empty()
        super().closeEvent(event)

    def shutdown(self) -> None:
        """Stop the audio thread (and the window's own waveform worker) for good."""
        self.engine.shutdown()
        self.practice.shutdown()     # a render's Rubber Band ends, the session's rendered keys are deleted
        if self._own_cache:
            self.cache.stop()
