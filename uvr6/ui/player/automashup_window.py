"""The AutoMashup window: the songs of a remix, and the remixes made from them.

It reads like Finished Results: a title, a Songs heading, one row per song over its waveform,
then what was made from them, and the actions along the bottom. A song's row is

    [Main] [name]                [kind] [M] [S] [level slider] [0 dB] [remove]
    Main track. C# minor, 112.3 BPM
    [waveform]

Main picks the song that is remixed (one at a time). The other songs are the remix tracks:
Mute leaves one out, Solo uses only the soloed ones, Level sets how loud its parts are against
AutoMashup's own level. The kind of track (Auto, Full Mix, Instrumental, Vocals, Drums, Bass,
Other) steers what goes where. Auto reads it from the file name, and UVR's own outputs, such as
"(Vocals)", name themselves.

Every song is analysed as it arrives (tempo, key and sections, on a worker thread, one song at
a time), and the row says what was found. The songs and their controls are kept in the
settings (``automashup_tracks``), so a run from the main window reads exactly what the window
shows.

Hearing and cycling. Create Remix makes the remix here, on a worker thread with a progress bar
and Stop, and nothing is written. The Remix section then plays it with UVR's own player (the
Finished Results engine and mixer): its waveform with the placed parts shaded, Play and Stop,
the two buttons that jump from part to part (one bar of the main track plays before each, so a
part is heard coming in), and Remix or Main Track, which switches between the remix and the
main track alone at the same moment of the song. Try Another makes the next version that is
different, and every version is kept for the session (``automashup_tool.STORE``): the two
arrows beside "Version 2 of 3" go back and forth. Each song's own waveform shows which of its
parts the version on screen uses.

Save Remix writes the version being heard. It does so by starting the AutoMashup tool in the
main window, like every Audio Tool: the console, Stop, the Process Log, the output folder, the
output format and levels, and the question before a file is replaced. Start Processing in the
main window writes the same remix (the same function makes and writes it), so every way of
asking gives the same audio. The files of the songs are only ever read.

The Fine Tuning bar opens a drawer with AutoMashup's nine deeper settings in three groups
(Matching, Layering, Flow). It is closed until asked for.
"""
from __future__ import annotations

import logging
import os
import re

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpacerItem, QVBoxLayout, QWidget,
)

from uvr6.ui.widgets.glide_progress import GlideProgressBar
from uvr6.inference.progress import CancelledError, CancelToken
from uvr6.tools import automashup_candidates as ac
from uvr6.tools import automashup_results as ar
from uvr6.tools import automashup_tool as am
from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.panels.base import DisclosureBar
from uvr6.ui.player.engine import PLAYING, PlaybackController
from uvr6.ui.player.mixer import CHANNELS, MAX_AMOUNT, StemMixer, StemTrack
from uvr6.ui.player.results_window import SCRUB_INTERVAL_MS, _icon_button, _text_width, _toggle, format_time
from uvr6.ui.waveform.cache import PRIORITY_NOW
from uvr6.ui.waveform.peaks import peaks_from_array
from uvr6.ui.waveform.view import BIG_STEP_SECONDS, STEP_SECONDS, WaveformView
from uvr6.ui.widgets.common import audio_file_filter
from uvr6.ui.widgets.common import (
    OptionCombo, StillLabel, group_heading, section_label, separator, set_flag, set_role, still_label,
    title_label,
)
from uvr6.ui.widgets.numeric import NumberCombo, spread
from uvr6.ui.widgets.play_button import PlayButton
from uvr6.ui.widgets.segmented import SegmentedControl
from uvr6.ui.workers import FunctionWorker, still_running

log = logging.getLogger(__name__)

# every file the main window's input list takes, a video's audio included
# (.mkv, .mp4 and .webm among them)
from uvr6.inference.job import INPUT_EXT as AUDIO_EXTENSIONS  # noqa: E402
EMPTY_TEXT = tr_noop("Drop your songs here, or click Add Songs. The first song is the main track, the one that is "
                     "remixed. You can make any other song the main track with its Main button.")

HEAR_REMIX = "remix"
HEAR_MAIN = "main"
LEAD_SECONDS = 2.0          # what plays before a part when the main track's bar length is not known

# The Fine Tuning drawer: (group, [(setting, label, help topic, kind, minimum, maximum, step, decimals, suffix)])
SUFFIX_PERCENT = "%"
SUFFIX_SEMITONES = tr_noop(" semitones")
SUFFIX_DB = " dB"
SUFFIX_HZ = " Hz"
SUFFIX_BARS = tr_noop(" bars")
# A number's range, step and what Automatic starts from are the schema's (AUTOMASHUP_AUTOMATIC and
# TEXT_NUMBER_RANGES), so the box, the stored value and the run cannot drift apart.
FINE_TUNING = (
    (tr_noop("Matching"), (
        ("automashup_max_stretch", tr_noop("Max Tempo Change"), "number", SUFFIX_PERCENT),
        ("automashup_max_shift", tr_noop("Max Key Shift"), "number", SUFFIX_SEMITONES),
        ("automashup_min_score", tr_noop("Minimum Fit"), "number", ""),
    )),
    (tr_noop("Layering"), (
        ("automashup_part_level", tr_noop("Part Level"), "number", SUFFIX_DB),
        ("automashup_main_dip", tr_noop("Main Track Dip"), "number", SUFFIX_DB),
        ("automashup_low_cut", tr_noop("Low Cut"), "number", SUFFIX_HZ),
        ("automashup_remix_drums", tr_noop("Remix Drums"), "drums", ""),
    )),
    (tr_noop("Flow"), (
        ("automashup_fade_bars", tr_noop("Fade Length"), "number", SUFFIX_BARS),
        ("automashup_auto_fades", tr_noop("Smart Fades"), "switch", ""),
        ("automashup_keep_phrases", tr_noop("Keep Phrases Together"), "switch", ""),
    )),
)
FINE_TUNING_KEYS = tuple(row[0] for _group, rows in FINE_TUNING for row in rows)
AUTOMATIC_TEXT = tr_noop("Automatic")
AUTOMATIC_PICKED_TEXT = tr_noop("Automatic ({value})")
ONE_OF = {SUFFIX_SEMITONES: tr_noop(" semitone"), SUFFIX_BARS: tr_noop(" bar")}
SWITCH_OFF_TEXT = tr_noop("Off")
CREATE_BUSY_TEXT = tr_noop("A remix is being made right now. Create Remix works again as soon as it is done.")


# why a song could not be analysed, in a song's row: the same words as the refusal of Create Remix
SHORT_ROW_TEXT = tr_noop("shorter than 3 seconds")


def analysis_failure(message: str) -> str:
    """What a song's row says after "Could not analyze:". A worker's failure arrives as
    "AudioLoadError: 'song.wav' is only 2.0s long; at least 3s is required for analysis.": the row
    says a short file in plain words and drops the name of the Python error."""
    text = str(message or "")
    if "required for analysis" in text:
        return SHORT_ROW_TEXT
    return re.sub(r"^[A-Za-z_][\w.]*(Error|Exception|Warning): ", "", text)


class AutomaticSpin(NumberCombo):
    """A Fine Tuning number: Automatic until the user sets it (every knob
    has Automatic as its own choice, the default). Automatic is the list's first row, the box's
    lowest step, one under the lowest value the knob takes. It is an editable
    dropdown like every number: the
    usual values of the knob, Automatic's own starting value among them, and any value can be typed.
    The key down from Automatic goes to the value Automatic starts from, so a first step lands on a
    sensible number, and the key up from the lowest value goes back to Automatic. With a remix on
    screen, Automatic also says the value that remix was made with."""

    def __init__(self, key: str, suffix: str = "", parent: QWidget | None = None):
        from uvr6.settings.schema import AUTOMASHUP_AUTOMATIC, TEXT_NUMBER_RANGES

        low, high, decimals, _special = TEXT_NUMBER_RANGES[key]
        self.start, self.lowest, highest, step = AUTOMASHUP_AUTOMATIC[key]
        presets = sorted(set(spread(self.lowest, highest, step, most=10)) | {float(self.start)})
        super().__init__(float(low), float(high), presets, decimals=int(decimals), special=AUTOMATIC_TEXT, parent=parent)
        self.plain_suffix = suffix
        self._picked: float | None = None

    def stepBy(self, steps: int) -> None:  # noqa: N802 (the spin box's name)
        if self.is_special() and steps > 0:
            # from what Automatic picked for the remix on screen when there is one, so the first
            # step never jumps away from the number the user was reading
            start = self.start if self._picked is None else self._picked
            self.setValue(min(max(round(start, self.decimals()), self.lowest), self.maximum()))
            return
        super().stepBy(steps)

    def _committed(self, text: str):
        # a number typed between Automatic's step and the lowest value is the lowest value
        value = super()._committed(text)
        if value != self.minimum() and value < self.lowest:
            return self.lowest
        return value

    def show_picked(self, value: float | None) -> None:
        """What the remix on screen was made with, said beside Automatic (None: no remix, or unknown)."""
        self._picked = value
        self.retranslate()

    def retranslate(self) -> None:
        suffix = tr(self.plain_suffix) if self.plain_suffix in (SUFFIX_SEMITONES, SUFFIX_BARS) else self.plain_suffix
        self.setSuffix(suffix)
        if self._picked is None:
            self.setSpecialValueText(tr(AUTOMATIC_TEXT))
            return
        number = f"{self._picked:.{self.decimals()}f}"
        if number.startswith("-") and float(number) == 0:
            number = number[1:]
        if float(number) == 1 and self.plain_suffix in ONE_OF:
            suffix = tr(ONE_OF[self.plain_suffix])
        self.setSpecialValueText(tr(AUTOMATIC_PICKED_TEXT).format(value=f"{number}{suffix}"))


class AutomaticSwitch(OptionCombo):
    """A Fine Tuning switch: Automatic (AutoMashup decides part by part, the default) or Off. The
    setting is stored as true or false."""

    def __init__(self, binder, key: str, parent: QWidget | None = None):
        super().__init__([tr(AUTOMATIC_TEXT), tr(SWITCH_OFF_TEXT)], parent=parent)
        self._binder = binder
        self._key = key
        binder.bind_combo(self, key, coerce=lambda text: str(text).strip() in (AUTOMATIC_TEXT, tr(AUTOMATIC_TEXT)),
                          display=self._label)
        i18n.bind(self, self.retranslate)

    @staticmethod
    def _label(value) -> str:
        on = value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1", "on", "automatic")
        return tr(AUTOMATIC_TEXT) if on else tr(SWITCH_OFF_TEXT)

    def is_on(self) -> bool:
        return self.currentIndex() == 0

    def set_on(self, on: bool) -> None:
        self.setCurrentIndex(0 if on else 1)

    def retranslate(self) -> None:
        self.blockSignals(True)
        self.clear()
        self.addItems([tr(AUTOMATIC_TEXT), tr(SWITCH_OFF_TEXT)])
        self.blockSignals(False)
        self._binder.refresh(self._key)


class MemoryTrack(StemTrack):
    """A remix that lives in memory, as the mixer's track: the same reading as a stem file's,
    served from the samples the remix was rendered to. Nothing is opened or decoded."""

    def __init__(self, samples: np.ndarray, samplerate: int, name: str = ""):   # no file: StemTrack's own start is not run
        data = np.asarray(samples, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.shape[1] == 1:
            data = np.repeat(data, CHANNELS, axis=1)
        elif data.shape[1] > CHANNELS:
            data = data[:, :CHANNELS]
        self.path = ""
        self.name = name
        self.group = ""
        self.detail = ""
        self.gain = 1.0
        self.pan = 0.0
        self.muted = False
        self.solo = False
        self.channels = CHANNELS
        self.partner = None
        self.amount = MAX_AMOUNT
        self.mono = False
        self.samplerate = int(samplerate)
        self._file = None
        self._data = np.ascontiguousarray(data, dtype=np.float32)
        self._pos = 0
        self.frames = int(self._data.shape[0])

    def conform(self, samplerate: int) -> None:
        """The remix sets the mixer's rate (it is the first track), so there is nothing to do."""
        if int(samplerate) != self.samplerate:
            raise ValueError("the remix must be the track that sets the mixer's sample rate")


def build_player(version: am.RemixVersion) -> StemMixer:
    """The mixer that plays ``version``: the remix, and the main track alone beside it (muted until
    Main Track is chosen), on one timeline. Made on a worker: opening the main track can decode it."""
    samples = version.samples
    if samples is None:
        raise ValueError("this version has no audio")
    if version.peaks is None:
        version.peaks = peaks_from_array(samples, int(version.sample_rate))
    tracks: list[StemTrack] = [MemoryTrack(samples, int(version.sample_rate), name="Remix")]
    try:
        main = StemTrack(version.main_path, name="Main Track")
        main.muted = True
        tracks.append(main)
    except Exception as e:  # noqa: BLE001 (the remix still plays, only the comparison is missing)
        log.warning("AutoMashup cannot open the main track for the comparison: %s", e)
    return StemMixer(tracks)


def merged(parts) -> list[tuple[float, float]]:
    """Stretches of time as one list without overlaps: those that touch or overlap become one."""
    out: list[tuple[float, float]] = []
    for start, end in sorted((float(a), float(b)) for a, b in parts):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


class PartsWaveformView(WaveformView):
    """A WaveformView that shades stretches of its timeline: on the remix, where parts were placed,
    and on a song, which of its parts were used. One stretch can be marked as the one being heard.
    ``passive`` makes it a picture only (a song's row): no playhead, no seeking, no pointing hand."""

    def __init__(self, parent: QWidget | None = None, passive: bool = False):
        super().__init__(parent)
        self.passive = bool(passive)
        self._parts: list[tuple[float, float]] = []
        self._active: set[int] = set()
        if self.passive:
            self.setCursor(Qt.ArrowCursor)
            self.setFocusPolicy(Qt.NoFocus)
            self.setMouseTracking(False)

    def set_parts(self, parts) -> None:
        parts = [(float(a), float(b)) for a, b in parts]
        if parts != self._parts:
            self._parts = parts
            self._active = set()
            self.update()

    def parts(self) -> list[tuple[float, float]]:
        return list(self._parts)

    def set_active(self, indexes) -> None:
        indexes = {int(i) for i in (indexes or ())}
        if indexes != self._active:
            self._active = indexes
            self.update()

    def active(self) -> set[int]:
        return set(self._active)

    def mousePressEvent(self, event) -> None:
        if self.passive:
            event.ignore()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.passive:
            event.ignore()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self.passive:
            event.ignore()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        colors = self._colors()
        if not self.isEnabled():
            for name in ("played", "unplayed", "playhead", "center"):
                colors[name].setAlpha(90)
        p = QPainter(self)
        self.paint_frame(p, colors)
        inner = self.inner_rect()
        if self._parts and self._duration > 0:
            # every shaded stretch once, however many parts share it (a short song is used again and
            # again): all of them in one tint, the ones being heard in a second, stronger one on top
            t = theme.current()
            bottom = inner.bottom() + 0.5
            layers = ((self._parts, 54, t.accent),
                      ([part for i, part in enumerate(self._parts) if i in self._active], 72, t.accent_bright))
            for parts, alpha, edge_color in layers:
                shade = QColor(t.accent)
                shade.setAlpha(alpha if self.isEnabled() else alpha // 2)
                edge = QColor(edge_color)
                edge.setAlpha(255 if self.isEnabled() else 90)
                for start, end in merged(parts):
                    x0, x1 = self.x_of(start), self.x_of(end)
                    p.fillRect(QRectF(x0, inner.top(), max(1.0, x1 - x0), inner.height()), shade)
                    p.setPen(QPen(edge, 1.0))
                    p.drawLine(QPointF(x0, bottom), QPointF(max(x0 + 1.0, x1), bottom))
        playhead_x = self.x_of(self._position) if self._duration > 0 and not self.passive else None
        self.paint_envelope(p, colors, playhead_x)
        if not self.passive:
            self.paint_markers(p, colors)
        p.end()


class LevelSlider(QSlider):
    """A remix track's level, -12 to +6 dB in whole steps. A double click goes back to 0 dB."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Horizontal, parent)
        self.setRange(int(am.LEVEL_MIN_DB), int(am.LEVEL_MAX_DB))
        self.setValue(0)
        self.setSingleStep(1)
        self.setPageStep(3)
        self.setFocusPolicy(Qt.TabFocus)

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(0)
        event.accept()


class NameLabel(StillLabel):
    """A song's file name on one line. When it does not fit, the end is kept whole, the kind in
    brackets and the extension, where UVR's outputs say what they are ("(Drums).wav"), and the start
    gives way. The whole name is in its hint."""

    TAIL = re.compile(r"[ _]?\([^()]*\)\.[^.]+$|\.[^.]+$")

    def __init__(self, parent: QWidget | None = None):
        super().__init__(1, parent)

    def _elide(self) -> None:
        full = getattr(self, "_full", "")
        fm = self.fontMetrics()
        width = max(10, self.width() - 2)
        shown = full
        if fm.horizontalAdvance(full) > width:
            found = self.TAIL.search(full)
            tail = full[found.start():] if found else ""
            room = width - fm.horizontalAdvance(tail)
            if tail and room >= fm.horizontalAdvance("Ab…"):
                shown = fm.elidedText(full[:found.start()], Qt.ElideRight, room) + tail
            else:
                shown = fm.elidedText(full, Qt.ElideMiddle, width)
        if shown != QLabel.text(self):
            QLabel.setText(self, shown)


class SongRow(QWidget):
    """One song of the remix, over its waveform."""

    changed = Signal()                  # any control of the row moved
    main_chosen = Signal(object)        # this row became the main track
    remove_requested = Signal(object)
    retime_requested = Signal(object)   # the tempo was set by hand: the song is analysed again with it

    def __init__(self, track: am.MashupTrack, hints, parent: QWidget | None = None):
        super().__init__(parent)
        self.track = track
        self.info_text = ""             # what the analysis found ("" until it is done)
        self.analysing = False
        self.failed = ""
        self.part_indexes: list[int] = []   # which parts of the remix on screen come from this song
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.header = QHBoxLayout()

        self.main_button = QPushButton()
        i18n.bind_text(self.main_button, "Main")
        self.main_button.setProperty("role", "toggle")
        self.main_button.setProperty("wide", "true")      # a word, not one letter: the theme widens it
        self.main_button.setCheckable(True)
        self.main_button.setCursor(Qt.PointingHandCursor)
        self.main_button.setFocusPolicy(Qt.TabFocus)
        # the file's name, shortened with an ellipsis when the row is narrow (the whole name in its hint)
        self.name = NameLabel(self)
        self.name.setTextFormat(Qt.PlainText)
        self.name.setText(os.path.basename(track.path))
        self.name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.kind = OptionCombo(list(am.KINDS))
        self.kind.setCurrentIndex(max(0, list(am.KINDS).index(track.kind) if track.kind in am.KINDS else 0))
        self.mute = _toggle("M", "Mute")
        self.solo = _toggle("S", "Solo")
        if track.muted and track.solo:
            track.muted = False         # a track saved with both on comes back soloed only (never both, below)
        self.mute.setChecked(track.muted)
        self.solo.setChecked(track.solo)
        self.level = LevelSlider()
        self.level.setValue(int(round(track.level_db)))
        self.level_label = QLabel()
        self.level_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.remove = _icon_button("clear.svg", "Remove")
        self.header.addWidget(self.main_button)
        self.header.addWidget(self.name, 1, Qt.AlignVCenter)
        self.header.addWidget(self.kind)
        self.header.addWidget(self.mute)
        self.header.addWidget(self.solo)
        self.header.addWidget(self.level)
        self.header.addWidget(self.level_label)
        self.header.addWidget(self.remove)
        self.layout_.addLayout(self.header)

        self.info = still_label("", lines=1)
        set_role(self.info, "status")
        # the song's key and tempo, to set by hand when the analysis read them wrong or the song
        # changes key. Automatic until set. They show with
        # the row's other details, while Fine Tuning is open.
        self.key_box = OptionCombo([am.KEY_AUTO] + list(am.KEY_NAMES))
        self.tempo_box = SongTempoSpin()
        self._retime = QTimer(self)
        self._retime.setSingleShot(True)
        self._retime.setInterval(700)       # the arrows are clicked several times: one analysis, at the end
        self._retime.timeout.connect(lambda: self.retime_requested.emit(self))
        self.info_row = QHBoxLayout()
        self.info_row.addWidget(self.info, 1)
        self.info_row.addWidget(self.key_box)
        self.info_row.addWidget(self.tempo_box)
        self.layout_.addLayout(self.info_row)
        # a picture of the song: the parts the remix on screen took from it are shaded
        self.wave = PartsWaveformView(passive=True)
        self.wave.set_name(os.path.basename(track.path))
        self.layout_.addWidget(self.wave)

        if hints is not None:
            hints.topic(self.main_button, "automashup_main")
            hints.topic(self.kind, "automashup_kind")
            hints.topic(self.mute, "automashup_mute_solo")
            hints.topic(self.solo, "automashup_mute_solo")
            hints.topic(self.level, "automashup_level")
            hints.topic(self.remove, "automashup_songs")
            hints.topic(self.key_box, "automashup_song_key")
            hints.topic(self.tempo_box, "automashup_song_tempo")
        i18n.bind(self, self._retranslate)
        self._show_key()
        self.tempo_box.setValue(track.bpm if track.bpm else self.tempo_box.minimum())
        self.key_box.currentIndexChanged.connect(self._on_key)
        self.tempo_box.valueChanged.connect(self._on_tempo)

        self.main_button.clicked.connect(lambda: self.main_chosen.emit(self))
        self.kind.currentIndexChanged.connect(self._on_kind)
        # Mute and Solo are never both on for one track (as in the Finished Results player):
        # turning one on turns the other off
        self.mute.toggled.connect(lambda on: on and self.solo.setChecked(False))
        self.solo.toggled.connect(lambda on: on and self.mute.setChecked(False))
        self.mute.toggled.connect(self._on_mute)
        self.solo.toggled.connect(self._on_solo)
        self.level.valueChanged.connect(self._on_level)
        self.remove.clicked.connect(lambda: self.remove_requested.emit(self))
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self.set_main(track.main)

    def rescale(self) -> None:
        t = theme.current()
        self.header.setSpacing(t.panel_gap - 2)
        self.layout_.setSpacing(t.label_gap)
        self.name.setMinimumWidth(theme.pixel(80))
        # the name gets what the row can spare: the kind box
        # is as wide as its longest word and its arrow, the level slider as short as a volume slider can be
        # (an instrumental is what a two stem run sends, so "Instrumental" gets its whole room
        # beside the arrow and the padding)
        self.kind.setFixedWidth(_text_width(self.kind, "Instrumental") + theme.pixel(46))
        self.info_row.setSpacing(t.panel_gap - 2)
        self.key_box.setFixedWidth(_text_width(self.key_box, tr("Key: {key}").format(key=tr("Automatic"))) + theme.pixel(46))
        self.tempo_box.setFixedWidth(_text_width(self.tempo_box, tr("Tempo: {tempo}").format(tempo=tr("Automatic")))
                                     + theme.pixel(64))
        self.level.setFixedWidth(theme.pixel(80))
        self.level_label.setFixedWidth(_text_width(self.level_label, "+12 dB"))
        self.wave.rescale()

    # ------------------------------------------------------------------ state
    def set_main(self, main: bool) -> None:
        """The main track has no Mute, Solo or Level: it is the song being remixed, played whole."""
        self.track.main = bool(main)
        self.main_button.blockSignals(True)
        self.main_button.setChecked(bool(main))
        self.main_button.blockSignals(False)
        self._show_details()
        self._refresh_info()

    def set_detailed(self, on: bool) -> None:
        """A song's line is its Main button, its name and Remove. Its kind, Mute, Solo and level are
        Fine Tuning: they show while that drawer is open, so the line stays simple
        otherwise. What they are set to stays."""
        self._detailed = bool(on)
        self._show_details()

    def _show_details(self) -> None:
        detailed = getattr(self, "_detailed", False)
        self.kind.setVisible(detailed)
        for w in (self.key_box, self.tempo_box):
            w.setVisible(detailed)
        for w in (self.mute, self.solo, self.level, self.level_label):
            w.setVisible(detailed and not self.track.main)

    def set_analysis(self, text: str, failed: str = "") -> None:
        self.analysing = False
        self.info_text = text
        self.failed = failed
        self._refresh_info()

    def set_analysing(self) -> None:
        self.analysing = True
        self._refresh_info()

    def set_silenced(self, silenced: bool) -> None:
        """Dimmed and said in words when the run leaves this song out (muted, or another is soloed)."""
        set_flag(self.name, "silenced", silenced)
        self.wave.setEnabled(not silenced)
        self._refresh_info()

    def is_silenced(self) -> bool:
        return self.name.property("silenced") == "true"

    def _refresh_info(self) -> None:
        parts = [tr("Main track") if self.track.main else tr("Remix track")]
        if self.is_silenced() and not self.track.main:
            parts[0] = tr("Remix track, left out")
        if self.track.kind == am.KIND_AUTO:
            found = am.kind_found(self.track.path)
            if found:
                parts.append(tr("{kind} (from the file name)").format(kind=tr(found)))
        if self.failed:
            parts.append(tr("Could not analyze: {why}").format(why=tr(self.failed)))
        elif self.analysing:
            parts.append(tr("Analyzing..."))
        elif self.info_text:
            parts.append(self.info_text)
        self.info.setText(". ".join(parts))

    def _retranslate(self) -> None:
        name = os.path.basename(self.track.path)
        if hasattr(self, "key_box"):
            self._show_key()
            self.key_box.setAccessibleName(tr("Key of {0}").format(os.path.basename(self.track.path)))
            self.tempo_box.setAccessibleName(tr("Tempo of {0}").format(os.path.basename(self.track.path)))
        self.main_button.setAccessibleName(tr("{0} is the main track").format(name))
        self.kind.setAccessibleName(tr("{0} kind of track").format(name))
        self.mute.setAccessibleName(tr("Mute {0}").format(name))
        self.solo.setAccessibleName(tr("Solo {0}").format(name))
        self.level.setAccessibleName(tr("{0} level").format(name))
        self.remove.setAccessibleName(tr("Remove {0}").format(name))
        self.wave.setAccessibleName(tr("{0} waveform").format(name))
        self.level_label.setText(self._level_text())
        self._refresh_info()

    def _level_text(self) -> str:
        value = self.level.value()
        return tr("{0} dB").format(f"{value:+d}" if value else "0")

    # ------------------------------------------------------------------ controls
    def _on_kind(self, index: int) -> None:
        if 0 <= index < len(am.KINDS):
            self.track.kind = am.KINDS[index]
            self._refresh_info()
            self.changed.emit()

    def _show_key(self) -> None:
        """The key box in the window's language: "Key: Automatic", "Key: F# major"."""
        self.key_box.blockSignals(True)
        self.key_box.clear()
        self.key_box.addItem(tr("Key: {key}").format(key=tr("Automatic")))
        for name in am.KEY_NAMES:
            note, mode = name.split(" ")
            self.key_box.addItem(tr("Key: {key}").format(key=f"{note} {tr(mode)}"))
        self.key_box.setCurrentIndex(1 + am.KEY_NAMES.index(self.track.key) if self.track.key in am.KEY_NAMES else 0)
        self.key_box.blockSignals(False)

    def _on_key(self, index: int) -> None:
        self.track.key = am.KEY_NAMES[index - 1] if 1 <= index <= len(am.KEY_NAMES) else am.KEY_AUTO
        self.show_found()
        self.changed.emit()

    def _on_tempo(self, value: float) -> None:
        bpm = 0.0 if self.tempo_box.is_special() else am.bpm_set(value)
        if bpm == self.track.bpm:
            return
        self.track.bpm = bpm
        self.changed.emit()
        # the beat grid follows the tempo, so the song is analysed again with it
        self._retime.start()

    def show_found(self) -> None:
        """The key and tempo the remix will use for this song, when its analysis is there."""
        found = am.analysis_for(self.track)
        if found is not None:
            bpm = float(found.analysis.effective_bpm)
            if not self.track.bpm:
                self.tempo_box.found = bpm
            text = am.describe(found)
            if not am.tempo_followed(bpm, self.track.bpm):
                # the grid sits on the beats that are in the audio: say so, never show a tempo it is not at
                text = tr("{found}. The beats do not run at {bpm:.1f} BPM.").format(found=text, bpm=self.track.bpm)
            self.set_analysis(text)

    def _on_mute(self, on: bool) -> None:
        self.track.muted = bool(on)
        self.changed.emit()

    def _on_solo(self, on: bool) -> None:
        self.track.solo = bool(on)
        self.changed.emit()

    def _on_level(self, value: int) -> None:
        self.track.level_db = float(value)
        self.level_label.setText(self._level_text())
        self.changed.emit()


class SongTempoSpin(NumberCombo):
    """A song's tempo, set by hand: Automatic (the analysis's own) until the user sets it. An editable
    dropdown: Automatic first, the tempo the analysis found, the usual
    tempos, and any tempo can be typed. The key down from Automatic goes to the tempo the analysis
    found, so a small correction is one step away."""

    TEMPOS = (60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 128.0, 140.0, 150.0, 160.0, 174.0)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(am.BPM_MIN - 1.0, am.BPM_MAX, self.TEMPOS, decimals=1, special=AUTOMATIC_TEXT, parent=parent)
        self._found = 0.0               # the tempo the analysis found, once it is there
        self.retranslate()
        i18n.bind(self, self.retranslate)

    @property
    def found(self) -> float:
        return self._found

    @found.setter
    def found(self, bpm: float) -> None:
        """The tempo the analysis found joins the list, so it is one click away."""
        self._found = float(bpm or 0.0)
        extra = {round(self._found, 1)} if self._found >= am.BPM_MIN else set()
        self.set_presets(sorted(set(self.TEMPOS) | extra))

    def retranslate(self) -> None:
        self.setSpecialValueText(tr("Tempo: {tempo}").format(tempo=tr("Automatic")))
        self.setSuffix(" BPM")

    def stepBy(self, steps: int) -> None:  # noqa: N802 (Qt name)
        if self.is_special() and steps > 0:
            self.setValue(round(self.found, 1) if self.found >= am.BPM_MIN else 120.0)
            return
        super().stepBy(steps)


class FineTuningBar(DisclosureBar):
    """The bar that opens the Fine Tuning drawer: UVR's Advanced Controls bar, under its own name."""

    def _retranslate(self) -> None:
        self._title = tr("Fine Tuning")
        self.setAccessibleName(self._title)
        self.update()


class DrumsCombo(OptionCombo):
    """Remix Drums: On, Main drums or Off. Keeps the English choice, shows it in the
    language, and reads a stored bool as On or Off."""

    def __init__(self, binder, key: str, parent: QWidget | None = None):
        super().__init__([tr(label) for label in am.DRUMS_LABELS], parent=parent)
        self._binder = binder
        self._key = key
        binder.bind_combo(self, key, coerce=self.value_of, display=self.label_of)
        i18n.bind(self, self.retranslate)

    def key(self) -> str:
        return self._key

    @staticmethod
    def value_of(text: str) -> str:
        for choice, label in zip(am.DRUMS_CHOICES, am.DRUMS_LABELS):
            if text in (choice, tr(label)):
                return choice
        return am.drums_mode(text)

    @staticmethod
    def label_of(value) -> str:
        return tr(am.DRUMS_LABELS[am.DRUMS_CHOICES.index(am.drums_mode(value))])

    def retranslate(self) -> None:
        index = self.currentIndex()
        self.retranslating = True
        self.blockSignals(True)
        self.clear()
        self.addItems([tr(label) for label in am.DRUMS_LABELS])
        self.setCurrentIndex(max(0, index))
        self.blockSignals(False)
        self.retranslating = False
        self._binder.refresh(self._key)


class FineTuningDrawer(QWidget):
    """AutoMashup's nine deeper settings in three groups, one column each: Matching, Layering, Flow.
    Every control is bound to its setting, so the next remix (here or from the main window) uses it.
    Every one of them is Automatic until the user sets it."""

    def __init__(self, ctx, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.controls: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        self.headings: list[QLabel] = []
        self.spins: dict[str, AutomaticSpin] = {}
        self.grid = QGridLayout(self)
        binder = ctx.binder
        hints = getattr(ctx, "hints", None)
        for column, (group, rows) in enumerate(FINE_TUNING):
            heading = group_heading(group)
            self.headings.append(heading)
            self.grid.addWidget(heading, 0, column)
            for index, (key, label_text, kind, suffix) in enumerate(rows):
                if kind == "switch":
                    control = AutomaticSwitch(binder, key)
                elif kind == "drums":
                    control = DrumsCombo(binder, key)       # On, Main drums or Off (Remix Drums)
                else:
                    control = AutomaticSpin(key, suffix)
                    binder.bind_spin(control, key, special=AUTOMATIC_TEXT, store=str)
                    self.spins[key] = control
                label = section_label(label_text)
                label.setBuddy(control)
                box = QVBoxLayout()
                box.setContentsMargins(0, 0, 0, 0)
                box.addWidget(label)
                box.addWidget(control)
                self.grid.addLayout(box, 1 + index, column)
                self.controls[key] = control
                self.labels[key] = label
                if hints is not None:
                    hints.topic(label, key)
                    hints.topic(control, key)
                i18n.bind_text(control, label_text, "setAccessibleName")
            self.grid.setColumnStretch(column, 1)
        self.reset_button = QPushButton()
        i18n.bind_text(self.reset_button, "Reset Fine Tuning")
        # actions are bordered buttons, links are only for moving inside text
        self.reset_button.setCursor(Qt.PointingHandCursor)
        self.reset_button.clicked.connect(self.reset)
        if hints is not None:
            hints.topic(self.reset_button, "automashup_fine_tuning")
        self.grid.addWidget(self.reset_button, 1 + max(len(rows) for _g, rows in FINE_TUNING), len(FINE_TUNING) - 1,
                            Qt.AlignRight)
        i18n.bind(self, self._retranslate)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def _retranslate(self) -> None:
        for control in self.spins.values():
            control.retranslate()

    def show_picked(self, picked: dict | None) -> None:
        """The values the remix on screen was made with, shown in the knobs left on Automatic
        (None or {}: no remix on screen)."""
        for key, control in self.spins.items():
            value = (picked or {}).get(key)
            control.show_picked(float(value) if isinstance(value, (int, float)) else None)

    def rescale(self) -> None:
        t = theme.current()
        self.grid.setContentsMargins(0, 0, 0, t.label_gap)
        self.grid.setHorizontalSpacing(t.row_gap)
        self.grid.setVerticalSpacing(t.inline_gap)
        for row in range(1, self.grid.rowCount()):
            item = self.grid.itemAtPosition(row, 0)
            if item is not None and item.layout() is not None:
                for column in range(len(FINE_TUNING)):
                    cell = self.grid.itemAtPosition(row, column)
                    if cell is not None and cell.layout() is not None:
                        cell.layout().setSpacing(t.label_gap)

    def reset(self) -> None:
        """Every Fine Tuning setting back to AutoMashup's own default."""
        from uvr6.settings import DEFAULT_DATA

        self.ctx.binder.set_values({key: DEFAULT_DATA[key] for key in FINE_TUNING_KEYS})

    def is_default(self) -> bool:
        from uvr6.settings import DEFAULT_DATA

        return all(self.ctx.settings.get(key) == DEFAULT_DATA[key] for key in FINE_TUNING_KEYS)


class _DrawerScroll(QScrollArea):
    """The Fine Tuning drawer's frame: as tall as the drawer when the window has the room, and a
    scrolling part of it when it has not, so the window never has to pass the screen."""

    def sizeHint(self) -> QSize:  # noqa: N802
        inner = self.widget()
        if inner is None:
            return super().sizeHint()
        hint = inner.sizeHint()
        # a label that may wrap makes the least height larger than the height asked for,
        # and a scroll area never makes its widget smaller than that: the larger of the two
        # keeps the drawer from opening short with its Reset button cut
        return QSize(hint.width(), max(hint.height(), inner.minimumSizeHint().height()) + 2)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, theme.pixel(84))

    def setWidget(self, widget: QWidget) -> None:  # noqa: N802 (Qt name)
        super().setWidget(widget)
        widget.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt name)
        # the rows ask for another height (a language with longer labels): the window's layout keeps
        # the height this drawer asked for before until it is told of the new one
        if event.type() == QEvent.LayoutRequest and watched is self.widget():
            self.updateGeometry()
        return super().eventFilter(watched, event)


class AutoMashupWindow(QWidget):
    """The songs of an AutoMashup remix and the versions made from them. One instance per main window."""

    start_requested = Signal()          # Save Remix: the main window starts the AutoMashup tool, which writes it
    creating_changed = Signal(bool)     # a remix began or ended being made (the main window treats it as a run)
    _winding = None                     # a job given up by closing the window, until its thread has ended
    tracks_changed = Signal()           # the songs or their controls changed (the panel's line follows)
    analysis_changed = Signal()         # a song's analysis started or ended (the panel's row says so)
    playback_started = Signal()         # the remix began to play (the main window pauses Finished Results)
    stop_run_requested = Signal()       # Stop under the mirrored bar: the main window stops its run
    accepts_stems = True                # a stem's name in Finished Results can be dragged in (StemDragLabel)
    _job_progress = Signal(float)       # from the worker thread, 0 to 1
    _job_line = Signal(str)             # from the worker thread: a line the job says while it works

    def __init__(self, ctx, parent: QWidget | None = None):
        super().__init__(parent, Qt.Window)
        self.ctx = ctx
        self.settings = ctx.settings
        self.cache = ctx.waveform_cache()
        self.store = am.STORE
        self.store.listening = True             # a run from the main window keeps its remix for this window
        i18n.bind_text(self, "AutoMashup", "setWindowTitle")
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.rows: list[SongRow] = []
        self._queue: list[SongRow] = []         # songs waiting for their analysis, one at a time
        self._worker: FunctionWorker | None = None
        self._busy = False                      # the main window is running something
        self._run_progress = None               # the main window's AutoMashup run, 0 to 100, mirrored here
        # the remix on screen and what plays it
        self.version: am.RemixVersion | None = None
        self.mixer: StemMixer | None = None
        self.engine: PlaybackController | None = None      # made with the first remix (it owns the audio thread)
        self._job: FunctionWorker | None = None            # a remix being made, or a version being brought back
        self._job_cancel: CancelToken | None = None
        self._job_text = ""
        self._message = ""                      # the last thing said on the status line
        self._message_is_condition = False
        self._saving: am.RemixVersion | None = None        # the version Save Remix handed to the run
        self._known = len(self.store.versions)  # the versions seen so far (a main window run can add one)
        self._spans: list[tuple[float, float, list[int]]] = []     # the stretches of the remix with parts in them
        self._span_now: int | None = -1
        self._scrubbing = False
        self._scrub_pending: int | None = None
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(SCRUB_INTERVAL_MS)
        self._scrub_timer.timeout.connect(self._flush_scrub)
        # Add from Results: the main window says what the last separation made (a StemPicker, None
        # when there is none), and Choose Stems asks which of it to add (stem_asker, when set, answers instead).
        self.results_provider = None
        self.stem_asker = None
        self._song_of: dict[str, str] = {}      # a stem UVR made, by its file: the song it was separated from
        # Suggest: which of the songs go well together (suggestion_asker, when set, answers in the menu's place).
        self.suggestion_asker = None
        self._suggest_pending = False           # Suggest was clicked while the songs were being analysed
        # the window's own changes of size, so that it gives back what it took: the size
        # from before a larger Text Size grew it, and the height Fine Tuning added when it opened
        self._self_resizing = False
        self._sized_once = False
        self._settled = False                   # shown, and past the resize the show itself brings
        self._size_before_growth: QSize | None = None
        self._tuning_room: tuple[int, int] | None = None      # (the height after the drawer opened, what it added)
        # a song is analysed once: its analysis is kept beside UVR's settings
        folder = getattr(getattr(ctx, "paths", None), "user_data_dir", None)
        am.set_analysis_dir(os.path.join(str(folder), "automashup_analysis") if folder else "")
        self._build()
        self._job_progress.connect(self._on_job_progress)
        self._job_line.connect(self._on_job_line)
        theme.notifier.changed.connect(self.rescale)
        self.cache.ready.connect(self._on_peaks_ready)
        self.rescale()
        from uvr6.ui.windows import fit_size

        fit_size(self, theme.pixel(760), theme.pixel(600))
        self._sized_once = True
        for track in am.tracks_from_settings(self.settings):
            self._add_row(track)
        self._refresh()
        if self.store.versions:
            self.show_version(self.store.versions[-1])

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        hints = getattr(self.ctx, "hints", None)
        self.root = QVBoxLayout(self)
        self.title = title_label("AutoMashup")
        self.root.addWidget(self.title)
        self.title_gap = QSpacerItem(0, 0)
        self.root.addItem(self.title_gap)
        self.songs_heading = group_heading("Songs")
        self.root.addWidget(self.songs_heading)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        i18n.bind_text(self.scroll, "Songs", "setAccessibleName")
        self.rows_host = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_host)
        self.empty = still_label("", lines=3)
        set_role(self.empty, "status")
        self.empty.setAlignment(Qt.AlignCenter)
        i18n.bind_text(self.empty, EMPTY_TEXT)
        self.rows_layout.addWidget(self.empty)
        self.rows_layout.addStretch(1)
        self.scroll.setWidget(self.rows_host)
        self.root.addWidget(self.scroll, 1)
        self.main_group = QButtonGroup(self)
        self.main_group.setExclusive(True)

        # ---- Fine Tuning: a bar, and the drawer it opens (closed until asked for)
        self.tuning_bar = FineTuningBar()
        self.tuning_bar.toggled.connect(self._on_tuning_toggled)
        self.root.addWidget(self.tuning_bar)
        self.tuning = FineTuningDrawer(self.ctx)
        self.tuning_scroll = _DrawerScroll()
        self.tuning_scroll.setWidgetResizable(True)
        self.tuning_scroll.setFrameShape(QScrollArea.NoFrame)
        self.tuning_scroll.setFocusPolicy(Qt.NoFocus)
        self.tuning_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tuning_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.tuning_scroll.setWidget(self.tuning)
        i18n.bind_text(self.tuning_scroll, "Fine Tuning", "setAccessibleName")
        self.tuning_scroll.hide()
        self.root.addWidget(self.tuning_scroll)
        self.ctx.binder.bind_custom(self.tuning_bar, list(FINE_TUNING_KEYS), self._refresh_tuning_info)

        # ---- Remix: the versions made this session, heard here (hidden until there is one)
        self.remix_box = QWidget()
        self.remix_layout = QVBoxLayout(self.remix_box)
        self.remix_layout.setContentsMargins(0, 0, 0, 0)
        self.remix_heading = group_heading("Remix")
        self.remix_layout.addWidget(self.remix_heading)
        self.version_row = QHBoxLayout()
        self.prev_version = _icon_button("chevron_left.svg", "Previous version")
        self.prev_version.clicked.connect(lambda: self.step_version(-1))
        self.version_label = QLabel("")
        self.version_label.setAlignment(Qt.AlignCenter)
        self.next_version = _icon_button("chevron_right.svg", "Next version")
        self.next_version.clicked.connect(lambda: self.step_version(1))
        self.version_info = still_label("", lines=1, translate=False)
        set_role(self.version_info, "status")
        self.save_button = QPushButton()
        i18n.bind_text(self.save_button, "Save Remix")
        self.save_button.setProperty("role", "outline")
        self.save_button.setCursor(Qt.PointingHandCursor)
        self.save_button.setFocusPolicy(Qt.TabFocus)
        self.save_button.clicked.connect(self.save_remix)
        self.version_row.addWidget(self.prev_version)
        self.version_row.addWidget(self.version_label)
        self.version_row.addWidget(self.next_version)
        self.version_row.addWidget(self.version_info, 1)
        self.version_row.addWidget(self.save_button)
        self.remix_layout.addLayout(self.version_row)
        self.remix_wave = PartsWaveformView()
        self.remix_wave.seek_requested.connect(self.seek_seconds)
        self.remix_wave.scrub_started.connect(self._on_scrub_started)
        self.remix_wave.scrubbed.connect(self._on_wave_scrub)
        self.remix_wave.scrub_finished.connect(lambda _s: self._end_scrub())
        self.remix_layout.addWidget(self.remix_wave)
        self.transport = QHBoxLayout()
        self.play_button = PlayButton()
        self.play_button.setFocusPolicy(Qt.TabFocus)
        i18n.bind(self.play_button, self._retranslate_play)
        self.play_button.clicked.connect(self.toggle_play)
        self.stop_button = _icon_button("stop.svg", "Stop")
        self.stop_button.clicked.connect(self.stop_play)
        self.position_label = QLabel("0:00 / 0:00")
        self.position_label.setProperty("role", "value")
        self.prev_part = _icon_button("chevron_left.svg", "Previous part")
        self.prev_part.clicked.connect(lambda: self.step_part(-1))
        self.next_part = _icon_button("chevron_right.svg", "Next part")
        self.next_part.clicked.connect(lambda: self.step_part(1))
        self.part_label = still_label("", lines=1, translate=False)
        set_role(self.part_label, "status")
        self.hear = SegmentedControl([(HEAR_REMIX, tr("Remix")), (HEAR_MAIN, tr("Main Track"))])
        self.hear.changed.connect(self._on_hear)
        i18n.bind(self.hear, lambda: self.hear.set_labels({HEAR_REMIX: tr("Remix"), HEAR_MAIN: tr("Main Track")}))
        i18n.bind_text(self.hear, "Hear the remix or the main track alone", "setAccessibleName")
        self.transport.addWidget(self.play_button)
        self.transport.addWidget(self.stop_button)
        self.transport.addWidget(self.position_label)
        self.transport.addWidget(self.prev_part)
        self.transport.addWidget(self.next_part)
        self.transport.addWidget(self.part_label, 1)
        self.transport.addWidget(self.hear)
        self.remix_layout.addLayout(self.transport)
        self.remix_box.hide()
        self.root.addWidget(self.remix_box)

        self.root.addWidget(separator())
        self.actions = QHBoxLayout()
        self.add_button = QPushButton()
        i18n.bind_text(self.add_button, "Add Songs...")
        self.add_button.setProperty("role", "outline")
        self.add_button.setCursor(Qt.PointingHandCursor)
        self.add_button.clicked.connect(self._on_add_clicked)
        # the stems of the last separation, chosen in the same Choose Stems step Finished Results opens
        self.results_button = QPushButton()
        i18n.bind_text(self.results_button, "Add from Results...")
        # a full button beside Add Songs: the window's least width follows
        # the actions row, so it grows a little rather than cut a button
        self.results_button.setProperty("role", "outline")
        self.results_button.setCursor(Qt.PointingHandCursor)
        self.results_button.clicked.connect(self.add_from_results)
        # the songs are analysed by themselves as they arrive: this shows it happen and runs it again
        self.analyze_button = QPushButton()
        i18n.bind_text(self.analyze_button, "Analyze")
        self.analyze_button.setCursor(Qt.PointingHandCursor)
        self.analyze_button.clicked.connect(self.analyze_again)
        self._main_by_user = False      # the user named the main track: AutoMashup no longer chooses it
        # from a pile of songs and stems, which go well together. An option:
        # it shows with three or more songs, and Create Remix works the same without it
        self.suggest_button = QPushButton()
        i18n.bind_text(self.suggest_button, "Suggest")
        self.suggest_button.setCursor(Qt.PointingHandCursor)
        self.suggest_button.clicked.connect(self.suggest)
        self.clear_button = QPushButton()
        i18n.bind_text(self.clear_button, "Clear")
        self.clear_button.setCursor(Qt.PointingHandCursor)
        self.clear_button.clicked.connect(self.clear)
        self.job_progress = GlideProgressBar()
        self.job_progress.setRange(0, 1000)
        self.job_progress.setTextVisible(False)
        self.job_progress.setProperty("role", "download")
        i18n.bind_text(self.job_progress, "Remix progress", "setAccessibleName")
        self.job_progress.hide()
        self.job_stop = QPushButton()
        i18n.bind_text(self.job_stop, "Stop")
        self.job_stop.setCursor(Qt.PointingHandCursor)
        self.job_stop.clicked.connect(self.stop_job)
        self.job_stop.hide()
        self.another_button = QPushButton()
        i18n.bind_text(self.another_button, "Try Another")
        self.another_button.setCursor(Qt.PointingHandCursor)
        self.another_button.clicked.connect(self.try_another)
        self.create_button = QPushButton()
        i18n.bind_text(self.create_button, "Create Remix")
        # the filled button, the one the eye lands on once the songs are in
        self.create_button.setProperty("role", "primary")
        self.create_button.setCursor(Qt.PointingHandCursor)
        self.create_button.clicked.connect(self.create_remix)
        self.actions.addWidget(self.add_button)
        self.actions.addWidget(self.results_button)
        self.actions.addWidget(self.clear_button)
        self.actions.addWidget(self.analyze_button)
        self.actions.addWidget(self.suggest_button)
        self.actions.addStretch(1)
        self.actions.addWidget(self.job_progress, 100)      # up to its full width before the empty room grows
        self.actions.addWidget(self.job_stop)
        self.actions.addWidget(self.another_button)
        self.actions.addWidget(self.create_button)
        self.root.addLayout(self.actions)
        # the one line under the actions: a STATUS (what is being made, what was saved) or a
        # CONDITION (what is missing), never moving a row
        self.hint = still_label("", lines=1, translate=False)
        set_role(self.hint, "status")
        self.root.addWidget(self.hint)

        if hints is not None:
            for w in (self.add_button, self.clear_button):
                hints.topic(w, "automashup_songs")
            hints.topic(self.results_button, "automashup_add_results")
            hints.topic(self.analyze_button, "automashup_analyze")
            hints.topic(self.suggest_button, "automashup_suggest")
            for w in (self.create_button, self.job_stop, self.job_progress):
                hints.topic(w, "automashup_create")
            hints.topic(self.another_button, "automashup_try_another")
            hints.topic(self.tuning_bar, "automashup_fine_tuning")
            for w in (self.prev_version, self.next_version, self.version_label):
                hints.topic(w, "automashup_versions")
            hints.topic(self.save_button, "automashup_save")
            for w in (self.play_button, self.stop_button, self.remix_wave):
                hints.topic(w, "automashup_play")
            for w in (self.prev_part, self.next_part):
                hints.topic(w, "automashup_parts")
            hints.topic(self.hear, "automashup_compare")
            for key in self.hear.keys():
                hints.topic(self.hear.button(key), "automashup_compare")
        i18n.bind(self, self._retranslate)

    def _retranslate(self) -> None:
        self.remix_wave.setAccessibleName(tr("Remix waveform"))
        if hasattr(self, "hint"):
            self._refresh_versions()
            self._show_part(force=True)
            self._refresh_tuning_info()

    def rescale(self) -> None:
        from uvr6.ui.windows import surface_margins

        before = QSize(self.size()) if self._sized_once else None
        t = theme.current()
        gap = t.inline_gap
        side, top = surface_margins()
        self.root.setContentsMargins(side, top, side, top)
        self.root.setSpacing(gap)
        self.title_gap.changeSize(0, max(0, t.row_gap + 2 - gap))
        self.root.invalidate()
        for layout in (self.actions, self.version_row, self.transport):
            layout.setSpacing(gap)
        self.remix_layout.setSpacing(gap)
        self.rows_layout.setContentsMargins(0, 2, 0, 2)
        self.rows_layout.setSpacing(t.panel_gap)
        self.scroll.setMinimumHeight(theme.pixel(124))      # one song's row whole, at the smallest size
        # as wide as the row can spare: its full width in a roomy window, less at the smallest size
        self.job_progress.setMinimumWidth(theme.pixel(40))
        self.job_progress.setMaximumWidth(theme.pixel(140))
        self.job_progress.setFixedHeight(theme.pixel(6))
        self.version_label.setFixedWidth(_text_width(self.version_label, tr("Version {0} of {1}").format(12, 12)))
        self.position_label.setMinimumWidth(_text_width(self.position_label, "00:00 / 00:00"))
        self.remix_wave.rescale()
        self.tuning.rescale()
        for row in self.rows:
            row.rescale()
        self._fit()
        self._keep_size(before)

    def _keep_size(self, before: QSize | None) -> None:
        """The size the window had comes back when the text allows it again. A larger Text Size grows
        a window that is too small for it, and the window would otherwise stay that size at every
        smaller text size (the main window follows the same rule). The size from before the growth
        is remembered until the user sizes the window."""
        if before is not None and self._size_before_growth is None and (
                self.width() > before.width() or self.height() > before.height()):
            self._size_before_growth = before
        kept = self._size_before_growth
        if kept is None or self.isMaximized() or self.isFullScreen():
            return
        least = self.minimumSize()
        wanted = QSize(max(kept.width(), least.width()), max(kept.height(), least.height()))
        if wanted != self.size():
            self._self_resize(wanted.width(), wanted.height())
        if self.size() == kept:
            self._size_before_growth = None

    def _self_resize(self, width: int, height: int) -> None:
        """A size the window gives itself: not the user's choice of size (see resizeEvent)."""
        self._self_resizing = True
        try:
            self.resize(width, height)
        finally:
            self._self_resizing = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if (self._settled and not self._self_resizing and self.isVisible() and event.oldSize().isValid()
                and not self.isMaximized() and not self.isFullScreen()):
            # the user sized the window: that size is theirs, and nothing is given back from it
            self._size_before_growth = None
            self._tuning_room = None

    def _settle(self) -> None:
        self._settled = self.isVisible()

    def _fit(self) -> None:
        """The least size: what the parts on screen need (the songs keep one row's room), never more
        than the screen has."""
        from uvr6.ui.windows import fit_minimum

        self.root.activate()
        needed = self.root.minimumSize().height()
        # never narrower than the row of actions needs at its fullest, while a remix is made (the
        # progress bar and Stop shown) and with Add from Results a full button.
        # A language with longer words needs more.
        parts = (self.add_button, self.results_button, self.clear_button, self.analyze_button, self.suggest_button,
                 self.job_stop, self.another_button, self.create_button)
        margins = self.root.contentsMargins()
        row = (sum(w.minimumSizeHint().width() for w in parts) + self.job_progress.minimumWidth()
               + self.actions.spacing() * len(parts) + margins.left() + margins.right())
        self._self_resizing = True      # a larger least size grows the window: not the user's doing
        try:
            fit_minimum(self, max(theme.pixel(640), self.root.minimumSize().width(), row), max(theme.pixel(420), needed))
        finally:
            self._self_resizing = False

    def _make_room(self, extra: int) -> int:
        """Something opened under the songs (the drawer, the Remix section): the window grows by its
        height when the screen has the room, and stays on the screen. Returns how much it grew."""
        from uvr6.ui.windows import available_geometry, room_for

        self._fit()
        if extra <= 0 or not self.isVisible() or self.isMaximized() or self.isFullScreen():
            return 0
        room = room_for(self)
        was = self.height()
        height = min(was + int(extra), room.height())
        if height > was:
            self._self_resize(self.width(), height)
            area = available_geometry(self)
            over = self.frameGeometry().bottom() - area.bottom()
            if over > 0:
                self.move(self.x(), max(area.top(), self.y() - over))
            if self._tuning_room is not None:
                # the Remix section came while the drawer was open: the drawer's share is still its own
                self._tuning_room = (self.height(), self._tuning_room[1])
        return self.height() - was

    # ------------------------------------------------------------------ songs
    def tracks(self) -> list[am.MashupTrack]:
        return [row.track for row in self.rows]

    def _add_and_say(self, paths) -> int:
        """Add Songs and a drop: when nothing was added, the line says why (a folder, a song
        already in the list, a file that is not audio or video). The drag itself is accepted, so
        a drop that changes nothing always gets a line. A folder is not opened."""
        paths = [str(p) for p in paths]
        known = {os.path.normcase(os.path.abspath(r.track.path)) for r in self.rows}
        added = self.add_paths(paths)
        if added and getattr(self, "_said_nothing_added", False):
            # songs came in after all: the "Nothing was added." line of the drop before is cleared
            self._said_nothing_added = False
            self._say("")
        if added or not paths:
            return added
        if any(os.path.isdir(p) for p in paths):
            text = tr("Nothing was added. A folder can't be dropped here. Open it and drop its songs, or click Add Songs.")
        elif any(os.path.normcase(os.path.abspath(p)) in known for p in paths):
            text = tr("Nothing was added. These songs are already in the list.")
        else:
            text = tr("Nothing was added. These aren't audio or video files.")
        self._say(text, condition=True)
        self._said_nothing_added = True
        return 0

    def add_paths(self, paths) -> int:
        """Add the audio files among ``paths`` (folders are not opened). The first song ever added is
        the main track. Returns how many were added. A song already in the list is not added twice."""
        known = {os.path.normcase(os.path.abspath(r.track.path)) for r in self.rows}
        added = 0
        for path in paths:
            path = str(path)
            if not os.path.isfile(path) or not path.lower().endswith(AUDIO_EXTENSIONS):
                continue
            key = os.path.normcase(os.path.abspath(path))
            if key in known:
                continue
            known.add(key)
            self._add_row(am.MashupTrack(path=path, main=not self.rows))
            added += 1
        if added:
            self._refresh()
            self._save()
        return added

    def add_stems(self, stems) -> int:
        """Add stems UVR made (chosen in Choose Stems, or dragged out of Finished Results). Each one
        arrives as what it is: its kind of track is set, and its volume in the player is its level.
        With no song in the window yet, one of them becomes the main track (``ar.tracks_of``).
        Returns how many were added. A stem already in the list is not added twice."""
        known = {os.path.normcase(os.path.abspath(r.track.path)) for r in self.rows}
        fresh, skipped, gone = [], 0, 0
        for stem in stems:
            path = str(getattr(stem, "path", "") or "")
            if not os.path.isfile(path):
                # moved, deleted or replaced by a newer run since the list was made:
                # counted, so the line can say so
                gone += 1
                continue
            if not path.lower().endswith(AUDIO_EXTENSIONS):
                continue
            key = os.path.normcase(os.path.abspath(path))
            if key in known:
                skipped += 1
                continue
            known.add(key)
            fresh.append(stem)
            source = str(getattr(stem, "source_path", "") or "")
            if source:
                self._song_of[key] = os.path.normcase(os.path.abspath(source))
        for track in ar.tracks_of(fresh, has_songs=bool(self.rows)):
            self._add_row(track)
        if fresh:
            self._refresh()
            self._save()
        if gone == 1:
            missing = tr("1 stem is no longer where UVR saved it, so it was left out. Run the separation again to "
                         "make it.")
        elif gone:
            missing = tr("{count} stems are no longer where UVR saved them, so they were left out. Run the "
                         "separation again to make them.").format(count=gone)
        else:
            missing = ""
        if not fresh:
            if gone:
                self._say(tr("Nothing was added.") + " " + missing, condition=True)
            elif skipped:
                self._say(tr("Nothing was added. These stems are already in the list."))
            return 0
        if len(fresh) == 1:
            text = tr("1 stem added.")
        else:
            text = tr("{count} stems added.").format(count=len(fresh))
        if skipped:
            text += " " + tr("{count} already in the list.").format(count=skipped)
        if missing:
            text += " " + missing
        # what to do next, in the same line (with one song in the list, the line says what is missing)
        if self.one_song_only():
            text += " " + tr("They are all from one song. Add another song, then click Create Remix.")
        elif self.can_create():
            text += " " + tr("Click Create Remix to hear your remix.")
        self._say(text, condition=bool(gone))      # stems left out: the line stays until it was read
        return len(fresh)

    def one_song_only(self) -> bool:
        """Whether every song in the list is a stem of one and the same song (UVR made them all from
        it): a remix of a song with itself. A song added by hand is never counted as one."""
        keys = [os.path.normcase(os.path.abspath(r.track.path)) for r in self.rows]
        songs = {self._song_of.get(key, "") for key in keys}
        return len(keys) > 1 and len(songs) == 1 and "" not in songs

    def add_from_results(self) -> int:
        """Add from Results: Choose Stems on the stems of the last separation. Returns how many
        were added."""
        picker = self.results_provider() if self.results_provider is not None else None
        if picker is None or picker.is_empty():
            self._say(tr("There are no results to add yet. Run a separation first, then click Add from Results again."))
            return 0
        if self.stem_asker is not None:
            chosen = self.stem_asker(picker)
        else:
            from uvr6.ui.player.stem_picker import choose_stems

            chosen = choose_stems(picker, getattr(self.ctx, "hints", None), self, adding=True)
        return self.add_stems(chosen) if chosen else 0

    def use_as_main(self, path: str) -> bool:
        """Make ``path`` the main track, adding it when it is not a song yet (the song chosen in the
        main window's Select Input, when that rule is on). Returns whether anything changed."""
        if not path:
            return False
        key = os.path.normcase(os.path.abspath(path))
        row = next((r for r in self.rows if os.path.normcase(os.path.abspath(r.track.path)) == key), None)
        if row is not None and row.track.main:
            return False
        if row is None:
            if not self.add_paths([path]):
                return False
            row = self.rows[-1]
        if row.mute.isChecked():
            row.mute.setChecked(False)
        self.set_main(row)
        return True

    def _add_row(self, track: am.MashupTrack) -> SongRow:
        self._message = ""      # a line about the list as it was no longer holds
        row = SongRow(track, getattr(self.ctx, "hints", None))
        self.main_group.addButton(row.main_button)
        row.changed.connect(self._on_row_changed)
        row.retime_requested.connect(self._on_retime)
        row.main_chosen.connect(self._on_main_chosen)
        row.remove_requested.connect(self.remove_row)
        self.rows_layout.insertWidget(self.rows_layout.count() - 1, row)
        self.rows.append(row)
        row.set_detailed(getattr(self, "_tuning_open", False))
        row.wave.set_peaks(self.cache.request(track.path, PRIORITY_NOW))
        found = am.analysis_for(track)
        if found is not None:
            row.show_found()
            # analysed earlier this session: what follows an analysis (the main track that suits
            # best, the summary) still happens, once every song of this add is in
            QTimer.singleShot(0, self._after_analysis)
        else:
            row.set_analysing()
            self._queue.append(row)
            self._next_analysis()
        return row

    def _on_retime(self, row: SongRow) -> None:
        """A song's tempo was set by hand (or put back on Automatic): its beat grid is found again
        for that tempo, unless that analysis was already made this session."""
        if row not in self.rows:
            return
        if am.analysis_for(row.track) is not None:
            row.show_found()
            self._after_analysis()
            return
        if row not in self._queue:
            row.set_analysing()
            self._queue.append(row)
        self._next_analysis()
        self._refresh()

    def set_main(self, row: SongRow) -> None:
        for r in self.rows:
            r.set_main(r is row)
        self._refresh()
        self._save()

    def _on_main_chosen(self, row: SongRow) -> None:
        self._main_by_user = True       # the user's choice stands: the analysis no longer picks one
        self.set_main(row)

    def remove_row(self, row: SongRow) -> None:
        if row not in self.rows:
            return
        was_main = row.track.main
        self.rows.remove(row)
        if row in self._queue:
            self._queue.remove(row)
        self.main_group.removeButton(row.main_button)
        self.rows_layout.removeWidget(row)
        row.hide()              # gone from the screen now, deleted when the event loop comes round
        row.deleteLater()
        self._message = ""      # what the line said was about the list as it was
        if was_main and self.rows:
            self.rows[0].set_main(True)
        self._refresh()
        self._save()

    def clear(self) -> None:
        for row in list(self.rows):
            self.remove_row(row)
        self._main_by_user = False      # a fresh list: AutoMashup chooses the main track again

    def _on_row_changed(self) -> None:
        self._refresh()
        self._save()

    def _save(self) -> None:
        self.settings.automashup_tracks = [t.to_dict() for t in self.tracks()]
        self.tracks_changed.emit()

    def _hold_rows_height(self) -> None:
        """The songs' holder is at least as tall as its rows need, so the list scrolls. Otherwise the
        scroll area keeps the holder at the viewport's height and many songs are squashed into
        rows too short to read, with nothing to scroll."""
        self.rows_layout.invalidate()
        self.rows_layout.activate()
        need = self.rows_layout.minimumSize().height()
        if self.rows_host.minimumHeight() != need:
            self.rows_host.setMinimumHeight(need)

    def _hold_rows_height_later(self) -> None:
        import shiboken6

        if shiboken6.isValid(self) and shiboken6.isValid(self.rows_host):
            self._hold_rows_height()

    def _refresh(self) -> None:
        """The empty hint, who is left out, what can be done now, and the lines that say so."""
        self.empty.setVisible(not self.rows)
        self._hold_rows_height()
        # new rows count only once they are shown: measured again when the event loop comes round
        QTimer.singleShot(0, self._hold_rows_height_later)
        used = {id(t) for t in am.remix_tracks(self.tracks())}
        for row in self.rows:
            row.set_silenced(not row.track.main and id(row.track) not in used)
        working = self.is_creating()
        ready = self.can_create() and not self._busy and not working
        self.create_button.setEnabled(ready)
        self.another_button.setEnabled(ready)
        self.clear_button.setVisible(bool(self.rows))
        self.analyze_button.setVisible(bool(self.rows))
        self.analyze_button.setEnabled(not working and not self._busy and not self.is_analysing())
        self.suggest_button.setVisible(len(self.rows) >= 3)
        self.suggest_button.setEnabled(not working and not self._busy)
        mirroring = not working and self._run_progress is not None
        if mirroring:
            self.job_progress.setValue(int(10 * min(max(self._run_progress, 0), 100)))
        self.job_progress.setVisible(working or mirroring)
        self.job_stop.setVisible(working or mirroring)
        # grayed while a remix is made: the button says why
        busy_tip = tr(CREATE_BUSY_TEXT)
        current = self.create_button.toolTip()
        if working or self._busy or mirroring:
            if current != busy_tip:
                self._create_tip = current
                self.create_button.setToolTip(busy_tip)
        elif current == busy_tip:
            self.create_button.setToolTip(getattr(self, "_create_tip", ""))
        self._refresh_versions()
        self._show_hint()

    def can_create(self) -> bool:
        tracks = self.tracks()
        return am.main_track(tracks) is not None and bool(am.remix_tracks(tracks))

    def status_text(self) -> str:
        """What stands between the songs and a remix ("" when nothing does)."""
        tracks = self.tracks()
        if self.is_creating():
            return self._job_text
        if self._busy:
            return tr("Processing...")
        if len(tracks) == 1:
            return tr("Add at least one song to remix the main track with.")
        if tracks and not am.remix_tracks(tracks):
            return tr("Every remix track is muted.")
        return ""

    def _show_hint(self) -> None:
        text, condition = self.status_text(), False
        if self._message and self._message_is_condition and not self.is_creating():
            # a problem the user must know about (stems that are gone, a remix that failed) is not
            # hidden by the standing line, such as "Add at least one song"
            text, condition = self._message, True
        elif not text and self._message:
            text, condition = self._message, self._message_is_condition
        if not text:
            text = self._next_step()
        role = "condition" if condition else "status"
        if self.hint.property("role") != role:
            set_role(self.hint, role)
        self.hint.setText(text)
        self.hint.setToolTip(text)

    def _next_step(self) -> str:
        """The one thing to do next, when nothing else is being said, so a
        first-time user knows how to use AutoMashup: add songs, then one button, then listen."""
        tracks = self.tracks()
        if not tracks:
            return tr("Start here: click Add Songs and choose two or more songs or stems.")
        if self.is_analysing():
            return tr("Analyzing your songs...")
        if self.can_create() and not self.store.versions:
            summary = am.summary_of(tracks, self._max_stretch())
            return (summary + " " if summary else "") + tr("Click Create Remix to hear your remix.")
        return ""

    def _say(self, text: str, condition: bool = False) -> None:
        self._message, self._message_is_condition = text or "", bool(condition)
        self._show_hint()

    def set_busy(self, busy: bool) -> None:
        """The main window is running a job: making and saving a remix wait for it. When the job
        ends, a remix it made or saved shows here."""
        was = self._busy
        self._busy = bool(busy)
        if not self._busy:
            self._run_progress = None       # the run ended: its bar goes
        if was and not self._busy:
            self._after_run()
        self._refresh()

    def set_run_progress(self, value) -> None:
        """The main window's AutoMashup run, 0 to 100: the bar and Stop show
        here and follow the main progress bar. None: no AutoMashup run, nothing mirrored."""
        self._run_progress = None if value is None or not self._busy else float(value)
        if self._run_progress is not None and not self.is_creating():
            self.job_progress.setValue(int(10 * min(max(self._run_progress, 0.0), 100.0)))
            if not self.job_progress.isVisible() or not self.job_stop.isVisible():
                self._refresh()
        elif value is None and self.job_progress.isVisible() and not self.is_creating():
            self._refresh()

    @staticmethod
    def _file_stamp(path):
        """A file as it is on the disk now (where, when written, how large), None when there is none."""
        try:
            info = os.stat(path)
        except (OSError, TypeError, ValueError):
            return None
        return (os.path.normcase(os.path.abspath(path)), info.st_mtime_ns, info.st_size)

    def _after_run(self) -> None:
        saved, self._saving = self._saving, None
        self.store.set_pending(None)        # a run that never took the hand off does not leave it behind
        # said only when this run wrote the file. After a Skip, a Stop or a run that failed, the path of
        # an earlier save is still there, and must not be said as Saved again
        if (saved is not None and saved.saved_path
                and self._file_stamp(saved.saved_path) != getattr(self, "_saved_before", None)):
            self._say(tr("Saved: {name}").format(name=os.path.basename(saved.saved_path)))
        self._saved_before = None
        if len(self.store.versions) != self._known:
            self._known = len(self.store.versions)
            newest = self.store.versions[-1] if self.store.versions else None
            if newest is not None and newest is not self.version and not self.is_creating():
                self.show_version(newest)

    # ------------------------------------------------------------------ analysis, one song at a time
    def _next_analysis(self) -> None:
        if self._worker is not None or not self._queue:
            return
        row = self._queue.pop(0)
        path, bpm = row.track.path, row.track.bpm

        def done(track) -> None:
            self._worker = None
            if row in self.rows:
                row.set_analysis(am.describe(track))
                row.show_found()        # in the key the user set, when one is set
                if row.track.bpm != bpm and row not in self._queue:
                    self._queue.append(row)     # the tempo was changed again while this one was made
            self._next_analysis()
            self._after_analysis()
            self._analysis_moved()

        def fail(message: str) -> None:
            self._worker = None
            if row in self.rows:
                row.set_analysis("", failed=analysis_failure(message))
            self._next_analysis()
            self._after_analysis()
            self._analysis_moved()

        self._worker = FunctionWorker(lambda: am.analyze_track(path, bpm=bpm), self, on_done=done, on_fail=fail)
        self._worker.start()
        self._analysis_moved()

    def _analysis_moved(self) -> None:
        import shiboken6

        if shiboken6.isValid(self):     # a worker that ends after the window is gone says nothing
            self.analysis_changed.emit()

    def analysis_failures(self) -> list[tuple[str, str]]:
        """The songs that could not be analyzed: (path, why) in the list's order."""
        return [(r.track.path, r.failed) for r in self.rows if r.failed]

    def is_analysing(self) -> bool:
        return self._worker is not None or bool(self._queue)

    def _max_stretch(self) -> float:
        try:
            return float(self.settings.automashup_max_stretch)
        except (TypeError, ValueError, AttributeError):
            return 8.0

    def _after_analysis(self) -> None:
        """Every song is analysed: AutoMashup picks the main track that suits best, unless the user
        named one, and the line under the buttons says what the remix will be."""
        import shiboken6

        if not shiboken6.isValid(self) or self.is_analysing():
            return          # a worker that ends after the window is gone changes nothing
        if self._suggest_pending:
            self._suggest_pending = False
            if len(self.rows) >= 3 and not self.is_creating() and not self._busy:
                if self.isActiveWindow():
                    # after this slot has returned: the menu runs its own event loop
                    QTimer.singleShot(0, self._suggest_when_ready)
                else:
                    # the user went elsewhere while the songs were analysed: a menu is not opened
                    # over whatever they are doing now
                    self._say(tr("The suggestions are ready. Click Suggest to see them."))
                return
        if not self._main_by_user and not self.is_creating():
            best = am.best_main(self.tracks(), self._max_stretch())
            row = next((r for r in self.rows if r.track is best), None) if best is not None else None
            if row is not None:
                self.set_main(row)
                self._say(tr(am.BEST_MAIN_TEXT).format(name=am.short_name(row.track.path)))
                return
        self._show_hint()
        self._refresh()

    # ------------------------------------------------------------------ suggestions
    def _same_song(self, a, b) -> bool:
        """Whether two of the window's songs are parts of one song: UVR separated them from the same
        file, or their names say so."""
        ka, kb = (os.path.normcase(os.path.abspath(t.path)) for t in (a, b))
        sa, sb = self._song_of.get(ka, ""), self._song_of.get(kb, "")
        if sa and sb:
            return sa == sb
        return ac.song_key(a.path) == ac.song_key(b.path)

    def suggestions(self) -> list:
        """The groups of songs that go well together, the best first (see automashup_candidates)."""
        return ac.suggest(self.tracks(), self._same_song)

    def suggest(self) -> None:
        """Suggest: a short menu of the groups that fit best. Choosing one makes its first song the
        main track and mutes the songs that are not in it. Nothing is removed."""
        if self.is_creating() or self._busy:
            return
        if len(self.rows) < 3:
            self._say(tr(ac.NEEDS_THREE_TEXT))
            return
        if self.is_analysing():
            # asked early: the menu opens by itself when the last song is analysed
            self._suggest_pending = True
            self._say(tr("Analyzing your songs. The suggestions open when it is done."))
            return
        found = self.suggestions()
        if not found:
            self._say(ac.why_none(self.tracks(), self._same_song))
            return
        if self.suggestion_asker is not None:
            chosen = self.suggestion_asker(found)
        else:
            chosen = self._ask_suggestion(found)
        if chosen is not None:
            self.use_suggestion(chosen)

    def _suggest_when_ready(self) -> None:
        import shiboken6

        if shiboken6.isValid(self) and self.isVisible() and not self.is_analysing():
            self.suggest()

    def _ask_suggestion(self, found):
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        for s in found:
            action = menu.addAction(tr("{songs} ({fit})").format(songs=s.title(), fit=s.word()))
            action.setToolTip(s.reasons())
            action.setData(s)
        picked = menu.exec(self.suggest_button.mapToGlobal(self.suggest_button.rect().topLeft()))
        menu.deleteLater()
        return picked.data() if picked is not None else None

    def use_suggestion(self, suggestion) -> bool:
        """Set the window up for ``suggestion``: its main track, its songs heard, the others muted.
        Returns whether it was done (False when one of its songs has left the list since)."""
        if self.is_creating() or self._busy:
            return False
        by_track = {id(r.track): r for r in self.rows}
        wanted = suggestion.tracks()
        if any(id(t) not in by_track for t in wanted):
            self._say(tr("One of these songs is no longer in the list. Click Suggest again."))
            return False
        keep = {id(t) for t in wanted}
        muted = 0
        for row in self.rows:
            inside = id(row.track) in keep
            if row.solo.isChecked():
                row.solo.setChecked(False)
            if row.mute.isChecked() == inside:
                row.mute.setChecked(not inside)
            muted += 0 if inside else 1
        self._main_by_user = True       # the suggestion's main track stands
        self.set_main(by_track[id(suggestion.main)])
        # what to do next comes first: on a narrow window the end of a long line is cut, and the
        # reasons were already read in the menu
        text = tr("Click Create Remix to hear your remix.")
        if muted:
            text += " " + tr("The other songs are left out, not removed. Mute, under Fine Tuning, brings one back.")
        self._say(text + " " + suggestion.reasons())
        return True

    def analyze_again(self) -> None:
        """Analyze: every song is analysed again, one at a time, and the summary follows."""
        if self.is_creating() or self._busy or not self.rows:
            return
        for row in self.rows:
            am.forget_analysis(row.track.path)
            if row not in self._queue:
                row.set_analysing()
                self._queue.append(row)
        self._say("")
        self._next_analysis()
        self._refresh()

    def _on_peaks_ready(self, path: str) -> None:
        for row in self.rows:
            if row.track.path == path:
                row.wave.set_peaks(self.cache.peaks(path))

    # ------------------------------------------------------------------ making a remix (a worker, with Stop)
    def is_creating(self) -> bool:
        return self._job is not None

    def is_winding_down(self) -> bool:
        """A remix given up by closing this window is still on its thread (until its next look at Stop): no
        other separation starts beside it."""
        job = self._winding
        if job is not None and not still_running(job):
            self._winding = job = None
        return job is not None

    def _recipe(self):
        """The recipe of the best remix of the songs and settings on screen (None, and the reason on
        the status line, when there is nothing to remix)."""
        self._save()
        try:
            return am.recipe_of(self.settings, variation=0)
        except Exception as e:  # noqa: BLE001 (said in UVR's words by the tool)
            self._say(str(e), condition=True)
            return None

    def create_remix(self) -> None:
        """The remix of the songs as they stand: made here, heard here, written by Save Remix."""
        if not self.can_create() or self._busy or self.is_creating():
            return
        recipe = self._recipe()
        if recipe is None:
            return
        found = self.store.find(recipe.signature)
        if found is not None:
            self.show_version(found)
            self._say(tr("This remix is already made. Try Another makes a different version."))
            return
        self._start_job(lambda check, progress: am.make_version(recipe, check, progress, self._job_line.emit),
                        tr("Creating the remix..."))

    def try_another(self) -> None:
        """A different version with the same songs and settings: the next one whose parts differ
        from every version made so far."""
        if not self.can_create() or self._busy or self.is_creating():
            return
        recipe = self._recipe()
        if recipe is None:
            return
        others = list(self.store.versions)

        def work(check, progress):
            version = am.plan_another(recipe, others, check, lambda f: progress(0.35 * f))
            return am.render_version(version, check, lambda f: progress(0.4 + 0.6 * f), self._job_line.emit)

        self._start_job(work, tr("Creating another version..."))

    def _clear_stopping_when_ended(self) -> None:
        """The line "Stopping..." goes once the given up remix has ended, so the window says the next step
        again and Create Remix is known to work."""
        if self.is_winding_down():
            QTimer.singleShot(300, self._clear_stopping_when_ended)
        elif self._message == tr("Stopping..."):
            self._say("")

    def _start_job(self, work, text: str, version: am.RemixVersion | None = None) -> None:
        """Run ``work(check, progress)`` (it returns the version) on a worker, then open its player
        there too. One job at a time. Stop ends it and nothing is kept."""
        if self.is_creating():
            return
        if self.is_winding_down():
            # a remix given up by closing this window is still stopping on its thread: the click is answered
            # in words instead of doing nothing
            self._say(tr("Stopping..."))
            self._clear_stopping_when_ended()
            return
        self.stop_play()
        cancel = CancelToken()
        emit = self._job_progress.emit

        def run():
            try:
                made = work(cancel.check, lambda f: emit(float(f))) if work is not None else version
                cancel.check()
                mixer = build_player(made)
                return ("done", made, mixer)
            except CancelledError:
                return ("stopped", None, None)
            except Exception as e:  # noqa: BLE001 (said on the window, and the details in the log)
                log.warning("AutoMashup could not make the remix: %s", e, exc_info=True)
                return ("failed", str(e), None)

        self._job_cancel = cancel
        self._job_text = text
        self._message = ""
        self.job_progress.setValue(0)
        self._job = FunctionWorker(run, self, on_done=lambda result: self._on_job_done(cancel, result),
                                   on_fail=lambda message: self._on_job_done(cancel, ("failed", message, None)))
        self.creating_changed.emit(True)        # before the thread starts: it reads the settings kept now
        self._job.start()
        self._refresh()

    def stop_job(self) -> None:
        if self._job_cancel is None and self._run_progress is not None:
            self.stop_run_requested.emit()      # the main window's run: stopped as its own Stop does
            return
        if self._job_cancel is not None:
            self._job_cancel.cancel()
            self._job_text = tr("Stopping...")
            self._show_hint()

    def _on_job_line(self, text: str) -> None:
        """A line the job says while it works. One that ends in "..." is what it is doing now
        (separating a song into stems for Stem-aware takes minutes), so it takes the status line until
        the next one. The other lines are the console's, at Save Remix."""
        cancel = self._job_cancel
        if self.is_creating() and cancel is not None and not cancel.is_cancelled and str(text).rstrip().endswith("..."):
            self._job_text = str(text)
            self._show_hint()

    def _on_job_progress(self, fraction: float) -> None:
        self.job_progress.setValue(int(1000 * min(max(fraction, 0.0), 1.0)))

    def _on_job_done(self, cancel: CancelToken, result) -> None:
        if cancel is not self._job_cancel:
            if result[0] == "done" and result[2] is not None:
                result[2].close()       # a job the window no longer waits for
            return
        self._job = None
        self._job_cancel = None
        self._job_text = ""
        self.creating_changed.emit(False)
        state, value, mixer = result
        if state == "done":
            is_new = value not in self.store.versions
            self.store.add(value)
            self._known = len(self.store.versions)
            if is_new:
                # Start Processing in the main window now writes this same remix
                self.settings.automashup_variation = int(value.variation)
            self._install(value, mixer)
            if is_new:
                # a new remix plays as soon as it is ready, from the start,
                # when the window is on screen and a sound device is there. The next step, said once.
                number = self.store.versions.index(value) + 1
                if self.isVisible() and self.engine is not None and self.engine.is_available:
                    self.engine.seek(0)
                    self.engine.play()
                    # songs far apart in tempo or key: the remix was made anyway, and this says why it
                    # may sound loose (the tooltip has the whole line)
                    # Stem-aware was chosen and Finer was used (no model, a separation that failed): said first
                    self._say(getattr(value, "stem_note", "") or getattr(value, "notice", "")
                              or tr("Version {0} is playing. Save Remix writes it to your output "
                                                 "folder.").format(number))
                else:
                    self._say(getattr(value, "stem_note", "")
                              or tr("Version {0} is ready. Click Play to hear it. Save Remix writes it to your output "
                                 "folder.").format(number))
        elif state == "failed":
            self._say(str(value), condition=True)
            QMessageBox.warning(self, tr("AutoMashup"), str(value))
        self._refresh()

    # ------------------------------------------------------------------ the versions
    def versions(self) -> list:
        return list(self.store.versions)

    def show_version(self, version: am.RemixVersion) -> None:
        """Bring ``version`` to the player. Its audio is rendered again first when the session let it
        go (the last few remixes keep theirs)."""
        if version is None or self.is_creating():
            return
        if version is self.version and self.mixer is not None:
            return
        if version.samples is None:
            if self._busy:
                # rendering it again can separate songs on the graphics card the run is using:
                # the versions that kept their audio still open
                self._say(tr("This version can be heard again when processing is done."), condition=True)
                return
            self._start_job(lambda check, progress: am.render_version(version, check, progress),
                            tr("Rendering this version again..."))
        else:
            self._start_job(None, tr("Opening the version..."), version=version)

    def step_version(self, delta: int) -> None:
        versions = self.store.versions
        if self.version not in versions:
            return
        index = versions.index(self.version) + int(delta)
        if 0 <= index < len(versions):
            self.show_version(versions[index])

    def _install(self, version: am.RemixVersion, mixer: StemMixer) -> None:
        """``version`` is the remix on screen, ``mixer`` what plays it."""
        if self.engine is None:
            self.engine = PlaybackController(self)
            self.engine.position_changed.connect(self._on_position)
            self.engine.state_changed.connect(self._on_state)
            self.engine.error.connect(lambda message: self._say(message, condition=True))
        old = self.mixer
        self.version = version
        self.mixer = mixer
        self.engine.load(mixer)
        if old is not None and old is not mixer:
            old.close()
        self.store.touch(version)
        shown = self.remix_box.isHidden()
        self.remix_box.setVisible(True)
        self.hear.set_segment_enabled(HEAR_MAIN, len(mixer) > 1)
        self.hear.set_current(HEAR_REMIX, emit=False)
        self._on_hear(HEAR_REMIX)
        self.remix_wave.set_duration(mixer.duration_seconds, fixed=True)
        self.remix_wave.set_peaks(version.peaks)
        self.remix_wave.set_position(0.0)
        # the stretches of the remix that have parts in them (two layers in one chorus are one stretch)
        parts = version.parts
        spans: list[tuple[float, float, list[int]]] = []
        for i, part in enumerate(parts):
            if spans and abs(spans[-1][0] - part.base_start) < 0.02 and abs(spans[-1][1] - part.base_end) < 0.02:
                spans[-1][2].append(i)
            else:
                spans.append((float(part.base_start), float(part.base_end), [i]))
        self._spans = spans
        self.tuning.show_picked(getattr(version, "picked", None))
        self.remix_wave.set_parts([(a, b) for a, b, _ in spans])
        self._show_song_parts()
        self._span_now = -1
        self._show_time(0)
        self._show_part(force=True)
        if shown:
            self._make_room(self.remix_box.sizeHint().height() + self.root.spacing())
        else:
            self._fit()

    def _show_song_parts(self) -> None:
        """Every song's waveform shades the parts the version on screen took from it."""
        parts = self.version.parts if self.version is not None else []
        for row in self.rows:
            key = os.path.normcase(os.path.abspath(row.track.path))
            row.part_indexes = [i for i, p in enumerate(parts)
                                if os.path.normcase(os.path.abspath(p.donor_path)) == key]
            row.wave.set_parts([(parts[i].donor_start, parts[i].donor_end) for i in row.part_indexes])

    def _refresh_versions(self) -> None:
        versions = self.store.versions
        version = self.version
        working = self.is_creating()
        index = versions.index(version) if version in versions else -1
        self.prev_version.setEnabled(index > 0 and not working)
        self.next_version.setEnabled(0 <= index < len(versions) - 1 and not working)
        self.save_button.setEnabled(version is not None and not self._busy and not working)
        for w in (self.play_button, self.stop_button, self.prev_part, self.next_part, self.remix_wave, self.hear):
            w.setEnabled(self.mixer is not None and not working)
        if version is None:
            self.version_label.setText("")
            self.version_info.setText("")
            return
        self.version_label.setText(tr("Version {0} of {1}").format(index + 1, len(versions)) if index >= 0 else "")
        # whether it is on the disk comes first: it is what a shortened line must still say
        if version.saved_path:
            text = tr("Saved as {name}.").format(name=os.path.basename(version.saved_path))
        else:
            text = tr("Not saved yet.")
        main = am.main_track(self.tracks())
        if main is None or os.path.normcase(os.path.abspath(main.path)) != os.path.normcase(os.path.abspath(version.main_path)):
            text += " " + tr("Remix of {main}.").format(main=os.path.basename(version.main_path))
        # which part of which song ("vocals from B, drums from C")
        count, names = len(version.plan.placements), am.parts_text([(p.donor_stem, p.donor_path) for p in version.parts])
        text += " " + (tr("1 part: {names}.").format(names=names) if count == 1
                       else tr("{count} parts: {names}.").format(count=count, names=names))
        self.version_info.setText(text)
        self.version_info.setToolTip(text)

    # ------------------------------------------------------------------ hearing it
    def _rate(self) -> float:
        return float(self.mixer.samplerate) if self.mixer is not None and self.mixer.samplerate else 0.0

    def _seconds_now(self) -> float:
        rate = self._rate()
        return self.engine.position / rate if rate and self.engine is not None else 0.0

    def is_playing(self) -> bool:
        return self.engine is not None and self.engine.state == PLAYING

    def toggle_play(self) -> None:
        if self.engine is not None and self.mixer is not None and not self.is_creating():
            self.engine.toggle()

    def stop_play(self) -> None:
        if self.engine is not None and self.mixer is not None:
            self.engine.stop()

    def seek_seconds(self, seconds: float) -> None:
        """An exact seek (a click, a key, a jump to a part) that the playhead shows at once."""
        if self.mixer is None or self.engine is None:
            return
        frames = max(0, min(int(round(float(seconds) * self._rate())), self.mixer.frames))
        self.engine.seek(frames)
        self._show_position(frames)

    def hearing(self) -> str:
        return self.hear.current() or HEAR_REMIX

    def set_hearing(self, what: str) -> None:
        self.hear.set_current(what)

    def _on_hear(self, what: str) -> None:
        """Remix or Main Track: one of the two is muted, at the same moment of the song."""
        if self.mixer is None:
            return
        only_main = what == HEAR_MAIN and len(self.mixer) > 1
        self.mixer.set_muted(0, only_main)
        if len(self.mixer) > 1:
            self.mixer.set_muted(1, not only_main)

    def lead_seconds(self) -> float:
        """One bar of the main track: what plays before a part, so it is heard coming in."""
        version = self.version
        try:
            grid = version.analysed[version.main_path].analysis.beat_grid
            bar = float(grid.beats_per_bar) * float(grid.beat_period)
        except Exception:  # noqa: BLE001
            bar = 0.0
        return bar if 0.5 <= bar <= 8.0 else LEAD_SECONDS

    def span_at(self, seconds: float) -> int | None:
        for i, (start, end, _parts) in enumerate(self._spans):
            if start <= seconds < end:
                return i
        return None

    def step_part(self, delta: int) -> None:
        """Jump to the next or the previous part and play: one bar before it, so the main track is
        heard around it."""
        if self.mixer is None or not self._spans or self.is_creating():
            return
        lead = self.lead_seconds()
        now = self._seconds_now()
        starts = [max(0.0, start - lead) for start, _end, _parts in self._spans]
        if delta > 0:
            later = [s for s in starts if s > now + 0.05]
            target = later[0] if later else starts[0]
        else:
            earlier = [s for s in starts if s < now - 1.0]
            target = earlier[-1] if earlier else starts[-1]
        self.seek_seconds(target)
        self.engine.play()

    def _show_position(self, frames: int) -> None:
        rate = self._rate()
        self.remix_wave.set_position(frames / rate if rate else 0.0)
        self._show_time(frames)
        self._show_part()

    def _on_position(self, frames: int) -> None:
        if self.mixer is None or self._scrubbing:
            return
        self._show_position(frames)

    def _show_time(self, frames: int) -> None:
        rate = self._rate()
        if not rate:
            self.position_label.setText("0:00 / 0:00")
            return
        self.position_label.setText(f"{format_time(frames / rate)} / {format_time(self.mixer.duration_seconds)}")

    def _show_part(self, force: bool = False) -> None:
        """What is being heard at the playhead: which songs are layered in here, or the main track alone."""
        version = self.version
        if version is None:
            self.part_label.setText("")
            return
        span = self.span_at(self.remix_wave.position())
        if span == self._span_now and not force:
            return
        self._span_now = span
        parts = version.parts
        active = set(self._spans[span][2]) if span is not None else set()
        self.remix_wave.set_active([span] if span is not None else [])
        for row in self.rows:
            indexes = row.part_indexes
            row.wave.set_active([n for n, i in enumerate(indexes) if i in active])
        if span is None:
            text = tr("Now: the main track alone")
        else:
            start, end, indexes = self._spans[span]
            names = ", ".join(os.path.basename(parts[i].donor_path) for i in indexes)
            text = tr("Now: {names}").format(names=names)
            where = tr("{start} to {end}").format(start=am._clock(start), end=am._clock(end))
        self.part_label.setText(text)
        self.part_label.setToolTip(text if span is None else f"{text} ({where})")

    def _on_scrub_started(self) -> None:
        self._scrubbing = True
        # silent while the mouse drags, playing on from the release (as in Finished Results)
        from uvr6.ui.player.engine import audible_scrub

        self._resume_after_scrub = self.engine is not None and self.engine.state == "playing" and not audible_scrub()
        if self._resume_after_scrub:
            self.engine.pause()

    def _on_wave_scrub(self, seconds: float) -> None:
        """The mouse moved during a drag: the picture follows, the audio waits for the release."""
        if self.mixer is None:
            return
        frames = max(0, min(int(round(seconds * self._rate())), self.mixer.frames))
        self._show_time(frames)
        self._show_part()
        from uvr6.ui.player.engine import audible_scrub

        if audible_scrub():
            self._scrub_pending = frames
            if not self._scrub_timer.isActive():
                self._scrub_timer.start()

    def _flush_scrub(self) -> None:
        if self._scrub_pending is not None and self.mixer is not None and self.engine is not None:
            frames, self._scrub_pending = self._scrub_pending, None
            self.engine.seek(frames)

    def _end_scrub(self) -> None:
        self._scrubbing = False
        self._scrub_timer.stop()
        self._scrub_pending = None
        if getattr(self, "_resume_after_scrub", False) and self.engine is not None:
            self._resume_after_scrub = False
            QTimer.singleShot(0, self.engine.play)

    def _on_state(self, state: str) -> None:
        reduce = bool(getattr(self.settings, "is_reduce_motion", False))
        self.play_button.set_playing(state == PLAYING, animate=not reduce)
        self._retranslate_play()
        if state == PLAYING:
            self.playback_started.emit()

    def _retranslate_play(self) -> None:
        text = tr("Pause") if self.play_button.is_playing() else tr("Play")
        self.play_button.setAccessibleName(text)

    # ------------------------------------------------------------------ saving
    def save_remix(self) -> None:
        """Write the version being heard: the AutoMashup tool runs in the main window, like every
        Audio Tool, and writes this very remix."""
        if self.version is None or self._busy or self.is_creating():
            return
        self.stop_play()
        self._saving = self.version
        self._saved_before = self._file_stamp(self.version.saved_path)
        self._message = ""
        self.store.set_pending(self.version)
        self.start_requested.emit()
        if not self._busy:
            # the run did not start (the main window said why): nothing is left handed over
            self._saving = None
            self.store.set_pending(None)

    # ------------------------------------------------------------------ Fine Tuning
    def _on_tuning_toggled(self, on: bool) -> None:
        self._tuning_open = bool(on)
        for row in self.rows:
            row.set_detailed(on)        # each song's kind, Mute, Solo and level belong to Fine Tuning
        self._hold_rows_height()        # the rows' height changes with their look
        self.tuning_scroll.setVisible(bool(on))
        if on:
            self.tuning_scroll.updateGeometry()     # what it asks for now, not when it was last open
            added = self._make_room(self.tuning_scroll.sizeHint().height() + self.root.spacing())
            self._tuning_room = (self.height(), added) if added > 0 else None
        else:
            self._fit()
            # the height the drawer took comes back with it, unless the user sized the window since.
            # Otherwise every open and close at a new text size would leave the window taller
            room, self._tuning_room = self._tuning_room, None
            if room is not None and self.height() == room[0] and not self.isMaximized() and not self.isFullScreen():
                self._self_resize(self.width(), max(self.minimumHeight(), room[0] - room[1]))

    def _refresh_tuning_info(self) -> None:
        """The bar says when a Fine Tuning setting is not AutoMashup's own, open or shut."""
        self.tuning_bar.set_info("" if self.tuning.is_default() else tr("Changed"))

    # ------------------------------------------------------------------ actions
    def _on_add_clicked(self) -> None:
        from uvr6.ui import folder_wake

        start = folder_wake.ready(str(getattr(self.settings, "lastDir", "") or ""))
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Add Songs"), start, audio_file_filter())
        if paths:
            self.settings.lastDir = os.path.dirname(paths[0])
            self._add_and_say(paths)

    # ------------------------------------------------------------------ drag and drop
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() or event.mimeData().hasFormat(ar.MIME):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if event.mimeData().hasFormat(ar.MIME):
            # a stem dragged by its name out of Finished Results: it arrives as what it is
            if self.add_stems(ar.decode(event.mimeData().data(ar.MIME).data())):
                event.acceptProposedAction()
            return
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if self._add_and_say(paths):
            event.acceptProposedAction()

    # ------------------------------------------------------------------ Qt events
    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Escape:
            self.close()
            event.accept()
            return
        if self.mixer is not None and not self.is_creating():
            if key == Qt.Key_Space and not event.isAutoRepeat():
                self.toggle_play()
                event.accept()
                return
            if key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End):
                step = BIG_STEP_SECONDS if event.modifiers() & Qt.ShiftModifier else STEP_SECONDS
                now = self._seconds_now()
                target = {Qt.Key_Left: now - step, Qt.Key_Right: now + step, Qt.Key_Home: 0.0,
                          Qt.Key_End: self.mixer.duration_seconds}[key]
                self.seek_seconds(max(0.0, min(target, self.mixer.duration_seconds)))
                event.accept()
                return
        super().keyPressEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # the audio thread stops with the window: the remix on screen is handed to it again
        if self.engine is not None and self.mixer is not None and self.engine.mixer is None:
            self.engine.load(self.mixer)
            self._on_hear(self.hearing())
            self._show_position(0)
        self._fit()
        QTimer.singleShot(0, self._settle)
        if not self.hasFocus() and self.focusWidget() is None:
            self.setFocus(Qt.OtherFocusReason)    # the window takes the keys (Space, the arrows), no control lights up

    def closeEvent(self, event) -> None:
        self._settled = False
        self._end_scrub()
        if self._job_cancel is not None:
            # a remix being made is given up: nothing was written, and Create Remix makes it again
            self._job_cancel.cancel()
            self._job_cancel = None
            job, self._job = self._job, None
            self._job_text = ""
            if job is not None and still_running(job):
                self._winding = job
                job.detach()
            self.creating_changed.emit(False)
        self.shutdown()
        if self.testAttribute(Qt.WA_DeleteOnClose):
            self.release_analysis()         # closed for good: its analysis must not die with it
        self._refresh()
        super().closeEvent(event)

    def release_analysis(self) -> None:
        """The window is going for good (the application closes): a song analysis still running
        finishes on its own, its answer dropped. The worker is this window's child, and Qt aborts the
        process when a running thread is destroyed with its parent ("QThread: Destroyed while thread
        is still running")."""
        self._queue.clear()
        worker, self._worker = self._worker, None
        if worker is not None and still_running(worker):
            worker.detach()

    def shutdown(self) -> None:
        """Stop playing and stop the audio thread (it starts again with the next thing heard)."""
        if self.engine is not None:
            self.engine.stop()
            self.engine.shutdown()
