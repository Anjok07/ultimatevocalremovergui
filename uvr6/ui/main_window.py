"""The UVR window.

Same screen as UVR5, built with layouts: the banner, the input and output
rows, the workflow selector (Separation | Ensemble | Audio Tools) with the
output format selector (WAV | FLAC | MP3) beside it, the options grid of
the chosen workflow, the wrench / Start Processing / stop / results row,
the console and the progress bar. All long work runs on worker threads
and reaches the widgets through signals.

The three workflows replace UVR5's five process methods on screen only:
``chosen_process_method`` still holds VR Architecture, MDX-Net, Demucs,
Ensemble Mode or Audio Tools, so presets, the pipeline and saved files are
untouched. The Separation panel maps the chosen model to its method. The
window resolves every installed model's family off the GUI thread (hash
tables and yaml configs) and hands the list to the Separation picker and
the Ensemble list, so the architecture badge is metadata, not a guess
from the file name.

The window also holds the Audio Tools runners, the Finished Results player,
the Help window, the Download Center (inside the Settings Guide), live UI
scaling and themes, and a splitter between the options and the console so
a taller window gives the console (or the ensemble model list) the room,
the Advanced Controls drawer, the wave banner with its
theme switch, live language switching and the output path menu.
The window's geometry: the options pane takes its
content's height and the console the rest, a drawer borrows from the
console and scrolls inside its bound past that (the window never grows),
the window opens at one preferred size unless the user sized it, a screen
change is applied once the drag has settled, and the owned windows stay
above the main window while they follow it.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QFileSystemWatcher, QRectF, QSize, Qt, QTimer, QUrl, Slot
from PySide6.QtGui import QCloseEvent, QColor, QFont, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QInputDialog, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QSplitter, QSplitterHandle, QStackedWidget, QVBoxLayout, QWidget,
)

from uvr6.ui.widgets.glide_progress import GlideProgressBar
from uvr6 import constants as c
from uvr6.inference import run_clock
from uvr6.inference.context import EnsembleSelection, JobContext
from uvr6.inference.outputs import ResultBundle
from uvr6.inference.job import INPUT_EXT, SeparationJob, expand_input_paths, long_path_warning, storage_check, validate_job
from uvr6.platform import open_path
from uvr6.settings import DEFAULT_DATA, SavedEnsemble, apply_preset
from uvr6.settings.presets import PresetError
from uvr6.models.families import FamilyResolver
from uvr6.tools import DUAL_TOOLS, TRACK_TOOLS
from uvr6.ui import accessibility, folder_wake, i18n, icons, pixel_snap, popup_motion, theme
from uvr6.ui import strings as S
from uvr6.ui.context import UIContext
from uvr6.ui.dialogs.error_text import error_log_text, error_title, friendly_error
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.panels.audio_tools import AudioToolsPanel
from uvr6.ui.panels.base import BoundedBox
from uvr6.ui.panels.ensemble import EnsemblePanel
from uvr6.ui.panels.separation import ARCH_OF_METHOD, SEPARATION_METHODS, ModelEntry, SeparationPanel
from uvr6.ui.widgets.banner import BannerWidget
from uvr6.ui.widgets.common import ConsoleWidget, IconButton, OptionCombo, PathRow
from uvr6.ui.widgets.play_button import PlayButton
from uvr6.ui.widgets.run_options import RunOptionsButton
from uvr6.ui.widgets.segmented import SegmentedControl
from uvr6.ui.widgets.time_left import ConsoleCorner
from uvr6.ui.windows import available_geometry, frame_extra, order_tabs, room_for, screen_override
from uvr6.ui.dialogs.output_conflict import ConflictPrompt, QuestionPrompt
from uvr6.ui.workers import AudioToolWorker, FunctionWorker, QtReporter, SeparationWorker, still_running
from uvr6.version import VERSION

log = logging.getLogger(__name__)

AUDIO_PATTERNS = " ".join(f"*{e}" for e in INPUT_EXT)
AUDIO_FILTER = "Audio files (" + AUDIO_PATTERNS + ");;All files (*)"
MODEL_FILTER = "Model files (*.pth *.onnx *.ckpt *.th *.gz *.yaml *.bin);;All files (*)"


def audio_filter() -> str:
    """The audio file filter of a file dialog, in the language of the window (AUDIO_FILTER in English)."""
    return tr("Audio files ({patterns});;All files (*)").format(patterns=AUDIO_PATTERNS)


# The window preferences of the Settings Guide's General page that Reset All Settings to Default
# puts back with every other setting (UVR5 reset its whole General page)
RESET_WINDOW_KEYS = ("ui_theme", "ui_font", "ui_scale", "ui_language", "gpu_safe_mode", "is_show_advanced_main", "is_animate_banner",
                     "is_keep_windows_centered", "is_open_results_player", "is_audible_scrub", "is_show_timings", "is_confirm_stop", "is_offer_crash_report", "is_reduce_motion",
                     "is_screen_reader_announcements", "is_high_contrast_outlines", "stop_icon", "is_splash_progress")


def restart_command(argv: list[str] | None = None, executable: str | None = None, frozen: bool | None = None) -> list[str]:
    """The command Restart Application starts: the same program with the same options, and without
    the input files of the launch (the saved settings hold the current list, which a launch argument
    would replace). In the installed build the program is UVR.exe itself, and sys.argv[0] is that
    same file, so it is never passed again as an input."""
    argv = list(sys.argv if argv is None else argv)
    executable = executable or sys.executable
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    options: list[str] = []
    try:
        from uvr6.app import parse_args

        args = parse_args(argv[1:])
        for flag, value in (("--models-dir", args.models_dir), ("--user-data-dir", args.user_data_dir)):
            if value:
                options += [flag, value]
        options += [flag for flag, on in (("--debug", args.debug), ("--offline", args.offline)) if on]
    except (SystemExit, Exception):  # noqa: BLE001 (arguments this build does not know: started without them)
        options = []
    if frozen:
        return [executable] + options
    script = os.path.abspath(argv[0]) if argv and argv[0] else ""
    if not script or (os.path.basename(script) == "__main__.py"
                      and os.path.basename(os.path.dirname(script)).lower() == "uvr6"):
        return [executable, "-m", "uvr6"] + options       # started with python -m uvr6
    return [executable, script] + options

ARCH_FOLDERS = {
    c.VR_ARCH_TYPE: "vr_models_dir",
    c.MDX_ARCH_TYPE: "mdx_models_dir",
    c.DEMUCS_ARCH_TYPE: "demucs_models_dir",
    c.APOLLO_TYPE: "apollo_models_dir",
    c.MEDLEYVOX_TYPE: "medleyvox_models_dir",
    c.HISTORICAL_DENOISER_TYPE: "historical_denoiser_models_dir",
    c.UNIVERSR_TYPE: "universr_models_dir",
    c.AUDIOSR_TYPE: "audiosr_models_dir",
    c.MIDI_TYPE: "midi_models_dir",
}


def _playable(files) -> list:
    """The written files the results player can play. A MIDI file (the Audio to MIDI tool) is a
    score, not audio: the player gets the listening copy the tool made of it
    (uvr6.audio.midi_preview), and nothing when there is none."""
    from uvr6.audio import midi_preview

    return midi_preview.playable(files)


# A saved settings or ensemble name equal to one of the menu's own rows would run that command
# when picked instead of loading the preset, so such a name is refused
MENU_ROW_NAME_TEXT = tr_noop("That name is already a command in this menu. Please choose another name.")


def _is_menu_row(name: str, rows: tuple) -> bool:
    folded = name.strip().casefold()
    return any(folded in (str(row).casefold(), tr(row).casefold()) for row in rows)


def _is_device_name(name: str) -> bool:
    """Whether Windows keeps ``name`` for one of its devices (NUL, CON, PRN, AUX, COM1 to COM9, LPT1
    to LPT9, in any case): no file can carry such a name, so a saved setting or ensemble named so
    cannot be written. Only Windows has the rule."""
    if os.name != "nt":
        return False
    folded = name.strip().upper()
    return folded in ("CON", "PRN", "AUX", "NUL") or (len(folded) == 4 and folded[:3] in ("COM", "LPT") and folded[3] in "123456789")


def _model_list_key(arch: str, model) -> str:
    """A model file's identity in the last list cache: its folder arch, path, size and change time, so
    a replaced or edited file never borrows the family of the one it replaced."""
    try:
        st = os.stat(model.path)
        return f"{arch}|{model.path}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return ""


def _read_model_list_cache(path: Path) -> dict:
    """key -> (family, use cases) from the last start's resolved list, {} when it is missing or bad."""
    from uvr6.models.families import ModelFamily

    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        out = {}
        for row in rows if isinstance(rows, list) else ():
            key, fam, uses = row["key"], row["family"], row["uses"]
            if key and isinstance(fam, list) and len(fam) == 4 and all(isinstance(x, str) for x in fam):
                out[str(key)] = (ModelFamily(*fam), tuple(str(u) for u in uses))
        return out
    except Exception:  # noqa: BLE001 (a missing or damaged cache only means the quick families show first)
        return {}


def _write_model_list_cache(path: Path, pairs) -> None:
    """Keep the resolved list for the next start (written beside, then swapped in whole)."""
    rows = [{"key": key, "family": [e.family.name, e.family.arch, e.family.group, e.family.detail],
             "uses": list(e.use_cases)} for key, e in pairs if key]
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rows, f)
        os.replace(tmp, path)
    except OSError:
        log.info("the model list cache could not be saved", exc_info=True)


# The three workflows of the selector and the process methods behind them (shown through tr(w)).
WORKFLOW_SEPARATION = tr_noop("Separation")
WORKFLOW_ENSEMBLE = tr_noop("Ensemble")
WORKFLOW_TOOLS = tr_noop("Audio Tools")
WORKFLOWS = (WORKFLOW_SEPARATION, WORKFLOW_ENSEMBLE, WORKFLOW_TOOLS)
WORKFLOW_OF_METHOD = {**{m: WORKFLOW_SEPARATION for m in SEPARATION_METHODS},
                      c.ENSEMBLE_MODE: WORKFLOW_ENSEMBLE, c.AUDIO_TOOLS: WORKFLOW_TOOLS}
FORMATS = (c.WAV, c.FLAC, c.MP3)
THEME_OLD_LOOK_BUDGET_MS = 400   # the most a window's picture before a theme change may take for it to fade
THEME_NEW_LOOK_BUDGET_MS = 1500  # the most a window's first picture in a new theme may take for it to fade (_theme_fade)


def _layout_key() -> tuple:
    """What moves the text when it changes: the font, its size and spacing, the Text Size."""
    t = theme.current()
    return (t.main_font, t.label_font, t.base_pt, t.size_factor, t.letter_spacing, theme.current_scale())
# The look of the windows (theme, font, Text Size, outlines) and the language wait while a job runs.
# A restyle redoes every control while the job's thread runs
# beside it; the Settings Guide's controls for them are off during a run (GeneralPage.set_look_locked), and a
# change that comes another way (the banner's sun and moon, a reset) is kept and applied when the run ends
LOOK_KEYS = ("ui_scale", "ui_theme", "ui_font", "ui_language", "is_high_contrast_outlines")
WORKFLOW_DEFER_MS = 18    # a mode click switches one refresh later, after its button has shown the click (_on_workflow)
SETTINGS_LISTS_AFTER_MS = 450     # the installer and the model lists are asked for this long after the guide's first open (open_settings)
RESTYLE_WORDS = tr_noop("Just a moment...")  # what the card over the windows says while UVR restyles (apply_theme)
# The card is the same on a Mac as on Windows since 17 December 2026: it comes in at once, for every restyle
# (apply_theme). state_fade puts it on a Mac's screen itself, which draws nothing new while the change runs


MIN_BODY_WIDTH = 780      # the body never gets narrower than this (at scale 1.0)
DEFAULT_WIDTH = 920       # the first window size, wide enough for common model names
WORKFLOW_SEGMENT = 150    # minimum width of a workflow segment (at scale 1.0)
FORMAT_TEXT_MARGIN = 4    # the text margins Qt keeps inside a combo box's edit field (OptionCombo.is_elided)
FORMAT_SAFETY = 4         # room for a platform drawing the name a little wider (at scale 1.0)


def format_box_width(combo) -> int:
    """The output format dropdown as wide as its widest name and its arrow, with a
    few pixels between the format name and the dropdown arrow and the height unchanged. Measured with the box's own font, so it fits every format at
    every text size on every system: what the style takes around its edit field (the borders, the
    left padding and the arrow area, the box has no right padding, theme ``tight``), plus the widest
    name with Qt's text margins. That leaves about 8 px between the name and the arrow at the normal
    text size, and no name is cut."""
    import math

    from PySide6.QtGui import QFontMetricsF
    from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

    combo.ensurePolished()
    # the font the box draws with, in fractions of a pixel (a Mac font is wider than the Windows one,
    # and a format name must never be cut)
    metrics = QFontMetricsF(combo.font())
    widest = math.ceil(max(metrics.horizontalAdvance(combo.itemText(i)) for i in range(combo.count())))
    option = QStyleOptionComboBox()
    combo.initStyleOption(option)
    field = combo.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, combo)
    return combo.width() - field.width() + widest + FORMAT_TEXT_MARGIN + theme.pixel(FORMAT_SAFETY)


class FormatCombo(OptionCombo):
    """The output format dropdown. It measures itself again whenever its font or style changes (the
    stylesheet's font reaches a box after the theme's own signal, and on a Mac the font that arrives
    is wider), so a format name is never cut: always the whole WAV, FLAC or MP3."""

    def fit(self) -> None:
        width = format_box_width(self)
        if width != self.width() or self.minimumWidth() != width:
            self.setFixedWidth(width)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().changeEvent(event)
        from PySide6.QtCore import QEvent

        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self.fit()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().showEvent(event)
        self.fit()

# The default window, decided in one place (``MainWindow.preferred_size``): the
# banner at its budget for the screen, the rows, the options pane with room for the tallest
# workflow surface, the processing row and a console of a few rows, never more than the screen
# has room for. The same at every launch on the same screen, whatever workflow or drawer the last
# session left, unless the user sized the window (then their size is kept). Heights at scale 1.0.
DEFAULT_PANE_HEIGHT = 300  # room for the tallest surface with its drawer shut (Key & Tempo Match, about
                           # 296 px), so no workflow or tool scrolls its pane at the
                           # default size
DEFAULT_CONSOLE_ROWS = 7   # the console's rows under that tallest surface (a smaller surface leaves it more).
                           # Seven rows and a pane of 300 give a window of 920 by 807 px at 1920 x 1080.
                           # Dragging the window taller gives the console the room. With the console
                           # giving down to its floor, every three control drawer, Key & Tempo Match's
                           # included, fits under its surface at the default size without a scroll

# The screen budget. The window is measured against the available area of its
# screen (uvr6.ui.windows.available_geometry) and never asks for more: on a short screen the
# banner and the console give up height first (never the text size), and the Advanced Controls
# drawer is bounded to the room that is left. The window never grows for a
# drawer or a workflow either: they borrow from the console (down to its minimum rows) and scroll
# inside their bound past that. Heights at scale 1.0, compared against the available height
# divided by the scale.
TALL_SCREEN = 900         # the full banner and the full console minimum from here up
SHORT_SCREEN = 760        # below this the banner is at its short height and the console at its least
HOLD_SCREEN = 680         # down to here they hold (a 1366 x 768 or 1280 x 720 screen) ...
TINY_SCREEN = 560         # ... and by here (a 150% scaled screen: 911 x 472) the last resort is reached: the
                          # banner at its floor, a smaller console and a lower pane floor, the text never smaller
# the console's floors, in whole rows of its own text (a pixel budget would cut a line at the
# bottom), resolved through ConsoleWidget.rows_height
CONSOLE_ROWS_FULL = 5     # the least the console shows on a tall screen: two rows under the default's
                          # seven (DEFAULT_CONSOLE_ROWS). The three control drawers of Align Inputs and
                          # Key & Tempo Match need 26 px more than the default pane holds, so the console
                          # gives two rows (32 px) while such a drawer is open and has its seven back
                          # when it shuts.
CONSOLE_ROWS_SHORT = 3    # on a short screen
# a window the user made short gives the console's rows the same way: five rows from
# SHORT_WINDOW_FULL up, three from SHORT_WINDOW down, in units of the UI scale. The default window (807)
# is above both, so it keeps its five
SHORT_WINDOW_FULL = 780
SHORT_WINDOW = 730
# under SHORT_WINDOW the banner gives next, down to its short screen height at LOW_WINDOW, so the drawer
# keeps its own bound there too. Only a window shorter still scrolls the whole pane (the last resort)
LOW_WINDOW = 680
TINY_WINDOW = 630         # ... and on down to its tiny screen floor (BannerWidget.TINY_HEIGHT) here
CONSOLE_ROWS_TINY = 2     # on a tiny screen
MIN_PANE_HEIGHT = 160     # the options pane never shows less than this (at scale 1.0) before it scrolls
MIN_PANE_HEIGHT_TINY = 96
# the most the window grows by itself so a page's own controls fit, at scale 1.0 (a page that
# needs more scrolls). Counted from the last size the user or a Text Size change gave the window,
# never past the screen
PAGE_GROW_MAX = 80


class BodyWidget(QWidget):
    """The window's body under the banner. On a theme whose dark masthead melts into a light page,
    the top of the body carries the rest of that dissolve (``BannerWidget.tail_gradient``) down to
    the foot of the workflow selector, so the transition is long and soft and never a line."""

    def __init__(self, banner, parent=None):
        super().__init__(parent)
        self.banner = banner
        self.tail_anchor: QWidget | None = None     # the dissolve ends at this widget's foot

    def tail_height(self) -> int:
        anchor = self.tail_anchor
        if anchor is None or anchor.isHidden() or anchor.height() <= 0:
            return self.layout().contentsMargins().top() if self.layout() is not None else 0
        return max(0, anchor.mapTo(self, anchor.rect().bottomLeft()).y() + 1)

    def sync_tail(self) -> None:
        self.banner.set_fade_tail(self.tail_height())
        self.update(0, 0, self.width(), max(1, self.banner.fade_tail()))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.sync_tail()
        QTimer.singleShot(0, self.sync_tail)     # the selector is placed by the layout after this

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        QTimer.singleShot(0, self.sync_tail)

    def paintEvent(self, event) -> None:  # noqa: N802
        gradient = self.banner.tail_gradient(0.0)
        if gradient is None:
            return
        p = QPainter(self)
        p.setPen(Qt.NoPen)
        p.setBrush(gradient)
        p.drawRect(0, 0, self.width(), self.banner.fade_tail())
        p.end()


class ConsoleHandle(QSplitterHandle):
    """The handle between the options and the console: the page's colour with a short grip at its
    centre (the border colour at rest, the accent under the pointer and while dragging), so the
    console keeps its one pixel frame and the edge still reads as something to drag."""

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.setCursor(Qt.SplitVCursor)
        self.setAttribute(Qt.WA_Hover, True)
        self._pressed = False
        self.hints = None               # the window's HoverHint once it gave the grip its help topic
        # the grip lights and dims with a small fade, the hover's timings, like the other controls
        self._lit = 0.0
        self._lit_fade = None

    def _light(self, to: float) -> None:
        from PySide6.QtCore import QEasingCurve, QVariantAnimation

        from uvr6.ui import state_fade

        if self._lit_fade is None:
            self._lit_fade = QVariantAnimation(self)
            self._lit_fade.setEasingCurve(QEasingCurve.InOutSine)
            self._lit_fade.valueChanged.connect(self._on_lit)
        self._lit_fade.stop()
        if not state_fade.active() or abs(to - self._lit) < 0.01:
            self._on_lit(to)
            return
        ms = state_fade.HOVER_IN_MS if to > self._lit else state_fade.HOVER_OUT_MS
        self._lit_fade.setStartValue(float(self._lit))
        self._lit_fade.setEndValue(float(to))
        self._lit_fade.setDuration(max(1, int(ms * abs(to - self._lit))))
        self._lit_fade.start()

    def _on_lit(self, value) -> None:
        self._lit = float(value)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        if not self._pressed:
            self._light(0.0)
        super().leaveEvent(event)

    def active(self) -> bool:
        """False while a drag could change nothing (the options pane has no height to give): the
        grip is then not drawn and the pointer stays an arrow, so nothing looks draggable that is not."""
        can = getattr(self.splitter(), "can_drag", None)
        try:
            return True if can is None else bool(can())
        except Exception:
            return True

    def enterEvent(self, event) -> None:  # noqa: N802
        active = self.active()
        self.setCursor(Qt.SplitVCursor if active else Qt.ArrowCursor)
        if self.hints is not None and active:
            # the registry's hint (console_grip): it follows the Help Hints switch and F1 opens its guide
            self.hints.refresh_detail(self)
        else:
            self.setToolTip(self._drag_text() if active and self.hints is None else "")
        if active:
            self._light(1.0)
        super().enterEvent(event)

    @staticmethod
    def _drag_text() -> str:
        return tr("Drag up to give the console more room. To make the console smaller, make the window shorter.")

    def drag_line(self) -> str:
        """The grip's own line under its Help Hint, while a drag can do something and the hints are on."""
        return self._drag_text() if (self.hints is not None and self.hints.enabled and self.active()) else ""

    def mousePressEvent(self, event) -> None:  # noqa: N802
        # the drag is the window's own (the options pane's minimum is its bounded height, so the
        # splitter alone could never shrink it): the console takes what the pointer travelled
        if event.button() != Qt.LeftButton or not self.active():
            return super().mousePressEvent(event)
        self._pressed = True
        self._press_y = event.globalPosition().y()
        self._press_extra = self.splitter().drag_extra()
        self._held_told = False
        self.update()
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self._pressed:
            return super().mouseMoveEvent(event)
        travelled = self._press_y - event.globalPosition().y()
        if not getattr(self, "_held_told", False) and int(round(travelled)):
            self._held_told = True          # the hand moved: from here the drawer follows it to the pixel
            self.splitter().drag_held(True)
        self.splitter().drag_to(int(round(self._press_extra + travelled)))
        event.accept()

    def end_hold(self) -> None:
        """The drag is over without its release (a box came up, another window took the screen, the grip
        was hidden): the drawers land on their rows as on a release."""
        pressed, self._pressed = self._pressed, False
        if getattr(self, "_held_told", False):
            self._held_told = False
            self.splitter().drag_held(False)
        if pressed:
            self._light(1.0 if self.underMouse() else 0.0)     # the grip's colour, as on a release
            self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self.end_hold()
        super().hideEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if not self._pressed:
            return super().mouseReleaseEvent(event)
        self._pressed = False
        if getattr(self, "_held_told", False):
            self._held_told = False
            self.splitter().drag_held(False)
        self._light(1.0 if self.underMouse() else 0.0)
        self.update()
        event.accept()

    def paintEvent(self, event) -> None:  # noqa: N802
        t = theme.current()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(t.bg))
        if not (self._pressed or self.active()):
            p.end()
            return                      # nothing to drag right now: no grip
        level = 1.0 if self._pressed else self._lit
        width, thick = theme.pixel(36), max(2, theme.pixel(3))
        x = (self.width() - width) // 2
        y = (self.height() - thick) // 2
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme._mix(t.accent, t.border, level)) if 0.0 < level < 1.0
                   else QColor(t.accent if level >= 1.0 else t.border))
        # on whole device pixels at any display scale (pixel_snap): a three pixel grip is 3.75 device
        # pixels at 125 % and reads as a soft smear when it starts part way into one
        grip = pixel_snap.snap_rect(p, QRectF(x, y, width, thick))
        p.drawRoundedRect(grip, grip.height() / 2.0, grip.height() / 2.0)
        p.end()


class ConsoleSplitter(QSplitter):
    """The splitter between the options and the console. Its handle drags through ``on_drag``
    (the window decides the sizes) instead of the splitter's own move."""

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.on_drag = None            # callable(extra pixels for the console)
        self.can_drag = None           # callable() -> bool: the drag can change something right now
        self.current_extra = None      # callable() -> the console's extra pixels now
        self.on_held = None            # callable(bool): the grip was pressed, or let go

    def createHandle(self):  # noqa: N802
        return ConsoleHandle(self.orientation(), self)

    def drag_extra(self) -> int:
        return int(self.current_extra()) if self.current_extra is not None else 0

    def drag_to(self, extra: int) -> None:
        if self.on_drag is not None:
            self.on_drag(extra)

    def drag_held(self, held: bool) -> None:
        if self.on_held is not None:
            self.on_held(bool(held))


class ModeStack(QStackedWidget):
    """A stacked widget whose size hint (and height for width) is the current page's, not the
    tallest page's."""

    def sizeHint(self):
        w = self.currentWidget()
        return w.sizeHint() if w is not None else super().sizeHint()

    def minimumSizeHint(self):
        w = self.currentWidget()
        return w.minimumSizeHint() if w is not None else super().minimumSizeHint()

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        w = self.currentWidget()
        return w.hasHeightForWidth() if w is not None else False

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        w = self.currentWidget()
        return w.heightForWidth(width) if w is not None else super().heightForWidth(width)


PROBE_DELAY_MS = 120      # after the first paint, before the device probe (and torch) starts
SCREEN_SETTLE_MS = 150    # a screen change counts once it has been quiet this long (a drag between monitors
                          # crosses the edge a few times, and the native drag is never fought mid motion)


SONG_LENGTH_FILES_MAX = 2000    # a batch longer than this: the rest go by the average, as before
SONG_LENGTH_SECONDS_MAX = 10.0  # the whole reading stops after this long (a slow drive): the rest go by the average
SONG_LENGTH_HEADERS = {".wav", ".wave", ".flac", ".aif", ".aiff", ".aifc", ".w64", ".rf64", ".caf"}


def song_lengths(paths, ranges=None, sample=None, stop=None) -> list:
    """How long each song runs, in seconds, for the time left: the length a file's header gives (only formats whose
    header says it; an MP3 or M4A would have to be scanned), cut to its In and Out range or to Sample Mode's length,
    as the run cuts it. None where it is not known. Never raises; stops when ``stop`` is set or it has taken too long."""
    found, began = [], time.monotonic()
    for number, path in enumerate(paths):
        seconds = None
        try:
            if (number < SONG_LENGTH_FILES_MAX and not (stop is not None and stop.is_set())
                    and time.monotonic() - began < SONG_LENGTH_SECONDS_MAX):
                cut = (ranges or {}).get(path)
                if cut:
                    seconds = max(0.0, float(cut[1]) - float(cut[0])) or None
                elif os.path.splitext(str(path))[1].lower() in SONG_LENGTH_HEADERS:
                    import soundfile as sf

                    info = sf.info(str(path))
                    if info.samplerate > 0 and info.frames > 0:
                        seconds = float(info.frames) / float(info.samplerate)
                        if sample:
                            seconds = min(seconds, float(sample))
        except Exception:  # noqa: BLE001 (gone, damaged, locked: that song goes by the average)
            seconds = None
        found.append(seconds)
    return found


class MainWindow(QMainWindow):
    def __init__(self, ctx: UIContext):
        super().__init__()
        self.ctx = ctx
        self.settings = ctx.settings
        self.input_paths: list[str] = list(ctx.settings.input_paths or [])
        self.input_ranges: dict[str, tuple[float, float]] = self._load_ranges(ctx.settings.input_ranges)
        self.input_manager = None
        # Select Audio's files have their own ranges and their own Inputs window
        self.tool_ranges: dict[str, tuple[float, float]] = self._load_ranges(ctx.settings.get("audio_tool_ranges", {}))
        self.tool_input_manager = None
        self.uvr5_import_window = None
        from uvr6.ui.windows import OwnedWindowManager

        # UVR's own windows follow this one (Settings > Interface decides)
        self.windows = OwnedWindowManager(self, enabled=bool(self.settings.get("is_keep_windows_centered", True)),
                                          install_later=True)       # installed once the window is built
        self.worker: SeparationWorker | AudioToolWorker | None = None
        self.reporter: QtReporter | None = None
        self.last_error_text = ""
        self.last_result = None
        self.last_stems_bundle = None    # what the last run that made stems wrote (AutoMashup's Add from Results)
        self.stem_asker = None           # a stand in for the Choose Stems dialog: asker(picker) -> stems
        self._error_box = None      # the error dialog while it is up
        self._background: list[FunctionWorker] = []
        self.settings_dialog = None
        self._settings_opened = False     # the guide's first open starts the lists and the installer
        self.install_dialog = None
        self.help_window = None
        self.results_window = None
        self.automashup_window = None
        self._bulletin = ""
        self._update_notice = None      # the newer UVR the update notice offers, once it was read
        self._update_announced = False  # the console said so (once a session)
        self._update_asking = False     # Check for Updates is waiting for its answer
        self._background_update = None  # (worker, notice) of Update UVR Automatically's download
        self._auto_pending = False      # the update waiting for the close came from that download
        self._auto_update_on = self._auto_update_active()
        self._device_info = None
        self.ctx.is_processing = lambda: self.is_busy()     # a remix being made counts (an alias, the look lock)
        self.ctx.adding_models = self.adding_models          # Delete Models waits for a download or an install

        i18n.bind_text(self, "Ultimate Vocal Remover", "setWindowTitle")
        # the icon follows the theme where the system shows it large (the taskbar), never in the
        # title bar (icons.window_icon), and is set again on every theme change
        self._apply_window_icon()
        theme.notifier.changed.connect(self._apply_window_icon)
        self.families = FamilyResolver(ctx.registry, ctx.metadata)
        # the one stem cache (AutoMashup's Remix Drums, Stem-aware Rubber Band, the stem analysis):
        # where it lives and which models it may separate with
        from uvr6.audio import stem_cache

        import weakref

        me = weakref.ref(self)          # never keeps a closed window alive
        stem_cache.configure(ctx.paths, ctx.registry, ctx.metadata, settings=lambda: MainWindow._separation_settings(me()),
                             model_cache=ctx.model_cache())
        self._family_names: dict[tuple[str, str], str] = {}

        self._autosave = QTimer(self)
        self._autosave.setSingleShot(True)
        self._autosave.setInterval(800)
        self._autosave.timeout.connect(self.ctx.save_settings)
        # one timer for the progress bar reset: a new job restarts it, so an older pending reset
        # can never clear the bar of a job that finished later
        self._progress_reset = QTimer(self)
        self._progress_reset.setSingleShot(True)
        self._progress_reset.setInterval(2500)
        self._progress_reset.timeout.connect(self._reset_progress_if_idle)
        # the time left of a run: asked for once a second, only while one is on (_tick_time_left)
        self._run_left = None           # uvr6.inference.time_left.TimeLeft of the run
        self._run_lengths_stop = threading.Event()  # set: the reading of the run's song lengths stops
        self._run_began = 0.0
        self._run_asked = False         # a question was on the screen at the last look
        self._time_left_timer = QTimer(self)
        self._time_left_timer.setInterval(1000)
        self._time_left_timer.timeout.connect(self._tick_time_left)

        self._self_resizing = False            # a resize the window makes itself is in progress (never the user's)
        self._page_grown = 0                   # what the window grew by itself for pages (PAGE_GROW_MAX)
        self._user_resized = False             # the user (or the window manager) sized the window: theirs to keep
        self._sized_to: QSize | None = None    # the size this window gave itself before its first show
        self._shown_once = False
        self._budget_key: tuple | None = None
        self._banner_budget: int | None = None       # the banner's height for this screen, before it gives any
        self._limiting = False
        self._emergency = False                # the whole content scrolls: the fixed rows alone pass the screen
        self._size_before_growth: QSize | None = None    # the user's size before a larger Text Size grew the window
        self._planned_height: int | None = None          # a height the floors are measured for before the window has it
        # a screen change (another monitor, another scaling) is applied once it has settled: the
        # timer restarts on every signal, so a drag across an edge is never fought mid motion
        self._screen_timer = QTimer(self)
        self._screen_timer.setSingleShot(True)
        self._screen_timer.setInterval(SCREEN_SETTLE_MS)
        self._screen_timer.timeout.connect(self._settle_screen_change)
        self._screen_settles = 0               # how many screen changes were applied
        self._build()
        self.windows.install()        # the filter sees events from here on, not the construction's
        # menus fade in and stay inside the window, unless motion is to be reduced
        popup_motion.install(lambda: bool(getattr(self.settings, "is_reduce_motion", False)))
        from uvr6.ui import win_frame
        win_frame.install()      # Windows title bars in the theme's colours
        from uvr6.ui import round_popups
        round_popups.install()   # menus and help hints with round corners
        from uvr6.ui import row_repaint
        row_repaint.install()    # no line left between the rows of a list when its light moves on
        from uvr6.ui import state_fade

        # no fade takes a picture while a run is on (a fade must never make the
        # application stutter): the change shows at once instead
        state_fade.set_busy_check(lambda: self.is_processing())
        # Enter presses the focused button everywhere in UVR, and the control that opened a secondary
        # window gets the keyboard back when it closes
        accessibility.install_enter_activation(QApplication.instance())
        accessibility.set_announcements_enabled(bool(self.settings.get("is_screen_reader_announcements", True)))
        self.focus_return = accessibility.FocusReturn(self)
        self._wire_settings()
        self._watch_model_dirs()
        self.rescale()
        self._load_ui_state()
        self.console.set_header(f"Ultimate Vocal Remover {VERSION} [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
        self._devices_probed = False      # the probe imports torch: it starts once the window has painted
        self._resolve_families()
        QTimer.singleShot(0, self._initial_model_info)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        central = QWidget()
        self.content = central          # the banner and the body: the central widget, or inside the emergency scroll
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        # The window can never be smaller than its content: the layout decides the minimum
        # height (so nothing clips at any scale or mode) and the body sets the minimum width.
        root.setSizeConstraint(QVBoxLayout.SetMinimumSize)

        self.banner = BannerWidget()
        self.banner.theme_switch_requested.connect(self._switch_theme)
        self.banner.set_animated(self._banner_may_move())
        root.addWidget(self.banner)

        body = BodyWidget(self.banner)
        self.body = body
        self.body_layout = QVBoxLayout(body)
        root.addWidget(body, 1)

        # The workflow selector: the primary navigation, centered under the banner.
        nav = QWidget()
        nav.setObjectName("workflowNav")     # transparent: the masthead's dissolve shows through it
        nl = QHBoxLayout(nav)
        nl.setContentsMargins(0, 0, 0, 0)
        self.nav_layout = nl
        self.workflow = SegmentedControl([(w, tr(w)) for w in WORKFLOWS], tall=True, min_segment=WORKFLOW_SEGMENT)
        i18n.bind(self.workflow, lambda: self.workflow.set_labels({w: tr(w) for w in WORKFLOWS}))
        self.workflow.changed.connect(self._on_workflow)
        self.ctx.hints.topic(self.workflow, "workflows")
        nl.addStretch(1)
        nl.addWidget(self.workflow)
        nl.addStretch(1)
        self.body_layout.addWidget(nav)
        body.tail_anchor = self.workflow

        # The source and the destination: two rows of the same make (button, path, folder button)
        # in one block, closer to each other than to the blocks around them.
        self.paths = QWidget()
        self.paths_layout = QVBoxLayout(self.paths)
        self.paths_layout.setContentsMargins(0, 0, 0, 0)
        self.input_row = PathRow(tr(S.SELECT_INPUT_MAIN_LABEL))
        i18n.bind_text(self.input_row.button, S.SELECT_INPUT_MAIN_LABEL)
        self.input_row.button.setContextMenuPolicy(Qt.CustomContextMenu)
        self.input_row.button.customContextMenuRequested.connect(self._input_menu)
        self.input_row.button_clicked.connect(self.select_input_files)
        self.input_row.browse_clicked.connect(self._open_input_folder)
        self.input_row.path_dropped.connect(self._inputs_dropped)
        # Songs dropped anywhere on the window are taken, as in UVR5 (root.drop_target_register).
        # The output row and the Audio Tools' track rows keep their own drops.
        self.setAcceptDrops(True)
        self.ctx.hints.topic(self.input_row.button, "select_input")
        self.ctx.hints.add(self.input_row.browse, S.INPUT_FOLDER_BUTTON_HELP)
        # F1 on a folder button or the banner's theme switch opens that control's Guide page
        self.ctx.hints.help_topic(self.input_row.browse, "select_input")
        self.ctx.hints.help_topic(self.banner, "ui_theme")
        self.paths_layout.addWidget(self.input_row)

        self.output_row = PathRow(tr(S.SELECT_OUTPUT_MAIN_LABEL))
        i18n.bind_text(self.output_row.button, S.SELECT_OUTPUT_MAIN_LABEL)
        self.output_row.button_clicked.connect(self.select_output_folder)
        self.output_row.browse_clicked.connect(self._open_output_folder)
        self.output_row.path_dropped.connect(self._output_dropped)
        for widget in (self.output_row.button, self.output_row.entry):
            widget.setContextMenuPolicy(Qt.CustomContextMenu)
            widget.customContextMenuRequested.connect(lambda pos, w=widget: self._output_menu(w.mapToGlobal(pos)))
        self.ctx.hints.topic(self.output_row.button, "select_output")
        self.ctx.hints.topic(self.output_row.entry, "output_path_menu")
        self.ctx.hints.add(self.output_row.browse, S.OUTPUT_FOLDER_BUTTON_HELP)
        self.ctx.hints.help_topic(self.output_row.browse, "select_output")
        self.paths_layout.addWidget(self.output_row)
        self.body_layout.addWidget(self.paths)

        # The output format: a small dropdown at the end of the output row, before the folder
        # button. It reads WAV, FLAC or MP3 and is bound to save_format both ways.
        self.format_combo = FormatCombo(list(FORMATS))
        self.format_combo.setProperty("role", "quiet")
        self.format_combo.setProperty("tight", "true")      # its name a few pixels from its arrow
        self.format_combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.ctx.binder.bind_combo(self.format_combo, "save_format")
        self.ctx.hints.topic(self.format_combo, "save_format")
        self.output_row.add_control(self.format_combo)
        # the box is as wide as the Text Size asks whichever way the size was set (rescale() alone
        # does not see every change of the font)
        theme.notifier.changed.connect(self._size_format_box)

        # The options area and the console share a splitter. The options pane takes its content's
        # height and the console the rest: the console is the one flexible region.
        # The handle is a control: dragging it up gives the console more rows (the options
        # pane scrolls inside its bound, one scroll bar), dragging it down gives them back, never
        # past the pane's own content (no empty space under the controls).
        self.splitter = ConsoleSplitter(Qt.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)

        upper = QWidget()
        ul = QVBoxLayout(upper)
        ul.setContentsMargins(0, 0, 0, 0)
        self.upper_layout = ul
        self.panels = ModeStack()
        # the options pane inside a bound: on a screen too short for even the
        # workflow's own controls, the pane scrolls instead of the window growing past the screen
        self.panels_view = BoundedBox(self.panels, minimum=MIN_PANE_HEIGHT)
        self.separation = SeparationPanel(self.ctx)
        self.ensemble = EnsemblePanel(self.ctx)
        self.tools = AudioToolsPanel(self.ctx)
        # a click on Select Audio's path opens its Inputs window, with Set In and Set Out, as Select
        # Input's does
        self.tools.tool_input.entry_clicked.connect(self.open_tool_input_manager)
        self.panel_by_workflow = {WORKFLOW_SEPARATION: self.separation, WORKFLOW_ENSEMBLE: self.ensemble,
                                  WORKFLOW_TOOLS: self.tools}
        # every process method maps to its panel (the three single model methods share one)
        self.panel_by_method = {method: self.panel_by_workflow[WORKFLOW_OF_METHOD[method]] for method in c.PROCESS_METHODS}
        for panel in self.panel_by_workflow.values():
            self.panels.addWidget(panel)
            panel.saved_settings_action.connect(self._saved_settings_action)
            panel.advanced_toggled.connect(self._set_advanced)
            # the options pane follows the sliding drawer and the console gives the room
            panel.drawer_resized.connect(lambda p=panel: self._follow_drawer(p))
            panel.drawer_resized.connect(self._schedule_tab_order)
            # another surface (a model, a tool, a mode) starts at its top, never half scrolled
            panel.surface_changed.connect(self.panels_view.scroll_to_top)
            panel.settings_page_requested.connect(self.open_settings)
            panel.reset_section_requested.connect(self._reset_drawer)
            panel.message.connect(self.console_note)
            if panel.model_combo is not None:
                panel.model_combo.action_triggered.connect(lambda action, p=panel: self._model_action(p, action))
                # a grayed out model of the list (MuScriptor before its file is here): how to get it. Only the
                # Audio Tools list has such rows (the Separation list is a picker of its own)
                locked = getattr(panel.model_combo, "locked_chosen", None)
                if locked is not None:
                    locked.connect(lambda name, p=panel: self._gated_model_chosen(p, name))
        ul.addWidget(self.panels_view, 1)
        # The rows over a sliding drawer hold still, so their pixels are kept. Qt paints a widget
        # whole again whenever it changes size, and every frame of the drawer resizes the pane, the
        # stack, the panel and the drawer's clip. These five hold nothing that follows their own
        # size (no frame, no centred picture): their content is laid out from the top left, which is
        # what the attribute says, and Qt then paints only the strip a larger size uncovers.
        # UVR6_STATIC_PANES=off leaves the attribute unset.
        if os.environ.get("UVR6_STATIC_PANES", "").strip().lower() != "off":
            for still in (upper, self.panels_view, self.panels, *self.panel_by_workflow.values(),
                          *(panel.drawer_view for panel in self.panel_by_workflow.values())):
                still.setAttribute(Qt.WA_StaticContents, True)
        self.ensemble.eligible_models_needed.connect(self._fill_ensemble_models)
        self.ensemble.ensemble_action.connect(self._ensemble_action)
        self.tools.batch_pairs_requested.connect(self._open_batch_pairs)
        self.tools.batch_ensemble_requested.connect(self._open_batch_ensemble)
        self.tools.attach_input_row(self.input_row, self._refresh_path_rows)   # Manual Ensemble's Stack button
        self.tools.automashup_requested.connect(self.open_automashup)

        actions = QWidget()
        al = QHBoxLayout(actions)
        self.actions_layout = al
        self.settings_button = IconButton("wrench.svg")   # UVR5's wrench
        i18n.bind_text(self.settings_button, "Settings Guide", "setAccessibleName")
        self.ctx.hints.topic(self.settings_button, "settings_guide")
        self.settings_button.clicked.connect(lambda: self.open_settings())
        self.help_button = IconButton("help.svg")
        i18n.bind_text(self.help_button, "Help Guide", "setAccessibleName")
        self.ctx.hints.topic(self.help_button, "help_guide")
        self.help_button.clicked.connect(lambda: self.open_help())
        # Run Options: GPU Conversion and Sample Mode, the run options of every workflow, in one
        # small menu button beside Start (the button names what is on, so the state is never hidden)
        self.run_options = RunOptionsButton(self.ctx)
        self.ctx.hints.topic(self.run_options, "run_options")
        self.start_button = QPushButton()
        i18n.bind(self.start_button, self._retranslate_start)
        self.start_button.setProperty("role", "primary")
        self.start_button.setCursor(Qt.PointingHandCursor)
        self.start_button.clicked.connect(lambda _checked=False: self.start_processing())
        self.stop_button = IconButton(self._stop_artwork())
        i18n.bind_text(self.stop_button, "Stop Processing", "setAccessibleName")
        self.ctx.hints.topic(self.stop_button, "stop")
        self.ctx.hints.topic(self.start_button, "start_processing")
        self.stop_button.clicked.connect(self.stop_processing)
        # Stop and Run Options share one slot: Run Options while idle, Stop
        # while a job runs, the same icon square in the same place, so nothing moves
        self.stop_button.setEnabled(False)
        self.stop_button.setVisible(False)
        self.results_button = PlayButton()
        self.ctx.hints.topic(self.results_button, "finished_results")
        i18n.bind_text(self.results_button, "Finished Results", "setAccessibleName")
        self.results_button.clicked.connect(self.open_results)
        self.results_button.setEnabled(False)
        # [Settings] [Help]  [Start Processing]  [Run Options | Stop] [Results]: two utility
        # squares either side of the dominant button, which therefore sits in the middle
        al.addWidget(self.settings_button)
        al.addWidget(self.help_button)
        al.addWidget(self.start_button, 1)
        al.addWidget(self.run_options)
        al.addWidget(self.stop_button)
        al.addWidget(self.results_button)
        ul.addWidget(actions)
        self.splitter.addWidget(upper)

        self.console = ConsoleWidget()
        i18n.bind_text(self.console, "Console", "setAccessibleName")
        self.ctx.hints.topic(self.console, "console")
        # at its bottom: the graphics card for a few seconds, and the time remaining while a run is on
        self.time_left = ConsoleCorner(self.console)
        i18n.bind(self.time_left, self.time_left.retranslate)
        # a console that shows the end of its text keeps showing it when it gets shorter (Advanced
        # Controls opening, a smaller window), so the last lines never slide out under its bottom
        # edge. A console the user scrolled up stays where they left it
        self._console_at_end = True
        console_bar = self.console.verticalScrollBar()
        console_bar.valueChanged.connect(self._note_console_place)
        console_bar.rangeChanged.connect(self._keep_console_end)
        self.splitter.addWidget(self.console)
        grip = self.splitter.handle(1)
        self.ctx.hints.topic(grip, "console_grip")
        self.ctx.hints.set_detail(grip, grip.drag_line)
        grip.hints = self.ctx.hints
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self._console_extra = 0         # the height the user gave the console by dragging its edge up
        self.splitter.on_drag = self.set_console_extra
        self.splitter.can_drag = self.console_grip_active
        self.splitter.current_extra = self.console_extra
        self.splitter.on_held = self._on_console_grip_held
        self._fitting = False
        self.body_layout.addWidget(self.splitter, 1)

        self.progress = GlideProgressBar()     # the fill glides
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        i18n.bind_text(self.progress, "Processing progress", "setAccessibleName")   # a bar without text still has a name
        self.ctx.hints.topic(self.progress, "start_processing")
        self.body_layout.addWidget(self.progress)

        # a click on the input path opens the Input Manager (the list, its order and the ranges)
        self.input_row.entry_clicked.connect(self.open_input_manager)
        self.ctx.hints.topic(self.input_row.entry, "input_manager")
        # the keyboard shortcuts of the main actions (uvr6.ui.accessibility.SHORTCUTS): F1 anywhere in
        # UVR (the Settings Guide, the Input Manager, the player too) opens the help of the focused
        # control, the rest belong to this window. Each control's Help Hint names its keys.
        self._install_shortcuts()

        self._apply_advanced(bool(self.settings.is_show_advanced_main))
        self._show_method(self.settings.chosen_process_method)
        # bound to the language, so "2 files selected" and the Use Input Folder line follow a
        # language change
        i18n.bind(self.input_row, lambda: self._refresh_path_rows(rebuild_manager=False))

    # --- the keyboard -------------------------------------------------------------------------------
    def _install_shortcuts(self) -> None:
        """One QShortcut per row of ``accessibility.SHORTCUTS``, the slot chosen by the row's action,
        and the keys written into the Help Hint of the control the row drives."""
        slots = {
            "context_help": self.context_help,
            "start": lambda: self.start_processing(),
            "stop": self.stop_processing,
            "select_input": self.select_input_files,
            "select_output": self.select_output_folder,
            "input_manager": self.open_inputs_window,
            "results": lambda: self.open_results(),
            "settings": lambda: self.open_settings(),
            "download_center": self._open_download_center,
            "workflow_separation": lambda: self._on_workflow(WORKFLOW_SEPARATION),
            "workflow_ensemble": lambda: self._on_workflow(WORKFLOW_ENSEMBLE),
            "workflow_tools": lambda: self._on_workflow(WORKFLOW_TOOLS),
            "advanced": self._toggle_advanced,
            "shortcuts": lambda: self.open_help(topic="keyboard_shortcuts"),
        }
        hinted = {
            "start": self.start_button, "stop": self.stop_button, "select_input": self.input_row.button,
            "select_output": self.output_row.button, "input_manager": self.input_row.entry, "results": self.results_button,
            "settings": self.settings_button, "context_help": self.help_button, "workflow_separation": self.workflow,
        }
        self.shortcuts: dict[str, QShortcut] = {}
        for row in accessibility.SHORTCUTS:
            shortcut = QShortcut(QKeySequence(row.keys), self, activated=slots[row.action])
            if row.action == "context_help":
                shortcut.setContext(Qt.ApplicationShortcut)
                self.help_shortcut = shortcut
            self.shortcuts[row.action] = shortcut
            widget = hinted.get(row.action)
            if widget is not None:
                self.ctx.hints.set_shortcut(widget, row.keys)

    def shortcut_keys(self, action: str) -> str:
        """The keys of an action's shortcut as this window installed them."""
        shortcut = self.shortcuts.get(action)
        return shortcut.key().toString() if shortcut is not None else ""

    def announce(self, text: str) -> bool:
        """Tell the screen reader something that happened away from the focused control."""
        return accessibility.announce(self, text)

    def rescale(self) -> None:
        """Re-apply the sizes and spacing set by hand after a theme or UI scale change."""
        t = theme.current()
        self._apply_body_minimum()
        self.body_layout.setContentsMargins(t.margin, round(t.margin * 0.75), t.margin, round(t.margin * 0.55))
        self.body_layout.setSpacing(t.panel_gap)
        self.upper_layout.setSpacing(t.panel_gap)
        # groups (navigation, paths, the workflow's controls, processing) sit a label gap further
        # apart than the rows inside them, which is all the hierarchy the spacing needs to carry
        self.nav_layout.setContentsMargins(0, 0, 0, t.label_gap)
        self.paths_layout.setSpacing(t.block_gap)
        self.upper_layout.setContentsMargins(0, t.label_gap, 0, 0)
        self._size_format_box()
        # the processing row sits a label gap under the drawer and the same gap above the splitter's
        # handle, so the handle never touches the buttons
        self.actions_layout.setContentsMargins(0, t.label_gap, 0, t.label_gap)
        self.actions_layout.setSpacing(t.button_gap)
        self.splitter.setHandleWidth(max(4, t.label_gap + 2))
        # the banner rescales itself on the theme notifier (a second call here would restart its loop render)
        QTimer.singleShot(0, self.body.sync_tail)     # once the selector has its place under the new sizes
        self.input_row.rescale()
        self.output_row.rescale()
        self.console.rescale()
        self._apply_screen_budget(force=True)
        self._fit_splitter()

    def _apply_body_minimum(self) -> None:
        """The body never gets narrower than MIN_BODY_WIDTH, nor wider than the screen's room (a
        large UI scale on a narrow screen lays out at the screen's width instead of asking for a
        width the screen has not got)."""
        self.body.setMinimumWidth(min(theme.pixel(MIN_BODY_WIDTH), room_for(self).width()))

    def sizeHint(self):  # noqa: N802
        """The default window (``preferred_size``), for Qt and for the first show alike."""
        return self.preferred_size()

    def preferred_size(self) -> QSize:
        """The default window for the screen it is on: a little wider than UVR5, and
        as tall as the banner at its budget, the rows, the options pane with room for the tallest
        workflow surface (DEFAULT_PANE_HEIGHT), the processing row and a console of
        DEFAULT_CONSOLE_ROWS lines, never more than the screen has room for. The same at every
        launch on the same screen: no workflow, tool or drawer of the last session changes it, a
        smaller surface simply leaves the console more rows. Measured under the screen budget in
        force (``_apply_screen_budget`` ran at construction and runs again at every show), on the
        rows as they are laid out now (``_load_ui_state`` lays them out at the default width first)."""
        self._refresh_layouts(self.content)     # the rows as they are now, no window minimum set from here
        # everything but the pane, measured with the console at its minimum and the banner at its
        # budget (what it gave for a drawer is put back): the window's minimum height less what the
        # pane contributes to it
        budget = self._banner_budget if self._banner_budget is not None else self.banner.preferred_height()
        given = max(0, budget - self.banner.preferred_height())
        outside = self._outside_minimum_height() + given
        console = self.console.rows_height(DEFAULT_CONSOLE_ROWS) - self.console.minimumHeight()
        height = outside + max(0, console) + theme.pixel(DEFAULT_PANE_HEIGHT)
        room = room_for(self)
        return QSize(self._preferred_width(), min(height, room.height()))

    def _preferred_width(self) -> int:
        """A little wider than UVR5, never narrower than the body nor wider than the screen's room."""
        width = max(self.minimumSizeHint().width(), theme.pixel(DEFAULT_WIDTH))
        return min(width, room_for(self).width())

    def _retranslate_start(self) -> None:
        if not self.is_processing():
            self.start_button.setText(tr(S.START_PROCESSING))

    # ------------------------------------------------------------------ settings plumbing
    def _wire_settings(self) -> None:
        from uvr6.ui.player import engine as player_engine

        player_engine.PLAYER_PREFS["audible_scrub"] = bool(self.settings.get("is_audible_scrub", False))
        self.ctx.binder.changed.connect(self._on_setting_changed)
        self._applied_look = self._look_now()       # the look the window was started in (apply_theme keeps it)
        self.ctx.signals.process_method_changed.connect(self._show_method)
        self.ctx.signals.models_changed.connect(self._on_models_changed)
        self.ctx.signals.metadata_changed.connect(lambda: self._on_models_changed(metadata_changed=True))
        self.ctx.hints.set_enabled(bool(self.settings.help_hints_var))

    def _on_setting_changed(self, key: str, value) -> None:
        if key in ("is_auto_update_app", "is_auto_update_asked"):
            self._auto_update_changed(self._auto_update_active())
        if key in ("device_set", "is_use_directml") and getattr(self, "_card_said", False):
            self._look_for_card()
        if key == "is_audible_scrub":
            from uvr6.ui.player import engine as player_engine

            player_engine.PLAYER_PREFS["audible_scrub"] = bool(value)
        if key in LOOK_KEYS and self.is_busy():
            # applied when the run ends (_apply_waiting_look), never during it. Nothing goes to the
            # console: the controls that change the look are grayed out during a run and say why
            waiting = self.__dict__.setdefault("_look_waiting", set())
            waiting.add(key)
            self._autosave.start()
            return
        if key == "help_hints_var":
            self.ctx.hints.set_enabled(bool(value))
        elif key in ("ui_scale", "ui_theme", "ui_font"):
            if key == "ui_theme" and value in (theme.UVR_CLASSIC.name, theme.UVR_CLASSIC_LIGHT.name) and self.settings.ui_font:
                # choosing UVR Classic brings its own Montserrat, still changeable, and
                # so does its light counterpart UVR Classic Light
                self.ctx.binder.set_value("ui_font", "")
            self._apply_look_if_changed()
        elif key == "is_show_advanced_main":
            self._apply_advanced(bool(value))
        elif key == "is_save_to_input_path":
            self._refresh_path_rows(rebuild_manager=False)
        elif key == "is_keep_windows_centered":
            self.windows.set_enabled(bool(value))
        elif key == "ui_language":
            self.change_language(str(value))
        elif key in ("is_animate_banner", "is_reduce_motion"):
            # a stop glides to the resting frame, unless motion is to be reduced: then it is simply there
            self.banner.set_animated(self._banner_may_move(), glide=not bool(self.settings.is_reduce_motion))
        elif key == "stop_icon":
            artwork = self._stop_artwork()
            if artwork != self.stop_button.artwork:
                from uvr6.ui import state_fade

                state_fade.change(self.stop_button, lambda: self.stop_button.set_artwork(artwork))
        elif key == "is_screen_reader_announcements":
            accessibility.set_announcements_enabled(bool(value))
        elif key == "is_high_contrast_outlines":
            theme.set_strong_outlines(bool(value))
            self._apply_look_if_changed()
        elif key == "chosen_process_method":
            self._sync_workflow()
            self._follow_tool_inputs_window()
        elif key == "chosen_audio_tool":
            self._follow_tool_inputs_window()
        elif key == "audio_tool_inputs":
            self._prune_tool_ranges()
            if self.tool_input_manager is not None and self.tool_input_manager.isVisible():
                self.tool_input_manager.refresh()
        elif key in ("performance_profile", "is_gpu_conversion", "device_set", "is_use_directml"):
            self.separation.on_profile_changed()    # the Settings Guide's page refreshes its own line
            if key in ("device_set", "is_use_directml"):
                self._detect_chosen_device()        # another card: its name and memory, not the first one's
        self._autosave.start()

    def _stop_artwork(self) -> str:
        """The Stop button's icon (Settings, General, Stop Button Icon). The square is a little larger than
        the players' stop.svg, so it has the weight of the circle and of the Play button beside it."""
        return "stop_square.svg" if str(self.settings.stop_icon) == "Square" else "stop_circle.svg"

    def _look_now(self) -> tuple:
        """What the window's look is made of: theme, text size, font and strong outlines."""
        s = self.settings
        return (str(s.ui_theme), float(s.ui_scale), str(s.ui_font or ""), bool(s.is_high_contrast_outlines))

    def _apply_look_if_changed(self) -> bool:
        """Restyle only when the look really changed, and once for a change of several parts.
        A reset or a loaded setting refreshes every key (binder.refresh_all), the look keys
        included, and a restyle of the whole application takes about a second."""
        before, now = getattr(self, "_applied_look", None), self._look_now()
        if before == now:
            return False
        theme.set_strong_outlines(bool(now[3]))     # whichever key came first (a reset refreshes them in any order)
        self.apply_theme()
        if before is None or before[1] != now[1]:
            self.windows.forget_usual_sizes()        # a window reopens at its usual size of the new scale
        return True

    def _banner_may_move(self) -> bool:
        """The banner animates when it is switched on and motion is not reduced."""
        return bool(self.settings.is_animate_banner) and not bool(self.settings.is_reduce_motion)

    def apply_theme(self) -> None:
        """Live theme and scale change: restyle the application, then let every open window
        re-measure (theme.notifier.changed reaches the panels and the secondary windows)."""
        app = QApplication.instance()
        # a hidden Settings Guide with pages built is let go first and its first page made again after, inside
        # the same card: Qt restyles every widget alive, hidden ones too
        guide_dropped = self._drop_hidden_settings_guide()
        if not guide_dropped:
            self._release_guide_pages()     # a guide that stays (it is shown) keeps two pages at most
        self._restyling = True          # a resize the new sizes force is not the user's (resizeEvent)
        # where the window stood before the new sizes: its size (a larger Text Size may grow it) and
        # whether its screen held all of it
        before = QSize(self.size()) if self.isVisible() else None
        inside = self._inside_its_screen()
        pictures = self._theme_pictures()
        layout_before = _layout_key()
        from PySide6.QtGui import QCursor

        from uvr6.ui import state_fade

        # The restyle holds the GUI thread for half a second to a second and a half (Qt restyling
        # every control), so nothing of UVR's own can move while it runs, and the window must never
        # look frozen. What shows instead: each window's old look, with a card that fades in
        # naming the change and a bar that moves on while Qt restyles (state_fade.hold, watch_change and
        # set_progress), and the busy pointer, which Windows animates by itself.
        widgets = len(QApplication.allWidgets())
        badge = self._restyle_badge() if pictures else None
        label = getattr(self, "_restyle_label", None)
        self._restyle_label = None
        if badge is not None and label:
            badge["text"] = label
        if badge is not None:
            badge["expected"] = state_fade.expected_change_s(widgets)
        if pictures:
            # the banner's waves stand where the picture caught them (BannerWidget.hold_waves) and gather speed
            # again after the fade, from that spot: no jump between the picture and the live banner
            self.banner.hold_waves(0, immediate=True)
        for widget, picture, _size in pictures:
            state_fade.hold(widget, picture, badge)     # the old look stays up, whole, while windows change size
        state_fade.watch_change()                       # the card fades in and its bar moves while Qt restyles
        started = time.perf_counter()
        QApplication.setOverrideCursor(QCursor(Qt.BusyCursor))
        try:
            theme.apply_theme(app, str(self.settings.ui_theme), float(self.settings.ui_scale), str(self.settings.ui_font or ""),
                              progress=state_fade.set_progress if badge is not None else None)
            self._applied_look = self._look_now()
            self.rescale()
            self.ctx.signals.theme_changed.emit()
            self.banner.update()
            if guide_dropped:
                try:
                    self.prepare_settings_guide()      # its first page ready again, so its next open never drags
                except Exception:  # noqa: BLE001 (the guide is then built at its next open, as before the splash step)
                    log.exception("the Settings Guide could not be prepared again after the theme change")
            if pictures:
                state_fade.set_progress(0.92)
                # a fade: the window takes its new size now, and the Settings Guide its place on the main
                # window's new centre, so the new look is pictured as it will stand and nothing moves after
                # the fade (the deferred call below then finds nothing left to do)
                QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
                self._after_restyle(before, inside)
                self._restyling = True          # until the deferred call: a resize still to come is not the user's
            self._theme_fade(pictures, soft=_layout_key() != layout_before)
        finally:
            state_fade.unwatch_change()
            if badge is not None:
                state_fade.note_change_s(time.perf_counter() - started, widgets)
            for widget, _picture, _size in pictures:
                state_fade.unhold(widget)           # where no fade took the picture over: the new look now
            QApplication.restoreOverrideCursor()
            QTimer.singleShot(0, lambda: self._after_restyle(before, inside))
        # the keyboard focus stays where it was (the Theme combo, for one): a restyle never moves it

    # A theme change fades from the old look to the new one in each open window.
    # Each window's look is pictured before the restyle and after it, and the old picture
    # fades out over the new one (a solid fade: two pictures a frame, nothing repainted beneath). A window
    # whose picture cannot be had in time, or that changed size, simply shows its new look.
    THEME_FADE_MS = 170

    def _restyle_badge(self) -> dict:
        """The sign shown while a restyle runs (apply_theme), in the theme and font of before the change."""
        t = theme.current()

        def colour(name: str, fallback: str) -> str:
            return str(getattr(t, name, None) or fallback)
        font = QFont(QApplication.font())
        font.setPointSizeF(max(8.0, font.pointSizeF() * 1.05))
        # one wording for every wait that is not processing
        return {"text": tr(RESTYLE_WORDS), "font": font, "progress": 0.06,
                "bg": colour("bg_raised", "#222222"), "fg": colour("text", "#eeeeee"),
                "edge": colour("text_faint", "#777777"), "accent": colour("accent", "#d4a72c"),
                "dim": colour("bg", "#000000")}

    def _theme_windows(self) -> list:
        from uvr6.ui import state_fade

        if not (self.isVisible() and state_fade.active()):
            return []
        found = [self.centralWidget()]
        try:
            for widget in QApplication.topLevelWidgets():
                if widget is not self and widget.isVisible() and widget.windowType() in (Qt.Window, Qt.Dialog) \
                        and widget.width() > 0 and widget.height() > 0:
                    found.append(widget)
        except RuntimeError:
            pass
        return [w for w in found if w is not None and w.isVisible()]

    def _theme_pictures(self) -> list:
        from uvr6.ui import state_fade

        out = []
        for widget in self._theme_windows():
            try:
                state_fade.finish(widget)
                # the theme change itself takes half a second and more: a first picture of the window that is
                # slow (the main window's first one can take over 100 ms) is still worth its fade
                picture = state_fade.snapshot(widget, budget_ms=THEME_OLD_LOOK_BUDGET_MS, quiet=True)
                if picture[0] is not None:
                    out.append((widget, picture, QSize(widget.size())))
            except RuntimeError:
                continue
        return out

    # A change of font or Text Size moves every line of text, and a plain crossfade would show both
    # layouts at once for a moment, every row doubled.
    # Such a change fades through a soft picture of the new
    # look instead: the old look gives way to the new one out of focus, which then comes sharp, and no two
    # layouts of text are ever seen over each other. A window the Text Size made larger or smaller fades the
    # same way, from its old look stretched to its new size (the Text Size scales everything about alike, so the
    # old picture lies roughly where the new one is)
    THEME_SOFT_FADE_MS = 240
    SOFT_SCALE = 12             # the soft picture: the new look made this many times smaller, then drawn back up

    def _theme_fade(self, pictures: list, soft: bool = False) -> None:
        from uvr6.ui import state_fade

        fader = getattr(state_fade, "_fader", None)
        if fader is None or not pictures:
            return
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        state_fade.set_progress(1.0)
        state_fade.unwatch_change()     # no card steps while the new look is pictured
        # the banner's waves stand still from here until the fade is over, so the new look's picture and the
        # live banner under it agree when the fade ends; then they ease back into motion (BannerWidget)
        self.banner.hold_waves((self.THEME_SOFT_FADE_MS if soft else self.THEME_FADE_MS) + 40, immediate=True)
        for widget, picture, size in pictures:
            try:
                if not widget.isVisible():
                    continue
                resized = widget.size() != size
                if resized and not soft:
                    continue
                # the new look's first picture is the window's first paint in the new theme, slow whichever way
                # (100 to 250 ms with the Settings Guide's pages built, longer with a font's first use):
                # a budget of its own, so every window fades. The time is spent either way (a window not pictured
                # paints the same new look itself), the budget only decides whether it fades
                state_fade.finish(widget)
                shown = state_fade.held_picture(widget)     # the old look with its sign, as it is on the screen
                state_fade.unhold(widget)       # the held old look off for the new look's picture (no paint between)
                after = state_fade.snapshot(widget, budget_ms=THEME_NEW_LOOK_BUDGET_MS, quiet=True)
                if after[0] is None:
                    continue            # no picture of the new look in time: no fade (a live one would stutter)
                if shown is not None:
                    picture = (shown, None)             # the sign fades out with the old look
                elif resized:
                    picture = (picture[0], None)        # no exact spot: drawn stretched over the new size
                duration = self.THEME_SOFT_FADE_MS if soft else self.THEME_FADE_MS
                fader.begin(widget, picture, duration, after=after, grace=state_fade.PAGE_GRACE_TICKS)
                if soft:
                    state_fade.soften(widget, self.SOFT_SCALE)
            except RuntimeError:
                continue

    def _apply_window_icon(self) -> None:
        """The window icon of the current theme on the application, on this window and on every
        open window of UVR (the Settings Guide, the Help Guide, the dialogs). The icon is built once
        per theme and kept (``icons.window_icon``), so a theme change costs a handful of calls."""
        others = []
        try:
            for widget in QApplication.topLevelWidgets():
                if widget is not self and widget.windowType() in (Qt.Window, Qt.Dialog):
                    others.append(widget)
            icons.apply_window_icon(self, *others)
        except RuntimeError:        # the window is going (a theme change during a teardown)
            pass

    def _after_restyle(self, before: QSize | None = None, was_inside: bool = False) -> None:
        """Once the layouts have followed the new sizes: a window the user never sized returns to
        its preferred size for the new scale (it grows with a larger scale and would stay grown
        after a smaller one). A sized window keeps its size, grown only where the minimum asks,
        and has that size back once the text allows it again. A window that was whole on its screen
        stays whole on it: the growth of a larger Text Size goes down and to the right, and can
        pass the screen's edge and the taskbar."""
        self._restyling = False
        if self._page_grown and getattr(self, "_page_grown_scale", None) != theme.current_scale():
            # what the window grew for a page belongs to the Text Size it grew at: the user's own size
            # comes back at the new one, never their size plus a page's growth.
            # A theme or a font change at the same size keeps it, so nothing jumps
            if self._user_resized and self._size_before_growth is None and before is not None:
                self._size_before_growth = QSize(before.width(), max(1, before.height() - self._page_grown))
            self._page_grown = 0
        self._revealed_for = None              # the next fit looks at the page again
        if not self.isVisible() or self.isMaximized() or self.isFullScreen():
            return
        if self._user_resized:
            self._keep_user_size(before)
        else:
            wanted = self.preferred_size()
            if wanted != self.size():
                self._apply_drawer_limits(ceiling=wanted.height())
                self._refresh_layouts()
                self._self_resize(wanted.width(), wanted.height())
                self._fit_on_screen()
        if was_inside and not self._inside_its_screen():
            frame = self.frameGeometry()
            rect = self.windows.keep_on_screen(frame, self)
            if rect.topLeft() != frame.topLeft():
                self.move(rect.topLeft())
        # the Settings Guide (and any window UVR centred) on the main window's new centre
        self.windows.recenter_fresh()

    def _inside_its_screen(self) -> bool:
        """Whether the whole window, frame and all, stands inside the available area of its screen."""
        if not self.isVisible() or self.isMaximized() or self.isFullScreen():
            return False
        return available_geometry(self).contains(self.frameGeometry())

    def _keep_user_size(self, before: QSize | None) -> None:
        """The size the user gave the window comes back when the text allows it again. A larger Text
        Size grows a window that is too small for it, and the window would stay grown at every
        smaller size.
        The size from before the growth is remembered until the user sizes the window again."""
        if before is not None and self._size_before_growth is None and (
                self.width() > before.width() or self.height() > before.height()):
            self._size_before_growth = before
        kept = self._size_before_growth
        # a window that did not grow starts from the size it has, so the result is the same
        # whichever way the window came
        start = kept if kept is not None else QSize(self.size())
        # The window's minimum follows its own height: a taller window gives the console its rows and
        # the banner its height back, and its drawer a higher bound. Read on the window as it stands,
        # the minimum of a window coming down from Huge would be that of a tall window. The least
        # height is measured from the user's own size upward instead, whichever way the window came.
        # Nothing Qt resizes in here is the user's: a growth the minimum forces is never taken for a
        # new size of theirs.
        was_self, self._self_resizing = self._self_resizing, True
        try:
            for _ in range(3):
                height = self._least_height_from(start.height())
                if height > start.height():
                    # the text asks for a taller window than the user's: the height it is given then
                    # shows the first row of the drawer's controls. A window that keeps the user's
                    # own height keeps it as it is
                    height = self._least_height_from(start.height(), drawer_row=True)
                width = max(start.width(), self.minimumSize().width())
                if (width, height) == (self.width(), self.height()):
                    break
                self._self_resize(width, height)     # narrower rows may stand taller: measured again
        finally:
            self._planned_height = None
            self._self_resizing = was_self
        if self._apply_console_floor():
            self._apply_window_minimum()
        self._size_before_growth = None if self.size() == start else start

    def _least_height_from(self, start: int, drawer_row: bool = False) -> int:
        """The least height the window can have at ``start`` or above, with the console's floor, what
        the banner gives and the bounds all decided for that height instead of the one the window has
        now, and with room for the first row of the drawer's controls when ``drawer_row`` asks. The
        bounds are left set for the height returned, and ``_planned_height`` with them (the caller
        clears it once the window has that height)."""
        height = min(int(start), self.max_height())
        for _ in range(8):
            self._planned_height = height
            self._apply_console_floor()
            self._apply_drawer_limits(ceiling=height)
            self._refresh_layouts()
            least = self.minimumSize().height()
            if drawer_row:
                least = max(least, self._height_for_drawer_row())
            least = min(least, self.max_height())
            if least <= height:
                break
            height = least
        return height

    def _drawer_first_row(self, panel) -> int:
        """The height of the drawer down to the foot of its first row of controls: the heading over
        them when there is one, their labels and the controls themselves, measured on the drawer's
        own grid at the width it has. 0 for a drawer with no controls."""
        grid = panel.drawer_grid
        controls = panel.drawer_controls()
        rows_with = [cell.row for cell in grid.cells() if not cell.widget.isHidden()
                     and any(cell.widget is control or cell.widget.isAncestorOf(control) for control in controls)]
        if not rows_with:
            return 0
        first = min(rows_with)
        frame, inner = panel.drawer.contentsMargins(), panel.drawer_layout.contentsMargins()
        # at the width a bounded drawer leaves its frame, beside its scroll bar
        width = ((panel.drawer_view.width() or panel.width()) - panel.drawer_view.bar_room()
                 - frame.left() - frame.right() - inner.left() - inner.right())
        rows = grid._measure(max(1, width))
        if first >= len(rows):
            return 0
        foot = grid._row_tops(rows, frame.top() + inner.top())[first] + rows[first].height
        return min(foot + theme.current().label_gap, panel.drawer_natural_height())

    def _height_for_drawer_row(self) -> int:
        """The window height at which the open drawer shows its first row of controls whole, with the
        console at its floor: at Text Size Huge the least window would leave a drawer only its
        heading and labels, with every control under the scroll, which reads as an
        empty drawer. Counted with the drawer shut as well, so the height is the
        same either way and opening the drawer never finds less. Only where the window's height is
        decided after a Text Size or theme change: the window's own minimum stays what it was, and a
        user may still make the window shorter."""
        panel = self.current_panel
        if panel is None or self._emergency or not panel.has_advanced_controls():
            return 0
        row = self._drawer_first_row(panel)
        if row <= 0:
            return 0
        own = panel.minimumSizeHint().height() - self._bound_contribution(panel.drawer_view)
        return self._outside_minimum_height() + own + row

    def _switch_theme(self) -> None:
        """The banner's sun / moon switch: from a theme to its own counterpart in the other family
        (theme.THEME_PAIRS: UVR Violet to UVR Lavender, UVR Pearl to UVR Midnight, and back),
        whichever way the theme was chosen. Nothing is remembered or persisted."""
        if self.is_busy():
            return          # the switch is grayed out and says why (banner.set_theme_locked)
        self.ctx.binder.set_value("ui_theme", theme.counterpart(theme.current_name()))

    def change_language(self, language: str) -> None:
        """Runtime language switch: install the translator and retranslate every open window."""
        app = QApplication.instance()
        # as smooth as a theme change and the Settings Guide as centred: every word moves,
        # so each open window fades through focus from its old look to its new one (_theme_fade), and a window
        # UVR centred is centred on the main window again once the new words have their sizes
        from uvr6.ui import state_fade

        pictures = self._theme_pictures()
        for widget, picture, _size in pictures:
            state_fade.hold(widget, picture)
        try:
            i18n.switch_language(app, language)
            self.ctx.hints.retranslate()
            for window in (self.settings_dialog, self.help_window, self.results_window):
                if window is not None and hasattr(window, "retranslate"):
                    window.retranslate()
            self.notify(tr("Language: {0}").format(i18n.language_choices().get(i18n.current_choice(), "English")))
            QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
            self.windows.recenter_fresh()
            self._theme_fade(pictures, soft=True)
        finally:
            for widget, _picture, _size in pictures:
                state_fade.unhold(widget)
        # and once more after the sizes that settle a turn later (the Settings Guide's page minimum)
        QTimer.singleShot(0, self.windows.recenter_fresh)

    def notify(self, text: str) -> None:
        """Feedback for a routine settings change: the Settings Guide's status strip, never the console."""
        if self.settings_dialog is not None:
            self.settings_dialog.notify(text)
        else:
            log.info("%s", text)

    def _apply_advanced(self, advanced: bool) -> None:
        for panel in self.panel_by_workflow.values():
            panel.set_advanced(advanced)
        self.ctx.signals.advanced_changed.emit(advanced)
        self._fit_splitter()

    def _set_advanced(self, advanced: bool) -> None:
        self.ctx.binder.set_value("is_show_advanced_main", bool(advanced))

    def _toggle_advanced(self) -> None:
        self._set_advanced(not bool(self.settings.is_show_advanced_main))

    @property
    def advanced_button(self):
        """The Advanced Controls button of the visible panel (None when it has none)."""
        return self.current_panel.advanced_button

    # --- the workflow selector -------------------------------------------------------------
    def _on_workflow(self, workflow: str) -> None:
        # The clicked button first, the mode a turn later, so a click shows at once.
        # The switch itself (a picture of the
        # window, the new panel laid out, a picture of the new look) holds the GUI for about 40 ms on
        # slow hardware. Run inside the click, or even posted right after it, it would keep the button's
        # own press and chosen look off the screen until it was done. Run one refresh later
        # (WORKFLOW_DEFER_MS), the button's first
        # step of its fade is on the screen before the switch holds the GUI, and the mode follows. Clicks
        # faster than that coalesce: only the last mode chosen is switched to. Offscreen and with the fades
        # off (Reduce Motion) the switch is immediate.
        from uvr6.ui import state_fade

        self._pending_workflow = workflow
        if not (self.isVisible() and state_fade.active()):
            self._run_workflow()
            return
        timer = getattr(self, "_workflow_timer", None)
        if timer is None:
            timer = self._workflow_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setTimerType(Qt.PreciseTimer)
            timer.setInterval(WORKFLOW_DEFER_MS)
            timer.timeout.connect(self._run_workflow)
        if not timer.isActive():
            timer.start()

    def _run_workflow(self) -> None:
        workflow = getattr(self, "_pending_workflow", None)
        self._pending_workflow = None
        if workflow is None:
            return
        if workflow == WORKFLOW_SEPARATION:
            self._show_method(self.separation.current_method())
        elif workflow == WORKFLOW_ENSEMBLE:
            self._show_method(c.ENSEMBLE_MODE)
        else:
            self._show_method(c.AUDIO_TOOLS)

    def _sync_workflow(self) -> None:
        method = self.settings.chosen_process_method
        workflow = WORKFLOW_OF_METHOD.get(method, WORKFLOW_SEPARATION)
        if self.workflow.current() != workflow:
            self.workflow.set_current(workflow, emit=False)
        if self.panels.currentWidget() is not self.panel_by_workflow[workflow]:
            self._show_method(method)

    def _show_method(self, method: str) -> None:
        # a soft cross-fade of the window's content from the mode shown now,
        # skipped when the window changes size with it (page_fade.crossfade)
        from uvr6.ui import page_fade

        if self.isVisible() and method != self.settings.chosen_process_method:
            page_fade.crossfade(self.centralWidget(), lambda: self._show_method_now(method), page_fade.MODE_MS,
                                inner=self.panels_view, live=self.workflow)
        else:
            self._show_method_now(method)

    def _show_method_now(self, method: str) -> None:
        if method not in self.panel_by_method:
            method = c.MDX_ARCH_TYPE
        self._drop_carried_block()
        self.settings.chosen_process_method = method
        panel = self.panel_by_method[method]
        if method in SEPARATION_METHODS:
            self.separation.select_method(method)
        workflow = WORKFLOW_OF_METHOD[method]
        if self.workflow.current() != workflow:
            self.workflow.set_current(workflow, emit=False)
        if self.panels.currentWidget() is not panel:
            self.panels.setCurrentWidget(panel)
        panel.on_shown()
        self._follow_tool_inputs_window()       # Select Audio's window goes with the tool it belongs to
        self.panels_view.scroll_to_top()
        self._fit_splitter()
        self._schedule_tab_order()
        self._autosave.start()

    def _upper_height(self) -> int:
        """The height the options pane and the processing row want, as the pane is now (a drawer part
        way open counts for the height it has, a bounded pane or drawer for its bound)."""
        upper = self.splitter.widget(0)
        # Lay the pane out now, from the visible panel up. A drawer that just changed height is
        # cached as it was in the layouts above it until each is activated, which Qt does one event
        # later for each level: activate() is that refresh, and a layout already up to date skips it.
        self._refresh_layouts(upper)
        layout = upper.layout()
        return max(layout.sizeHint().height(), layout.minimumSize().height())

    def _refresh_layouts(self, up_to: QWidget | None = None) -> None:
        """Lay the window out now, from the visible panel up to ``up_to`` (the window itself by
        default). A drawer that just changed height is cached as it was in the layouts above it
        until each is activated, which Qt does one event later for each level: activate() is that
        refresh, and a layout already up to date skips it. A bound (no layout of its own) passes
        the news up with updateGeometry()."""
        widget = self.current_panel
        while widget is not None:
            layout = widget.layout()
            if layout is not None:
                layout.activate()
            else:
                widget.updateGeometry()
            if widget is up_to or widget is self:
                break
            widget = widget.parentWidget()
        if up_to is None:
            # the window's explicit minimum is what its layout last set: set it again from the
            # layouts as they are now, or a resize under the old minimum would be refused
            self._apply_window_minimum()

    def _content_minimum_height(self) -> int:
        """The content at its least (the banner, the rows, the pane at its floor, the action row, the
        console at its minimum, the progress bar): the window's own minimum, or what the emergency
        scroll holds."""
        return self.content.minimumSizeHint().height()

    def _apply_window_minimum(self) -> None:
        """The window can never be smaller than its content, nor shorter than its content with the
        options pane at its floor (so a drawer opened on a window squeezed to its minimum has the
        floor's room and never has to grow the window), except in the emergency, when it can never
        be smaller than its screen allows: the content scrolls inside it."""
        if not self._emergency:
            hint = self.minimumSizeHint()
            floor = theme.pixel(self.panels_view.minimum() or BoundedBox.MIN_HEIGHT)
            self.setMinimumSize(hint.width(), max(hint.height(), self._outside_minimum_height() + floor))
            return
        hint = self.content.minimumSizeHint()
        room = room_for(self)
        scroll = self.centralWidget()
        bar = scroll.verticalScrollBar().sizeHint().width() if isinstance(scroll, QScrollArea) else 0
        self.setMinimumSize(min(hint.width() + bar, room.width()), min(hint.height(), room.height()))

    def _set_emergency(self, on: bool) -> None:
        """The last resort of the screen budget: when the fixed rows alone pass the
        screen (an accessibility scale on a small display), the whole content goes inside a scroll
        area and the window shrinks to the screen. Nothing else changes: no control moves, no text
        shrinks. The content comes back out as soon as a screen has the room."""
        if on == self._emergency:
            return
        self._emergency = on
        if on:
            content = self.takeCentralWidget()
            scroll = QScrollArea()
            scroll.setObjectName("emergencyScroll")
            scroll.setFrameShape(QScrollArea.NoFrame)
            scroll.setWidgetResizable(True)
            # both ways: a screen this small at this scale may be narrower than the body as well
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            scroll.setFocusPolicy(Qt.NoFocus)
            scroll.setWidget(content)
            self.setCentralWidget(scroll)
        else:
            scroll = self.takeCentralWidget()
            content = scroll.takeWidget() if isinstance(scroll, QScrollArea) else scroll
            self.setCentralWidget(content)
            if scroll is not content:
                scroll.deleteLater()
        self.content.show()
        self._refresh_layouts()
        if self.isVisible():
            room = room_for(self)
            self._self_resize(min(self.width(), room.width()), min(self.height(), room.height()))

    def emergency_scroll_active(self) -> bool:
        """Whether the whole content scrolls (the screen cannot hold the fixed rows)."""
        return self._emergency

    # --- the screen budget ------------------------------------------------------------------------
    def max_height(self) -> int:
        """The tallest the window may be on its screen (without its frame)."""
        return room_for(self).height()

    def max_width(self) -> int:
        return room_for(self).width()

    def _self_resize(self, width: int, height: int) -> None:
        """A resize the window makes itself, within the screen, never mistaken for the user's."""
        self._self_resizing = True
        try:
            self.resize(min(int(width), self.max_width()), min(int(height), self.max_height()))
        finally:
            self._self_resizing = False

    def _apply_screen_budget(self, force: bool = False) -> None:
        """What a short screen costs: the banner stands shorter and the console asks for less, long
        before anything else, and never the text. Decided from the available height of the window's
        screen in units of the UI scale, once per screen and scale."""
        area = available_geometry(self)
        scale = max(0.5, float(theme.current_scale()))
        key = (area.height(), area.width(), scale)
        if key == self._budget_key and not force:
            return
        self._budget_key = key
        height = area.height() / scale
        if height >= TALL_SCREEN:
            fraction = 1.0
        elif height <= SHORT_SCREEN:
            fraction = 0.0
        else:
            fraction = (height - SHORT_SCREEN) / float(TALL_SCREEN - SHORT_SCREEN)
        # the last resort below HOLD_SCREEN: the floors slide down to the tiny screen's at TINY_SCREEN
        tiny = 0.0 if height >= HOLD_SCREEN else (1.0 if height <= TINY_SCREEN else
                                                   (HOLD_SCREEN - height) / float(HOLD_SCREEN - TINY_SCREEN))
        short_banner = BannerWidget.MIN_HEIGHT - (BannerWidget.MIN_HEIGHT - BannerWidget.TINY_HEIGHT) * tiny
        banner = round(short_banner + (BannerWidget.BASE_HEIGHT - short_banner) * fraction)
        self._banner_budget = theme.pixel(banner)
        self.banner.set_height_limit(self._banner_budget)
        # the console's floor in whole rows of its text: between the tiny and the short floor on the
        # smallest screens, between the short and the full one on the rest
        short_rows = CONSOLE_ROWS_SHORT - (CONSOLE_ROWS_SHORT - CONSOLE_ROWS_TINY) * tiny
        self._console_rows = short_rows + (CONSOLE_ROWS_FULL - short_rows) * fraction
        self._apply_console_floor()
        pane_floor = round(MIN_PANE_HEIGHT - (MIN_PANE_HEIGHT - MIN_PANE_HEIGHT_TINY) * tiny)
        self._pane_floor = pane_floor
        self.panels_view.set_minimum(pane_floor if not getattr(self, "_console_extra", 0) else
                                     min(pane_floor, MIN_PANE_HEIGHT_TINY))
        self._apply_body_minimum()
        self._apply_drawer_limits()
        if self.isVisible():
            self._fit_splitter()

    def _user_short(self) -> float | None:
        """The window's height in units of the UI scale when the user made it shorter than its screen
        allows, else None: a window that fills a short screen is the screen budget's (it already
        gave), and is not asked to give twice."""
        if not self._shown_once or not self._user_resized or self.isMaximized() or self.isFullScreen():
            return None
        # the height the window is about to be given, while its least height is being measured
        height = self.height() if self._planned_height is None else self._planned_height
        if height >= room_for(self).height() - theme.pixel(8):
            return None
        return height / max(0.5, float(theme.current_scale()))

    def _window_console_rows(self) -> float:
        """The console's floor a short window allows, in rows: the full floor from SHORT_WINDOW_FULL
        up, the short screen's from SHORT_WINDOW down. A window the user made short gives the
        Advanced Controls drawer the console's rows the way a short screen does, so the drawer
        still scrolls inside its own bound and the rows above it never move when it opens. Decided
        from the window's height while it is resized, never from the drawer, so nothing moves when
        a drawer opens."""
        height = self._user_short()
        if height is None or height >= SHORT_WINDOW_FULL:
            return float(CONSOLE_ROWS_FULL)
        if height <= SHORT_WINDOW:
            return float(CONSOLE_ROWS_SHORT)
        return CONSOLE_ROWS_SHORT + (CONSOLE_ROWS_FULL - CONSOLE_ROWS_SHORT) * (
            (height - SHORT_WINDOW) / float(SHORT_WINDOW_FULL - SHORT_WINDOW))

    def _window_banner_gives(self, budget: int) -> int:
        """What the banner gives a window the user made shorter than SHORT_WINDOW: from nothing there
        down to its short screen height (BannerWidget.MIN_HEIGHT) at LOW_WINDOW and its tiny screen
        floor at TINY_WINDOW. Like the console's
        rows, decided from the window's height alone, never from the drawer or the tool, so the
        rows only move while the window itself is resized."""
        height = self._user_short()
        if height is None or height >= SHORT_WINDOW:
            return 0
        short = theme.pixel(BannerWidget.MIN_HEIGHT)
        if height >= LOW_WINDOW:
            share = (SHORT_WINDOW - height) / float(SHORT_WINDOW - LOW_WINDOW)
            return max(0, round((budget - short) * share))
        share = min(1.0, (LOW_WINDOW - height) / float(LOW_WINDOW - TINY_WINDOW))
        return max(0, budget - short) + max(0, round((min(budget, short) - theme.pixel(BannerWidget.TINY_HEIGHT)) * share))

    def _apply_console_floor(self) -> bool:
        """The console's floor from its row budget, in pixels of its text as it is styled now (the
        stylesheet's frame and the font are known once the widget is polished, so the floor is
        resolved again at the show). Returns True when the floor changed."""
        rows = min(getattr(self, "_console_rows", float(CONSOLE_ROWS_FULL)), self._window_console_rows())
        whole = int(rows)
        height = self.console.rows_height(whole)
        if rows > whole:
            height += round((self.console.rows_height(whole + 1) - height) * (rows - whole))
        if height == self.console.minimumHeight():
            return False
        self.console.set_minimum_rows(height)
        return True

    def _banner_gives(self, deficit: int) -> int:
        """The banner stands shorter than its budget by up to ``deficit`` (never under its own minimum):
        decoration gives up height before any control is bound. Returns what it gave."""
        budget = self._banner_budget if self._banner_budget is not None else self.banner.preferred_height()
        floor = theme.pixel(BannerWidget.TINY_HEIGHT)
        give = max(0, min(int(deficit), budget - floor))
        self.banner.set_height_limit(budget - give)
        return give

    @staticmethod
    def _bound_contribution(view) -> int:
        """What a bounded box adds to the minimum height of the layouts above it right now: nothing
        while it is hidden (a shut drawer), its bounded height otherwise, before the window has shown
        as well (a layout counts a widget that is merely not shown yet, so the default size can be
        measured before the first show)."""
        if view.isHidden():
            return 0
        return min(view.minimumSizeHint().height(), view.maximumHeight())

    def _pane_natural(self) -> int:
        """The options pane's own height with an open drawer counted whole, whatever its bound: the
        bounds are decided from it, so a drawer bounded a moment ago never makes the pane look
        shorter than it is (a drag of the console's edge is never clamped by its own result)."""
        natural = self.panels_view.natural_height(self.panels_view.width() or self.width())
        panel = self.current_panel
        if panel is not None and panel.drawer_is_open() and not panel.drawer_is_moving():
            natural += panel.drawer_natural_height() - self._bound_contribution(panel.drawer_view)
        return natural

    def _outside_minimum_height(self) -> int:
        """The window's minimum height without the options pane: the banner, the rows, the action
        row, the console at its minimum, the progress bar and the margins."""
        return max(0, self._content_minimum_height() - self._bound_contribution(self.panels_view))

    def _ceiling(self) -> int:
        """The tallest the content may be for the bounds: the window's own height (the
        window never grows for a drawer or a workflow, they borrow from the console and scroll past
        that), or the screen's room when the window is taller than it (a size saved on a larger
        monitor, until it is fitted). Before the first show, the height the window will open at,
        so that its content never asks the first show for more."""
        return min(self.max_height(), self.height())

    def _apply_drawer_limits(self, ceiling: int | None = None) -> None:
        """Bound the options pane and every workflow's drawer to the room the window leaves under the
        rest of its content with the console at its minimum: a drawer taller than that scrolls inside
        its bound instead of growing the window, and a workflow whose own controls do not fit scrolls
        its pane. The bounds follow the window: taller, they open up, and the drawer shows more.
        ``ceiling`` bounds for a height the window is about to be given instead of the one it has
        (the first show), so that its minimum lets it shrink to that height."""
        if self._limiting:
            return
        self._limiting = True
        try:
            if self.isVisible():
                self._refresh_layouts()      # measured on the window as it is, not as an event ago
            ceiling = self._ceiling() if ceiling is None else min(self.max_height(), int(ceiling))
            # the bounds with the banner at its budget height: the banner's current height is taken
            # out of the arithmetic so that what it gives never feeds back into what it is asked for
            budget = self._banner_budget if self._banner_budget is not None else self.banner.preferred_height()
            given = max(0, budget - self.banner.preferred_height())
            outside = self._outside_minimum_height() + given
            # the last resort: the fixed rows with the pane at its floor do not fit even with the
            # banner at its least, so the whole content scrolls (and comes back out when they fit)
            floor = theme.pixel(self.panels_view.minimum() or BoundedBox.MIN_HEIGHT)
            # the hard limit is the screen's available area itself (the frame apart), not the room
            # with its comfort margin nor the window: the emergency is for a content that cannot fit
            # the screen at all, a window the user made short scrolls its pane instead. A body wider
            # than the screen (a large UI scale on a narrow screen) is the same emergency, sideways.
            area, extra = available_geometry(self), frame_extra(self)
            hard = area.height() - extra.height()
            too_wide = self.content.minimumSizeHint().width() > area.width() - extra.width()
            self._set_emergency(outside + floor > hard + (budget - theme.pixel(BannerWidget.TINY_HEIGHT)) or too_wide)
            pane_limit = ceiling - outside
            # the pane's floor: the screen's, or the tiny screen's while the user's drag gave the
            # console more (a short pane that scrolls is their choice)
            screen_floor = getattr(self, "_pane_floor", None)
            if screen_floor is not None:
                wanted_floor = min(screen_floor, MIN_PANE_HEIGHT_TINY) if getattr(self, "_console_extra", 0) > 0 else screen_floor
                if self.panels_view.minimum() != wanted_floor:
                    self.panels_view.set_minimum(wanted_floor)
            if getattr(self, "_console_extra", 0) > 0:
                # the console's dragged height comes out of the pane: its bound is the content (or
                # the room, whichever is less) less what the user gave the console, never under the
                # pane's floor. What the floor leaves unused is forgotten, so a drag back down
                # answers at once.
                natural = self._pane_natural()
                base = min(pane_limit, natural)
                # the user may take the pane down to the tiny screen's floor (a short pane that
                # scrolls is their choice), never under it
                usable = max(0, base - min(floor, theme.pixel(MIN_PANE_HEIGHT_TINY)))
                self._console_extra = min(self._console_extra, usable)
                pane_limit = base - self._console_extra
            panel = self.current_panel
            own = 0
            if panel is not None:
                # the drawer's bound: what the pane's bound leaves under the workflow's own controls
                own = panel.minimumSizeHint().height() - self._bound_contribution(panel.drawer_view)
            # the banner gives only what the screen cannot hold (decoration gives before
            # a control is bound), never what the window alone cannot: on a tall screen the banner
            # stays whole and the controls hold still whatever model or tool is chosen, a drawer the
            # window is too short for scrolls, and the window is the user's to make taller
            room = self.max_height() - outside
            pane_natural = self._pane_natural()
            if panel is not None and panel.drawer_is_open() and not panel.drawer_is_moving():
                # an open drawer scrolls inside its own bound down to its floor, and the rows above
                # it hold still: only what it cannot give that way is asked of the banner (a banner
                # that gave for the whole drawer would move every row up when Advanced Controls
                # opens)
                drawer = panel.drawer_natural_height()
                floor_drawer = theme.pixel(BoundedBox.MIN_HEIGHT)
                pane_natural -= drawer - min(drawer, floor_drawer)
            deficit = max(0, pane_natural - room)
            # the banner gives only when its give removes the scroll altogether: a
            # drawer the screen cannot hold even then scrolls at once, instead of every control first
            # moving up by the banner's give and back down when the drawer shuts
            if deficit > budget - theme.pixel(BannerWidget.TINY_HEIGHT):
                deficit = 0
            gave = self._banner_gives(max(deficit, self._window_banner_gives(budget)))
            pane_limit += gave
            self.panels_view.set_limit(pane_limit)
            if panel is None:
                return
            limit = max(0, self.panels_view.limit() - own)
            if limit < theme.pixel(BoundedBox.MIN_HEIGHT):
                # the drawer's share would be under its floor, so the pane itself is bounded and
                # scrolls: the drawer stays whole inside it, one scroll bar instead of two side by side
                limit = None
            for other in self.panel_by_workflow.values():
                other.set_drawer_limit(limit)
        finally:
            self._limiting = False

    def drawer_limit(self) -> int:
        """The bound in force on the drawers."""
        return self.current_panel.drawer_limit()

    def pane_limit(self) -> int:
        """The bound in force on the options pane."""
        return self.panels_view.limit()

    # --- the drawer and the window --------------------------------------------------------------
    def _follow_drawer(self, panel) -> None:
        """A drawer moved (a frame of its motion, or it settled). The options pane follows it and the
        console gives the room, frame by frame, on the drawer's own curve: the window keeps its size.
        The drawer's bound was decided before it opened, from the room the window
        leaves with the console at its minimum, so a drawer taller than that scrolls inside the
        bound and the console never goes under its minimum rows."""
        if panel is not self.current_panel:
            return     # a hidden workflow's drawer settles instantly and changes nothing on screen
        moving = panel.drawer_is_moving()
        if moving:
            self.banner.hold_waves()    # no wave frame on top of a drawer frame (BannerWidget.hold_waves)
            self._carry_block(panel, before_fit=True)
        self._fit_splitter()
        self._carry_block(panel, before_fit=False)
        if not moving:
            # settled: once the layouts have caught up (an event later), the bounds and what the
            # banner gives are decided again on the pane as it finally is
            QTimer.singleShot(0, self._fit_splitter)
            if panel.drawer_is_open():
                QTimer.singleShot(0, lambda: self._reveal_drawer(panel))

    def _carry_block(self, panel, before_fit: bool) -> None:
        """The rows under a sliding drawer (the Start button's row, the grip, the console) are carried as
        one picture for the length of the motion instead of being painted again on every frame
        (uvr6.ui.carried_block). Before the frame's fit: the picture is taken, once a
        motion, of the block as it still stands. After it: the picture lies where the block is now.
        Settled: it goes, and the widgets paint themselves."""
        from uvr6.ui import carried_block

        carried = getattr(self, "_carried", None)
        if not panel.drawer_is_moving():
            self._carry_refused = False
            if carried is not None and carried.active():
                if before_fit:
                    return
                # Settled. The picture lies on the block where it came to rest and is handed back a
                # moment later, not in this turn: painting the Start row, the grip and the console as
                # themselves again is a whole frame's work (30 ms and more on slow hardware), and it
                # would fall on the drawer's last frame together with its settling. Nothing moves
                # any more when it is paid
                if carried.sync() and not getattr(self, "_carry_handing_back", False):
                    self._carry_handing_back = True
                    QTimer.singleShot(carried_block.HAND_BACK_MS, self._hand_back_carried_block)
            elif carried is not None and not before_fit:
                carried.drop()
            return
        if before_fit:
            if carried is not None and getattr(self, "_carry_handing_back", False):
                # a new slide before the hand back: its own picture, of the block as it stands (taken once:
                # the hand back that is still on its way finds a moving drawer and does nothing)
                self._carry_handing_back = False
                carried.drop()
            if getattr(self, "_carry_refused", False) or (carried is not None and carried.active()):
                return
            if not self._can_carry_block(panel):
                self._carry_refused = True          # asked once a motion
                return
            if carried is None:
                carried = self._carried = carried_block.CarriedBlock(self.splitter.parentWidget())
                carried.setObjectName("carriedBlock")
                self.console.textChanged.connect(self._drop_carried_block)
                theme.notifier.changed.connect(self._drop_carried_block)
            if not carried.begin(self, self.actions_layout.parentWidget(), self.splitter, self.console, QColor(theme.current().bg)):
                self._carry_refused = True
            return
        if carried is not None and carried.active():
            carried.sync()

    def _hand_back_carried_block(self) -> None:
        self._carry_handing_back = False
        carried = getattr(self, "_carried", None)
        if carried is not None and not self.current_panel.drawer_is_moving():
            carried.drop()

    def _drop_carried_block(self, *_args) -> None:
        """The block changed under its picture (a line in the console, another theme, a resize, another
        workflow): the picture goes, and this motion ends with the widgets painting themselves."""
        carried = getattr(self, "_carried", None)
        if carried is not None and (carried.active() or carried.isVisible()):
            carried.drop()
            self._carry_refused = True

    def _can_carry_block(self, panel) -> bool:
        """Whether the block under the drawer is sure to only move during this motion (see
        uvr6.ui.carried_block): no job, no scroll bar in the pane or the console, and the console's
        text fits at the shortest the console gets."""
        from uvr6.ui import carried_block

        if not carried_block.enabled() or not self.isVisible() or self._emergency or self.is_processing():
            return False
        body = self.splitter.parentWidget()
        if body is None or self.content.graphicsEffect() is not None or body.graphicsEffect() is not None:
            return False
        if self.panels_view.bar.isVisible():
            return False
        console = self.console
        if console.verticalScrollBar().maximum() > 0 or console.horizontalScrollBar().maximum() > 0:
            return False
        try:
            grows = max(0, int(panel._drawer_anim.endValue()) - panel.drawer_view.height())
        except (AttributeError, TypeError, ValueError):
            return False
        document = console.document()
        needed = document.lineCount() * console.fontMetrics().lineSpacing() + 2 * document.documentMargin() + 2
        return needed <= console.viewport().height() - grows

    def _reveal_drawer(self, panel) -> None:
        """An opened drawer under a bounded pane (a short screen) is scrolled into view: its heading
        at the top of the pane when the drawer is taller than the room, otherwise just in view."""
        if panel is not self.current_panel or not panel.drawer_is_open() or panel.advanced_button is None:
            return
        self.panels_view.reveal(panel.advanced_button, panel.drawer_view)

    def _fit_splitter(self) -> None:
        """Give the options pane its content's height and the console the rest: the console is the
        flexible region, and the window never grows. The bounds are decided first,
        from the window as it is, so a pane or a drawer that does not fit with the console at its
        minimum rows scrolls inside its bound instead of pushing the window taller."""
        if self._fitting or not self.splitter.isVisible():
            return
        self._fitting = True
        try:
            panel = self.current_panel
            if panel is None or not panel.drawer_is_moving():
                # the bounds follow the workflow, the tool, the model: measured on a pane laid out
                # now, and set before any layout above it can push the window to a stale minimum
                self._refresh_layouts(self.panels)
                self._apply_drawer_limits()
            # every frame of a moving drawer measures the pane through its layouts: a pane resized
            # before its layouts are laid out again would move the rows above it for a moment
            wanted = self._upper_height()
            total = sum(self.splitter.sizes()) or self.splitter.height()
            if total <= 0:
                return
            self.splitter.setSizes([wanted, max(self.console.minimumHeight(), total - wanted)])
            self.splitter.handle(1).update()        # the grip shows only while it can do something
            # a pane that scrolls (a large interface scale on a short screen) must never leave the
            # Advanced Controls bar under its fold: whenever the workflow, the tool or the drawer's
            # state changes, the bar is brought into view
            bar = panel.advanced_button if panel is not None else None
            key = (id(panel), bool(self.settings.is_show_advanced_main), self.panels_view.natural_height())
            if key != getattr(self, "_revealed_for", None):
                self._revealed_for = key
                # first the window grows a little if the page's own controls do not fit, then the bar
                # is revealed in whatever still scrolls (the two timers run in this order)
                QTimer.singleShot(0, self._grow_for_page)
                if bar is not None and bar.isVisible():
                    QTimer.singleShot(0, lambda b=bar: self._reveal_advanced_bar(b))
        finally:
            self._fitting = False

    def _grow_for_page(self) -> None:
        """The window grows by itself, a little, when the page shown (a workflow, a tool, a model's
        rows) cannot show all its own controls in the room the window leaves with the console at its
        least: by what is missing, at most PAGE_GROW_MAX in all since the user or a Text Size change last
        sized it, never past the screen. A page that needs more still scrolls. The window never
        shrinks back on the next page (no jumping between pages), the console takes the room. Not for
        the Advanced Controls drawer, which scrolls inside its own bound, nor when the user gave the
        console more room by dragging its edge, nor for a maximized or full screen window."""
        panel = self.current_panel
        if (panel is None or not self.isVisible() or self._emergency or self.isMaximized() or self.isFullScreen()
                or self._self_resizing or getattr(self, "_restyling", False) or panel.drawer_is_moving()
                or self._console_extra > 0):
            return
        for _ in range(3):
            self._refresh_layouts(self.panels)
            own = self.panels_view.natural_height()
            if panel.drawer_is_open():
                own -= self._bound_contribution(panel.drawer_view)
            grow = min(own - self.panels_view.limit(), theme.pixel(PAGE_GROW_MAX) - self._page_grown,
                       self.max_height() - self.height())
            if grow <= 0:
                return
            self._page_grown += grow
            self._page_grown_scale = theme.current_scale()
            self._self_resize(self.width(), self.height() + grow)

    def page_grown(self) -> int:
        """What the window grew by itself for its pages."""
        return self._page_grown

    def _reveal_advanced_bar(self, bar) -> None:
        try:
            if bar.isVisible():
                self.panels_view.reveal(bar, bar)
        except RuntimeError:
            pass                        # the panel is gone

    def console_grip_active(self) -> bool:
        """The grip over the console is always there and always takes a drag: it is never
        missing. With the options pane at its floor a drag simply gives
        nothing: set_console_extra never takes the pane under its floor."""
        return True

    def set_console_extra(self, pixels: int) -> None:
        """The user dragged the console's edge: ``pixels`` above the fitted split goes to the
        console (the options pane is bounded by it and scrolls, one scroll bar), 0 or less gives
        it back. Never past the pane's content or under its floor, and the window keeps its size."""
        pixels = max(0, int(pixels))
        if pixels == self._console_extra:
            return
        self._console_extra = pixels
        self._apply_drawer_limits()
        self._fit_splitter()

    def _on_console_grip_held(self, held: bool) -> None:
        """The console's grip was pressed or let go. While it is held the drawer follows the hand to the
        pixel, and when it is let go the drawer lands on its last whole row (BoundedBox.set_loose)."""
        for panel in self.panel_by_workflow.values():
            view = panel.drawer_view
            view.on_landing = self._fit_splitter
            view.set_loose(held)
        self._apply_drawer_limits()
        self._fit_splitter()

    def console_extra(self) -> int:
        """The height the user's drag gave the console."""
        return self._console_extra

    @property
    def current_panel(self):
        return self.panels.currentWidget()

    # ------------------------------------------------------------------ inputs and outputs
    def _refresh_path_rows(self, rebuild_manager: bool = True) -> None:
        from uvr6.ui.waveform.view import format_range

        if not self.input_paths:
            self.input_row.set_text("")
        elif len(self.input_paths) == 1:
            path = self.input_paths[0]
            track_range = self.input_ranges.get(path)
            self.input_row.set_text(f"{path}   ({format_range(*track_range)})" if track_range else path)
        else:
            ranged = sum(1 for p in self.input_paths if p in self.input_ranges)
            text = tr("{0} files selected  ({1}, ...)").format(len(self.input_paths), os.path.basename(self.input_paths[0]))
            if ranged:
                text += "   " + tr("{0} with a range").format(ranged)
            self.input_row.set_text(text)
        if getattr(self, "tools", None) is not None:
            self.tools.decorate_input_row()      # a Manual Ensemble plan reads in the box
        if self.settings.is_save_to_input_path:
            # Use Input Folder: every output goes beside its own input, resolved file by file
            self.output_row.set_text(tr("Use Input Folder: each output goes beside its input"))
        else:
            self.output_row.set_text(self.settings.export_path or "")
        if rebuild_manager and self.input_manager is not None:
            self.input_manager.refresh()

    def set_inputs(self, paths: list[str], keep_if_none_usable: bool = True) -> None:
        """Replace the input list (folders are walked), keeping the ranges of the files that stay.
        A choice or a drop in which nothing can be used (a text file, a folder without audio) leaves
        the list as it was and says why in the console, instead of emptying it."""
        if self.is_processing() and not paths:
            self.console_note(tr("You cannot remove inputs during an active process."))
            return
        expanded = expand_input_paths(self._native_paths(paths), bool(self.settings.is_accept_any_input))
        if paths and not expanded and keep_if_none_usable:
            self.console_note(tr("None of the chosen files can be processed by UVR, so the input list was not changed."))
            return
        if self.is_processing():
            # new files may be chosen during a run, as in UVR5: the run keeps its own files.
            # Said only when the list does change (a drop nothing can be used from returned above)
            self.console_note(tr("The current process keeps the files it started with. The new list is for the next one."))
        self.input_paths = expanded
        self.settings.input_paths = list(self.input_paths)
        if self.input_paths:
            self.settings.lastDir = os.path.dirname(self.input_paths[0])
        self._prune_ranges()
        self._refresh_path_rows()
        self._autosave.start()

    def add_inputs(self, paths: list[str]) -> None:
        """Append files (and the files of folders) that are not in the list yet."""
        from uvr6.inference.job import path_key

        listed = {path_key(p) for p in self.input_paths}
        found = expand_input_paths(self._native_paths(paths), bool(self.settings.is_accept_any_input))
        if paths and not found:
            # a drop nothing can be used from (a text file on the Inputs window) gets the
            # answer the same drop gets on Select Input
            self.console_note(tr("None of the chosen files can be processed by UVR, so the input list was not changed."))
            return
        new = [p for p in found if path_key(p) not in listed]
        if new:
            self.set_inputs(self.input_paths + new)

    @staticmethod
    def _native_paths(paths) -> list[str]:
        """The chosen paths written the way the system writes them. Explorer and the file window
        hand over "C:/Music/Album", and a song found in that folder would then be listed as
        "C:/Music/Album\\song.wav", two kinds of slash in one path on the input line and in the
        Inputs window. Which file a path names does not change."""
        return [os.path.normpath(p) if p else p for p in (str(p) for p in paths)]

    def remove_inputs(self, paths: list[str]) -> None:
        if self.is_processing():
            # UVR5's refusal: the run works through the files it started with, so a removal
            # could not take effect
            self.console_note(tr("You cannot remove inputs during an active process."))
            return
        gone = set(paths)
        if gone & set(self.input_paths):
            self.set_inputs([p for p in self.input_paths if p not in gone], keep_if_none_usable=False)

    def reorder_inputs(self, paths: list[str]) -> None:
        """The same files in a new order (files that are not in the list are ignored)."""
        wanted = [p for p in paths if p in self.input_paths]
        if sorted(wanted) == sorted(self.input_paths) and wanted != self.input_paths:
            self.input_paths = wanted
            self.settings.input_paths = list(self.input_paths)
            self._refresh_path_rows()
            self._autosave.start()

    # --- processing ranges: the Input Manager's In and Out points, per input, for this session
    @staticmethod
    def _load_ranges(stored) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        if isinstance(stored, dict):
            for path, value in stored.items():
                try:
                    start, end = float(value[0]), float(value[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
                if end > start >= 0.0:
                    out[str(path)] = (start, end)
        return out

    def input_range(self, path: str) -> tuple[float, float] | None:
        return self.input_ranges.get(path)

    def set_input_range(self, path: str, start: float | None, end: float | None = None) -> None:
        """Process only ``start`` to ``end`` seconds of ``path`` (None, None: the whole track again).
        A range takes precedence over Sample Mode for that track."""
        if start is None or end is None or end <= start:
            self.input_ranges.pop(path, None)
        else:
            self.input_ranges[path] = (max(0.0, float(start)), float(end))
        self.settings.input_ranges = {p: [r[0], r[1]] for p, r in self.input_ranges.items()}
        self._refresh_path_rows(rebuild_manager=False)
        if self.input_manager is not None:
            self.input_manager.range_changed(path)     # that row only: a drag sends one of these per move
        self._autosave.start()

    def clear_input_range(self, path: str) -> None:
        self.set_input_range(path, None)

    def _prune_ranges(self) -> None:
        from uvr6.inference.job import path_key

        # a range stays with its file when the list writes the file's path another way
        listed = {path_key(p): p for p in self.input_paths}
        kept = {listed[path_key(p)]: r for p, r in self.input_ranges.items() if path_key(p) in listed}
        if kept != self.input_ranges:
            self.input_ranges = kept
            self.settings.input_ranges = {p: [r[0], r[1]] for p, r in kept.items()}

    # --- Select Audio's ranges (the single-file Audio Tools get Set In and Set Out)
    def tool_inputs_window_applies(self) -> bool:
        """Select Audio's Inputs window is for the tools that process one file at a time (they honor a range)."""
        from uvr6.tools import SINGLE_FILE_TOOLS

        return self.settings.chosen_process_method == c.AUDIO_TOOLS and self.settings.chosen_audio_tool in SINGLE_FILE_TOOLS

    def open_inputs_window(self) -> None:
        """Ctrl+I: the Inputs window of the row on screen."""
        if self.tool_inputs_window_applies():
            self.open_tool_input_manager()
        else:
            self.open_input_manager()

    def open_tool_input_manager(self) -> None:
        """Select Audio's files, their order, durations and processing ranges, in the Input Manager's window."""
        if not self.tool_inputs_window_applies():
            return          # Manual Ensemble and AutoMashup have their own windows
        from uvr6.ui.dialogs.input_manager import InputManager, ToolInputSource

        if self.tool_input_manager is None:
            self.tool_input_manager = InputManager(self, self.ctx, source=ToolInputSource(self), title="Select Audio")
        manager = self.tool_input_manager
        if manager.isVisible():
            manager.refresh()
        self.focus_return.opening(manager)
        if manager.isMinimized():
            manager.setWindowState((manager.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        manager.show()
        manager.raise_()
        manager.activateWindow()

    def _follow_tool_inputs_window(self) -> None:
        """Another tool or mode: Select Audio's Inputs window closes when its files are no longer what runs."""
        manager = self.tool_input_manager
        if manager is not None and manager.isVisible() and not self.tool_inputs_window_applies():
            manager.hide()

    def set_tool_range(self, path: str, start: float | None, end: float | None = None) -> None:
        """Process only ``start`` to ``end`` seconds of one of Select Audio's files (None: the whole file)."""
        if start is None or end is None or end <= start:
            self.tool_ranges.pop(path, None)
        else:
            self.tool_ranges[path] = (max(0.0, float(start)), float(end))
        self.settings.audio_tool_ranges = {p: [r[0], r[1]] for p, r in self.tool_ranges.items()}
        self.tools.refresh_tool_input()
        if self.tool_input_manager is not None:
            self.tool_input_manager.range_changed(path)
        self._autosave.start()

    def _prune_tool_ranges(self) -> None:
        """A file taken off Select Audio's list takes its range with it."""
        from uvr6.inference.job import path_key

        listed = {path_key(p): p for p in self.tools.tool_inputs(self.tools.SINGLE_FILE_TOOL)}
        kept = {listed[path_key(p)]: r for p, r in self.tool_ranges.items() if path_key(p) in listed}
        if kept != self.tool_ranges:
            self.tool_ranges = kept
            self.settings.audio_tool_ranges = {p: [r[0], r[1]] for p, r in kept.items()}
        self.tools.refresh_tool_input()

    def open_input_manager(self) -> None:
        """The Input Manager: the input list with its order, durations and processing ranges."""
        from uvr6.ui.dialogs.input_manager import InputManager

        if self.input_manager is None:
            self.input_manager = InputManager(self, self.ctx)
        if self.input_manager.isVisible():
            self.input_manager.refresh()    # a hidden window refreshes itself as it shows (one rebuild, not two)
        self.focus_return.opening(self.input_manager)
        if self.input_manager.isMinimized():
            # on the taskbar: it comes back, as the Settings Guide does
            self.input_manager.setWindowState((self.input_manager.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        self.input_manager.show()
        self.input_manager.raise_()
        self.input_manager.activateWindow()

    def select_input_files(self) -> None:
        start = folder_wake.ready(self.settings.lastDir or str(Path.home()), str(Path.home()))
        files, _ = QFileDialog.getOpenFileNames(self, tr("Select Audio Files"), start, audio_filter())
        if files:
            self.set_inputs(files)

    def select_input_folder(self) -> None:
        start = folder_wake.ready(self.settings.lastDir or str(Path.home()), str(Path.home()))
        folder = QFileDialog.getExistingDirectory(self, tr("Select Input Folder"), start)
        if folder:
            self.set_inputs([folder])

    def _exec_menu(self, menu, global_pos) -> None:
        """Open ``menu`` at ``global_pos`` and wait for it. The one place the window's own right-click
        menus are opened. Called on the instance: on PySide6 a call through the class,
        QMenu.exec(menu, pos), is taken for the static exec(actions, pos) and raises a TypeError."""
        menu.exec(global_pos)

    def _input_menu(self, pos) -> None:
        menu = QMenu(self)
        menu.addAction(tr("Select Files..."), self.select_input_files)
        menu.addAction(tr("Select Folder..."), self.select_input_folder)
        menu.addSeparator()
        menu.addAction(tr("Manage Inputs..."), self.open_input_manager)
        clear = menu.addAction(tr("Clear Inputs"), lambda: self.set_inputs([]))
        clear.setEnabled(bool(self.input_paths))
        self._exec_menu(menu, self.input_row.button.mapToGlobal(pos))
        menu.deleteLater()          # a menu made per click goes with the click

    # --- the right-click menu on the window's empty places ----------------------------------------
    def _app_menu_wanted(self, global_pos) -> bool:
        """A right-click (a Ctrl-click or a two finger click on the Mac) that no control took: on the
        window's background, a panel, a label or the banner. Never on a control the user works with:
        those keep their own click, and the ones with their own menu (a text field, the console, the
        lists, Select Input, an input row's Clear) never reach here, they take the event."""
        from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSlider, QAbstractSpinBox,
                                       QComboBox, QLineEdit, QPlainTextEdit, QTabBar, QTextEdit)

        if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
            return False
        widget = QApplication.widgetAt(global_pos)
        if widget is None or widget.window() is not self:
            return False
        # the controls, and the text boxes and lists (the console) with their own place
        controls = (QAbstractButton, QComboBox, QAbstractSlider, QAbstractSpinBox, QLineEdit, QTabBar,
                    QAbstractItemView, QTextEdit, QPlainTextEdit)
        node = widget
        while node is not None and node is not self:
            if isinstance(node, controls):
                return False
            node = node.parentWidget()
        return True

    def contextMenuEvent(self, event) -> None:  # noqa: N802 (Qt name)
        """A right click on the window's empty places offers the Settings Guide, the
        Help Guide and the Download Center, so the settings are always within reach."""
        pos = event.globalPos()
        if not self._app_menu_wanted(pos):
            event.ignore()
            return
        event.accept()
        self.open_app_menu(pos)

    def open_app_menu(self, global_pos) -> None:
        """The window's own menu at ``global_pos`` (it fades in and settles as every menu does,
        popup_motion). It is of the same kind as the drawer's "..." menu (a ScrollingMenu, the
        same look) and it is made once and kept: a menu made per click would build its window on
        the click, at the cost of the first frames of its fade. Its lines are written again on each open (the language may change)."""
        from uvr6.ui import popup_motion

        menu = getattr(self, "_app_menu_kept", None)
        if menu is None:
            menu = popup_motion.ScrollingMenu(self)
            menu.setObjectName("appMenu")
            self._app_menu_kept = menu
        menu.clear()
        menu.addAction(tr("Settings Guide"), lambda: self.open_settings())
        menu.addAction(tr("Help Guide"), lambda: self.open_help())
        menu.addAction(tr("Download Center"), lambda: self._open_download_center())
        self._app_menu = menu       # set while the menu is open
        try:
            self._exec_menu(menu, global_pos)
        finally:
            self._app_menu = None

    def _inputs_dropped(self, paths: list[str]) -> None:
        self.set_inputs(paths)

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt name)
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt name)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            from uvr6.tools import DUAL_TOOLS

            if self.settings.chosen_process_method == c.AUDIO_TOOLS and self.tools.current_tool not in DUAL_TOOLS:
                self.tools.set_tool_inputs(paths)      # an Audio Tool's own list, never Select Input
                return
            self._inputs_dropped(paths)

    def _output_dropped(self, paths: list[str]) -> None:
        for p in paths:
            if os.path.isdir(p):
                self._set_export_path(p)
                return
        self._set_export_path(os.path.dirname(paths[0]))

    def _set_export_path(self, folder: str) -> None:
        if not c.can_write_to_directory(folder):
            QMessageBox.warning(self, tr("Output Folder"), tr("UVR cannot save files to that folder. It may no longer exist, it may be read-only, or you "
                                                              "may not have permission to write there.\n\nPlease choose another folder."))
            return
        folder = os.path.normpath(folder)       # one kind of slash, as for the inputs
        self.settings.export_path = folder
        self.settings.last_export_path = folder
        if self.settings.is_save_to_input_path:
            # a folder the user chose is where the outputs go: Use Input Folder is off again
            self.ctx.binder.set_value("is_save_to_input_path", False)
        self._refresh_path_rows()
        self._autosave.start()

    def set_use_input_folder(self, on: bool) -> None:
        """Use Input Folder (the same setting as Settings, General, Save to Input Path): each file's
        outputs go into that file's own folder, resolved file by file when the job runs. The output
        folder chosen before is kept, so turning it off routes to that folder again."""
        self.ctx.binder.set_value("is_save_to_input_path", bool(on))
        self._refresh_path_rows(rebuild_manager=False)
        self._autosave.start()

    def select_output_folder(self) -> None:
        start = self.settings.export_path or self.settings.last_export_path or str(self.ctx.paths.default_export_dir)
        start = folder_wake.ready(start, str(self.ctx.paths.default_export_dir))
        folder = QFileDialog.getExistingDirectory(self, tr("Select Output Folder"), start)
        if folder:
            self._set_export_path(folder)

    def _note_console_place(self, value: int) -> None:
        self._console_at_end = value >= self.console.verticalScrollBar().maximum()

    def _keep_console_end(self, _minimum: int, maximum: int) -> None:
        if self._console_at_end:
            self.console.verticalScrollBar().setValue(maximum)

    def _size_format_box(self) -> None:
        self.format_combo.fit()

    def _say_once(self, text: str) -> None:
        """A console line for a click that can do nothing, said once: a second click on the same
        button does not write it again under itself."""
        if not self.console.toPlainText().rstrip().endswith(text):
            self.console_note(text)

    def _open_input_folder(self) -> None:
        # with no input, or with the input's folder gone (deleted, renamed, a drive unplugged), the
        # button says what Start says
        folder = os.path.dirname(self.input_paths[0]) if self.input_paths else ""
        if folder and os.path.isdir(folder):
            open_path(folder)
        else:
            self._say_once(tr("No valid input files were selected."))

    def output_folder_to_open(self) -> str:
        """Where the outputs go, for the folder button and Open Output Folder ("" when nowhere yet).
        With Use Input Folder on, that is beside the inputs (the first input's folder), never the
        output folder chosen before, where nothing is written while it is on."""
        if self.settings.is_save_to_input_path:
            first = self.input_paths[0] if self.input_paths else ""
            if self.settings.chosen_process_method == c.AUDIO_TOOLS and self.tools.current_tool in DUAL_TOOLS:
                pairs = self.tools.input_pairs()
                first = pairs[0][0] if pairs else ""     # a two file tool writes beside its first file
            folder = os.path.dirname(first) if first else ""
        else:
            folder = str(self.settings.export_path or "")
        return folder if folder and os.path.isdir(folder) else ""

    def _open_output_folder(self) -> None:
        folder = self.output_folder_to_open()
        if folder:
            open_path(folder)
        elif self.settings.is_save_to_input_path:
            # Use Input Folder with no input yet (or its folder gone): there is no folder to open
            self._say_once(tr("No valid input files were selected."))
        else:
            # no output folder chosen, or it is gone
            self._say_once(tr("The export folder does not exist. Please choose an output folder."))

    def output_menu_actions(self) -> list[tuple[str, bool, object]]:
        """(text, enabled, callback) for the output path menu, in order (None is a separator)."""
        export = str(self.settings.export_path or "")
        default = str(self.settings.default_export_path or "")
        clipboard = QApplication.clipboard().text().strip() if QApplication.instance() else ""
        use_input = bool(self.settings.is_save_to_input_path)
        # Use Input Folder is a mode, checked while on (per file routing), not a one time copy of
        # the first input's folder (which would send a batch from several folders into one of them)
        return [
            (tr("Use Input Folder"), True, lambda: self.set_use_input_folder(not use_input), use_input),
            (tr("Save Current Output Path as Default"), bool(export), self._save_default_export_path),
            (tr("Restore Default Output Path"), bool(default) or not export, self._restore_default_export_path),
            None,
            (tr("Open Output Folder"), bool(self.output_folder_to_open()), self._open_output_folder),
            (tr("Copy Path"), bool(export), lambda: QApplication.clipboard().setText(export)),
            (tr("Paste Path"), bool(clipboard and os.path.isdir(clipboard)), lambda: self._set_export_path(clipboard)),
            (tr("Clear Path"), bool(export), self._clear_export_path),
        ]

    def _output_menu(self, global_pos) -> None:
        menu = QMenu(self)
        for entry in self.output_menu_actions():
            if entry is None:
                menu.addSeparator()
                continue
            text, enabled, callback = entry[:3]
            action = menu.addAction(text, callback)
            action.setEnabled(enabled)
            if len(entry) > 3:
                action.setCheckable(True)
                action.setChecked(bool(entry[3]))
        menu.exec(global_pos)
        menu.deleteLater()

    def _save_default_export_path(self) -> None:
        if self.settings.export_path:
            self.ctx.binder.set_value("default_export_path", str(self.settings.export_path))
            self.notify(tr("Default output path saved."))

    def _restore_default_export_path(self) -> None:
        folder = str(self.settings.default_export_path or "") or str(self.ctx.paths.default_export_dir)
        if folder and not os.path.isdir(folder):
            try:
                os.makedirs(folder, exist_ok=True)
            except OSError:
                pass
        if folder:
            self._set_export_path(folder)

    def _clear_export_path(self) -> None:
        self.settings.export_path = ""
        self._refresh_path_rows()
        self._autosave.start()

    def _open_batch_pairs(self) -> None:
        from uvr6.ui.dialogs.dual_batch import DualBatchDialog

        panel: AudioToolsPanel = self.tools
        is_track = panel.current_tool in TRACK_TOOLS
        dialog = DualBatchDialog(tr(S.TRACK_A_MAIN_LABEL) if is_track else tr(S.FILE_ONE_MATCH_MAIN_LABEL),
                                 tr(S.TRACK_B_MAIN_LABEL) if is_track else tr(S.FILE_TWO_MATCH_MAIN_LABEL),
                                 panel.dialog_pairs(), self, ranges=panel.dialog_pair_ranges(), ctx=self.ctx)
        self.batch_pairs_dialog = dialog
        try:
            if dialog.exec():
                # both lists as they stand, the unmatched files too: the rows and the window share one record
                panel.set_batch_sides(dialog.left.paths, dialog.right.paths, dialog.left.ranges, dialog.right.ranges)
        finally:
            self.batch_pairs_dialog = None
            dialog.deleteLater()

    def automashup_console(self):
        """The AutoMashup window, made (and wired) the first time it is needed, shown or not: a drop on
        AutoMashup's Select Audio row fills it hidden, so the songs' analysis starts at once."""
        from uvr6.ui.player.automashup_window import AutoMashupWindow

        if self.automashup_window is None:
            self.automashup_window = AutoMashupWindow(self.ctx, self)
            self.automashup_window.start_requested.connect(self._start_automashup)
            self.automashup_window.tracks_changed.connect(self.tools.refresh_automashup_line)
            self.automashup_window.results_provider = self.stem_picker      # Add from Results
            self.automashup_window.playback_started.connect(self._pause_results)
            self.automashup_window.stop_run_requested.connect(self.stop_processing)     # the main Stop's path
            self.automashup_window.creating_changed.connect(self._automashup_creating_changed)
        return self.automashup_window

    def open_automashup(self) -> None:
        """The AutoMashup window (one per main window): its songs are the AutoMashup tool's inputs."""
        self.automashup_console()
        self.automashup_window.set_busy(self.is_processing())
        self._mirror_console_progress()
        # automashup_tool.SELECT_INPUT_IS_MAIN: the song
        # chosen in Select Input is the main track. With the switch off, this does nothing.
        from uvr6.tools import automashup_tool

        self.automashup_window.use_as_main(automashup_tool.selected_main(self.settings))
        self.focus_return.opening(self.automashup_window)
        # over Finished Results while that is open, as a window of it, else over the main
        # window
        results = self.results_window
        self.automashup_window.follow_owner = results if results is not None and results.isVisible() else None
        self.automashup_window.show()
        self.windows.adopt(self.automashup_window)
        self.automashup_window.raise_()
        self.automashup_window.activateWindow()

    def _pause_results(self) -> None:
        """A remix began to play in the AutoMashup window: Finished Results pauses, so two songs
        never play over each other."""
        if self.results_window is not None:
            self.results_window.engine.pause()

    def _on_results_state(self, state: str) -> None:
        """Finished Results began to play: a remix playing in the AutoMashup window pauses."""
        from uvr6.ui.player.engine import PLAYING

        window = self.automashup_window
        if state == PLAYING and window is not None and window.engine is not None:
            window.engine.pause()

    def stem_picker(self, bundle=None):
        """What Choose Stems lists: the stems of ``bundle``, or of the last
        run that made stems when None. The song Finished Results is showing starts selected, a stem
        stands as it does in the player (its volume, muted or not), and what the AutoMashup window
        already has is marked. None when there is nothing to list."""
        from uvr6.tools import automashup_results, automashup_tool

        bundle = bundle if bundle is not None else self.last_stems_bundle
        if bundle is None or not bundle.outputs:
            return None
        current, group, mixes = "", "", {}
        window = self.results_window
        if window is not None and {o.path for o in window.bundle.outputs} == {o.path for o in bundle.outputs}:
            current, group, mixes = window.current_source(), window.group, window.mix_by_file()
        present = [t.path for t in automashup_tool.tracks_from_settings(self.settings)]
        return automashup_results.StemPicker.from_results(bundle, current, group, mixes, present)

    def remix_results(self) -> int:
        """Remix in AutoMashup, in Finished Results: Choose Stems asks which stems of the run, then
        the AutoMashup window opens with them. Returns how many stems were added."""
        window = self.results_window
        if window is None:
            return 0
        from uvr6.tools import automashup_results

        # after Save Remix, Finished Results shows the remix itself. That is not something to remix
        # with: the stems on offer are then those of the last separation, and with none of those
        # the button simply opens the AutoMashup window, where the remix came from.
        on_screen = None if (automashup_results.is_remix(window.bundle)
                             or automashup_results.is_listening_only(window.bundle)) else window.bundle
        picker = self.stem_picker(on_screen)
        if on_screen is None and (picker is None or picker.is_empty()):
            self.open_automashup()
            return 0
        if picker is None or picker.is_empty():
            window._say(tr("The files of this run are no longer in the output folder"), condition=True)
            return 0
        if self.stem_asker is not None:
            chosen = self.stem_asker(picker)
        else:
            from uvr6.ui.player.stem_picker import choose_stems

            chosen = choose_stems(picker, self.ctx.hints, window)
        if chosen is None:
            return 0            # cancelled
        if not chosen and not picker.can_open_empty():
            return 0
        # nothing new selected and AutoMashup already has songs: the button opens it as it is
        self.open_automashup()
        # Choose Stems is a dialog of Finished Results: as it closes, Windows hands the focus back to
        # Finished Results, over the AutoMashup window just raised. Raised again once the dialog is
        # gone, so AutoMashup opens in front
        QTimer.singleShot(0, self._front_automashup)
        return self.automashup_window.add_stems(chosen) if chosen else 0

    def _front_automashup(self) -> None:
        import shiboken6

        window = self.automashup_window
        if window is not None and shiboken6.isValid(window) and window.isVisible():
            window.raise_()
            window.activateWindow()

    def _start_automashup(self) -> None:
        """Save Remix in the AutoMashup window: the AutoMashup tool, started like any Audio Tool. The
        window handed the remix it plays to the tool (automashup_tool.STORE), which writes that one."""
        from uvr6.tools import automashup_tool

        if self.is_processing():
            automashup_tool.STORE.set_pending(None)
            return
        # the main window shows the tool that runs, so its console and progress make sense
        if self.settings.chosen_audio_tool != c.AUTOMASHUP:
            # through the binder, so the Audio Tools panel lays AutoMashup's rows out
            self.ctx.binder.set_value("chosen_audio_tool", c.AUTOMASHUP)
        if self.settings.chosen_process_method != c.AUDIO_TOOLS:
            self._show_method(c.AUDIO_TOOLS)
        self.start_processing()
        if not self.is_processing():
            # the run did not start (the output folder is missing, a question was answered No): the
            # remix handed over is not left for a later run to write
            automashup_tool.STORE.set_pending(None)

    def _open_batch_ensemble(self) -> None:
        from uvr6.ui.dialogs.batch_ensemble import BatchEnsembleDialog

        panel: AudioToolsPanel = self.tools
        algorithm = str(self.settings.choose_algorithm)
        if algorithm == c.COMBINE_INPUTS:
            algorithm = c.AUDIO_AVERAGE
        dialog = BatchEnsembleDialog(self, plan=panel.batch_plan, default_algorithm=algorithm,
                                     start_dir=self.settings.lastDir or "",
                                     seed_files=panel.tool_inputs(c.MANUAL_ENSEMBLE))
        self.batch_ensemble_dialog = dialog
        try:
            if dialog.exec():
                panel.set_batch_plan(dialog.plan)
        finally:
            self.batch_ensemble_dialog = None
            dialog.deleteLater()

    # ------------------------------------------------------------------ models
    def _watch_model_dirs(self) -> None:
        self.watcher = QFileSystemWatcher(self)
        p = self.ctx.paths
        # every folder a model picker lists, the Audio Tools' own included (a model copied into the
        # MedleyVox folder through Open Model Folder shows at once, not at the next start)
        for folder in (p.vr_models_dir, p.mdx_models_dir, p.demucs_models_dir, p.demucs_newer_repo_dir, p.apollo_models_dir,
                       p.medleyvox_models_dir, p.universr_models_dir, p.audiosr_models_dir, p.historical_denoiser_models_dir,
                       p.midi_models_dir):
            self._watch_folder(folder)
        self._rescan_timer = QTimer(self)
        self._rescan_timer.setSingleShot(True)
        self._rescan_timer.setInterval(600)
        self._rescan_timer.timeout.connect(self.rescan_models)
        self.watcher.directoryChanged.connect(lambda _p: self._rescan_timer.start())

    def _watch_folder(self, folder: Path) -> None:
        """Watch a model folder that exists and is not watched yet (one made later is added when
        Open Model Folder creates it)."""
        def same(path) -> str:
            return os.path.normcase(os.path.abspath(str(path)))

        if folder.is_dir() and same(folder) not in {same(d) for d in self.watcher.directories()}:
            self.watcher.addPath(str(folder))

    def rescan_models(self) -> None:
        self.ctx.registry.reload_name_mappers()
        if self.ctx.registry.refresh():
            self.ctx.signals.models_changed.emit()

    def _on_models_changed(self, metadata_changed: bool = False) -> None:
        """The installed models changed (a download, a deletion, a rescan): resolve the families of the
        new ones and keep the rest. ``metadata_changed`` (a model's settings were edited) resolves everything again."""
        if metadata_changed:
            self.families.invalidate()
        else:
            self.families.prune()
        self._resolve_families()
        for panel in self.panel_by_workflow.values():
            panel.refresh_models()
        self._fill_secondary_candidates()

    def _resolve_families(self) -> None:
        """Resolve the family of every installed model off the GUI thread, then feed the pickers."""
        resolver = self.families
        registry = self.ctx.registry
        if not self._family_names:
            # the first fill: every installed model is listed at once, with a quick family from its folder
            # (listing needs no hashing), and the resolved families replace these when the job ends, so
            # the pickers are never empty at start
            from uvr6.models import families as F

            quick = {c.VR_ARCH_TYPE: F.family(F.VR, c.VR_ARCH_TYPE), c.MDX_ARCH_TYPE: F.family(F.MDX_NET, c.MDX_ARCH_TYPE),
                     c.DEMUCS_ARCH_TYPE: F.family(F.DEMUCS, c.DEMUCS_ARCH_TYPE)}
            # the last start's resolved list gives the right families at once for every
            # model whose file has not changed since
            last = _read_model_list_cache(self._model_list_cache_path())
            first = []
            for arch in quick:
                for model in registry.models(arch):
                    hit = last.get(_model_list_key(arch, model))
                    family, uses = hit if hit else (quick[arch], ())
                    first.append(ModelEntry(arch, model.display_name, family, uses, basename=model.basename))
            if first:
                self.separation.set_entries(first)

        def work():
            entries = []
            names = {}
            uses = {}
            keys = []
            for arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE):
                for model in registry.models(arch):
                    family = resolver.family(model)
                    use_cases = resolver.use_cases(model)
                    entries.append(ModelEntry(arch, model.display_name, family, use_cases, basename=model.basename))
                    names[(arch, model.display_name)] = family.name
                    uses[(arch, model.display_name)] = use_cases
                    keys.append(_model_list_key(arch, model))
            _write_model_list_cache(self._model_list_cache_path(), zip(keys, entries))
            return entries, names, uses

        def done(result):
            entries, names, uses = result
            self._family_names = names
            self._use_cases = uses
            self.separation.set_entries(entries)
            self.ensemble.set_families(names, uses)
            registry.save_cache()      # the hashes just computed survive a crash

        self._run_background(work, done)

    def _model_list_cache_path(self) -> Path:
        return Path(self.ctx.paths.user_data_dir) / "model_list_cache.json"

    def family_name(self, arch: str, name: str) -> str:
        """The user facing family of an installed model ("" until resolved)."""
        return self._family_names.get((arch, name), "")

    def use_cases_of(self, arch: str, name: str) -> tuple:
        """The curated use cases of an installed model (() until resolved, or when unknown)."""
        return getattr(self, "_use_cases", {}).get((arch, name), ())

    def _initial_model_info(self) -> None:
        self.separation.refresh_models()
        self.describe_apollo_model(self.tools, self.tools.model_combo.current_model(), quiet=True)
        self._fill_secondary_candidates()

    def _run_background(self, fn, on_done, on_fail=None) -> None:
        worker = FunctionWorker(fn, self, on_done=on_done, on_fail=on_fail)
        worker.finished.connect(self._reap_background)
        self._background.append(worker)
        worker.start()

    def _reap_background(self) -> None:
        self._background = [w for w in self._background if still_running(w)]

    def _mirror_console_progress(self) -> None:
        """An AutoMashup run's progress on the open Mashup Console too."""
        if self.automashup_window is None:
            return
        job = getattr(self.worker, "job", None)
        mashup = (self.is_processing() and not isinstance(job, SeparationJob)
                  and getattr(getattr(job, "settings", None), "chosen_audio_tool", None) == c.AUTOMASHUP)
        self.automashup_window.set_run_progress(self.progress.value() if mashup else None)

    def _set_progress(self, value: float) -> None:
        # the fraction too, so the fill keeps moving between whole percents
        self.progress.set_progress(value)
        if self._run_left is not None:
            self._run_left.progress(value, run_clock.elapsed(self._run_began), getattr(self.reporter, "total_steps", 1))
        self._mirror_console_progress()
        # a quarter, half and three quarters of the job (never every percent) go to the screen reader
        quarter = min(3, int(value) // 25)
        if self.is_processing() and quarter > self._announced_quarter and 0 < quarter < 4:
            self._announced_quarter = quarter
            self.announce(tr("{0} percent done").format(quarter * 25))

    # --- the time left of a run -------------------------------------------------------------------
    def _begin_time_left(self, job) -> None:
        from uvr6.inference.time_left import WORK_END, TimeLeft

        tool = None if isinstance(job, SeparationJob) else getattr(job, "tool", None)
        files = len(getattr(job, "input_paths", None) or ()) if tool is None else 1
        # these two tools' bars run to the end of the model's work, every other one keeps its last tenth for saving
        self._run_left = estimate = TimeLeft(1.0 if tool in (c.AUDIOSR_UPSCALE, c.AUDIO_TO_MIDI) else WORK_END, files)
        self._run_lengths_stop.set()            # a reading for the run before stops
        if files > 1:
            # the songs' lengths, so a long song after a short one is not taken for another short one. Off the
            # window's thread (headers only, but a sleeping drive or a network share can take seconds to answer);
            # until they come, and for a song that does not say, the estimate goes without
            stop = self._run_lengths_stop = threading.Event()
            paths, ranges = list(job.input_paths), dict(getattr(job, "ranges", None) or {})
            sample = float(job.settings.model_sample_mode_duration) if bool(job.settings.model_sample_mode) else None

            def arrived(seconds, estimate=estimate):
                if self._run_left is estimate and not stop.is_set():
                    estimate.set_audio(seconds)

            self._run_background(lambda: song_lengths(paths, ranges, sample, stop), arrived, lambda *_: None)
        self._run_began = run_clock.start()
        self._run_asked = False
        self._time_left_timer.start()
        self.time_left.end_card()
        self.time_left.set_seconds(None)     # no line until there is a number: a short run shows none

    def _tick_time_left(self) -> None:
        estimate, reporter = self._run_left, self.reporter
        if estimate is None or reporter is None:
            self._end_time_left()
            return
        asking = any(getattr(getattr(reporter, name, None), "is_asking", False) for name in ("conflict_prompt", "question_prompt"))
        if asking or self._run_asked:
            # the run waits for an answer: the time stands still, until the wait is off the run's clock
            self._run_asked = asking
            return
        seconds = estimate.shown(run_clock.elapsed(self._run_began))
        self.time_left.set_seconds(seconds)

    def _end_time_left(self) -> None:
        """The run ended, failed or was stopped: nothing is shown any more."""
        self._run_lengths_stop.set()
        self._run_left = None
        self._time_left_timer.stop()
        self.time_left.clear()

    def _job_context(self, process_method: str | None = None, ensemble: EnsembleSelection | None = None) -> JobContext:
        return JobContext(paths=self.ctx.paths, registry=self.ctx.registry, metadata=self.ctx.metadata,
                          process_method=process_method or self.settings.chosen_process_method,
                          ensemble=ensemble or EnsembleSelection())

    def describe_model_for_panel(self, panel, arch: str, name: str, quiet: bool = False) -> None:
        """Resolve a model's stems and family off the GUI thread, then update the panel."""
        if not name or name == c.CHOOSE_MODEL:
            panel.apply_model_info(None)
            return
        settings = self.settings.copy()
        ctx = self._job_context(c.VR_ARCH_PM if arch == c.VR_ARCH_TYPE else arch)

        def work():
            try:
                return read()
            except Exception:
                # the panel keeps what the model's family says (its Overlap, its page): the reason goes to the
                # log, so a user's Save Logs for Support names it (it was only a debug line before)
                log.warning("the details of the model %s could not be read", name, exc_info=True)
                raise

        def read():
            from uvr6.inference.model_data import ModelData

            md = ModelData(name, settings, ctx, arch, is_dry_check=True)
            info = {
                "status": md.model_status, "primary_stem": md.primary_stem, "is_mdx_c": md.is_mdx_c,
                "stems": list(md.mdx_model_stems) if arch == c.MDX_ARCH_TYPE else list(md.demucs_source_list),
                "stem_count": md.demucs_stem_count if arch == c.DEMUCS_ARCH_TYPE else md.mdx_stem_count,
                "custom_stems": [s for s in md.demucs_source_list] if md.is_custom_demucs else [],
                "hash": md.model_hash, "path": md.model_path, "known": md.model_data is not None,
                # a mono network or an upmixer: Process Left and Right Separately has nothing to do for it
                "stereo_network": md.is_stereo_network,
            }
            if arch == c.DEMUCS_ARCH_TYPE and md.model_status and not md.is_custom_demucs:
                info["stems"] = [s.capitalize() for s in md.demucs_source_list]
            return info

        def done(info):
            # a stale answer (the user moved on to another model) must not touch the panel
            if panel is self.separation and (self.separation.current_method() != ctx.process_method
                                             or self.separation.model_combo.current_model() != name):
                return
            panel.apply_model_info(info if info.get("status") or info.get("hash") else None)
            unknown = arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE) and info.get("hash") and not info.get("known")
            if panel is self.separation:
                # remembered for Start, which offers the setup again
                self._unknown_model = (arch, info["hash"], info["path"], name) if unknown else None
            if unknown and not quiet:
                self._offer_model_setup(arch, info["hash"], info["path"], name)

        self._run_background(work, done)

    def describe_apollo_model(self, panel, name: str, quiet: bool = False) -> None:
        if not name or name == c.CHOOSE_MODEL:
            panel.apply_model_info(None)
            return
        settings = self.settings.copy()
        paths, registry, metadata = self.ctx.paths, self.ctx.registry, self.ctx.metadata

        def work():
            from uvr6.inference.apollo_model_data import ApolloModelData

            md = ApolloModelData(name, settings, paths, registry, metadata, is_dry_check=True)
            return {"status": md.model_status, "found": md.is_model_found, "hash": md.model_hash,
                    "path": str(md.model_path), "known": md.model_params is not None}

        def done(info):
            # a stale answer (the user moved on to another model or tool) must not touch the panel
            # nor raise a question over whatever they are doing now
            combo = getattr(panel, "model_combo", None)
            if combo is not None and combo.current_model() != name:
                return
            panel.apply_model_info(info)
            if info["found"] and not info["known"] and not quiet:
                self._offer_model_setup(c.APOLLO_TYPE, info["hash"], info["path"], name)

        self._run_background(work, done)

    def _offer_model_setup(self, arch: str, model_hash: str, model_path: str, name: str) -> None:
        if self.is_processing():
            return
        answer = QMessageBox.question(self, tr(S.UNRECOGNIZED_MODEL[0]), f'"{name}"{tr(S.UNRECOGNIZED_MODEL[1])}',
                                      QMessageBox.Yes | QMessageBox.No)
        if answer == QMessageBox.Yes:
            self._open_model_config(arch, model_hash, model_path)

    def _open_model_config(self, arch: str, model_hash: str, model_path: str, found: dict | None = None) -> None:
        from uvr6.ui.dialogs.model_config import ModelConfigDialog

        dialog = ModelConfigDialog(self.ctx, arch, model_hash, model_path, found, self)
        try:
            saved = bool(dialog.exec() and dialog.result_params)
        finally:
            dialog.deleteLater()
        if saved:
            self.notify(tr("Saved settings for {0}.").format(os.path.basename(model_path)))
            # through the signal: this window re-resolves its families, and the Installed Models page
            # shows the settings file that was just written
            self.ctx.signals.metadata_changed.emit()
            self._initial_model_info()

    def _panel_arch(self, panel) -> str:
        if panel.process_method == c.VR_ARCH_PM:
            return c.VR_ARCH_TYPE
        if panel.process_method == c.AUDIO_TOOLS:
            # the tool with a model picker decides the folder (MedleyVox beside Apollo)
            if panel.current_tool == c.MEDLEYVOX_SEPARATE:
                return c.MEDLEYVOX_TYPE
            if panel.current_tool == c.HISTORICAL_DENOISE:
                return c.HISTORICAL_DENOISER_TYPE
            if panel.current_tool == c.UNIVERSR_UPSCALE:
                return c.UNIVERSR_TYPE
            if panel.current_tool == c.AUDIOSR_UPSCALE:
                return c.AUDIOSR_TYPE
            if panel.current_tool == c.AUDIO_TO_MIDI:
                return c.MIDI_TYPE
            return c.APOLLO_TYPE
        return panel.process_method

    def _model_action(self, panel, action: str) -> None:
        arch = self._panel_arch(panel)
        if action == c.OPEN_MODELS_FOLDER:
            folder = getattr(self.ctx.paths, ARCH_FOLDERS[arch])
            folder.mkdir(parents=True, exist_ok=True)
            self._watch_folder(folder)
            open_path(folder)
        elif action == c.INSTALL_NEW_MODEL:
            self.open_install_model(arch)
        elif action == c.CHANGE_A_MODEL_DEFAULT:
            self._edit_model_config(arch, panel.model_combo.current_model())
        elif action == c.MANAGE_MODELS:
            self.open_installed_models(arch, panel.model_combo.current_model())
        elif action == c.DOWNLOAD_MORE:
            # from an Audio Tool, the Download Center opens on that tool's models
            self._open_download_center(arch if panel.process_method == c.AUDIO_TOOLS else "")

    def _gated_model_chosen(self, panel, name: str) -> None:
        """A grayed out model of a tool's list was chosen (its makers ask for a sign-in, UVR can't
        download it): the window that says how to get it, with its page and Install Model."""
        from uvr6.ui.dialogs import gated_model

        entry = panel.gated_entry(name) if hasattr(panel, "gated_entry") else None
        if entry is None:
            return
        self.gated_dialog = gated_model.open_for(
            self.ctx, entry, self, on_install=lambda e: self.open_install_model(e.meta.gated_arch or e.arch),
            previous=getattr(self, "gated_dialog", None))

    def open_install_model(self, arch: str | None = None) -> None:
        """The Install Model window (one at a time), favouring ``arch`` when a checkpoint could be
        more than one thing. A finished install rescans and the lists follow. For the MIDI folder it
        opens on its Manual tab: the MIDI models (MuScriptor Small, Medium and Large) can only come from
        a file the user downloaded (their makers ask for a sign-in, so UVR can't fetch them)."""
        from uvr6.ui.dialogs.install_model import SOURCE_MANUAL, InstallModelDialog

        if self.install_dialog is None:
            self.install_dialog = InstallModelDialog(self.ctx, arch, self)
            self.install_dialog.installed.connect(lambda _arch, _path: self.rescan_models())
            self.install_dialog.error_logged.connect(self._log_error_text)
            self.install_dialog.finished.connect(self._install_dialog_closed)
        else:
            self.install_dialog.arch_hint = arch
        dialog = self.install_dialog
        if arch == c.MIDI_TYPE and not (dialog.is_installing() or dialog.hf_page.is_busy()):
            dialog.show_source(SOURCE_MANUAL)
        self.focus_return.opening(self.install_dialog)
        self.install_dialog.show()
        self.install_dialog.raise_()
        self.install_dialog.activateWindow()

    def _install_dialog_closed(self) -> None:
        dialog, self.install_dialog = self.install_dialog, None
        if dialog is not None:
            dialog.deleteLater()

    def _log_error_text(self, text: str) -> None:
        """A failure outside a run (an install that did not load) goes to the Error Log like any other."""
        self.last_error_text = text
        self._write_error_log()
        if self.settings_dialog is not None:
            self.settings_dialog.set_error_text(self.last_error_text)

    def open_installed_models(self, arch: str | None = None, name: str | None = None) -> None:
        """The Installed Models page of the Settings Guide, on the chosen model when there is one."""
        from uvr6.ui.pages import PAGE_MODELS

        self.open_settings(PAGE_MODELS)
        if arch and name and name != c.CHOOSE_MODEL and self.settings_dialog is not None:
            model = self.ctx.registry.find(arch, name)
            if model is not None:
                self.settings_dialog.models.select(arch, model.model_name)

    def _edit_model_config(self, arch: str, name: str) -> None:
        if self.is_busy():
            # a process reads a model's saved settings when it reaches the model: they wait for it
            QMessageBox.warning(self, tr("Edit Model Config"), tr(S.SET_TO_ANY_PROCESS_ERROR[1]))
            return
        if arch == c.DEMUCS_ARCH_TYPE or not name or name == c.CHOOSE_MODEL:
            QMessageBox.information(self, tr("Edit Model Config"), tr("Please choose a VR, MDX-Net or Apollo model first. "
                                                                      "Demucs models have no settings to edit."))
            return
        path = self.ctx.registry.resolve_path(arch, name)
        if not path.is_file():
            QMessageBox.warning(self, tr("Edit Model Config"), tr("UVR could not find {0} in the models folder. "
                                                                  "It may have been moved, renamed or deleted.").format(name))
            return
        digest = self.ctx.registry.hash_of(path)
        found = self.ctx.metadata.lookup(arch, digest)
        self._open_model_config(arch, digest, str(path), found)

    def _fill_ensemble_models(self, stem_pair: str) -> None:
        settings = self.settings.copy()
        ensemble = EnsembleSelection(main_stem=stem_pair)
        ctx = self._job_context(c.ENSEMBLE_MODE, ensemble)

        def work():
            from uvr6.inference import chain

            if stem_pair in (c.FOUR_STEM_ENSEMBLE, c.MULTI_STEM_ENSEMBLE):
                return chain.model_list(settings, ctx, c.PRIMARY_STEM, c.SECONDARY_STEM,
                                        is_4_stem_check=True, is_multi_stem=stem_pair == c.MULTI_STEM_ENSEMBLE)
            primary, _, secondary = stem_pair.partition("/")
            return chain.model_list(settings, ctx, primary, secondary)

        panel: EnsemblePanel = self.ensemble
        self._run_background(work, lambda tags: panel.set_eligible_models(stem_pair, [t for t in tags if t]))

    def _fill_secondary_candidates(self, now: bool = False) -> None:
        """The model lists of the Settings Guide's model pages, on a worker, or ``now`` on this thread (behind
        the splash, prepare_settings_guide)."""
        if self.settings_dialog is None:
            return
        settings = self.settings.copy()
        ctx = self._job_context()
        resolver = self.families

        def work():
            from uvr6.inference import chain

            models = chain.all_model_data(settings, ctx)
            out = {
                "voc_inst": chain.model_list(settings, ctx, c.VOCAL_STEM, c.INST_STEM, stem_check=models),
                "other": chain.model_list(settings, ctx, c.OTHER_STEM, c.NO_OTHER_STEM, stem_check=models),
                "bass": chain.model_list(settings, ctx, c.BASS_STEM, c.NO_BASS_STEM, stem_check=models),
                "drums": chain.model_list(settings, ctx, c.DRUM_STEM, c.NO_DRUM_STEM, stem_check=models),
                "pre_proc": chain.model_list(settings, ctx, c.VOCAL_STEM, c.INST_STEM, is_no_demucs=True, stem_check=models),
                "splitters": chain.karaoke_models(settings, ctx),
            }
            # each model's network tag, so the Settings Guide's model boxes read as the Separation list
            # (the models with their architecture tags)
            families = {}
            for arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE):
                for model in resolver.registry.models(arch):
                    try:
                        families[model.ensemble_tag] = resolver.family(model).badge
                    except Exception:  # noqa: BLE001 (a model that cannot be read shows its folder's network)
                        pass
            out["families"] = families
            return out

        def done(result):
            if self.settings_dialog is not None:
                self.settings_dialog.set_secondary_candidates(result)
                self._secondary_ready = True

        if now:
            try:
                done(work())
            except Exception:  # noqa: BLE001 (the guide's first open asks for them again on a worker)
                log.exception("the Settings Guide's model lists could not be made behind the splash")
            return
        self._run_background(work, done)

    def _warm_dsp_beside_job(self, job=None) -> None:
        """The one time costs of the STFT path (librosa's spectrum module, scipy's signal module, numba's
        compiled overlap add) are paid on a thread of their own beside the first job, while that job
        loads its model, instead of inside its first spectral stage.

        Nothing runs behind an idle window: these imports hold the interpreter for over a second,
        and on a slow machine every click would wait its turn for longer. A job that goes
        to a child process (DirectML) pays there, and a second call returns at once."""
        from uvr6.audio import spec_utils

        if spec_utils._dsp_warm or getattr(self, "_dsp_warming", None) is not None:
            return
        try:
            from uvr6.inference import child_job

            if job is not None and child_job.wants_child(job.settings):
                return
        except Exception:  # noqa: BLE001 (a job the question cannot be asked of: warm here)
            pass

        def work():
            try:
                spec_utils.warm_dsp()
            except Exception as error:  # noqa: BLE001
                # a warm up is never needed: the first file pays the cost instead. An old librosa or resampy
                # that still imports pkg_resources fails here first, so the log
                # names the cure, and the job goes on
                log.warning("the DSP warm up could not run (%s). If it names pkg_resources, update librosa and "
                            "resampy: pip install -U \"librosa>=0.10.2\" \"resampy>=0.4.3\"", error)
            finally:
                self._dsp_warming = None

        import threading

        thread = threading.Thread(target=work, name="uvr-warm-dsp", daemon=True)
        self._dsp_warming = thread
        thread.start()

    def _warm_installer(self, then=None) -> None:
        """The model installer's import (its community kind catalog loads every variant module, about
        300 ms) is paid on a worker when the Settings Guide is asked for (its Download Center
        and Installed Models pages need it, and Install Model is opened from there), never
        behind the idle window (see
        ``_warm_dsp_beside_job``). Install Model opened straight from the main window before the Settings
        Guide was ever shown pays it at its own first show, once. ``then`` is called when the import is in."""
        import importlib

        if "uvr6.models.installer" in sys.modules:
            if then is not None:
                then()
            return
        waiting = getattr(self, "_installer_waiting", None)
        if waiting is not None:
            if then is not None:
                waiting.append(then)        # the import is on its way: one window, once it is in
            return
        self._installer_waiting = [then] if then is not None else []

        def work():
            importlib.import_module("uvr6.models.installer")
            return True

        def done(_result=None):
            calls, self._installer_waiting = self._installer_waiting or [], None
            for call in calls[-1:]:         # two quick clicks open one window
                call()

        self._run_background(work, done, lambda _message: done())

    # ------------------------------------------------------------------ devices and online data
    def _probe_devices(self) -> None:
        settings = self.settings

        def work():
            from uvr6.inference import device as devices
            from uvr6.inference import performance

            available = devices.is_gpu_available()
            gpu = None
            if available:
                probe = settings.copy()
                probe.is_gpu_conversion = True
                gpu = performance.detect_device(probe)
                if not gpu.is_gpu:
                    gpu = None
            return {"available": available, "devices": devices.list_gpu_devices(), "describe": devices.describe(),
                    "gpu": gpu, "line": devices.start_line(settings.device_set, bool(settings.is_use_directml)),
                    "old_windows": devices.old_windows()}

        def done(info):
            self.ctx.is_gpu_available = bool(info["available"])
            self.ctx.gpu_device_info = info.get("gpu")
            self.run_options.set_gpu_available(self.ctx.is_gpu_available)
            for panel in self.panel_by_workflow.values():
                gpu = getattr(panel, "gpu_check", None)
                if gpu is not None:
                    gpu.setEnabled(bool(self.ctx.is_gpu_available))
            if self.settings_dialog is not None:
                self.settings_dialog.set_devices(info["devices"], info["describe"])
            self._device_info = info
            self.separation.on_profile_changed()
            log.info("devices: %s", info["describe"])
            self._say_card(*info.get("line", ("", "")))
            if info.get("old_windows"):
                self._update_later(self.OLD_WINDOWS_AFTER_MS, lambda: self._tell_old_windows(info["old_windows"]))
            # the inference libraries are in now: their objects join the frozen startup set, so the
            # collections at a job's end never walk them (uvr6.app.freeze_startup_objects)
            from uvr6.app import freeze_startup_objects

            QTimer.singleShot(0, freeze_startup_objects)

        self._run_background(work, done)

    def _look_for_card(self) -> None:
        """Another graphics card was chosen in the Settings Guide: the console's corner names that one."""
        from uvr6.inference import device as devices

        settings = self.settings.copy()

        def done(line):
            found = line[0] == devices.CARD_FOUND_TEXT
            self.time_left.set_card(line[0] if found else "", line[1] if found else "")

        self._run_background(lambda: devices.start_line(settings.device_set, bool(settings.is_use_directml)), done)

    def _say_card(self, text: str, name: str = "") -> None:
        """The graphics card UVR found stands in the console's corner for a few seconds, and on a Mac so
        does "No GPU found" when there is none. A Windows that is too old, or a card this build cannot use, is a
        console line instead, because it says what helps. A run that is on already has the window for itself,
        so nothing is said then."""
        from uvr6.inference.device import CARD_FOUND_TEXT, NO_CARD_TEXT
        from uvr6.ui.widgets.time_left import NO_CARD_TEXT as NO_CARD_CORNER_TEXT

        if not text or getattr(self, "_card_said", False):
            return
        self._card_said = True
        if self.is_processing():
            return
        if text == CARD_FOUND_TEXT:
            self.time_left.set_card(text, name)
        elif text == NO_CARD_TEXT and c.IS_MACOS:
            # a Mac with no card has nothing to read about: the corner says it where the card's name
            # would stand, and the console stays for the run. Windows keeps the console line until
            # v6.0.4, so its v6.0.3 behaves as it was tested
            self.time_left.set_card(NO_CARD_CORNER_TEXT)
        else:
            # the other two lines (a Windows too old, a card this build cannot use) say what helps, so
            # they stay in the console where they can be read and scrolled back to
            self.console_note(tr(text).format(name))

    OLD_WINDOWS_AFTER_MS = 1500     # once the window has settled
    OLD_WINDOWS_RETRY_MS = 5000     # a run, a menu or another box was up: a little later
    OLD_WINDOWS_TRIES = 720

    def _tell_old_windows(self, release: str, tries: int = 0) -> None:
        """At every start on a Windows too old for DirectML, a box says why UVR can't use the graphics card and
        what helps, until the user ticks Don't show this again. It waits as _offer_must_wait says."""
        try:
            self.isVisible()
        except RuntimeError:
            return                  # the window is gone
        if bool(self.settings.is_old_windows_told):
            return
        if self._offer_must_wait():
            if tries < self.OLD_WINDOWS_TRIES:
                self._update_later(self.OLD_WINDOWS_RETRY_MS, lambda: self._tell_old_windows(release, tries + 1))
            return
        from uvr6.ui.dialogs import old_windows

        self._update_asking = True      # the other boxes at start wait for this one
        try:
            box, never = old_windows.notice(self, release)
            box.exec()
        finally:
            self._update_asking = False
        if never.isChecked():
            self.ctx.binder.set_value("is_old_windows_told", True)

    def _detect_chosen_device(self) -> None:
        """GPU Device or DirectML changed: the device the next run will use is detected again (on a
        worker), so the profile's notes and locks describe that card, not the one found at launch.
        Before the launch probe has answered there is nothing to do: it reads the settings itself."""
        if self._device_info is None or not getattr(self.ctx, "is_gpu_available", False):
            return
        self._device_serial = getattr(self, "_device_serial", 0) + 1
        serial = self._device_serial
        probe = self.settings.copy()
        probe.is_gpu_conversion = True

        def work():
            from uvr6.inference import performance

            gpu = performance.detect_device(probe)
            return gpu if gpu.is_gpu else None

        def done(gpu):
            if serial != self._device_serial:
                return          # the choice changed again meanwhile: the later answer decides
            self.ctx.gpu_device_info = gpu
            self.separation.on_profile_changed()
            pages = getattr(self.settings_dialog, "_pages", None) or {}
            general = pages.get("general")
            if general is not None and hasattr(general, "refresh_profile_status"):
                general.refresh_profile_status()

        self._run_background(work, done)

    def on_online_state(self, is_online: bool) -> None:
        """Called by the app once the connectivity probe answers."""
        self.ctx.is_online = is_online
        self.ctx.signals.online_state_changed.emit(is_online)
        if not is_online:
            return
        self._start_daily_count()
        paths, metadata, registry = self.ctx.paths, self.ctx.metadata, self.ctx.registry
        auto_update = bool(self.settings.is_auto_update_model_params)

        def work():
            import urllib.request

            from uvr6 import tls
            from uvr6.models.catalog import refresh_model_tables

            tls.install()

            from uvr6 import update_check

            bulletin = update_check.fetch_bulletin()
            if not bulletin:
                log.info("bulletin unavailable")
            update = None
            try:
                update = update_check.check()
            except update_check.UpdateCheckError as e:
                log.info("update check: %s", e)
            try:
                from uvr6 import app_update
                from uvr6.version import VERSION

                app_update.clean_downloads(app_update.downloads_folder(paths.user_data_dir), VERSION)
            except Exception as e:  # noqa: BLE001 (an old patch left over is no reason to stop)
                log.info("old update downloads left: %s", e)
            tables = refresh_model_tables(paths, metadata) if auto_update else {"ok": False, "updated": {}, "errors": {}}
            return {"bulletin": bulletin, "tables": tables, "update": update}

        def done(result):
            self._bulletin = result["bulletin"]
            self._update_found(result.get("update"), announce=True)
            if self.help_window is not None:
                self.help_window.set_bulletin(self._bulletin)
            if result["tables"].get("updated"):
                registry.reload_name_mappers()
                if registry.refresh():
                    self.ctx.signals.models_changed.emit()
                log.info("model tables refreshed: %s", ", ".join(result["tables"]["updated"]))

        self._run_background(work, done)

    def _start_daily_count(self) -> None:
        """The anonymous daily count (uvr6/daily_count.py): once a day an installed UVR adds one to a public
        count on GitHub, with nothing about the user. Off with Count this copy."""
        try:
            from uvr6 import daily_count

            settings = self.settings
            daily_count.start(self.ctx.paths.user_data_dir, lambda: bool(settings.is_daily_count))
        except Exception as e:  # noqa: BLE001 (a count, never an error of its own)
            log.info("the daily count did not start: %s", e)

    # ------------------------------------------------------------------ application updates
    UPDATE_OFFER_DELAY_MS = 5000                    # the box at start comes once the window has settled, after the
                                                    # UVR5 question and the crash question had their turn
    UPDATE_OFFER_RETRY_MS = 5000                    # and waits while a run, a remix or another box is up
    UPDATE_OFFER_TRIES = 720                        # an hour of waiting, then the next start offers it
    AUTO_ASK_AFTER_MS = 90_000                      # Update UVR Automatically is asked about a minute and a half
                                                    # after the start, once, when nothing runs
    AUTO_ASK_RETRY_MS = 5000
    AUTO_ASK_TRIES = 720

    def _auto_update_active(self) -> bool:
        """Update UVR Automatically acts only once the user said yes to it: on by default, but nothing
        downloads or installs by itself before the question at start (or a click on the box) was answered."""
        return bool(self.settings.is_auto_update_app) and bool(self.settings.is_auto_update_asked)

    def _update_found(self, notice, announce: bool = False) -> None:
        """What the update notice offers. A newer UVR is said on the console once a session, with
        Verbose Mode on or off (UVR5 wrote the same line at every start). At the start (announce):
        with Update UVR Automatically on (and said yes to), the patch downloads in the background and
        installs as UVR closes, otherwise the Update Found box offers it, at every start until UVR is
        updated."""
        self._update_notice = notice
        if notice is None or not announce or self._update_announced:
            return
        self._update_announced = True
        from uvr6.inference import messages

        if self._auto_update_active() and self._can_install_update(notice) and not self._update_needs_rights():
            self._download_in_background(notice)
            return
        self.console_note(messages.NEW_UPDATE_FOUND_TEXT(notice.version).strip("\n"))
        self._update_later(self.UPDATE_OFFER_DELAY_MS, lambda: self._offer_update_at_start(notice))

    def _update_later(self, ms: int, call) -> None:
        """A timer of the window's own: it ends with the window, and a call never outlives it."""
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(call)
        timer.timeout.connect(timer.deleteLater)
        timer.start(ms)

    def _auto_update_changed(self, on: bool) -> None:
        """Update UVR Automatically ticked during a session: an update already found starts downloading now.
        Unticked: nothing installs as UVR closes, and a download in the background stops (what it has
        downloaded stays for the next time)."""
        from uvr6 import app_update

        if on == self._auto_update_on:
            return                  # the same value again (a saved setting loaded, a reset): nothing to do
        self._auto_update_on = on
        if not on:
            if self._auto_pending:
                app_update.cancel_install_at_close()    # one the user chose (Later, Keep Working) stays
                self._auto_pending = False
                self._refresh_update_button()
            held, self._background_update = self._background_update, None
            if held is not None:
                held[0].stop()
            return
        notice = self._update_notice
        if (notice is None or app_update.pending_at_close() is not None or not self._can_install_update(notice)
                or self._update_needs_rights()):
            return
        self._download_in_background(notice)

    @staticmethod
    def _update_needs_rights() -> bool:
        """An install for every user needs administrator rights: never asked for silently, so such an
        install gets the box instead of the background update."""
        from uvr6 import app_update

        try:
            return app_update.needs_rights(app_update.install_folder())
        except Exception:  # noqa: BLE001 (when in doubt, ask the user)
            return True

    def _download_in_background(self, notice) -> bool:
        """Update UVR Automatically: the patch downloads on a thread of its own, with no window. Once it is
        checked, it waits for UVR to close (uvr6.app_update.install_at_close). Not while another download
        of the patch runs (the update window's, or this one's): two would write the same file."""
        from uvr6 import app_update
        from uvr6.inference import messages
        from uvr6.ui.dialogs.update_download import _RUNNING, PatchWorker

        if self._background_update is not None or any(old.is_running() for old in list(_RUNNING)):
            return False
        self.console_note(messages.UPDATE_DOWNLOADING_TEXT(notice.version))
        worker = PatchWorker(notice.patch, app_update.downloads_folder(self.ctx.paths.user_data_dir))
        worker.finished_ok.connect(self._background_update_ready)
        worker.failed.connect(self._background_update_failed)
        self._background_update = (worker, notice)
        worker.start()
        return True

    @Slot(str)
    def _background_update_ready(self, path: str) -> None:
        held = getattr(self, "_background_update", None)
        if held is None or self.sender() is not held[0]:
            return
        self._background_update = None
        notice = held[1]
        if not self._auto_update_active():
            return                  # unticked while it downloaded: nothing installs by itself
        self._install_later(path, notice.patch)
        self._auto_pending = True

    @Slot(str, str)
    def _background_update_failed(self, kind: str, message: str) -> None:
        held = getattr(self, "_background_update", None)
        if held is None or self.sender() is not held[0]:
            return
        self._background_update = None
        if kind == "cancelled":
            return                  # Check for Updates' window took the download over
        from uvr6.inference import messages

        log.info("background update download stopped (%s): %s", kind, message)
        self.console_note(messages.UPDATE_DOWNLOAD_FAILED_TEXT(held[1].version))

    def _offer_must_wait(self) -> bool:
        """A box of its own at start (the Update Found box, the Update UVR Automatically question) waits
        while a run or a remix goes on, while another box, a menu, the Bring Over from UVR5 window or the
        crash question is up or still to come, while the update downloads in its window, and while the
        window is minimized."""
        from PySide6.QtWidgets import QApplication

        from uvr6.ui.dialogs.update_download import _RUNNING

        dialog = getattr(self, "update_dialog", None)
        try:
            downloading = dialog is not None and dialog.isVisible()
        except RuntimeError:
            downloading = False     # closed and deleted
        return bool(self._update_asking or self.is_busy() or QApplication.activeModalWidget() is not None
                    or QApplication.activePopupWidget() is not None or self.uvr5_import_window is not None
                    or self.__dict__.get("_crash_pending") or self.__dict__.get("_uvr5_search_pending")
                    or downloading or any(worker.is_running() for worker in list(_RUNNING))
                    or not self.isVisible() or self.isMinimized())

    def _offer_update_at_start(self, notice, tries: int = 0) -> None:
        """The Update Found box at start, after the window has settled, at every start until UVR is
        updated (Not Now asks again next time). It waits as _offer_must_wait says."""
        try:
            self.isVisible()
        except RuntimeError:
            return                  # the window is gone
        if self._auto_update_active() and self._can_install_update(notice) and not self._update_needs_rights():
            return                  # ticked since: the update downloads in the background instead
        from uvr6 import app_update

        if app_update.pending_at_close() is not None:
            return                  # downloaded already (Later, Keep Working): Restart to Update is offered
        if self._offer_must_wait():
            if tries < self.UPDATE_OFFER_TRIES:
                self._update_later(self.UPDATE_OFFER_RETRY_MS, lambda: self._offer_update_at_start(notice, tries + 1))
            return
        self._update_asking = True
        try:
            self._present_update(notice, self)
        finally:
            self._update_asking = False

    def offer_auto_update_question_soon(self) -> None:
        """The application's start: Update UVR Automatically is on by default, but UVR asks first. About a
        minute and a half after the start, when nothing runs, a box asks whether UVR may update itself.
        Yes keeps it on, No turns it off, and a box closed without an answer asks again at the next start.
        Only a copy that can update itself silently asks: the installed Windows build, installed for this
        user. A click on the box in the Settings Guide is an answer too."""
        if self._auto_update_question_due():
            self._update_later(self.AUTO_ASK_AFTER_MS, self._ask_auto_update)

    def _auto_update_question_due(self) -> bool:
        if bool(self.settings.is_auto_update_asked) or not bool(self.settings.is_auto_update_app):
            return False            # answered, or unticked: the user chose
        if sys.platform != "win32":
            return False            # a Mac or Linux UVR is updated from its download page: nothing to ask
        from uvr6 import app_update

        try:
            if app_update.install_folder() is None:
                return False        # run from the source, or not the Windows build
        except Exception:  # noqa: BLE001 (when in doubt, no question)
            return False
        return not self._update_needs_rights()

    def _ask_auto_update(self, tries: int = 0) -> None:
        try:
            self.isVisible()
        except RuntimeError:
            return                  # the window is gone
        if not self._auto_update_question_due():
            return                  # answered or unticked meanwhile
        if self._offer_must_wait():
            if tries < self.AUTO_ASK_TRIES:
                self._update_later(self.AUTO_ASK_RETRY_MS, lambda: self._ask_auto_update(tries + 1))
            return
        self._update_asking = True
        try:
            answer = self._auto_update_choice(self)
        finally:
            self._update_asking = False
        if answer is None:
            return                  # closed without an answer: asked again at the next start
        log.info("Update UVR Automatically: the user said %s", "yes" if answer else "no")
        self.ctx.binder.set_values({"is_auto_update_app": answer, "is_auto_update_asked": True})

    def _auto_update_choice(self, parent) -> bool | None:
        """The question: True for Yes, False for No, None when the box was closed without an answer."""
        box = QMessageBox(QMessageBox.Question, tr("Update UVR Automatically"),
                          tr("Would you like UVR to keep itself up to date?\n\nWhen a new version comes out, UVR "
                             "downloads it in the background and installs it when you close UVR. Nothing changes "
                             "while you're working, and your settings and models stay as they are.\n\nYou can "
                             "change this any time with Update UVR automatically on the General page of the "
                             "Settings Guide."),
                          QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, parent)
        box.setTextFormat(Qt.PlainText)
        box.setDefaultButton(QMessageBox.Yes)
        later = box.button(QMessageBox.Cancel)
        later.hide()                # Escape and the close button: no answer, asked again next time
        box.setEscapeButton(later)
        box.exec()
        clicked = box.clickedButton()
        if clicked is box.button(QMessageBox.Yes):
            return True
        if clicked is box.button(QMessageBox.No):
            return False
        return None

    def _present_update(self, notice, parent) -> None:
        """The Update Found box: Download and Install (this copy can update itself), else open the
        download page."""
        if self._can_install_update(notice):
            text = tr("Ultimate Vocal Remover {version} is available!\n\nWould you like to download and install it now?").format(
                version=notice.version)
            if notice.message:
                text = notice.message + "\n\n" + text
            choice = self._update_choice(parent, text)
            if choice == "install":
                self.download_update(notice, parent)
            elif choice == "page":
                from PySide6.QtGui import QDesktopServices

                QDesktopServices.openUrl(QUrl(notice.page))
            return
        text = tr("Ultimate Vocal Remover {version} is available!\n\nWould you like to open the download page?").format(
            version=notice.version)
        if notice.message:
            text = notice.message + "\n\n" + text
        answer = QMessageBox.question(parent, tr(S.UPDATE_FOUND_TEXT), text, QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if answer == QMessageBox.Yes:
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl(notice.page))

    def check_for_updates(self) -> None:
        """Check for Updates on the General page: the notice is read now and the answer comes in a
        box. An update with a patch for this build is downloaded and installed here on the user's yes
        (download_update), any other opens its download page in the browser. While an update waits for UVR's
        close the button reads Restart to Update, and does that. While one downloads behind its window (Keep
        Working), the window comes back."""
        from uvr6 import app_update

        if app_update.pending_at_close() is not None:
            self.restart_to_update()
            return
        old = getattr(self, "update_dialog", None)
        try:
            if old is not None and old.state == "background":
                old.show_again()
                return
        except RuntimeError:
            pass                    # closed and deleted
        if self._update_asking:
            return
        self._update_asking = True

        def over():
            dialog = self.settings_dialog
            return dialog if dialog is not None and dialog.isVisible() else self

        def work():
            from uvr6 import update_check

            return update_check.check()

        def done(notice):
            self._update_asking = False
            self._update_found(notice)
            if notice is None:
                QMessageBox.information(over(), tr(S.CHECK_FOR_UPDATES_TEXT), tr("You have the latest version of UVR!"))
                return
            self._present_update(notice, over())

        def fail(_message):
            self._update_asking = False
            QMessageBox.warning(over(), tr(S.CHECK_FOR_UPDATES_TEXT),
                                tr("UVR could not check for updates. Please check your internet connection and try again."))

        self._run_background(work, done, fail)

    @staticmethod
    def _can_install_update(notice) -> bool:
        """Whether this copy can download and install the update itself: the installed Windows build, with a
        patch for it in the notice."""
        from uvr6 import app_update

        return getattr(notice, "patch", None) is not None and app_update.install_folder() is not None

    def _update_choice(self, parent, text: str) -> str:
        """Download and Install, Open Download Page or Not Now: "install", "page" or ""."""
        box = QMessageBox(QMessageBox.Information, tr(S.UPDATE_FOUND_TEXT), text, QMessageBox.NoButton, parent)
        box.setTextFormat(Qt.PlainText)          # the notice's message is shown as written, never as a page
        install = box.addButton(tr("Download and Install"), QMessageBox.AcceptRole)
        page = box.addButton(tr("Open Download Page"), QMessageBox.ActionRole)
        later = box.addButton(tr("Not Now"), QMessageBox.RejectRole)
        box.setDefaultButton(install)
        box.setEscapeButton(later)
        box.exec()
        clicked = box.clickedButton()
        return "install" if clicked is install else "page" if clicked is page else ""

    def download_update(self, notice, parent=None) -> None:
        """The window that downloads the patch with a progress bar, then Restart to Update or Later. Keep Working
        hides it while the download goes on."""
        from uvr6 import app_update
        from uvr6.ui.dialogs.update_download import UpdateDownloadDialog

        old = getattr(self, "update_dialog", None)
        try:
            if old is not None and old.state == "background":
                old.show_again()
                return
            if old is not None and old.isVisible():
                old.raise_()
                old.activateWindow()
                return
        except RuntimeError:
            pass                    # closed and deleted
        dialog = UpdateDownloadDialog(notice.patch, app_update.downloads_folder(self.ctx.paths.user_data_dir),
                                      notice.page, install=self._restart_with_update, blocker=self.close_blocker,
                                      parent=parent or self, later=self._install_later, said=self.console_note)
        dialog.setAttribute(Qt.WA_DeleteOnClose, True)
        self.update_dialog = dialog
        dialog.start()
        dialog.open()

    def install_update(self, path, offer=None) -> None:
        """Starts the downloaded patch for this install (checked again first), then closes UVR. The patch
        installer changes the files and its last page opens UVR again. Raises OSError when the patch can't
        be started (UVR stays open). The caller asked close_blocker first."""
        from uvr6 import app_update

        folder = app_update.install_folder()
        if folder is None:
            raise OSError(tr("This copy of UVR is not an installed one."))
        app_update.start_patch(path, folder, offer)
        app_update.cancel_install_at_close()        # installed now, not a second time as UVR closes
        self._auto_pending = False
        self._refresh_update_button()
        log.info("update: started %s for %s", path, folder)
        QTimer.singleShot(0, self._close_for_update)

    def _close_for_update(self) -> None:
        """UVR closes as at any close (settings kept, the splash's picture kept), so the patch can install. A
        close that was refused keeps the update for a later close, without opening UVR again then."""
        from uvr6 import app_update

        if not self.close():
            waiting = app_update.pending_at_close()
            if waiting is not None and app_update.relaunch_at_close():
                app_update.install_at_close(*waiting)

    # ------------------------------------------------------------------ Restart to Update
    def _update_parent(self):
        dialog = self.settings_dialog
        try:
            return dialog if dialog is not None and dialog.isVisible() else self
        except RuntimeError:
            return self

    def restart_to_update(self) -> None:
        """Restart to Update, the Settings Guide's Check for Updates while an update waits for UVR's close: UVR
        closes, the update installs and UVR opens again. Whatever keeps UVR open is said first."""
        from uvr6 import app_update

        waiting = app_update.pending_at_close()
        if waiting is None:
            self._refresh_update_button()
            return
        parent = self._update_parent()
        blocked = self.close_blocker()
        if blocked:
            QMessageBox.information(parent, blocked[0], blocked[1] + "\n\n" + tr("Then press Restart to Update."))
            return
        try:
            self._restart_with_update(*waiting)
        except OSError as e:
            log.warning("Restart to Update could not start the update: %s", e)
            if not Path(waiting[0]).is_file():
                app_update.cancel_install_at_close()    # deleted as changed: Check for Updates downloads it again
                self._auto_pending = False
                self._refresh_update_button()
            QMessageBox.warning(parent, tr(S.RESTART_TO_UPDATE_TEXT),
                                tr("UVR could not start the update.\n\n{error}\n\nPlease open the download page to "
                                   "get it.").format(error=e))

    def _restart_with_update(self, path, offer) -> None:
        """Closes UVR, installs the update and opens UVR again. An install for this user: the patch waits for
        the close, as with Update UVR Automatically, and starts with /RELAUNCH=1, showing only its progress.
        An install for every user needs administrator rights, so the patch's own window does it
        (install_update). Raises OSError when it can't start, and UVR stays open. The caller asked
        close_blocker first."""
        from uvr6 import app_update

        if self._update_needs_rights():
            self.install_update(path, offer)
            return
        folder = app_update.install_folder()
        if folder is None:
            raise OSError(tr("This copy of UVR is not an installed one."))
        app_update.check_patch(path, offer)          # a file changed while it waited is deleted, never started
        try:
            others = app_update.other_copies(folder) if sys.platform == "win32" else []
        except Exception:  # noqa: BLE001 (checked again as UVR closes)
            others = []
        if others:
            raise OSError(tr("Another UVR window or a command line run of UVR is still open. Please close it first."))
        app_update.install_at_close(path, offer, relaunch=True)
        self._auto_pending = False
        log.info("Restart to Update: %s installs as UVR closes, then UVR opens again", offer.version)
        QTimer.singleShot(0, self._close_for_update)

    def _install_later(self, path, offer) -> None:
        """Later in the update window, or a download that finished behind it (Keep Working), or Update UVR
        Automatically's own: the update installs when UVR closes, and the Settings Guide's Check for Updates
        reads Restart to Update until then."""
        from uvr6 import app_update
        from uvr6.inference import messages

        app_update.install_at_close(path, offer)
        self._auto_pending = False
        log.info("update %s downloaded, it installs as UVR closes", offer.version)
        self.console_note(messages.UPDATE_READY_AT_CLOSE_TEXT(offer.version))
        self._refresh_update_button()

    def _refresh_update_button(self) -> None:
        """Check for Updates reads Restart to Update while an update waits for UVR's close."""
        from uvr6 import app_update

        pages = getattr(self.settings_dialog, "_pages", None) or {}
        page = pages.get("general")
        if page is not None and hasattr(page, "show_update_ready"):
            try:
                page.show_update_ready(app_update.pending_at_close() is not None)
            except RuntimeError:
                pass                # the page is gone

    # ------------------------------------------------------------------ Bring Over from UVR5
    UVR5_ASK_AFTER_MS = 1500     # after the first paint and the device probe's start, once the window has settled

    CRASH_ASK_AFTER_MS = 4000    # well after the window is up and the UVR5 question had its turn
    CRASH_ASK_AGAIN_MS = 20000   # the window was busy: asked a little later, a few times at most
    CRASH_ASK_TRIES = 4

    def offer_crash_report_soon(self, crash: str | None) -> None:
        """The application's start after a crash: once the window has settled, UVR says that it closed
        unexpectedly and offers to save a report. ``crash`` is the line of the crash log that names the
        crash (uvr6/crash_notice.py), None when the last session ended properly: nothing happens then."""
        if not crash or not bool(getattr(self.settings, "is_offer_crash_report", True)):
            return
        log.info("the last session ended in a crash: %s", crash)
        self._crash_tries = 0
        self._crash_pending = True      # the Update Found box at start waits for this question
        QTimer.singleShot(self.CRASH_ASK_AFTER_MS, self._offer_crash_report)

    def _offer_crash_report(self) -> None:
        from PySide6.QtWidgets import QApplication

        from uvr6.ui.dialogs import support_report

        self._crash_pending = False
        try:
            if not self.isVisible() or not bool(getattr(self.settings, "is_offer_crash_report", True)):
                return
            busy = (self.is_processing() or QApplication.activeModalWidget() is not None
                    or QApplication.activePopupWidget() is not None or self.uvr5_import_window is not None)
            if busy:
                # never over a run, a menu or another question
                self._crash_tries += 1
                if self._crash_tries < self.CRASH_ASK_TRIES:
                    self._crash_pending = True
                    QTimer.singleShot(self.CRASH_ASK_AGAIN_MS, self._offer_crash_report)
                return
            box, never = support_report.crash_question(self)
            box.exec()
            if never.isChecked():
                self.settings.is_offer_crash_report = False
            if box.clickedButton() is box.save_button:
                support_report.save_logs(self, self.ctx.paths.logs_dir, offer_page=True,
                                         settings_file=self.ctx.paths.settings_file)
        except Exception as e:  # noqa: BLE001 (an offer, never an error of its own)
            log.warning("the crash report offer was skipped: %s", e)

    def offer_uvr5_import_soon(self) -> None:
        """The application's start: once per user data folder, on a computer
        where UVR5 is found, the Bring Over from UVR5 window opens by itself, so users
        can bring their settings and models over."""
        from uvr6.settings import uvr5_import

        if uvr5_import.was_asked(self.ctx.paths):
            return
        self._uvr5_search_pending = True    # the Update Found box at start waits for this question
        QTimer.singleShot(self.UVR5_ASK_AFTER_MS, self._offer_uvr5_import)

    def _offer_uvr5_import(self) -> None:
        from uvr6.settings import uvr5_import

        base = self.ctx.paths.base_dir

        def search():
            try:
                return uvr5_import.find_uvr5(base)
            except Exception as e:  # noqa: BLE001 (an offer, never an error of its own)
                log.info("the UVR5 search failed: %s", e)
                return []

        def found(folders):
            self._uvr5_search_pending = False
            if not folders or uvr5_import.was_asked(self.ctx.paths) or self.uvr5_import_window is not None:
                return
            if self.is_processing() or not self.isVisible():
                return                  # asked at the next start instead, never over a run
            uvr5_import.mark_asked(self.ctx.paths, "shown")
            self.open_uvr5_import(folders)

        self._run_background(search, found)

    def open_uvr5_import(self, folders=None) -> None:
        """The Bring Over from UVR5 window (the Settings Guide's button, or by itself at the first start)."""
        from uvr6.settings import uvr5_import
        from uvr6.ui.dialogs.uvr5_import import Uvr5ImportDialog

        if self.uvr5_import_window is not None:
            self.uvr5_import_window.raise_()
            self.uvr5_import_window.activateWindow()
            return
        if folders is None:
            folders = uvr5_import.find_uvr5(self.ctx.paths.base_dir)
        parent = self.settings_dialog if self.settings_dialog is not None and self.settings_dialog.isVisible() else self
        dialog = Uvr5ImportDialog(self.ctx, parent, folders=folders, apply_settings=self._apply_uvr5_settings,
                                  models_changed=self.rescan_models, is_busy=self.is_busy)
        dialog.setAttribute(Qt.WA_DeleteOnClose, True)
        dialog.finished.connect(self._uvr5_import_closed)
        self.uvr5_import_window = dialog
        dialog.open()

    def _uvr5_import_closed(self, _result: int = 0) -> None:
        self.uvr5_import_window = None

    def _apply_uvr5_settings(self, values: dict) -> int:
        """UVR5's settings put in place, the window following as after loading a saved setting."""
        from uvr6.settings import uvr5_import

        changed = uvr5_import.apply_settings(self.settings, values)
        self.ctx.binder.refresh_all()
        self._show_method(self.settings.chosen_process_method)
        self._reload_tools_from_settings()
        self._initial_model_info()
        self._autosave.start()
        return changed

    # ------------------------------------------------------------------ settings, help, downloads, results
    def open_settings(self, page: str | None = None) -> None:
        # its Download Center and Installed Models pages need the installer. On the guide's first open it is
        # asked for once the guide is on the screen, like the model lists below: importing it reads the model
        # catalog, which imports every model family on a worker thread that holds the interpreter in pieces,
        # which would stretch the first open. A page that needs it sooner imports it itself
        first = not self._settings_opened
        self._settings_opened = True
        if first:
            QTimer.singleShot(SETTINGS_LISTS_AFTER_MS, self._warm_installer)
        else:
            self._warm_installer()
        self._build_settings_dialog()
        if first:
            # the model lists of the model pages are filled once the guide is on the screen and its fade has
            # ended, not beside its first build: that work imports every model family (a worker thread that
            # imports holds the interpreter in pieces) and would stretch the first open. A
            # model page opened before then gets its lists when they arrive (set_secondary_candidates)
            if not getattr(self, "_secondary_ready", False):     # made behind the splash (prepare_settings_guide)
                self._lists_asked = True        # once: a second open before they arrive asks nothing more
                QTimer.singleShot(SETTINGS_LISTS_AFTER_MS, self._fill_secondary_candidates)
        elif not getattr(self, "_secondary_ready", False) and not getattr(self, "_lists_asked", False):
            # a guide made again after a theme change whose lists could not be made then: asked for now
            self._lists_asked = True
            QTimer.singleShot(0, self._fill_secondary_candidates)
        self.settings_dialog.set_error_text(self.last_error_text)
        from uvr6.ui.pages import PAGES, page_key

        page = page_key(page) if page else None
        self.focus_return.opening(self.settings_dialog)
        self.settings_dialog.show_page(page if page in PAGES else PAGES[0])

    def _build_settings_dialog(self) -> None:
        """The Settings Guide window, built once."""
        if self.settings_dialog is not None:
            return
        from uvr6.ui.dialogs.settings_dialog import SettingsDialog

        self.settings_dialog = SettingsDialog(self.ctx, self)
        self.settings_dialog.reset_requested.connect(self._reset_all_settings)
        self.settings_dialog.reset_page_requested.connect(self._reset_page)
        self.settings_dialog.restart_requested.connect(self._restart)
        self.settings_dialog.uvr5_import_requested.connect(lambda: self.open_uvr5_import())
        self.settings_dialog.update_check_requested.connect(self.check_for_updates)
        self.settings_dialog.help_requested.connect(lambda: self.open_help())
        self.settings_dialog.shortcuts_requested.connect(lambda: self.open_help(topic="keyboard_shortcuts"))
        self.settings_dialog.clear_cache_requested.connect(self._clear_model_cache)
        self.settings_dialog.install_requested.connect(lambda arch: self.open_install_model(arch or None))
        self.settings_dialog.edit_requested.connect(self._edit_model_config)
        if self._device_info:
            self.settings_dialog.set_devices(self._device_info["devices"], self._device_info["describe"])

    def _drop_hidden_settings_guide(self) -> bool:
        """Let the Settings Guide go when it is hidden and has more than its first page built, before a restyle.
        Qt restyles every widget alive, and a hidden guide with several pages built nearly doubles
        the widgets a theme change has to restyle. It is kept while it is shown, while the Download Center downloads, and with only its first page
        (made behind the splash: letting that go and making it again costs what restyling it does).
        UVR6_KEEP_SETTINGS_GUIDE=on keeps it always."""
        dialog = self.settings_dialog
        if dialog is None or os.environ.get("UVR6_KEEP_SETTINGS_GUIDE", "").strip().lower() == "on":
            return False
        try:
            import shiboken6

            if not shiboken6.isValid(dialog) or dialog.isVisible() or dialog.is_downloading():
                return False
            if len(getattr(dialog, "_pages", {}) or {}) <= 1:
                return False
            if any(w.isVisible() for w in dialog.findChildren(QWidget) if w.isWindow() and w is not dialog):
                return False                    # a window of its own is up (a question, a model's settings)
            from PySide6.QtCore import QThread

            if any(t.isRunning() for t in dialog.findChildren(QThread)):
                # a thread of its own still runs (the model tables read again after a download, which
                # is_downloading does not count): deleting it running ends the whole program
                return False
            # the model lists it holds go to the next guide, so they are not made again inside the card
            # (_secondary_ready is first set when the lists arrive, so it is read with a default)
            ready = getattr(self, "_secondary_ready", False)
            self._kept_candidates = getattr(dialog, "_pending_candidates", None) if ready else None
            dialog.detach_workers()
            self.ctx.binder.forget_inside(dialog)
            try:        # a list of the guide the pointer rested on: its remembered row goes with it
                from uvr6.ui import state_fade

                hovered = getattr(getattr(state_fade, "_fader", None), "hovered", None)
                if isinstance(hovered, dict):
                    hovered.clear()
            except Exception:  # noqa: BLE001
                pass
            dialog.hide()
            shiboken6.delete(dialog)            # now, so the restyle below never meets it
            self.settings_dialog = None
            self._secondary_ready = False
            self._lists_asked = False           # the next guide asks for its lists itself, once
            return True
        except Exception:  # noqa: BLE001 (the restyle goes on with the guide as it is)
            log.exception("the hidden Settings Guide could not be let go before the theme change")
            return False

    def _release_guide_pages(self) -> int:
        """Before a restyle, a Settings Guide that stays alive lets every page go but its first and the one
        shown. Every page is made behind the splash, and a theme, Text Size or font
        change made on the open guide would restyle all fourteen. The pages come
        back at their first show. UVR6_KEEP_SETTINGS_GUIDE=on keeps them."""
        dialog = self.settings_dialog
        if dialog is None or os.environ.get("UVR6_KEEP_SETTINGS_GUIDE", "").strip().lower() == "on":
            return 0
        try:
            import shiboken6

            if not shiboken6.isValid(dialog):
                return 0
            return dialog.release_pages()
        except Exception:  # noqa: BLE001 (the restyle goes on with the pages as they are)
            log.exception("the Settings Guide's pages could not be let go before the theme change")
            return 0

    def prepare_settings_guide(self) -> None:
        """Build the Settings Guide and its first page and draw them once off the screen, behind the splash
        screen at the start, so its first open does not block the window while every control of it
        is made, styled and drawn for the first time. Nothing is shown here and nothing changes in the
        guide: the first open only shows what is ready, as every later open does."""
        self._build_settings_dialog()           # its General page, the one every first open shows, too
        self.settings_dialog.grab()           # polish, lay out and paint once, into a picture nobody sees
        kept, self._kept_candidates = getattr(self, "_kept_candidates", None), None
        if kept is not None:
            # after a theme change: the lists of the guide that was let go (kept current by models_changed)
            self.settings_dialog.set_secondary_candidates(kept)
            self._secondary_ready = True
            return
        # and what its first open would otherwise load on workers that hold the interpreter in
        # pieces: the model installer (its Download Center and
        # Installed Models pages) and the model lists of its model pages, here behind the splash instead
        import importlib

        try:
            importlib.import_module("uvr6.models.installer")
        except Exception:  # noqa: BLE001 (the guide's first open imports it again and says what failed)
            log.exception("the model installer could not be loaded behind the splash")
        self._fill_secondary_candidates(now=True)

    def prepare_settings_pages(self, between=None) -> int:
        """Every other page of the Settings Guide built, styled and drawn once off the screen, behind the splash
        screen at the start, after ``prepare_settings_guide``. A page's first
        show then only shows what is ready, as every later show does, instead of making every control
        of it. Nothing is shown here, nothing is asked of the network (the Download Center
        asks for its list when it is first chosen) and nothing changes in the guide.

        ``between`` is called after each page (the application hands its event pump, so the splash keeps
        moving and the engine goes on loading). A page that fails here is made at its first show.
        After a theme change the hidden guide is let go and only its first page is made again (the theme
        change must stay short): the other pages are then made at their first show.
        UVR6_GUIDE_PAGES_AHEAD=off turns it off. Returns how many pages were made."""
        dialog = self.settings_dialog
        if dialog is None or os.environ.get("UVR6_GUIDE_PAGES_AHEAD", "").strip().lower() == "off":
            return 0
        from uvr6.ui.dialogs.settings_dialog import PAGE_ATTRS

        made = 0
        for attr, _name in PAGE_ATTRS:
            try:
                if not dialog.is_page_built(attr):
                    page = dialog._page(attr)
                    page.resize(dialog.stack.size())    # its place in the guide, so it is laid out as it will show
                    page.ensurePolished()
                    page.grab()                 # laid out and painted once, into a picture nobody sees
                    made += 1
            except Exception:  # noqa: BLE001 (that page is made at its first show, and says there what failed)
                log.exception("the Settings Guide page %s could not be made behind the splash", attr)
            if between is not None:
                try:
                    between()
                except Exception:  # noqa: BLE001
                    log.exception("the pause between two Settings Guide pages failed")
                if self.settings_dialog is not dialog:
                    break                       # the guide was let go meanwhile
        return made

    def prepare_banner(self) -> bool:
        """The banner's lines handed to the graphics card, behind the splash screen. Qt Quick, the banner's QML and its shader load
        here, so the window's first show finds them ready, and a computer where they cannot run keeps the banner
        it paints itself, decided before anything shows (banner_gpu)."""
        return self.banner.attach_gpu()

    def _open_download_center(self, family: str = "") -> None:
        """The Download Center, showing one model family when ``family`` names it."""
        from uvr6.ui.dialogs.settings_dialog import PAGE_DOWNLOADS

        self.open_settings(PAGE_DOWNLOADS)
        if self.settings_dialog is None:
            return
        page = self.settings_dialog._page("downloads")
        if family and isinstance(family, str):
            page.show_tool_family(family)      # an Audio Tool's Download More Models
        else:
            page.arrive()                       # any other way in: all available models

    def open_help(self, page: str | None = None, topic: str | None = None) -> None:
        from uvr6.ui.dialogs.help_window import PAGE_GUIDE, HelpWindow

        if self.help_window is None:
            self.help_window = HelpWindow(self)
            self.help_window.open_settings_requested.connect(self.open_settings)
            self.help_window.open_download_center_requested.connect(self._open_download_center)
            self.help_window.set_bulletin(self._bulletin)
        self.focus_return.opening(self.help_window)
        if topic:
            self.help_window.show_topic(topic)
        else:
            self.help_window.show_page(page or PAGE_GUIDE)

    def focused_topic(self) -> str | None:
        """The help topic of the control with the keyboard focus (or of its nearest hinted parent),
        whichever UVR window it is in."""
        widget = QApplication.focusWidget()
        while widget is not None:
            key = self.ctx.hints.topic_of(widget)
            if key:
                return key
            widget = widget.parentWidget()
        return None

    def context_help(self) -> None:
        """F1: the detailed explanation of the focused control, or the Help Guide."""
        self.open_help(topic=self.focused_topic())

    def open_results(self, result=None, activate: bool = True) -> None:
        from uvr6.ui.player.results_window import ResultsWindow

        result = result or self.last_result
        if result is None:
            # Ctrl+R before any run (the button is grayed then, the shortcut is not)
            self.console_note(tr("Nothing has finished yet, so there are no results to play."))
            return
        bundle = result.outputs if result.outputs.outputs else ResultBundle.from_files(_playable(result.written_files))
        if not bundle.outputs:
            QMessageBox.information(self, tr("Finished Results"), tr("The last run did not save any files, so there is nothing to play yet."))
            return
        if self.results_window is None:
            self.results_window = ResultsWindow(self, cache=self.ctx.waveform_cache(), settings=self.ctx.settings)
            self.results_window.open_folder_requested.connect(open_path)
            self.results_window.automashup_requested.connect(self.remix_results)
            self.results_window.engine.state_changed.connect(self._on_results_state)
        if activate:
            self.focus_return.opening(self.results_window)
        self.results_window.show_results(bundle, getattr(self, "_last_title", "") or self._result_title(), activate=activate)

    def _result_title(self) -> str:
        method = self.settings.chosen_process_method
        if method == c.AUDIO_TOOLS:
            return self.settings.chosen_audio_tool
        if method == c.ENSEMBLE_MODE:
            return tr("Ensemble: {0}").format(self.ensemble.main_stem.currentText())
        name = self.separation.model_combo.current_model()
        family = self.family_name(ARCH_OF_METHOD.get(method, c.MDX_ARCH_TYPE), name) or method
        return f"{family}: {name}" if name and name != c.CHOOSE_MODEL else method

    @staticmethod
    def _separation_settings(win):
        """The settings a separation inside UVR reads its device from (stem_cache): the run's own copy while
        a run goes on, so a GPU Device or DirectML change in the Settings Guide never moves Stem-aware Rubber
        Band's or AutoMashup's separations to another device partway through.
        The window's settings otherwise."""
        if win is None:
            return None
        job = getattr(getattr(win, "worker", None), "job", None)
        return (getattr(job, "settings", None) or getattr(win, "_automashup_settings", None)
                or getattr(win, "settings", None))

    def _clear_model_cache(self, arch: str) -> None:
        if self.is_busy():
            # a separation that starts later in the run (Stem-aware Rubber Band, AutoMashup) reads these
            # settings when it starts: the resets are refused during a run for the same reason
            QMessageBox.warning(self, tr("Clear Auto-Set Cache"),
                                tr("Saved model settings cannot be cleared while UVR is processing. Please wait for "
                                   "the process to finish, or stop it, then try again."))
            return
        # It cannot be undone, and a model the user installed and set up by hand has its settings
        # nowhere else, so it asks first, the way Reset All Settings does, with No as the default.
        answer = QMessageBox.question(
            self, tr("Clear Auto-Set Cache"),
            tr("Remove the saved settings of every {0} model you set up yourself?\n\n"
               "Those models will ask for their settings again the next time they are used. "
               "The model files, their configs and their aliases stay where they are. "
               "This cannot be undone.").format(arch),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        removed = self.ctx.metadata.clear_overrides(arch)
        self.notify(tr("Cleared {0} saved model setting(s) for {1}.").format(removed, arch))
        self._on_models_changed()
        self._initial_model_info()

    def _reset_all_settings(self) -> None:
        if self.is_busy():
            QMessageBox.warning(self, tr("Reset Settings"), tr("Settings cannot be reset while UVR is processing. Please wait for "
                                                               "the process to finish, or stop it, then try again."))
            return
        answer = QMessageBox.question(self, tr("Reset Settings"), tr("Every setting will go back to its default. Your input files and your output folder "
                                                                     "stay as they are.\n\nAre you sure you want to continue?"), QMessageBox.Yes | QMessageBox.No,
                                      QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        keep = {"export_path": self.settings.export_path, "input_paths": self.settings.input_paths, "lastDir": self.settings.lastDir,
                "default_export_path": self.settings.default_export_path}
        apply_preset(self.settings, dict(DEFAULT_DATA), None, is_default_reset=True)
        # UVR5 put every application setting back, its General page's included: UVR6's own window
        # preferences on that page (the theme, the text size, the language, the accessibility
        # switches) go back too, as the confirmation says
        from uvr6.settings.schema import user_default

        for key in RESET_WINDOW_KEYS:
            self.settings[key] = user_default(key)      # the text size a new user starts at
        for k, v in keep.items():
            self.settings[k] = v
        self.ctx.binder.refresh_all()
        self._sync_general_page_combos()
        self._show_method(self.settings.chosen_process_method)
        self._reload_tools_from_settings()
        self._initial_model_info()
        self.ctx.save_settings()

    # --- reset just this part (a small reset to default for each group of
    # advanced options, the full reset above stays). The sections are uvr6.settings.sections.
    RESET_KEEPS_TEXT = tr_noop("Nothing else changes. Your input files, your output folder and your saved settings stay as they are.")

    def _reset_drawer(self, drawer: str) -> None:
        """A drawer's "Reset ... to Defaults" link."""
        from uvr6.settings import sections as SEC

        if drawer not in SEC.DRAWER_SECTIONS:
            return
        name = tr(SEC.DRAWER_SECTIONS[drawer][0])
        self._reset_sections(SEC.drawer_sections(drawer), SEC.reset_link_text(drawer),
                             tr("The {0} settings will go back to their defaults:").format(name), name,
                             tr("The model or tool you picked and your other tools stay as they are."))

    def _reset_page(self, page: str) -> None:
        """Reset This Page at the foot of a Settings Guide page."""
        from uvr6.settings import sections as SEC

        sections = SEC.page_sections(page)
        if not sections:
            return
        extra = ""
        if page == "General":
            extra = tr("Your output format goes back to WAV. The theme, language, text size, accessibility options and "
                       "Use Input Folder stay as they are.")
        elif page in ("Secondary Models", "Pre-process & Vocal Split"):
            extra = tr("The models chosen on this page will be cleared.")
        self._reset_sections(sections, tr("Reset the {0} Page").format(tr(page)),
                             tr("These settings on the {0} page of the Settings Guide will go back to their defaults:").format(tr(page)),
                             tr(page), extra)

    def _reset_sections(self, sections, title: str, lead: str, name: str, extra: str = "") -> bool:
        """Ask, then put the settings of ``sections`` back to their defaults, show them at once and
        save them. Refused while UVR is processing, like Reset All. Returns True when it reset."""
        from uvr6.settings import sections as SEC

        if self.is_busy():
            QMessageBox.warning(self, title, tr("Settings cannot be reset while UVR is processing. Please wait for "
                                                "the process to finish, or stop it, then try again."))
            return False
        if not SEC.would_change(self.settings, sections):
            QMessageBox.information(self, title, tr("These settings are already at their defaults. Nothing was changed."))
            return False
        parts = [lead, SEC.section_lines(sections)]
        if extra:
            parts.append(extra)
        parts += [tr(self.RESET_KEEPS_TEXT), tr("Are you sure you want to continue?")]
        answer = QMessageBox.question(self, title, "\n\n".join(parts), QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes or self.is_processing():
            return False
        changed = SEC.reset_sections(self.settings, sections)
        log.info("reset to defaults (%s): %s", ", ".join(sections), ", ".join(changed))
        # every bound control (the drawers, the built pages, the AutoMashup window) shows its default,
        # and the listeners of every key that moved hear of it (gray-outs, profile locks, Run Options)
        self.ctx.binder.refresh_all()
        self.ctx.save_settings()
        done = tr("The {0} settings are back to their defaults.").format(name)
        # most of what a drawer link resets is not on screen: the line goes where the user is looking
        if self.settings_dialog is not None and self.settings_dialog.isVisible():
            self.notify(done)
        else:
            self.console_note(done)
        return True

    def _sync_general_page_combos(self) -> None:
        """The Settings Guide's Theme, Text Size and Language combos are not bound to their keys: an
        open General page shows the values a reset put back (signals blocked, nothing is written)."""
        pages = getattr(self.settings_dialog, "_pages", None) or {}
        page = pages.get("general")
        if page is None:
            return
        s = self.settings
        for combo, index in ((getattr(page, "theme_combo", None), None),
                             (getattr(page, "font_combo", None), "font"),
                             (getattr(page, "scale_combo", None), "scale"),
                             (getattr(page, "language_combo", None), "language")):
            if combo is None:
                continue
            combo.blockSignals(True)
            try:
                if index is None:
                    combo.setCurrentText(str(s.ui_theme) if s.ui_theme in theme.THEMES else theme.DEFAULT_THEME)
                elif index == "font":
                    combo.setCurrentText(theme.shown_font(str(s.ui_theme), str(s.ui_font or "")))
                elif index == "scale":
                    keys = getattr(page, "_scale_keys", [])
                    label = theme.scale_label(float(s.ui_scale))
                    if label in keys:
                        combo.setCurrentIndex(keys.index(label))
                else:
                    codes = getattr(page, "_language_codes", [])
                    if s.ui_language in codes:
                        combo.setCurrentIndex(codes.index(s.ui_language))
            finally:
                combo.blockSignals(False)

    def _reload_tools_from_settings(self) -> None:
        """A preset or a reset wrote the Audio Tools' keys directly: the two files, the batch of pairs
        and the tool's model picker show what the next run will use."""
        self.tools.reload_from_settings()
        self.tools.refresh_models()

    def _restart(self) -> None:
        if self.is_busy():
            return
        import subprocess

        from uvr6.platform import subprocess_no_window_flags

        self.ctx.save_settings()
        # the new UVR starts only once this one has closed: a close refused (a run, a download,
        # an install in progress) leaves one UVR running, never two
        if not self.close():
            return
        # an update waiting for UVR to close would close the new UVR: it waits for the next real close
        from uvr6 import app_update

        app_update.cancel_install_at_close()
        # UVR.exe is a windowed program and opens no console, but a run from source restarts
        # python.exe, which would
        subprocess.Popen(restart_command(), creationflags=subprocess_no_window_flags())

    # ------------------------------------------------------------------ saved settings and ensembles
    def _saved_settings_action(self, text: str) -> None:
        if self.is_busy():
            QMessageBox.warning(self, tr("Settings"), tr(S.SET_TO_ANY_PROCESS_ERROR[1]) if isinstance(S.SET_TO_ANY_PROCESS_ERROR, tuple) else tr("Stop the process first."))
            return
        method = self.settings.chosen_process_method
        if text == c.SAVE_SETTINGS:
            name, ok = QInputDialog.getText(self, tr("Save Current Settings"), tr("Name:"))
            name = name.strip()
            if ok and name:
                if not c.is_valid_input(c.REG_SAVE_INPUT, name) or _is_device_name(name):
                    QMessageBox.warning(self, tr("Save Current Settings"), tr(S.ENSEMBLE_INPUT_RULE))
                    return
                if _is_menu_row(name, (c.SELECT_SAVED_SET, c.SAVE_SETTINGS, c.RESET_TO_DEFAULT)):
                    QMessageBox.warning(self, tr("Save Current Settings"), tr(MENU_ROW_NAME_TEXT))
                    return
                try:
                    self.ctx.presets.save_settings(name, self.settings)
                except OSError as e:
                    # a saved setting of that name marked read only (or in use)
                    log.warning("could not save the settings %s: %s", name, e)
                    QMessageBox.warning(self, tr("Save Current Settings"), tr("UVR could not save {0}.\n\n{1}\n\nPlease choose another location and try again.").format(name, e))
                    return
                self.ctx.signals.presets_changed.emit()
                self.notify(tr('Saved settings "{0}".').format(name))
        elif text == c.RESET_TO_DEFAULT:
            apply_preset(self.settings, dict(DEFAULT_DATA), method)
            self.ctx.binder.refresh_all()
            self.notify(tr("{0} settings reset to default.").format(method))
        else:
            try:
                preset = self.ctx.presets.load_settings(text)
            except PresetError as e:
                log.warning("%s", e)
                QMessageBox.warning(self, tr("Settings"), tr('The saved settings "{0}" could not be loaded. Its file is damaged or was '
                                                             'not written by UVR. Nothing was changed.').format(text))
                return
            if preset is None:
                # its file went since the list was made (deleted in Explorer): the list is made
                # again and the user is told
                self.ctx.signals.presets_changed.emit()
                QMessageBox.warning(self, tr("Settings"), tr('The saved settings "{0}" are no longer there. Nothing was changed.').format(text))
                return
            if preset:
                apply_preset(self.settings, preset, method)
                self.ctx.binder.refresh_all()
                self.notify(tr('Loaded settings "{0}".').format(text))
        self._show_method(self.settings.chosen_process_method)
        self._reload_tools_from_settings()
        self._initial_model_info()
        self._autosave.start()

    def _ensemble_action(self, text: str) -> None:
        panel: EnsemblePanel = self.ensemble
        if text == c.SAVE_ENSEMBLE:
            selection = panel.current_selection()
            if len(selection.selected_models) < 2:
                QMessageBox.information(self, tr("Save Ensemble"), tr("An ensemble needs at least two models. Please select two or more, "
                                                                      "then save it."))
                return
            name, ok = QInputDialog.getText(self, tr("Save Ensemble"), tr("Name:"))
            name = name.strip()
            if ok and name:
                if not c.is_valid_input(c.REG_SAVE_INPUT, name) or _is_device_name(name):
                    QMessageBox.warning(self, tr("Save Ensemble"), tr(S.ENSEMBLE_INPUT_RULE))
                    return
                if _is_menu_row(name, (c.CHOOSE_ENSEMBLE_OPTION, c.SAVE_ENSEMBLE, c.CLEAR_ENSEMBLE)):
                    QMessageBox.warning(self, tr("Save Ensemble"), tr(MENU_ROW_NAME_TEXT))
                    return
                try:
                    self.ctx.presets.save_ensemble(SavedEnsemble(name, selection.main_stem, selection.algorithm, selection.selected_models,
                                                                 dict(selection.weights)))
                except OSError as e:
                    # a saved ensemble of that name marked read only (or in use)
                    log.warning("could not save the ensemble %s: %s", name, e)
                    QMessageBox.warning(self, tr("Save Ensemble"), tr("UVR could not save {0}.\n\n{1}\n\nPlease choose another location and try again.").format(name, e))
                    return
                self.ctx.signals.presets_changed.emit()
                panel.saved.setCurrentText(name)
                panel.selection.name = name
                self.notify(tr('Saved ensemble "{0}".').format(name))

    # ------------------------------------------------------------------ processing
    def is_busy(self) -> bool:
        """A run goes on, or AutoMashup is making a remix (its own worker, separating on the same graphics
        card): what a reset, a look change or closing must wait for."""
        if self.is_processing():
            return True
        mashup = getattr(self, "automashup_window", None)
        try:
            return mashup is not None and (mashup.is_creating() or mashup.is_winding_down())
        except Exception:  # noqa: BLE001
            return False

    def _automashup_creating_changed(self, creating: bool) -> None:
        """A remix began or ended being made: its separations read the settings as they were at its start,
        and the look is locked as during a run."""
        self._automashup_settings = self.settings.copy() if creating else None
        locked = self.is_busy()
        page = (getattr(self.settings_dialog, "_pages", None) or {}).get("general")
        if page is not None and hasattr(page, "set_look_locked"):
            page.set_look_locked(locked)
        self.banner.set_theme_locked(locked)
        if not locked and getattr(self, "_look_waiting", None):
            QTimer.singleShot(0, self._apply_waiting_look)
        if locked and not creating:
            # a remix given up by closing its window is still on its thread, and nothing says when that ends,
            # so it is looked at again shortly
            QTimer.singleShot(400, self._watch_winding_remix)

    def _watch_winding_remix(self) -> None:
        mashup = getattr(self, "automashup_window", None)
        try:
            winding = mashup is not None and mashup.is_winding_down()
            creating = mashup is not None and mashup.is_creating()
        except Exception:  # noqa: BLE001
            winding = creating = False
        if winding:
            QTimer.singleShot(400, self._watch_winding_remix)
        elif not creating and not self.is_processing():
            self._automashup_creating_changed(False)

    def adding_models(self) -> str:
        """What is bringing a model in right now: "download" (the Download Center, or Install Model
        fetching from Hugging Face), "install" (Install Model placing files in the models folder), or ""
        when nothing is. Delete Models waits for both: a Demucs model being fetched may need a file an
        installed model shares."""
        try:
            if self.settings_dialog is not None and self.settings_dialog.is_downloading():
                return "download"
        except RuntimeError:        # a window Qt already deleted
            pass
        dialog = self.install_dialog
        try:
            hf = getattr(dialog, "hf_page", None)
            if dialog is not None and (dialog.is_installing() or (hf is not None and hf.is_installing())):
                return "install"
            if hf is not None and hf.is_downloading():
                return "download"
        except RuntimeError:
            pass
        return ""

    def is_processing(self) -> bool:
        # The worker is cleared in _on_finished, so this stays True until the
        # result has been delivered to the GUI thread, not just until the thread ended.
        return self.worker is not None

    def _build_job(self, override_settings: dict | None = None, input_paths: list[str] | None = None,
                   base_job=None):
        """The job for the current mode, or (None, problem text). ``override_settings`` are values
        for this job's copy of the settings only (a retry on the CPU), ``input_paths`` a subset of
        the inputs (the files a failed run never finished). ``base_job``: the job to run again (Retry
        on CPU), with its own settings, models, method and tool, whatever the window shows now."""
        if base_job is not None:
            import dataclasses

            settings = base_job.settings.copy()
            for key, value in (override_settings or {}).items():
                settings[key] = value
            paths = list(input_paths) if input_paths is not None else list(base_job.input_paths)
            job = dataclasses.replace(base_job, settings=settings, input_paths=paths)
            if isinstance(job, SeparationJob):
                return job, validate_job(job)
            from uvr6.tools.runner import validate_tool_job

            return job, validate_tool_job(job)
        method = self.settings.chosen_process_method
        settings = self.settings.copy()
        for key, value in (override_settings or {}).items():
            settings[key] = value
        paths = list(input_paths) if input_paths is not None else list(self.input_paths)
        if method == c.AUDIO_TOOLS and input_paths is None:
            # an Audio Tool's own input list, never Select Input's
            paths = self.tools.tool_inputs()
        if method == c.AUDIO_TOOLS:
            from uvr6.tools.runner import AudioToolJob, validate_tool_job

            panel: AudioToolsPanel = self.tools
            plan = panel.batch_plan if settings.chosen_audio_tool == c.MANUAL_ENSEMBLE else None
            request = panel.key_tempo_request() if settings.chosen_audio_tool == c.KEY_TEMPO_MATCH else None
            job = AudioToolJob(settings=settings, tool=settings.chosen_audio_tool, input_paths=paths,
                               input_pairs=panel.input_pairs(), ranges=self._job_ranges(), batch_plan=plan,
                               key_tempo=request, pair_ranges=[list(r) for r in panel.input_pair_ranges()])
            return job, validate_tool_job(job)
        ensemble = EnsembleSelection()
        if method == c.ENSEMBLE_MODE:
            ensemble = self.ensemble.current_selection()
        job = SeparationJob(settings=settings, input_paths=paths, process_method=method, ensemble=ensemble,
                            param_resolver=None, ranges=self._job_ranges())
        problem = validate_job(job)
        if problem is None and method in ARCH_OF_METHOD:
            # a model deleted from the models folder is refused here, before the run. Asked the way
            # the run asks (the registry's path, a file there),
            # so a model hidden by Best For or Favorites Only still runs
            arch = ARCH_OF_METHOD[method]
            name = str(settings.get({c.VR_ARCH_TYPE: "vr_model", c.MDX_ARCH_TYPE: "mdx_net_model",
                                     c.DEMUCS_ARCH_TYPE: "demucs_model"}[arch], c.CHOOSE_MODEL))
            try:
                missing = not os.path.isfile(str(self.ctx.registry.resolve_path(arch, name)))
            except Exception:  # noqa: BLE001 (when in doubt the run decides, as before)
                missing = False
            if missing:
                problem = tr("UVR could not find {0} in the models folder. "
                             "It may have been moved, renamed or deleted.").format(name)
        return job, problem

    def _job_ranges(self) -> dict[str, tuple[float, float]]:
        """The processing ranges of the inputs of this job (a copy: the job keeps its own)."""
        if self.settings.chosen_process_method == c.AUDIO_TOOLS:
            # Select Audio's own ranges: Select Input's never trim a tool
            inputs = set(self.tools.tool_inputs())
            return {p: r for p, r in self.tool_ranges.items() if p in inputs}
        return {p: r for p, r in self.input_ranges.items() if p in self.input_paths}

    def _model_setup_declined(self) -> bool:
        """An unrecognized model whose setup was turned down is offered its setup again at Start,
        as in UVR5, and the run starts only once the model has its settings. True when it still
        has none."""
        unknown = getattr(self, "_unknown_model", None)
        method = self.settings.chosen_process_method
        if unknown is None or method not in (c.VR_ARCH_PM, c.MDX_ARCH_TYPE):
            return False
        arch, model_hash, model_path, name = unknown
        if arch != ARCH_OF_METHOD[method] or self.separation.model_combo.current_model() != name:
            return False
        if self.ctx.metadata.lookup(arch, model_hash) is not None:
            return False
        self._offer_model_setup(arch, model_hash, model_path, name)
        return self.ctx.metadata.lookup(arch, model_hash) is None

    def _automashup_needs_songs(self) -> bool:
        """AutoMashup is the chosen tool and it has no remix to save and not yet two songs."""
        if self.settings.chosen_process_method != c.AUDIO_TOOLS or self.settings.chosen_audio_tool != c.AUTOMASHUP:
            return False
        from uvr6.tools import automashup_tool as am

        if am.STORE.pending() is not None:
            return False
        tracks = am.tracks_from_settings(self.settings)
        return am.main_track(tracks) is None or len(tracks) < 2

    def _take_typed_number(self) -> None:
        """A number typed into a box of this window and not confirmed yet (no Enter, no Tab) counts
        when Start is pressed by its shortcut, so the run uses the number the box shows.
        A click on Start already takes it, the box loses the keyboard then."""
        from PySide6.QtWidgets import QAbstractSpinBox

        from uvr6.ui.widgets.numeric import NumberCombo

        widget = QApplication.focusWidget()
        if widget is None or not self.isAncestorOf(widget):
            return
        while widget is not None and widget is not self:
            if isinstance(widget, NumberCombo):
                widget.commit()
                return
            if isinstance(widget, QAbstractSpinBox):
                widget.interpretText()
                return
            widget = widget.parentWidget()

    def start_processing(self, override_settings: dict | None = None, input_paths: list[str] | None = None,
                         base_job=None) -> None:
        if self.is_processing():
            return
        if self.automashup_window is not None and (self.automashup_window.is_creating()
                                                   or self.automashup_window.is_winding_down()):
            # one separation at a time: a remix being made separates its songs on
            # the same graphics card, and two runs at once would fight over its memory and its Stop
            QMessageBox.warning(self, tr("Cannot Start"), tr("AutoMashup is still creating a remix. Please wait for it "
                                                             "to finish, or stop it, before starting another process."))
            self.open_automashup()
            return
        self._take_typed_number()
        # a Retry on CPU runs the job that failed, whatever the window shows now: nothing on the screen is
        # asked about
        if base_job is None and self._model_setup_declined():
            return
        if base_job is None and self._automashup_needs_songs():
            # Start Processing with AutoMashup chosen and no songs yet: the songs are added in the
            # AutoMashup window, so that is what opens
            self.open_automashup()
            return
        gone = []
        if input_paths is None:
            # inputs deleted or moved since they were chosen leave the list (when any is left), and
            # the console says so: one missing file does not refuse the whole batch
            gone = [p for p in self.input_paths if not os.path.isfile(p)]
            if gone and len(gone) < len(self.input_paths):
                self.remove_inputs(gone)
            else:
                gone = []
        try:
            self.ctx.save_settings()
            job, problem = self._build_job(override_settings, input_paths, base_job=base_job)
        except Exception as error:  # noqa: BLE001
            self._start_failed(error)
            return
        if problem:
            QMessageBox.warning(self, tr("Cannot Start"), problem)
            return
        # with Use Input Folder the outputs go beside the inputs: the free space that counts is there,
        # not in the output folder nothing is written to
        target = (os.path.dirname(job.input_paths[0]) if getattr(job.settings, "is_save_to_input_path", False)
                  and getattr(job, "input_paths", None) else job.settings.export_path)
        ok, note = storage_check(target)
        if not ok:
            QMessageBox.warning(self, tr(S.STORAGE_ERROR[0]) if isinstance(S.STORAGE_ERROR, tuple) else tr("Storage"), note)
            return
        if note:
            if QMessageBox.question(self, tr("Low Storage"), f"{note}\n\n{tr('Do you want to continue anyway?')}", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
                return
        # an output path past Windows' 260 characters would fail to save after the whole run
        long_note = long_path_warning(job) if isinstance(job, SeparationJob) else ""
        if long_note:
            if QMessageBox.question(self, tr("Long File Path"), f"{long_note}\n\n{tr('Do you want to continue anyway?')}",
                                    QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
                return

        self._progress_reset.stop()
        self.console.clear_for_run()        # only a new run takes the first line away
        if gone:
            self.console_note(tr("{0} input file(s) no longer exist and were removed from the list: {1}").format(
                len(gone), ", ".join(os.path.basename(p) for p in gone)))
        if override_settings and override_settings.get("is_gpu_conversion") is False:
            self.console_note(tr("Retrying on the CPU: {0} file(s), GPU Conversion off for this run.").format(len(job.input_paths)))
        self.progress.setValue(0)
        self.start_button.setEnabled(False)
        self.start_button.setText(tr(S.WAIT_PROCESSING))
        self.results_button.setEnabled(False)
        if base_job is None or not getattr(self, "_last_title", ""):
            self._last_title = self._result_title()     # a retry keeps the title of the run it repeats
        self.reporter = QtReporter()
        self.reporter.console_text.connect(self.console.write)
        self.reporter.progress_value.connect(self._set_progress)
        self.reporter.status_text.connect(self.start_button.setText)
        # a final output that would land on an existing file is asked about here, on this thread,
        # and so is an out of memory fallback that would change the result
        self.reporter.conflict_prompt = self._conflict_prompt()
        self.reporter.question_prompt = QuestionPrompt(self)
        cache = self.ctx.model_cache()      # the network of the last job is still loaded
        if isinstance(job, SeparationJob):
            self.worker = SeparationWorker(job, self.ctx.paths, self.ctx.registry, self.ctx.metadata, self.reporter, self,
                                           model_cache=cache)
        else:
            self.worker = AudioToolWorker(job, self.ctx.paths, self.ctx.registry, self.ctx.metadata, self.reporter, self,
                                          model_cache=cache)
        self.worker.finished_with_result.connect(self._on_finished)
        self._stop_requested = False
        try:        # none of these may leave a worker that never starts (Start stuck on Wait, close refused)
            if self.automashup_window is not None:
                self.automashup_window.set_busy(True)
                self._mirror_console_progress()
            self._announced_quarter = 0
            self._warm_dsp_beside_job(job)      # the STFT path's one time costs, beside the first job's model load
            self._begin_time_left(job)
        except Exception:  # noqa: BLE001
            log.exception("something beside the run's start failed, the run starts all the same")
        self.worker.start()
        self._show_run_state()
        self.banner.set_level(0.8)
        self.announce(tr("Processing started: {0} file(s)").format(self._job_count(job)))

    def _conflict_prompt(self) -> ConflictPrompt:
        """The question a run asks when an output's name is taken, with what the window does about
        the answer before the run goes on."""
        prompt = ConflictPrompt(self)
        prompt.on_decision = self._on_conflict_decision
        return prompt

    def _on_conflict_decision(self, _conflict, decision) -> None:
        """Replace was chosen while Finished Results has stems loaded. The player holds its stems
        open, and Windows cannot replace a file that is open: the new stems of the same song would
        land beside the old ones as "..._2.wav". The player lets go of its files,
        and shows the results again when the run ends."""
        from uvr6.audio.output import Decision

        player = self.results_window
        if decision == Decision.REPLACE and player is not None and player.holds_files():
            player.release_files()
            self._results_released = True

    @staticmethod
    def _job_count(job) -> int:
        """What a job will process, for the screen reader: the inputs, the pairs of a two file tool,
        or the songs a batch ensemble plan can run."""
        if isinstance(job, SeparationJob):
            return len(job.input_paths)
        if job.tool in DUAL_TOOLS:
            return len(job.input_pairs or [])
        plan = getattr(job, "batch_plan", None)
        if plan is not None:
            return sum(1 for row in plan.rows if plan.row_ready(row))
        return len(job.input_paths)

    def _show_run_state(self) -> None:
        """Run Options while idle, Stop while a job runs, in the same slot (the hidden one takes no
        room, so the swap moves nothing). The focus follows when it was on the outgoing button."""
        running = self.is_processing()
        page = (getattr(self.settings_dialog, "_pages", None) or {}).get("general")
        if page is not None and hasattr(page, "set_look_locked"):
            page.set_look_locked(running)
        self.banner.set_theme_locked(running or self.is_busy())      # the sun / moon switch grays out and says why
        if not running and getattr(self, "_look_waiting", None):
            QTimer.singleShot(0, self._apply_waiting_look)
        outgoing, incoming = (self.run_options, self.stop_button) if running else (self.stop_button, self.run_options)
        had_focus = outgoing.hasFocus()
        self.stop_button.setEnabled(running and not getattr(self, "_stop_requested", False))
        incoming.setVisible(True)
        outgoing.setVisible(False)
        if had_focus:
            incoming.setFocus()

    def _apply_waiting_look(self) -> None:
        """The look and language changes made while a run went on, now it has ended (LOOK_KEYS)."""
        if self.is_busy():
            return          # another run started in between: they wait for that one
        keys, self._look_waiting = set(getattr(self, "_look_waiting", None) or ()), set()
        if not keys:
            return
        self._sync_general_page_combos()
        if keys - {"ui_language"}:
            theme.set_strong_outlines(bool(self.settings.is_high_contrast_outlines))
            self._apply_look_if_changed()
        if "ui_language" in keys:
            self.change_language(str(self.settings.ui_language))

    def stop_processing(self) -> None:
        if not self.is_processing():
            return
        title, text = S.STOP_PROCESS_CONFIRM if isinstance(S.STOP_PROCESS_CONFIRM, tuple) else ("Confirmation", "Stop the current process?")
        worker = self.worker
        # the question is a choice (Settings, General): a user who stops runs on purpose turns it off
        if bool(getattr(self.settings, "is_confirm_stop", True)):
            answer = QMessageBox.question(self, tr(title), tr(text), QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        else:
            answer = QMessageBox.Yes
        # the run may have ended while the question was open (or a Retry on CPU started another):
        # the answer stops only the run it was asked about, and only while it still runs
        if answer == QMessageBox.Yes and worker is not None and self.worker is worker:
            self.worker.stop()
            # Stop is said once: the button goes off, and the progress text is kept from writing
            # over "Stopping" on Start
            self._stop_requested = True
            self._end_time_left()
            self.stop_button.setEnabled(False)
            if self.reporter is not None:
                try:
                    self.reporter.status_text.disconnect(self.start_button.setText)
                except (RuntimeError, TypeError):
                    pass
            self.start_button.setText(tr(S.STOP_PROCESSING))
            self.announce(tr(S.STOP_PROCESSING))

    def _on_finished(self, result) -> None:
        # the window leaves its processing state whatever happens below: an error in the report (a
        # setting json cannot write, the error dialog) must never leave the worker set
        retry_on_cpu = False
        has_outputs = False
        ran = None          # the run's own tool, read below (a failure before it opens no player for AutoMashup)
        try:
            self._end_time_left()
            if self.automashup_window is not None:
                self.automashup_window.set_busy(False)
            self.banner.set_level(BannerWidget.IDLE_LEVEL)
            self.start_button.setEnabled(True)
            self.start_button.setText(tr(S.START_PROCESSING))
            self.progress.setValue(100 if result.ok else 0)
            self.last_result = result
            # the stems stay on offer to AutoMashup until the next run that makes stems (a remix that
            # AutoMashup saved is a run too, and it does not take their place)
            from uvr6.tools import automashup_results

            self.last_stems_bundle = automashup_results.stems_bundle(result) or self.last_stems_bundle
            has_outputs = bool(result.outputs.outputs or _playable(result.written_files))
            self.results_button.setEnabled(has_outputs)
            # a run that neither finished nor was stopped failed, with or without an exception (a tool
            # whose model is gone, inputs that could not be read): it is never silent
            failed = not result.ok and not result.cancelled
            if result.cancelled:
                self.announce(tr("Processing stopped"))
            elif result.ok:
                self.announce(tr("Processing complete: {0} file(s) written").format(len(result.written_files)))
            elif failed:
                self.announce(tr("Processing failed: {0}").format(error_title(getattr(result, "report", None))))
            if result.ok or result.cancelled:
                self._chime(ok=result.ok)
            # an AutoMashup run that finished opens the Mashup Console on its remix,
            # never after a Stop or an error.
            # The run's own tool (the job's copy of the settings), not the tool on screen now
            ran = getattr(getattr(getattr(self.worker, "job", None), "settings", None), "chosen_audio_tool", None)
            if result.ok and not result.cancelled and ran == c.AUTOMASHUP:
                QTimer.singleShot(0, self.open_automashup)
            retry_on_cpu = False
            if failed:
                self._chime(ok=False)
                error = result.error
                if error is None:
                    failed_inputs = [os.path.basename(str(p)) for p in (getattr(result, "failed_inputs", None) or [])]
                    error = RuntimeError("The process did not finish. The console shows where it stopped."
                                         + (f" Files not processed: {', '.join(failed_inputs)}" if failed_inputs else ""))
                report = getattr(result, "report", None)
                # the run's own process method and settings (the job's copy taken at Start), not the
                # workflow or the values on screen now: the user may have moved on while it ran
                job = getattr(self.worker, "job", None)
                run_settings = getattr(job, "settings", None) or self.settings
                self.last_error_text = error_log_text(run_settings.chosen_process_method, error,
                                                      json.dumps(run_settings.preset_dict(), indent=2), report)
                try:
                    # the Process Log of this run lives in memory only: it goes into the file a user
                    # sends (the profile's batch sizes, the device, every fallback are in it)
                    from uvr6.inference import process_log

                    self.last_error_text += "\n\nProcess Log\n" + process_log.LOG.text()[-12000:]
                except Exception:  # noqa: BLE001
                    pass
                self._write_error_log()
                if self.settings_dialog is not None:
                    # the page may be open already: it shows the new error now, not at its next opening
                    self.settings_dialog.set_error_text(self.last_error_text)
                if result.error is not None:
                    # the dialog for an exception: a run that only ended unfinished has said why in the console
                    retry_on_cpu = self._show_error(error, report, result)
        finally:
            self._finished_job = getattr(self.worker, "job", None)     # what Retry on CPU runs again
            self.worker = None      # the thread deletes itself once it has finished
            self._stop_requested = False
            self.start_button.setEnabled(True)
            self.start_button.setText(tr(S.START_PROCESSING))
            self._show_run_state()
            self._release_reporter()
            self._progress_reset.start()
        released, self._results_released = getattr(self, "_results_released", False), False
        # never after AutoMashup: its Mashup Console opens with the remix (above), and the same remix in a
        # second player would play over it
        if result.ok and has_outputs and self.settings.is_open_results_player and ran != c.AUTOMASHUP:
            self.open_results(result, activate=False)     # a window opening by itself takes no focus
        elif released and self.results_window is not None and self.results_window.isVisible():
            # the player let go of its stems for this run's Replace: it shows the results again,
            # this run's when it saved any, else the ones it had
            if has_outputs:
                self.open_results(result, activate=False)
            else:
                self.results_window.reload()
        if retry_on_cpu:
            self._retry_on_cpu(result)

    def _start_failed(self, error: BaseException) -> None:
        """A run that could not even be prepared (an Audio Tool whose libraries would not load, say) says so
        as a failed run does: the error dialog with Open Error Log, the Error Log and last_error.txt, and
        the traceback in uvr6.log. Start did nothing at all before (a tester's recording of 13 December
        2026, Align Inputs: no line, no dialog, nothing in the log)."""
        log.error("the run could not be prepared", exc_info=(type(error), error, error.__traceback__))
        try:
            self.last_error_text = error_log_text(self.settings.chosen_process_method, error,
                                                  json.dumps(self.settings.preset_dict(), indent=2))
            self._write_error_log()
            if self.settings_dialog is not None:
                self.settings_dialog.set_error_text(self.last_error_text)
        except Exception:  # noqa: BLE001 (the dialog still says what went wrong)
            log.exception("the Error Log could not be written")
        self._show_error(error, None, None)

    # --- a failed run: the category, the words, the way out ------------------------------------------
    def _show_error(self, error, report, result) -> bool:
        """The error dialog: the failure's category as its title, a plain explanation under it, and
        Open Error Log, Retry on CPU (only when the run was on a GPU and the failure is one of the
        hardware kinds UVR recognizes) and Close. Returns True when the user chose Retry on CPU."""
        message = friendly_error(error, report)
        box = QMessageBox(self)
        box.setWindowTitle(error_title(report))
        box.setText(message)
        # UVR's own glyph instead of the stock Fusion triangle: a circled exclamation
        # mark on the icon set's 24 unit grid with its 2 unit round strokes (the make of help.svg),
        # in the theme's warning colour, sharp at the screen's pixel ratio
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QColor, QPainter, QPen, QPixmap

        t = theme.current()
        side = theme.pixel(32)
        ratio = self.devicePixelRatioF()
        glyph = QPixmap(int(round(side * ratio)), int(round(side * ratio)))
        glyph.setDevicePixelRatio(ratio)
        glyph.fill(Qt.transparent)
        painter = QPainter(glyph)
        painter.setRenderHint(QPainter.Antialiasing)
        unit = side / 24.0
        painter.setPen(QPen(QColor(t.warning), 2 * unit, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawEllipse(QRectF(3 * unit, 3 * unit, 18 * unit, 18 * unit))
        painter.drawLine(QPointF(12 * unit, 7.5 * unit), QPointF(12 * unit, 13 * unit))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(t.warning))
        painter.drawEllipse(QPointF(12 * unit, 17.2 * unit), 1.25 * unit, 1.25 * unit)
        painter.end()
        box.setIconPixmap(glyph)
        open_log = box.addButton(tr("Open Error Log"), QMessageBox.ActionRole)
        retry = None
        if report is not None and report.retry_on_cpu_possible and getattr(result, "remaining_inputs", None):
            retry = box.addButton(tr("Retry on CPU"), QMessageBox.AcceptRole)
        close = box.addButton(tr("Close"), QMessageBox.RejectRole)
        box.setDefaultButton(close)
        box.setEscapeButton(close)
        self._error_box = box      # held while the dialog is up
        box.exec()
        clicked = box.clickedButton()
        self._error_box = None
        box.deleteLater()          # a box per failed run is never left as a child of the window
        if clicked is open_log:
            from uvr6.ui.dialogs.settings_dialog import PAGE_ERROR

            self.open_settings(PAGE_ERROR)
            return False
        return retry is not None and clicked is retry

    def _retry_on_cpu(self, result) -> None:
        """Run the inputs the failed job never finished again with GPU Conversion off for this run
        only (the user's setting stays): the same models, the same settings, on the CPU."""
        remaining = list(getattr(result, "remaining_inputs", None) or [])
        if not remaining or self.is_processing():
            return
        # the failed job itself: a model, method or tool changed while it
        # ran does not decide what the rest of the files go through
        self.start_processing(override_settings={"is_gpu_conversion": False}, input_paths=remaining,
                              base_job=getattr(self, "_finished_job", None))

    def _release_reporter(self) -> None:
        """The job's reporter and its two prompts are for one job: the prompts are children of the
        window and would stay, with the reporter's connections, until it closed."""
        reporter = self.reporter
        if reporter is None:
            return
        for prompt in (reporter.conflict_prompt, reporter.question_prompt):
            if prompt is not None:
                prompt.deleteLater()
        reporter.conflict_prompt = None
        reporter.question_prompt = None
        self.reporter = None

    def _reset_progress_if_idle(self) -> None:
        if not self.is_processing():
            self.progress.setValue(0)

    def _write_error_log(self) -> None:
        try:
            self.ctx.paths.logs_dir.mkdir(parents=True, exist_ok=True)
            with open(self.ctx.paths.logs_dir / "last_error.txt", "w", encoding="utf-8") as f:
                f.write(self.last_error_text)
        except OSError:
            pass

    def _chime(self, ok: bool) -> None:
        if not self.settings.is_task_complete:
            return
        try:
            from PySide6.QtMultimedia import QSoundEffect

            path = theme.RESOURCES / "sounds" / ("complete_chime.wav" if ok else "fail_chime.wav")
            if not path.is_file():
                return
            effect = QSoundEffect(self)
            effect.setSource(QUrl.fromLocalFile(str(path)))
            effect.setVolume(0.6)
            effect.play()
            self._last_chime = effect
        except Exception as e:
            log.debug("chime unavailable: %s", e)

    # ------------------------------------------------------------------ window state
    @property
    def _ui_state_file(self) -> Path:
        return self.ctx.paths.user_data_dir / "ui_state.json"

    def _load_ui_state(self) -> None:
        """The window where the last session left it, at the size the user gave it, or at its default
        size: a size the window gave itself (a drawer, a screen) is never saved as
        the user's, so the window opens the same every launch until the user resizes it."""
        restored = user_sized = False
        try:
            data = json.loads(self._ui_state_file.read_text())
            if not isinstance(data, dict):
                raise ValueError(f"a {type(data).__name__} where the window state was expected")
            geometry = data.get("geometry")
            if geometry:
                if not isinstance(geometry, str):
                    raise ValueError(f"a {type(geometry).__name__} where the window geometry was expected")
                from PySide6.QtCore import QByteArray

                restored = self.restoreGeometry(QByteArray.fromBase64(geometry.encode()))
            user_sized = bool(data.get("user_sized"))
        except OSError:
            pass            # no file yet: the first start
        except Exception as e:  # noqa: BLE001 (the window's place is never worth a failed start)
            # a file of any shape (cut short, hand edited, nested past what the parser takes) is
            # no file: the window opens at its default size and writes a good one when it closes
            log.warning("ui_state.json could not be used (%s: %s), the window opens at its default size",
                        type(e).__name__, str(e)[:200])
            restored = user_sized = False
        self._user_resized = restored and user_sized
        if not self._user_resized and not (self.isMaximized() or self.isFullScreen()):
            # the rows are laid out at the default width first (a row measured at Qt's narrow
            # starting width would wrap and count taller than it will be), then the height is decided
            self.resize(self._preferred_width(), self.height())
            self.layout().activate()
            wanted = self.preferred_size()
            self.resize(wanted)
            self._sized_to = wanted
        self._apply_drawer_limits()      # the bounds for the height the window opens at, before Qt lays it out

    def resize(self, *args) -> None:
        """A size given from outside before the first show (by the application) is the caller's
        choice: the window keeps it instead of deciding its own size again at the show. Qt's own
        resizes do not pass through here, so a layout growing the window is not mistaken for one."""
        if self._sized_to is not None and not self._shown_once and not self._self_resizing:
            self._sized_to = None
        super().resize(*args)

    def _save_ui_state(self) -> None:
        try:
            self._ui_state_file.parent.mkdir(parents=True, exist_ok=True)
            self._ui_state_file.write_text(json.dumps({
                "geometry": bytes(self.saveGeometry().toBase64()).decode(),
                "user_sized": bool(self._user_resized),
            }))
        except OSError:
            pass

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._drop_carried_block()      # a picture of the rows under a sliding drawer is of the old size
        if self.isMaximized() or self.isFullScreen():
            self._state_size = QSize(event.size())
        # the way back from a maximise (or full screen) is no more the user's size than the
        # maximise was: a maximise and restore is never saved as a size the user chose
        leaving_state = getattr(self, "_state_size", None) is not None and event.oldSize() == self._state_size \
            and not (self.isMaximized() or self.isFullScreen())
        if leaving_state:
            self._state_size = None
        if (not self._self_resizing and self.isVisible() and event.oldSize().isValid() and event.oldSize().height() > 0
                and not leaving_state
                and not self.isMaximized() and not self.isFullScreen() and not getattr(self, "_restyling", False)):
            # the user (or the window manager) sized the window: the size is theirs, and it is saved.
            # A maximize, or the growth a larger UI scale forces, is not their choice of size.
            old, least = event.oldSize(), self.minimumSize()
            if old.width() < least.width() or old.height() < least.height():
                # the window stood under its minimum: the minimum grew it, nobody chose this size.
                # A sized window remembers the size it had, as after a larger Text Size
                if self._user_resized and self._size_before_growth is None:
                    self._size_before_growth = QSize(old)
            else:
                self._user_resized = True
                self._size_before_growth = None     # the new size is the one to keep
                self._page_grown = 0                # and the pages grow from it
        if self._shown_once and self._apply_console_floor():
            self._apply_window_minimum()
        self._fit_splitter()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_body_minimum()          # the screen's room is known exactly once the frame is
        self._apply_screen_budget()
        own_first = not self._shown_once and self._sized_to is not None and not self._user_resized
        self._shown_once = True
        if own_first:
            # at the size it gave itself before the show (no caller chose one): decided again for
            # the screen it actually opened on (another monitor has another budget), and exactly,
            # now that the rows are laid out as they will stay. The polished console's rows are
            # taller than the plain ones the size was first measured with, so the pane's bound of
            # before the show can be a few pixels too generous, and with a drawer open on the tallest
            # tool (the last session's) the layout could push the window past its default size.
            # The bounds are decided for the height the window will have, and nothing Qt resizes
            # in here is the user's.
            self._self_resizing = True
            try:
                floor_changed = self._apply_console_floor()
                wanted = self.preferred_size()
                if floor_changed or wanted != self.size():
                    self._apply_drawer_limits(ceiling=wanted.height())   # the minimum follows first
                    self._refresh_layouts()
                    self.resize(min(wanted.width(), self.max_width()), min(wanted.height(), self.max_height()))
            finally:
                self._self_resizing = False
        elif self._apply_console_floor():
            self._apply_drawer_limits()     # the polished console's rows are taller than the plain ones
        self._fit_on_screen()
        handle = self.windowHandle()
        if handle is not None and not getattr(self, "_screen_watched", False):
            self._screen_watched = True
            handle.screenChanged.connect(self._on_screen_changed)
        QTimer.singleShot(0, self._fit_splitter)
        self._schedule_tab_order()
        if not self._devices_probed:
            # The probe's worker imports torch (seconds, half a gigabyte). Started after the first
            # paint, the window is up and usable while that happens.
            self._devices_probed = True
            QTimer.singleShot(PROBE_DELAY_MS, self._probe_devices)

    # --- the keyboard's order ---------------------------------------------------------------------
    def _schedule_tab_order(self) -> None:
        """The Tab order follows the layout (reading order), re-chained shortly after anything that
        changes what is on the window: the workflow, the tool, the model's drawer."""
        timer = getattr(self, "_tab_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(60)
            timer.timeout.connect(self._order_tabs)
            self._tab_timer = timer
        timer.start()

    def _order_tabs(self) -> None:
        # not while a fade runs: the re-chain and the naming walk take about 20 ms on slow hardware, and
        # 60 ms after a mode change they would fall in the middle of its fade as a held frame.
        # The timer simply comes back once the window is still
        try:
            from uvr6.ui import state_fade

            fader = getattr(state_fade, "_fader", None)
            if fader is not None and fader.fades and self.isVisible():
                self._tab_timer.start()
                return
        except Exception:  # noqa: BLE001 (a failed check never holds the Tab order back)
            pass
        if self.isVisible():
            self._tab_chain = order_tabs(self)
            self.ctx.hints.name_unnamed()     # a control a rebuilt surface made is named with its topic's title

    def tab_chain(self) -> list:
        """The controls in the order Tab visits them."""
        return list(getattr(self, "_tab_chain", []))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == event.Type.WindowStateChange and self.isVisible():
            QTimer.singleShot(0, self._fit_splitter)      # maximized: the drawers' bound is the window
        elif event.type() == event.Type.ActivationChange:
            if self.isActiveWindow():
                # the drive of the last folder is started now, so it is turning when a Select button is clicked
                folder_wake.nudge(getattr(self.settings, "lastDir", "") or "")
            else:
                try:        # a drag of the console's grip whose release went to another window
                    self.splitter.handle(1).end_hold()
                except (AttributeError, RuntimeError):
                    pass

    def _on_screen_changed(self, _screen=None) -> None:
        """The window moved to another monitor (or its scaling changed). Nothing happens yet: a drag
        between monitors crosses the edge more than once and the native drag must not be fought
        with resizes and moves. The change counts once the signal has been quiet for
        SCREEN_SETTLE_MS."""
        self._screen_timer.start()

    def _settle_screen_change(self) -> None:
        """The screen change, applied once: the budget of the new screen, the window fitted to it
        (its size and position kept where the screen allows), the owned windows fitted once."""
        if self.windows.is_moving():
            self._screen_timer.start()       # still being dragged: once it settles
            return
        self._screen_settles += 1
        self._apply_screen_budget(force=True)
        self._fit_on_screen()
        self.windows.fit_all()
        self._fit_splitter()

    def screen_settle_count(self) -> int:
        """How many screen changes were applied."""
        return self._screen_settles

    def _fit_on_screen(self) -> None:
        """A window taller or wider than its screen allows is brought within it (a saved size from a
        larger monitor, a move to a smaller one), and kept inside the available area. The size and
        the position are preserved where the screen allows: only what does not fit is shrunk or
        moved, and the emergency scroll (the bounds) stays the last resort."""
        if not self.isVisible() or self.isMaximized() or self.isFullScreen():
            return
        room = room_for(self)
        if self.width() > room.width() or self.height() > room.height():
            self._refresh_layouts()      # the window's own minimum follows the bounds of this screen first
            self._self_resize(min(self.width(), room.width()), min(self.height(), room.height()))
        frame = self.frameGeometry()
        app = QApplication.instance()
        if app is not None and screen_override() is None:
            # a window the user parked across two monitors stays there: only a window no screen
            # holds any part of is brought back
            on_screen = any(s.availableGeometry().intersects(frame) for s in app.screens())
            if on_screen and app.screenAt(frame.center()) is not None:
                return
        rect = self.windows.keep_on_screen(frame, self)
        if rect.topLeft() != frame.topLeft():
            self.move(rect.topLeft())

    def console_note(self, text: str) -> None:
        """A line from a panel (an analysis result, a note about the run) for the console."""
        if text:
            shown = self.console.toPlainText()
            line = text if text.endswith("\n") else text + "\n"
            if self.is_processing() and shown and not shown.endswith("\n"):
                # a run's last line waits for its "Done!" ("File 1/4 Saving Vocals stem..."), so the
                # note goes above the waiting line, which stays the last one and stays whole
                from PySide6.QtGui import QTextCursor

                bar = self.console.verticalScrollBar()
                at_end = bar.value() >= bar.maximum()
                cursor = QTextCursor(self.console.document())
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock)
                cursor.insertText(line)
                if at_end:
                    bar.setValue(bar.maximum())
                return
            # a run ends on "Time Elapsed: ..." with no line break (UVR5's console): a note after it
            # starts on a line of its own instead of being glued to it
            lead = "\n" if shown and not shown.endswith("\n") else ""
            self.console.write(lead + line)

    def close_blocker(self) -> tuple[str, str] | None:
        """Why UVR can't close now, as (title, text) for a warning box, or None when it can. Asked at a
        close and before an update starts (the patch installer needs UVR closed)."""
        running = (tr(S.EXIT_PROCESS_ERROR[0]) if isinstance(S.EXIT_PROCESS_ERROR, tuple) else tr("Process Running"),
                   tr(S.EXIT_PROCESS_ERROR[1]) if isinstance(S.EXIT_PROCESS_ERROR, tuple) else tr("Stop the current process before closing."))
        if not self.is_processing() and self.is_busy():
            # AutoMashup is making a remix: its separation runs on a thread of its own, and closing would
            # take the networks away under it. As for a run: stop it first
            return running
        if self.is_processing() and getattr(self, "_stop_requested", False):
            # UVR5's halting message: Stop was said already, the run is winding down
            return tr(S.EXIT_HALTED_PROCESS_ERROR[0]), tr(S.EXIT_HALTED_PROCESS_ERROR[1])
        if self.is_processing():
            return running
        if self.settings_dialog is not None and self.settings_dialog.is_downloading():
            return tr("Download in Progress"), tr("A model is still downloading. Please stop the download before "
                                                  "you close UVR. You can start it again later, and it will continue where it left off.")
        if self.install_dialog is not None and getattr(self.install_dialog, "is_installing", lambda: False)():
            return tr("Install in Progress"), tr("A model is still being installed. Please wait for it to finish "
                                                 "before you close UVR.")
        return None

    def closeEvent(self, event: QCloseEvent) -> None:
        blocked = self.close_blocker()
        if blocked is not None:
            QMessageBox.warning(self, *blocked)
            event.ignore()
            return
        for window in (self.results_window, self.help_window, self.settings_dialog, self.input_manager,
                       self.tool_input_manager, self.automashup_window, getattr(self, "gated_dialog", None),
                       getattr(getattr(self.settings_dialog, "downloads", None), "gated_dialog", None)):
            if window is not None:
                window.close()
        if self.uvr5_import_window is not None:
            self.uvr5_import_window.done(0)     # a transfer stops at once, no file is left half written
        if self.results_window is not None:
            self.results_window.shutdown()    # the audio thread
        if self.automashup_window is not None:
            self.automashup_window.shutdown()    # its audio thread
            self.automashup_window.release_analysis()    # a song analysis in flight finishes on its own
        if self.ctx.waveforms is not None:
            self.ctx.waveforms.stop()
        self.banner.shutdown()    # a loop of banner frames being rendered finishes on its own
        self.tools.shutdown()     # a Key & Tempo analysis in flight finishes on its own
        if self.ctx.models_loaded is not None:
            self.ctx.models_loaded.release()    # the network kept between jobs goes with the window
        # background lookups (model info, device probe, catalog) finish on their own
        for worker in self._background:
            worker.detach()
        self._background = []
        if self.settings_dialog is not None:
            self.settings_dialog.detach_workers()
        notify = getattr(self.ctx, "process_log_notify", None)
        if notify is not None:
            from uvr6.inference import process_log

            process_log.LOG.remove_listener(notify)     # it was registered for the life of the process
            self.ctx.process_log_notify = None
            self.ctx.process_log_listening = False
        self.ctx.save_settings()
        self._save_ui_state()
        self.ctx.registry.save_cache()
        # this process's own working folders, and nothing else: another UVR that is running keeps
        # its per model stems and its clips (uvr6.paths: one folder per process)
        for folder in (self.ctx.paths.ensemble_temp_dir, self.ctx.paths.sample_clip_dir):
            shutil.rmtree(folder, ignore_errors=True)
        event.accept()
