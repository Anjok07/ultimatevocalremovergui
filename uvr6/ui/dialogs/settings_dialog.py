"""The Settings window: a sidebar of pages instead of UVR5's notebook of
stacked frames. Every page is bound to the same Settings object as the
main window, so changes apply immediately.

Pages:
    General             output format, general process options, GPU device, sample mode, help hints
    VR Architecture     UVR5 "Advanced VR Options"
    MDX-Net             UVR5 "Advanced MDX-Net Options" (both tabs)
    Installed Models    UVR5 "Change Model Defaults": a model's raw name, UID and alias
    Demucs              UVR5 "Advanced Demucs Options"
    Ensemble            UVR5 "Ensemble Customization Options"
    Secondary Models    per architecture secondary models and scales
    Pre-process / Vocal Splitter
    Align Inputs        UVR5 "Alignment Tool Options" (and the Key & Tempo Match settings)
    Process Log         what every recent run did
    Error Log           the last error with the settings dump

A page is a title, then flat sections: a GROUP HEADING row
with its hairline rule before each group, every row in ONE form, so the
page has one label edge at the margin and one control edge, whatever the
group. The field labels are the inline FIELD LABEL of the main window's
grid, the control column is capped at the grid's column width, and the
page title is the sidebar's name for the page.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLayout, QListWidget, QMenu, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QSpacerItem, QStackedWidget, QVBoxLayout, QWidget,
)


class SharedButtonRow(QWidget):
    """Buttons that share one row, each taking an equal part of it, or stand one under another,
    each the full width, when the row is too narrow for all of them side by side (a large Text
    Size, a long translation). Side by side, three wide buttons at the largest Text Size would
    push the whole page past the window's right edge."""

    def __init__(self, buttons, gap: int, parent: QWidget | None = None):
        super().__init__(parent)
        self._buttons = list(buttons)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSizeConstraint(QLayout.SetNoConstraint)     # the row's minimum is minimumSizeHint's
        self.grid.setSpacing(gap)
        self._columns = 0
        self._place(len(self._buttons))

    def _needed(self) -> int:
        """The width the buttons take side by side."""
        gaps = self.grid.horizontalSpacing() * max(0, len(self._buttons) - 1)
        return sum(b.sizeHint().width() for b in self._buttons) + gaps

    def _place(self, columns: int) -> None:
        columns = max(1, columns)
        if columns == self._columns:
            return
        self._columns = columns
        for button in self._buttons:
            self.grid.removeWidget(button)
        for index, button in enumerate(self._buttons):
            self.grid.addWidget(button, index // columns, index % columns)
        for column in range(len(self._buttons)):
            self.grid.setColumnStretch(column, 1 if column < columns else 0)
        self.updateGeometry()

    def _fit(self, width: int) -> None:
        if width > 0:
            self._place(len(self._buttons) if self._needed() <= width else 1)

    def stacked(self) -> bool:
        return self._columns == 1 and len(self._buttons) > 1

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        # the row may narrow to its widest button: then the buttons stand one under another
        widest = max((b.sizeHint().width() for b in self._buttons), default=0)
        return QSize(widest, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._fit(event.size().width())
        super().resizeEvent(event)

    def event(self, event) -> bool:
        # a new Text Size or language changes the buttons' widths without resizing the row
        if event.type() == QEvent.LayoutRequest:
            self._fit(self.width())
        return super().event(event)

from uvr6 import constants as c
from uvr6.audio import levels as L
from uvr6.audio import output as O
from uvr6.platform import open_path
from uvr6.ui import edge_fade, i18n, theme
from uvr6.ui import strings as S
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import SYSTEM_LANGUAGE, tr, tr_noop
from uvr6.ui.widgets.common import (
    CheckRow, OptionCombo, SectionLabel, group_heading, hint_label, section_label, set_flag, title_label,
)
from uvr6.ui.widgets.menu_button import SummaryButton
from uvr6.ui.widgets.numeric import NumberCombo, SliderSpin, number_box

# Page keys stay English (the help window and the error texts refer to them), the sidebar shows tr(key).
from uvr6.ui.pages import (  # noqa: E402  (re-exported: the windows import them from here)
    PAGE_ALIGN, PAGE_DEMUCS, PAGE_DOWNLOADS, PAGE_ENSEMBLE, PAGE_ERROR, PAGE_GENERAL, PAGE_MDX, PAGE_MODELS,
    PAGE_PREPROC, PAGE_PROCESS_LOG, PAGE_ROFORMER, PAGE_SECONDARY, PAGE_TIME_PITCH, PAGE_VR, PAGES, page_key,
)

CONTROL_WIDTH = 300     # the cap on a page's control column at scale 1.0 (about the grid's column width)


def confirm_removal(parent, title: str, text: str) -> bool:
    """UVR5's "Confirm Removal" question before a saved ensemble or saved setting is removed."""
    from PySide6.QtWidgets import QMessageBox

    answer = QMessageBox.question(parent, title, text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
    return answer == QMessageBox.Yes


class _Page(QWidget):
    """A scrollable page: the title, then flat sections in one form.

    ``section(title)`` adds a GROUP HEADING row (the hairline rule under it) to the page's one
    QFormLayout and returns that form, so every label of the page starts at the page margin and
    every control at one edge. A break row before every heading but the first puts two row gaps
    between a group's last control and the next heading. The margins are the shared surface rule
    (``windows.surface_margins``), and the right margin reserves the scroll bar's width while the
    bar is hidden, so the content ends on the same edge on every page.

    A page whose settings are in uvr6.settings.sections.PAGE_SECTIONS ends with Reset This Page:
    ``reset_page_requested`` carries the page key, the window asks first."""

    reset_page_requested = Signal(str)

    def __init__(self, ctx: UIContext, title: str, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.page_key = title
        self.reset_page_button: QPushButton | None = None
        self.donate_button: QPushButton | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setFocusPolicy(Qt.NoFocus)          # the page's controls take the keyboard, not the page
        self.scroll.setAccessibleName(tr(title))
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # content wraps, it never scrolls sideways
        self.body = QWidget()
        self.layout_ = QVBoxLayout(self.body)
        self.title = title_label(title)
        self.layout_.addWidget(self.title)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll)
        self.edge_fade = edge_fade.attach(self.scroll)     # a page taller than the window ends softly
        self.form: QFormLayout | None = None     # made by the first section (a page without sections has none)
        self.forms: list[QFormLayout] = []
        self.headings: list[SectionLabel] = []
        self.capped: list[QWidget] = []          # the controls held to CONTROL_WIDTH
        self._button_rows: list[QHBoxLayout] = []
        self._reserved = -1                      # the right margin's share for the hidden scroll bar
        self._margin_timer = QTimer(self)
        self._margin_timer.setSingleShot(True)
        self._margin_timer.setInterval(0)
        self._margin_timer.timeout.connect(self._sync_margins)
        self.body.installEventFilter(self)
        self.rescale()

    def rescale(self) -> None:
        t = theme.current()
        self._apply_margins()
        self.layout_.setSpacing(t.row_gap + 2)
        for form in self.forms:
            form.setHorizontalSpacing(t.margin)
            form.setVerticalSpacing(t.row_gap)
        width = theme.pixel(CONTROL_WIDTH)
        for widget in self.capped:
            widget.setFixedWidth(width)
        for hl in self._button_rows:
            hl.setSpacing(t.inline_gap)
        self._dress_donate()

    # --- the margins -------------------------------------------------------------------------------
    def _bar_reserve(self) -> int:
        """The width the hidden scroll bar would take, so the content's right edge never depends on it."""
        from uvr6.ui.windows import scroll_bar_width

        return 0 if self.scroll.verticalScrollBar().isVisibleTo(self.scroll) else scroll_bar_width()

    def _apply_margins(self) -> None:
        from uvr6.ui.windows import surface_margins

        side, top = surface_margins()
        self._reserved = self._bar_reserve()
        self.layout_.setContentsMargins(side, top, side + self._reserved, top)

    def _sync_margins(self) -> None:
        if self._bar_reserve() != self._reserved:
            self._apply_margins()
        # the window's least width follows this page's content whenever its layout changes, not only
        # when the page is shown: Secondary Models fills its rows after it is shown and would grow
        # past the window, cut at the right
        window = self.window()
        fit = getattr(window, "_fit_page_minimum", None)
        if fit is not None and getattr(window, "stack", None) is not None and window.stack.currentWidget() is self:
            fit()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.body and event.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest):
            self._margin_timer.start()      # once the scroll area has decided about its bar
        return super().eventFilter(obj, event)

    # --- the sections ---------------------------------------------------------------------------------
    def _form(self) -> QFormLayout:
        if self.form is None:
            self.form = QFormLayout()
            self.form.setContentsMargins(0, 0, 0, 0)
            self.form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.form.setFormAlignment(Qt.AlignTop | Qt.AlignLeft)
            self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            self.layout_.addLayout(self.form)
            self.forms.append(self.form)
            self.rescale()
        return self.form

    def section(self, title: str) -> QFormLayout:
        """A group: its heading row (with the rule) in the page's form, which is returned for the rows."""
        form = self._form()
        if self.headings:
            # a break row: an empty spacer, so the heading sits two row gaps under the group before it
            form.addItem(QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Fixed))
        heading = group_heading(title)
        form.addRow(heading)
        self.headings.append(heading)
        return form

    def finish(self) -> None:
        from uvr6.settings import sections as SEC

        if SEC.PAGE_SECTIONS.get(self.page_key) and self.reset_page_button is None:
            # the last row of the page, under a break like a section's: a quiet action, never a field
            form = self._form()
            form.addItem(QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Fixed))
            self.reset_page_button = self.action(tr_noop("Reset This Page"), lambda: self.reset_page_requested.emit(self.page_key),
                                                 topic="reset_page")
            self.reset_page_button.setObjectName("reset_page_button")
            # Donate in the other corner of the same row: a standard button, as quiet as Reset This
            # Page, with a see-through heart beside the word (UVR5's donate heart)
            self.donate_button = self.action(DONATE_TEXT, open_donation_page, hint=DONATE_HINT)
            self.ctx.hints.help_topic(self.donate_button, "donate")     # F1, the button keeps its own hint
            self.donate_button.setObjectName("donate_button")
            self._dress_donate()
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(theme.current().inline_gap)
            hl.addWidget(self.reset_page_button)
            hl.addStretch(1)
            hl.addWidget(self.donate_button)
            form.addRow(row)
            self._button_rows.append(hl)
        self.layout_.addStretch(1)

    def _dress_donate(self) -> None:
        """The heart beside Donate, in the theme's icon colours at the current size (again on every restyle),
        level with the word: its middle on the middle of the word's capitals (icons.label_drop)."""
        from uvr6.ui import icons

        if self.donate_button is not None:
            self.donate_button.setIconSize(icons.icon_size())
            self.donate_button.setIcon(icons.themed_icon(DONATE_ICON))
            drop = icons.label_drop(self.donate_button)
            if drop:
                self.donate_button.setIcon(icons.themed_icon(DONATE_ICON, drop=drop))

    def heading_texts(self) -> list[str]:
        """The group headings of the page, in order."""
        return [heading.text() for heading in self.headings]

    # helpers bound to settings
    def row_label(self, label: str, transform=None) -> SectionLabel:
        """An inline FIELD LABEL for a form row. ``transform`` is accepted for the callers that
        pass one (str.title for UVR5's capital strings) and not used: the label's case follows the theme."""
        return section_label(label, inline=True)

    def cap(self, widget: QWidget) -> QWidget:
        """Hold a control to the control column's width: every capped field of a page is one width
        (a number box as wide as a dropdown), so the column has one left edge and one right edge
        and nothing reads as narrower or wider than its neighbours."""
        self.capped.append(widget)
        widget.setFixedWidth(theme.pixel(CONTROL_WIDTH))
        return widget

    def set_row_enabled(self, widget: QWidget, enabled: bool) -> None:
        """Enable or disable a control and its field label together (a label stays in its heading
        colour only while its control is live)."""
        widget.setEnabled(enabled)
        for form in self.forms:
            label = form.labelForField(widget)
            if label is not None:
                label.setEnabled(enabled)

    def note_row(self, form: QFormLayout, label: QLabel) -> QLabel:
        """A line of notes under the options of a section, across the whole width of the page."""
        label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        form.addRow(label)
        return label

    def status_row(self, form: QFormLayout, label: QLabel) -> QLabel:
        """A SUPPORTING line under a row, in the control column (it reads as part of that control).
        It takes the column's whole width (the capped controls do not), wrapping only when it must."""
        label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        form.addRow("", label)
        return label

    def _hint(self, widgets, key: str, hint: str | None, topic: str | None) -> None:
        """The help of a control: the topic named, else the topic keyed by the setting, else a literal."""
        from uvr6.ui import help_topics

        found = topic or (key if help_topics.has_topic(key) else None)
        if found is None and hint is None:
            found_topic = help_topics.topic_for_setting(key)
            found = found_topic.key if found_topic is not None else None
        for widget in widgets:
            if found:
                self.ctx.hints.topic(widget, found)
            elif hint:
                self.ctx.hints.add(widget, hint)

    def combo(self, form: QFormLayout, label: str, key: str, options, hint: str | None = None,
              editable: bool = False, pattern: str | None = None, transform=None, coerce=None, display=None,
              accept=None, topic: str | None = None) -> OptionCombo:
        combo = OptionCombo(options, editable=editable)
        self.ctx.binder.bind_combo(combo, key, pattern=pattern, coerce=coerce, display=display, accept=accept)
        lbl = self.row_label(label, transform)
        lbl.setBuddy(combo)
        form.addRow(lbl, self.cap(combo))
        self._hint((lbl, combo), key, hint, topic)
        return combo

    def spin(self, form: QFormLayout, label: str, key: str, minimum, maximum, step=1, decimals: int | None = None,
             special: str | None = None, hint: str | None = None, suffix: str = "", transform=None,
             topic: str | None = None):
        """A number bound to ``key``; ``special`` reserves the minimum. Every number is an editable dropdown,
        a NumberCombo with UVR5's values or the usual ones for the setting, still typeable
        (no box with arrows by itself). It stores what a spin box would store."""
        box = number_box(minimum, maximum, key, step=step, decimals=decimals, special=special, suffix=suffix)
        self.ctx.binder.bind_spin(box, key, special=special)
        lbl = self.row_label(label, transform)
        lbl.setBuddy(box)
        form.addRow(lbl, self.cap(box))
        self._hint((lbl, box), key, hint, topic)
        return box

    def check(self, form: QFormLayout, text: str, key: str, hint: str | None = None, topic: str | None = None) -> QCheckBox:
        row = CheckRow(tr(text))
        i18n.bind_text(row, text)
        self.ctx.binder.bind_check(row.box, key)
        form.addRow(row)
        self._hint((row.box, row.label), key, hint, topic)
        return row.box

    def lock_to_profile(self, form: QFormLayout, key: str, box) -> None:
        """A box the performance profile may decide (the batch sizes, the MDX segment size): shown
        disabled with the profile's value in its Help Hint while it does, free under Custom. The
        same lock the Advanced Controls drawer shows (uvr6.ui.profile_locks), refreshed whenever the
        profile, the device choice or the probed device changes."""
        if not hasattr(self, "_profile_locks"):
            self._profile_locks: dict = {}
            self.ctx.signals.profile_changed.connect(self.refresh_profile_locks)
        self._profile_locks[key] = (box, form.labelForField(box))
        self.refresh_profile_locks()

    def refresh_profile_locks(self) -> None:
        from uvr6.ui.profile_locks import apply_profile_locks

        locks = getattr(self, "_profile_locks", None)
        if locks:
            apply_profile_locks(self.ctx, locks)

    def profile_locked_keys(self) -> list[str]:
        """The keys of this page's boxes the profile decides right now."""
        from uvr6.ui.profile_locks import profile_plan

        locks = getattr(self, "_profile_locks", {})
        return [key for key in locks if key in profile_plan(self.ctx)[1].values]

    def _augmentation_section(self) -> QFormLayout:
        """TTA, Process Left and Right Separately and shift averaging, the same keys for every
        architecture that has them (the MDX-Net, Roformer & MDX23C and Demucs pages: the VR page has
        TTA and Process Left and Right Separately in its own section)."""
        from uvr6.inference import augment as AUG

        a = self.section("Inference Enhancements")
        self.check(a, "TTA", "is_tta")
        self.check(a, "Process Left and Right Separately", "is_split_channels")
        self.combo(a, "Shift Averaging", "shift_averaging", list(AUG.SHIFT_MODES))
        self.spin(a, "BigShifts Passes", "bigshifts_passes", 1, AUG.MAX_BIGSHIFTS_PASSES)
        self.spin(a, "Shift Step", "bigshifts_step", 0.05, 30.0, 0.25, decimals=2, suffix=" s")
        return a

    def action(self, text: str, slot, hint: str | None = None, role: str | None = None,
               topic: str | None = None) -> QPushButton:
        """A button at its own width (an action, not a field), with its help."""
        btn = QPushButton()
        i18n.bind_text(btn, text)
        if role:
            btn.setProperty("role", role)
        btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        btn.clicked.connect(slot)
        if topic:
            self.ctx.hints.topic(btn, topic)
        elif hint:
            self.ctx.hints.add(btn, hint)
        return btn

    def button(self, form: QFormLayout, text: str, slot, hint: str | None = None, role: str | None = None,
               topic: str | None = None) -> QPushButton:
        """An action on a row of its own, left on the page margin."""
        btn = self.action(text, slot, hint, role, topic)
        form.addRow(btn)
        return btn

    @staticmethod
    def wide(btn: QPushButton) -> QPushButton:
        """A button that takes the width it is given (a full width row, a share of a row)."""
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        return btn

    def button_row(self, form: QFormLayout, buttons, stretch: bool = True) -> QWidget:
        """Several actions on one row, inline_gap apart, left on the page margin (or sharing the
        whole row when ``stretch`` is False and the buttons are wide)."""
        if not stretch:
            row = SharedButtonRow(buttons, theme.current().inline_gap)
            form.addRow(row)
            self._button_rows.append(row.grid)
            return row
        row = QWidget()
        hl = QHBoxLayout(row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(theme.current().inline_gap)
        for btn in buttons:
            hl.addWidget(btn, 1 if not stretch else 0)
        if stretch:
            hl.addStretch(1)
        form.addRow(row)
        self._button_rows.append(hl)
        return row


# the help of every control lives in uvr6.ui.help_topics: one text, two levels

DONATE_TEXT = tr_noop("Donate")
DONATE_HINT = tr_noop('Opens the official UVR "Buy Me a Coffee" page in your browser for project donations!')
DONATE_ICON = "heart_outline.svg"


def open_donation_page() -> None:
    """UVR's official Buy Me a Coffee page (the link UVR5's heart opened), in the default browser."""
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    QDesktopServices.openUrl(QUrl(c.DONATE_LINK_BMAC))


class GeneralPage(_Page):
    reset_requested = Signal()
    restart_requested = Signal()
    help_requested = Signal()
    shortcuts_requested = Signal()      # the Keyboard Shortcuts entry of the Help Guide
    uvr5_import_requested = Signal()    # Bring Over from UVR5
    update_check_requested = Signal()   # Check for Updates

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_GENERAL, parent)

        fmt = self.section("Output Format")
        self.combo(fmt, "WAV Type", "wav_type_set", c.WAV_TYPE)
        # the format specific encoder controls: each one follows the output format chosen on the main window
        self.mp3_bitrate = self.combo(fmt, "MP3 Bitrate", "mp3_bit_set", c.MP3_BIT_RATES)
        self.flac_level = self.spin(fmt, "FLAC Compression Level", "flac_compression_level",
                                    O.FLAC_MIN_LEVEL, O.FLAC_MAX_LEVEL)
        self.flac_level.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.preserve_metadata = self.check(fmt, "Preserve source metadata", "is_preserve_metadata")
        self.ctx.binder.changed.connect(self._on_setting_changed)
        self._format_rows()

        # Output levels: the last stage of every stem UVR writes (uvr6.inference.finishing)
        levels = self.section("Output Levels")
        self.normalize_check = self.check(levels, S.NORMALIZE_OUTPUT_TEXT, "is_normalization")
        self.normalize_target = self.spin(levels, "Target", "normalize_target_db", L.MIN_TARGET_DB, L.MAX_TARGET_DB,
                                          step=0.5, decimals=1, suffix=" dBFS")
        self.normalize_mode = self.combo(levels, "Mode", "normalize_mode", list(L.NORMALIZE_MODES))
        self.limiter_check = self.check(levels, "Limiter", "is_limiter")
        self.limiter_ceiling = self.spin(levels, "Ceiling", "limiter_ceiling_db", L.MIN_CEILING_DB, L.MAX_CEILING_DB,
                                         step=0.5, decimals=1, suffix=" dB")
        self.limiter_true_peak = self.check(levels, "BS.1770 True Peak", "limiter_true_peak")
        for box in (self.normalize_target, self.normalize_mode, self.limiter_ceiling):
            box.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.normalize_check.toggled.connect(self._level_rows)
        self.limiter_check.toggled.connect(self._level_rows)
        self._level_rows()

        general = self.section("General Process Settings")
        self.check(general, S.SAVE_TO_INPUT_PATH_TEXT, "is_save_to_input_path")
        self.check(general, S.SETTINGS_TEST_MODE_TEXT, "is_testing_audio")
        self.check(general, S.MODEL_TEST_MODE_TEXT, "is_add_model_name")
        self.check(general, S.GENERATE_MODEL_FOLDER_TEXT, "is_create_model_folder")
        self.check(general, S.ACCEPT_ANY_INPUT_TEXT, "is_accept_any_input")
        self.check(general, S.NOTIFICATION_CHIMES_TEXT, "is_task_complete")
        self.check(general, S.ENABLE_HELP_HINTS_TEXT, "help_hints_var")

        device = self.section("Device and Performance")
        self.device_combo = OptionCombo([c.DEFAULT])
        self.ctx.binder.bind_combo(self.device_combo, "device_set")
        lbl = self.row_label("GPU Device")
        lbl.setBuddy(self.device_combo)
        device.addRow(lbl, self.cap(self.device_combo))
        self.ctx.hints.topic(lbl, "device_set")
        self.ctx.hints.topic(self.device_combo, "device_set")
        self.gpu_check = self.check(device, S.GPU_CONVERSION_MAIN_LABEL, "is_gpu_conversion")
        from uvr6.inference import device as devices_

        self.directml_check = None
        if c.IS_WINDOWS and devices_.directml_installed():
            # only in a copy of UVR that carries DirectML: without it the box does nothing
            self.directml_check = self.check(device, "Use DirectML (experimental, non-NVIDIA GPUs)", "is_use_directml")
        # the performance profile: memory for throughput, never quality (uvr6.inference.performance)
        from uvr6.inference import performance as P

        self.profile_combo = self.combo(device, "Performance Profile", "performance_profile", list(P.PROFILES))
        # GPU Safe Mode: go easy on a weak or troubled card (uvr6.inference.gpu_guard)
        from uvr6.inference import gpu_guard as G

        self.safe_mode_combo = self.combo(device, "GPU Safe Mode", "gpu_safe_mode", list(G.MODES))
        # what was detected and what the profile does, under the options, each on a line of its own
        # with its heading: "Torch Version:", "GPU:", "Notes:". The device
        # lines are not bound to a source text (a language switch would put the placeholder back
        # over the description the probe has set): they are redone from the probe's description.
        # The notes follow the language, the settings and the probe.
        self._device_description: str | None = None
        self.device_status = self.note_row(device, hint_label("", translate=False))
        i18n.bind(self.device_status, self._show_device_status)
        self.profile_status = self.note_row(device, hint_label("", translate=False))
        i18n.bind(self.profile_status, self.refresh_profile_status)
        self.ctx.signals.profile_changed.connect(self.refresh_profile_status)

        ui = self.section("Interface")
        self.scale_combo = OptionCombo()
        self._scale_keys = list(theme.SCALE_OPTIONS)
        i18n.bind(self.scale_combo, self._retranslate_scale)
        self.scale_combo.setCurrentIndex(self._scale_keys.index(theme.scale_label(float(ctx.settings.ui_scale))))
        self.scale_combo.currentIndexChanged.connect(
            lambda i: self.ctx.binder.set_value("ui_scale", theme.SCALE_OPTIONS[self._scale_keys[i]]))
        lbl = self.row_label("Text Size")
        lbl.setBuddy(self.scale_combo)
        ui.addRow(lbl, self.cap(self.scale_combo))
        self.ctx.hints.topic(lbl, "ui_scale")
        self.ctx.hints.topic(self.scale_combo, "ui_scale")
        self.theme_combo = OptionCombo(list(theme.THEMES))
        self.theme_combo.setCurrentText(ctx.settings.ui_theme if ctx.settings.ui_theme in theme.THEMES else theme.DEFAULT_THEME)
        self.theme_combo.currentTextChanged.connect(lambda _t: None if getattr(self.theme_combo, "retranslating", False) else self.ctx.binder.set_value("ui_theme", self.theme_combo.currentText()))
        lbl = self.row_label("Theme")
        lbl.setBuddy(self.theme_combo)
        ui.addRow(lbl, self.cap(self.theme_combo))
        self.ctx.hints.topic(lbl, "ui_theme")
        self.ctx.hints.topic(self.theme_combo, "ui_theme")
        # the Font below Theme: the theme's colours stay, only the letters change
        self.font_combo = OptionCombo(list(theme.FONT_CHOICES))
        self.font_combo.setCurrentText(theme.shown_font(str(ctx.settings.ui_theme), str(ctx.settings.ui_font or "")))
        self.font_combo.currentTextChanged.connect(lambda _t: None if getattr(self.font_combo, "retranslating", False) else self.ctx.binder.set_value("ui_font", self.font_combo.currentText()))
        lbl = self.row_label("Font")
        lbl.setBuddy(self.font_combo)
        ui.addRow(lbl, self.cap(self.font_combo))
        self.ctx.hints.topic(lbl, "ui_font")
        self.ctx.hints.topic(self.font_combo, "ui_font")
        self.language_combo = OptionCombo()
        # a language someone else made is installed and removed under the list (uvr6/ui/dialogs/install_language.py)
        self.language_button = SummaryButton()
        self.language_button.set_title("More Languages")
        self.language_button.line_up_with_lists()
        self.language_menu = QMenu(self.language_button)
        self.install_language_action = self.language_menu.addAction("", self._install_language)
        self.remove_language_actions = []           # one for each installed pack
        self.language_template_action = self.language_menu.addAction("", self._save_language_template)
        self.language_button.setMenu(self.language_menu)
        i18n.bind(self.language_combo, self._retranslate_languages)
        self.language_combo.currentIndexChanged.connect(self._on_language)
        lbl = self.row_label("Language")
        lbl.setBuddy(self.language_combo)
        ui.addRow(lbl, self.cap(self.language_combo))
        self.ctx.hints.topic(lbl, "ui_language")
        self.ctx.hints.topic(self.language_combo, "ui_language")
        ui.addRow("", self.cap(self.language_button))
        self.ctx.hints.topic(self.language_button, "ui_language")
        self.combo(ui, "Stop Button Icon", "stop_icon", [tr_noop("Circle"), tr_noop("Square")])
        self.check(ui, "Open Advanced Controls on the main window", "is_show_advanced_main")
        self.check(ui, "Animate the banner", "is_animate_banner")
        self.check(ui, "Show progress on the startup screen", "is_splash_progress")
        self.check(ui, "Keep UVR windows centered on the main window", "is_keep_windows_centered")
        self.check(ui, "Open the Finished Results player when processing completes", "is_open_results_player")
        self.check(ui, "Play the sound while dragging across a waveform", "is_audible_scrub")
        self.check(ui, "Verbose Mode", "is_show_timings")
        self.check(ui, "Ask before stopping a process", "is_confirm_stop")
        self.check(ui, "Offer to save a report after a crash", "is_offer_crash_report")
        # the anonymous daily count (uvr6/daily_count.py), every platform: the last of these check boxes
        self.daily_count_check = self.check(ui, "Count this copy", "is_daily_count")

        # Accessibility: Reduce motion, the screen reader announcements, the stronger outlines,
        # and the list of the keyboard shortcuts
        access = self.section("Accessibility")
        self.reduce_motion_check = self.check(access, "Reduce motion", "is_reduce_motion")
        self.announce_check = self.check(access, "Announce progress to screen readers", "is_screen_reader_announcements")
        self.outlines_check = self.check(access, "High contrast outlines", "is_high_contrast_outlines")
        self.shortcuts_button = self.action(tr_noop("Keyboard Shortcuts"), self.shortcuts_requested.emit, topic="keyboard_shortcuts")
        access.addRow(self.wide(self.shortcuts_button))

        sample = self.section("Sample Mode")
        self.sample_check = self.check(sample, "Sample Mode", "model_sample_mode")
        self.sample_duration = SliderSpin(1, 120, suffix=" s")
        self.ctx.binder.bind_slider(self.sample_duration.slider, "model_sample_mode_duration")
        self.sample_slider = self.sample_duration.slider
        self.sample_label = self.row_label("Clip Duration")
        self.sample_label.setBuddy(self.sample_duration)
        sample.addRow(self.sample_label, self.cap(self.sample_duration))
        self.ctx.hints.topic(self.sample_duration, "model_sample_mode_duration")
        self.ctx.hints.topic(self.sample_duration.slider, "model_sample_mode_duration")
        self.ctx.hints.topic(self.sample_label, "model_sample_mode_duration")

        # the application's actions: the three folders share one
        # row across the page, the guide, the reset and the restart are full width buttons stacked
        # under it, then the one line of trust.
        # Before them, UVR5's Delete User Saved Setting (its Settings window, tab 2)
        saved = self.section("Saved Settings")
        self.saved_settings = OptionCombo([])
        saved_label = self.row_label("Saved Setting")
        saved_label.setBuddy(self.saved_settings)
        saved.addRow(saved_label, self.cap(self.saved_settings))
        self.delete_setting_button = self.button(saved, S.DELETE_USER_SAVED_SETTING_TEXT, self._delete_saved_setting,
                                                 role="danger", topic="delete_saved_setting")
        for widget in (saved_label, self.saved_settings):
            self.ctx.hints.topic(widget, "delete_saved_setting")
        self.ctx.signals.presets_changed.connect(self._fill_saved_settings)
        self._fill_saved_settings()

        actions = self.section("Application")
        self.cli_path_check = self._cli_path_row(actions)
        folder_buttons = [self.action(text, slot, hint=tip) for text, slot, tip in (
            (S.OPEN_APPLICATION_DIRECTORY_TEXT, lambda: open_path(self.ctx.paths.base_dir), tr_noop("Opens the folder UVR runs from")),
            (S.OPEN_MODELS_FOLDER_TEXT, lambda: open_path(self.ctx.paths.models_dir), tr_noop("Opens the folder the models live in")),
            (tr_noop("Open User Data Folder"), lambda: open_path(self.ctx.paths.user_data_dir),
             tr_noop("Opens the folder with your settings, presets, favorites and logs")))]
        # F1 opens each button's own Help Guide entry, the hint above stays
        for btn, key in zip(folder_buttons, ("open_application_directory", "open_models_folder", "open_user_data_folder")):
            self.ctx.hints.help_topic(btn, key)
        folders = [self.wide(btn) for btn in folder_buttons]
        self.button_row(actions, folders, stretch=False)
        self.help_button = self.action(tr_noop("Open Help Guide"), self.help_requested.emit, topic="help_guide")
        # UVR6 installs beside UVR5: its models, settings and saved settings come over here
        self.uvr5_import_button = self.action(tr_noop("Bring Over from UVR5..."), self.uvr5_import_requested.emit,
                                              topic="uvr5_import")
        # Check for Updates reads Restart to Update while an update waits for UVR's close (show_update_ready)
        from uvr6 import app_update

        self._update_ready = app_update.pending_at_close() is not None
        self.update_button = self.action("", self.update_check_requested.emit, topic="check_for_updates")
        i18n.bind(self.update_button, self._update_button_text)
        self.logs_button = self.action(tr_noop("Save Logs for Support..."), self._save_support_logs,
                                       topic="save_support_logs")
        self.reset_button = self.action(S.RESET_ALL_SETTINGS_TO_DEFAULT_TEXT, self.reset_requested.emit, role="danger",
                                        hint=tr_noop("Puts every setting back to its default, after a confirmation. The input list and the output folder stay."))
        self.restart_button = self.action(S.RESTART_APPLICATION_TEXT, self.restart_requested.emit,
                                          hint=tr_noop("Closes UVR and starts it again with the current settings."))
        self.ctx.hints.help_topic(self.reset_button, "reset_all_settings")
        self.ctx.hints.help_topic(self.restart_button, "restart_application")
        self.auto_update_check = None
        for btn in (self.help_button, self.update_button, self.logs_button, self.uvr5_import_button, self.reset_button, self.restart_button):
            actions.addRow(self.wide(btn))
            if btn is self.update_button:
                if sys.platform == "win32":
                    # Update UVR Automatically, right under Check for Updates: Windows only, where the update
                    # notice carries the patch of each build. A click is the user's answer: the question at
                    # start is not asked any more
                    self.auto_update_check = self.check(actions, "Update UVR automatically", "is_auto_update_app")
                    self.auto_update_check.clicked.connect(
                        lambda: self.ctx.binder.set_value("is_auto_update_asked", True))
        actions.addRow(hint_label(S.RUNS_LOCALLY_TEXT))
        self.finish()

    def _update_button_text(self) -> None:
        self.update_button.setText(tr(S.RESTART_TO_UPDATE_TEXT if self._update_ready else S.CHECK_FOR_UPDATES_TEXT))

    def show_update_ready(self, ready: bool) -> None:
        """An update waits for UVR's close (Restart to Update), or not (Check for Updates)."""
        if bool(ready) != self._update_ready:
            self._update_ready = bool(ready)
            self._update_button_text()

    CLI_PATH_TEXT = tr_noop("Add UVR to the command line (PATH)")

    def _fill_saved_settings(self) -> None:
        names = self.ctx.presets.list_settings()
        current = self.saved_settings.currentText()
        self.saved_settings.blockSignals(True)
        self.saved_settings.clear()
        self.saved_settings.addItems(names)
        if current in names:
            self.saved_settings.setCurrentText(current)
        self.saved_settings.blockSignals(False)
        self.saved_settings.setEnabled(bool(names))
        self.delete_setting_button.setEnabled(bool(names))

    def _delete_saved_setting(self) -> None:
        name = self.saved_settings.currentText()
        if not name:
            return
        title, text = S.DELETE_ENS_ENTRY
        if not confirm_removal(self, tr(title), tr(text)):
            return
        self.ctx.presets.delete_settings(name)
        self.ctx.signals.presets_changed.emit()

    def _cli_path_row(self, form: QFormLayout) -> QCheckBox | None:
        """Add UVR to the command line: the folder of UVR_CLI.exe on the
        user's PATH, or off it again. Only in the installed Windows application, where there is a
        UVR_CLI.exe to run (uvr6.platform.cli_path). The box shows the PATH as it is now, and is not
        a setting of the settings file: the installers read and write the same choice."""
        from uvr6.platform import cli_path

        self._cli_folder = cli_path.cli_folder()
        if not self._cli_folder:
            return None
        row = CheckRow(tr(self.CLI_PATH_TEXT))
        i18n.bind_text(row, self.CLI_PATH_TEXT)
        try:
            row.box.setChecked(cli_path.is_on(self._cli_folder))
        except OSError:
            row.box.setChecked(False)
        row.box.toggled.connect(self._on_cli_path)
        form.addRow(row)
        self._hint((row.box, row.label), "", None, "command_line_path")
        return row.box

    def _on_cli_path(self, on: bool) -> None:
        from uvr6.platform import cli_path

        try:
            cli_path.set_on(self._cli_folder, on)
        except OSError as e:
            box = self.cli_path_check
            box.blockSignals(True)
            box.setChecked(not on)
            box.blockSignals(False)
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, tr(self.CLI_PATH_TEXT),
                                tr("UVR was unable to change your PATH.\n\n{0}\n\nNothing was changed. "
                                   "Please try again, or add the folder by hand:\n{1}").format(e, self._cli_folder))
            return
        if on:
            message = tr("UVR_CLI now works in any new command window. Windows that are already open need to be "
                         "closed and opened again.")
        else:
            message = tr("UVR was taken off your PATH. New command windows won't find UVR_CLI anymore.")
        notify = getattr(self.window(), "notify", None)
        if callable(notify):
            notify(message)

    def _on_setting_changed(self, key: str, _value) -> None:
        if key == "save_format":
            self._format_rows()
        elif key in ("performance_profile", "is_gpu_conversion", "device_set", "is_use_directml"):
            self.refresh_profile_status()
        elif key in ("ui_theme", "ui_font", "ui_scale", "ui_language"):
            # another writer (the banner's sun and moon switch, a preset, a reset) changed it: the
            # combo shows the setting again, so picking the old value is a change once more
            self._show_interface_settings()

    def set_look_locked(self, locked: bool) -> None:
        """Text Size, Theme, Font, Language and High contrast outlines are off while a job runs, and say why
        (main_window.LOOK_KEYS: no theme change during a separation)."""
        tip = tr("Theme, Font, Text Size and Language can be changed when processing is done.") if locked else ""
        for name in ("scale_combo", "theme_combo", "font_combo", "language_combo", "language_button", "outlines_check"):
            widget = getattr(self, name, None)
            if widget is None:
                continue
            try:
                widget.setEnabled(not locked)
                if locked:
                    widget.setToolTip(tip)
            except RuntimeError:
                continue
        if not locked:
            # the controls get their help tooltip back (an empty one would wipe it)
            self.ctx.hints.retranslate()

    def _show_interface_settings(self) -> None:
        """The Text Size, Theme and Language combos set from the settings, without writing back."""
        if not hasattr(self, "language_combo"):
            return          # the page is still being built: the combos read the settings when they are made
        s = self.ctx.settings
        try:
            scale_index = self._scale_keys.index(theme.scale_label(float(s.ui_scale)))
        except (TypeError, ValueError):
            scale_index = self.scale_combo.currentIndex()
        name = s.ui_theme if s.ui_theme in theme.THEMES else theme.DEFAULT_THEME
        for combo, apply in ((self.scale_combo, lambda: self.scale_combo.setCurrentIndex(scale_index)),
                             (self.theme_combo, lambda: self.theme_combo.setCurrentText(name)),
                             (self.font_combo, lambda: self.font_combo.setCurrentText(
                                 theme.shown_font(name, str(s.ui_font or "")))),
                             (self.language_combo,
                              lambda: self.language_combo.setCurrentIndex(self._language_index()))):
            combo.blockSignals(True)
            try:
                apply()
            finally:
                combo.blockSignals(False)

    def _format_rows(self) -> None:
        """The MP3 bit rate and the FLAC level are always editable, whatever format the main window
        has chosen: a user sets them up ahead of time, and each applies when its format is saved."""
        self.set_row_enabled(self.mp3_bitrate, True)
        self.set_row_enabled(self.flac_level, True)

    def _level_rows(self, *_args) -> None:
        """The target and the mode follow Normalize Output, the ceiling and the detector follow Limiter."""
        on = self.normalize_check.isChecked()
        self.set_row_enabled(self.normalize_target, on)
        self.set_row_enabled(self.normalize_mode, on)
        limiter = self.limiter_check.isChecked()
        self.set_row_enabled(self.limiter_ceiling, limiter)
        self.limiter_true_peak.setEnabled(limiter)

    def _retranslate_scale(self) -> None:
        current = max(0, self.scale_combo.currentIndex())
        self.scale_combo.blockSignals(True)
        self.scale_combo.clear()
        self.scale_combo.addItems([tr(k) for k in self._scale_keys])
        self.scale_combo.setCurrentIndex(current)
        self.scale_combo.blockSignals(False)

    def _retranslate_languages(self) -> None:
        """The Language list and the menu under it: again after a language change, and when a pack came or went."""
        names = i18n.language_choices()
        self._language_codes = [SYSTEM_LANGUAGE] + list(names)
        self.language_combo.blockSignals(True)
        self.language_combo.clear()
        self.language_combo.addItem(tr("System default"))
        self.language_combo.addItems(list(names.values()))      # native language names, never translated
        self.language_combo.setCurrentIndex(self._language_index())
        self.language_combo.blockSignals(False)
        self._fill_language_menu()

    def _language_index(self) -> int:
        """The row of the Language list for the setting. A language pack that is gone means English."""
        chosen = str(self.ctx.settings.ui_language)
        if chosen not in self._language_codes:
            chosen = i18n.DEFAULT_LANGUAGE if chosen.startswith(i18n.PACK_PREFIX) else SYSTEM_LANGUAGE
        return self._language_codes.index(chosen)

    def _on_language(self, index: int) -> None:
        self.ctx.binder.set_value("ui_language", self._language_codes[index])

    def _fill_language_menu(self) -> None:
        from uvr6.ui import language_packs
        from uvr6.ui.dialogs import install_language as L

        self.install_language_action.setText(tr(L.INSTALL))
        self.language_template_action.setText(tr(L.TEMPLATE))
        for action in self.remove_language_actions:
            self.language_menu.removeAction(action)
            action.deleteLater()        # this may run inside its own click
        self.remove_language_actions = []
        for code in language_packs.installed():
            action = QAction(tr(L.REMOVE).format(language_packs.language_name(code)), self.language_menu)
            action.triggered.connect(lambda _on=False, c=code: self._remove_language(c))
            self.language_menu.insertAction(self.language_template_action, action)
            self.remove_language_actions.append(action)

    def _install_language(self) -> None:
        from uvr6.ui.dialogs import install_language as L

        found = L.install(self)
        if found is None:
            return
        setting, pack = found
        self._retranslate_languages()
        if setting == self.ctx.settings.ui_language:
            self.ctx.binder.changed.emit("ui_language", setting)        # the language in use was replaced: shown now
        elif L.ask_to_switch(self, pack):
            self.ctx.binder.set_value("ui_language", setting)

    def _remove_language(self, code: str) -> None:
        from uvr6.ui import language_packs
        from uvr6.ui.dialogs import install_language as L

        if not L.ask_to_remove(self, code):
            return
        if self.ctx.settings.ui_language == language_packs.setting_of(code):
            self.ctx.binder.set_value("ui_language", i18n.DEFAULT_LANGUAGE)
        L.remove(self, code)
        self._retranslate_languages()

    def _save_language_template(self) -> None:
        from uvr6.ui.dialogs import install_language

        install_language.save_template(self)

    def _save_support_logs(self) -> None:
        """Save Logs for Support: every log and the crash report in one zip file, where the user says."""
        from uvr6.ui.dialogs import support_report

        self.ctx.save_settings()        # the report shows the settings as they are now
        support_report.save_logs(self, self.ctx.paths.logs_dir, settings_file=self.ctx.paths.settings_file)

    def refresh_profile_status(self) -> None:
        """What the chosen profile does on this device, in a line under the combo."""
        from uvr6.inference import performance as P

        s = self.ctx.settings
        profile = str(getattr(s, "performance_profile", P.PROFILE_AUTO) or P.PROFILE_AUTO)
        gpu = getattr(self.ctx, "gpu_device_info", None)
        on_gpu = gpu is not None and bool(s.is_gpu_conversion)
        device = gpu if on_gpu else P.DeviceInfo(ram_bytes=P.system_ram_bytes())
        chosen = P.plan(profile, device)
        # short lines, one fact each: the GPU and the system first, then only what the profile
        # really changes (a line that says "Default" tells the user nothing)
        lines = self._device_lines(device, on_gpu)
        if profile == P.PROFILE_CUSTOM:
            lines.append(tr("Your Advanced Controls are used as they are."))
        elif not chosen.values and on_gpu and getattr(chosen, "policy", ""):
            # a backend whose batching is not measured (Apple Silicon, DirectML): the user's own
            # batch sizes run, and the line says why
            lines.append(tr("Your own batch sizes are used ({0}).").format(tr(chosen.policy)))
        else:
            names = {"batch_size": tr("VR batch size"), "mdx_batch_size": tr("MDX23C and Roformer batch size"),
                     "mdx_segment_size": tr("MDX segment size"), "is_mdx_c_seg_def": tr("model default segment"),
                     "is_split_mode": tr("Demucs split mode"), "segment": tr("Demucs segment"),
                     "apollo_chunk_size": tr("Apollo chunk size")}
            for key, value in chosen.values.items():
                if value == c.DEF_OPT:
                    continue        # left at Default: nothing to tell
                shown = tr("on") if value is True else tr("off") if value is False else str(value)
                lines.append(f"{names.get(key, key)}: {shown}")
        self.profile_status.setText(tr("Notes:") + "\n" + "\n".join(lines))

    @staticmethod
    def _device_lines(device, on_gpu: bool) -> list[str]:
        """Selected GPU: the card UVR uses, with its memory in brackets. System: the RAM."""
        gib = 1024 ** 3
        if on_gpu:
            gpu = str(device.name)
            if device.memory_bytes > 0:
                memory = tr("{0} GB unified memory") if device.backend == "mps" else tr("{0} GB VRAM")
                gpu = "%s (%s)" % (gpu, memory.format("%.0f" % (device.memory_bytes / gib)))
        else:
            gpu = tr("not in use, processing on the CPU")
        lines = [tr("Selected GPU: {0}").format(gpu)]
        if device.ram_bytes > 0:
            lines.append(tr("System: {0}").format(tr("{0} GB RAM").format("%.0f" % (device.ram_bytes / gib))))
        return lines

    def set_devices(self, devices: list[tuple[str, str]], description: str) -> None:
        current = self.ctx.settings.device_set
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        values = [v for v, _ in devices]
        self.device_combo.addItems(values)
        if current in values:
            self.device_combo.setCurrentText(current)
        else:
            self.device_combo.setCurrentIndex(0)
            self.ctx.binder.set_value("device_set", c.DEFAULT)
        self.device_combo.blockSignals(False)
        self._device_description = description
        self._show_device_status()
        # no usable GPU: the GPU options are shown disabled, as on the main window (the panels'
        # GPU Conversion box and the Run Options switch)
        usable = getattr(self.ctx, "is_gpu_available", None) is not False
        self.set_row_enabled(self.device_combo, usable)
        for box in (self.gpu_check, self.directml_check):
            if box is not None:
                box.setEnabled(usable)
                row = box.parentWidget()
                label = getattr(row, "label", None)
                if label is not None:
                    label.setEnabled(usable)
        # the probe has set ctx.gpu_device_info: the notes describe the card it found
        self.refresh_profile_status()

    def _show_device_status(self) -> None:
        """The probe's lines, or the placeholder until it has answered, in the current language."""
        if self._device_description is None:
            self.device_status.setText(tr("Detecting compute devices..."))
        else:
            self.device_status.setText(device_lines(self._device_description))


class VRPage(_Page):
    clear_cache = Signal(str)

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_VR, parent)
        f = self.section("VR Architecture")
        self.spin(f, S.WINDOW_SIZE_MAIN_LABEL, "window_size", 32, 8192, 32, transform=str.title)
        self.spin(f, S.AGGRESSION_SETTING_MAIN_LABEL, "aggression_setting", -100, 100, transform=str.title)
        # the batch size lives here (not in the drawer): the profile may lock it
        self.batch = self.spin(f, "Batch Size", "batch_size", 0, 64, special=c.DEF_OPT)
        self.lock_to_profile(f, "batch_size", self.batch)
        self.spin(f, S.POST_PROCESS_THRESHOLD_TEXT, "post_process_threshold", 0.0, 0.99, 0.05, decimals=2)
        self.check(f, S.ENABLE_TTA_TEXT, "is_tta")
        self.check(f, "Process Left and Right Separately", "is_split_channels")
        self.check(f, S.POST_PROCESS_TEXT, "is_post_process")
        self.check(f, S.HIGHEND_PROCESS_TEXT, "is_high_end_process")
        tools = self.section("Model Tools")
        self.button(tools, S.CLEAR_AUTOSET_CACHE_TEXT, lambda: self.clear_cache.emit(c.VR_ARCH_TYPE), topic="clear_autoset_cache")
        self.button(tools, S.OPEN_MODELS_FOLDER_TEXT, lambda: open_path(self.ctx.paths.vr_models_dir), topic="where_models_live")
        self.finish()


# UVR5 kept every MDX-Net, MDX23C and Roformer setting on one MDX-Net page. Here each network
# family has its own page, and each page says which models it is for. The settings both
# families read (the same keys) appear on both pages, in a group that says so. Which page a setting
# belongs on follows the backends: inference/backends/mdx.py and mdxc.py.
SHARED_MDX_NOTE = tr_noop("These settings are shared by MDX-Net and Roformer & MDX23C models. Changing one here "
                          "changes it on both pages.")


class _MdxFamilyPage(_Page):
    clear_cache = Signal(str)

    def _intro(self, text: str) -> None:
        """The line at the top of the page that says which models its settings are for."""
        self.layout_.addWidget(hint_label(text))

    def _shared_section(self) -> None:
        f = self.section("Shared Settings")
        f.addRow(hint_label(SHARED_MDX_NOTE))
        self.spin(f, "Shift Conversion Pitch", "semitone_shift", -20.0, 20.0, 1.0, decimals=1)
        self.check(f, S.SPECTRAL_INVERSION_TEXT, "is_invert_spec")
        self.check(f, S.DEMUD_TEXT, "is_demud")
        self.combo(f, "De-mudder Method", "demudder_method", c.DEMUD_OPTIONS)

    def _segment(self, form) -> None:
        segment = self.spin(form, S.SEGMENT_MDX_MAIN_LABEL, "mdx_segment_size", 0, 1000000, 32, special=c.DEF_OPT,
                            transform=str.title)
        segment.set_multiple(32)
        self.segment = segment
        self.lock_to_profile(form, "mdx_segment_size", segment)

    def _tools(self) -> None:
        tools = self.section("Model Tools")
        self.button(tools, S.CLEAR_AUTOSET_CACHE_TEXT, lambda: self.clear_cache.emit(c.MDX_ARCH_TYPE), topic="clear_autoset_cache")
        self.button(tools, S.OPEN_MODELS_FOLDER_TEXT, lambda: open_path(self.ctx.paths.mdx_models_dir), topic="where_models_live")


class MDXPage(_MdxFamilyPage):
    """The MDX-Net models (the .onnx and .ckpt models of the UVR-MDX-NET family)."""

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_MDX, parent)
        self._intro(tr_noop("These settings are for MDX-Net models, such as UVR-MDX-NET Inst HQ 5. "
                            "BS-Roformer, Mel-Band Roformer, MDX23C, SCNet and Bandit models have their own page, "
                            "Roformer & MDX23C."))
        f = self.section("MDX-Net")
        from uvr6.ui.widgets.numeric import is_number

        self.combo(f, "Volume Compensation", "compensate", c.VOL_COMPENSATION, editable=True,
                   accept=lambda text: text in c.VOL_COMPENSATION or is_number(text, 0.0, 100.0),
                   # a comma decimal ("1,035") cannot be read as a number by the run: it is stored
                   # with a point, the number that was meant
                   coerce=lambda text: text if text in c.VOL_COMPENSATION else text.replace(",", "."))
        self._segment(f)
        self.spin(f, "Overlap", "overlap_mdx", 0.0, 0.999, 0.05, decimals=3, special=c.DEF_OPT)
        self.combo(f, "Denoise Output", "denoise_option", c.MDX_DENOISE_OPTION)
        self.check(f, S.MATCH_FREQ_CUTOFF_TEXT, "is_match_frequency_pitch")
        h = self.section("Engine")
        self.check(h, "Run ONNX models with ONNX Runtime", "is_use_onnx_runtime")
        self._shared_section()
        self._augmentation_section()
        self._tools()
        self.finish()


class RoformerPage(_MdxFamilyPage):
    """The models of the MDX23C family that UVR5 listed under MDX-Net: MDX23C, BS-Roformer,
    Mel-Band Roformer, SCNet, Bandit (and the other networks that run through the same backend)."""

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_ROFORMER, parent)
        self._intro(tr_noop("These settings are for BS-Roformer, Mel-Band Roformer, MDX23C, SCNet and Bandit models. "
                            "MDX-Net models have their own page, MDX-Net."))
        g = self.section("Roformer & MDX23C")
        # the batch size lives here (not in the drawer): the profile may lock it
        self.batch = self.spin(g, "Batch Size", "mdx_batch_size", 0, 64, special=c.DEF_OPT)
        self.lock_to_profile(g, "mdx_batch_size", self.batch)
        self.spin(g, "Overlap", "overlap_mdx23", 2, 100)
        self.check(g, S.SEGMENT_DEFAULT_TEXT, "is_mdx_c_seg_def")
        # read by these models only when Segment Default is off (mdxc.py)
        self._segment(g)
        self.check(g, S.TORCH_INFERENCE_MODE_TEXT, "is_use_torch_inference_mode")
        self.check(g, S.COMBINE_STEMS_TEXT, "is_mdx23_combine_stems")
        self._shared_section()
        self._augmentation_section()
        self._tools()
        self.finish()


class DemucsPage(_Page):
    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_DEMUCS, parent)
        f = self.section("Demucs")
        self.segment = self.spin(f, "Segment", "segment", 0, 200, special=c.DEF_OPT)
        self.lock_to_profile(f, "segment", self.segment)
        self.spin(f, "Shifts", "shifts", 0, 20)
        self.spin(f, "Overlap", "overlap", 0.001, 0.999, 0.05, decimals=3)
        self.spin(f, "Shift Conversion Pitch", "semitone_shift", -20.0, 20.0, 1.0, decimals=1)
        self.check(f, S.SPLIT_MODE_TEXT, "is_split_mode")
        self.check(f, S.COMBINE_STEMS_TEXT, "is_demucs_combine_stems")
        self.check(f, S.SPECTRAL_INVERSION_TEXT, "is_invert_spec")
        self._augmentation_section()
        tools = self.section("Model Tools")
        self.button(tools, S.OPEN_MODELS_FOLDER_TEXT, lambda: open_path(self.ctx.paths.demucs_models_dir), topic="where_models_live")
        self.finish()


class EnsemblePage(_Page):
    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_ENSEMBLE, parent)
        f = self.section("Ensemble")
        self.check(f, S.SAVE_ALL_OUTPUTS_TEXT, "is_save_all_outputs_ensemble")
        self.check(f, S.APPEND_ENSEMBLE_NAME_TEXT, "is_append_ensemble_name")
        self.check(f, S.ENSEMBLE_WAVFORMS_TEXT, "is_wav_ensemble")
        from uvr6.audio import ensemble_algorithms as EA
        from uvr6.ui.panels import ensemble as EP

        spec = self.section("Spectrogram Settings")
        self.fft_size = self.combo(spec, "FFT Size", "ensemble_fft_size", [str(n) for n in EA.FFT_SIZES],
                                   coerce=int, display=lambda v: str(int(float(v or EA.DEFAULT_FFT_SIZE))))
        self.hop_size = self.combo(spec, "Hop Size", "ensemble_hop_divisor", [EA.hop_label(d) for d in EA.HOP_DIVISORS],
                                   coerce=EA.hop_divisor_of, display=lambda v: EA.hop_label(EA.hop_divisor_of(v)))
        self.combo(spec, "Length Handling", "ensemble_trim_shortest", list(EP.LENGTH_HANDLING),
                   coerce=EP.length_handling_value, display=EP.length_handling_label)
        # UVR5's Remove Saved Ensemble (its Settings window, tab 2)
        saved = self.section("Saved Ensembles")
        self.saved_ensembles = OptionCombo([])
        saved_label = self.row_label("Saved Ensemble")
        saved_label.setBuddy(self.saved_ensembles)
        saved.addRow(saved_label, self.cap(self.saved_ensembles))
        self.remove_ensemble_button = self.button(saved, S.REMOVE_SAVED_ENSEMBLE_TEXT, self._remove_saved_ensemble,
                                                  role="danger", topic="remove_saved_ensemble")
        for widget in (saved_label, self.saved_ensembles):
            self.ctx.hints.topic(widget, "remove_saved_ensemble")
        self.ctx.signals.presets_changed.connect(self._fill_saved_ensembles)
        self._fill_saved_ensembles()
        self.finish()
        self.ctx.binder.changed.connect(self._on_setting_changed)
        self._refresh_spectrum_rows()

    def _fill_saved_ensembles(self) -> None:
        names = self.ctx.presets.list_ensembles()
        current = self.saved_ensembles.currentText()
        self.saved_ensembles.blockSignals(True)
        self.saved_ensembles.clear()
        self.saved_ensembles.addItems(names)
        if current in names:
            self.saved_ensembles.setCurrentText(current)
        self.saved_ensembles.blockSignals(False)
        self.saved_ensembles.setEnabled(bool(names))
        self.remove_ensemble_button.setEnabled(bool(names))

    def _remove_saved_ensemble(self) -> None:
        name = self.saved_ensembles.currentText()
        if not name:
            return
        title, text = S.DELETE_ENS_ENTRY
        if not confirm_removal(self, tr(title), tr(text)):
            return
        self.ctx.presets.delete_ensemble(name)
        self.ctx.signals.presets_changed.emit()

    def _on_setting_changed(self, key: str, _value) -> None:
        if key == "is_wav_ensemble":
            self._refresh_spectrum_rows()

    def _refresh_spectrum_rows(self) -> None:
        """The FFT Size and the Hop Size do nothing while Ensemble Waveforms is on (as the drawer of
        the Ensemble panel already shows, and as their Help says)."""
        live = not bool(self.ctx.settings.is_wav_ensemble)
        self.set_row_enabled(self.fft_size, live)
        self.set_row_enabled(self.hop_size, live)


def _tagged_rows(tags: list[str], families: dict) -> list[tuple[str, str, str]]:
    """The rows of a model box from stored tags ("Demucs: v4 | htdemucs"): (tag, the model's name, its
    network tag). ``families`` maps a tag to its network ("Demucs v4"), resolved off the GUI thread by
    the window. A tag it does not know (a saved model since removed) takes its folder's network."""
    from uvr6.models import families as F

    by_arch = {c.VR_ARCH_TYPE: F.VR, c.MDX_ARCH_TYPE: F.MDX_NET, c.DEMUCS_ARCH_TYPE: F.DEMUCS}
    rows = []
    for tag in tags:
        arch, sep, name = str(tag).partition(c.ENSEMBLE_PARTITION)
        if not sep:
            arch, name = "", str(tag)
        family = (families or {}).get(tag) or by_arch.get(arch, "")
        rows.append((tag, name, family))
    return rows


def _with_saved(items: list[str], saved) -> list[str]:
    """The installed models of a model box, plus the saved one when it is not among them (a model
    removed or renamed since it was chosen): the box then names the model UVR still tries to use,
    as the console's note does, and choosing No Model Selected turns it off."""
    items = list(items)
    saved = str(saved or "")
    if saved and saved != c.NO_MODEL and saved not in items:
        items.append(saved)
    return items


class SecondaryModelsPage(_Page):
    """UVR5 menu_secondary_model: a group per architecture (three headed groups on
    one page, no tabs), a model and a scale per stem pair, and the switch that activates them."""

    STEMS = (("voc_inst", tr_noop("Vocals/Instrumental")), ("other", tr_noop("Other/No Other")), ("bass", tr_noop("Bass/No Bass")),
             ("drums", tr_noop("Drums/No Drums")))
    GROUPS = (("vr", tr_noop("VR Architecture")), ("mdx", tr_noop("MDX-Net")), ("demucs", tr_noop("Demucs")))

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_SECONDARY, parent)
        self.combos: dict[str, OptionCombo] = {}
        self.scales: dict[str, NumberCombo] = {}
        self.activate: dict[str, QCheckBox] = {}
        self._rows: list[QHBoxLayout] = []
        for prefix, title in self.GROUPS:
            form = self.section(title)
            for stem_key, stem_label in self.STEMS:
                combo = OptionCombo([c.NO_MODEL])
                self.combos[f"{prefix}_{stem_key}"] = combo
                self.ctx.binder.bind_combo(combo, f"{prefix}_{stem_key}_secondary_model")
                self.ctx.hints.topic(combo, "secondary_model")
                scale = number_box(0.0, 1.0, "secondary_model_scale", step=0.05, decimals=2)
                self.scales[f"{prefix}_{stem_key}"] = scale
                self.ctx.binder.bind_spin(scale, f"{prefix}_{stem_key}_secondary_model_scale")
                self.ctx.hints.topic(scale, "secondary_model_scale")
                scale.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                # the model at the control column's width, its scale beside it: one row, one edge
                row = QWidget()
                row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)   # the row takes the column, the combo its cap
                hl = QHBoxLayout(row)
                hl.setContentsMargins(0, 0, 0, 0)
                hl.addWidget(self.cap(combo), 1)        # the combo grows to its cap, the spacer takes the rest
                scale_label = self.row_label("Scale")
                scale_label.setBuddy(scale)
                self.ctx.hints.topic(scale_label, "secondary_model_scale")
                hl.addWidget(scale_label)
                hl.addWidget(scale)
                hl.addStretch(0)
                self._rows.append(hl)
                stem_lbl = self.row_label(stem_label)
                stem_lbl.setBuddy(combo)
                self.ctx.hints.topic(stem_lbl, "secondary_model")
                form.addRow(stem_lbl, row)
            self.activate[prefix] = self.check(form, S.ACTIVATE_SECONDARY_MODEL_TEXT, f"{prefix}_is_secondary_model_activate",
                                               topic="activate_secondary_model")
        self.rescale()
        self.finish()

    def rescale(self) -> None:
        super().rescale()
        t = theme.current()
        for hl in getattr(self, "_rows", ()):
            hl.setSpacing(t.inline_gap)
        for scale in getattr(self, "scales", {}).values():
            scale.setMinimumWidth(theme.pixel(84))

    def set_candidates(self, candidates: dict[str, list[str]]) -> None:
        """candidates maps 'voc_inst'/'other'/'bass'/'drums' to eligible model tags."""
        for key, combo in self.combos.items():
            stem_key = key.split("_", 1)[1]
            combo.blockSignals(True)
            # each model with its network tag, by network then name
            combo.set_model_rows([c.NO_MODEL], _tagged_rows(
                _with_saved(candidates.get(stem_key, []), self.ctx.settings.get(f"{key}_secondary_model")),
                candidates.get("families", {})))
            combo.blockSignals(False)
            # the saved model, not what the box showed before its list came (only No Model Selected
            # then, so a saved secondary model would read as none after a restart)
            self.ctx.binder.refresh(f"{key}_secondary_model")


class PreProcPage(_Page):
    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_PREPROC, parent)
        # one Pre-process Model for Demucs and for every multi-stem model with a Vocals stem (the
        # setting keys keep their UVR5 names so presets and settings files keep working)
        f = self.section("Pre-process Model")
        self.pre_proc = self.combo(f, "Pre-process Model", "demucs_pre_proc_model", [c.NO_MODEL])
        self.check(f, "Save Instrumental Mixture", "is_demucs_pre_proc_model_inst_mix")
        self.check(f, S.ACTIVATE_PRE_PROCESS_MODEL_TEXT, "is_demucs_pre_proc_model_activate")
        g = self.section("Vocal Splitter")
        self.splitter = self.combo(g, "Vocal Splitter Model", "set_vocal_splitter", [c.NO_MODEL])
        self.splitter_save = self.check(g, S.SAVE_SPLIT_VOCAL_INSTRUMENTALS_TEXT, "is_save_inst_set_vocal_splitter")
        self.splitter_on = self.check(g, S.ENABLE_VOCAL_SPLIT_MODE_TEXT, "is_set_vocal_splitter")
        h = self.section("De-reverb Vocals")
        self.deverb_opt = self.combo(h, "De-reverb", "deverb_vocal_opt", list(c.DEVERB_MAPPER.keys()))
        self.deverb_on = self.check(h, S.DEVERB_VOCALS_TEXT, "is_deverb_vocals")
        self.finish()
        self.ctx.binder.changed.connect(self._on_setting_changed)
        self._refresh_for_method()

    def _on_setting_changed(self, key: str, _value) -> None:
        if key == "chosen_process_method":
            self._refresh_for_method()

    def _refresh_for_method(self) -> None:
        """The Vocal Splitter and De-reverb Vocals never run in Ensemble Mode (as in UVR5, and as
        their Help says), so their controls are shown disabled there instead of looking live."""
        live = self.ctx.settings.chosen_process_method != c.ENSEMBLE_MODE
        for widget in (self.splitter, self.deverb_opt):
            self.set_row_enabled(widget, live)
        for box in (self.splitter_save, self.splitter_on, self.deverb_on):
            box.setEnabled(live)
            row = box.parentWidget()
            label = getattr(row, "label", None)
            if label is not None:
                label.setEnabled(live)

    def set_candidates(self, pre_proc: list[str], splitters: list[str], families: dict | None = None) -> None:
        for combo, items, key in ((self.pre_proc, pre_proc, "demucs_pre_proc_model"),
                                  (self.splitter, splitters, "set_vocal_splitter")):
            combo.blockSignals(True)
            # each model with its network tag, by network then name
            combo.set_model_rows([c.NO_MODEL], _tagged_rows(_with_saved(items, self.ctx.settings.get(key)), families or {}))
            combo.blockSignals(False)
            self.ctx.binder.refresh(key)    # the saved model (as the Secondary Models page)


class AlignPage(_Page):
    """Align Inputs: the mode and outputs, the engine's timing, matching and quality controls (the
    same ones the Advanced Controls drawer holds) and the UVR5 controls of the Legacy mode."""

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_ALIGN, parent)
        from uvr6.audio import alignment as al

        f = self.section("Align Inputs")
        self.combo(f, "Alignment Mode", "align_mode", list(al.ALIGN_MODES))
        self.check(f, S.SAVE_ALIGNED_TRACK_TEXT, "is_save_align")
        self.check(f, "Create Difference Track", "align_save_difference")
        t = self.section("Timing")
        self.combo(t, "Offset Search", "align_global_method", list(al.GLOBAL_METHODS))
        self.spin(t, "Max Offset", "align_max_offset", 0.1, 600.0, 1.0, decimals=1, suffix=" s")
        self.check(t, "Sub-sample Refinement", "align_subsample")
        self.check(t, "Clock Drift Correction", "align_drift")
        self.combo(t, "Local Timing Correction", "align_local_timing", list(al.LOCAL_MODES))
        self.spin(t, "Local Range", "align_local_range_ms", 1.0, 100.0, 1.0, decimals=1, suffix=" ms")
        self.spin(t, "Block Length", "align_block_ms", 20.0, 1000.0, 10.0, decimals=0, suffix=" ms")
        self.combo(t, "Interpolation", "align_interpolation", list(al.INTERPOLATIONS))
        m = self.section("Matching")
        self.combo(m, "Polarity", "align_polarity", list(al.POLARITIES))
        self.combo(m, "Level Matching", "align_level", list(al.LEVEL_MODES))
        self.spin(m, "Manual Gain", "align_manual_gain_db", -60.0, 60.0, 0.5, decimals=2, suffix=" dB")
        self.combo(m, "EQ Matching", "align_eq_match", list(al.EQ_MODES))
        self.spin(m, "EQ Segment Length", "align_eq_segment_s", 2.0, 300.0, 1.0, decimals=1, suffix=" s")
        self.combo(m, "EQ Method", "align_eq_fit", list(al.EQ_FITS))
        q = self.section("Quality")
        self.spin(q, "Confidence Threshold", "align_min_confidence", 0.0, 100.0, 5.0, decimals=0, suffix=" %")
        self.check(q, "Strict Mode", "align_strict")
        legacy = self.section("Legacy (UVR5) Mode")
        self.combo(legacy, "Phase", "phase_option", c.ALIGN_PHASE_OPTIONS, topic="align_legacy")
        self.combo(legacy, "Phase Shifts", "phase_shifts", list(c.PHASE_SHIFTS_OPT.keys()), topic="align_legacy")
        self.combo(legacy, "Time Window", "time_window", list(c.TIME_WINDOW_MAPPER.keys()), topic="align_legacy")
        self.combo(legacy, "Intro Analysis", "intro_analysis", list(c.INTRO_MAPPER.keys()), topic="align_legacy")
        self.combo(legacy, "Volume Adjustment", "db_analysis", list(c.VOLUME_MAPPER.keys()), topic="align_legacy")
        self.check(legacy, S.SILENCE_MATCHING_TEXT, "is_match_silence", topic="align_legacy")
        self.check(legacy, S.SPECTRAL_MATCHING_TEXT, "is_spec_match", topic="align_legacy")
        from uvr6.tools.key_tempo_tool import QUALITIES

        k = self.section("Key & Tempo Match")
        self.check(k, "Match Key", "keytempo_match_key")
        self.check(k, "Match Tempo", "keytempo_match_tempo")
        self.combo(k, "Render Quality", "keytempo_quality", list(QUALITIES))
        self.check(k, "Preserve Formants", "keytempo_formant")
        from uvr6.tools import matchering_options as mo

        mt = self.section("Matchering")
        self.matchering_what = self.combo(mt, "What to Match", mo.WHAT_KEY, list(mo.WHAT_CHOICES))
        self.matchering_amount = self.spin(mt, "Tone Match Amount", mo.AMOUNT_KEY, 0, 100, 5, suffix=" %",
                                           topic="matchering_tone_amount")
        self.matchering_width = self.check(mt, "Keep Stereo Width", mo.WIDTH_KEY)
        self.matchering_detail = self.combo(mt, "Tone Match Detail", mo.DETAIL_KEY, list(mo.DETAIL_CHOICES))
        self.matchering_ceiling = self.combo(mt, "Output Ceiling", mo.CEILING_KEY, list(mo.CEILING_CHOICES))
        self.matchering_limiter = self.check(mt, "Use Limiter", "matchering_limiter")
        self.matchering_release = self.combo(mt, "Limiter Release", mo.RELEASE_KEY, list(mo.RELEASE_CHOICES))
        self.matchering_normalize = self.check(mt, "Normalize Result", "matchering_normalize")
        self.finish()
        self.ctx.binder.changed.connect(self._on_setting_changed)
        self._refresh_matchering_rows()

    def _on_setting_changed(self, key: str, _value) -> None:
        if key in ("matchering_limiter", "matchering_normalize", "matchering_what"):
            self._refresh_matchering_rows()

    def _refresh_matchering_rows(self) -> None:
        """A row is live only while it can change the result: Normalize
        Result while the limiter is off (the limiter sets the level itself) and not in Tone only (it
        would change the loudness), Limiter Release while the limiter is on, Tone Match Amount, Keep
        Stereo Width and Tone Match Detail while the tone is matched, Output Ceiling while the
        limiter or Normalize Result is on."""
        from uvr6.tools import matchering_options as mo

        s = self.ctx.settings
        limiter = bool(s.matchering_limiter)
        switches = mo.effective_switches(s, {"use_limiter": limiter, "normalize": bool(s.matchering_normalize)})
        tone = mo.what_to_match(s) != mo.WHAT_LOUDNESS
        rows = ((self.matchering_normalize, not limiter and mo.what_to_match(s) != mo.WHAT_TONE),
                (self.matchering_release, limiter),
                (self.matchering_amount, tone), (self.matchering_width, tone), (self.matchering_detail, tone),
                (self.matchering_ceiling, switches["use_limiter"] or switches["normalize"]))
        for widget, live in rows:
            widget.setEnabled(live)
            label = self._row_label_of(widget)
            if label is not None:
                label.setEnabled(live)

    def _row_label_of(self, widget):
        """The label of a row on this page: a check row's own label, or the form's label beside a
        combo or a number box."""
        label = getattr(widget.parentWidget(), "label", None)
        if label is not None:
            return label
        from PySide6.QtWidgets import QLabel

        for found in self.findChildren(QLabel):
            if found.buddy() is widget:
                return found
        return None


class TimePitchPage(_Page):
    """Time Stretch & Pitch: the Rubber Band options of Time Stretch, Change Pitch, Key &
    Tempo Match and AutoMashup, one section per tool with the same rows. Each tool keeps its own keys, so
    a setting or a reset of one tool never changes another. Every default adds nothing to the
    command line, so a tool's output is unchanged until the user picks an option."""

    # (section title, key prefix, the drawer id whose reset is this tool's, Quality key, Formants key,
    # the option only this tool's render path has)
    TOOLS = (("Time Stretch", "time_stretch_", "time_stretch", "time_stretch_quality", None, "ignore_clipping"),
             ("Change Pitch", "pitch_", "change_pitch", "pitch_quality", "pitch_formant", "ignore_clipping"),
             ("Key & Tempo Match", "keytempo_", "keytempo", "keytempo_quality", "keytempo_formant", "centre_focus"),
             ("AutoMashup", "automashup_", "automashup", "automashup_quality", "automashup_formant", "centre_focus"))

    def _fill_stem_aware(self, *_args) -> None:
        """The Stem-aware Model box: Automatic, then each installed model that makes 4 or more stems
        with its network tag, by network then name. The list follows the
        installed models, the saved choice kept."""
        from uvr6.models.families import FamilyResolver
        from uvr6.tools import stem_aware_tool

        registry = self.ctx.registry
        if getattr(self, "_stem_families", None) is None:
            self._stem_families = FamilyResolver(registry, self.ctx.metadata)
        else:
            self._stem_families.invalidate()
        rows = []
        for model in stem_aware_tool.candidates(registry):
            family = ""
            found = registry.find(model.arch, model.name)
            if found is not None:
                try:
                    family = self._stem_families.family(found).badge
                except Exception:  # noqa: BLE001 (an unreadable model shows its name alone)
                    family = ""
            rows.append((model.name, model.name, family))
        box = self.stem_aware_model
        box.blockSignals(True)
        box.set_model_rows([stem_aware_tool.MODEL_AUTOMATIC], rows)
        box.blockSignals(False)
        self.ctx.binder.refresh(stem_aware_tool.MODEL_KEY)

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_TIME_PITCH, parent)
        from uvr6.audio import pyrb, signalsmith
        from uvr6.settings import sections as SEC
        from uvr6.tools import time_pitch as tp
        from uvr6.tools.key_tempo_tool import QUALITIES

        self.rows: dict[str, dict[str, QWidget]] = {}       # prefix -> setting key -> control
        self.quality_boxes: dict[str, OptionCombo] = {}
        self.engine_boxes: dict[str, OptionCombo] = {}      # prefix -> the tool's Engine (Rubber Band or Signalsmith)
        self.reset_buttons: dict[str, QPushButton] = {}
        # Stem-aware's model: chosen here, the way the Pre-process Model is chosen on
        # its page, never on the main window. Automatic is the best installed model with 4 or more stems.
        from uvr6.tools import stem_aware_tool

        stems = self.section("Stem-aware")
        self.stem_aware_model = self.combo(stems, "Stem-aware Model", stem_aware_tool.MODEL_KEY,
                                           [stem_aware_tool.MODEL_AUTOMATIC], topic="stem_aware_model")
        self._fill_stem_aware()
        ctx.signals.models_changed.connect(self._fill_stem_aware)
        for title, prefix, drawer, quality_key, formant_key, own in self.TOOLS:
            form = self.section(title)
            rows: dict[str, QWidget] = {}
            if prefix in signalsmith.ENGINE_KEYS:
                # the tool's own Engine (a way to toggle between Signalsmith and Rubber Band)
                self.engine_boxes[prefix] = self.combo(form, "Engine", signalsmith.ENGINE_KEYS[prefix],
                                                       list(signalsmith.ENGINES), topic="stretch_engine")
            if quality_key == "pitch_quality":
                # Quality over two keys (Resample is is_time_correction off), as on the main window's row
                box = OptionCombo(list(tp.PITCH_MODES))
                label = self.row_label("Quality")
                label.setBuddy(box)
                form.addRow(label, self.cap(box))
                self._hint((label, box), "pitch_quality", None, "pitch_quality")
                self.pitch_quality = box
                self.ctx.binder.bind_custom(box, ("is_time_correction", "pitch_quality"), self._sync_pitch_quality)
                box.currentIndexChanged.connect(self._on_pitch_quality)
            elif quality_key == "keytempo_quality":
                box = self.combo(form, "Render Quality", quality_key, list(QUALITIES))
            else:
                box = self.combo(form, "Quality", quality_key,
                                 list(tp.TIME_MODES if quality_key in ("time_stretch_quality", "automashup_quality")
                                      else pyrb.ENGINES),
                                 topic="time_stretch_quality")
            self.quality_boxes[prefix] = box
            if formant_key:
                rows[formant_key] = self.check(form, "Preserve Formants", formant_key,
                                               topic="keytempo_formant" if prefix == "keytempo_" else "pitch_formant")
            rows[prefix + "crispness"] = self.spin(form, "Crispness", prefix + "crispness", pyrb.CRISPNESS_MIN,
                                                   pyrb.CRISPNESS_MAX, topic="rubberband_crispness")
            rows[prefix + "window"] = self.combo(form, "Window", prefix + "window", list(pyrb.WINDOWS), topic="rubberband_window")
            rows[prefix + "detector"] = self.combo(form, "Transient Detector", prefix + "detector", list(pyrb.DETECTORS),
                                                   topic="rubberband_detector")
            rows[prefix + "transients"] = self.combo(form, "Transients", prefix + "transients", list(pyrb.TRANSIENT_MODES),
                                                     topic="rubberband_transients")
            rows[prefix + "lamination"] = self.check(form, "Phase Lamination", prefix + "lamination", topic="rubberband_lamination")
            rows[prefix + "smoothing"] = self.check(form, "Smoothing", prefix + "smoothing", topic="rubberband_smoothing")
            if own == "ignore_clipping":
                rows[prefix + own] = self.check(form, "Ignore Clipping", prefix + own, topic="rubberband_ignore_clipping")
            else:
                rows[prefix + own] = self.check(form, "Centre Focus", prefix + own, topic="rubberband_centre_focus")
            self.rows[prefix] = rows
            # this tool's own reset: the same sections as its drawer's link, never another tool's
            # "&&": a button reads a single & as a shortcut mark ("Reset Key _Tempo Match" on screen)
            button = QPushButton(SEC.reset_link_text(drawer).replace("&", "&&"))     # worded again by _retranslate_resets
            # a bordered button, not a link: links are for moving around in text, an action is a button
            button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            button.clicked.connect(lambda _c=False, d=drawer: self.reset_tool(d))
            self.ctx.hints.topic(button, "reset_page")
            self.reset_buttons[prefix] = button
            form.addRow(button)
        self.finish()
        self.ctx.binder.changed.connect(self._on_setting_changed)
        i18n.bind(self, self._retranslate_resets)
        self.refresh_rubberband_rows()

    def _retranslate_resets(self) -> None:
        from uvr6.settings import sections as SEC

        for (_title, prefix, drawer, *_rest) in self.TOOLS:
            self.reset_buttons[prefix].setText(SEC.reset_link_text(drawer).replace("&", "&&"))

    def reset_tool(self, drawer: str, confirm: bool = True) -> list[str]:
        """Put one tool's settings back to their defaults (its drawer's sections), after a question."""
        from uvr6.settings import sections as SEC

        ids = SEC.drawer_sections(drawer)
        if not SEC.would_change(self.ctx.settings, ids):
            return []
        if confirm and not confirm_removal(self, SEC.reset_link_text(drawer),
                                           tr("These settings go back to their defaults:") + "\n\n" + SEC.section_lines(ids)):
            return []
        changed = SEC.reset_sections(self.ctx.settings, ids)
        self.ctx.binder.refresh_all()
        return changed

    _row_label_of = AlignPage._row_label_of

    def _sync_pitch_quality(self) -> None:
        from uvr6.tools import time_pitch as tp

        mode = tp.pitch_mode(self.ctx.settings)
        if self.pitch_quality.currentText() != mode:
            self.pitch_quality.blockSignals(True)
            self.pitch_quality.setCurrentText(mode)
            self.pitch_quality.blockSignals(False)

    def _on_pitch_quality(self, _index: int) -> None:
        from uvr6.tools import time_pitch as tp

        if getattr(self.pitch_quality, "retranslating", False):
            return
        self.ctx.binder.set_values(tp.pitch_mode_values(self.pitch_quality.currentText()), source=self.pitch_quality)

    def _on_setting_changed(self, key: str, _value) -> None:
        if key == "is_time_correction" or key.startswith(("time_stretch_", "pitch_", "keytempo_", "automashup_")):
            self.refresh_rubberband_rows()

    def tool_options(self, prefix: str):
        """The options one tool would run with now (its own keys, its own engine and formants)."""
        from uvr6.audio import pyrb
        from uvr6.tools import time_pitch as tp
        from uvr6.tools.key_tempo_tool import quality_is_fine

        s = self.ctx.settings
        if prefix == "time_stretch_":
            return tp.rubberband_options(s, c.TIME_STRETCH)
        if prefix == "pitch_":
            return tp.rubberband_options(s, c.CHANGE_PITCH)
        if prefix == "keytempo_":
            return pyrb.RubberBandOptions.from_settings(s, prefix, pyrb.ENGINE_FINER if quality_is_fine(s) else pyrb.ENGINE_FASTER,
                                                        bool(s.keytempo_formant))
        engine = pyrb.ENGINE_FINER if s.automashup_quality == tp.STEM_AWARE else s.automashup_quality
        return pyrb.RubberBandOptions.from_settings(s, prefix, engine, bool(s.automashup_formant))

    def refresh_rubberband_rows(self) -> dict:
        """Gray out, section by section, the rows that do nothing for that tool now: an option the binary
        lacks, one its Finer engine ignores, one its Crispness sets, every row of Change Pitch under
        Resample. The reason rides on the Help Hint. Finer is grayed in the lists when there is no R3."""
        from uvr6.ui import rubberband_locks

        from uvr6.tools import time_pitch as tp

        can_stems = None
        for prefix, box in self.quality_boxes.items():
            if prefix != "keytempo_":       # Key & Tempo Match's Render Quality says so in the console itself
                rubberband_locks.gray_finer(box)
            if prefix in ("time_stretch_", "pitch_", "automashup_"):
                can_stems = rubberband_locks.gray_stem_aware(box, can_stems)
        grayed: dict = {}
        for prefix, rows in self.rows.items():
            controls = {key: (widget, self._row_label_of(widget)) for key, widget in rows.items()}
            resample = prefix == "pitch_" and not self.ctx.settings.is_time_correction
            stem_aware = ((prefix == "time_stretch_" and tp.is_stem_aware(self.ctx.settings, c.TIME_STRETCH))
                          or (prefix == "pitch_" and tp.is_stem_aware(self.ctx.settings, c.CHANGE_PITCH))
                          or (prefix == "automashup_" and self.ctx.settings.get("automashup_quality") == tp.STEM_AWARE))
            grayed.update(rubberband_locks.apply(self.ctx, controls, self.tool_options(prefix), resample=resample,
                                                 stem_aware=stem_aware))
        return grayed


class _LogPage(_Page):
    """The two log pages share one anatomy: the title, a one line description, the
    log in the "log" role (the fixed pitch font on the console's field, wrapped at the width, a
    vertical bar only, a placeholder while it is empty), then one row of actions left on the page
    margin, inline_gap apart."""

    MIN_LINES = 12      # the least the log shows before the page scrolls, in lines of its font

    def __init__(self, ctx: UIContext, title: str, description: str, placeholder: str, topic: str, parent=None):
        super().__init__(ctx, title, parent)
        self.topic = topic
        self.description = hint_label(description)
        self.layout_.addWidget(self.description)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setProperty("role", "log")
        self.text.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        i18n.bind_text(self.text, placeholder, "setPlaceholderText")
        self.ctx.hints.topic(self.text, topic)
        self.layout_.addWidget(self.text, 1)
        self.buttons = QWidget()
        self.buttons_layout = QHBoxLayout(self.buttons)
        self.buttons_layout.setContentsMargins(0, 0, 0, 0)
        self.buttons_layout.addStretch(1)
        self.layout_.addWidget(self.buttons)
        self.rescale()

    def keep_english_note(self, description: str, note: str) -> None:
        """The description, followed by ``note`` (why the log stays in English) while UVR shows another
        language. The log itself is never translated: the developer reads what users send."""

        def apply() -> None:
            text = tr(description)
            if i18n.current_language() != i18n.DEFAULT_LANGUAGE:
                text += " " + tr(note)
            self.description.setText(text)

        i18n.bind(self.description, apply)

    def add_action(self, text: str, slot) -> QPushButton:
        button = self.action(text, slot, topic=self.topic)
        self.buttons_layout.insertWidget(self.buttons_layout.count() - 1, button)
        return button

    def rescale(self) -> None:
        super().rescale()
        if hasattr(self, "text"):
            self.buttons_layout.setSpacing(theme.current().inline_gap)
            self.text.ensurePolished()      # the log's font comes from the stylesheet
            self.text.setMinimumHeight(self.MIN_LINES * self.text.fontMetrics().lineSpacing() + 2 * theme.pixel(8) + 2)

    def shown_text(self) -> str:
        """What the page shows: the log, or its placeholder while there is none."""
        return self.text.toPlainText() or self.text.placeholderText()

    def _copy_text(self, text: str) -> None:
        """Copy ``text`` to the clipboard, and say so on the strip under the page. An empty log
        says so in the page's own words and leaves the clipboard alone."""
        from PySide6.QtWidgets import QApplication

        if text.strip():
            QApplication.clipboard().setText(text)
        notify = getattr(self.window(), "notify", None)
        if callable(notify):
            notify(tr(S.COPIED_TEXT) if text.strip() else self.text.placeholderText())

    def _copy(self) -> None:
        self._copy_text(self.text.toPlainText())

    def _save_as(self, title: str, file_name: str, text: str) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getSaveFileName(self, tr(title), str(self.ctx.paths.logs_dir / file_name), tr("Text files (*.txt)"))
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        except OSError as e:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, tr(title), tr("UVR could not save {0}.\n\n{1}\n\nPlease choose another location and try again.").format(path, e))


class ProcessLogPage(_LogPage):
    """The Process Log: what every recent run did, for diagnostics. The text comes
    from uvr6.inference.process_log.LOG when the page is shown and when a run begins or ends (a
    queued signal from the worker), never per line."""

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_PROCESS_LOG,
                         tr_noop("What each run did: the model, the device, the timings and any fallback. Kept while UVR is open."),
                         tr_noop("No runs yet."), "process_log", parent)
        self.keep_english_note("What each run did: the model, the device, the timings and any fallback. Kept while UVR is open.",
                               tr_noop("The Process Log is always in English, so the developer can read it when you send it."))
        from uvr6.inference import process_log

        self.log = process_log.LOG
        self.copy_button = self.add_action(tr_noop("Copy Log"), self._copy)
        self.save_button = self.add_action(tr_noop("Save Log..."), self._save)
        self.clear_button = self.add_action(tr_noop("Clear Log"), self._clear)
        self._shown: str | None = None      # nothing shown yet: the first show writes the text, empty or not
        self.ctx.signals.process_log_changed.connect(self.refresh)
        self._listen(ctx)

    @staticmethod
    def _listen(ctx) -> None:
        """The log tells the context's signals (not the page) when a run begins or ends: the emit
        happens on the worker thread, the connection to ``refresh`` is queued to the GUI thread,
        and nothing holds the page, so a closed window leaves nothing behind."""
        import weakref

        if getattr(ctx, "process_log_listening", False):
            return
        ctx.process_log_listening = True
        signals_ref = weakref.ref(ctx.signals)

        def notify() -> None:
            signals = signals_ref()
            if signals is not None:
                signals.process_log_changed.emit()

        from uvr6.inference import process_log

        ctx.process_log_notify = notify         # kept so the window can remove it when it closes
        process_log.LOG.add_listener(notify)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        if not self.isVisible():
            return
        text = self.log.text()
        if text == self._shown:
            return
        self._shown = text
        bar = self.text.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        self.text.setPlainText(text)        # empty shows the placeholder
        if at_end:
            bar.setValue(bar.maximum())

    def _copy(self) -> None:
        self._copy_text(self.log.text())

    def _save(self) -> None:
        self._save_as(tr_noop("Save Process Log"), "uvr6_process_log.txt", self.log.text())

    def _clear(self) -> None:
        self.log.clear()
        self._shown = None
        self.refresh()


class ErrorLogPage(_LogPage):
    """The last error: what UVR knew and tried, and the settings in use (the same text the main
    window writes to last_error.txt). Save Log writes the shown text, nothing logged changes."""

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, PAGE_ERROR,
                         tr_noop("The last error, what UVR knew and tried, and the settings in use. The same text is in last_error.txt."),
                         tr_noop("No errors so far."), "error_log", parent)
        self.keep_english_note("The last error, what UVR knew and tried, and the settings in use. The same text is in last_error.txt.",
                               tr_noop("The Error Log is always in English, so the developer can read it when you send it."))
        self.copy_button = self.add_action(tr_noop("Copy Log"), self._copy)
        self.save_button = self.add_action(tr_noop("Save Log..."), self._save)
        self.folder_button = self.add_action(tr_noop("Open Log Folder"), lambda: open_path(self.ctx.paths.logs_dir))

    def set_text(self, text: str) -> None:
        self.text.setPlainText(text or "")      # empty shows the placeholder

    def _save(self) -> None:
        self._save_as(tr_noop("Save Error Log"), "uvr6_error_log.txt", self.text.toPlainText())


ARCH_ORDER = (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.DEMUCS_ARCH_TYPE, c.APOLLO_TYPE, c.MEDLEYVOX_TYPE, c.HISTORICAL_DENOISER_TYPE,
              c.UNIVERSR_TYPE,
              c.AUDIOSR_TYPE, c.MIDI_TYPE)
ARCH_SHORT = {c.VR_ARCH_TYPE: "VR", c.MDX_ARCH_TYPE: "MDX-Net", c.DEMUCS_ARCH_TYPE: "Demucs", c.APOLLO_TYPE: "Apollo",
              c.MEDLEYVOX_TYPE: "MedleyVox", c.HISTORICAL_DENOISER_TYPE: "Historical Denoiser", c.UNIVERSR_TYPE: "UniverSR",
              c.AUDIOSR_TYPE: "AudioSR", c.MIDI_TYPE: "MIDI"}


def device_lines(description: str) -> str:
    """The probe's one line ("torch 2.11.0+cu128 | CUDA: NVIDIA RTX 4090") as the lines the General
    page shows: "Torch Version: 2.11.0+cu128" and "GPU: NVIDIA RTX 4090 (CUDA)"."""
    parts = [part.strip() for part in str(description or "").split("|") if part.strip()]
    version = ""
    if parts and parts[0].lower().startswith("torch "):
        version = parts.pop(0)[len("torch "):].strip()
    gpu = ""
    if parts:
        head, _, names = parts[0].partition(": ")
        if names and head in ("CUDA", "ROCm"):
            parts[0] = f"{names} ({head})"
        elif parts[0] == "CPU only":
            parts[0] = tr("None found (CPU only)")
        gpu = " | ".join(parts)
    lines = []
    if version:
        lines.append(tr("Torch Version: {0}").format(version))
    # every card the computer has. The Notes under GPU Safe Mode name the one UVR uses ("Selected
    # GPU"), so the two lines do not read as the same line twice
    lines.append(tr("Detected GPUs: {0}").format(_count_same_names(gpu) or tr("None found (CPU only)")))
    return "\n".join(lines)


def _count_same_names(text: str) -> str:
    """'NVIDIA RTX 4090, NVIDIA RTX 4090 (CUDA)' gives '2 x NVIDIA RTX 4090 (CUDA)'."""
    head, sep, tail = text.rpartition(" (")
    names = head if sep and tail.endswith(")") and "|" not in text else ""
    if not names or ", " not in names:
        return text
    counts: dict[str, int] = {}
    for name in names.split(", "):
        counts[name] = counts.get(name, 0) + 1
    shown = ", ".join(name if n == 1 else "%d x %s" % (n, name) for name, n in counts.items())
    return "%s (%s" % (shown, tail)


def model_entries(registry, families=None) -> list[tuple[str, object]]:
    """Every installed model as (label, model).

    The label is the model's display name, the same text the Separation picker shows; its family
    rides beside it in the list (the folder a file lives in is not what it is, an
    HTDemucs trained in MSST sits in the MDX-Net folder and reads Demucs v4). With a
    FamilyResolver the entries are ordered by family then name, as the picker groups them;
    without one, by architecture folder then name."""
    entries = []
    if families is None:
        for arch in ARCH_ORDER:
            for model in sorted(registry.models(arch), key=lambda m: m.display_name.lower()):
                entries.append((model.display_name, model))
        return entries
    models = [m for arch in ARCH_ORDER for m in registry.models(arch)]
    keyed = [(families.family(m), m) for m in models]
    from uvr6.models.families import name_sort_key

    # by network, then by the name the row shows (a Demucs "v4 | " dropped), natural and case blind,
    # as the Separation list
    keyed.sort(key=lambda fm: (name_sort_key(fm[0].badge), name_sort_key(fm[1].display_name)))
    return [(m.display_name, m) for _f, m in keyed]


class InstalledModelsPage(_Page):
    """Installed Models: UVR5's "Change Model Defaults" as a page.

    Pick any installed model, read what it is (file, type, UID, settings file, with the copy
    actions), set, change or remove its alias, install another, open its folder or edit its
    settings. An alias change rewrites every reference UVR keeps by display name (the live
    selection, saved settings, saved ensembles) and refreshes every list at once; the file is
    never renamed."""

    install_requested = Signal(str)     # the arch the Install Model window should favour ("" for none)
    edit_requested = Signal(str, str)   # arch, model_name: open the Model Settings window

    def __init__(self, ctx: UIContext, parent=None):
        from uvr6.models.families import FamilyResolver
        from uvr6.ui.dialogs.install_model import AliasRow, ModelInfoBlock

        super().__init__(ctx, PAGE_MODELS, parent)
        self._entries: list = []
        self._families = FamilyResolver(ctx.registry, ctx.metadata)

        f = self.section("Installed Models")
        self.picker = OptionCombo([])
        self.picker.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # the rows read as in the Separation picker: the name, the family dim at the right
        from uvr6.ui.widgets.family_delegate import FamilyDelegate

        self.picker.setItemDelegate(FamilyDelegate(self.picker, stars=False))
        self.picker.currentIndexChanged.connect(self._show_current)
        label = self.row_label("Model")
        label.setBuddy(self.picker)
        f.addRow(label, self.picker)
        self.ctx.hints.topic(self.picker, "installed_models")
        self.count = self.status_row(f, hint_label(""))
        i18n.bind(self.count, self._show_count)       # the count line follows a language switch
        self.info = ModelInfoBlock(ctx)
        for link, key in ((self.info.copy_name, "copy_model_name"), (self.info.copy_uid, "copy_model_uid"),
                          (self.info.copy_all, "copy_model_info"), (self.info.open_file, "open_model_settings_file")):
            self.ctx.hints.topic(link, key)
        f.addRow(self.info)

        a = self.section("Alias")
        a.addRow(hint_label("Your own name for the model, shown wherever UVR lists it. The file keeps its name, and everything that refers to the model follows the new name."))
        self.alias = AliasRow(ctx)
        self.alias.changed.connect(self._on_alias_changed)
        a.addRow(self.alias)

        from uvr6.ui.dialogs.install_model import PreProcChoiceRow

        p = self.section("Pre-process Model")
        p.addRow(hint_label("Whether this model works on the Pre-process Model's instrumental while Activate "
                            "Pre-process Model is on. Automatic lets UVR decide from the model's stems."))
        self.pre_proc_choice = PreProcChoiceRow(ctx)
        self.pre_proc_choice.changed.connect(self._on_pre_proc_choice_changed)
        p.addRow(self.pre_proc_choice)

        t = self.section("Model Tools")
        self.install_button = self.action(tr_noop("Install Model..."), self._install, topic="install_model")
        self.folder_button = self.action(tr_noop("Open Model Folder"), self._open_folder, topic="where_models_live")
        self.edit_button = self.action(tr_noop("Edit Model Config..."), self._edit, topic="edit_model_config")
        self.button_row(t, (self.install_button, self.folder_button, self.edit_button))
        # the Delete Models tab: its rows follow the details' rows in the same form, and the switch on
        # the title row shows one set or the other
        from uvr6.ui.dialogs import delete_models as DM

        self._details_rows = self.form.rowCount()
        self.delete_tab = DM.DeleteModelsTab(self)
        self.tabs = DM.add_tabs(self)
        self.tabs.changed.connect(self._tab_changed)
        self.finish()
        ctx.signals.models_changed.connect(self.refresh)
        ctx.signals.metadata_changed.connect(self._on_metadata_changed)
        self.refresh()
        self._show_tab(DM.TAB_DETAILS)

    # --- the list ------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """The picker follows the registry, keeping the chosen model (by arch and file) across a
        rescan or an alias change (its label may have changed)."""
        current = self.current_model()
        keep = (current.arch, current.model_name) if current else None
        from uvr6.ui.widgets.family_delegate import FAMILY_ROLE

        self._families.invalidate()
        self._entries = model_entries(self.ctx.registry, self._families)
        self.picker.blockSignals(True)
        self.picker.clear()
        for row, (label, model) in enumerate(self._entries):
            self.picker.addItem(label)
            badge = self._families.family(model).badge
            self.picker.setItemData(row, badge, FAMILY_ROLE)
            self.picker.setItemData(row, f"{label}   {badge}", Qt.ToolTipRole)
        index = next((i for i, (_l, m) in enumerate(self._entries) if keep and (m.arch, m.model_name) == keep), -1)
        if index < 0 and self._entries:
            index = 0
        self.picker.setCurrentIndex(index)
        self.picker.blockSignals(False)
        self.picker.setEnabled(bool(self._entries))
        self._show_count()
        self._show_current()
        tab = getattr(self, "delete_tab", None)
        if tab is not None:
            tab.refresh()

    # --- the tabs ------------------------------------------------------------------------------------
    def rescale(self) -> None:
        super().rescale()
        tab = getattr(self, "delete_tab", None)
        if tab is not None:
            tab.rescale()

    def current_tab(self) -> str:
        return self.tabs.current() or "details"

    def show_tab(self, key: str) -> None:
        """Details or Delete Models, as a click on the switch."""
        self.tabs.set_current(key)

    def _tab_changed(self, key: str) -> None:
        from uvr6.ui import page_fade

        page_fade.crossfade(self.scroll.viewport(), lambda: self._show_tab(key))

    def _show_tab(self, key: str) -> None:
        """Shows the rows of one tab and hides the other's. The break row before the Delete Models
        heading belongs to neither, so each tab starts right under the title row."""
        from uvr6.ui.dialogs import delete_models as DM

        deleting = key == DM.TAB_DELETE
        delete_rows = set(self.delete_tab.rows())
        for row in range(self.form.rowCount()):
            if row < self._details_rows:
                visible = not deleting
            elif row in delete_rows:
                visible = deleting
            else:
                visible = row >= self.delete_tab.last_row      # whatever finish() added keeps showing
            self.form.setRowVisible(row, visible)
        self.scroll.verticalScrollBar().setValue(0)
        if deleting:
            self.delete_tab.show()           # a refresh that came while the tab was hidden fills the list now

    def _show_count(self) -> None:
        n = len(self._entries)
        self.count.setText(tr("No models are installed yet.") if not n
                           else tr("1 model installed.") if n == 1 else tr("{0} models installed.").format(n))

    def _on_metadata_changed(self) -> None:
        # a download or an install changed the tables or the models (the Download Center tells only
        # this for a model the folder watcher does not see): the list, the families and the model
        # shown are all redone, keeping the chosen model
        self.refresh()

    def select(self, arch: str, model_name: str) -> bool:
        index = next((i for i, (_l, m) in enumerate(self._entries) if (m.arch, m.model_name) == (arch, model_name)), -1)
        if index >= 0:
            self.show_tab("details")         # Manage Models opens the chosen model's details
            self.picker.setCurrentIndex(index)
        return index >= 0

    def current_model(self):
        index = self.picker.currentIndex()
        if 0 <= index < len(self._entries):
            return self._entries[index][1]
        return None

    def _show_current(self) -> None:
        import os

        model = self.current_model()
        if model is None:
            self.info.clear()
            self.alias.set_model("", "")
            self.pre_proc_choice.set_model("", "")
            self.folder_button.setEnabled(False)
            self.edit_button.setEnabled(False)
            return
        digest = None
        if model.arch != c.DEMUCS_ARCH_TYPE:
            try:
                digest = self.ctx.registry.hash_of(model.path)
            except OSError:
                digest = None
        family = self._families.family(model)
        settings_file = str(self.ctx.metadata.override_path(model.arch, digest)) if digest else ""
        from uvr6.ui.dialogs.install_model import config_file_of

        self.info.show_model(os.path.basename(str(model.path)), family.name, digest, settings_file,
                             config_file_of(self.ctx, model.arch, digest))
        self.alias.set_model(model.arch, model.model_name)
        self.pre_proc_choice.set_model(model.arch, model.model_name)
        self.folder_button.setEnabled(True)
        self.edit_button.setEnabled(model.arch in (c.VR_ARCH_TYPE, c.MDX_ARCH_TYPE, c.APOLLO_TYPE) and bool(digest))

    def _on_alias_changed(self, message: str) -> None:
        self.refresh()
        notify = getattr(self.window(), "notify", None)
        if callable(notify):
            notify(message)

    def _on_pre_proc_choice_changed(self, message: str) -> None:
        notify = getattr(self.window(), "notify", None)
        if callable(notify):
            notify(message)

    # --- the tools -----------------------------------------------------------------------------------
    def _install(self) -> None:
        model = self.current_model()
        self.install_requested.emit(model.arch if model else "")

    def _open_folder(self) -> None:
        import os

        model = self.current_model()
        if model is not None:
            open_path(os.path.dirname(str(model.path)))

    def _edit(self) -> None:
        model = self.current_model()
        if model is not None:
            self.edit_requested.emit(model.arch, model.model_name)


def no_auto_defaults(root: QWidget) -> None:
    """No button under ``root`` becomes a dialog's default on its own. Qt makes the first auto
    default button of a dialog the default when nothing else is, so Enter in a spin box or a search
    field would click a button Qt chose (Open Application Directory, Download)."""
    for button in root.findChildren(QPushButton):
        button.setAutoDefault(False)


# the pages in sidebar order: the attribute the window reaches a page by, and its name
PAGE_ATTRS = (("general", PAGE_GENERAL), ("downloads", PAGE_DOWNLOADS), ("models", PAGE_MODELS), ("vr", PAGE_VR),
              ("mdx", PAGE_MDX), ("roformer", PAGE_ROFORMER), ("demucs", PAGE_DEMUCS), ("ensemble", PAGE_ENSEMBLE), ("secondary", PAGE_SECONDARY),
              ("preproc", PAGE_PREPROC), ("align", PAGE_ALIGN), ("time_pitch", PAGE_TIME_PITCH), ("process_log", PAGE_PROCESS_LOG),
              ("error_log", PAGE_ERROR))
_PAGE_INDEX = {attr: index for index, (attr, _name) in enumerate(PAGE_ATTRS)}
_PAGE_ATTR_OF_NAME = {name: attr for attr, name in PAGE_ATTRS}


# The size the Settings Guide opens at (scale 1.0, less on a screen without the room). 1200 wide:
# the Download Center's table of six columns needs that much for every tag and every model
# type to read in full.
SETTINGS_WIDTH = 1200
SETTINGS_HEIGHT = 680


class SettingsDialog(QDialog):
    """The Settings Guide: a sidebar of pages and one page at a time.

    A page is built the first time it is shown or asked for (``dialog.general``, ``dialog.vr`` and
    the others build on first use): the first open builds the shell and the General
    page instead of every page (which would hold the GUI thread for about half a second), every theme
    switch restyles only the pages that exist, and a page that listens to the model folders does
    so only once it has been seen. What the window hands a page before it exists (the devices, the
    secondary model candidates, the error text) waits here and lands when the page is built; what
    the window listens to on a page (install and edit requests, the Download Center's status
    lines) is relayed through the dialog's own signals."""

    reset_requested = Signal()
    reset_page_requested = Signal(str)    # Reset This Page at the foot of a page (its page key)
    restart_requested = Signal()
    help_requested = Signal()
    shortcuts_requested = Signal()        # relayed from the General page (Keyboard Shortcuts)
    uvr5_import_requested = Signal()      # relayed from the General page (Bring Over from UVR5)
    update_check_requested = Signal()     # relayed from the General page (Check for Updates)
    clear_cache_requested = Signal(str)
    install_requested = Signal(str)       # relayed from the Installed Models page (the arch to favour, "" for none)
    edit_requested = Signal(str, str)     # relayed from the Installed Models page (arch, model_name)

    STATUS_MS = 4000

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        i18n.bind_text(self, "Settings Guide", "setWindowTitle")
        from uvr6.ui.dialogs.window_fit import TextSizeFit

        # while the window still has the size UVR gave it, a Text Size change gives it the new
        # scale's size (at its old size the largest Text Sizes would cut the Download Center
        # page's filters). A size the user gave
        # it stays, and comes back after a larger Text Size had to grow it
        self._fit = TextSizeFit(self, SETTINGS_WIDTH, SETTINGS_HEIGHT, 760, 520)
        self._held: tuple | None = None      # the control in use and where it stood, over a restyle
        self._focus_place: tuple | None = None
        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.setInterval(0)
        self._hold_timer.timeout.connect(self._put_held_back)
        self.setModal(False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.nav = QListWidget()
        self.nav.setProperty("role", "nav")
        # The sidebar is a page list: the keyboard reaches it with Tab (the arrows change the
        # page), a mouse click changes the page without moving the focus there.
        self.nav.setFocusPolicy(Qt.TabFocus)
        self.nav.setAccessibleName(tr("Settings pages"))
        self.nav.setAttribute(Qt.WA_MacShowFocusRect, False)
        self.nav.addItems([tr(name) for name in PAGES])
        i18n.bind(self.nav, lambda: [self.nav.item(i).setText(tr(name)) for i, name in enumerate(PAGES)])
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        self.stack = QStackedWidget()
        content_layout.addWidget(self.stack, 1)
        # The status strip: feedback for routine settings changes (never the main console). Its
        # height is reserved (an empty strip while idle), so a message never shortens the page.
        self.status = QLabel()
        self.status.setProperty("role", "strip")
        self.status.setProperty("empty", "true")
        self.status.setIndent(0)            # the text starts on the page margin (the padding), not the frame's indent
        self.status.setWordWrap(True)
        self.status.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._status_shown = False
        content_layout.addWidget(self.status)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.setInterval(self.STATUS_MS)
        self._status_timer.timeout.connect(self._clear_status)
        layout.addWidget(self.nav)
        layout.addWidget(content, 1)

        # one empty stand in per page in the stack, replaced by the page the first time it is needed
        self._pages: dict[str, QWidget] = {}
        self._placeholders: dict[str, QWidget] = {}
        self._pending_devices: tuple | None = None
        self._pending_candidates: dict | None = None
        self._pending_error_text: str | None = None
        for attr, _name in PAGE_ATTRS:
            holder = QWidget()
            self.stack.addWidget(holder)
            self._placeholders[attr] = holder
        self.nav.currentRowChanged.connect(self._on_page)
        self.nav.setCurrentRow(0)                    # builds the General page, the one every open shows first
        self._warm_timer = QTimer(self)
        self._warm_timer.setSingleShot(True)
        self._warm_timer.timeout.connect(self._warm_next)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        no_auto_defaults(self)
        from PySide6.QtWidgets import QApplication

        QApplication.instance().focusChanged.connect(self._note_focus)

    # --- the pages, built on first use, and made ready while the guide sits open ------------------
    WARM_FIRST_MS = 350         # after the guide is on the screen, before the first page is made ready
    WARM_EVERY_MS = 90          # one page at a time, with room in between for anything the user does
    WARM_BUSY_MS = 1500         # a run has the machine: asked again this much later
    # The Download Center is left out: building it imports the installer, which reads the model catalog,
    # and the guide asks for that itself when it is ready (open_settings).
    WARM_SKIP = ("downloads",)

    def start_warming(self) -> None:
        """Make the pages that are not built yet, one at a time, while the guide sits open. A page built
        here costs nothing at its click. Without it, the first click of a heavy page builds the whole page
        on the drawing thread and the window stands still for it: up to 0.3 s on an Intel Mac, which reads
        as a stutter. Macs only for v6.0.3, so Windows stays as it was tested."""
        if not c.IS_MACOS or not self.isVisible():
            return
        self._warm_timer.start(self.WARM_FIRST_MS)

    def _warm_next(self) -> None:
        """One page, then the timer again: the guide answers the user between two of them."""
        if not self.isVisible():
            return                                  # it is closed: the next show asks again
        busy = getattr(self.ctx, "is_processing", None)
        if callable(busy) and busy():
            self._warm_timer.start(self.WARM_BUSY_MS)
            return
        for attr, _name in PAGE_ATTRS:
            if attr in self.WARM_SKIP or attr in self._pages:
                continue
            try:
                self._page(attr)
            except Exception:  # noqa: BLE001 (its click builds it the old way, and says so there)
                import logging

                logging.getLogger(__name__).exception("the Settings Guide page %s could not be made ready", attr)
                self.WARM_SKIP = self.WARM_SKIP + (attr,)
            self._warm_timer.start(self.WARM_EVERY_MS)
            return

    def __getattr__(self, name: str):
        # only called when normal lookup fails: a page attribute that is not built yet
        if name in _PAGE_INDEX and "_pages" in self.__dict__:
            return self._page(name)
        raise AttributeError(name)

    def _page(self, attr: str) -> QWidget:
        page = self._pages.get(attr)
        if page is None:
            page = self._build_page(attr)
        return page

    def is_page_built(self, attr: str) -> bool:
        return attr in self._pages

    def built_pages(self) -> list[str]:
        return [attr for attr, _name in PAGE_ATTRS if attr in self._pages]

    def _build_page(self, attr: str) -> QWidget:
        from uvr6.ui.dialogs.download_center import DownloadCenterPage

        factories = {"general": GeneralPage, "downloads": DownloadCenterPage, "models": InstalledModelsPage, "vr": VRPage,
                     "mdx": MDXPage, "roformer": RoformerPage, "demucs": DemucsPage, "ensemble": EnsemblePage, "secondary": SecondaryModelsPage,
                     "preproc": PreProcPage, "align": AlignPage, "time_pitch": TimePitchPage, "process_log": ProcessLogPage,
                     "error_log": ErrorLogPage}
        page = factories[attr](self.ctx)
        index = _PAGE_INDEX[attr]
        holder = self._placeholders.pop(attr)
        current = self.stack.currentIndex()
        self.stack.removeWidget(holder)
        holder.deleteLater()
        self.stack.insertWidget(index, page)
        if current == index:
            self.stack.setCurrentIndex(index)
        self._pages[attr] = page
        if attr == "general":
            busy = getattr(self.ctx, "is_processing", None)
            page.set_look_locked(bool(busy()) if callable(busy) else False)     # built during a run: off now
            page.reset_requested.connect(self.reset_requested.emit)
            page.restart_requested.connect(self.restart_requested.emit)
            page.help_requested.connect(self.help_requested.emit)
            page.shortcuts_requested.connect(self.shortcuts_requested.emit)
            page.uvr5_import_requested.connect(self.uvr5_import_requested.emit)
            page.update_check_requested.connect(self.update_check_requested.emit)
            if self._pending_devices is not None:
                page.set_devices(*self._pending_devices)
        elif attr in ("vr", "mdx", "roformer"):
            page.clear_cache.connect(self.clear_cache_requested.emit)
        elif attr == "downloads":
            page.status_changed.connect(self.notify)
            # Install Model for a model behind a sign-in: the window opens it, as for the Installed Models page
            page.install_requested.connect(self.install_requested.emit)
        elif attr == "models":
            page.install_requested.connect(self.install_requested.emit)
            page.edit_requested.connect(self.edit_requested.emit)
        elif attr == "secondary" and self._pending_candidates is not None:
            page.set_candidates(self._pending_candidates)
        elif attr == "preproc" and self._pending_candidates is not None:
            page.set_candidates(self._pending_candidates["pre_proc"], self._pending_candidates["splitters"],
                                self._pending_candidates.get("families"))
        elif attr == "error_log" and self._pending_error_text is not None:
            page.set_text(self._pending_error_text)
        if isinstance(page, _Page):
            page.reset_page_requested.connect(self.reset_page_requested.emit)
            page.scroll.verticalScrollBar().valueChanged.connect(self._note_scroll)
        if hasattr(page, "rescale"):
            page.rescale()
        no_auto_defaults(page)
        return page

    def release_pages(self) -> int:
        """Every page but the first and the one shown goes back to its empty stand in (before a restyle, which
        costs by the widget, hidden ones too). A page that works is kept: the Download Center while it
        downloads, any page with a thread of its own running or a window of its own up. A page let go is made
        again at its next show, with what the guide keeps for it. Returns how many went."""
        import logging

        import shiboken6
        from PySide6.QtCore import QThread

        current = self.stack.currentWidget()
        gone = 0
        for attr in list(self._pages):
            page = self._pages[attr]
            if attr == "general" or page is current:
                continue
            try:
                if attr == "downloads" and (page.is_downloading() or getattr(page, "_ticked", None)):
                    continue                    # a download, or models ticked for one: they live on the page
                if any(thread.isRunning() for thread in page.findChildren(QThread)):
                    continue
                if any(w.isVisible() for w in page.findChildren(QWidget) if w.isWindow()):
                    continue
                if attr == "downloads":
                    page.detach_workers()
                index = _PAGE_INDEX[attr]
                holder = QWidget()
                self.stack.removeWidget(page)
                self.stack.insertWidget(index, holder)
                self._placeholders[attr] = holder
                del self._pages[attr]
                self.ctx.binder.forget_inside(page)
                shiboken6.delete(page)          # now, so the restyle never meets it
                gone += 1
            except Exception:  # noqa: BLE001 (that page stays as it is)
                logging.getLogger(__name__).exception("the Settings Guide page %s could not be let go", attr)
        if gone:
            self.start_warming()        # the pages let go are made ready again while the guide sits open
            if current is not None and self.stack.currentWidget() is not current:
                self.stack.setCurrentWidget(current)
            try:        # a list of a page the pointer rested on: its remembered row goes with it
                from uvr6.ui import state_fade

                hovered = getattr(getattr(state_fade, "_fader", None), "hovered", None)
                if isinstance(hovered, dict):
                    hovered.clear()
            except Exception:  # noqa: BLE001
                pass
        return gone

    # --- what the window hands the pages, whether or not they exist yet --------------------------
    def set_devices(self, devices, description: str) -> None:
        """The General page's device list (the probe's result), kept for the page when it is not built."""
        self._pending_devices = (devices, description)
        page = self._pages.get("general")
        if page is not None:
            page.set_devices(devices, description)

    def set_secondary_candidates(self, result: dict) -> None:
        """The candidates of the Secondary Models and Pre-process pages, kept for them when they are not built."""
        self._pending_candidates = result
        page = self._pages.get("secondary")
        if page is not None:
            page.set_candidates(result)
        page = self._pages.get("preproc")
        if page is not None:
            page.set_candidates(result["pre_proc"], result["splitters"], result.get("families"))

    def set_error_text(self, text: str) -> None:
        """The Error Log page's text, kept for the page when it is not built."""
        self._pending_error_text = text
        page = self._pages.get("error_log")
        if page is not None:
            page.set_text(text)

    def is_downloading(self) -> bool:
        page = self._pages.get("downloads")
        return page is not None and page.is_downloading()

    def detach_workers(self) -> None:
        page = self._pages.get("downloads")
        if page is not None:
            page.detach_workers()

    def rescale(self) -> None:
        """The sidebar is as wide as its longest page name needs, never narrower than the design
        width (the one rule the Help Guide's sidebar follows too), and the strip keeps one line's
        height whether or not it has a message."""
        from uvr6.ui.windows import sidebar_width

        self._hold_focus_in_view()      # before anything moves
        self._fit.rescale()
        self.nav.setFixedWidth(sidebar_width(self.nav))
        QTimer.singleShot(0, self._fit_page_minimum)        # once the new sizes are laid out
        self.status.ensurePolished()
        self.status.setMinimumHeight(self.status.fontMetrics().lineSpacing() + 2 * theme.pixel(6) + 1)
        for page in self.findChildren(_Page):
            page.rescale()
        # a restyle must not leave a stray hover state on the sidebar. The viewport: on some PySide6
        # versions a list's update() is only update(index) (a TypeError on macOS)
        self.nav.viewport().update()

    def retranslate(self) -> None:
        """Texts follow the language through i18n bindings; the sidebar width may change."""
        self.rescale()

    # --- the status strip ---------------------------------------------------------------------
    def notify(self, text: str) -> None:
        """Show a short, non modal message in the strip under the current page for a few seconds."""
        if not text:
            return
        self.status.setText(text.strip())
        self._status_shown = True
        set_flag(self.status, "empty", False)
        self._status_timer.start()
        from uvr6.ui.accessibility import announce

        announce(self, text.strip())        # the screen reader hears what the strip shows

    def _clear_status(self) -> None:
        self.status.clear()
        self._status_shown = False
        set_flag(self.status, "empty", True)

    def status_text(self) -> str:
        return self.status.text() if self._status_shown else ""

    def status_is_shown(self) -> bool:
        """Whether the strip carries a message right now (it is always there, empty between messages)."""
        return self._status_shown

    def _fit_page_minimum(self) -> None:
        """The window's least width also holds the current page's content: the design minimum is
        English's, and a translation widens both the sidebar and the page (a translated page at a
        large Text Size would otherwise be cut at the right). Measured on the
        laid out window: what is not the page's view (the sidebar, the margins, the scroll bar's
        room) plus the page's own minimum, never past the screen."""
        import shiboken6

        if not shiboken6.isValid(self):
            return
        page = self.stack.currentWidget()
        if not isinstance(page, _Page) or page.scroll.widget() is None:
            return
        view = page.scroll.viewport().width()
        if view <= 0 or self.width() <= 0:
            return
        need = self.width() - view + page.scroll.widget().minimumSizeHint().width() + 1
        from uvr6.ui.windows import room_for

        least = min(max(theme.pixel(760), need), room_for(self).width())
        self._fit.raise_minimum(least)

    # --- the control in use stays in view ------------------------------------------------------
    def _hold_focus_in_view(self) -> None:
        """A Text Size or theme change lays the page out again under an unchanged scroll position,
        so the box the user has just used (Text Size itself, most of all) would slide out of
        view. Where the control with the keyboard focus stands in the
        page's view is noted here, before the new sizes, and it is put back there after them."""
        if self._held is not None:
            return                  # noted already for this change (the window is told more than once)
        note = self._focus_place
        if note is None or not self.isVisible():
            return                  # it was not in view before: nothing to keep
        page, widget, share = note
        if self.stack.currentWidget() is not page or self.focusWidget() is not widget:
            return
        self._held = (page, widget, share, None)
        self._hold_timer.start(0)

    def _note_focus(self, _old, new) -> None:
        """Where the control with the keyboard focus stands in its page's view, noted when it takes
        the focus and whenever the page scrolls. A restyle has laid the page out again by the time
        the window hears of it, so the place cannot be read then."""
        import shiboken6

        try:
            if new is None or not shiboken6.isValid(self) or not shiboken6.isValid(new):
                return
            page = self.stack.currentWidget()
            if isinstance(page, _Page) and page.body.isAncestorOf(new):
                self._note_place_of(page, new)
        except RuntimeError:
            pass                    # the window is going

    def _note_scroll(self, *_args) -> None:
        page = self.stack.currentWidget()
        widget = self.focusWidget()
        if isinstance(page, _Page) and widget is not None and page.body.isAncestorOf(widget):
            self._note_place_of(page, widget)

    def _note_place_of(self, page: "_Page", widget: QWidget) -> None:
        view = page.scroll.viewport()
        if view.height() <= 0 or widget.visibleRegion().isEmpty():
            self._focus_place = None
        else:
            self._focus_place = (page, widget, widget.mapTo(view, QPoint(0, 0)).y() / view.height())

    HOLD_SETTLE_MS = 120    # the window's own new size and the page's margins follow the first layout

    def _put_held_back(self) -> None:
        """Twice: at once, and again when the window's new size and the page's margins have
        followed, unless the user has scrolled in between."""
        import shiboken6

        held, self._held = self._held, None
        if held is None:
            return
        page, widget, share, left_at = held
        if not (shiboken6.isValid(page) and shiboken6.isValid(widget)) or self.stack.currentWidget() is not page:
            return
        bar = page.scroll.verticalScrollBar()
        if left_at is not None and bar.value() != left_at:
            return                  # the user scrolled: the place is theirs
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)       # the page at its new sizes, now
        view = page.scroll.viewport()
        now = widget.mapTo(view, QPoint(0, 0)).y()
        bar.setValue(bar.value() + now - round(share * view.height()))
        page.scroll.ensureWidgetVisible(widget, 0, theme.current().row_gap)
        self._note_place_of(page, widget)
        if left_at is None:
            self._held = (page, widget, share, bar.value())
            self._hold_timer.start(self.HOLD_SETTLE_MS)

    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: N802, A002
        """Tab from the sidebar into a page that is scrolled down can put the keyboard on a control
        out of sight (a scroll area only follows the focus while it moves inside it). The control
        the keyboard lands on is brought into view."""
        moved = super().focusNextPrevChild(next)
        page = self.stack.currentWidget()
        widget = self.focusWidget()
        if isinstance(page, _Page) and widget is not None and page.body.isAncestorOf(widget):
            page.scroll.ensureWidgetVisible(widget, 0, theme.current().row_gap)
        return moved

    def _on_page(self, row: int) -> None:
        attr = PAGE_ATTRS[row][0]
        page = self._page(attr)                      # built now if this is its first time
        # a soft cross-fade from the page shown now, the new page built and
        # laid out before the fade begins
        from uvr6.ui import page_fade

        page_fade.switch(self.stack, lambda: self.stack.setCurrentIndex(row), page_fade.SETTINGS_MS)
        QTimer.singleShot(0, self._fit_page_minimum)
        if attr == "downloads" and page.catalog is None:
            page.load()
        # a page change hands the focus to the page, not to its first control (the stack would),
        # unless the keyboard is on the sidebar, which keeps it
        if self.focusWidget() is not self.nav:
            self._focus_page()

    def _focus_page(self) -> None:
        """The page holds the keyboard focus when the dialog opens (the sidebar keeps TabFocus and
        is one Tab away), so the selected row does not open in its strong focused state."""
        page = self.stack.currentWidget()
        if page is not None:
            page.setFocus(Qt.OtherFocusReason)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._focus_page()
        QTimer.singleShot(0, self._fit_page_minimum)
        self.start_warming()

    def show_page(self, name: str) -> None:
        name = page_key(name)
        if name in PAGES:
            self.nav.setCurrentRow(PAGES.index(name))
        if self.isMinimized():
            # the wrench (or a More Settings link) with the Settings Guide on the taskbar
            # brings it back, as the Help Guide does
            self.setWindowState((self.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        self.show()
        self.raise_()
        self.activateWindow()
        if self.focusWidget() is self.nav:
            self._focus_page()
