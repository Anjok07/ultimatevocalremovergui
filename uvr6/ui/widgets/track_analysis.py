"""The compact key and tempo line under a track of the Key & Tempo Match tool.

    Key [C major v]   BPM [120.00] [1/2] [x2]   key 93% · tempo 99%

The key is a picker of the 24 keys plus Unknown, the tempo a spin box with the half time and
double time buttons beside it (detectors are often off by a factor of two, and only the user
knows which reading the song is in). Both stay editable after an analysis: the values are the
user's, the analysis only proposes them. The dim text at the end says how confident the
analysis was, and goes away for a value the user typed.

The line is the track row's sub control: it starts at the path column of the row
above it (``set_inset``), the two boxes share the quiet role, and every width comes from the
theme's control height so the line scales with the rest.

The two boxes are as narrow as their longest text allows: the widest key name or "Unknown" in the
window's language, measured in the box's own font, plus what the box's frame, padding and arrow take
(asked of the style, the way the output format box measures itself). The half and double buttons
share one width, and the path box beside the line takes the
room they all gave back.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QRect, Qt, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStyle, QStyleOptionButton,
                               QStyleOptionComboBox, QStylePainter, QWidget)

from uvr6.audio import key_tempo as kt
from uvr6.tools.key_tempo_tool import TrackValues
from uvr6.ui import i18n, theme
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.widgets.common import OptionCombo, hint_label
from uvr6.ui.widgets.numeric import number_box

UNKNOWN_KEY = tr_noop("Unknown")
BPM_MIN, BPM_MAX = 0.0, 400.0     # 0 is "unknown" (the special value text)
KEY_WIDTH = 2.5        # the least width of the key picker, in control heights (80 px at scale 1.0)
BPM_WIDTH = 2.5        # the least width of the BPM box, in control heights (80 px at scale 1.0)
BPM_WIDEST = "400.00"  # the longest number the BPM box shows
TEXT_MARGIN = 4        # the margins Qt keeps around the text in a box's field (OptionCombo.is_elided, a line edit's)
TEXT_SAFETY = 3        # room for a platform drawing the text a little wider (at scale 1.0)
STEP_PADDING = 7       # the half and double buttons: the room each side of the wider label (at scale 1.0)

KEY_HELP = ("The track's key, tonic and mode, as detected or as you set it. Unknown leaves the key out of the match. "
            "A pitch shift moves the tonic and keeps the mode: major stays major, minor stays minor.")
BPM_HELP = ("The track's tempo in beats per minute, as detected or as you type it (decimals allowed). 0 leaves the "
            "tempo out of the match.")
HALF_HELP = "Halves the BPM: for a track the analysis counted in double time."
DOUBLE_HELP = "Doubles the BPM: for a track the analysis counted in half time."


class StepButton(QPushButton):
    """The half or double button: the theme's button, its label centred on the whole face. The theme's
    side padding is for words and would clip "×2" at the narrow width the two share. A stylesheet of
    the button's own would set off a recursive repaint, so the button paints its label itself."""

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        label = QStyleOptionButton(option)
        option.text = ""
        painter.drawControl(QStyle.CE_PushButtonBevel, option)
        # the label's box reaches past the padding on both sides, so it is centred on the face and never clipped
        label.rect = self.rect().adjusted(-self.width(), 0, self.width(), 0)
        painter.drawControl(QStyle.CE_PushButtonLabel, label)
        painter.end()


class TrackAnalysisRow(QWidget):
    """One track's key and tempo, editable, with the analysis confidence beside them."""

    edited = Signal()          # the user changed a value

    def __init__(self, hints=None, parent: QWidget | None = None):
        super().__init__(parent)
        self._values = TrackValues()
        self._busy = False
        self.layout_ = QHBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        # the two names are inline field labels: the section role, left of their control
        self.key_label = QLabel()
        self.key_label.setProperty("role", "section")
        i18n.bind_heading(self.key_label, "Key")
        self.key = OptionCombo([UNKNOWN_KEY] + kt.all_key_names())
        self.key.setProperty("role", "quiet")
        self.key.setProperty("tight", "true")      # the name a few pixels from its arrow, like the output format box
        self.bpm_label = QLabel()
        self.bpm_label.setProperty("role", "section")
        i18n.bind_heading(self.bpm_label, "BPM")
        # inline labels beside their boxes stay in mixed case: capitals would widen the track row past
        # the window's least width in Spanish ("TONALIDAD")
        for label in (self.key_label, self.bpm_label):
            label.setProperty("caps", "false")
        self.bpm = number_box(BPM_MIN, BPM_MAX, "bpm", decimals=2, special="Unknown")    # a dropdown, still typeable
        self.bpm.setProperty("role", "quiet")      # one style for the two values of the line
        self.bpm.setProperty("tight", "true")
        self.bpm.setSpecialValueText(tr("Unknown"))
        self.half = StepButton("½")
        self.double = StepButton("×2")
        for button in (self.half, self.double):
            button.setCursor(Qt.PointingHandCursor)
            button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            # one width for the two, set by _fit_unknown, the label centred on it
        self.hint = hint_label("")
        self.hint.setWordWrap(False)
        self.hint.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for widget in (self.key_label, self.key, self.bpm_label, self.bpm, self.half, self.double):
            self.layout_.addWidget(widget)
        self.layout_.addWidget(self.hint, 1)
        self._hints = hints
        if hints is not None:
            hints.set_detail(self.key, lambda: self.key.property("confidence_note") or "")
            hints.set_detail(self.bpm, lambda: self.bpm.property("confidence_note") or "")
            hints.topic(self.key, "keytempo_key")
            hints.topic(self.key_label, "keytempo_key")
            hints.topic(self.bpm, "keytempo_bpm")
            hints.topic(self.bpm_label, "keytempo_bpm")
            hints.topic(self.half, "keytempo_half_double")
            hints.topic(self.double, "keytempo_half_double")
        # the stylesheet's font reaches a box after the theme's own signal: measured again then
        for widget in (self.key, self.bpm, self.half, self.double):
            widget.installEventFilter(self)
        self.key.currentIndexChanged.connect(self._on_key)
        self.bpm.valueChanged.connect(self._on_bpm)
        self.half.clicked.connect(lambda: self._scale_bpm(0.5))
        self.double.clicked.connect(lambda: self._scale_bpm(2.0))
        self._inset = 0
        self._compact = False
        i18n.bind(self, self._retranslate)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()
        self._refresh_hint()

    def set_inset(self, inset: int) -> None:
        """How far from the left edge the line starts: the path column of the track row above it."""
        inset = max(0, int(inset))
        if inset != self._inset:
            self._inset = inset
            self.layout_.setContentsMargins(self._inset, 0, 0, 0)

    def inset(self) -> int:
        return self._inset

    def set_compact(self, compact: bool) -> None:
        """On the track's own row: the key and the tempo with their half and
        double links, and the confidence on the values' hints instead of a line of its own (the
        hint label keeps the text)."""
        self._compact = bool(compact)
        self.hint.setVisible(not self._compact)
        self.layout_.setStretchFactor(self.hint, 0 if self._compact else 1)
        self.setSizePolicy(QSizePolicy.Fixed if self._compact else QSizePolicy.Preferred, QSizePolicy.Fixed)
        self._refresh_hint()

    def rescale(self) -> None:
        t = theme.current()
        self.layout_.setSpacing(t.inline_gap)
        self.layout_.setContentsMargins(self._inset, 0, 0, 0)
        self._fit_unknown()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.FontChange, QEvent.StyleChange) and obj in (self.key, self.bpm, self.half, self.double):
            self._fit_unknown()
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fit_unknown()

    @staticmethod
    def _field_room(box) -> int:
        """What a box's frame, padding and arrow take from its width (the box's width less its text field's)."""
        option = QStyleOptionComboBox()
        box.initStyleOption(option)
        option.rect = QRect(0, 0, 1000, max(1, box.height()))
        field = box.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, box)
        return 1000 - field.width()

    def key_texts(self) -> list[str]:
        """Every text the key box can show, in the window's language."""
        return [tr(UNKNOWN_KEY)] + [tr(name) for name in kt.all_key_names()]

    def bpm_texts(self) -> list[str]:
        return [tr("Unknown"), BPM_WIDEST]

    def _fit_unknown(self) -> None:
        """Each box as wide as its longest text and no wider: "Unknown" in the window's language,
        the longest key name, the largest tempo. Then the half and double buttons, one width for both."""
        t = theme.current()
        safety = TEXT_MARGIN + theme.pixel(TEXT_SAFETY)
        metrics = self.key.fontMetrics()
        widest = max(metrics.horizontalAdvance(text) for text in self.key_texts())
        self.key.setFixedWidth(max(round(t.control_height * KEY_WIDTH), widest + self._field_room(self.key) + safety))
        metrics = self.bpm.lineEdit().fontMetrics() if self.bpm.lineEdit() is not None else self.bpm.fontMetrics()
        widest = max(metrics.horizontalAdvance(text) for text in self.bpm_texts())
        # the line edit keeps its own margins and cursor inside the field
        self.bpm.setFixedWidth(max(round(t.control_height * BPM_WIDTH), widest + self._field_room(self.bpm) + safety + 2))
        widest = max(button.fontMetrics().horizontalAdvance(button.text()) for button in (self.half, self.double))
        side = max(round(t.control_height * 0.9), widest + 2 * theme.pixel(STEP_PADDING) + 2)
        for button in (self.half, self.double):
            button.setFixedWidth(side)

    def _retranslate(self) -> None:
        self.key.setItemText(0, tr(UNKNOWN_KEY))
        self.bpm.setSpecialValueText(tr("Unknown"))
        self._fit_unknown()
        self._refresh_hint()

    # --- values -------------------------------------------------------------------------------
    def values(self) -> TrackValues:
        v = self._values
        return TrackValues(key=v.key, bpm=v.bpm, key_confidence=v.key_confidence, tempo_confidence=v.tempo_confidence)

    def set_values(self, values: TrackValues) -> None:
        """Show an analysis (or a reset): the confidences come with it."""
        self._values = TrackValues(key=values.key, bpm=float(values.bpm or 0.0), key_confidence=values.key_confidence,
                                   tempo_confidence=values.tempo_confidence)
        self._show()

    def clear(self) -> None:
        self.set_values(TrackValues())

    def _show(self) -> None:
        v = self._values
        self.key.blockSignals(True)
        self.bpm.blockSignals(True)
        self.key.setCurrentIndex(0 if v.key is None else 1 + kt.all_key_names().index(kt.key_name(*v.key)))
        self.bpm.setValue(max(BPM_MIN, min(BPM_MAX, v.bpm)))
        self.key.blockSignals(False)
        self.bpm.blockSignals(False)
        if self.bpm.lineEdit() is not None:
            self.bpm.lineEdit().setCursorPosition(0)   # the whole number in view, not its tail
        self._refresh_hint()

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        for widget in (self.key, self.bpm, self.half, self.double):
            widget.setEnabled(not self._busy)
        self._refresh_hint()

    def _on_key(self, index: int) -> None:
        self._values.key = None if index <= 0 else kt.parse_key(kt.all_key_names()[index - 1])
        self._values.key_confidence = 0.0      # the user's choice: no detection to vouch for it
        self._refresh_hint()
        self.edited.emit()

    def _on_bpm(self, value: float) -> None:
        self._values.bpm = float(value)
        self._values.tempo_confidence = 0.0
        self._refresh_hint()
        self.edited.emit()

    def _scale_bpm(self, factor: float) -> None:
        if self._values.bpm <= 0:
            return
        bpm = round(self._values.bpm * factor, 2)
        if not (1.0 <= bpm <= BPM_MAX):
            return
        confidence = self._values.tempo_confidence     # the other reading of the same analysis
        self.bpm.setValue(bpm)                          # _on_bpm stores it
        self._values.tempo_confidence = confidence
        self._refresh_hint()

    def _refresh_hint(self) -> None:
        if self._busy:
            self.hint.setText(tr("Analyzing..."))
            return
        v = self._values
        parts = []
        if v.key is not None and v.key_confidence > 0:
            parts.append(tr("key {0}%").format(f"{v.key_confidence:.0f}"))
        if v.bpm > 0 and v.tempo_confidence > 0:
            parts.append(tr("tempo {0}%").format(f"{v.tempo_confidence:.0f}"))
        self.hint.setText(" · ".join(parts))
        # the confidence on the values themselves too (the only place it shows on a compact row)
        key_note = tr("Detected with {0}% confidence.").format(f"{v.key_confidence:.0f}") if v.key is not None and v.key_confidence > 0 else ""
        bpm_note = tr("Detected with {0}% confidence.").format(f"{v.tempo_confidence:.0f}") if v.bpm > 0 and v.tempo_confidence > 0 else ""
        self.key.setAccessibleDescription(key_note)
        self.bpm.setAccessibleDescription(bpm_note)
        self.key.setProperty("confidence_note", key_note)
        self.bpm.setProperty("confidence_note", bpm_note)
        if self._hints is not None:
            self._hints.refresh_detail(self.key)
            self._hints.refresh_detail(self.bpm)


__all__ = ["TrackAnalysisRow", "UNKNOWN_KEY", "KEY_HELP", "BPM_HELP", "HALF_HELP", "DOUBLE_HELP"]
