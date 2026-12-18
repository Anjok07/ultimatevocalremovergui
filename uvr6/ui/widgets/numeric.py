"""Numeric controls: spin boxes that know about UVR's "Default" values and a slider with a number box.

UVR5 offered every number as an editable dropdown. UVR6 keeps the same
valid ranges but shows them as what they are: a ``SpinBox`` for whole
numbers (aggression, shifts, batch size, Apollo chunk size and overlap,
cutoff frequencies), a ``DoubleSpinBox`` for decimals (overlap, rates,
semitones, thresholds) and ``SliderSpin`` where a slider reads better
(the sample clip duration). A setting that may also be "Default" (or
"Auto") reserves the box's minimum for that word: stepping below the
smallest number shows the word and stores it, exactly as the dropdowns
did.

``SpinBox.set_multiple`` keeps a value on a grid (the MDX segment size
moves in steps of 32) without rejecting typed input, and without
changing it behind the user's back: while the typed number is off the
grid the box shows it as it was typed with a warning border and a small
note ("Steps of 32: 100 will become 96"), and the value moves to the
nearest step only when editing finishes (Enter, Tab or a click
elsewhere). The arrows always step along the grid.

The separation settings are editable dropdowns, as in UVR5
(no stepping through values with arrows):
``NumberCombo`` lists UVR5's values for the setting (``number_presets``),
takes a typed value, keeps the range and the grid rule of the spin box
it replaces and answers like one, so the saved settings are the same.
The tools and the model parameter dialogs keep their spin boxes.
"""
from __future__ import annotations

import re

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QValidator
from PySide6.QtWidgets import (QAbstractSlider, QComboBox, QDoubleSpinBox, QHBoxLayout, QSizePolicy, QSlider, QSpinBox, QToolTip,
                               QWidget)

from uvr6.settings import frequency as FQ
from uvr6.ui import theme
from uvr6.ui import i18n
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import OptionCombo

class _NoWheel:
    """Scrolling the page must not change a value by accident (same rule as the dropdowns).

    A spin box also reports the theme's control height as its own: Qt's hint for
    a spin box is a few pixels taller than a combo box's, and the stylesheet clamps the box to
    the control height anyway, so Qt's hint would measure a row of spin boxes taller than a row of combos."""

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(super().sizeHint().width(), theme.current().control_height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(super().minimumSizeHint().width(), theme.current().control_height)


class SpinBox(_NoWheel, QSpinBox):
    def __init__(self, minimum: int, maximum: int, step: int = 1, special: str | None = None,
                 suffix: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)      # not WheelFocus: a scroll over the box must not take it
        self._multiple = 0
        self._off_grid = False
        self.setRange(minimum, maximum)
        self.setSingleStep(step)
        self.setAccelerated(True)
        self.setKeyboardTracking(False)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        if special:
            # the word the box shows at its minimum (Default, Auto) follows the window's language: the
            # setting still stores the English word (binding.bind_spin)
            i18n.bind_text(self, special, "setSpecialValueText")
        if suffix:
            self.setSuffix(suffix)
        self.lineEdit().textEdited.connect(self._on_text_edited)
        self.valueChanged.connect(lambda _value: self._set_off_grid(False))
        self.editingFinished.connect(lambda: self._set_off_grid(False))

    # --- the grid --------------------------------------------------------------------------
    def set_multiple(self, multiple: int) -> None:
        """Keep the value on multiples of ``multiple`` (0 turns the grid off)."""
        self._multiple = max(0, int(multiple))
        if self._multiple:
            self.setSingleStep(self._multiple)

    def multiple(self) -> int:
        return self._multiple

    def snapped(self, value: int) -> int:
        """The nearest value on the grid. Below the smallest number the special value stays."""
        if not self._multiple:
            return value
        lowest = self.minimum() + 1 if self.specialValueText() else self.minimum()
        if value < lowest:
            return self.minimum()
        snapped = int(round(value / self._multiple)) * self._multiple
        snapped = max(self._multiple, snapped)
        return min(snapped, self.maximum())

    def _number(self, text: str) -> int | None:
        """The whole number typed in ``text`` (prefix and suffix stripped), None for anything else."""
        text = text.strip()
        if self.prefix() and text.startswith(self.prefix()):
            text = text[len(self.prefix()):]
        if self.suffix() and text.endswith(self.suffix()):
            text = text[:-len(self.suffix())]
        try:
            return int(text.strip())
        except ValueError:
            return None

    def off_grid(self, text: str | None = None) -> bool:
        """Whether the text (the box's own by default) names a number that would be moved to the grid."""
        if not self._multiple:
            return False
        number = self._number(self.text() if text is None else text)
        return number is not None and number != self.snapped(number)

    def is_off_grid(self) -> bool:
        """The state shown right now: a typed number waiting to be moved to the grid."""
        return self._off_grid

    def validate(self, text: str, pos: int):  # noqa: N802
        state, text, pos = super().validate(text, pos)
        if state == QValidator.Acceptable and self.off_grid(text):
            state = QValidator.Intermediate    # typed freely, moved to the grid when editing finishes
        return state, text, pos

    def fixup(self, text: str) -> str:  # noqa: N802
        number = self._number(text)
        if self._multiple and number is not None:
            return self.textFromValue(self.snapped(number))
        return super().fixup(text)

    def _on_text_edited(self, text: str) -> None:
        self._set_off_grid(self.off_grid(text))

    def _set_off_grid(self, off: bool) -> None:
        if off and self._off_grid:
            self._show_note()    # the numbers in the note follow the typing
            return
        if off == self._off_grid:
            return
        self._off_grid = off
        self.setProperty("offgrid", "true" if off else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()
        if off:
            self._show_note()
        else:
            QToolTip.hideText()

    def _show_note(self) -> None:
        number = self._number(self.text())
        if number is None:
            return
        snapped = self.snapped(number)
        shown = self.specialValueText() if snapped == self.minimum() and self.specialValueText() else str(snapped)
        note = tr("Steps of {step}: {value} will become {snapped}").format(step=self._multiple, value=number, snapped=shown)
        if self.isVisible():
            QToolTip.showText(self.mapToGlobal(QPoint(0, self.height())), note, self)

    def is_special(self) -> bool:
        return bool(self.specialValueText()) and self.value() == self.minimum()


class DoubleSpinBox(_NoWheel, QDoubleSpinBox):
    def __init__(self, minimum: float, maximum: float, step: float = 0.1, decimals: int = 2,
                 special: str | None = None, suffix: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)      # as SpinBox
        self.setDecimals(decimals)
        self.setRange(minimum, maximum)
        self.setSingleStep(step)
        self.setAccelerated(True)
        self.setKeyboardTracking(False)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        if special:
            # the word the box shows at its minimum (Default, Auto) follows the window's language: the
            # setting still stores the English word (binding.bind_spin)
            i18n.bind_text(self, special, "setSpecialValueText")
        if suffix:
            self.setSuffix(suffix)

    def is_special(self) -> bool:
        return bool(self.specialValueText()) and abs(self.value() - self.minimum()) < 1e-9


def _number_presets() -> dict:
    """The numbers UVR5 listed in each of its editable dropdowns, by setting key (the word Default is
    not in the lists here: a box with a special word puts it first). BigShifts Passes is UVR6's own:
    every count it accepts."""
    from uvr6 import constants as c
    from uvr6.inference.augment import MAX_BIGSHIFTS_PASSES

    def numbers(values, kind=int):
        return tuple(kind(v) for v in values if str(v) != c.DEF_OPT)

    batch = numbers(c.BATCH_SIZE)
    return {
        "window_size": numbers(c.VR_WINDOW),
        "aggression_setting": numbers(c.VR_AGGRESSION),
        "batch_size": batch,
        "post_process_threshold": (0.1, 0.2, 0.3),
        "mdx_segment_size": numbers(c.MDX_SEGMENTS),
        "overlap_mdx": numbers(c.MDX_OVERLAP, float),
        "overlap_mdx23": numbers(c.MDX23_OVERLAP),
        "mdx_batch_size": batch,
        "segment": numbers(c.DEMUCS_SEGMENTS),
        "shifts": numbers(c.DEMUCS_SHIFTS),
        "overlap": numbers(c.DEMUCS_OVERLAP, float),
        "semitone_shift": tuple(range(-12, 13)),
        "bigshifts_passes": tuple(range(1, MAX_BIGSHIFTS_PASSES + 1)),
        # every other number of the app (each one has a dropdown): UVR5's list where UVR5 had one, else the values people reach for, the default
        # always among them. Any other value of the range can still be typed.
        "bigshifts_step": (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0),
        "flac_compression_level": tuple(range(0, 9)),
        "normalize_target_db": (-12.0, -9.0, -6.0, -3.0, -1.0, -0.5, -0.1, 0.0),
        "limiter_ceiling_db": (-6.0, -3.0, -2.0, -1.0, -0.5, -0.3, -0.1, 0.0),
        "align_max_offset": (1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0),
        "align_local_range_ms": (5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0),
        "align_block_ms": (50.0, 100.0, 200.0, 500.0, 1000.0),
        "align_manual_gain_db": (-12.0, -6.0, -3.0, 0.0, 3.0, 6.0, 12.0),
        "align_eq_segment_s": (10.0, 20.0, 30.0, 60.0, 120.0, 300.0),
        "align_min_confidence": (0.0, 10.0, 25.0, 50.0, 75.0, 90.0),
        "matchering_tone_amount": (0, 25, 50, 75, 100),
        "time_stretch_rate": (0.25, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0),
        "pitch_rate": tuple(float(n) for n in c.SEMITONE_SEL),
        "phase_low_cutoff": (100, 200, 300, 500, 700, 1000, 1500, 2000),
        "phase_high_cutoff": (2000, 3000, 5000, 7000, 10000, 15000),
        "phase_scale_factor": (0.5, 0.8, 0.9, 1.0, 1.4, 1.85),
        "apollo_chunk_size": tuple(c.APOLLO_CHUNK),
        "apollo_overlap": tuple(c.APOLLO_OVERLAP),
        "universr_ode_steps": (1, 2, 4, 8, 16, 32, 64),
        "universr_guidance": (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0),
        "universr_seed": (0, 1, 42, 1234, 12345),
        "audiosr_steps": (10, 25, 50, 100, 200, 500),
        "audiosr_guidance": (1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 20.0),
        "audiosr_seed": (0, 1, 42, 1234, 12345),
        "secondary_model_scale": tuple(n / 10 for n in range(0, 11)),
        "crispness": tuple(range(0, 7)),
        "bpm": (60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 128.0, 140.0, 150.0, 160.0, 174.0),
        "transpose": tuple(range(-12, 13)),
    }


_PRESETS: dict | None = None


def number_presets(key: str) -> tuple | None:
    """The preset numbers of the setting ``key``, or None when it is not a number dropdown."""
    global _PRESETS
    if _PRESETS is None:
        _PRESETS = _number_presets()
    if key not in _PRESETS:
        # each tool's own Rubber Band keys (time_stretch_crispness, pitch_crispness, ...) and the
        # secondary model scales of every stem share one list
        for tail in ("crispness", "secondary_model_scale"):
            if key.endswith(tail):
                return _PRESETS[tail]
    return _PRESETS.get(key)


def spread(minimum, maximum, step, most: int = 12) -> tuple:
    """Evenly spaced values of a range for a box with no list of its own: the range's steps when there
    are few, else about ``most`` values on the step's grid."""
    minimum, maximum, step = float(minimum), float(maximum), float(step) or 1.0
    count = int(round((maximum - minimum) / step)) + 1
    stride = max(1, -(-count // most))
    return tuple(round(minimum + i * step, 6) for i in range(0, count, stride)) + \
        ((round(maximum, 6),) if (count - 1) % stride else ())


def number_box(minimum, maximum, key: str | None = None, step=1, decimals: int | None = None,
               special: str | None = None, suffix: str = "", presets=None) -> "NumberCombo":
    """The editable number dropdown for a value: the list for ``key`` (or ``presets``), else values spread
    over the range. It answers like the spin box it replaces, so binding it stores the same values."""
    if presets is None:
        presets = number_presets(key) if key else None
    if presets is None:
        presets = spread(minimum, maximum, step)
    return NumberCombo(minimum, maximum, presets, decimals=decimals, special=special, suffix=suffix)


class _NumberValidator(QValidator):
    """What may be typed into a NumberCombo (the box itself decides)."""

    def __init__(self, box: "NumberCombo"):
        super().__init__(box)
        self._box = box

    def validate(self, text: str, pos: int):  # noqa: N802
        return self._box.validate(text, pos)

    def fixup(self, text: str) -> str:  # noqa: N802
        return self._box.fixup(text)


class NumberCombo(OptionCombo):
    """A number as UVR5 offered it: an editable dropdown that lists the usual values and takes a
    typed one (no stepping through values with arrows).

    It answers like the spin boxes it replaces (value, setValue, valueChanged, minimum, maximum,
    the special word at the minimum, set_multiple with its note), so ``binding.bind_spin`` stores
    exactly what a spin box stores: the same key, the same type, the English word for Default.

    Typing: only what can become a valid value can be typed (digits, a sign where the range goes
    below zero, a decimal point or comma in a decimal box, the special word). A value outside the
    range is refused: the box goes back to the value it had. The list is as wide as the box, and
    the dropdown code keeps its height inside the window."""

    valueChanged = Signal(object)  # noqa: N815 (Qt name): an int, or a float in a decimal box
    editingFinished = Signal()  # noqa: N815 (Qt name)
    popup_width = None     # OptionCombo.showPopup: no "as wide as the longest row" rule, the list is the box's width

    def __init__(self, minimum, maximum, presets=(), decimals: int | None = None, special: str | None = None,
                 parent: QWidget | None = None, suffix: str = ""):
        super().__init__(None, editable=True, parent=parent)
        self._decimals = decimals
        self._minimum = self._clean(minimum)
        self._maximum = self._clean(maximum)
        self._special = special or ""
        self._special_shown = ""
        self._suffix = suffix or ""     # the unit after the number (" s", " dB", " %"), never after the word
        self._multiple = 0
        self._off_grid = False
        self._value = self._minimum
        self._presets: list = []
        self.setCompleter(None)      # typing 1 must not turn into 10
        self.lineEdit().setValidator(_NumberValidator(self))
        if special:
            self._presets.append(self._minimum)
            self.addItem(special)
        for number in presets:
            number = self._clean(number)
            if self._minimum <= number <= self._maximum and number not in self._presets:
                self._presets.append(number)
                self.addItem(self.textFromValue(number))
        if special:
            # the word follows the window's language, the setting still stores the English word
            i18n.bind_text(self, special, "setSpecialValueText")
        self._render()
        self.activated.connect(self._on_activated)
        self.lineEdit().textEdited.connect(self._on_text_edited)
        self.lineEdit().editingFinished.connect(self._on_editing_finished)

    # --- the spin box's answers ----------------------------------------------------------------
    @property
    def is_decimal(self) -> bool:
        return self._decimals is not None

    def decimals(self) -> int:
        return self._decimals or 0

    def minimum(self):
        return self._minimum

    def maximum(self):
        return self._maximum

    def value(self):
        return self._value

    def presets(self) -> list:
        """The numbers of the list, in order (the special word's row is the minimum)."""
        return list(self._presets)

    def set_presets(self, presets) -> None:
        """A new list of numbers (the special word, when the box has one, stays first). The value stays."""
        blocked = self.blockSignals(True)
        try:
            while self.count() > (1 if self._special else 0):
                self.removeItem(self.count() - 1)
            self._presets = self._presets[:1] if self._special else []
            for number in presets:
                number = self._clean(number)
                if self._minimum <= number <= self._maximum and number not in self._presets:
                    self._presets.append(number)
                    self.addItem(self.textFromValue(number))
        finally:
            self.blockSignals(blocked)
        self._render()

    def text(self) -> str:
        return self.lineEdit().text()

    def selectAll(self) -> None:  # noqa: N802
        self.lineEdit().selectAll()

    def suffix(self) -> str:
        return self._suffix

    def setSuffix(self, suffix: str) -> None:  # noqa: N802
        """The unit after every number (the rows and the box follow, the value stays)."""
        suffix = suffix or ""
        if suffix == self._suffix:
            return
        self._suffix = suffix
        for row, number in enumerate(self._presets):
            if not (self._special and row == 0):
                QComboBox.setItemText(self, row, self.textFromValue(number))
        self._render()

    def _strip_unit(self, text: str) -> str:
        """``text`` without the unit, or without the part of it typed so far ("12 m" of " ms")."""
        text = text.strip()
        unit = self._suffix.strip()
        for size in range(len(unit), 0, -1):
            if text.casefold().endswith(unit[:size].casefold()):
                return text[:-size].strip()
        return text

    def specialValueText(self) -> str:  # noqa: N802
        return self._special_shown

    def setSpecialValueText(self, text: str) -> None:  # noqa: N802
        self._special_shown = text or ""
        if self._special and self.count():
            QComboBox.setItemText(self, 0, self._special_shown)
            self.setItemData(0, self._special, self.SOURCE_ROLE)
        self._render()

    def is_special(self) -> bool:
        return bool(self._special) and self._value == self._minimum

    def setValue(self, value) -> None:  # noqa: N802
        """Show ``value`` (held to the range, as a spin box holds it). A number off the grid is shown
        as it is: only typing moves a value to the grid."""
        try:
            value = self._clean(value)
        except (TypeError, ValueError):
            return
        self._apply(min(self._maximum, max(self._minimum, value)))

    def _clean(self, value):
        return int(round(float(value))) if self._decimals is None else round(float(value), self._decimals)

    def textFromValue(self, value) -> str:  # noqa: N802
        if self._special and value == self._minimum:
            return self._special_shown or self._special
        return self.number_text(value) + self._suffix

    def number_text(self, value) -> str:
        """The number alone, as the box writes it (no unit, no word)."""
        if self._decimals is None:
            return str(int(value))
        text = f"{float(value):.{self._decimals}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text if text not in ("", "-0") else "0"

    def valueFromText(self, text: str):  # noqa: N802
        """The number ``text`` names (the special word is the minimum), None for anything else."""
        text = text.strip()
        if self._special and text.casefold() in (self._special.casefold(), self._special_shown.casefold()):
            return self._minimum
        text = self._strip_unit(text)
        if self._decimals is None:
            return int(text) if re.fullmatch(r"[+-]?[0-9]+", text) else None
        text = text.replace(",", ".")
        if not re.fullmatch(r"[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)", text):
            return None
        return round(float(text), self._decimals)

    # --- the grid (the MDX segment size in steps of 32) ----------------------------------------
    def set_multiple(self, multiple: int) -> None:
        """Keep a typed value on multiples of ``multiple`` (0 turns the grid off)."""
        self._multiple = max(0, int(multiple))

    def multiple(self) -> int:
        return self._multiple

    def snapped(self, value):
        """The nearest value on the grid. Below the smallest number the special value stays."""
        if not self._multiple:
            return value
        lowest = self._minimum + 1 if self._special else self._minimum
        if value < lowest:
            return self._minimum
        snapped = int(round(value / self._multiple)) * self._multiple
        snapped = max(self._multiple, snapped)
        return min(snapped, self._maximum)

    def off_grid(self, text: str | None = None) -> bool:
        """Whether the text (the box's own by default) names a number that would be moved to the grid."""
        if not self._multiple:
            return False
        number = self.valueFromText(self.text() if text is None else text)
        return number is not None and self._minimum <= number <= self._maximum and number != self.snapped(number)

    def is_off_grid(self) -> bool:
        """The state shown right now: a typed number waiting to be moved to the grid."""
        return self._off_grid

    # --- typing ---------------------------------------------------------------------------------
    def validate(self, text: str, pos: int):
        """Invalid for what can never become a value of this box, Intermediate while it is not one yet."""
        typed = text.strip()
        if not typed:
            return QValidator.Intermediate, text, pos
        if typed == self.textFromValue(self._value):
            # the value the box has is always a text it can go back to, even a stored number off the grid
            # (a Segment Size of 100 from an older settings file): the line edit only takes a fixed up
            # text that validates
            return QValidator.Acceptable, text, pos
        if self._special:
            folded = typed.casefold()
            words = (self._special.casefold(), self._special_shown.casefold())
            if folded in words:
                return QValidator.Acceptable, text, pos
            if any(word.startswith(folded) for word in words):
                return QValidator.Intermediate, text, pos
        if self._decimals is None:
            shape = r"[+-]?[0-9]*"
        else:
            shape = r"[+-]?[0-9]*([.,][0-9]{0,%d})?" % self._decimals
        core = self._strip_unit(typed)     # the unit may stay while the number is typed over ("12 dB")
        if not re.fullmatch(shape, core):
            return QValidator.Invalid, text, pos
        if core.startswith("-") and self._minimum >= 0:
            return QValidator.Invalid, text, pos
        number = self.valueFromText(typed)
        if number is None:
            return QValidator.Intermediate, text, pos      # a lone sign or point so far
        # more digits only take the number further out: it can never come back into the range
        if (number > self._maximum and self._maximum >= 0) or (number < self._minimum and self._minimum <= 0):
            return QValidator.Invalid, text, pos
        if not self._minimum <= number <= self._maximum or self.off_grid(typed):
            return QValidator.Intermediate, text, pos
        return QValidator.Acceptable, text, pos

    def _committed(self, text: str):
        """The value the box takes when editing ends with ``text``: the typed number (moved to the
        grid), or the value it had when the text is not a number of the range."""
        number = self.valueFromText(text)
        if number is None or not self._minimum <= number <= self._maximum:
            return self._value
        if text.strip() == self.textFromValue(self._value):
            return self._value      # nothing was typed: a stored value off the grid stays as it is
        return self.snapped(number)

    def fixup(self, text: str) -> str:
        return self.textFromValue(self._committed(text))

    def _apply(self, value) -> None:
        changed = value != self._value
        self._value = value
        self._render()
        self._set_off_grid(False)
        if changed:
            self.valueChanged.emit(value)

    def _render(self) -> None:
        """The box shows its value: the matching row is the current one, a custom value has none."""
        text = self.textFromValue(self._value)
        index = self._presets.index(self._value) if self._value in self._presets else -1
        blocked = self.blockSignals(True)
        try:
            if self.currentIndex() != index:
                self.setCurrentIndex(index)
            if self.lineEdit().text() != text:
                self.setEditText(text)
        finally:
            self.blockSignals(blocked)

    def _on_activated(self, index: int) -> None:
        if 0 <= index < len(self._presets):
            self._apply(self._presets[index])

    def commit(self) -> None:
        """Take what is typed now, as Enter or Tab would (Start by its shortcut leaves the box
        without either)."""
        self._apply(self._committed(self.lineEdit().text()))

    def stepBy(self, steps: int) -> None:  # noqa: N802 (the spin box's name)
        """Move ``steps`` values along the list (up the numbers for a positive count). A value that is
        not in the list moves to the nearest listed value on that side."""
        if not steps:
            return
        values = sorted(set(self._presets))
        if steps > 0:
            ahead = [number for number in values if number > self._value]
        else:
            ahead = [number for number in reversed(values) if number < self._value]
        if ahead:
            self._apply(ahead[min(abs(steps), len(ahead)) - 1])

    def _on_editing_finished(self) -> None:
        self.commit()
        self.editingFinished.emit()

    def _on_text_edited(self, text: str) -> None:
        self._set_off_grid(self.off_grid(text))

    def _set_off_grid(self, off: bool) -> None:
        if off and self._off_grid:
            self._show_note()    # the numbers in the note follow the typing
            return
        if off == self._off_grid:
            return
        self._off_grid = off
        self.setProperty("offgrid", "true" if off else "false")
        self.update()
        if off:
            self._show_note()
        else:
            QToolTip.hideText()

    def _show_note(self) -> None:
        number = self.valueFromText(self.text())
        if number is None:
            return
        note = tr("Steps of {step}: {value} will become {snapped}").format(
            step=self._multiple, value=number, snapped=self.textFromValue(self.snapped(number)))
        if self.isVisible():
            QToolTip.showText(self.mapToGlobal(QPoint(0, self.height())), note, self)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape and not self.view().isVisible() and self.text() != self.textFromValue(self._value):
            self._apply(self._value)     # Escape while typing: the value the box had
            self.lineEdit().selectAll()
            event.accept()
            return
        if event.key() in (Qt.Key_Up, Qt.Key_Down) and not self.view().isVisible() and not event.modifiers() & Qt.AltModifier:
            # the closed box moves along its list as the list reads (down to the next row), from
            # what is typed, and a box with its own first step (Automatic) keeps it
            self.commit()
            self.stepBy(1 if event.key() == Qt.Key_Down else -1)
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self._off_grid:
            # the warning edge shown while a typed number waits to move to the grid
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor(theme.current().warning), 1))
            radius = theme.current().radius
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
            painter.end()

    def showPopup(self) -> None:  # noqa: N802
        self._apply(self._committed(self.lineEdit().text()))    # the list opens on what was typed
        # never wider than the box: numbers are short, the box is their measure
        self.view().setMinimumWidth(0)
        self.view().window().setMaximumWidth(self.width())
        super().showPopup()


class FrequencyCombo(NumberCombo):
    """A cutoff: a list of frequencies and a word for none (Auto, Off), still typeable.

    The value is in Hz, 0 for the word. The box shows and stores kHz ("12.5 kHz"), and 12500, 12500 Hz,
    12.5 and 12.5 kHz can all be typed (uvr6.settings.frequency reads them). A frequency outside the range
    becomes the nearest one it takes, and 0 is the word."""

    def __init__(self, choices, parent: QWidget | None = None):
        word, *listed = [str(choice) for choice in choices]
        super().__init__(0, FQ.HIGHEST_HZ, [FQ.parse_frequency(text) for text in listed], special=word, parent=parent)

    def setting(self) -> str:
        """The value as the setting keeps it: the English word, or the text in kHz."""
        return self._special if self.is_special() else FQ.frequency_text(self._value)

    def set_setting(self, value) -> None:
        """Show a stored value (what names no frequency is the word)."""
        self.setValue(self._held(FQ.parse_frequency(value) or 0))

    @staticmethod
    def _held(hz: int) -> int:
        return FQ.held(hz) if hz else 0

    def number_text(self, value) -> str:
        return FQ.frequency_text(value)

    def valueFromText(self, text: str):  # noqa: N802
        if text.strip().casefold() in (self._special.casefold(), self._special_shown.casefold()):
            return self._minimum
        return FQ.parse_frequency(text)

    def validate(self, text: str, pos: int):
        typed = text.strip().casefold()
        if any(word.casefold().startswith(typed) for word in (self._special, self._special_shown)):
            whole = typed in (self._special.casefold(), self._special_shown.casefold())
            return QValidator.Acceptable if whole else QValidator.Intermediate, text, pos
        if FQ.parse_frequency(typed) is not None and len(typed) <= 16:
            return QValidator.Acceptable, text, pos
        # a point with no digit yet is on its way, a unit with no number in front is left for the fixup
        part = re.fullmatch(r"[.,]?\s*(k|kh|khz|h|hz)?", typed)
        return QValidator.Intermediate if part else QValidator.Invalid, text, pos

    def _committed(self, text: str):
        hz = self.valueFromText(text)
        return self._value if hz is None else self._held(hz)


def is_number(text: str, minimum: float | None = None, maximum: float | None = None) -> bool:
    """Whether ``text`` is a plain decimal number (no inf, no nan, no exponent tricks) in the range."""
    text = text.strip().replace(",", ".")
    if not text or text.lower() in ("nan", "inf", "-inf", "+inf", "infinity"):
        return False
    try:
        value = float(text)
    except ValueError:
        return False
    if value != value or value in (float("inf"), float("-inf")):
        return False
    if minimum is not None and value < minimum:
        return False
    if maximum is not None and value > maximum:
        return False
    return True


class _NoWheelSlider(QSlider):
    """A slider the page's scrolling never moves (the same rule as the spin boxes)."""

    def __init__(self, orientation, parent: QWidget | None = None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.value_shown = None     # told every new value, even one set while signals are blocked

    def sliderChange(self, change) -> None:  # noqa: N802 (Qt name)
        # The settings binder sets the saved value with the slider's signals blocked, so valueChanged
        # does not reach the number box.
        # sliderChange runs for every new value, blocked or not.
        super().sliderChange(change)
        if change == QAbstractSlider.SliderChange.SliderValueChange and self.value_shown is not None:
            self.value_shown(self.value())

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class SliderSpin(QWidget):
    """A horizontal slider with a number box beside it, both showing the same whole number."""

    valueChanged = Signal(int)  # noqa: N815 (Qt name)

    def __init__(self, minimum: int, maximum: int, suffix: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.slider = _NoWheelSlider(Qt.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.spin = SpinBox(minimum, maximum, suffix=suffix)
        self.spin.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)
        self.layout_ = layout
        self.slider.valueChanged.connect(self._from_slider)
        self.slider.value_shown = self._show_in_spin
        self.spin.valueChanged.connect(self._from_spin)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def setAccessibleName(self, name: str) -> None:  # noqa: N802
        """The composite's name is its slider's and its box's too: a screen reader
        lands on the slider or the box, never on the composite."""
        super().setAccessibleName(name)
        self.slider.setAccessibleName(name)
        self.spin.setAccessibleName(name)

    def rescale(self) -> None:
        self.layout_.setSpacing(theme.current().panel_gap)
        self.spin.setMinimumWidth(theme.pixel(88))

    def value(self) -> int:
        return self.slider.value()

    def setValue(self, value: int) -> None:  # noqa: N802
        self.slider.setValue(int(value))

    def _show_in_spin(self, value: int) -> None:
        if self.spin.value() != value:
            self.spin.blockSignals(True)
            self.spin.setValue(value)
            self.spin.blockSignals(False)

    def _from_slider(self, value: int) -> None:
        self._show_in_spin(value)
        self.valueChanged.emit(value)

    def _from_spin(self, value: int) -> None:
        if self.slider.value() != value:
            self.slider.setValue(value)


__all__ = ["SpinBox", "DoubleSpinBox", "NumberCombo", "FrequencyCombo", "SliderSpin", "is_number", "number_box", "number_presets", "spread"]
