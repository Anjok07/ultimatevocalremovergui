"""Widgets bound to Settings keys.

UVR5 kept state in Tk variables shared by widgets. UVR6 keeps it in the
Settings object and binds widgets to keys: a change in any bound widget
writes the key and refreshes every other widget bound to it, and
loading a preset refreshes everything. One binder per window.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QRadioButton, QSlider, QWidget

from uvr6.settings import Settings


def _is_minimum(widget, value) -> bool:
    try:
        return abs(float(value) - float(widget.minimum())) < 1e-9
    except (TypeError, ValueError):
        return False


class SettingsBinder(QObject):
    changed = Signal(str, object)  # key, new value

    def __init__(self, settings: Settings, parent: QObject | None = None):
        super().__init__(parent)
        self.settings = settings
        self._bindings: dict[str, list[tuple[QWidget, Callable[[], None]]]] = {}
        self._updating = False
        # the value of every key as the listeners of ``changed`` last heard it: a preset or a reset
        # writes the settings directly, and refresh_all tells them about every key that moved,
        # bound or not (a key bound only on a Settings Guide page that was never opened, the Run
        # Options, the Help Hints)
        self._heard: dict[str, Any] = self._snapshot()

    def _snapshot(self) -> dict[str, Any]:
        return {key: copy.deepcopy(self.settings.get(key)) for key in self.settings.KEYS}

    def _heard_now(self, key: str) -> None:
        self._heard[key] = copy.deepcopy(self.settings.get(key))

    # --- registration -------------------------------------------------------------
    def _register(self, key: str, widget: QWidget, refresh: Callable[[], None]) -> None:
        self._bindings.setdefault(key, []).append((widget, refresh))
        refresh()

    def _set(self, key: str, value: Any, source: QWidget) -> None:
        if self._updating:
            return
        if self.settings.get(key) == value:
            return
        self.settings[key] = value
        self.refresh(key, exclude=source)
        self._heard_now(key)
        self.changed.emit(key, value)

    def bind_check(self, widget: QCheckBox | QRadioButton, key: str, value: Any = True) -> None:
        """A checkbox stores a bool. A radio button stores `value` when checked."""
        if isinstance(widget, QRadioButton):
            def refresh():
                widget.setChecked(self.settings.get(key) == value)

            widget.toggled.connect(lambda on: on and self._set(key, value, widget))
        else:
            def refresh():
                widget.setChecked(bool(self.settings.get(key)))

            widget.toggled.connect(lambda on: self._set(key, bool(on), widget))
        self._register(key, widget, refresh)

    def bind_combo(self, widget: QComboBox, key: str, options: list | None = None, pattern: str | None = None,
                   coerce: Callable[[str], Any] | None = None, display: Callable[[str], str] | None = None,
                   accept: Callable[[str], bool] | None = None) -> None:
        """A combo stores its text. Editable combos validate what was typed with ``accept`` (a
        function of the text) or, failing that, against `pattern` (the UVR5 REG_* expressions),
        and keep the last valid value otherwise.

        ``display`` maps a stored value to the text the combo shows for it and ``coerce`` the
        shown text back to the stored value, for a combo whose items are friendly labels of the
        names a setting keeps (the ensemble algorithms)."""
        if options is not None:
            widget.clear()
            widget.addItems([str(o) for o in options])

        def current_text() -> str:
            text = str(self.settings.get(key, ""))
            return display(text) if display else text

        def refresh():
            text = current_text()
            widget.blockSignals(True)
            idx = widget.findText(text)
            if idx >= 0:
                widget.setCurrentIndex(idx)
            elif widget.isEditable():
                widget.setEditText(text)
            elif widget.count():
                widget.setCurrentIndex(0)
            widget.blockSignals(False)

        def commit(text: str):
            text = text.strip()
            if accept is not None:
                if not accept(text):
                    refresh()
                    return
            elif pattern and not re.fullmatch(pattern, text):
                refresh()
                return
            value = coerce(text) if coerce else text
            self._set(key, value, widget)

        if widget.isEditable():
            widget.lineEdit().editingFinished.connect(lambda: commit(widget.currentText()))
            widget.activated.connect(lambda _i: commit(widget.currentText()))
        else:
            # the value, not the shown text: an OptionCombo shows a translation of the English it keeps.
            # A language switch only changes the shown text, so it commits nothing
            widget.currentTextChanged.connect(
                lambda _shown: None if getattr(widget, "retranslating", False) else commit(widget.currentText()))
        self._register(key, widget, refresh)

    def bind_line(self, widget: QLineEdit, key: str, pattern: str | None = None) -> None:
        def refresh():
            widget.blockSignals(True)
            widget.setText(str(self.settings.get(key, "")))
            widget.blockSignals(False)

        def commit():
            text = widget.text().strip()
            if pattern and not re.fullmatch(pattern, text):
                widget.setProperty("invalid", True)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
                return
            widget.setProperty("invalid", False)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            self._set(key, text, widget)

        widget.editingFinished.connect(commit)
        self._register(key, widget, refresh)

    def bind_slider(self, widget: QSlider, key: str) -> None:
        def refresh():
            widget.blockSignals(True)
            widget.setValue(int(float(self.settings.get(key, widget.minimum()))))
            widget.blockSignals(False)

        widget.valueChanged.connect(lambda v: self._set(key, int(v), widget))
        self._register(key, widget, refresh)

    def bind_spin(self, widget, key: str, special: str | None = None, store: type | None = None) -> None:
        """A QSpinBox, a QDoubleSpinBox or a NumberCombo (or anything with value/setValue/valueChanged).

        The value is written in the type the setting already has (int, float or
        str), so presets and the inference layer see what UVR5 wrote. When the
        setting may also hold ``special`` ("Default", "Auto"), the widget's
        minimum stands for that word: the box shows its special value text and
        the setting receives the word."""
        from PySide6.QtWidgets import QDoubleSpinBox

        # a NumberCombo (the editable number dropdown) answers like a spin box and says whether it holds decimals
        is_double = isinstance(widget, QDoubleSpinBox) or bool(getattr(widget, "is_decimal", False))
        decimals = widget.decimals() if is_double else 0
        if store is None:
            current = self.settings.get(key)
            store = type(current) if isinstance(current, (int, float, str)) and not isinstance(current, bool) else str

        def to_setting(value) -> Any:
            if special and _is_minimum(widget, value):
                return special
            if store is int:
                return int(round(value))
            if store is float:
                return float(value)
            if is_double:
                text = f"{float(value):.{decimals}f}".rstrip("0").rstrip(".") if decimals else str(int(round(value)))
                return text if text not in ("", "-0") else "0"
            return str(int(round(value)))

        def refresh():
            raw = self.settings.get(key, widget.minimum())
            widget.blockSignals(True)
            if special and str(raw) == special:
                widget.setValue(widget.minimum())
            else:
                try:
                    number = float(raw)
                except (TypeError, ValueError):
                    number = float(widget.minimum())
                widget.setValue(number if is_double else int(round(number)))
            widget.blockSignals(False)

        widget.valueChanged.connect(lambda v: self._set(key, to_setting(v), widget))
        self._register(key, widget, refresh)

    def bind_frequency(self, widget, key: str) -> None:
        """A FrequencyCombo. The setting keeps a text ("Auto", "12 kHz", "12.5 kHz"), as the fixed list
        before it did."""
        def refresh():
            widget.blockSignals(True)
            widget.set_setting(self.settings.get(key))
            widget.blockSignals(False)

        widget.valueChanged.connect(lambda _value: self._set(key, widget.setting(), widget))
        self._register(key, widget, refresh)

    # --- refresh ----------------------------------------------------------------------
    def refresh(self, key: str | None = None, exclude: QWidget | None = None) -> None:
        keys = [key] if key else list(self._bindings)
        self._updating = True
        try:
            for k in keys:
                for widget, refresh in self._bindings.get(k, []):
                    if widget is exclude:
                        continue
                    refresh()
        finally:
            self._updating = False

    def refresh_all(self) -> None:
        """After the settings were written directly (a preset, a reset): every bound widget shows
        its key again, and ``changed`` goes out for every bound key and for every other key whose
        value moved since the listeners last heard of it."""
        self.refresh(None)
        keys = list(self._bindings)
        bound = set(keys)
        keys += [key for key in self.settings.KEYS if key not in bound and self.settings.get(key) != self._heard.get(key)]
        self._heard = self._snapshot()
        for key in keys:
            self.changed.emit(key, self.settings.get(key))

    def set_value(self, key: str, value: Any) -> None:
        """Programmatic change that behaves like a user change."""
        if self.settings.get(key) == value:
            return
        self.settings[key] = value
        self.refresh(key)
        self._heard_now(key)
        self.changed.emit(key, value)

    def set_values(self, values: dict[str, Any], source: QWidget | None = None) -> None:
        """Several keys at once from one widget: every key is written before anything refreshes,
        so a widget that reads two keys never sees them half changed. ``source`` is skipped."""
        changed = {k: v for k, v in values.items() if self.settings.get(k) != v}
        for key, value in changed.items():
            self.settings[key] = value
        for key in changed:
            self.refresh(key, exclude=source)
            self._heard_now(key)
        for key, value in changed.items():
            self.changed.emit(key, value)

    def bind_custom(self, widget: QWidget, keys: list[str] | tuple[str, ...], refresh: Callable[[], None]) -> None:
        """A widget that shows several keys (its own refresh reads them from the settings).
        It writes through set_values with itself as the source."""
        for key in keys:
            self._bindings.setdefault(key, []).append((widget, refresh))
        refresh()

    def bound_widgets(self) -> list[tuple[str, QWidget]]:
        """(setting key, widget) for every binding, in registration order."""
        out = []
        for key, bindings in self._bindings.items():
            for widget, _refresh in bindings:
                out.append((key, widget))
        return out

    def keys_of(self, widget: QWidget) -> list[str]:
        """The setting keys ``widget`` is bound to."""
        return [key for key, bindings in self._bindings.items() if any(w is widget for w, _r in bindings)]

    def forget_inside(self, root: QWidget) -> int:
        """Forget every binding of ``root`` and of the widgets inside it, its own windows included (a window
        that is about to be deleted: the Settings Guide let go before a theme change). Returns how many."""
        def inside(widget) -> bool:
            try:
                while widget is not None:
                    if widget is root:
                        return True
                    widget = widget.parent()
            except RuntimeError:            # already gone: forgotten too
                return True
            return False

        dropped = 0
        for key in list(self._bindings):
            kept = [(w, r) for w, r in self._bindings[key] if not inside(w)]
            dropped += len(self._bindings[key]) - len(kept)
            if kept:
                self._bindings[key] = kept
            else:
                del self._bindings[key]
        return dropped

    def unbind(self, widget: QWidget) -> None:
        """Forget every binding of ``widget`` (it changed what it shows)."""
        for key in list(self._bindings):
            self._bindings[key] = [(w, r) for w, r in self._bindings[key] if w is not widget]
