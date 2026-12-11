"""Capital headings through the font, never through the words.

The headings are UVR5's small, lightly spaced capitals ("CHOOSE PROCESS METHOD"). The
heading's words stay as written (``theme.heading_text`` gives mixed case), and the label's font
draws them in capitals (QFont.AllUppercase). A screen reader then reads "Choose Model" as words,
not as letters, and no translation changes.

Qt's stylesheet sets a label's font again whenever the theme or the text size is applied, and that
drops the capitalisation. So one application filter puts it back on every heading label after each
polish and font change: a QLabel in one of the heading roles below, or any widget with the
property ``caps`` set to "true". A theme with ``uppercase_headings`` off gets mixed case.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QLabel, QWidget

ROLES = ("section", "drawer-heading", "group-heading", "menu-heading")
_EVENTS = (QEvent.Polish, QEvent.FontChange, QEvent.StyleChange, QEvent.DynamicPropertyChange, QEvent.Show)


def is_heading(widget: QWidget) -> bool:
    caps = widget.property("caps")
    if caps in ("true", True):
        return True
    if caps in ("false", False):        # an inline field label beside its box (Key, BPM): words, not a heading
        return False
    return isinstance(widget, QLabel) and widget.property("role") in ROLES


def wanted(widget: "QWidget | None" = None) -> QFont.Capitalization:
    from uvr6.ui import theme

    if theme.current().uppercase_headings:
        return QFont.AllUppercase
    # the small labels over the controls and the menu headings in capitals (theme.LABEL_CAPS),
    # every other heading in mixed case
    if theme.LABEL_CAPS and widget is not None and widget.property("role") in ("section", "menu-heading"):
        return QFont.AllUppercase
    return QFont.MixedCase


def apply(widget: QWidget) -> None:
    """The heading's capitalisation as the theme asks (a no-op when it already is)."""
    cap = wanted(widget) if is_heading(widget) else None
    font = widget.font()
    if cap is None:
        if font.capitalization() == QFont.AllUppercase and widget.property("_caps_set"):
            font.setCapitalization(QFont.MixedCase)
            widget.setFont(font)
            widget.setProperty("_caps_set", None)
        return
    if font.capitalization() != cap:
        font.setCapitalization(cap)
        widget.setFont(font)
        widget.setProperty("_caps_set", True if cap == QFont.AllUppercase else None)


class _Caps(QObject):
    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() in _EVENTS and isinstance(obj, QWidget):
            try:
                if event.type() == QEvent.DynamicPropertyChange and bytes(event.propertyName()).decode() == "_caps_set":
                    return False
                if is_heading(obj) or obj.property("_caps_set"):
                    apply(obj)
            except RuntimeError:        # a widget on its way out
                pass
        return False


_caps: "_Caps | None" = None


def install(app: "QApplication | None" = None) -> "_Caps | None":
    global _caps
    app = app or QApplication.instance()
    if app is None:
        return None
    if _caps is None:
        _caps = _Caps(app)
        from uvr6.ui import event_hub

        event_hub.install(_caps, _EVENTS, app)
    return _caps


def refresh_all() -> None:
    """Every heading alive, after a theme change (the stylesheet reset their fonts)."""
    app = QApplication.instance()
    if app is None:
        return
    for widget in app.allWidgets():
        try:
            if is_heading(widget) or widget.property("_caps_set"):
                apply(widget)
        except RuntimeError:
            pass


__all__ = ["ROLES", "is_heading", "apply", "install", "refresh_all"]
