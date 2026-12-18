"""Compact menu buttons: a title, what is on in dim text, a chevron.

One small button that names what it holds and says what is on, with a
menu or a popup behind it, instead of switches spread over the window.
This module holds the base class of the pattern (the Run Options button
is built on it) and three uses of it: the Inference Enhancements button
of the Advanced Controls drawer (a popup panel), the Align Outputs menu
of the Align Inputs tool and the Ensemble Options menu of Manual Ensemble
(menus of checkable actions, each bound to a boolean setting key).

Two anatomies. A free standing button (Run Options, in the
action bar) paints its title at the left, the summary dim after it and a
chevron at the right, at one fixed width that reserves its widest state,
so its neighbours never move when the state changes. A button in a grid
cell is a LABELED control: a field label over it names the menu, and the
button's face paints only the state ("TTA, BigShifts x4", "Aligned,
Difference", "None") in the primary text colour with the chevron, the way
a combo box shows its value. ``face_only`` picks the second anatomy. The
title stays in the accessible name and the tooltip either way. No menu
button ever takes its natural text width: ``set_summary`` repaints and
never asks the layout for another size.

The chevron is the one every control shares: the combo's own glyph, its
centre eleven pixels from the control's right edge (the ``chevron_inset``
token is the glyph's right edge inset), text_dim at rest and the hover
colour while the pointer is over the control or its menu is open.
``chevron_left`` places it for the disclosure bar too.

``OptionsMenuButton`` adds a QMenu of checkable actions bound to boolean
settings: ticking an action writes the key through the binder, a change of
the key anywhere (the Settings Guide, a preset) ticks the action. Every
SummaryButton opens its menu or popup on Space, Enter and the Down arrow
through one ``open_menu`` hook.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QRect, QSize, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter
from PySide6.QtWidgets import QMenu, QPushButton, QSizePolicy, QStyle, QStyleOptionButton, QStylePainter

from uvr6.ui import i18n, icons, theme
from uvr6.ui.i18n import tr

# the one width of a free standing menu button (Run Options) at scale 1.0: room for its widest
# state, and the width hint of the Inference Enhancements button before its drawer cell sizes it
MENU_BUTTON_WIDTH = 190
# the least a menu button in a grid cell asks of the grid (its face is elided below that)
MENU_BUTTON_MIN_WIDTH = 120
PLACEHOLDER = "None"      # the face of a labeled menu button when nothing is on


def chevron_left(edge: int, size: int) -> int:
    """Where a chevron pixmap of ``size`` starts so that its glyph ends ``chevron_inset`` pixels
    before ``edge`` (the control's right edge, exclusive): the artwork's visible stroke spans the
    middle half of its canvas, so the glyph's centre lands eleven pixels in at scale 1.0, exactly
    where a combo box paints its own arrow."""
    padding = size // 4
    return edge - theme.current().chevron_inset - size + padding


def chevron_color(enabled: bool, lit: bool) -> str:
    """text_dim at rest, the hover colour while the pointer is over the control or its menu is open."""
    t = theme.current()
    if not enabled:
        return t.icon_disabled
    return t.icon_hover if lit else t.text_dim


class SummaryButton(QPushButton):
    """A menu style button: the title at the left, what is on in dim text, a chevron at the right.

    ``fixed_width`` (pixels at scale 1.0) gives the button a width that never follows its summary
    (the summary is elided to fit). ``face_only`` paints the state alone as the primary text (a
    labeled control of a grid cell, named by the field label over it)."""

    def __init__(self, parent=None, fixed_width: int | None = None, face_only: bool = False):
        super().__init__(parent)
        self.setProperty("role", "menu")
        self.setCursor(Qt.PointingHandCursor)
        # a labeled button fills its grid cell, a free standing one keeps its one width
        self.setSizePolicy(QSizePolicy.Expanding if face_only else QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._title_source = ""
        self._short_source = ""
        self._title = ""
        self._short_title = ""
        self._summary = ""
        self._summary_short = ""
        self._placeholder_source = PLACEHOLDER
        self._fixed_width = fixed_width
        self._face_only = bool(face_only)
        self._open = False
        self._under_lists = False
        theme.notifier.changed.connect(self.rescale)
        i18n.bind(self, self._retranslate_title)
        self.rescale()

    # --- text ------------------------------------------------------------------------------------
    def set_title(self, source: str, short: str | None = None) -> None:
        """The title, an English source translated now and after every language change. ``short``
        is a shorter form the button paints when the full title and the summary do not both fit
        ("Enhancements" for "Inference Enhancements"): what is on reads before the long name."""
        self._title_source = source
        self._short_source = short or ""
        self._retranslate_title()

    def _retranslate_title(self) -> None:
        self._title = tr(self._title_source) if self._title_source else ""
        self._short_title = tr(self._short_source) if self._short_source else ""
        self._name_for_readers()
        self.update()

    def title(self) -> str:
        return self._title

    def set_summary(self, text: str, short: str | None = None) -> None:
        """What is on, already translated ("TTA, BigShifts x4"), or "" when nothing is. ``short`` is
        a briefer form ("TTA, BigShifts") painted when the room is short of the full one, before
        eliding. The full form stays what a screen reader gets. The button only
        repaints: its size never follows its state."""
        text = text or ""
        short = short or ""
        if text != self._summary or short != self._summary_short:
            self._summary = text
            self._summary_short = short
            self._name_for_readers()
            self.update()

    def summary(self) -> str:
        return self._summary

    def set_placeholder(self, source: str) -> None:
        """The face of a labeled button while nothing is on ("None" by default), an English source."""
        self._placeholder_source = source or PLACEHOLDER
        self.update()

    def placeholder(self) -> str:
        return tr(self._placeholder_source)

    def _name_for_readers(self) -> None:
        self.setAccessibleName(f"{self._title}: {self._summary}" if self._summary else self._title)

    def text(self) -> str:  # noqa: D401
        """The title (the painted text: QPushButton's own text stays empty)."""
        return self._title

    # --- state -----------------------------------------------------------------------------------
    def set_face_only(self, face_only: bool) -> None:
        """Paint the state alone (a labeled control of a grid cell), or the title and the state."""
        face_only = bool(face_only)
        if face_only != self._face_only:
            self._face_only = face_only
            self.update()

    def is_face_only(self) -> bool:
        return self._face_only

    def set_open(self, open_: bool) -> None:
        """Painted as pressed while its menu or popup is open."""
        open_ = bool(open_)
        if open_ != self._open:
            self._open = open_
            self.update()

    def is_open(self) -> bool:
        return self._open

    def open_menu(self) -> None:
        """Open what the button holds (the keyboard's way in: Space, Enter and the Down arrow). The
        base button shows its QMenu when it has one, a subclass its own popup."""
        if QPushButton.menu(self) is not None:
            self.showMenu()

    # Enter is this button's own key (it opens with the keyboard on the first control): the application
    # wide Enter filter leaves it alone
    handles_enter_key = True

    def keyPressEvent(self, event) -> None:
        # Space, Enter and the Down arrow all open what the button holds (outside a dialog a push
        # button does nothing on Enter, and a combo box opens on Down: a menu button reads the same)
        if event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Down):
            event.accept()
            self.open_menu()
            return
        super().keyPressEvent(event)

    # --- look ------------------------------------------------------------------------------------
    def rescale(self) -> None:
        self.setIconSize(icons.icon_size())
        self.updateGeometry()
        self.update()

    def line_up_with_lists(self) -> None:
        """For a button that stands in a column of drop-down lists: its title and its chevron go to the
        pixel where a list paints its own (one pixel further left at scale 1.0)."""
        self._under_lists = True
        self.update()

    def _pad(self) -> int:
        """The room at the button's left end (the text inset every painted title shares)."""
        return theme.current().text_inset - (theme.pixel(1) if self._under_lists else 0)

    def _gap(self) -> int:
        """The room between the title and the summary."""
        return theme.pixel(8)

    def sizeHint(self) -> QSize:  # noqa: N802
        t = theme.current()
        if self._fixed_width is not None:
            return QSize(theme.pixel(self._fixed_width), t.control_height)
        if self._face_only:
            return QSize(theme.pixel(MENU_BUTTON_WIDTH), t.control_height)
        fm = self.fontMetrics()
        width = self._pad() * 2 + fm.horizontalAdvance(self._title) + theme.pixel(6) + t.icon_size + theme.pixel(2)
        if self._summary:
            width += self._gap() + fm.horizontalAdvance(self._summary)
        return QSize(width, t.control_height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        if self._face_only:
            # the grid cell decides the width: the face is elided below this
            return QSize(theme.pixel(MENU_BUTTON_MIN_WIDTH), theme.current().control_height)
        return self.sizeHint()

    def _is_lit(self) -> bool:
        """Hovered, pressed, or with its menu or popup open."""
        if not self.isEnabled():
            return False
        # QPushButton.menu is a method of the widget (RunOptionsButton keeps its own QMenu under the
        # same name), so the C++ accessor is asked directly
        menu = QPushButton.menu(self)
        return self.underMouse() or self.isDown() or self._open or (menu is not None and menu.isVisible())

    def paintEvent(self, event) -> None:
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        option.icon = QIcon()
        option.features &= ~QStyleOptionButton.HasMenu
        if self._open:
            option.state |= QStyle.State_Sunken
        painter.drawControl(QStyle.CE_PushButton, option)
        painter.end()
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.TextAntialiasing)
        rect = self.contentsRect()
        size = t.icon_size
        lit = self._is_lit()
        pixmap = icons.pixmap("chevron_down.svg", size, color=chevron_color(self.isEnabled(), lit))
        chevron_x = self._chevron_x()
        p.drawPixmap(chevron_x, rect.top() + (rect.height() - size) // 2, pixmap)
        fm = self.fontMetrics()
        x = rect.left() + self._pad()
        room = self._text_room()
        if self._face_only:
            # the state alone, in the primary text colour: the field label over the button names it
            face = self._face_text(fm, room)
            p.setPen(QColor(t.text_faint if not self.isEnabled() else t.text))
            p.drawText(QRect(x, rect.top(), room, rect.height()), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(face, Qt.ElideRight, room))
            p.end()
            return
        color = (t.text_faint if not self.isEnabled() else t.accent_bright if lit else t.text)
        p.setPen(QColor(color))
        gap = self._gap()
        title, summary = self._fitting_texts(fm, room, gap)
        title = fm.elidedText(title, Qt.ElideRight, room)
        title_w = min(room, fm.horizontalAdvance(title) + 2)
        p.drawText(QRect(x, rect.top(), title_w, rect.height()), Qt.AlignLeft | Qt.AlignVCenter, title)
        x += title_w + gap
        if summary:
            p.setPen(QColor(t.text_faint if not self.isEnabled() else t.text_dim))
            width = max(0, chevron_x - theme.pixel(6) - x)
            if width > theme.pixel(16):
                p.drawText(QRect(x, rect.top(), width, rect.height()), Qt.AlignLeft | Qt.AlignVCenter,
                           fm.elidedText(summary, Qt.ElideRight, width))
        p.end()

    def _face_text(self, fm, room: int) -> str:
        """The state a labeled button paints: the summary, its short form when the full one does not
        fit, the placeholder when nothing is on."""
        if not self._summary:
            return self.placeholder()
        if fm.horizontalAdvance(self._summary) <= room or not self._summary_short:
            return self._summary
        return self._summary_short

    def _fitting_texts(self, fm, room: int, gap: int) -> tuple[str, str]:
        """The title and the summary to paint: the full pair when it fits, else the short title with
        the summary, else the short title with the short summary (what is on matters more than the
        long name and the counts), and the caller elides whatever still does not fit."""
        if self._face_only:
            return "", self._face_text(fm, room)
        if not self._summary:
            return self._title, ""
        pairs = [(self._title, self._summary)]
        if self._short_title:
            pairs.append((self._short_title, self._summary))
        if self._summary_short:
            pairs.append((self._short_title or self._title, self._summary_short))
        for title, summary in pairs:
            # the title is painted two pixels wide of its advance (see paintEvent), the summary after the gap
            if fm.horizontalAdvance(title) + 2 + gap + fm.horizontalAdvance(summary) <= room:
                return title, summary
        return pairs[-1]

    def _chevron_x(self) -> int:
        rect = self.contentsRect()
        shift = theme.pixel(1) if self._under_lists else 0
        return chevron_left(rect.right() + 1, theme.current().icon_size) - shift

    def _text_room(self) -> int:
        """The width the title and the summary share, between the left pad and the chevron."""
        return max(0, self._chevron_x() - theme.pixel(6) - (self.contentsRect().left() + self._pad()))

    def painted_texts(self) -> tuple[str, str]:
        """What the button paints at its current width: the title and the summary, or
        "" and the face of a labeled button."""
        return self._fitting_texts(self.fontMetrics(), self._text_room(), self._gap())

    def fits(self) -> bool:
        """True when what the button paints needs no eliding at its current width."""
        fm = self.fontMetrics()
        room = self._text_room()
        title, summary = self._fitting_texts(fm, room, self._gap())
        if self._face_only:
            return fm.horizontalAdvance(summary) <= room
        needed = fm.horizontalAdvance(title) + 2 + ((self._gap() + fm.horizontalAdvance(summary)) if summary else 0)
        return needed <= room


class OptionsMenuButton(SummaryButton):
    """A SummaryButton with a menu of checkable options, each bound to a boolean setting.

    The title is fixed ("Align Outputs") and the menu holds the switches with their Help Hints as
    tooltips, so a tool's optional behaviour is one calm control instead of floating check boxes.
    In a grid cell (``face_only``, the usual place) the face is the state the
    ``face`` callable describes ("Aligned, Difference"), refreshed whenever a key changes."""

    def __init__(self, ctx, title: str, parent=None, fixed_width: int | None = None, face_only: bool = False):
        super().__init__(parent, fixed_width=fixed_width, face_only=face_only)
        self.ctx = ctx
        self.options_menu = QMenu(self)
        self.options_menu.setProperty("indicators", "box")
        self.options_menu.setToolTipsVisible(True)
        self.options_menu.installEventFilter(self)   # a toggle keeps the menu open
        self.setMenu(self.options_menu)
        self._actions: dict[str, QAction] = {}
        self._sources: dict[str, str] = {}
        self._face = None
        self._syncing = False
        self.set_title(title)
        self.ctx.binder.changed.connect(self._on_setting_changed)
        i18n.bind(self, self._retranslate_actions)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        """A click or Space on a switch toggles it and leaves the menu open, so several switches are
        set in one visit. Escape or a click outside closes it."""
        if obj is self.options_menu:
            kind = event.type()
            if kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                action = self.options_menu.actionAt(event.position().toPoint())
                if action is not None and action.isCheckable() and action.isEnabled():
                    action.trigger()
                    return True
            elif kind == QEvent.KeyPress and event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
                action = self.options_menu.activeAction()
                if action is not None and action.isCheckable() and action.isEnabled():
                    action.trigger()
                    return True
        return super().eventFilter(obj, event)

    def add_option(self, key: str, text: str, topic: str | None = None) -> QAction:
        """A checkable action for the boolean setting ``key``, named ``text`` (an English source),
        its tooltip the simple text of ``topic`` (``key`` when it is a help topic itself)."""
        from uvr6.ui import help_topics

        action = QAction(self.options_menu)
        action.setCheckable(True)
        action.setData(key)
        action.setChecked(bool(self.ctx.settings.get(key)))
        action.toggled.connect(lambda on, k=key: self._set(k, bool(on)))
        self.options_menu.addAction(action)
        self._actions[key] = action
        self._sources[key] = text
        found = topic or (key if help_topics.has_topic(key) else None)
        if found:
            action.setProperty("topic", found)
        self._retranslate_actions()
        return action

    def set_face(self, face) -> None:
        """``face()`` returns the translated state the button paints ("Aligned, Difference", "" for
        nothing on), asked again whenever one of its keys or the language changes."""
        self._face = face
        self._refresh_face()

    def _refresh_face(self) -> None:
        if self._face is not None:
            self.set_summary(self._face())

    def action(self, key: str) -> QAction:
        return self._actions[key]

    def actions_by_key(self) -> dict[str, QAction]:
        return dict(self._actions)

    def keys(self) -> list[str]:
        return list(self._actions)

    def _set(self, key: str, value: bool) -> None:
        if self._syncing:
            return
        if bool(self.ctx.settings.get(key)) != value:
            self.ctx.binder.set_value(key, value)
        self._sync()

    def _on_setting_changed(self, key: str, _value) -> None:
        if key in self._actions:
            self._sync()

    def _sync(self) -> None:
        self._syncing = True
        try:
            for key, action in self._actions.items():
                action.setChecked(bool(self.ctx.settings.get(key)))
        finally:
            self._syncing = False
        self._refresh_face()

    def _retranslate_actions(self) -> None:
        from uvr6.ui import help_topics

        for key, action in self._actions.items():
            action.setText(tr(self._sources[key]))
            topic = action.property("topic")
            action.setToolTip(tr(help_topics.simple(topic)) if topic else "")
        self._refresh_face()

    def is_on(self, key: str) -> bool:
        return bool(self.ctx.settings.get(key))


__all__ = ["SummaryButton", "OptionsMenuButton", "MENU_BUTTON_WIDTH", "MENU_BUTTON_MIN_WIDTH", "PLACEHOLDER",
           "chevron_left", "chevron_color"]
