"""Small widgets the UVR window is built from."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPixmap, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QMenu, QPlainTextEdit, QPushButton, QSizePolicy,
    QWidget,
)

from uvr6.ui import i18n, icons, theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.form_grid import LabeledControl  # noqa: F401  (re-exported: the panels import it from here)


def audio_file_filter() -> str:
    """The filter of every file dialog that picks audio, in the language of the window: all the
    formats the main window's input list takes, a video's audio included, so every window
    offers the same files."""
    from uvr6.inference.job import INPUT_EXT

    return tr("Audio files ({patterns});;All files (*)").format(patterns=" ".join(f"*{e}" for e in INPUT_EXT))


class SectionLabel(QLabel):
    """The FIELD LABEL (UVR5 main_window_LABEL_SET): the small heading of a control.

    Stacked (the default) it is centered over its control and wraps a long translation. Inline
    (``inline=True``) it sits to the left of its control on one line, vertically centered, as wide
    as its text: the Settings Guide's form rows, "Key" and "BPM", the Results window's headings.
    One widget type for every field label, so the role reads the same everywhere.

    The text is set in the case of the theme (``theme.heading_text``: UVR5's capitals in
    UVR Classic, mixed case elsewhere) and set again when the theme or the language changes."""

    def __init__(self, source: str = "", parent: QWidget | None = None, translate: bool = True,
                 inline: bool = False):
        super().__init__(parent)
        self.setProperty("role", "section")
        self.setIndent(0)
        self._inline = bool(inline)
        if self._inline:
            self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.setWordWrap(False)
            self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        else:
            self.setAlignment(Qt.AlignCenter)
            self.setWordWrap(True)   # a long translation wraps to a second line instead of clipping
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._source = source
        self._translate = translate
        theme.notifier.changed.connect(self.refresh)
        i18n.bind(self, self.refresh)

    def is_inline(self) -> bool:
        return self._inline

    def source(self) -> str:
        return self._source

    def set_source(self, source: str, translate: bool = True) -> None:
        """Change the heading (``translate`` for prose, False for a name)."""
        self._source = source
        self._translate = translate
        self.refresh()

    def refresh(self) -> None:
        if not self._source:
            self.setText("")
            return
        text = tr(self._source) if self._translate else self._source
        self.setText(theme.heading_text(text))


def section_label(source: str, parent: QWidget | None = None, translate: bool = True, inline: bool = False) -> SectionLabel:
    """The small heading of a control: above it, or beside it with ``inline``.

    ``source`` is the English string: it is translated now and again when the
    language changes. Pass translate=False for text that is not prose (a model name)."""
    return SectionLabel(source, parent, translate, inline)


def group_heading(source: str, parent: QWidget | None = None, translate: bool = True) -> SectionLabel:
    """The GROUP HEADING: a section's title over its controls, left on the column
    edge with the hairline rule under it (the stylesheet's "group-heading" role, the same look as
    the drawer headings of the panels). A SectionLabel, so it follows the theme's case and the
    language like the field labels, spanning its column so the rule runs across."""
    label = SectionLabel(source, parent, translate, inline=True)
    label.setProperty("role", "group-heading")
    label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return label


class Rescalable:
    """Mixin for widgets that set a pixel size by hand: rescale() re-applies it after a UI scale change."""

    def rescale(self) -> None:
        pass


def hint_label(source: str = "", parent: QWidget | None = None, translate: bool = True) -> QLabel:
    """Dim helper text. Translated and kept translated when ``source`` is prose."""
    label = QLabel(parent)
    label.setProperty("role", "hint")
    label.setWordWrap(True)
    if source:
        if translate:
            i18n.bind_text(label, source)
        else:
            label.setText(source)
    return label


class StillLabel(QLabel):
    """A wrapping hint label that is always the same number of lines tall: the note
    under a tool, the ensemble summary. Its text may change with every choice and the controls
    around it never move. Text past its lines is clipped and carried in the tooltip."""

    def __init__(self, lines: int = 2, parent: QWidget | None = None):
        super().__init__(parent)
        self._lines = max(1, int(lines))
        self._full = ""
        self.setProperty("role", "hint")
        self.setWordWrap(self._lines > 1)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        theme.notifier.changed.connect(self.updateGeometry)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return False

    def line_count(self) -> int:
        return self._lines

    def set_line_count(self, lines: int) -> None:
        """Give the label a new height in lines (a window whose message must never be cut)."""
        lines = max(1, int(lines))
        if lines != self._lines:
            self._lines = lines
            self.setWordWrap(lines > 1)
            self.updateGeometry()
            if lines == 1:
                self._elide()
            else:
                super().setText(getattr(self, "_full", ""))

    def lines_needed(self, width: int | None = None) -> int:
        """How many lines the whole text takes, wrapped at ``width`` (the label's own width)."""
        full = getattr(self, "_full", "")
        if not full:
            return 1
        width = max(10, int(width if width is not None else self.contentsRect().width()) - 2)
        rect = self.fontMetrics().boundingRect(QRect(0, 0, width, 1 << 20), int(Qt.TextWordWrap), full)
        spacing = max(1, self.fontMetrics().lineSpacing())
        return max(1, -(-rect.height() // spacing))

    def fixed_height(self) -> int:
        return self.fontMetrics().lineSpacing() * self._lines + 2

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(theme.pixel(120), self.fixed_height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(theme.pixel(40), self.fixed_height())

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = text or ""
        super().setText(self._full)
        # a label set to plain text shows text UVR did not write (a model's name from the online
        # list): its tooltip shows the same characters, never their markup
        self.setToolTip(plain_tooltip(self._full) if self.textFormat() == Qt.PlainText else self._full)
        if self._lines == 1:
            self._elide()

    def text(self) -> str:
        return getattr(self, "_full", super().text())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._lines == 1:
            self._elide()

    def _elide(self) -> None:
        """A one line label shows as much as fits with an ellipsis, never a second line."""
        full = getattr(self, "_full", "")
        shown = self.fontMetrics().elidedText(full, Qt.ElideRight, max(10, self.width() - 2))
        if shown != super().text():
            super().setText(shown)


def still_label(source: str = "", lines: int = 2, parent: QWidget | None = None, translate: bool = True) -> StillLabel:
    """A StillLabel, translated and kept translated when ``source`` is prose."""
    label = StillLabel(lines, parent)
    if source:
        if translate:
            i18n.bind_text(label, source)
        else:
            label.setText(source)
    return label


def condition_label(source: str = "", lines: int = 1, parent: QWidget | None = None, translate: bool = True) -> StillLabel:
    """A CONDITION line: a one line StillLabel in the "condition" role (the warning
    colour, a little weight), for a state the user needs to know now (Rubber Band missing, no audio
    output device). Shown while the condition holds, empty otherwise, never moving its neighbours."""
    label = still_label(source, lines, parent, translate)
    label.setProperty("role", "condition")
    return label


def title_label(source: str, parent: QWidget | None = None, translate: bool = True) -> QLabel:
    label = QLabel(parent)
    label.setProperty("role", "title")
    if translate:
        i18n.bind_text(label, source)
    else:
        label.setText(source)
    return label


def separator(parent: QWidget | None = None) -> QFrame:
    line = QFrame(parent)
    line.setProperty("role", "separator")
    line.setFrameShape(QFrame.NoFrame)
    return line


def set_role(widget: QWidget, role: str) -> None:
    """Change a widget's stylesheet role and restyle it."""
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def set_flag(widget: QWidget, name: str, value: bool) -> None:
    """Set a boolean stylesheet property (silenced, invalid ...) and restyle the widget."""
    current = widget.property(name)
    text = "true" if value else "false"
    if current != text:
        widget.setProperty(name, text)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        QWidget.update(widget)      # a list's own update() needs an index on some PySide6 versions


def icon(name: str) -> QIcon:
    """UVR's icon artwork, centered and tinted for the current theme."""
    return icons.themed_icon(name)


def pixmap(name: str) -> QPixmap:
    """A raw image from the resources (pictures, not tinted icons)."""
    path = theme.RESOURCES / "img" / name
    return QPixmap(str(path)) if path.is_file() else QPixmap()


def glyph_icon(text: str, size: int | None = None, color: str | None = None, bold: bool = True) -> QIcon:
    """An icon made of one character, in the theme's icon colors. ``color`` is ignored: the
    theme decides, so the glyph stays visible when the theme changes."""
    return icons.glyph_icon(text, size, bold)


class IconButton(QPushButton):
    """A square icon only button.

    The square comes from the stylesheet (role "icon": the same inside box for
    width and height, so the side equals the control height and the button
    lines up with the inputs beside it). The artwork is one of UVR's vector
    icons by file name ("folder.svg"), or a glyph (one character), and is
    re-tinted and re-sized when the theme or the UI scale changes."""

    def __init__(self, artwork: str = "", tooltip: str = "", glyph: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("role", "icon")
        self.artwork = artwork
        self.glyph = glyph
        self._last_auto_name = ""
        self.setCursor(Qt.PointingHandCursor)
        # the keyboard reaches an icon button with Tab, a click does not leave it focused: Fusion
        # draws the focused state with the accent tint, which would look like a button stuck lit
        # after a click
        self.setFocusPolicy(Qt.TabFocus)
        if tooltip:
            self.setToolTip(tooltip)
        self._register()
        self.rescale()
        self._name_from_artwork()

    def _register(self) -> None:
        theme.notifier.changed.connect(self.rescale)

    def set_artwork(self, artwork: str = "", glyph: str = "") -> None:
        self.artwork = artwork
        self.glyph = glyph
        self.rescale()
        self._name_from_artwork()

    def setToolTip(self, text: str) -> None:  # noqa: N802
        """An icon has no text: a short tooltip is what a screen reader says for it (a long hint
        leaves the name from the artwork), unless a name was set by hand."""
        super().setToolTip(text)
        if not text:
            return
        current = self.accessibleName()
        if current and current != self._artwork_name() and current != self._last_auto_name:
            return
        line = text.split("\n")[0].strip()
        name = line if len(line) <= 60 else (self._artwork_name() or line.split(". ")[0][:60])
        self._last_auto_name = name
        self.setAccessibleName(name)

    def _artwork_name(self) -> str:
        """A readable name from the artwork file ("open_folder.svg" -> "Open folder")."""
        stem = (self.artwork or "").rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()
        return stem[:1].upper() + stem[1:] if stem else (self.glyph or "")

    def _name_from_artwork(self) -> None:
        if not self.accessibleName() and not self.toolTip():
            self.setAccessibleName(self._artwork_name())

    def rescale(self) -> None:
        self.setIconSize(icons.icon_size())
        if self.glyph:
            self.setIcon(icons.glyph_icon(self.glyph))
        elif self.artwork:
            self.setIcon(icons.themed_icon(self.artwork))

    def side(self) -> int:
        return theme.current().icon_button

    def sizeHint(self):  # noqa: N802
        side = self.side()
        return QSize(side, side)

    def minimumSizeHint(self):  # noqa: N802
        return self.sizeHint()


class CheckRow(QWidget):
    """A check box whose text wraps: the indicator is a QCheckBox without text and the
    text is a wrapping label beside it that toggles the box when clicked. Long option
    names (and long translations) fold onto a second line instead of widening the page."""

    def __init__(self, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.box = QCheckBox()
        self.box.setAccessibleName(text)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.label.setCursor(Qt.PointingHandCursor)
        self.label.setBuddy(self.box)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(theme.current().label_gap + 3)
        # the gap follows a Text Size change, so the row matches one built fresh at the new size
        theme.notifier.changed.connect(self._rescale)
        layout.addWidget(self.box, 0, Qt.AlignTop)
        layout.addWidget(self.label, 1)
        self.label.installEventFilter(self)
        self.box.installEventFilter(self)

    def _rescale(self) -> None:
        try:
            self.layout().setSpacing(theme.current().label_gap + 3)
        except RuntimeError:        # the row is gone
            pass

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.box and event.type() == QEvent.EnabledChange:
            # the words gray out with their box (the pages switch the box itself off)
            self.label.setEnabled(self.box.isEnabled())
            return False
        if obj is self.label and event.type() == QEvent.MouseButtonRelease and self.box.isEnabled():
            self.box.toggle()
            return True
        return super().eventFilter(obj, event)

    def text(self) -> str:
        return self.label.text()

    def setText(self, text: str) -> None:  # noqa: N802
        self.label.setText(text)
        self.box.setAccessibleName(text)

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802
        super().setEnabled(enabled)
        self.label.setEnabled(enabled)


class _ListWarmer:
    """Builds the list windows of the dropdowns ahead of their first open, one at a time while nothing
    else is going on, so a list's first open does not stutter. A list's window is made and styled at
    its first open, which costs several times what a later open does. Each dropdown that comes on the screen queues
    here; a quiet timer makes one list window per turn, never during a run, never while a popup is open."""

    queue: list = []
    timer = None
    GAP_MS = 200            # between two lists, and how often the quiet check runs
    STILL_TICKS = 3         # the pointer has not moved for this many checks (600 ms): the user is not busy
    MOST_ROWS = 60          # a longer list (the fonts) is left to its first open: its warm up is a long stall
    _last_pos = None
    _still = 0

    @classmethod
    def add(cls, combo) -> None:
        import weakref

        from PySide6.QtCore import QTimer

        cls.queue.append(weakref.ref(combo))
        if cls.timer is None:
            cls.timer = QTimer()
            cls.timer.setInterval(cls.GAP_MS)
            cls.timer.timeout.connect(cls.step)
        if not cls.timer.isActive():
            cls.timer.start()

    @classmethod
    def step(cls) -> None:
        from PySide6.QtWidgets import QApplication

        # only while the application is truly idle: a list warmed while the pointer moves or a page
        # changes stalls those events
        from PySide6.QtGui import QCursor

        pos = QCursor.pos()
        moved = pos != cls._last_pos
        cls._last_pos = pos
        cls._still = 0 if moved else cls._still + 1
        if (cls._still < cls.STILL_TICKS or QApplication.activePopupWidget() is not None
                or QApplication.mouseButtons() != Qt.NoButton or QApplication.activeModalWidget() is not None):
            return                      # the user is busy: wait
        try:
            from uvr6.ui import state_fade, window_fade

            fader = getattr(state_fade, "_fader", None)
            if fader is not None and fader.fades:
                return                  # a fade is running
        except Exception:  # noqa: BLE001
            pass
        try:
            from uvr6.ui import state_fade

            if state_fade._busy():
                return                  # a run is on: nothing extra on the GUI thread
        except Exception:  # noqa: BLE001
            pass
        while cls.queue:
            combo = cls.queue.pop(0)()
            try:
                if combo is None or getattr(combo, "_list_warm", False) or not combo.isVisible():
                    continue
                if combo.count() > cls.MOST_ROWS or combo.visibleRegion().isEmpty():
                    continue
                combo.warm_list()
                cls._still = 0          # and the next one only after another quiet spell
                break                   # one per turn
            except RuntimeError:
                continue
        if not cls.queue:
            cls.timer.stop()


class OptionCombo(QComboBox):
    """A dropdown with the UVR look. Editable combos validate on commit.

    A choice longer than the box (an ensemble pair, a long model name) is elided with an
    ellipsis instead of cut mid letter. The open list is as wide as its box (show_rows_whole: wider
    when a row needs it, for the lists that ask)."""

    def __init__(self, options=None, editable: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # Qt's default is WheelFocus: a real wheel event focuses the box before wheelEvent runs,
        # so the guard below would never hold and a scroll over the box would change the setting
        # StrongFocus keeps the mouse and the keyboard, not the wheel.
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMaxVisibleItems(18)
        self._menu_like = False
        if editable:
            self.setEditable(True)
            # on macOS Qt gives a box that becomes editable WheelFocus again (QComboBox::setEditable),
            # which undid the line above for every number box there. Set it once more, a no-op elsewhere
            self.setFocusPolicy(Qt.StrongFocus)
            self.setInsertPolicy(QComboBox.NoInsert)
            self.lineEdit().setAlignment(Qt.AlignLeft)
        if options is not None:
            self.addItems([str(o) for o in options])
        i18n.bind(self, self._retranslate_items)

    # --- the choices in the window's language ---------------------------------
    # A choice is a value UVR saves (a stem pair, "No Model Selected", an alignment mode): the box
    # shows its translation, and currentText(), itemText(), findText() and setCurrentText() keep
    # working with the English value, so settings, presets and every comparison in the code are the
    # same in every language. An editable box shows what was typed, untranslated.
    SOURCE_ROLE = Qt.UserRole + 41

    def _source(self, index: int):
        return self.itemData(index, self.SOURCE_ROLE) if 0 <= index < self.count() else None

    def _shown(self, text):
        return tr(text) if isinstance(text, str) and not self.isEditable() else text

    def insertItem(self, index: int, *args) -> None:  # noqa: N802 (Qt name)
        """insertItem(index, text[, data]) or insertItem(index, icon, text[, data]): shows the
        translation, keeps the English value."""
        from PySide6.QtGui import QIcon

        args = list(args)
        position = 1 if args and isinstance(args[0], QIcon) else 0
        text = args[position] if len(args) > position else ""
        args[position] = self._shown(text)
        index = self.count() if index < 0 or index > self.count() else index
        super().insertItem(index, *args)
        if isinstance(text, str):
            self.setItemData(index, text, self.SOURCE_ROLE)

    def addItem(self, *args) -> None:  # noqa: N802 (Qt name)
        self.insertItem(self.count(), *args)

    def insertItems(self, index: int, texts) -> None:  # noqa: N802 (Qt name)
        index = self.count() if index < 0 or index > self.count() else index
        for offset, text in enumerate(texts):
            self.insertItem(index + offset, text)

    def addItems(self, texts) -> None:  # noqa: N802 (Qt name)
        self.insertItems(self.count(), texts)

    def itemText(self, index: int) -> str:  # noqa: N802 (Qt name)
        source = self._source(index)
        return source if source is not None else super().itemText(index)

    def shown_text(self, index: int | None = None) -> str:
        """What the box shows for a row (the translation), the current row by default."""
        return super().itemText(self.currentIndex() if index is None else index)

    def currentText(self) -> str:  # noqa: N802 (Qt name)
        if self.isEditable():
            return super().currentText()
        source = self._source(self.currentIndex())
        return source if source is not None else super().currentText()

    def findText(self, text: str, flags=Qt.MatchExactly | Qt.MatchCaseSensitive) -> int:  # noqa: N802 (Qt name)
        index = self.findData(text, self.SOURCE_ROLE, flags)
        return index if index >= 0 else super().findText(text, flags)

    def setCurrentText(self, text: str) -> None:  # noqa: N802 (Qt name)
        index = -1 if self.isEditable() else self.findText(text)
        if index >= 0:
            self.setCurrentIndex(index)
        else:
            super().setCurrentText(text)

    # --- model rows with their network tag ----------------------------------
    MODEL_ROW_ROLE = Qt.UserRole + 42       # True on a row that is a model (its name is never translated)

    def set_model_rows(self, leading, rows) -> None:
        """The box lists ``leading`` choices (No Model Selected, Automatic: translated as any choice),
        then a model per ``rows`` item ``(value, name, family)``, the way the Separation list shows a
        model: its name with a Demucs "v4 | " dropped (families.shown_name) and its network tag beside
        it, ordered by network then by name, natural and case blind. The value (a stored tag like
        "Demucs: v4 | htdemucs") is what currentText, findText and the settings see, so saved settings,
        presets and UVR5's files are unchanged. A row with no family shows its name alone."""
        from uvr6.models.families import name_sort_key, shown_name
        from uvr6.ui.widgets.family_delegate import FAMILY_ROLE, FamilyDelegate

        if not isinstance(self.itemDelegate(), FamilyDelegate):
            self.setItemDelegate(FamilyDelegate(self, stars=False))
        rows = sorted(rows, key=lambda r: (name_sort_key(r[2] or "~"), name_sort_key(r[1]), str(r[0])))
        self.clear()
        for value in leading:
            self.addItem(value)
        for value, name, family in rows:
            self.addItem(value)
            row = self.count() - 1
            QComboBox.setItemText(self, row, shown_name(name) if family else name)
            self.setItemData(row, True, self.MODEL_ROW_ROLE)
            if family:
                self.setItemData(row, family, FAMILY_ROLE)
            self.setItemData(row, f"{name}   {family}" if family else name, Qt.ToolTipRole)

    def _retranslate_items(self) -> None:
        """Show every choice again in the language now loaded (the values do not change)."""
        if self.isEditable():
            return
        # the shown text changes, the value does not: the settings binder must not take the signal Qt
        # sends for it as a choice. Otherwise a box showing its first row for a value not in its list
        # (a GPU or a secondary model gone since) would write that first row over the saved value
        self.retranslating = True
        try:
            for index in range(self.count()):
                source = self._source(index)
                if source is not None and not self.itemData(index, self.MODEL_ROW_ROLE):
                    QComboBox.setItemText(self, index, tr(source))
        finally:
            self.retranslating = False

    def set_menu_like(self, on: bool = True) -> None:
        """A box whose rows are commands (Saved Settings, Ensemble Options): on a closed box the arrow
        keys open the list and the wheel and the type ahead do nothing, instead of running the next
        command on a box that only has the focus."""
        self._menu_like = bool(on)

    def is_menu_like(self) -> bool:
        return self._menu_like

    NAV_KEYS = (Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_Home, Qt.Key_End)
    _PASS_KEYS = (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Tab, Qt.Key_Backtab, Qt.Key_Escape, Qt.Key_F4)

    # --- a box whose last rows are commands (the model pickers): the keys and the wheel on the
    # closed box walk the choices only. An action row (Install Model, Open Model
    # Folder ...) is for a deliberate choice from the open list, never for an arrow key, the wheel
    # or a typed letter on a box that only has the focus.
    _navigating = False         # a key or the wheel is moving the closed box: an action row reached is undone

    def _last_walkable_row(self) -> int | None:
        """The last row the keys may land on when the box is closed, or None for every row."""
        return None

    def _is_separator_row(self, index: int) -> bool:
        return self.itemData(index, Qt.AccessibleDescriptionRole) == "separator"

    def _step_to(self, target: int, last: int) -> None:
        """Land on ``target`` clamped to 0..last, past any separator in the direction of travel."""
        current = self.currentIndex()
        target = max(0, min(last, target))
        direction = 1 if target >= current else -1
        while 0 <= target <= last and self._is_separator_row(target):
            target += direction
        if not 0 <= target <= last or target == current:
            return
        self._navigating = True
        try:
            self.setCurrentIndex(target)
        finally:
            self._navigating = False

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        popup_closed = not self.isEditable() and not self.view().isVisible()
        if self._menu_like and popup_closed:
            if key in self.NAV_KEYS and not (event.modifiers() & Qt.AltModifier):
                self.showPopup()
                event.accept()
                return
            if event.text() and key not in self._PASS_KEYS and not (event.modifiers() & (Qt.ControlModifier | Qt.AltModifier)):
                event.ignore()      # no type ahead onto a command
                return
        last = self._last_walkable_row()
        if last is not None and popup_closed and key in self.NAV_KEYS and not (event.modifiers() & Qt.AltModifier):
            current = self.currentIndex()
            if key == Qt.Key_Home:
                target = 0
            elif key == Qt.Key_End:
                target = last
            else:
                target = current + {Qt.Key_Up: -1, Qt.Key_Down: 1, Qt.Key_PageUp: -10, Qt.Key_PageDown: 10}[key]
            self._step_to(target, last)
            event.accept()
            return
        self._navigating = True
        try:
            super().keyPressEvent(event)    # the type ahead: a letter that lands on an action is undone
        finally:
            self._navigating = False

    def wheelEvent(self, event) -> None:
        # Scrolling the page should not change a setting by accident.
        if not self.hasFocus() or self._menu_like:
            event.ignore()
            return
        last = self._last_walkable_row()
        if last is not None:
            delta = event.angleDelta().y()
            if delta:
                self._step_to(self.currentIndex() + (-1 if delta > 0 else 1), last)
            event.accept()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        if self.isEditable():
            super().paintEvent(event)
            return
        from PySide6.QtWidgets import QStyle, QStyleOptionComboBox, QStylePainter

        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        if self.currentIndex() < 0 and self.placeholderText():
            option.currentText = self.placeholderText()      # nothing chosen yet: the hint, as Qt's own box shows it
        field = self.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self)
        option.currentText = self.fontMetrics().elidedText(option.currentText, Qt.TextElideMode.ElideRight, max(8, field.width() - 4))
        painter.drawComplexControl(QStyle.CC_ComboBox, option)
        painter.drawControl(QStyle.CE_ComboBoxLabel, option)
        painter.end()

    def is_elided(self) -> bool:
        """Whether the shown choice had to be shortened to fit the box."""
        from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        field = self.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self)
        return self.fontMetrics().horizontalAdvance(option.currentText) > field.width() - 4

    _list_warm = False

    WARM_AFTER_MS = 260     # the pointer has rested on the box this long (its hover fade is over): its list is made ready

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        # the list of the one box the pointer rests on is made ready, never the others (warming every
        # list while the application idles stalls the GUI thread)
        if not self._list_warm and QApplication.platformName() != "offscreen" and self.count() <= _ListWarmer.MOST_ROWS:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(self.WARM_AFTER_MS, self, self._warm_if_resting)

    def _warm_if_resting(self) -> None:
        try:
            if (self._list_warm or not self.underMouse() or QApplication.mouseButtons() != Qt.NoButton
                    or QApplication.activePopupWidget() is not None):
                return
            self.warm_list()
        except RuntimeError:
            pass

    def warm_list(self) -> None:
        """Make and style this dropdown's list window now, unseen, so its first open is as quick as a
        later one (_ListWarmer)."""
        self._list_warm = True
        from uvr6.ui import popup_motion

        view = self.view()
        container = view.window()
        if container is self.window() or container.isVisible():
            return
        popup_motion.round_window(container)    # its clear corners, before its window exists
        container.ensurePolished()
        view.ensurePolished()
        if self.count():
            view.sizeHintForRow(0)              # the delegate and the fonts of a row
        container.winId()                       # the window itself

    def showPopup(self) -> None:  # noqa: N802
        if not hasattr(self, "popup_width"):      # a picker with its own width rule keeps it
            # every list is as wide as its box, never hanging past it: a row too long for it is cut
            # with an ellipsis and shows its whole text when the pointer rests on it
            # the one exception (show_rows_whole): a list that opens wider than its box when
            # its rows need it, sized before it shows so it never changes size on the screen
            wanted = getattr(self, "wanted_list_width", None)
            if callable(wanted):
                from uvr6.ui import popup_motion as _motion

                self.view().setMinimumWidth(_motion.wide_list_span(self, wanted())[1])
            else:
                self.view().setMinimumWidth(self.width())
            self.explain_cut_rows()
        # drawn once at opacity 0, kept inside the window, then a soft fade
        from uvr6.ui import popup_motion

        container = self.view().window()
        popup_motion.before_show(container)
        super().showPopup()
        if container.isVisible():
            popup_motion.fade_in(container, popup_motion.place_combo_popup(self))

    ROW_CHROME = 36     # what a row needs beside its words: the list's edge and padding, the row's own

    def show_rows_whole(self) -> None:
        """This list opens wider than its box when a row's words do not fit, so names
        show in full, exactly like the model list. popup_motion.place_combo_popup asks
        ``wanted_list_width`` and keeps the list inside the window. Where every row fits, at the default
        text sizes, the list is as wide as its box, as every list is."""
        self.wanted_list_width = self._rows_width

    def _rows_width(self) -> int:
        """The width the widest row needs: the row as its delegate measures it (words and the row's own
        padding), the list's edge and padding on both sides, and its scroll bar (a list cut to the
        window's bottom scrolls)."""
        view = self.view()
        view.ensurePolished()
        fm = view.fontMetrics()
        widest = 0
        for row in range(self.count()):
            text = self.itemData(row, Qt.DisplayRole)
            if isinstance(text, str) and text:
                widest = max(widest, fm.horizontalAdvance(text))
        row = max(view.sizeHintForColumn(0), widest + theme.pixel(24))
        around = 2 * (theme.pixel(4) + 1) + view.verticalScrollBar().sizeHint().width() + theme.pixel(2)
        return row + around

    def explain_cut_rows(self) -> None:
        """A row whose text the list cuts with an ellipsis gets its whole text as a tooltip (a row
        with its own tooltip keeps it)."""
        view = self.view()
        fm = view.fontMetrics()
        room = self.width() - theme.pixel(self.ROW_CHROME)
        for row in range(self.count()):
            text = self.itemText(row)
            if not text or self.itemData(row, Qt.ToolTipRole):
                continue
            if fm.horizontalAdvance(text) > room:
                self.setItemData(row, text, Qt.ToolTipRole)

    def hidePopup(self) -> None:  # noqa: N802
        from uvr6.ui import popup_motion

        super().hidePopup()
        popup_motion.settle_now(self.view().window())
        popup_motion.mark_side(self, None)


# A boolean setting as a two choice dropdown (TTA, Apollo's TTA and
# Clock Drift Correction): the choice reads Off or On, the setting stays a bool
SWITCH_OFF = "Off"
SWITCH_ON = "On"


def switch_value(label: str) -> bool:
    """The bool a shown choice stands for (the English or the translated word, or a stored text)."""
    text = str(label).strip()
    return text in (SWITCH_ON, tr(SWITCH_ON)) or text.lower() in ("true", "1", "on")


def switch_label(value) -> str:
    """The choice shown for a stored value (a bool, or the text an old settings file kept)."""
    on = value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1", "on")
    return tr(SWITCH_ON) if on else tr(SWITCH_OFF)


class SwitchCombo(OptionCombo):
    """Off or On, bound to a boolean setting: a dropdown the same height and shape as the ones beside
    it, where a lone check box would float in the row. The two words follow the language."""

    def __init__(self, binder, key: str, parent: QWidget | None = None):
        super().__init__([tr(SWITCH_OFF), tr(SWITCH_ON)], parent=parent)
        self._binder = binder
        self._key = key
        binder.bind_combo(self, key, coerce=switch_value, display=switch_label)
        i18n.bind(self, self.retranslate)

    def key(self) -> str:
        return self._key

    def is_on(self) -> bool:
        return switch_value(self.currentText())

    def set_on(self, on: bool) -> None:
        self.setCurrentText(switch_label(bool(on)))

    def retranslate(self) -> None:
        """The two choices in the current language, the chosen one kept."""
        self.blockSignals(True)
        self.clear()
        self.addItems([tr(SWITCH_OFF), tr(SWITCH_ON)])
        self.blockSignals(False)
        self._binder.refresh(self._key)


class ModelCombo(OptionCombo):
    """A model picker: the models, a separator, then the action rows UVR5 put
    at the bottom of every model dropdown (Install Model, Edit Model Config,
    Open Model Folder, Download More Models).

    A model UVR can't download and that is not installed (MuScriptor, whose makers ask for a
    sign-in) can be listed after the models: grayed out, its tag where a network stands. Choosing it
    keeps the model that was chosen and asks for the way to get it (``locked_chosen``)."""

    action_triggered = Signal(str)
    model_selected = Signal(str)
    locked_chosen = Signal(str)       # the name of a grayed out model that was chosen

    SEPARATOR = "separator"

    def __init__(self, placeholder: str, parent: QWidget | None = None):
        super().__init__(parent=parent)
        self.placeholder = placeholder
        self._models: list[str] = []
        self._actions: list[str] = []
        self._locked: list[str] = []
        self._last_model = placeholder
        self.currentIndexChanged.connect(self._on_index_changed)

    def _last_walkable_row(self) -> int:
        return len(self._models)        # the placeholder and the models: the keys never reach an action row

    def set_models(self, models: list[str], actions: list[str], current: str | None = None,
                   families: dict | None = None, locked: dict | None = None) -> None:
        """``families`` (name -> network tag) shows each model with its tag, by network then name, as
        the Separation list does. ``locked`` (name -> the English text of its tag, "Sign in")
        lists models that are not installed and that UVR can't download, grayed out after the models."""
        self._models = list(models)
        self._actions = list(actions)
        self._locked = [name for name in (locked or {}) if name not in self._models]
        self.blockSignals(True)
        if families is not None:
            self.set_model_rows([self.placeholder], [(m, m, families.get(m, "")) for m in self._models])
            self._models = [self.itemText(row) for row in range(1, self.count())]
        else:
            self.clear()
            self.addItem(self.placeholder)
            self.addItems(self._models)
        if self._locked:
            from uvr6.ui.widgets.family_delegate import FAMILY_ROLE, LOCKED_ROLE, STARRABLE_ROLE, FamilyDelegate

            if not isinstance(self.itemDelegate(), FamilyDelegate):
                self.setItemDelegate(FamilyDelegate(self, stars=False))
            for name in self._locked:
                self.addItem(name)
                row = self.count() - 1
                self.setItemData(row, True, self.MODEL_ROW_ROLE)      # a model's name: never translated
                self.setItemData(row, False, STARRABLE_ROLE)
                self.setItemData(row, locked[name], LOCKED_ROLE)
                self._say_locked(row)
        if self._actions:
            self.insertSeparator(self.count())
            for action in self._actions:
                self.addItem(action)
        self.blockSignals(False)
        target = current if current is not None else self._last_model
        self.select_model(target)

    def select_model(self, name: str) -> None:
        self.blockSignals(True)
        idx = self.findText(name) if name in self._models else 0
        self.setCurrentIndex(max(idx, 0))
        self.blockSignals(False)
        self._last_model = self.currentText()

    def current_model(self) -> str:
        return self._last_model

    def locked_models(self) -> list[str]:
        """The grayed out models the list shows (not installed, UVR can't download them)."""
        return list(self._locked)

    def _say_locked(self, row: int) -> None:
        """The tag and the tooltip of a grayed out row, in the language shown."""
        from uvr6.ui.widgets.family_delegate import FAMILY_ROLE, LOCKED_ROLE
        from uvr6.ui.dialogs.gated_model import CLICK_FOR_STEPS

        tag = tr(self.itemData(row, LOCKED_ROLE) or "")
        self.setItemData(row, tag, FAMILY_ROLE)
        name = self.itemText(row)
        # rich text, so the hint wraps at a readable width
        self.setItemData(row, tooltip_html([f"{name}   {tag}", tr(CLICK_FOR_STEPS)]), Qt.ToolTipRole)

    def _retranslate_items(self) -> None:
        super()._retranslate_items()
        from uvr6.ui.widgets.family_delegate import LOCKED_ROLE

        for row in range(self.count()):
            if self.itemData(row, LOCKED_ROLE):
                self._say_locked(row)

    def _on_index_changed(self, index: int) -> None:
        text = self.itemText(index)
        if text in self._locked:
            from uvr6.ui.widgets.family_delegate import LOCKED_ROLE

            if self.itemData(index, LOCKED_ROLE):
                # nothing to choose yet: the model that was chosen stays, and the window says how to get this one
                self.select_model(self._last_model)
                if not self._navigating:
                    self.locked_chosen.emit(text)
                return
        if text in self._actions:
            # restore the previous model, then let the window handle the action
            self.select_model(self._last_model)
            if not self._navigating:
                self.action_triggered.emit(text)
            return
        if text == self.placeholder or text in self._models:
            self._last_model = text
            self.model_selected.emit(text)


class PathRow(QWidget):
    """[Select Input] [path entry] [browse icon]  (the two rows under the banner)."""

    browse_clicked = Signal()
    button_clicked = Signal()
    entry_clicked = Signal()      # a click on the read only path (the input row opens the Input Manager)
    path_dropped = Signal(list)

    def __init__(self, button_text: str, parent: QWidget | None = None, accept_drops: bool = True):
        super().__init__(parent)
        self.layout_ = QHBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.button = QPushButton(button_text)
        self.button.setProperty("role", "outline")
        self.button.setCursor(Qt.PointingHandCursor)
        self.entry = QLineEdit()
        self.entry.setReadOnly(True)
        self.entry.setProperty("role", "path")      # the file rows' own look in the light family (theme.path_bg)
        self.entry.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.browse = IconButton("folder.svg")
        i18n.bind_text(self.browse, "Open the folder", "setAccessibleName")
        self.layout_.addWidget(self.button)
        self.layout_.addWidget(self.entry, 1)
        self.layout_.addWidget(self.browse)
        self.button.clicked.connect(self.button_clicked.emit)
        self.browse.clicked.connect(self.browse_clicked.emit)
        if accept_drops:
            self.setAcceptDrops(True)
            self.entry.setAcceptDrops(False)
        self.entry.installEventFilter(self)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.entry and event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton \
                and self.entry.isReadOnly() and self.entry.rect().contains(event.position().toPoint()):
            self.entry_clicked.emit()
        return super().eventFilter(obj, event)

    BUTTON_WIDTH = 150   # the least width of the row's button at scale 1.0: one button column for every row

    def rescale(self) -> None:
        t = theme.current()
        self.layout_.setSpacing(t.inline_gap)
        self.button.setMinimumWidth(theme.pixel(self.BUTTON_WIDTH))

    def button_width(self) -> int:
        """The width the row's button takes: the shared minimum, or its text when that is longer."""
        return max(self.button.minimumWidth(), self.button.sizeHint().width())

    def path_column(self) -> int:
        """Where the path starts, from the row's left edge (the button and the inline gap): the
        content column every line under a path row aligns with."""
        return self.button_width() + self.layout_.spacing()

    def add_control(self, widget: QWidget) -> None:
        """A small control between the path and the folder button (the output format)."""
        self.layout_.insertWidget(self.layout_.indexOf(self.browse), widget)

    def set_text(self, text: str) -> None:
        # a settings file can hold a number where a path belongs: it reads as text, the window still opens
        self.entry.setText("" if text is None else str(text))
        self.entry.setCursorPosition(0)

    clear_requested = Signal()    # the path box's right click Clear (the two file rows)

    def set_drop_lit(self, lit: bool) -> None:
        """The path box lights in the accent colour while files dragged over it would land here."""
        set_flag(self.entry, "drop_target", bool(lit))

    def enable_clear_menu(self) -> None:
        """A right click on the path box (or the Menu key, or Shift+F10) offers Clear."""
        self.entry.setContextMenuPolicy(Qt.CustomContextMenu)
        self.entry.customContextMenuRequested.connect(self._clear_menu)

    def clear_menu(self) -> QMenu:
        menu = QMenu(self)
        action = menu.addAction(tr("Clear"), self.clear_requested.emit)
        action.setEnabled(bool(self.entry.text()))
        return menu

    def _clear_menu(self, pos) -> None:
        menu = self.clear_menu()
        menu.exec(self.entry.mapToGlobal(pos))
        menu.deleteLater()

    def dragEnterEvent(self, event) -> None:
        # files only: a web link dragged from a browser is refused here, so the copy cursor never
        # promises a drop that would do nothing
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.path_dropped.emit(paths)
            event.acceptProposedAction()


class SearchField(QLineEdit):
    """A filter box: a placeholder and, once there is text, UVR's own clear glyph at the end
    (Fusion's grey disc would be the one foreign icon on the window)."""

    def __init__(self, placeholder: str = "", parent: QWidget | None = None, translate: bool = True):
        super().__init__(parent)
        self.setClearButtonEnabled(True)
        self._clear_action = self.findChild(QAction, "_q_qlineeditclearaction")
        if placeholder:
            if translate:
                i18n.bind_text(self, placeholder, "setPlaceholderText")
            else:
                self.setPlaceholderText(placeholder)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def rescale(self) -> None:
        if self._clear_action is not None:
            self._clear_action.setIcon(icons.themed_icon("clear.svg"))

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt name)
        """Escape empties a search that holds text. Only an empty one lets Escape go on and close
        the window."""
        if event.key() == Qt.Key_Escape and self.text():
            self.clear()
            event.accept()
            return
        super().keyPressEvent(event)


def _prefix(source: str) -> str:
    """The words before the first placeholder of a translated message ("Warning: {text}" gives
    "Warning:"), in small letters."""
    return tr(source).split("{")[0].strip().casefold()


class ConsoleNoteColors(QSyntaxHighlighter):
    """The console's notes in the theme's quiet grey, and colour kept for what needs it
    (UVR5's console: notes in grey, errors and warnings stand out). A line that
    starts with "Warning:" is drawn in the theme's warning colour, a failed run or an error in its
    danger colour, in the window's language and in English."""

    WARNING = ("Warning: {warning}", "Warning: {text}")
    ERROR = ("Process failed, please see error log\n", "Not enough files to process.\n", "Error: {0}", "Error")

    def highlightBlock(self, text: str) -> None:  # noqa: N802
        line = text.strip().casefold()
        if not line:
            return
        kind = None
        if any(line.startswith(p) for p in self._prefixes(self.ERROR)) or line.startswith("traceback"):
            kind = "danger_text"
        elif any(line.startswith(p) for p in self._prefixes(self.WARNING)):
            kind = "warning"
        if kind is None:
            return
        form = QTextCharFormat()
        form.setForeground(QColor(getattr(theme.current(), kind)))
        self.setFormat(0, len(text), form)

    @staticmethod
    def _prefixes(sources) -> set:
        out = set()
        for source in sources:
            out.add(source.split("{")[0].strip().casefold())
            out.add(_prefix(source))
        return {p for p in out if p}


class ConsoleWidget(QPlainTextEdit):
    """The command console (UVR5 ThreadSafeConsole) with copy and clear on right click."""

    BASE_MIN_HEIGHT = 120     # the least height, at scale 1.0, on a screen with room (the window may lower it)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("role", "console")
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self.setMaximumBlockCount(5000)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self._min_height: int | None = None
        self._header = ""           # UVR5's first line ("Ultimate Vocal Remover v6 [date time]")
        self._notes = ConsoleNoteColors(self.document())
        self._strip = 0             # the height kept free under the text for the corner's line (time_left.py)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    # --- the first line --------------------------------------------------------------------------
    def set_header(self, text: str) -> None:
        """The console's first line. It is there whenever the console is cleared or reset, and only a
        new run takes it away."""
        self._header = str(text or "").rstrip("\n")
        if not self.toPlainText():
            self.write(self._header + "\n")

    def header(self) -> str:
        return self._header

    def clear(self) -> None:  # noqa: D401 (Qt name)
        """Empty the console back to its first line (Clear, and every reset)."""
        super().clear()
        if self._header:
            self.write(self._header + "\n")

    def clear_for_run(self) -> None:
        """A new run starts: the console is emptied whole, the first line too (UVR5's start)."""
        super().clear()

    def focusInEvent(self, event) -> None:  # noqa: N802
        """A very faint cue while the console holds the focus, by click or by key, faded in and out
        through state_fade (the theme's console rules read ``consolefocus``, never :focus, which
        switches before this runs). ``keyfocus`` still says whether the keyboard brought it."""
        self._mark_keyfocus(event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason))
        super().focusInEvent(event)
        self._fade_cue(True)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._mark_keyfocus(False)
        super().focusOutEvent(event)
        self._fade_cue(False)

    def _fade_cue(self, shown: bool) -> None:
        value = "true" if shown else "false"
        if self.property("consolefocus") == value:
            return

        def apply():
            self.setProperty("consolefocus", value)
            self.style().unpolish(self)
            self.style().polish(self)
            self.viewport().update()

        try:
            from uvr6.ui import state_fade

            state_fade.change(self, apply, ms=state_fade.HOVER_IN_MS if shown else state_fade.HOVER_OUT_MS)
        except Exception:  # noqa: BLE001
            apply()

    def _mark_keyfocus(self, shown: bool) -> None:
        value = "true" if shown else "false"
        if self.property("keyfocus") != value:
            self.setProperty("keyfocus", value)
            self.style().unpolish(self)
            self.style().polish(self)

    def rescale(self) -> None:
        self.setMinimumHeight(self._min_height if self._min_height is not None else theme.pixel(self.BASE_MIN_HEIGHT))
        self._notes.rehighlight()      # the warning and error colours of the new theme

    def set_minimum_rows(self, pixels: int | None) -> None:
        """The least height the console keeps, in pixels (None: the default). A short screen lowers it:
        the console is the one part of the window that can give height without losing a control."""
        self._min_height = None if pixels is None else max(theme.pixel(32), int(pixels))
        self.rescale()
        self.updateGeometry()

    def keep_strip(self, pixels: int) -> None:
        """Keep this height free under the text. A console that showed its end still shows it."""
        if pixels == self._strip:
            return
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum()
        self._strip = int(pixels)
        self.setViewportMargins(0, 0, 0, self._strip)
        if at_end:
            bar.setValue(bar.maximum())

    def strip(self) -> int:
        return self._strip

    def rows_height(self, rows: int) -> int:
        """The height that shows ``rows`` lines of text: the lines at the console's font, the document
        margin and the frame (the stylesheet's border and padding). The window's default size is
        built from it."""
        margin = int(round(self.document().documentMargin()))
        return int(rows) * self.fontMetrics().lineSpacing() + 2 * margin + 2 * self.frameWidth()

    def write(self, text: str) -> None:
        """Adds ``text`` at the end. Written with a cursor of its own, so text the user selected stays
        selected, and the console follows the new lines only when it showed its end before: a user
        who scrolled up to read is not pulled to the bottom on every line of a run.
        Scrolled back down to the end, it follows again."""
        from PySide6.QtGui import QTextCursor

        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum()
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        if at_end:
            bar.setValue(bar.maximum())

    def _menu(self, pos) -> None:
        menu = QMenu(self)
        copy = menu.addAction(tr("Copy"), self.copy)
        copy.setEnabled(self.textCursor().hasSelection())     # nothing selected: nothing to copy
        menu.addAction(tr("Copy All"), self._copy_all)
        menu.addSeparator()
        menu.addAction(tr("Clear"), self.clear)
        menu.exec(self.mapToGlobal(pos))
        menu.deleteLater()

    def _copy_all(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.toPlainText())


F1_LINE = "F1 opens the full explanation in the Help Guide."


def plain_tooltip(text) -> str:
    """``text`` as a tooltip that shows exactly these characters.

    Qt decides by the look of a tooltip's text whether it is rich text, and rich text may name a
    picture, which Qt then opens from the disk or from a network share. Text that came from the
    online model lists (a model's name) must never be read that way. Text Qt would take for plain
    is returned as it is, anything else is escaped and wrapped so it is shown literally."""
    import html

    from PySide6 import QtGui

    text = str(text or "")
    try:
        rich = bool(QtGui.Qt.mightBeRichText(text))
    except Exception:  # noqa: BLE001 (a binding without the helper: any tag opener counts)
        rich = "<" in text
    if not rich:
        return text
    return "<span style='white-space: pre-wrap'>" + html.escape(text, quote=False) + "</span>"


def tooltip_html(parts) -> str:
    """A tooltip that wraps: Qt lays a plain text tooltip out on one line however long it is, so a
    long hint would run across the screen. As rich text, one
    paragraph per part, Qt word wraps it at a readable width. ``tooltip_text`` reads it back."""
    import html

    parts = [str(p) for p in parts if p]
    if not parts:
        return ""
    return "".join("<p>" + html.escape(p).replace("\n", "<br>") + "</p>" for p in parts)


def accessible_name(widget: QWidget) -> str:
    """What a screen reader is told the widget is called: its accessible name, else what Qt derives
    (a button's text, a buddy label's text, a box's label), through Qt's own accessibility interface."""
    from PySide6.QtGui import QAccessible

    try:
        iface = QAccessible.queryAccessibleInterface(widget)
    except RuntimeError:
        return ""
    if iface is None:
        return ""
    return (iface.text(QAccessible.Name) or "").strip()


def accessible_description(widget: QWidget) -> str:
    """What a screen reader is told about the widget, through Qt's own accessibility interface."""
    from PySide6.QtGui import QAccessible

    try:
        iface = QAccessible.queryAccessibleInterface(widget)
    except RuntimeError:
        return ""
    if iface is None:
        return ""
    return (iface.text(QAccessible.Description) or "").strip()


def tooltip_text(widget: QWidget) -> str:
    """The plain text of a widget's tooltip (a hint's paragraphs joined by blank lines)."""
    from PySide6.QtGui import QTextDocument

    raw = widget.toolTip()
    if not raw:
        return ""
    doc = QTextDocument()
    doc.setHtml(raw)
    return doc.toPlainText().replace("\n\n", "\n").strip().replace("\n", "\n\n") if "<p>" in raw else raw


SHORTCUT_LINE = "Shortcut: {0}"

# the widgets that never name themselves: a hinted one of these with no name of its own (no buddy label,
# no accessible name set by hand) takes its help topic's title as its accessible name
_UNNAMED_KINDS = (QComboBox, QLineEdit, QPlainTextEdit)


class HoverHint:
    """Installs UVR5's help hints as tooltips, switchable at runtime and retranslated
    when the language changes (the English source is kept, not the translation).

    A widget's hint can carry a detail that changes with its state (the model picker says what
    the chosen model is for): ``set_detail`` takes a callable that returns the translated line,
    asked again at every retranslation, and the line stays even with the help hints off.

    The registry is the source of what a screen reader says as well: a
    hinted control's accessible description is its hint (the simple text, the detail line and the
    shortcut line), written whether or not the tooltips are on (that switch is visual), and never
    over a description a widget set by hand. A control with a topic and no name of its own (a bare
    slider, a box without a buddy label, a list) takes the topic's title as its name, so nothing a
    user can Tab to is nameless. ``set_shortcut`` adds the keys of the control's keyboard
    shortcut to its tooltip and its description."""

    def __init__(self) -> None:
        self._entries: dict[QWidget, str] = {}
        self._details: dict[QWidget, object] = {}
        self._topics: dict[QWidget, str] = {}
        self._shortcuts: dict[QWidget, str] = {}
        self._described: dict[QWidget, str] = {}     # the accessible description this registry last wrote
        self._named: dict[QWidget, str] = {}         # the accessible name this registry last wrote
        # every watched widget under its id. The registry holds the widget here until its own end is told,
        # so the id stays its own for that long and no later widget can be taken for it
        self._watched: dict[int, QWidget] = {}
        self.enabled = True

    def _watch(self, widget: QWidget) -> None:
        """A widget that goes (a dialog opened per use registers its hints each time) takes its
        entries with it, so the registry does not grow by the dialogs of a session.

        Each widget's end forgets that widget alone. A sweep of all six tables at every end would
        cost the square of their number when thousands of hinted widgets are destroyed in one go
        (the hidden Settings Guide on a theme change)."""
        key = id(widget)
        if key in self._watched:
            return
        import shiboken6

        self._watched[key] = widget
        try:
            if not shiboken6.isValid(widget):
                raise RuntimeError("the widget was deleted before its hint was set")
            widget.destroyed.connect(lambda *_a, key=key: self._forget(key))
        except RuntimeError:
            self._forget(key)       # gone already: nothing of it is kept, and the error goes on to the caller
            raise

    def _forget(self, key: int) -> None:
        """The watched widget ``key`` is gone: its entries leave every table. The widget is only used as
        the tables' key here (it is already deleted on the C++ side), never called."""
        widget = self._watched.pop(key, None)
        if widget is None:
            return
        for table in (self._entries, self._details, self._topics, self._shortcuts, self._described, self._named):
            table.pop(widget, None)

    def _forget_gone(self, *_args) -> None:
        """The whole sweep: every entry whose widget is deleted leaves the tables. No widget's end runs
        it (see ``_watch``): it is for a caller that wants the tables swept in one pass.
        ``_watched`` is left to each widget's own end, which is what keeps an id from being used twice."""
        import shiboken6

        for table in (self._entries, self._details, self._topics, self._shortcuts, self._described, self._named):
            for widget in [w for w in table if not shiboken6.isValid(w)]:
                del table[widget]

    def add(self, widget: QWidget, source: str) -> None:
        """A hint from a literal English source (the Help Guide does not know it: prefer ``topic``)."""
        self._entries[widget] = source
        self._watch(widget)
        self._apply(widget)

    def topic(self, widget: QWidget, key: str) -> None:
        """A hint from the help registry (``uvr6.ui.help_topics``): the topic's simple text is the
        tooltip, and the Help Guide explains the same control at length under the same title."""
        from uvr6.ui import help_topics

        t = help_topics.topic(key)
        if t is None:
            raise KeyError(f"no help topic {key!r}")
        self._topics[widget] = key
        self._entries[widget] = t.simple
        self._watch(widget)
        self._apply(widget)

    def help_topic(self, widget: QWidget, key: str) -> None:
        """F1 on ``widget`` opens ``key`` in the Help Guide, and the widget keeps the hint it has (a
        folder button with a hint of its own, the banner's theme switch). Without it F1 on these
        would open the Guide's first page."""
        self._topics[widget] = key
        self._watch(widget)

    def topic_of(self, widget: QWidget) -> str | None:
        """The help topic key of ``widget`` (None for a literal hint or no hint)."""
        return self._topics.get(widget)

    def set_shortcut(self, widget: QWidget, keys: str) -> None:
        """The keyboard shortcut of ``widget`` (a portable key sequence, "Ctrl+Return"): its tooltip
        and its accessible description say it. An empty ``keys`` removes the line."""
        if keys:
            self._shortcuts[widget] = keys
        else:
            self._shortcuts.pop(widget, None)
        self._watch(widget)
        self._apply(widget)

    def shortcut_of(self, widget: QWidget) -> str:
        return self._shortcuts.get(widget, "")

    def _shortcut_line(self, widget: QWidget) -> str:
        keys = self._shortcuts.get(widget)
        if not keys:
            return ""
        from uvr6.ui.accessibility import native_keys

        return tr(SHORTCUT_LINE).format(native_keys(keys))

    # --- what the screen reader gets ------------------------------------------------------------
    def _describe(self, widget: QWidget, lines: list[str]) -> None:
        """The accessible description is the hint's lines, unless the widget set its own."""
        text = " ".join(line.strip() for line in lines if line and line.strip())
        try:
            current = widget.accessibleDescription()
        except RuntimeError:
            return
        if current and current != self._described.get(widget, ""):
            return                  # a description set by hand (the filter's state, the clip meter): theirs
        if current != text:
            widget.setAccessibleDescription(text)
        self._described[widget] = text

    def _name(self, widget: QWidget) -> None:
        """A hinted control that nothing names (no text, no buddy label, no name set by hand) takes
        its topic's title. Buttons and labels name themselves and are left alone."""
        key = self._topics.get(widget)
        if key is None:
            return
        from PySide6.QtWidgets import QAbstractButton, QAbstractItemView, QAbstractSlider, QAbstractSpinBox

        kinds = _UNNAMED_KINDS + (QAbstractSlider, QAbstractSpinBox, QAbstractItemView)
        if isinstance(widget, (QAbstractButton, QLabel)):
            return
        parts = [part for part in (getattr(widget, "slider", None), getattr(widget, "spin", None)) if isinstance(part, QWidget)]
        if not isinstance(widget, kinds) and type(widget) is not QWidget and not parts:
            return
        from uvr6.ui import help_topics

        found = help_topics.topic(key)
        title = tr(found.title) if found is not None else ""
        if not title:
            return
        try:
            own = widget.accessibleName()
        except RuntimeError:
            return
        if own and own != self._named.get(widget, ""):
            return                  # named by hand
        derived = accessible_name(widget) if not own else ""
        if derived:
            # Qt names it already (a buddy label): a composite passes that name to its parts
            for part in parts:
                if not part.accessibleName():
                    part.setAccessibleName(derived)
            return
        if own != title:
            widget.setAccessibleName(title)
        self._named[widget] = title

    def name_unnamed(self) -> int:
        """Name every hinted control that is still nameless (after a surface was built or rebuilt):
        the number named."""
        before = len(self._named)
        for widget in list(self._topics):
            try:
                self._name(widget)
            except RuntimeError:
                continue
        return len(self._named) - before

    def has_hint(self, widget: QWidget) -> bool:
        return widget in self._entries

    def hinted_widgets(self) -> list[QWidget]:
        return list(self._entries)

    def set_detail(self, widget: QWidget, detail=None) -> None:
        """``detail`` is a callable returning a line of text, or None to drop the detail."""
        if detail is None:
            self._details.pop(widget, None)
        else:
            self._details[widget] = detail
            self._watch(widget)     # a detail on a widget with no hint goes with its widget too
        if widget in self._entries:
            self._apply(widget)
        else:
            text = detail() if detail else ""
            widget.setToolTip(text)

    def refresh_detail(self, widget: QWidget) -> None:
        """The detail's line changed (a setting it depends on): the tooltip is written again."""
        if widget in self._details:
            self._apply(widget) if widget in self._entries else self.set_detail(widget, self._details[widget])

    def _apply(self, widget: QWidget) -> None:
        source = self._entries.get(widget, "")
        parts = [tr(source)] if (self.enabled and source) else []
        detail_line = ""
        detail = self._details.get(widget)
        if detail is not None:
            detail_line = detail() or ""
            if detail_line:
                parts.append(detail_line)
        shortcut = self._shortcut_line(widget)
        if shortcut and self.enabled:
            parts.append(shortcut)
        if parts and self.enabled and widget in self._topics:
            parts.append(tr(F1_LINE))
        widget.setToolTip(tooltip_html(parts))
        # the screen reader hears the hint whether or not the tooltips are shown
        self._describe(widget, [tr(source) if source else "", detail_line, shortcut])
        self._name(widget)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.retranslate()

    def retranslate(self) -> None:
        for widget in list(self._entries):
            try:
                self._apply(widget)
            except RuntimeError:
                for table in (self._entries, self._details, self._topics, self._shortcuts, self._described, self._named):
                    table.pop(widget, None)
