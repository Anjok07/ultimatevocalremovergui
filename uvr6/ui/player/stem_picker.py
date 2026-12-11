"""Choose Stems: the step between Finished Results and AutoMashup.

After a separation, Remix in AutoMashup in the Finished Results window (or Add from Results in
the AutoMashup window) opens this small dialog. It lists the songs of the run, one line each:

    [>] [x] Song name                                  Vocals, Drums
            [x] Vocals
            [x] Drums
            [ ] Bass                                   Muted in the player
            [ ] Other

A song's box selects the stems you can hear in the player, the arrow opens its stems, and the
text at the right says what is selected. Over the list are a search box for the song names and
one button per kind of stem ("All Vocals"), which selects that stem in every song shown. The
song Finished Results is playing starts selected, so the quick way is one click on the button
at the bottom (or Enter: the button has the keyboard when the dialog opens, and Ctrl+F goes to
the search). The line over the buttons counts what is selected and says what a remix still
needs, such as a second song. It guides, it never blocks.

The list itself is ``uvr6.tools.automashup_results.StemPicker``, which knows nothing of Qt.
This file also has the label a stem's name is in Finished Results: dragged into the AutoMashup
window, it adds that stem to the remix.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QMimeData, QPoint, QRect, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDrag, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QHBoxLayout, QLabel, QLayout, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout,
    QWidget,
)

from uvr6.tools import automashup_results as ar
from uvr6.ui import help_topics, theme
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import (
    IconButton, SearchField, hint_label, plain_tooltip, separator, set_role, still_label, title_label, tooltip_html,
)

TOPIC_PICKER = "automashup_choose_stems"
TOPIC_FILTERS = "automashup_all_stems"
NAMES_SHOWN = 3         # a song's line names up to this many selected stems, then it counts them


def _topic(hints, widget: QWidget, key: str) -> None:
    """The control's hint, from the help registry (the Help Hints switch decides, where there is one)."""
    if hints is not None:
        hints.topic(widget, key)
    else:
        widget.setToolTip(tooltip_html([tr(help_topics.simple(key))]))


def _plain(text: str) -> str:
    """A name as a button's or a box's text: an ampersand in it is not a shortcut."""
    return str(text).replace("&", "&&")


class FlowLayout(QLayout):
    """Widgets in a line that goes on to the next line when the row is full (the quick buttons:
    a run can have two kinds of stem or eight, and a translation can double their width)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6):
        super().__init__(parent)
        self._items: list = []
        self._gap = int(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        return size

    def _arrange(self, rect: QRect, place: bool) -> int:
        # the lines first, then every item in the middle of its line's height (a link is shorter
        # than the buttons beside it)
        lines: list[list] = [[]]
        x = rect.x()
        for item in self._items:
            if item.isEmpty():
                continue
            width = item.sizeHint().width()
            if lines[-1] and x + width > rect.right() + 1:
                lines.append([])
                x = rect.x()
            lines[-1].append(item)
            x += width + self._gap
        y = rect.y()
        for line in lines:
            if not line:
                continue
            height = max(item.sizeHint().height() for item in line)
            x = rect.x()
            for item in line:
                hint = item.sizeHint()
                if place:
                    item.setGeometry(QRect(QPoint(x, y + (height - hint.height()) // 2), hint))
                x += hint.width() + self._gap
            y += height + self._gap
        return max(0, y - self._gap - rect.y())


class _FlowHost(QWidget):
    """The widget a FlowLayout lives in: as tall as its lines at the width it is given."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        policy = QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self.layout().heightForWidth(width) if self.layout() is not None else 0

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # the lines changed with the width: the layout above gives the new height
        needed = self.heightForWidth(self.width())
        if needed != self.minimumHeight():
            self.setMinimumHeight(needed)


class _ClickLabel(QLabel):
    """A song's name: a click on it is a click on the song's box."""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class SongItem(QWidget):
    """One song of the run: its box, its name, what is selected, and its stems when opened."""

    changed = Signal()

    def __init__(self, song: ar.SongChoice, picker: ar.StemPicker, hints=None, parent: QWidget | None = None):
        super().__init__(parent)
        self.song = song
        self.picker = picker
        self.hints = hints
        self.stem_boxes: list[tuple[ar.StemChoice, QCheckBox]] = []
        self.body: QWidget | None = None
        t = theme.current()
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(t.label_gap)
        self.header = QHBoxLayout()
        self.header.setSpacing(t.inline_gap)
        self.arrow = IconButton("chevron_right.svg")
        self.arrow.setCheckable(True)
        self.arrow.setAutoDefault(False)        # Enter is the dialog's own button, Space opens the stems
        self.arrow.toggled.connect(self.set_open)
        self.check = QCheckBox()
        self.check.setFocusPolicy(Qt.TabFocus)
        self.check.clicked.connect(self._on_song_clicked)
        self.name = _ClickLabel()
        self.name.setTextFormat(Qt.PlainText)
        self.name.setCursor(Qt.PointingHandCursor)
        self.name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.name.setMinimumWidth(theme.pixel(80))
        self.name.clicked.connect(self.check.click)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setProperty("role", "status")
        self.summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.header.addWidget(self.arrow)
        self.header.addWidget(self.check)
        self.header.addWidget(self.name, 1)
        self.header.addWidget(self.summary)
        self.box.addLayout(self.header)
        for widget in (self.arrow, self.check):
            _topic(hints, widget, TOPIC_PICKER)
        self.name.setToolTip(plain_tooltip(song.name))      # the whole name, when the line shortens it
        self.check.setAccessibleName(tr("Select {0}").format(song.name))
        self.refresh()
        self._show_arrow()

    # ------------------------------------------------------------------ the song's line
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._show_name()

    def _show_name(self) -> None:
        """The name on one line, shortened in the middle when the line is narrow (the whole name
        is in its hint when the Help Hints are off too)."""
        width = max(10, self.name.width() - 2)
        shown = self.name.fontMetrics().elidedText(self.song.name, Qt.ElideMiddle, width)
        if shown != self.name.text():
            self.name.setText(shown)

    def summary_text(self) -> str:
        """What of this song is selected, or how many stems it has."""
        stems = self.song.stems
        chosen = self.song.ticked()
        waiting = self.song.open_stems()
        if not waiting:
            return tr("Already in AutoMashup")
        if not chosen:
            there = len(stems) - len(waiting)
            if there:
                return tr("{0} of {1} already in AutoMashup").format(there, len(stems))
            return tr("1 stem") if len(stems) == 1 else tr("{0} stems").format(len(stems))
        if len(chosen) <= NAMES_SHOWN:
            names = ", ".join(stem.label for stem in chosen)
            # long names (an ensemble's outputs carry their model) are counted instead
            if self.summary.fontMetrics().horizontalAdvance(names) <= theme.pixel(220):
                return names
        if len(chosen) == len(stems):
            return tr("All {0} stems").format(len(stems))
        return tr("{0} of {1} stems").format(len(chosen), len(stems))

    def refresh(self) -> None:
        """The boxes and the text follow the list."""
        waiting = self.song.open_stems()
        self.check.blockSignals(True)
        self.check.setChecked(bool(self.song.ticked()) or not waiting)
        self.check.blockSignals(False)
        self.check.setEnabled(bool(waiting))
        self.summary.setText(self.summary_text())
        self.check.setAccessibleDescription(self.summary.text())    # a screen reader hears what is selected
        for stem, box in self.stem_boxes:
            box.blockSignals(True)
            box.setChecked(stem.ticked or stem.present)
            box.blockSignals(False)
        self._show_name()

    def _on_song_clicked(self) -> None:
        self.picker.tick_song(self.song, not self.song.ticked())
        self.refresh()
        self.changed.emit()

    # ------------------------------------------------------------------ the stems
    def is_open(self) -> bool:
        return self.arrow.isChecked()

    def _show_arrow(self) -> None:
        is_open = self.is_open()
        self.arrow.set_artwork("chevron_down.svg" if is_open else "chevron_right.svg")
        self.arrow.setAccessibleName((tr("Hide the stems of {0}") if is_open else tr("Show the stems of {0}"))
                                     .format(self.song.name))

    def set_open(self, on: bool) -> None:
        if self.arrow.isChecked() != bool(on):
            self.arrow.setChecked(bool(on))        # comes back here through the signal
            return
        if on and self.body is None:
            self._build_stems()
        if self.body is not None:
            self.body.setVisible(bool(on))
        self._show_arrow()

    def note_of(self, stem: ar.StemChoice) -> str:
        """What the line of a stem says beside its name ("" for most)."""
        if stem.present:
            return tr("Already in AutoMashup")
        if stem.silent:
            return tr("Muted in the player")
        if stem.level_db:
            return tr("Level from the player: {0} dB").format(f"{int(round(stem.level_db)):+d}")
        return ""

    def _build_stems(self) -> None:
        t = theme.current()
        self.body = QWidget()
        lines = QVBoxLayout(self.body)
        # under the song's name: past the arrow and the song's own box
        indent = self.arrow.sizeHint().width() + t.inline_gap + self.check.sizeHint().width() + t.inline_gap
        lines.setContentsMargins(indent, 0, 0, t.label_gap)
        lines.setSpacing(max(1, t.label_gap - 2))
        for stem in self.song.stems:
            line = QHBoxLayout()
            line.setSpacing(t.inline_gap)
            box = QCheckBox(_plain(stem.label))
            box.setChecked(stem.ticked or stem.present)
            box.setEnabled(not stem.present)
            box.setFocusPolicy(Qt.TabFocus)
            box.toggled.connect(lambda on, s=stem: self._on_stem_toggled(s, on))
            _topic(self.hints, box, TOPIC_PICKER)
            box.setAccessibleName(tr("{stem} of {song}").format(stem=stem.label, song=self.song.name))
            note = QLabel(self.note_of(stem))
            box.setAccessibleDescription(note.text())
            note.setProperty("role", "status")
            line.addWidget(box)
            line.addStretch(1)
            line.addWidget(note)
            lines.addLayout(line)
            self.stem_boxes.append((stem, box))
        self.box.addWidget(self.body)

    def _on_stem_toggled(self, stem: ar.StemChoice, on: bool) -> None:
        self.picker.set_ticked(stem, on)
        self.refresh()
        self.changed.emit()


class ChooseStemsDialog(QDialog):
    """Choose Stems: which stems of the run go into AutoMashup. ``adding`` is True when the
    AutoMashup window asked (Add from Results): the button then says so."""

    def __init__(self, picker: ar.StemPicker, hints=None, parent: QWidget | None = None, adding: bool = False):
        super().__init__(parent)
        self.picker = picker
        self.hints = hints
        self.adding = bool(adding)
        self.items: list[SongItem] = []
        self.filter_buttons: dict[str, QPushButton] = {}
        self.setWindowTitle(tr("Choose Stems"))
        self.setModal(True)
        self._build()
        self._refresh()
        self._fit()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        from uvr6.ui.windows import surface_margins

        t = theme.current()
        side, top = surface_margins()
        many = len(self.picker.songs) > 1
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(side, top, side, top)
        self.root.setSpacing(t.inline_gap)
        self.title = title_label(tr("Choose Stems"), translate=False)
        self.root.addWidget(self.title)
        self.intro = hint_label(tr("Select the stems for your remix. AutoMashup plays one of them from start to "
                                   "finish, the main track, and layers parts of the others into it. Nothing is "
                                   "separated again."), translate=False)
        self.root.addWidget(self.intro)

        # the search and the quick buttons: only a run of several songs needs them
        self.search = SearchField(tr("Search songs"), translate=False)
        self.search.setAccessibleName(tr("Search songs"))
        self.search.textChanged.connect(self._on_search)
        _topic(self.hints, self.search, TOPIC_PICKER)
        self.search.setVisible(many)
        self.root.addWidget(self.search)
        self.quick = _FlowHost()
        self.quick_layout = FlowLayout(self.quick, spacing=t.inline_gap)
        for name in self.picker.stem_names():
            button = QPushButton(tr("All {0}").format(_plain(name)))
            button.setProperty("role", "toggle")
            button.setProperty("wide", "true")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.TabFocus)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _checked=False, n=name: self._on_filter(n))
            _topic(self.hints, button, TOPIC_FILTERS)
            self.quick_layout.addWidget(button)
            self.filter_buttons[name] = button
        self.none_button = QPushButton(tr("Select None"))
        self.none_button.setCursor(Qt.PointingHandCursor)
        self.none_button.setAutoDefault(False)
        self.none_button.clicked.connect(self.select_none)
        _topic(self.hints, self.none_button, TOPIC_FILTERS)
        self.quick_layout.addWidget(self.none_button)
        self.quick.setVisible(many)
        self.root.addWidget(self.quick)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setAccessibleName(tr("Songs"))
        self.scroll.setMinimumHeight(theme.pixel(96))
        self.host = QWidget()
        self.lines = QVBoxLayout(self.host)
        self.lines.setContentsMargins(0, 2, t.inline_gap, 2)
        self.lines.setSpacing(max(2, t.label_gap))
        for song in self.picker.songs:
            item = SongItem(song, self.picker, self.hints)
            item.changed.connect(self._refresh)
            self.lines.addWidget(item)
            self.items.append(item)
        self.no_match = still_label("", lines=1, translate=False)
        set_role(self.no_match, "status")
        self.no_match.hide()
        self.lines.addWidget(self.no_match)
        self.lines.addStretch(1)
        self.scroll.setWidget(self.host)
        self.root.addWidget(self.scroll, 1)
        self.root.addWidget(separator())

        # the count and its guide: a line of its own over the buttons, the dialog's whole width, so
        # a sentence that says what is still missing fits at the smallest size (two lines at the most)
        self.guide = still_label("", lines=2, translate=False)
        set_role(self.guide, "status")
        _topic(self.hints, self.guide, TOPIC_PICKER)
        self.root.addWidget(self.guide)
        self.bottom = QHBoxLayout()
        self.bottom.setSpacing(t.inline_gap)
        self.cancel_button = QPushButton(tr("Cancel"))
        self.cancel_button.setProperty("role", "outline")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        self.open_button = QPushButton(tr("Add to AutoMashup") if self.adding else tr("Open in AutoMashup"))
        self.open_button.setProperty("role", "primary")
        self.open_button.setDefault(True)
        self.open_button.clicked.connect(self.accept)
        _topic(self.hints, self.open_button, TOPIC_PICKER)
        self.bottom.addStretch(1)
        self.bottom.addWidget(self.cancel_button)
        self.bottom.addWidget(self.open_button)
        self.root.addLayout(self.bottom)

        # the song Finished Results is playing shows its stems (so does a run of one song)
        for item in self.items:
            if item.song.current:
                item.set_open(True)
        # Ctrl+F goes to the search, as it does everywhere (the dialog opens with its button in focus)
        self.find_shortcut = QShortcut(QKeySequence(QKeySequence.Find), self)
        self.find_shortcut.activated.connect(self.focus_search)

    def _fit(self) -> None:
        """A calm size to open with, never more than the screen has. ``_fit_list`` then makes the
        dialog as tall as its songs need, once the real sizes are known."""
        from uvr6.ui.windows import fit_minimum, fit_size

        self.root.activate()
        # the least size: what its parts need at the least width (the lines of text over the list wrap)
        # (a run of one song is a short list: no empty room is kept under it)
        fit_minimum(self, theme.pixel(440), max(theme.pixel(250), self.root.totalMinimumHeightForWidth(theme.pixel(440))))
        fit_size(self, theme.pixel(560), theme.pixel(600))
        self._fitted = False

    def _fit_list(self) -> None:
        """The list shows all its songs when they are few, and up to a calm height when they are
        many (it scrolls then). The dialog never passes the screen."""
        from uvr6.ui.windows import room_for

        self.root.activate()
        wanted = min(max(self.host.sizeHint().height() + 6, self.scroll.minimumHeight()), theme.pixel(380))
        height = self.height() + wanted - self.scroll.height()
        height = max(self.minimumHeight(), min(height, room_for(self).height()))
        if height != self.height():
            self.resize(self.width(), height)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self._fit_list()
            self._first_focus()
        for item in self.items:
            if item.song.current:
                self.scroll.ensureWidgetVisible(item, 0, theme.pixel(40))
                break

    def _first_focus(self) -> None:
        """The keyboard starts on the button that sends the stems, so Enter is the quick way. With
        nothing selected the button waits, and the search (or the first song) starts instead."""
        if self.open_button.isEnabled():
            self.open_button.setFocus(Qt.OtherFocusReason)
        elif self.search.isVisible():
            self.search.setFocus(Qt.OtherFocusReason)
        elif self.items:
            self.items[0].check.setFocus(Qt.OtherFocusReason)

    def focus_search(self) -> None:
        if self.search.isVisible():
            self.search.setFocus(Qt.ShortcutFocusReason)
            self.search.selectAll()

    # ------------------------------------------------------------------ what is shown
    def visible_items(self) -> list[SongItem]:
        return [item for item in self.items if not item.isHidden()]

    def set_search(self, text: str) -> None:
        self.search.setText(text)

    def _shown_songs(self) -> list[ar.SongChoice]:
        return self.picker.visible(self.search.text())

    def _on_search(self, _text: str = "") -> None:
        shown = {id(song) for song in self._shown_songs()}
        for item in self.items:
            item.setVisible(id(item.song) in shown)
        self.no_match.setVisible(not shown and bool(self.items))
        if not shown:
            self.no_match.setText(tr("No song name has \"{0}\" in it.").format(self.search.text().strip()))
        self._refresh()

    def _refresh(self) -> None:
        """Every line, the quick buttons, the count and the button follow the list."""
        for item in self.items:
            item.refresh()
        shown = self._shown_songs()
        for name, button in self.filter_buttons.items():
            button.blockSignals(True)
            button.setChecked(self.picker.all_ticked(name, shown))
            button.blockSignals(False)
        count = self.picker.count()
        self.none_button.setEnabled(count > 0)
        text, values = self.picker.guide(self.adding)
        self.guide.setText(tr(text).format(**values))
        # with nothing new selected, Open in AutoMashup still opens the window when it already has
        # songs. Add to AutoMashup, asked from that window, needs a stem.
        self.open_button.setEnabled(count > 0 or (not self.adding and self.picker.can_open_empty()))
        self.open_button.setAccessibleDescription(self.guide.text())    # what a screen reader hears with the button

    # ------------------------------------------------------------------ the quick buttons
    def _on_filter(self, name: str) -> None:
        """All Vocals: that stem in every song shown. A second click takes them out again."""
        shown = self._shown_songs()
        self.picker.tick_all(name, not self.picker.all_ticked(name, shown), shown)
        self._refresh()

    def select_none(self) -> None:
        self.picker.clear()
        self._refresh()

    def chosen(self) -> list[ar.StemChoice]:
        return self.picker.chosen()

    # ------------------------------------------------------------------ Qt events
    def keyPressEvent(self, event) -> None:  # noqa: N802
        # Enter in the search box searches (it already has): it does not send the stems off
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self.focusWidget() is self.search:
            event.accept()
            return
        super().keyPressEvent(event)


def choose_stems(picker: ar.StemPicker, hints=None, parent: QWidget | None = None, adding: bool = False):
    """Ask which stems to use. The chosen ones, or None when the dialog was cancelled."""
    dialog = ChooseStemsDialog(picker, hints, parent, adding)
    try:
        if dialog.exec() != QDialog.Accepted:
            return None
        return dialog.chosen()
    finally:
        dialog.deleteLater()


class StemDragLabel(QLabel):
    """A stem's name in Finished Results. Dragged into the AutoMashup window, it adds that stem to
    the remix as what it is (its kind of track, its volume as its level). Dragged anywhere else (a
    folder, a DAW, another program), it is the saved file itself, copied, never moved.
    The label reads its row: the saved stem (``output``), the name (``stem_name``)
    and the volume slider (``slider``)."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self._press: QPoint | None = None

    @staticmethod
    def target_open() -> bool:
        """Whether a window that takes a dragged stem is on screen (the AutoMashup window)."""
        return any(getattr(w, "accepts_stems", False) and w.isVisible() for w in QApplication.topLevelWidgets())

    def enterEvent(self, event) -> None:  # noqa: N802
        # the hint that the name can be dragged: an open hand whenever the row has a saved file,
        # which can go to the AutoMashup window or to any other program
        if self.drag_stems():
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.unsetCursor()
        super().enterEvent(event)

    def drag_stems(self) -> list[ar.StemChoice]:
        """What a drag of this label carries (nothing when its row has no saved file)."""
        row = self.parentWidget()
        output = getattr(row, "output", None)
        path = getattr(output, "path", "")
        if not path or not os.path.isfile(path):
            return []       # nothing saved, or the file is gone (moved, deleted, replaced by a newer run)
        stem = str(getattr(output, "stem", "") or getattr(row, "stem_name", ""))
        slider = getattr(row, "slider", None)
        gain = slider.value() / 100.0 if slider is not None else 1.0
        return [ar.StemChoice(path=path, stem=stem, source_path=getattr(output, "source_path", ""),
                              kind=ar.kind_of_stem(stem), level_db=ar.level_of_gain(gain), ticked=True)]

    def drag_data(self) -> QMimeData | None:
        stems = self.drag_stems()
        if not stems:
            return None
        data = QMimeData()
        data.setData(ar.MIME, ar.encode(stems))
        # the file itself, for every other program (the AutoMashup window reads the stem data first)
        data.setUrls([QUrl.fromLocalFile(stem.path) for stem in stems])
        return data

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._press = event.position().toPoint() if event.button() == Qt.LeftButton else None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if (self._press is not None and event.buttons() & Qt.LeftButton
                and (event.position().toPoint() - self._press).manhattanLength() >= QApplication.startDragDistance()):
            self._press = None
            data = self.drag_data()
            if data is not None:
                drag = QDrag(self)
                drag.setMimeData(data)
                drag.exec(Qt.CopyAction)
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._press = None
        super().mouseReleaseEvent(event)
