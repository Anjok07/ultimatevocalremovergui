"""No line left behind when the light leaves a row of a list.

A lit row is a rounded band drawn with smooth edges. At a display scale like 125 % a row's edge can
fall between two screen pixels, and the band's edge then tints the pixel row it shares with its
neighbour. When the light moves on, Qt repaints exactly the rows that changed, and at such a scale
that repaint stops short of the shared pixel row: a thin line in the highlight's colour stays between
the rows, one more for every row the pointer passes (a user's report of 11 December 2026: Windows at
125 %, the model list).

Here every list (a dropdown's list, the Ensemble's models, the Download Center's table, a tree)
repaints a little more than the row when its light moves: the row and two pixels above and below it.
The light moves with the current row (a dropdown's list follows the pointer that way) and with the
pointer itself (rows that light under it), so both are watched. Nothing about how a row looks changes.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QModelIndex, QObject, QPersistentModelIndex
from PySide6.QtWidgets import QAbstractItemView, QApplication

MARGIN = 2      # logical pixels repainted above and below a row whose light changed

_ATTRIBUTE = "_uvr_row_repaint"


def repaint_row(view: QAbstractItemView, index) -> None:
    """Ask for the row of ``index`` to be repainted with its margin."""
    try:
        index = QModelIndex(index) if isinstance(index, QPersistentModelIndex) else index
        if index is None or not index.isValid():
            return
        rect = view.visualRect(index)
        if rect.isEmpty():
            return
        viewport = view.viewport()
        # the whole row, whatever the column under the pointer: a table's light runs across it
        rect.setLeft(0)
        rect.setRight(viewport.width())
        viewport.update(rect.adjusted(0, -MARGIN, 0, MARGIN))
    except RuntimeError:        # the view or its model went away meanwhile
        pass


def _row_key(index):
    """What tells one row from another: None where there is no row."""
    if not index.isValid():
        return None
    parent = index.parent()
    return (index.row(), parent.row(), parent.internalId() if parent.isValid() else 0)


class _Rows(QObject):
    """Watches one view: its current row and the row under the pointer."""

    def __init__(self, view: QAbstractItemView):
        super().__init__(view)
        self.view = view
        self.under = QPersistentModelIndex()      # the row under the pointer
        self.under_key = None
        self.selection = None
        view.viewport().installEventFilter(self)
        self.follow_selection()

    def follow_selection(self) -> None:
        """A view gets a new selection model with every new model: the one it has now is followed."""
        selection = self.view.selectionModel()
        if selection is None or selection is self.selection:
            return
        self.selection = selection
        selection.currentChanged.connect(self._current_changed)

    def _current_changed(self, current, previous) -> None:
        repaint_row(self.view, previous)
        repaint_row(self.view, current)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.MouseMove or kind == QEvent.HoverMove:
            try:
                index = self.view.indexAt(event.position().toPoint())
            except RuntimeError:
                return False
            key = _row_key(index)
            if key != self.under_key:
                repaint_row(self.view, self.under)
                repaint_row(self.view, index)
                self.under = QPersistentModelIndex(index)
                self.under_key = key
        elif kind == QEvent.Leave or kind == QEvent.HoverLeave:
            repaint_row(self.view, self.under)
            self.under = QPersistentModelIndex()
            self.under_key = None
        return False


def watch(view: QAbstractItemView) -> None:
    """Watch ``view`` (once). Called by itself for every list that is shown."""
    rows = getattr(view, _ATTRIBUTE, None)
    if isinstance(rows, _Rows):
        rows.follow_selection()
        return
    setattr(view, _ATTRIBUTE, _Rows(view))


class _Watcher(QObject):
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Show and isinstance(obj, QAbstractItemView):
            try:
                watch(obj)
            except Exception:  # noqa: BLE001 (a repaint helper never breaks a list)
                pass
        return False


_installed: _Watcher | None = None


def install() -> None:
    """Once, for the whole application."""
    global _installed
    app = QApplication.instance()
    if app is None or _installed is not None:
        return
    _installed = _Watcher(app)
    from uvr6.ui import event_hub

    event_hub.install(_installed, (QEvent.Show,), app)
