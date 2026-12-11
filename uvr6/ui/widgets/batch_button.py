"""The batch button of the two file tools and Manual Ensemble.

One tall bordered button at the far right of the file rows, after their folder buttons, spanning both
rows (a batch is for Track A and Track B together). Its
face is the stack glyph, layered sheets. In the narrow column before it a faint bracket runs from the
middle of the first row to the middle of the last, with a short stub into the button, in the seam grey
of the open lists; it turns the theme's accent while the button is hovered or has the keyboard focus.
Every line is one device pixel wide at 100 percent and stays crisp at 125 to 200 percent.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget

from uvr6.ui import i18n, icons, pixel_snap, rest_look, theme
from uvr6.ui.i18n import tr

GLYPH = "stack.svg"


class TallButton(QPushButton):
    """A bordered button as wide as a folder button and as tall as the rows it serves."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)     # like the icon buttons: a click leaves no lit focus frame
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        theme.notifier.changed.connect(self.rescale)
        self.rescale()

    def rescale(self) -> None:
        self.setIconSize(icons.icon_size())
        self.setIcon(icons.themed_icon(GLYPH))
        self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802
        side = theme.current().control_height
        return QSize(side, side)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()


class Bracket(QWidget):
    """The faint bracket between the folder buttons and the tall button."""

    def __init__(self, button: TallButton, parent: QWidget | None = None):
        super().__init__(parent)
        self.button = button
        self.rows: list[QWidget] = []
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        button.installEventFilter(self)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(theme.pixel(12), 1)

    def lit(self) -> bool:
        return self.button.isEnabled() and (self.button.underMouse() or rest_look.focus_shown(self.button))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.button and event.type() in (QEvent.Enter, QEvent.Leave, QEvent.FocusIn, QEvent.FocusOut,
                                                   QEvent.EnabledChange):
            self.update()
        return super().eventFilter(obj, event)

    def color(self) -> QColor:
        from uvr6.ui import popup_motion

        return QColor(theme.current().accent if self.lit() else popup_motion.seam_color())

    def spans(self) -> tuple[float, float] | None:
        """The vertical middles of the first and the last row, in this widget's coordinates."""
        rows = [row for row in self.rows if row.isVisible()]
        if len(rows) < 2:
            return None
        first, last = rows[0], rows[-1]
        top = first.mapTo(self.window(), first.rect().center()).y() - self.mapTo(self.window(), self.rect().topLeft()).y()
        bottom = last.mapTo(self.window(), last.rect().center()).y() - self.mapTo(self.window(), self.rect().topLeft()).y()
        return float(top), float(bottom)

    def paintEvent(self, _event) -> None:  # noqa: N802
        spans = self.spans()
        if spans is None:
            return
        p = QPainter(self)
        grid = pixel_snap.grid_of(p)
        color = self.color()
        width = pixel_snap.line_width(p, 1.0)
        left = pixel_snap.snap_x(grid, float(theme.pixel(2)))
        right = pixel_snap.snap_x(grid, float(self.width() - theme.pixel(5)))
        top = pixel_snap.snap_y(grid, spans[0])
        bottom = pixel_snap.snap_y(grid, spans[1])
        middle = pixel_snap.snap_y(grid, (spans[0] + spans[1]) / 2.0)
        radius = float(min(theme.pixel(3), max(1, (right - left) / 2)))
        # straight runs as crisp device pixel fills, the two corners as small arcs
        pixel_snap.hline(p, left, right - radius, top, color, 1.0)
        pixel_snap.hline(p, left, right - radius, bottom, color, 1.0)
        pixel_snap.vline(p, right, top + radius, bottom - radius + width, color, 1.0)
        pixel_snap.hline(p, right, float(self.width()), middle, color, 1.0)
        p.setRenderHint(QPainter.Antialiasing)
        pen = QPen(color, width)
        pen.setCapStyle(Qt.FlatCap)
        p.setPen(pen)
        half = width / 2.0
        path = QPainterPath()
        path.moveTo(QPointF(right - radius, top + half))
        path.quadTo(QPointF(right + half, top + half), QPointF(right + half, top + radius))
        path.moveTo(QPointF(right + half, bottom - radius + half))
        path.quadTo(QPointF(right + half, bottom + half), QPointF(right - radius, bottom + half))
        p.drawPath(path)
        p.end()


class BatchButton(QWidget):
    """The bracket and the tall button, one column after the folder buttons of ``rows``.

    ``source`` is the English name of what it opens ("Batch Pairs..."), its tooltip and accessible
    name, ``topic`` its help topic. ``clicked`` fires when the button is pressed."""

    clicked = Signal()

    def __init__(self, hints, source: str, topic: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.source = source
        self.button = TallButton(self)
        self.bracket = Bracket(self.button, self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.bracket)
        layout.addWidget(self.button)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        hints.topic(self.button, topic)
        i18n.bind(self, self._retranslate)
        self.button.clicked.connect(self.clicked.emit)
        self.button.installEventFilter(self)

    def set_rows(self, rows: list[QWidget]) -> None:
        """The rows the button serves: the bracket runs from the middle of the first to the last."""
        self.bracket.rows = list(rows)
        self.bracket.update()

    def _retranslate(self) -> None:
        # the tooltip is the help topic's hint (the window's hints); the name is what it opens
        self.button.setAccessibleName(tr(self.source))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # Enter, Space and the Down arrow open it, like the other buttons that open a window
        if obj is self.button and event.type() == QEvent.KeyPress \
                and event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            if not event.isAutoRepeat():
                self.button.click()
            return True
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.bracket.update()
