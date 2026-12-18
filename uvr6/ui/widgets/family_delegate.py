"""FamilyDelegate: paints a model row as "☆ name ........ family", the family dim at the right.

Used by the Separation model picker's popup, the Ensemble model list and the
Download Center, so a model's architecture reads the same everywhere. The
family text comes from the item's FAMILY_ROLE data; rows without it paint
as usual.

The star: every model row has a star at its left edge. A
favorite's star is filled in the accent, always; any other row shows an
empty star when the row is under the mouse or current, so the place to
click is obvious, and nothing else. A click on the star toggles the
favorite and does nothing else (the row is not chosen, the popup stays
open), which the view that owns the delegate arranges by asking
``star_rect`` and ``star_hit``: the picker's popup filters the mouse
before the combo can select, the ensemble list before the row toggles.
The name is set in after the star and never moves when the star appears.
The row stays clean: the name dominant, the architecture secondary, one
star, no badges.

With ``row_toggles`` a checkable row toggles on a click anywhere on it, not
only on its box, and toggles exactly once: the delegate handles the click
itself, so the view never toggles the box while a clicked handler
toggles it back (a click on the box would then look dead). The
space bar still toggles the current row, as in any item view.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QModelIndex, QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem

from uvr6.ui import pixel_snap, theme

FAMILY_ROLE = Qt.UserRole + 1
FAVORITE_ROLE = Qt.UserRole + 2     # True on a row of a favorite model: a filled star leads the name
STARRABLE_ROLE = Qt.UserRole + 3    # True on a row that can be starred (a model, not an action or a separator)
# the English tag of a model that is not installed and that UVR can't download ("Sign in"): its
# name is grayed out and the tag, translated, stands where a model's network stands (ModelCombo)
LOCKED_ROLE = Qt.UserRole + 4


class FamilyDelegate(QStyledItemDelegate):
    """Draws the star and the family name of each model row.

    ``fit`` (the Ensemble list, the Download Center) keeps every row inside the viewport:
    the family tag stays whole, up to a quarter of the row, and the name is elided to
    leave it room (a tag cut to "SCN..." names no network). Without it
    (the model picker's popup) the size hint grows so the popup is as wide as the longest
    name plus its family, and the family tag is drawn whole whatever the row's width: the
    name is the one that is cut.

    ``scroll`` (the Ensemble list, UVR5's look) cuts nothing: a row is as
    wide as its whole text and the list scrolls sideways for a long one. The row starts with its
    network as a tag in front of the name, the very tag the
    Download Center's Network column paints (its word, its grey, its size), so at rest, the list
    scrolled left, every row shows its network and the two places read the same."""

    FAMILY_SHARE = 0.25     # the most of a fitted row the family tag may take
    FAMILY_FLOOR = 36       # the least it gets, in unscaled pixels, when a row is that narrow
    TAG_GAP = 6             # between a scrolling row's network tag and its name, unscaled pixels
    TRAILING_MARGIN = 8     # after the name, before the row's end

    def __init__(self, parent=None, fit: bool = False, row_toggles: bool = False, stars: bool = True,
                 scroll: bool = False):
        super().__init__(parent)
        self.scroll = scroll
        self.fit = fit or scroll
        self.row_toggles = row_toggles
        self.stars = stars
        self.on_star = None        # callable(index): the star of that row was clicked

    # --- the star -------------------------------------------------------------------------------------
    @staticmethod
    def star_size(font: QFontMetrics) -> int:
        return max(10, int(font.height() * 0.85))

    def star_rect(self, rect: QRect, font: QFontMetrics) -> QRect:
        """Where the star of a row sits: a square at the left edge, the row's full height as its
        hit target (so nothing smaller than the row has to be hit)."""
        size = self.star_size(font)
        return QRect(rect.left(), rect.top(), size + self._star_pad(), rect.height())

    def _star_pad(self) -> int:
        """The room around the star: tight in a fitted list (the Ensemble's:
        the star, the box and the name read as one unit, and the name keeps the width), roomier in
        the model picker's popup."""
        return theme.pixel(6) if self.fit else theme.pixel(12)

    def star_hit(self, index: QModelIndex, rect: QRect, pos: QPoint, font: QFontMetrics) -> bool:
        """True when ``pos`` (in the viewport) is on the star of a starrable row."""
        if not self.stars or not self.can_star(index):
            return False
        return self.star_rect(rect, font).contains(pos)

    @staticmethod
    def can_star(index: QModelIndex) -> bool:
        if not index.isValid():
            return False
        starrable = index.data(STARRABLE_ROLE)
        if starrable is None:
            return index.data(FAMILY_ROLE) is not None     # a row with a family is a model
        return bool(starrable)

    def editorEvent(self, event, model, option: QStyleOptionViewItem, index: QModelIndex) -> bool:  # noqa: N802
        """A left click anywhere on a checkable row flips its box, once. A click on the star
        flips the favorite instead (the view that owns the delegate may have handled it first)."""
        if event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick) \
                and event.button() == Qt.LeftButton and self.stars and self.can_star(index) \
                and self.star_rect(option.rect, QFontMetrics(option.font)).contains(event.position().toPoint()):
            if event.type() == QEvent.MouseButtonRelease and self.on_star is not None:
                self.on_star(index)
            return True
        if not self.row_toggles or event.type() not in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                                                        QEvent.MouseButtonDblClick):
            return super().editorEvent(event, model, option, index)
        flags = model.flags(index)
        if not (flags & Qt.ItemIsUserCheckable) or not (flags & Qt.ItemIsEnabled) or not (option.state & QStyle.State_Enabled):
            return False
        if event.button() != Qt.LeftButton or not option.rect.contains(event.position().toPoint()):
            return False
        if event.type() != QEvent.MouseButtonRelease:
            return True    # the press and the double click are taken too, so nothing else toggles
        state = index.data(Qt.CheckStateRole)
        if state is None:
            return False
        new_state = Qt.Unchecked if Qt.CheckState(state) == Qt.Checked else Qt.Checked
        # the plain number, as setCheckState keeps it: PySide6 6.9 (the Intel Mac build, the last one
        # for macOS 12) keeps an enum handed to a QListWidget's model as a Python object Qt cannot read,
        # so the row painted as chosen while item.checkState() stayed Unchecked
        return model.setData(index, new_state.value, Qt.CheckStateRole)

    @staticmethod
    def is_separator(index: QModelIndex) -> bool:
        return index.data(Qt.AccessibleDescriptionRole) == "separator"

    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex) -> None:  # noqa: N802
        """A row with its network tag shows the name without a Demucs version tag (families.shown_name),
        in its paint and in its size alike. The item's own text stays the full name."""
        super().initStyleOption(option, index)
        if index.data(FAMILY_ROLE) and option.text:
            from uvr6.models.families import shown_name

            option.text = shown_name(option.text)

    # --- painting ------------------------------------------------------------------------------------
    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        if self.is_separator(index):
            # a hairline across the row, not an empty row (the model picker's rows are all one height)
            t = theme.current()
            y = option.rect.center().y()
            # whole device rows of its one colour, the same count for every line of the list at any
            # display scale (pixel_snap.hline): painted on logical pixels a line would be one device
            # row here and two there at 125 %
            pixel_snap.hline(painter, option.rect.left() + theme.pixel(6), option.rect.right() - theme.pixel(6) + 1, y,
                             QColor(t.border))
            return
        family = index.data(FAMILY_ROLE)
        favorite = bool(index.data(FAVORITE_ROLE))
        starrable = self.stars and self.can_star(index)
        if not family and not favorite and not starrable:
            if self.row_toggles:
                self._tint_ticked(painter, option, index)
            super().paint(painter, option, index)
            self._paint_focus(painter, option)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = opt.widget.style() if opt.widget else None
        t = theme.current()
        font = QFontMetrics(opt.font)
        if self.scroll:
            self._paint_scrolling(painter, opt, index, font, starrable, favorite)
            return
        if self.fit and opt.widget is not None and hasattr(opt.widget, "viewport"):
            visible_right = opt.widget.viewport().width() - 1
            opt.rect.setRight(min(opt.rect.right(), visible_right))
            family = self.fitted_family(font, opt.rect.width(), family)
        family = family or ""
        # in the model picker's list the family tag is never shortened, so the architecture always shows:
        # the name is cut in its middle when the row is too narrow for both, the tag stays whole
        family_width = font.horizontalAdvance(family) + (theme.pixel(16) if self.fit else theme.pixel(14)) if family else 0
        # the whole row's panel first (the selection runs under the star and the family too)
        if style is not None:
            style.drawPrimitive(QStyle.PE_PanelItemViewItem, opt, painter, opt.widget)
        if self.row_toggles:
            self._tint_ticked(painter, option, index)
        locked = bool(index.data(LOCKED_ROLE))
        if locked:
            painter.save()
            painter.setOpacity(0.55)        # grayed out, as the Download Center fades a row it can't tick
        text_rect = QRect(opt.rect)
        if starrable:
            from uvr6.ui import icons

            size = self.star_size(font)
            star_rect = self.star_rect(opt.rect, font)
            hot = bool(opt.state & (QStyle.State_Selected | QStyle.State_MouseOver))
            x = star_rect.left() + (theme.pixel(3) if self.fit else theme.pixel(6))
            y = opt.rect.top() + (opt.rect.height() - size) // 2
            if favorite:
                painter.drawPixmap(x, y, icons.pixmap("star.svg", size, color=t.accent))
            elif hot:
                painter.drawPixmap(x, y, icons.pixmap("star_outline.svg", size, color=t.text_dim))
            text_rect.setLeft(star_rect.right() + 1)
        if family:
            text_rect.setRight(opt.rect.right() - family_width)
        narrowed = QStyleOptionViewItem(opt)
        narrowed.rect = text_rect
        # the row's band is painted once, above, for the whole row: the name's own cell paints no band of
        # its own. With a see-through selection a second band over the name would make the row
        # three pieces, star and tag one shade and the name a deeper one
        narrowed.state &= ~(QStyle.State_Selected | QStyle.State_MouseOver)
        super().paint(painter, narrowed, index)
        if locked:
            painter.restore()               # the tag says why the row is gray: it is drawn whole, in the dim text
        if family:
            painter.save()
            painter.setPen(QColor(t.text_faint if not (opt.state & QStyle.State_Selected) and not locked else t.text_dim))
            # the tag ends a clear margin before the row's edge (the scrollbar, the frame)
            margin = theme.pixel(10) if self.fit else theme.pixel(6)
            painter.drawText(QRect(text_rect.right(), opt.rect.top(), family_width - margin, opt.rect.height()),
                             Qt.AlignRight | Qt.AlignVCenter, family)
            painter.restore()
        self._paint_focus(painter, opt)

    # --- a scrolling row (UVR5's model list, the network tag in front) ---------------------------------
    @staticmethod
    def tag_width(text: str, font: QFontMetrics) -> int:
        """The width of a network tag that shows all of its word: the Download Center's
        (ModelTableDelegate.tag_full_width), its padding on both sides and two pixels for Windows'
        fractional advance."""
        return font.horizontalAdvance(text) + 2 * FamilyDelegate.tag_side_padding() + 2

    @staticmethod
    def tag_side_padding() -> int:
        """The room left and right of the word inside this list's tag: tighter than the Download
        Center's, the word still whole."""
        return theme.pixel(4)

    def tag_rect(self, left: int, row: QRect, text: str, font: QFontMetrics, box: "QRect | None" = None) -> QRect:
        """Where a row's network tag sits: from ``left``, as wide as its word, as tall as the row's
        check box and on the box's middle. Without a box, the Download Center's height, centred in the row."""
        if box is not None and box.height() > 0:
            return QRect(left, box.top(), self.tag_width(text, font), box.height())
        height = min(row.height() - 2, font.height() + theme.pixel(4))
        return QRect(left, row.top() + (row.height() - height) // 2, self.tag_width(text, font), height)

    @staticmethod
    def baseline_for(center_y: float, font: QFontMetrics) -> float:
        """The baseline that puts a line's capitals on ``center_y``: the letters' ink, not the line
        box, sits on the middle of the box beside them."""
        return center_y + font.capHeight() / 2.0

    def _paint_tag(self, painter: QPainter, rect: QRect, text: str, font: QFontMetrics, enabled: bool,
                   center_y: "float | None" = None) -> None:
        """The network tag, painted as the Download Center paints its Network cells: the grey tag's
        surface and word (model_table.tag_colors), rounded, its edges on whole device pixels."""
        from uvr6.ui.widgets.model_table import TAG_NETWORK, ModelTableDelegate, tag_colors

        surface, color = tag_colors(TAG_NETWORK)
        painter.save()
        if not enabled:
            painter.setOpacity(0.55)        # the list waits for a stem pair, as the Download Center fades
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(surface))
        radius = theme.pixel(4)
        painter.drawRoundedRect(pixel_snap.snap_rect(painter, rect), radius, radius)
        painter.setPen(QColor(color))
        pad = self.tag_side_padding()
        if center_y is None:
            painter.drawText(rect.adjusted(pad, 0, -pad, 0), int(Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine), text)
        else:
            painter.drawText(QPointF(rect.left() + pad, self.baseline_for(center_y, font)), text)
        painter.restore()

    def _paint_scrolling(self, painter: QPainter, opt: QStyleOptionViewItem, index: QModelIndex,
                         font: QFontMetrics, starrable: bool, favorite: bool) -> None:
        """The row as wide as its text (the view scrolls): the star, the box, the network tag, the
        name whole. Nothing is cut."""
        style = opt.widget.style() if opt.widget else None
        t = theme.current()
        # the row's hover and tick tints run to the view's right edge even when the list is scrolled
        # sideways past a short row's end
        panel = QStyleOptionViewItem(opt)
        view = opt.widget
        if view is not None and hasattr(view, "horizontalScrollBar") and hasattr(view, "viewport"):
            panel.rect = QRect(opt.rect)
            panel.rect.setRight(max(opt.rect.right(), view.horizontalScrollBar().value() + view.viewport().width() - 1))
        if style is not None:
            style.drawPrimitive(QStyle.PE_PanelItemViewItem, panel, painter, opt.widget)
        if self.row_toggles:
            self._tint_ticked(painter, panel, index)
        text_rect = QRect(opt.rect)
        if starrable:
            from uvr6.ui import icons

            size = self.star_size(font)
            star_rect = self.star_rect(opt.rect, font)
            hot = bool(opt.state & (QStyle.State_Selected | QStyle.State_MouseOver))
            x = star_rect.left() + theme.pixel(3)
            y = opt.rect.top() + (opt.rect.height() - size) // 2
            # the star is always there to click, to choose a favorite: faint at rest, brighter under the pointer
            outline = t.text_dim if hot else t.text_faint
            star = ("star.svg", t.accent) if favorite else ("star_outline.svg", outline)
            star_at = (x, y)
            text_rect.setLeft(star_rect.right() + 1)
        if style is None:
            return
        # the box: the style draws the row's check indicator (and nothing of the text)
        boxed = QStyleOptionViewItem(opt)
        boxed.rect = text_rect
        boxed.textElideMode = Qt.ElideNone
        name = boxed.text
        text_area = style.subElementRect(QStyle.SE_ItemViewItemText, boxed, opt.widget)
        if boxed.features & QStyleOptionViewItem.HasCheckIndicator:
            box = style.subElementRect(QStyle.SE_ItemViewItemCheckIndicator, boxed, opt.widget)
            check = QStyleOptionViewItem(boxed)
            check.rect = box
            check.state = check.state & ~QStyle.State_HasFocus
            check.state |= {Qt.Checked: QStyle.State_On, Qt.PartiallyChecked: QStyle.State_NoChange}.get(
                Qt.CheckState(boxed.checkState), QStyle.State_Off)
            style.drawPrimitive(QStyle.PE_IndicatorItemViewItemCheck, check, painter, opt.widget)
        else:
            box = None
        # one middle for the whole row: the check box's (the row's own without one), and the star, the
        # tag and the name on it
        center_y = box.top() + box.height() / 2.0 if box is not None else opt.rect.top() + opt.rect.height() / 2.0
        if starrable:
            size = self.star_size(font)
            painter.drawPixmap(QPointF(star_at[0], center_y - size / 2.0), icons.pixmap(star[0], size, color=star[1]))
        # the style sets text in from its text area by its own margin: the tag starts where a
        # name without a tag would, so the gap between the box and the row's first word is the same
        x = text_area.left() + style.pixelMetric(QStyle.PM_FocusFrameHMargin, None, opt.widget) + 1
        enabled = bool(opt.state & QStyle.State_Enabled)
        family = str(index.data(FAMILY_ROLE) or "")
        if family:
            tag = self.tag_rect(x, opt.rect, family, font, box)
            self._paint_tag(painter, tag, family, font, enabled, center_y)
            x = tag.right() + 1 + theme.pixel(self.TAG_GAP)
        # at rest a long name ends in "..." at the list's right edge; scrolled sideways every name
        # shows whole (ModelListWidget's sideways bar)
        view = opt.widget
        if view is not None and hasattr(view, "names_whole") and not view.names_whole():
            room = view.viewport().width() - x - theme.pixel(4)
            if font.horizontalAdvance(name) > room:
                name = font.elidedText(name, Qt.ElideRight, max(0, room))
        painter.save()
        painter.setPen(QColor(t.text if enabled else t.text_faint))
        painter.setFont(opt.font)
        painter.drawText(QPointF(x, self.baseline_for(center_y, font)), name)
        painter.restore()
        self._paint_focus(painter, opt)

    @classmethod
    def fitted_family(cls, font: QFontMetrics, row_width: int, family: str | None) -> str:
        """The family tag a fitted row of ``row_width`` pixels shows: whole whenever it takes no more
        than FAMILY_SHARE of the row (the name elides first, the list's own elision does that),
        elided to that share otherwise, never below FAMILY_FLOOR."""
        family = family or ""
        if not family:
            return ""
        limit = max(theme.pixel(cls.FAMILY_FLOOR), int(row_width * cls.FAMILY_SHARE))
        if font.horizontalAdvance(family) <= limit:
            return family
        return font.elidedText(family, Qt.ElideRight, limit)

    @staticmethod
    def _paint_focus(painter: QPainter, option: QStyleOptionViewItem) -> None:
        """The current row of a list the keyboard is in: a frame in the bright accent (the stylesheet
        turns the style's own dotted rectangle off), so the row the arrows are on is never invisible
        in a list without a selection (the ensemble's tick list)."""
        if not (option.state & QStyle.State_HasFocus):
            return
        widget = option.widget
        if widget is not None and widget.window().windowFlags() & Qt.Popup:
            return      # a picker's popup already highlights the row Enter would choose
        t = theme.current()
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        # just inside the row on whole device pixels, one weight on all four sides (pixel_snap)
        rect, width = pixel_snap.stroke_rect(painter, option.rect)
        painter.setPen(QPen(QColor(t.accent_bright), width))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(rect, 3, 3)
        painter.restore()

    @staticmethod
    def _tint_ticked(painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        """A ticked row reads as chosen along its whole width, not only at its box."""
        state = index.data(Qt.CheckStateRole)
        if state is None or Qt.CheckState(state) != Qt.Checked:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(theme.current().accent_faint))
        # the same whole count of device pixels inside the row on every side (pixel_snap)
        painter.drawRoundedRect(pixel_snap.inset_rect(painter, option.rect, 1), 3, 3)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802
        size = super().sizeHint(option, index)
        family = index.data(FAMILY_ROLE)
        font = QFontMetrics(option.font)
        if self.scroll:
            # the whole row: the style's box and the name (super, with the item padding), the star
            # before them, the network tag in front of the name and a margin after it, so the list's
            # sideways range reaches the end of the longest row
            width = size.width() + theme.pixel(self.TRAILING_MARGIN)
            if self.stars and self.can_star(index):
                width += self.star_size(font) + self._star_pad()
            if family:
                width += self.tag_width(str(family), font) + theme.pixel(self.TAG_GAP)
            size.setWidth(width)
            return size
        if self.fit:
            size.setWidth(1)   # the view decides the width, rows never widen it
            return size
        if family:
            size.setWidth(size.width() + font.horizontalAdvance(family) + theme.pixel(20))
        if self.stars and self.can_star(index):
            size.setWidth(size.width() + self.star_size(font) + theme.pixel(12))
        return size


__all__ = ["FamilyDelegate", "FAMILY_ROLE", "FAVORITE_ROLE", "STARRABLE_ROLE", "LOCKED_ROLE"]
