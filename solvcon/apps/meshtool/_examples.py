# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The list of the built-in examples: a row per example with a sketch of
its mesh, what cells it holds, and its dimension, under a header per
category."""

from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFrame,
                               QListWidget, QListWidgetItem, QStyle,
                               QStyledItemDelegate)

from ... import pilot
from ... import mesh

from . import _inspect
from . import _source

__all__ = [
    'ExampleList',
]


_ROLE_NAME = Qt.UserRole
_ROLE_FACTS = Qt.UserRole + 1


def _shades():
    # The list's own palette carries the ground its sheet paints, so it
    # would read back the ground of the theme before a switch.
    return pilot.Shades(QApplication.instance())


class _Facts(object):
    """What a row shows of one example besides its label."""

    def __init__(self, mh):
        self.dim = f"{mh.ndim}D"
        self.cells = _inspect.cell_text(_inspect.cell_counts(mh))
        self.inner, self.outer = _inspect.sketch(mh)


class _RowDelegate(QStyledItemDelegate):
    """Paint a header as a small caps caption and an example as a rounded
    row: the sketch, the label over the cells, and the dimension badge."""

    ROW = 44
    HEAD = 28
    #: The side of the sketch, in device-independent pixels.
    ICON = 30
    PAD = 8
    RADIUS = 6
    # How far the row fills move from the list ground toward the accent
    # (selected) or the ink (hovered).
    SELECTED_MIX = 0.18
    HOVER_MIX = 0.06

    def sizeHint(self, option, index):
        head = index.data(_ROLE_NAME) is None
        return QSize(option.rect.width(), self.HEAD if head else self.ROW)

    def paint(self, painter, option, index):
        shades = _shades()
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if index.data(_ROLE_NAME) is None:
            self._paint_head(painter, option, index, shades)
        else:
            self._paint_row(painter, option, index, shades)
        painter.restore()

    def _paint_head(self, painter, option, index, shades):
        font = QFont(option.font)
        font.setPixelSize(pilot.SMALL_PX)
        font.setWeight(QFont.DemiBold)
        font.setCapitalization(QFont.AllUppercase)
        font.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        painter.setFont(font)
        painter.setPen(shades.blend(shades.on_base, shades.base, 0.45))
        rect = option.rect.adjusted(self.PAD, 0, -self.PAD, -4)
        painter.drawText(rect, Qt.AlignLeft | Qt.AlignBottom,
                         index.data(Qt.DisplayRole))

    def _paint_row(self, painter, option, index, shades):
        rect = QRectF(option.rect).adjusted(2, 1, -2, -1)
        selected = bool(option.state & QStyle.State_Selected)
        if selected or option.state & QStyle.State_MouseOver:
            fill = (shades.blend(shades.base, shades.accent,
                                 self.SELECTED_MIX) if selected else
                    shades.blend(shades.base, shades.on_base,
                                 self.HOVER_MIX))
            painter.setPen(Qt.NoPen)
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, self.RADIUS, self.RADIUS)

        facts = index.data(_ROLE_FACTS)
        icon = QRectF(rect.left() + self.PAD,
                      rect.center().y() - self.ICON / 2,
                      self.ICON, self.ICON)
        self._paint_sketch(painter, icon, facts, shades)

        badge = self._paint_badge(painter, rect, facts.dim, shades,
                                  option.font)
        left = icon.right() + self.PAD + 2
        text = QRectF(left, rect.top(), badge.left() - 6 - left,
                      rect.height())
        title = QFont(option.font)
        painter.setFont(title)
        painter.setPen(shades.on_base)
        upper = QRectF(text.left(), text.top() + 5, text.width(),
                       text.height() / 2 - 3)
        painter.drawText(upper, Qt.AlignLeft | Qt.AlignBottom,
                         painter.fontMetrics().elidedText(
                             index.data(Qt.DisplayRole), Qt.ElideRight,
                             int(upper.width())))
        small = QFont(option.font)
        small.setPixelSize(pilot.SMALL_PX)
        painter.setFont(small)
        painter.setPen(shades.blend(shades.on_base, shades.base, 0.4))
        lower = QRectF(text.left(), text.center().y() + 2, text.width(),
                       text.height() / 2 - 7)
        painter.drawText(lower, Qt.AlignLeft | Qt.AlignTop,
                         painter.fontMetrics().elidedText(
                             facts.cells, Qt.ElideRight,
                             int(lower.width())))

    @staticmethod
    def _paint_sketch(painter, icon, facts, shades):
        def lines(segments):
            return [QLineF(QPointF(icon.left() + x0 * icon.width(),
                                   icon.bottom() - y0 * icon.height()),
                           QPointF(icon.left() + x1 * icon.width(),
                                   icon.bottom() - y1 * icon.height()))
                    for (x0, y0), (x1, y1) in segments]

        ink = shades.blend(shades.on_base, shades.base, 0.15)
        inner = QColor(ink)
        # A dense mesh greys into a patch at this size; thin it out so the
        # outline still reads.
        inner.setAlphaF(min(0.7, 9.0 / max(len(facts.inner), 1) ** 0.5))
        painter.setClipRect(icon.adjusted(-1, -1, 1, 1))
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(inner, 0.7))
        painter.drawLines(lines(facts.inner))
        painter.setPen(QPen(ink, 1.2, Qt.SolidLine, Qt.RoundCap,
                            Qt.RoundJoin))
        painter.drawLines(lines(facts.outer))
        painter.setClipping(False)

    def _paint_badge(self, painter, rect, dim, shades, base_font):
        font = QFont(base_font)
        font.setPixelSize(pilot.SMALL_PX - 1)
        font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance(dim) + 12
        badge = QRectF(rect.right() - self.PAD - width,
                       rect.center().y() - 8, width, 16)
        # A 3D example takes the accent so the two kinds part at a glance.
        tone = shades.accent if '3D' == dim else shades.on_base
        fill = shades.blend(shades.base, tone, pilot.TINT_MIX)
        painter.setPen(Qt.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(badge, 8, 8)
        painter.setPen(pilot.legible(shades, tone, fill))
        painter.drawText(badge, Qt.AlignCenter, dim)
        return badge


class ExampleList(pilot.PaletteStyle, QListWidget):
    """The built-in examples under their category headers.  The list is as
    tall as its rows, so the column scrolls it rather than a scroll bar of
    its own, and the arrow keys walk the examples.

    :ivar picked: Owner-supplied callback fired with an example name when the
        current example changes by a click or a key; None until wired.
    """

    # True during a restyle pass.
    _styling = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.picked = None
        self.setItemDelegate(_RowDelegate(self))
        self.setFrameShape(QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setMouseTracking(True)
        self.viewport().setAttribute(Qt.WA_Hover)
        self.setUniformItemSizes(False)
        self._fill()
        self._apply_style()
        self.currentItemChanged.connect(self._on_current)

    def _fill(self):
        samples = mesh.sample.SampleMesh()
        category = None
        for head, name, label, tip in _source.EXAMPLES:
            if head != category:
                category = head
                item = QListWidgetItem(head, self)
                item.setFlags(Qt.NoItemFlags)
            item = QListWidgetItem(label, self)
            item.setToolTip(tip)
            item.setData(_ROLE_NAME, name)
            item.setData(_ROLE_FACTS, _Facts(samples.make(name)))

    def _apply_style(self):
        # Setting the sheet re-polishes the children, whose palette events
        # come back here; one pass is all a palette change needs.
        if self._styling:
            return
        self._styling = True
        try:
            shades = _shades()
            sheet = f"""
                QListWidget {{
                    background: {shades.base.name()};
                    border: 1px solid {shades.border.name()};
                    border-radius: 8px;
                    padding: 2px 2px 4px 2px;
                    outline: 0;
                }}
                """
            if sheet != self.styleSheet():
                self.setStyleSheet(sheet)
            self._fit()
        finally:
            self._styling = False

    def _fit(self):
        rows = sum(self.sizeHintForRow(it) for it in range(self.count()))
        margins = self.contentsMargins()
        self.setFixedHeight(rows + margins.top() + margins.bottom() + 2)

    def names(self):
        """Return the example names in list order."""
        return [self.item(it).data(_ROLE_NAME) for it in range(self.count())
                if self.item(it).data(_ROLE_NAME) is not None]

    def current_name(self):
        """Return the name of the current example, or None."""
        item = self.currentItem()
        return None if item is None else item.data(_ROLE_NAME)

    def select(self, name):
        """Make the example ``name`` current, without the callback."""
        self.blockSignals(True)
        try:
            for it in range(self.count()):
                if name == self.item(it).data(_ROLE_NAME):
                    self.setCurrentRow(it)
                    break
        finally:
            self.blockSignals(False)

    def _on_current(self, item, _previous):
        name = None if item is None else item.data(_ROLE_NAME)
        if name and self.picked is not None:
            self.picked(name)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
