# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The figure of the shock-tube window: the profile panels under their
caption and legend, over the x-t diagram."""

import math

import numpy as np

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QImage, QPainter,
                           QPalette, QPen, QPolygonF)
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QSizePolicy, QSplitter,
                               QVBoxLayout, QWidget)

from ... import pilot

from . import _plotmath
from . import _style
from . import _viewmodel

__all__ = [
    'Legend',
    'ProfilePlot',
    'ShockTubeFigure',
    'XtDiagram',
]


def _title_font(widget):
    """Return the font of the title in the head of a plot."""
    bold = QFont(widget.font())
    bold.setPixelSize(12)
    bold.setWeight(QFont.DemiBold)
    return bold


class Legend(QWidget):
    """The key of the curves in the panels: each name after a swatch drawn
    as the panels draw its curve, a line for the analytic solution and a
    marker for the numerical one, in the same colors of the palette.

    :ivar entries: ``(kind, label)`` of each curve, ``kind`` ``'line'`` or
        ``'marker'``.
    """

    SWATCH = 18
    GAP = 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries = []
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_entries(self, entries):
        """Name ``entries``, ``(kind, label)``, in order."""
        self.entries = list(entries)
        self.updateGeometry()
        self.update()

    def sizeHint(self):
        metrics = self.fontMetrics()
        width = sum(self.SWATCH + 5 + metrics.horizontalAdvance(label)
                    for _, label in self.entries)
        width += self.GAP * max(0, len(self.entries) - 1)
        return QSize(width, metrics.height() + 2)

    def paintEvent(self, event):
        shades = pilot.AppInk(self)
        ink, mark = shades.ink, shades.series('computed')
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        metrics = self.fontMetrics()
        middle = self.height() / 2
        left = 0.0
        for kind, label in self.entries:
            if 'line' == kind:
                painter.setPen(QPen(ink, 1.25))
                painter.drawLine(QPointF(left + 1, middle),
                                 QPointF(left + self.SWATCH - 1, middle))
            else:
                half = ProfilePlot.MARKER / 2
                painter.setPen(QPen(mark, 1.3))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(QPointF(left + self.SWATCH / 2, middle),
                                    half, half)
            left += self.SWATCH + 5
            width = metrics.horizontalAdvance(label)
            painter.setPen(ink)
            painter.drawText(QRectF(left, 0, width + 1, self.height()),
                             Qt.AlignLeft | Qt.AlignVCenter, label)
            left += width + self.GAP
        painter.end()


class ProfilePlot(QWidget):
    """The profile panels, one per shown quantity: the analytic solution as
    a line, the numerical one as markers, and the wave fronts of the
    analytic solution as dotted guides.

    A band between the titles and the frames of the top row names the
    guides once: each front over its guide, and above them the region
    between two fronts where it has room.

    The wheel zooms the x range about the cursor and a double-click shows
    the whole tube again.  Over a frame, the cursor draws a vertical line
    through every panel and reads out the point of the march nearest
    it.

    Two options change the axes.  On a log y axis a panel whose values are
    all positive spans whole decades; the others stay linear.  A residual
    strip under each frame draws the numerical solution minus the exact
    one averaged over the same cells, on an axis symmetric about zero.

    :ivar quantities: The names of the shown quantities.
    :ivar fronts: ``(label, x)`` of the wave fronts, left first.
    :ivar x0: Where the diaphragm stood at t = 0, or None.
    :ivar show_fronts: Whether to draw the guides.
    :ivar options: Whether each of ``'log'`` and ``'residual'`` is on.
    :ivar reference: The exact cell means at the numerical points by
        quantity, which the residual is taken against, or None.
    :ivar view: The x range zoomed into, or None for the whole tube.
    :ivar cursor: ``(name, x)`` of the panel and the position under the
        cursor, or None.
    :ivar view_changed: Owner-supplied callback fired with :attr:`view`.
    """

    TITLE = 18
    GAP = 10
    LEFT = 52
    BOTTOM = 20
    MARKER = 5.0
    #: The height of a row of the band.
    BAND_ROW = 13
    #: The share of a panel the residual strip under its frame takes, and
    #: the least height it keeps.
    STRIP = 0.26
    STRIP_MIN = 18
    #: The least height of a strip that also names its scale.
    STRIP_NAMED = 24
    #: The narrowest view, as a share of the tube.
    MIN_VIEW = 0.005
    #: The view a wheel notch keeps.
    WHEEL_ZOOM = 0.8

    def __init__(self, parent=None):
        super().__init__(parent)
        self.quantities = list(_viewmodel.Display().quantities)
        self.xlim = (0.0, 1.0)
        self.exact = None
        self.points = None
        self.fronts = []
        self.x0 = None
        self.show_fronts = True
        self.options = {'log': False, 'residual': False}
        self.reference = None
        self.view = None
        self.cursor = None
        self.view_changed = None
        self._tickers = {}
        self.setMouseTracking(True)
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_frame(self, frame, display):
        """Draw a frame as a display asks, or blank the panels.

        :param frame: The :class:`~._viewmodel.ProfileFrame` to draw, or
            None to blank the panels.
        :param display: The :class:`~._viewmodel.Display` whose options
            change the axes and the guides.
        """
        if frame is None:
            self.set_data(self.xlim, None)
            self.set_reference(None)
            self.set_fronts([], None)
            return
        self.quantities = list(frame.quantities)
        self.show_fronts = display.fronts
        self.options = {'log': display.log, 'residual': display.residual}
        self.reference = dict(frame.reference)
        self.fronts = list(frame.fronts)
        self.x0 = frame.x0
        self.set_data(frame.xlim, frame.exact, frame.points)

    def set_data(self, xlim, exact, points=None):
        """Draw the curves over ``xlim``; another tube shows whole again.

        :param xlim: ``(xmin, xmax)``, the ends of the tube.
        :param exact: ``(x, values)`` of the analytic solution, ``values``
            mapping a quantity name to an array over ``x``.
        :param points: ``(x, values)`` of the numerical solution, or None.
        """
        if tuple(xlim) != self.xlim:
            self.set_view(None)
        self.xlim = tuple(xlim)
        self.exact = exact
        self.points = points
        self.update()

    def set_fronts(self, fronts, x0):
        """Guide the wave ``fronts``, ``(label, x)`` left first, and the
        diaphragm at ``x0``."""
        self.fronts = list(fronts)
        self.x0 = x0
        self.update()

    def set_show_fronts(self, shown):
        """Draw or hide the guides."""
        self.show_fronts = shown
        self.update()

    def set_option(self, name, on):
        """Switch the option ``name``, ``'log'`` or ``'residual'``."""
        self.options[name] = bool(on)
        self.update()

    def xrange(self):
        """Return the x range shown: the view, or the whole tube."""
        return self.view if self.view is not None else self.xlim

    def set_view(self, view):
        """Show the x range ``view``, or the whole tube with None."""
        if view != self.view:
            self.view = view
            self.update()
            if self.view_changed is not None:
                self.view_changed(view)

    def zoom(self, factor, x):
        """Scale the x range shown by ``factor`` about ``x``, inside the
        tube; a range as wide as the tube shows it whole."""
        lo, hi = self.xlim
        left, right = self.xrange()
        width = max((right - left) * factor, self.MIN_VIEW * (hi - lo))
        if width >= hi - lo:
            self.set_view(None)
            return
        left = min(max(x - (x - left) * factor, lo), hi - width)
        self.set_view((left, left + width))

    def readout(self, name, x):
        """Return the lines of the read-out at the numerical point nearest
        ``x``: its position, the numerical value, the exact value, and the
        residual with a :attr:`reference`; none without a run.

        :param name: The quantity of the panel under the cursor.
        :param x: The position under the cursor.
        """
        if self.points is None:
            return []
        xs, values = self.points
        it = int(np.argmin(np.abs(xs - x)))
        lines = [f"x = {xs[it]:.4g}", f"computed {values[name][it]:.5g}"]
        if self.exact is not None:
            exact = np.interp(xs[it], self.exact[0], self.exact[1][name])
            lines.append(f"exact {exact:.5g}")
        residual = self.residual(name)
        if residual is not None:
            lines.append(f"computed - exact cell mean {residual[it]:+.2e}")
        return lines

    def _hit(self, pos):
        """Return ``(name, x)`` of the frame or strip under ``pos``, or
        None."""
        lo, hi = self.xrange()
        for name, frame, strip, _ in self._layout():
            area = frame if strip is None else frame.united(strip)
            if area.contains(pos):
                return name, lo + (pos.x() - frame.left()) \
                    / frame.width() * (hi - lo)
        return None

    def wheelEvent(self, event):
        hit = self._hit(event.position())
        if hit is None:
            event.ignore()
            return
        notches = event.angleDelta().y() / 120
        self.zoom(self.WHEEL_ZOOM ** notches, hit[1])
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.set_view(None)

    def mouseMoveEvent(self, event):
        self.cursor = self._hit(event.position())
        self.update()

    def leaveEvent(self, event):
        self.cursor = None
        self.update()
        super().leaveEvent(event)

    def set_reference(self, reference):
        """Take the residual against ``reference``, the exact cell means at
        the numerical points by quantity, or against nothing with None."""
        self.reference = reference
        self.update()

    def guides(self):
        """Return ``(x, label, dashed)`` of each guide drawn: the fronts
        dotted, then the diaphragm dashed.  At t = 0 every front stands on
        the diaphragm, which alone is guided."""
        if not self.show_fronts or self.x0 is None:
            return []
        out = [(x, label, False) for label, x in self.fronts
               if x != self.x0]
        return out + [(self.x0, "x0", True)]

    def panels(self):
        """Return ``(name, rect, bottom)`` of the plot frame of each panel,
        ``bottom`` whether it is the lowest of its column."""
        return [(name, rect, bottom)
                for name, rect, _, bottom in self._layout()]

    def strips(self):
        """Return ``(name, rect)`` of the residual strip under each frame,
        or nothing while the residual is off."""
        return [(name, strip) for name, _, strip, _ in self._layout()
                if strip is not None]

    def _layout(self):
        """Return ``(name, frame, strip, bottom)`` of each panel, ``strip``
        None while the residual is off."""
        count = max(1, len(self.quantities))
        columns = 1 if count <= 3 else 2
        rows = math.ceil(count / columns)
        band = self.BAND_ROW * self.band_rows()
        width = (self.width() - (columns - 1) * self.GAP) / columns
        height = (self.height() - self.BOTTOM - band) / rows
        total = height - self.TITLE - self.GAP
        # The strip keeps a readable least height, but never more than the
        # frame above it.
        strip = (min(max(self.STRIP_MIN, self.STRIP * total), total / 2 - 2)
                 if self.options['residual'] else 0.0)
        out = []
        for it, name in enumerate(self.quantities):
            row, column = divmod(it, columns)
            left = column * (width + self.GAP) + self.LEFT
            top = row * height + self.TITLE + band
            frame = QRectF(left, top, width - self.LEFT - 2,
                           total - (strip + 4 if strip else 0))
            below = (QRectF(left, frame.bottom() + 4, frame.width(), strip)
                     if strip else None)
            out.append((name, frame, below, it + columns >= count))
        return out

    def log_axis(self, name):
        """Return whether the panel of ``name`` draws on a log axis: with
        the option on, when every value it draws is positive."""
        if not self.options['log']:
            return False
        values = self._values(name)
        return bool(values.size) and bool(np.all(values > 0))

    def decades(self, name):
        """Return the whole decades ``(lo, hi)`` the log axis of ``name``
        spans, at least one apart."""
        values = self._values(name)
        lo = math.floor(math.log10(float(values.min())))
        hi = math.ceil(math.log10(float(values.max())))
        return lo, max(hi, lo + 1)

    def residual(self, name):
        """Return the numerical ``name`` minus its exact cell means at each
        numerical point, or None without both."""
        if self.points is None or self.reference is None:
            return None
        return self.points[1][name] - self.reference[name]

    def _values(self, name):
        """Return the finite values of ``name`` the panel draws."""
        parts = [data[1][name] for data in (self.exact, self.points)
                 if data is not None]
        values = (np.concatenate(parts) if parts
                  else np.empty(0, dtype='float64'))
        return values[np.isfinite(values)]

    def band_rows(self):
        """Return how many rows the band has: one for the fronts, and one
        more for the regions once the waves have left the diaphragm; 0
        without guides."""
        guides = self.guides()
        if not guides:
            return 0
        return 2 if len(guides) > 1 else 1

    def band_labels(self, rect):
        """Return ``(text, left, row)`` of the names over ``rect``, a frame
        of the top row, row 0 the nearer one.

        Each front is named over its guide, in the upper row when a name
        before it fills the lower one, and each region between the fronts
        in the upper row where it has room.  A name that would cross the
        frame, or overlap one placed before it, is left out.
        """
        lo, hi = self.xrange()
        metrics = QFontMetrics(self._small_font())

        def pixel(x):
            return rect.left() + (x - lo) / (hi - lo) * rect.width()

        rows = tuple(range(self.band_rows()))
        texts, boxes = [], []
        for pos, label, _ in self.guides():
            texts.append(label)
            boxes.append((pixel(pos), metrics.horizontalAdvance(label) + 6,
                          rows))
        if self.band_rows() > 1:
            for name, left, right in _plotmath.region_spans(self.fronts, lo,
                                                            hi):
                width = metrics.horizontalAdvance(name) + 6
                if pixel(right) - pixel(left) >= width:
                    texts.append(name)
                    boxes.append((pixel(0.5 * (left + right)), width, (1,)))
        placed = _plotmath.place(boxes, rect.left() - 2, rect.right() + 2)
        return [(texts[index], left, row) for index, row, left in placed]

    def _small_font(self):
        return pilot.number_font(self.font(), 10)

    def yrange(self, name):
        """Return the ``(lo, hi)`` the panel of ``name`` spans."""
        values = self._values(name)
        if 0 == values.size:
            return 0.0, 1.0
        lo, hi = float(values.min()), float(values.max())
        pad = 0.07 * (hi - lo) if hi > lo else max(0.1, 0.05 * abs(hi))
        return lo - pad, hi + pad

    def paintEvent(self, event):
        shades = pilot.AppInk(self)
        ground, ink = shades.base, shades.ink
        mark = shades.series('computed')
        grid, frame, muted = shades.grid, shades.frame, shades.muted
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), ground)
        small = self._small_font()
        band = self.BAND_ROW * self.band_rows()
        bold = _title_font(self)
        lo, hi = self.xrange()
        layout = self._layout()
        for name, rect, strip, bottom in layout:
            log = self.log_axis(name)
            ylo, yhi = self.decades(name) if log else self.yrange(name)
            yaxis = _plotmath.Axis(ylo, yhi, rect.bottom(), rect.top(), log)
            top = rect.top() <= layout[0][1].top()

            def at(x, y, rect=rect, yaxis=yaxis):
                return (rect.left() + (x - lo) / (hi - lo) * rect.width(),
                        yaxis(y))

            painter.setFont(bold)
            painter.setPen(ink)
            title = rect.top() - self.TITLE - (band if top else 0)
            painter.drawText(QRectF(rect.left(), title, rect.width(),
                                    self.TITLE - 3),
                             Qt.AlignLeft | Qt.AlignBottom,
                             _viewmodel.QUANTITY_LABELS[name])
            painter.setFont(small)
            if top:
                painter.setPen(muted)
                for text, left, row in self.band_labels(rect):
                    y = rect.top() - (row + 1) * self.BAND_ROW
                    painter.drawText(QRectF(left, y, rect.width(),
                                            self.BAND_ROW),
                                     Qt.AlignLeft | Qt.AlignVCenter,
                                     f" {text}")
            yticks = ([(10.0 ** k, f"1e{k}") for k in range(ylo, yhi + 1)]
                      if log else self._ticks(ylo, yhi, rect.height(), 28))
            for value, text in yticks:
                y = at(lo, value)[1]
                painter.setPen(QPen(grid, 1))
                painter.drawLine(QPointF(rect.left(), y),
                                 QPointF(rect.right(), y))
                painter.setPen(muted)
                painter.drawText(QRectF(0, y - 7, rect.left() - 5, 14),
                                 Qt.AlignRight | Qt.AlignVCenter, text)
            for value, text in self._ticks(lo, hi, rect.width(), 60):
                x = at(value, ylo)[0]
                painter.setPen(QPen(grid, 1))
                painter.drawLine(QPointF(x, rect.top()),
                                 QPointF(x, rect.bottom()))
                if bottom:
                    # Labels at the ends stay inside the widget, under the
                    # strip of a panel that has one.
                    left = min(max(x - 30, 0), self.width() - 60)
                    under = (strip or rect).bottom()
                    painter.setPen(muted)
                    painter.drawText(QRectF(left, under + 2, 60, 14),
                                     Qt.AlignHCenter | Qt.AlignTop, text)
            painter.save()
            painter.setClipRect(rect.adjusted(-4, -4, 4, 4))
            for pos, _, dashed in self.guides():
                x = at(pos, ylo)[0]
                painter.setPen(QPen(shades.guide, 1, Qt.DashLine if dashed
                                    else Qt.DotLine))
                painter.drawLine(QPointF(x, rect.top()),
                                 QPointF(x, rect.bottom()))
            if self.exact is not None:
                xs, values = self.exact
                painter.setPen(QPen(ink, 1.25))
                painter.drawPolyline(QPolygonF([
                    QPointF(*at(x, y)) for x, y in zip(xs, values[name])
                    if math.isfinite(y)]))
            if self.points is not None:
                xs, values = self.points
                painter.setPen(QPen(mark, 1.3))
                painter.setBrush(Qt.NoBrush)
                half = self.MARKER / 2
                for x, y in zip(xs, values[name]):
                    px, py = at(x, y)
                    if math.isfinite(py):
                        painter.drawEllipse(QPointF(px, py), half, half)
            painter.restore()
            painter.setPen(QPen(frame, 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rect)
            if strip is not None:
                self._draw_strip(painter, name, strip, (grid, frame, muted,
                                                        mark))
            if self.cursor is not None:
                self._draw_cursor(painter, name, rect, strip, (ground, ink,
                                                               frame))
        painter.end()

    def _draw_cursor(self, painter, name, rect, strip, colors):
        """Draw the line of the cursor through the frame and the strip of
        ``name``, and the read-out in the frame under the cursor."""
        ground, ink, frame = colors
        lo, hi = self.xrange()
        hovered, pos = self.cursor
        x = rect.left() + (pos - lo) / (hi - lo) * rect.width()
        bottom = (strip or rect).bottom()
        painter.setPen(QPen(frame, 1))
        painter.drawLine(QPointF(x, rect.top()), QPointF(x, bottom))
        if name != hovered:
            return
        lines = self.readout(name, pos)
        if not lines:
            return
        painter.setFont(self._small_font())
        metrics = painter.fontMetrics()
        width = max(metrics.horizontalAdvance(line) for line in lines) + 10
        height = len(lines) * metrics.height() + 6
        # The box stays clear of the cursor, on the side with more room.
        left = (x + 8 if x + 8 + width <= rect.right()
                else x - 8 - width)
        box = QRectF(left, rect.top() + 4, width, height)
        painter.setPen(QPen(frame, 1))
        painter.setBrush(ground)
        painter.drawRect(box)
        painter.setPen(ink)
        for it, line in enumerate(lines):
            painter.drawText(QRectF(box.left() + 5,
                                    box.top() + 3 + it * metrics.height(),
                                    width, metrics.height()),
                             Qt.AlignLeft | Qt.AlignVCenter, line)
        painter.setBrush(Qt.NoBrush)

    def _draw_strip(self, painter, name, strip, colors):
        """Draw the residual of ``name`` in ``strip``: a marker per point
        on an axis symmetric about the zero line, the largest magnitude
        named at its top."""
        grid, frame, muted, mark = colors
        lo, hi = self.xrange()
        zero = strip.center().y()
        painter.setPen(QPen(grid, 1))
        painter.drawLine(QPointF(strip.left(), zero),
                         QPointF(strip.right(), zero))
        residual = self.residual(name)
        finite = (residual[np.isfinite(residual)] if residual is not None
                  else np.empty(0, dtype='float64'))
        span = float(np.abs(finite).max()) if finite.size else 0.0
        painter.setPen(muted)
        painter.drawText(QRectF(0, zero - 7, strip.left() - 5, 14),
                         Qt.AlignRight | Qt.AlignVCenter, "0")
        if strip.height() >= self.STRIP_NAMED:
            painter.drawText(QRectF(strip.left() + 3, strip.top(), 120, 12),
                             Qt.AlignLeft | Qt.AlignTop,
                             f"residual \u00b1{span:.2g}" if span
                             else "residual")
        if span:
            painter.save()
            painter.setClipRect(strip)
            painter.setPen(QPen(mark, 1.1))
            painter.setBrush(Qt.NoBrush)
            scale = 0.45 * strip.height() / span
            for x, value in zip(self.points[0], residual):
                if math.isfinite(value):
                    painter.drawEllipse(QPointF(
                        strip.left() + (x - lo) / (hi - lo) * strip.width(),
                        zero - value * scale), 1.6, 1.6)
            painter.restore()
        painter.setPen(QPen(frame, 1))
        painter.drawRect(strip)

    def _ticks(self, lo, hi, pixels, spacing):
        return _ticks(self._tickers, lo, hi, pixels, spacing)


class XtDiagram(QWidget):
    """The x-t diagram: the history of the numerical density colored in the
    x-t plane, time running up, under the wave fronts of the analytic
    solution drawn from the diaphragm, fan edges dashed, the contact dotted,
    and the shock solid.  A line marks the time of the last step.

    :ivar times: The time of each row of :attr:`rows`, ascending.
    :ivar rows: ``[len(times), len(x)]`` density history.
    :ivar waves: ``(kind, speeds)`` of each wave of the analytic solution.
    :ivar label: What the colors are of, named after the title.
    """

    TITLE = ProfilePlot.TITLE
    #: The width of the colorbar at the right of the head.
    BAR = 120
    #: The title at the left of the head.
    TITLE_TEXT = "x-t diagram"
    LEFT = ProfilePlot.LEFT
    BOTTOM = ProfilePlot.BOTTOM
    #: The dash pattern of each kind of wave, None for a solid line.
    DASHES = {'rarefaction': [4, 3], 'contact': [1, 2.5]}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.xlim = (0.0, 1.0)
        self.x = np.empty(0, dtype='float64')
        self.times = np.empty(0, dtype='float64')
        self.rows = np.empty((0, 0), dtype='float64')
        self.waves = []
        self.x0 = 0.0
        self.t_end = 1.0
        self.view = None
        self.label = "density"
        self._tickers = {}
        self.setMinimumSize(320, 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, view):
        """Show the x range ``view`` of the panels, or the whole tube with
        None."""
        self.view = view
        self.update()

    def show_frame(self, frame):
        """Draw a frame.

        :param frame: The :class:`~._viewmodel.XtFrame` to draw.
        """
        self.waves = list(frame.waves)
        self.x0 = frame.x0
        self.t_end = max(float(frame.t_end), 1.e-30)
        self.label = frame.label
        self.set_history(frame.xlim, frame.x, frame.times, frame.rows)

    def colorbar_rect(self):
        """Return the colorbar at the right of the head, between the ends
        of the range it keys."""
        rect = self.plot_rect()
        width = QFontMetrics(self._small_font()).horizontalAdvance(
            self._ends()[1]) + 6
        return QRectF(rect.right() - width - self.BAR, 4, self.BAR,
                      self.TITLE - 9)

    def _label_left(self):
        """Return where the label after the title starts."""
        return (self.plot_rect().left() + 10 + QFontMetrics(
            _title_font(self)).horizontalAdvance(self.TITLE_TEXT))

    def colorbar_fits(self):
        """Return whether the colorbar and its low end stand clear of the
        title and the label at the left of the head; a narrow diagram
        leaves the colorbar out rather than print over the label."""
        small = QFontMetrics(self._small_font())
        label_right = (self._label_left()
                       + small.horizontalAdvance(self.label))
        low_left = (self.colorbar_rect().left() - 4
                    - small.horizontalAdvance(self._ends()[0]))
        return label_right + 8 <= low_left

    def head_label(self):
        """Return the label after the title: the range of the colors joins
        it when the colorbar is left out, so the colors keep their key."""
        if not self.rows.size or self.colorbar_fits():
            return self.label
        low, high = self._ends()
        return f"{self.label}, {low} to {high}"

    def _ends(self):
        """Return the texts of the ends of the range of the colors."""
        lo, hi = self.vrange()
        return f"{lo:.3g}", f"{hi:.3g}"

    def _small_font(self):
        return pilot.number_font(self.font(), 10)

    def set_history(self, xlim, x, times, rows):
        """Color ``rows``, a density over ``x`` at each of ``times``."""
        self.xlim = tuple(xlim)
        self.x = np.asarray(x, dtype='float64')
        self.times = np.asarray(times, dtype='float64')
        self.rows = np.asarray(rows, dtype='float64')
        self.update()

    def vrange(self):
        """Return the ``(lo, hi)`` the colors span."""
        values = self.rows[np.isfinite(self.rows)]
        if 0 == values.size:
            return 0.0, 1.0
        lo, hi = float(values.min()), float(values.max())
        return (lo, hi) if hi > lo else (lo - 0.5, hi + 0.5)

    def colors(self):
        """Return the rows as ARGB words, the first row at t = 0; a value
        that is not finite stays clear."""
        lo, hi = self.vrange()
        rgb = np.rint(_style.colormap((self.rows - lo) / (hi - lo))
                      * 255).astype('uint32')
        words = (0xff000000 | rgb[..., 0] << 16 | rgb[..., 1] << 8
                 | rgb[..., 2]).astype('uint32')
        words[~np.isfinite(self.rows)] = 0
        return np.ascontiguousarray(words)

    def plot_rect(self):
        """Return the frame of the diagram."""
        return QRectF(self.LEFT, self.TITLE, self.width() - self.LEFT - 2,
                      self.height() - self.TITLE - self.BOTTOM)

    def paintEvent(self, event):
        shades = pilot.AppInk(self)
        ground, ink = shades.base, shades.ink
        frame, muted = shades.frame, shades.muted
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), ground)
        rect = self.plot_rect()
        lo, hi = self.view if self.view is not None else self.xlim

        def at(x, t):
            return QPointF(rect.left() + (x - lo) / (hi - lo) * rect.width(),
                           rect.bottom() - t / self.t_end * rect.height())

        bold = _title_font(self)
        painter.setFont(bold)
        painter.setPen(ink)
        painter.drawText(QRectF(rect.left(), 0, rect.width(), self.TITLE - 3),
                         Qt.AlignLeft | Qt.AlignBottom, self.TITLE_TEXT)
        painter.setFont(self._small_font())
        painter.setPen(muted)
        head = painter.fontMetrics()
        painter.drawText(QRectF(self._label_left(), 0, rect.width(),
                                self.TITLE - 3),
                         Qt.AlignLeft | Qt.AlignBottom, self.head_label())
        if self.rows.size and self.colorbar_fits():
            bar = self.colorbar_rect()
            low, high = self._ends()
            steps = np.linspace(0.0, 1.0, int(bar.width()),
                                dtype='float64')
            rgb = np.rint(_style.colormap(steps) * 255).astype('int32')
            for it, (red, green, blue) in enumerate(rgb[:, :3]):
                painter.fillRect(QRectF(bar.left() + it, bar.top(), 1,
                                        bar.height()),
                                 QColor(int(red), int(green), int(blue)))
            painter.drawText(QRectF(0, bar.top() - 3, bar.left() - 4,
                                    bar.height() + 6),
                             Qt.AlignRight | Qt.AlignVCenter, low)
            painter.drawText(QRectF(bar.right() + 4, bar.top() - 3,
                                    head.horizontalAdvance(high) + 2,
                                    bar.height() + 6),
                             Qt.AlignLeft | Qt.AlignVCenter, high)
        painter.setFont(bold)
        painter.save()
        painter.setClipRect(rect)
        if self.rows.size and len(self.x) > 1:
            words = self.colors()
            image = QImage(words.data, words.shape[1], words.shape[0],
                           words.shape[1] * 4, QImage.Format_ARGB32)
            half = (self.x[-1] - self.x[0]) / (len(self.x) - 1) / 2
            top = at(self.x[-1] + half, self.times[-1])
            bottom = at(self.x[0] - half, 0.0)
            # The rows run up in time and down in the image, so the image is
            # drawn mirrored about the middle of its target.
            painter.translate(0, top.y() + bottom.y())
            painter.scale(1, -1)
            painter.drawImage(QRectF(bottom.x(), top.y(),
                                     top.x() - bottom.x(),
                                     bottom.y() - top.y()), image)
            painter.resetTransform()
        for kind, speeds in self.waves:
            for speed in speeds:
                pen = QPen(ink, 1.3)
                pen.setCapStyle(Qt.FlatCap)
                if kind in self.DASHES:
                    pen.setDashPattern(self.DASHES[kind])
                painter.setPen(pen)
                painter.drawLine(at(self.x0, 0.0),
                                 at(self.x0 + speed * self.t_end, self.t_end))
        if self.times.size:
            now = at(lo, self.times[-1]).y()
            painter.setPen(QPen(shades.accent, 1.4))
            painter.drawLine(QPointF(rect.left(), now),
                             QPointF(rect.right(), now))
        painter.restore()
        painter.setPen(QPen(frame, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)
        painter.setFont(self._small_font())
        painter.setPen(muted)
        for value, text in _ticks(self._tickers, 0.0, self.t_end,
                                  rect.height(), 28):
            y = at(lo, value).y()
            painter.drawText(QRectF(0, y - 7, rect.left() - 5, 14),
                             Qt.AlignRight | Qt.AlignVCenter, text)
        for value, text in _ticks(self._tickers, lo, hi, rect.width(), 60):
            left = min(max(at(value, 0.0).x() - 30, 0), self.width() - 60)
            painter.drawText(QRectF(left, rect.bottom() + 2, 60, 14),
                             Qt.AlignHCenter | Qt.AlignTop, text)
        painter.drawText(QRectF(4, rect.top(), rect.left() - 10, 14),
                         Qt.AlignLeft | Qt.AlignTop, "t")
        painter.end()


def _ticks(tickers, lo, hi, pixels, spacing):
    """Return ``(value, text)`` of the ticks over ``lo`` to ``hi``, about one
    per ``spacing`` of the ``pixels`` they span, with a ticker of ``tickers``
    kept by its target count."""
    target = max(2, min(9, int(pixels // spacing)))
    ticker = tickers.get(target)
    if ticker is None:
        ticker = tickers[target] = pilot.RPlotTicker(target)
    ticks = list(ticker.locate(lo, hi))
    return [(value, text) for value, text
            in zip(ticks, ticker.labels(ticks)) if lo <= value <= hi]


class ShockTubeFigure(pilot.PaletteStyle, QWidget):
    """The caption and the legend over the profile panels, stacked over the
    x-t diagram in a splitter.

    The figure holds no run: its owner hands it a
    :class:`~._viewmodel.ProfileFrame` through :meth:`show_profile` and a
    :class:`~._viewmodel.XtFrame` through :meth:`show_xt`.  A zoom of the
    panels narrows the x-t diagram alike.
    """

    #: The share of the height the panels and the x-t diagram take.
    STRETCH = (3, 2)
    #: What the caption reads without a run.
    BLANK = "No run"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("figure")
        # A palette event can reach the figure while it builds, ahead of
        # the caption the style sets.
        self.caption = None
        #: The :class:`ProfilePlot`.
        self.plot = ProfilePlot()
        self.plot.setToolTip("The wheel zooms the x range, and a "
                             "double-click shows the whole tube again")
        #: The :class:`Legend` of its curves, right of the caption.
        self.legend = Legend()
        #: The :class:`XtDiagram` under the panels.
        self.xt = XtDiagram()
        self.plot.view_changed = self.xt.set_view
        #: The caption over the panels.
        self.caption = QLabel(self.BLANK)
        self.caption.setObjectName("figureCaption")

        #: The pane of the caption, the legend, and the panels.
        self.pane = QWidget()
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.caption, 1)
        head.addWidget(self.legend)
        pane = QVBoxLayout(self.pane)
        pane.setContentsMargins(0, 0, 0, 0)
        pane.setSpacing(4)
        pane.addLayout(head)
        pane.addWidget(self.plot, 1)

        #: The splitter between the panels and the x-t diagram.
        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.pane)
        self.splitter.addWidget(self.xt)
        for index, stretch in enumerate(self.STRETCH):
            self.splitter.setStretchFactor(index, stretch)
        self.splitter.setSizes([100 * stretch for stretch in self.STRETCH])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.addWidget(self.splitter)
        self.setBackgroundRole(QPalette.Base)
        self.setAutoFillBackground(True)
        self._apply_style()

    def _apply_style(self):
        """Set the caption in the ink of the ground it sits on."""
        if self.caption is None:
            return
        ink = pilot.AppInk(self)
        palette = self.caption.palette()
        palette.setColor(QPalette.WindowText, ink.ink)
        self.caption.setPalette(palette)

    def show_profile(self, frame, display):
        """Draw a frame in the panels and name its curves.

        :param frame: The :class:`~._viewmodel.ProfileFrame` to draw, or
            None to blank the panels.
        :param display: The :class:`~._viewmodel.Display` it is drawn as.
        """
        if frame is None:
            self.caption.setText(self.BLANK)
            self.legend.set_entries([])
            self.plot.show_frame(None, display)
            return
        self.caption.setText(frame.caption)
        self.legend.set_entries(frame.legend)
        self.plot.show_frame(frame, display)

    def show_xt(self, frame):
        """Draw a frame in the x-t diagram, or hide the diagram.

        :param frame: The :class:`~._viewmodel.XtFrame` to draw, or None to
            hide the diagram.
        """
        self.xt.setVisible(frame is not None)
        if frame is not None:
            self.xt.show_frame(frame)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
