# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""
The Stroke and Fill sections of the Design page: how a shape is drawn.

The sections edit one style at a time, a ``ShapeStyle`` that
``WorldFp64.set_shape_style`` takes. The page decides whose style that is: the
selected shape's, or the style new shapes start with.

Every control here is one the page's style sheet draws: a bordered box, a
chip, an action button, or a swatch, so the sections follow the theme like the
rest of the page.
"""

import math

from PySide6 import QtCore, QtGui, QtWidgets

from ... import core
from ._sections import Section
from ._style import Parts

__all__ = [
    'AppearanceEditor',
    'rgba_from_qcolor',
    'qcolor_from_rgba',
]

#: The stroke styles in the order the chips list them, with their labels.
STROKE_STYLES = ((core.StrokeStyle.SOLID, "Solid"),
                 (core.StrokeStyle.DASH, "Dashed"),
                 (core.StrokeStyle.DOT, "Dotted"))

#: The fill a shape takes when its fill is turned on without a color yet.
_DEFAULT_FILL = 0xFFFFFFFF

#: The widest stroke the width box accepts, in pixels.
_MAX_WIDTH = 24.0


def _stroke_style_index(value):
    """The position of the ``StrokeStyle`` ``value`` among the chips."""
    return [v for v, _label in STROKE_STYLES].index(value)


def rgba_from_qcolor(color):
    """Pack ``color`` into the world's 0xRRGGBBAA form."""
    return ((color.red() << 24) | (color.green() << 16)
            | (color.blue() << 8) | color.alpha())


def qcolor_from_rgba(value):
    """Unpack a 0xRRGGBBAA value into a QColor."""
    return QtGui.QColor((value >> 24) & 0xFF, (value >> 16) & 0xFF,
                        (value >> 8) & 0xFF, value & 0xFF)


class _Swatch(QtWidgets.QToolButton):
    """A button showing a color; a click asks for a new one."""

    #: The color the user picked, as 0xRRGGBBAA. ``object``, not ``int``: Qt
    #: carries an ``int`` as signed 32 bits, which a red of 0x80 or more
    #: overflows.
    picked = QtCore.Signal(object)

    _SIZE = 24
    _INSET = 6

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self._title = title
        self._value = 0
        self.setObjectName("swatch")
        self.setFixedSize(self._SIZE, self._SIZE)
        self.clicked.connect(self._ask)

    def value(self):
        return self._value

    def set_value(self, value):
        """Show ``value``; 0 shows the slashed swatch of a theme color."""
        self._value = value
        side = self._SIZE - 2 * self._INSET
        pixmap = QtGui.QPixmap(side, side)
        if value:
            pixmap.fill(qcolor_from_rgba(value))
        else:
            pixmap.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(pixmap)
            painter.drawLine(0, side - 1, side - 1, 0)
            painter.end()
        self.setIcon(QtGui.QIcon(pixmap))
        self.setIconSize(QtCore.QSize(side, side))
        self.setToolTip(f"{self._title}: #{value:08X}" if value
                        else f"{self._title}: theme")

    def _ask(self):
        start = qcolor_from_rgba(self._value) if self._value \
            else QtGui.QColor(QtCore.Qt.black)
        color = QtWidgets.QColorDialog.getColor(
            start, self, self._title,
            QtWidgets.QColorDialog.ShowAlphaChannel)
        if color.isValid():
            self.pick(rgba_from_qcolor(color))

    def pick(self, value):
        """Take ``value`` as if the user had chosen it in the dialog."""
        self.set_value(value)
        self.picked.emit(value)


def _chip(text, parent):
    chip = QtWidgets.QPushButton(text, parent)
    chip.setObjectName("chip")
    chip.setCheckable(True)
    return chip


class AppearanceEditor(QtCore.QObject):
    """The Stroke and Fill sections, editing one style.

    :attr:`changed` carries the whole edited style as a ``ShapeStyle``.
    """

    changed = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loading = False
        self._width = 0.0
        self.stroke = Section("Stroke", parent=parent)
        self.fill = Section("Fill", parent=parent)
        self._build_stroke()
        self._build_fill()
        self.show_style(None)

    def _build_stroke(self):
        self.target = QtWidgets.QLabel(self.stroke)
        self.target.setObjectName("axis")
        self.stroke_color = _Swatch("Stroke color", self.stroke)
        self.theme = QtWidgets.QPushButton("Theme", self.stroke)
        self.theme.setObjectName("action")
        self.theme.setToolTip("Use the canvas theme color")
        box = QtWidgets.QFrame(self.stroke)
        box.setObjectName("field")
        unit = QtWidgets.QLabel("px", box)
        unit.setObjectName("axis")
        self.width_edit = QtWidgets.QLineEdit(box)
        self.width_edit.setFont(Parts.mono_font())
        self.width_edit.setPlaceholderText("default")
        self.width_edit.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                      QtWidgets.QSizePolicy.Fixed)
        inner = QtWidgets.QHBoxLayout(box)
        inner.setContentsMargins(8, 0, 8, 0)
        inner.addWidget(self.width_edit, 1)
        inner.addWidget(unit)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.stroke_color)
        row.addWidget(self.theme)
        row.addWidget(box, 1)
        self.stroke_styles = QtWidgets.QButtonGroup(self.stroke)
        style_row = QtWidgets.QHBoxLayout()
        for index, (_value, label) in enumerate(STROKE_STYLES):
            chip = _chip(label, self.stroke)
            self.stroke_styles.addButton(chip, index)
            style_row.addWidget(chip)
        style_row.addStretch(1)
        self.stroke.body.addWidget(self.target)
        self.stroke.body.addLayout(row)
        self.stroke.body.addLayout(style_row)
        self.stroke_color.picked.connect(self._emit)
        self.theme.clicked.connect(lambda: self.stroke_color.pick(0))
        self.width_edit.editingFinished.connect(self._on_width_edited)
        self.stroke_styles.idClicked.connect(self._emit)

    def _build_fill(self):
        self.no_fill = _chip("None", self.fill)
        self.filled = _chip("Color", self.fill)
        self._fills = QtWidgets.QButtonGroup(self.fill)
        self._fills.addButton(self.no_fill, 0)
        self._fills.addButton(self.filled, 1)
        self.fill_color = _Swatch("Fill color", self.fill)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.no_fill)
        row.addWidget(self.filled)
        row.addWidget(self.fill_color)
        row.addStretch(1)
        self.fill.body.addLayout(row)
        self._fills.idClicked.connect(self._emit)
        self.fill_color.picked.connect(self._on_fill_picked)

    def show_style(self, style, target=""):
        """Load ``style``, a ``ShapeStyle``, or ``None`` to disable."""
        self._loading = True
        try:
            enabled = style is not None
            self.stroke.setEnabled(enabled)
            self.fill.setEnabled(enabled)
            self.target.setText(target)
            if not enabled:
                style = core.ShapeStyle()
            self.stroke_color.set_value(style.stroke_color)
            self._width = style.stroke_width
            if not self.width_edit.hasFocus():
                self.width_edit.setText(
                    f"{self._width:g}" if self._width else "")
            self.stroke_styles.button(
                _stroke_style_index(style.stroke_style)).setChecked(True)
            fill = style.fill_color
            filled = style.has_fill
            (self.filled if filled else self.no_fill).setChecked(True)
            self.fill_color.set_value(fill if filled else _DEFAULT_FILL)
        finally:
            self._loading = False

    def style(self):
        """The style the sections show, as a new ``ShapeStyle``."""
        fill = self.fill_color.value() if self.filled.isChecked() else 0
        return core.ShapeStyle(
            stroke_color=self.stroke_color.value(),
            stroke_width=self._width,
            fill_color=fill,
            stroke_style=STROKE_STYLES[self.stroke_styles.checkedId()][0])

    def set_width(self, text):
        """Type ``text`` into the width box and finish the edit."""
        self.width_edit.setText(text)
        self._on_width_edited()

    def set_stroke_style(self, value):
        """Click the chip of the ``StrokeStyle`` ``value``."""
        self.stroke_styles.button(_stroke_style_index(value)).click()

    def _on_width_edited(self):
        text = self.width_edit.text().strip()
        try:
            width = float(text) if text else 0.0
        except ValueError:
            width = None
        if width is None or not math.isfinite(width) \
                or not 0.0 <= width <= _MAX_WIDTH:
            self.width_edit.setText(f"{self._width:g}" if self._width else "")
            return
        if width != self._width:
            self._width = width
            self._emit()

    def _on_fill_picked(self, _value):
        # Picking a color asks for a fill, so it turns the fill on.
        self.filled.setChecked(True)
        self._emit()

    def _emit(self, *_args):
        if not self._loading:
            self.changed.emit(self.style())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
