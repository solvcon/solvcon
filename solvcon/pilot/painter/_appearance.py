# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""
The Stroke and Fill sections of the Design page: how a shape is drawn.

The sections edit one style at a time, the keyword set that
``WorldFp64.set_shape_style`` takes. The page decides whose style that is: the
selected shape's, or the style new shapes start with.

Every control here is one the page's style sheet draws: a bordered box, a
chip, an action button, or a swatch, so the sections follow the theme like the
rest of the page.
"""

import math

from PySide6 import QtCore, QtGui, QtWidgets

from ._sections import Section
from ._style import Parts

__all__ = [
    'AppearanceEditor',
    'rgba_from_qcolor',
    'qcolor_from_rgba',
]

#: The dash patterns in the order the chips list them, with their labels.
DASHES = (("solid", "Solid"), ("dash", "Dashed"), ("dot", "Dotted"))

#: The fill a shape takes when its fill is turned on without a color yet.
_DEFAULT_FILL = 0xFFFFFFFF

#: The widest stroke the width box accepts, in pixels.
_MAX_WIDTH = 24.0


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

    :attr:`changed` carries the whole edited style, ready to pass on as
    keyword arguments.
    """

    changed = QtCore.Signal(dict)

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
        self.dashes = QtWidgets.QButtonGroup(self.stroke)
        dash_row = QtWidgets.QHBoxLayout()
        for index, (_key, label) in enumerate(DASHES):
            chip = _chip(label, self.stroke)
            self.dashes.addButton(chip, index)
            dash_row.addWidget(chip)
        dash_row.addStretch(1)
        self.stroke.body.addWidget(self.target)
        self.stroke.body.addLayout(row)
        self.stroke.body.addLayout(dash_row)
        self.stroke_color.picked.connect(self._emit)
        self.theme.clicked.connect(lambda: self.stroke_color.pick(0))
        self.width_edit.editingFinished.connect(self._on_width_edited)
        self.dashes.idClicked.connect(self._emit)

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
        """Load ``style``, a ``shape_style`` dict, or ``None`` to disable."""
        self._loading = True
        try:
            enabled = style is not None
            self.stroke.setEnabled(enabled)
            self.fill.setEnabled(enabled)
            self.target.setText(target)
            style = style or {"stroke_color": 0, "stroke_width": 0.0,
                              "fill_color": 0, "dash": "solid"}
            self.stroke_color.set_value(style["stroke_color"])
            self._width = style["stroke_width"]
            if not self.width_edit.hasFocus():
                self.width_edit.setText(
                    f"{self._width:g}" if self._width else "")
            keys = [key for key, _label in DASHES]
            self.dashes.button(keys.index(style["dash"])).setChecked(True)
            fill = style["fill_color"]
            filled = bool(fill & 0xFF)
            (self.filled if filled else self.no_fill).setChecked(True)
            self.fill_color.set_value(fill if filled else _DEFAULT_FILL)
        finally:
            self._loading = False

    def style(self):
        """The style the sections show, as ``set_shape_style`` keywords."""
        fill = self.fill_color.value() if self.filled.isChecked() else 0
        return {"stroke_color": self.stroke_color.value(),
                "stroke_width": self._width,
                "fill_color": fill,
                "dash": DASHES[self.dashes.checkedId()][0]}

    def set_width(self, text):
        """Type ``text`` into the width box and finish the edit."""
        self.width_edit.setText(text)
        self._on_width_edited()

    def set_dash(self, key):
        """Click the chip of the dash pattern ``key``."""
        keys = [k for k, _label in DASHES]
        self.dashes.button(keys.index(key)).click()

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
