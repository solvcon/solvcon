# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The window of the mesh tool: a head over one hosted view."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ...pilot import panel, visual

from . import _column

__all__ = [
    'MeshWindow',
]


class MeshWindow(panel.Styled, QWidget):
    """The head over the 3D view: the name of the mesh, and how its last
    build went.

    :param mgr: The pilot's :class:`~solvcon.pilot.RManager`, or None for
        its instance.
    """

    #: What the caption reads before the first mesh.
    BLANK = "No mesh"

    def __init__(self, parent=None, mgr=None):
        super().__init__(parent)
        self.setObjectName("meshtool")
        self.setFocusPolicy(Qt.ClickFocus)
        # The chrome paints only the bar and the frame, so the head would
        # show the window behind wherever no child paints.
        self.setAutoFillBackground(True)
        #: Owner-supplied callback offered every key typed in the window;
        #: it returns whether it took the key.
        self.key_pressed = None
        #: The name of the mesh, over the view.
        self.caption = QLabel(self.BLANK)
        self.caption.setObjectName("figureCaption")
        #: How the last build went, right of the name.
        self.status = QLabel("")
        self.status.setObjectName("caption")
        #: The :class:`~solvcon.pilot.visual.DomainView`.
        self.domain = visual.DomainView(mgr=mgr)

        head = QHBoxLayout()
        head.setContentsMargins(10, 6, 10, 6)
        head.addWidget(self.caption, 1)
        head.addWidget(self.status)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(head)
        layout.addWidget(self.domain, 1)
        self._styling = False
        self._apply_style()

    @property
    def view(self):
        """The pybind11 handle of the 3D view, or None."""
        return self.domain.view

    def sizeHint(self):
        return QSize(1000 - _column.ControlColumn.WIDTH, 560)

    def keyPressEvent(self, event):
        if self.key_pressed is None or not self.key_pressed(event):
            super().keyPressEvent(event)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
