# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The pilot feature of the mesh tool."""

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog

from ...pilot import base

from . import _column
from . import _control
from . import _document
from . import _window

__all__ = [
    'MeshToolApp',
    'build_app',
]


class MeshToolApp(base.PilotFeature):
    """The mesh tool, opened from "App > Mesh tool".

    The app is a sub-window, opened maximized, and the control column in
    the pilot's "App config" panel: a second pick of the menu item brings
    the window back instead of building another, and closing the window
    takes the column along.  The :attr:`document` outlives the window, so
    a window opened again shows the mesh the last one showed.
    """

    def __init__(self, *args, **kw):
        #: The pilot's :class:`~solvcon.pilot.panel.AppConfig`.
        self.app_config = kw.pop('app_config')
        #: The pilot's :class:`~solvcon.pilot.visual.MeshStyleStatus`, or
        #: None.
        self.style_status = kw.pop('style_status', None)
        super().__init__(*args, **kw)
        #: Owner-supplied callback fired after the view shows a new mesh.
        self.mesh_updated = None
        self.window = None
        self.column = None
        self.controller = None
        self.subwindow = None
        #: The :class:`~solvcon.pilot.base.SubWindowDetacher` that moves
        #: :attr:`window` out to a window of its own and back, or None.
        self.detacher = None
        #: The :class:`~._document.MeshDocument` of the viewer.
        self.document = _document.MeshDocument()
        self._close_filter = None

    def populate_menu(self):
        self.add_action(
            "App", "Mesh tool",
            "Show an example mesh, a rectangle mesh, or a Gmsh file, "
            "with its summary and checks", self.open,
            id="app.meshtool", weight=30)

    def open(self):
        """Open the window maximized, or bring it back."""
        if self.subwindow is not None:
            self.detacher.bring_forward()
            return
        self.window = _window.MeshWindow(mgr=self._mgr)
        self.window.domain.viewer.mesh_updated = self._notify_mesh_updated
        self.column = _column.ControlColumn()
        self.controller = _control.MeshController(
            self.window, self.column, self.document,
            style_status=self.style_status, title_changed=self._set_title,
            pick_file=self._pick_file)
        self.subwindow = self._mgr.addSubWindow(self.window)
        self.detacher = base.setup_app_subwindow(self.subwindow, self._mgr,
                                                 self.app_config)
        self._set_title("Mesh tool")
        self._close_filter = base.SubWindowCloseFilter(self._on_closed,
                                                       self.subwindow)
        self.subwindow.installEventFilter(self._close_filter)
        self.subwindow.showMaximized()
        self.app_config.add(self.subwindow, self.column)
        self.window.setFocus()
        self.controller.start()
        # Framed again once the maximized window has its size.
        QTimer.singleShot(0, self._frame)

    def close(self):
        """Close the window."""
        if self.subwindow is not None:
            self.subwindow.close()

    def _frame(self):
        if self.window is not None and self.window.view is not None:
            self.window.view.fitCameraToScene()

    def _pick_file(self, start):
        path, _ = QFileDialog.getOpenFileName(
            self.window, "Open Gmsh file", start, "Gmsh files (*.msh)")
        return path

    def _set_title(self, title):
        if self.subwindow is not None:
            self.subwindow.setWindowTitle(title)

    def _notify_mesh_updated(self):
        if self.mesh_updated is not None:
            self.mesh_updated()

    def _on_closed(self):
        if self.controller is not None:
            self.controller.shutdown()
        self.app_config.remove(self.subwindow)
        self.controller = None
        self.window = None
        self.column = None
        self.subwindow = None
        self.detacher = None
        self._close_filter = None


def build_app(controller):
    """Build the app on the pilot and wire it to the inspector and to
    View > Mesh styles.

    :param controller: The pilot controller.
    """
    app = MeshToolApp(mgr=controller.mgr,
                      app_config=controller.app_config,
                      style_status=controller.mesh_style_status)
    app.mesh_updated = controller.tree_panel.resync
    return app

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
