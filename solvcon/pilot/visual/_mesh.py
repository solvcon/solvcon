# Copyright (c) 2021, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Show meshes.
"""

from PySide6 import QtCore, QtGui

from ... import mesh
from .. import base

__all__ = [  # noqa: F822
    'MeshDrawer',
    'MeshStyleStatus',
]


class MeshDrawer:
    """
    Show a mesh in a 3D viewer of ``mgr``, with the axis and every boundary
    group drawn.  The viewer is a new window unless one is given.
    """

    def __init__(self, mgr):
        self._mgr = mgr

    def show(self, mh, viewer=None, title=None):
        """
        Show ``mh`` in ``viewer``, or in a new 3D viewer when it is None,
        and return the viewer.

        Name the sub-window ``title``.  A given viewer takes the new title
        too, so the viewer does not keep the name of its old mesh.  Without
        a title, the viewer takes the default title.
        """
        if viewer is None:
            w = self._mgr.add3DWidget()
        else:
            w = viewer
            # updateMesh() keeps the boundary drawings of the old mesh.
            if w.mesh is not None:
                for ibc in range(w.mesh.nbcs):
                    w.showBoundary(ibc, False)
        w.updateMesh(mh)
        w.windowTitle = title or ""
        w.showAxis(True)
        for ibc in range(mh.nbcs):
            w.showBoundary(ibc, True)
        return w

    def draw(self, mh, label, notes=None, viewer=None, title=None):
        """
        Show ``mh`` like :meth:`show`, in a sub-window named ``title``.
        Write a summary to the user and return the viewer.

        ``draw(mh, "quad", notes={'left': "red inlet"})`` on a 4x2 quad
        rectangle writes::

            quad: 8 cells, 22 edges
            boundary sets: red inlet (2 faces), top (4 faces), ...

        An unnamed boundary group shows as ``bc0``, ``bc1``, and so on.
        """
        w = self.show(mh, viewer=viewer, title=title)
        base.write_message(self._describe_mesh(mh, label, notes))
        return w

    @classmethod
    def _describe_mesh(cls, mh, label, notes=None):
        """The summary :meth:`draw` writes, ending in a newline."""
        notes = notes or {}
        text = f"{label}: {mh.ncell} cells, {mh.nedge} edges\n"
        if mh.nbcs:
            parts = []
            for ibc in range(mh.nbcs):
                name = mesh.boundary_name(mh, ibc)
                parts.append(f"{notes.get(name, name)} "
                             f"({mh.bc(ibc).nbound} faces)")
            text += "boundary sets: " + ", ".join(parts) + "\n"
        return text


class MeshStyleStatus(QtCore.QObject):
    """Shared on/off state of the three mesh styles for the active viewer.
    """

    # (style name understood by RDomainWidget, human-readable label), in one
    # canonical order shared by every mesh-style UI.
    STYLES = (
        ("surface", "Surface (lit shaded)"),
        ("wireframe", "Wireframe"),
        ("points", "Points"),
    )
    # The viewer default (wireframe only), reported when no viewer is active.
    _DEFAULTS = {"surface": False, "wireframe": True, "points": False}

    changed = QtCore.Signal()

    def __init__(self, *args, **kw):
        self._mgr = kw.pop('mgr')
        super().__init__(*args, **kw)
        self._actions = {}
        mdi = self._mgr.mainWindow.centralWidget()
        if mdi is not None:
            # A newly activated viewer brings its own styles; refresh the UIs.
            mdi.subWindowActivated.connect(lambda _sub: self.changed.emit())

    def is_shown(self, name):
        """Whether ``name`` is drawn in the active viewer, or its default."""
        widget = self._mgr.currentR3DWidget()
        if widget is None:
            return self._DEFAULTS.get(name, False)
        return widget.meshStyleShown(name)

    def set_shown(self, name, shown):
        """Show or hide ``name`` in the active viewer, then refresh the UIs."""
        widget = self._mgr.currentR3DWidget()
        if widget is None:
            base.write_message(
                "No active 3D viewer to toggle the mesh style\n")
        else:
            widget.showMeshStyle(name, shown)
        self.changed.emit()

    def populate_menu(self):
        """Add the View > Mesh styles submenu of independent check items."""
        window = self._mgr.mainWindow
        submenu = self._mgr.menu_model.menu("View/Mesh styles")
        for name, label in self.STYLES:
            act = QtGui.QAction(label, window)
            act.setCheckable(True)
            act.setChecked(self.is_shown(name))
            act.setStatusTip(f"Show or hide the {label.lower()} mesh style")
            act.toggled.connect(
                lambda checked, n=name: self.set_shown(n, checked))
            self._actions[name] = act
            submenu.addAction(act)
        self.changed.connect(self._sync_menu)

    def _sync_menu(self):
        """Match the menu check marks to the active viewer's styles."""
        for name, act in self._actions.items():
            shown = self.is_shown(name)
            if act.isChecked() != shown:
                blocked = act.blockSignals(True)
                act.setChecked(shown)
                act.blockSignals(blocked)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
