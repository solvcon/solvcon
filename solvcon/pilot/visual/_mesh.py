# Copyright (c) 2021, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Show meshes.
"""

import os

from PySide6 import QtCore, QtGui, QtWidgets

from ... import core, mesh
from .. import base

__all__ = [  # noqa: F822
    'MeshDrawer',
    'SampleMeshFeature',
    'MeshStyleStatus',
    'GmshFileDialog',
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


class SampleMeshFeature(base.PilotFeature):
    """
    Create sample mesh windows from the built-in example meshes.
    """

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._samples = mesh.sample.SampleMesh()

    def mesh_sample_dialog_entries(self):
        """``(category, label, tip, func)`` for each sample this feature can
        create; consumed by :class:`SampleMeshDialog`."""
        return [
            ("Basic shapes", "Triangle (2D)",
             "Create a very simple sample mesh of a triangle",
             self.mesh_triangle),
            ("Basic shapes", "Tetrahedron (3D)",
             "Create a very simple sample mesh of a tetrahedron",
             self.mesh_tetrahedron),
            ("Basic shapes", "\"solvcon\" text (2D)",
             "Create a sample mesh drawing a text string of \"solvcon\"",
             self.mesh_solvcon_2dtext),
            ("Mixed elements", "Small (2D)",
             "Create a small sample mesh of mixed elements in 2D",
             self.mesh_2dmix_small),
            ("Mixed elements", "Larger (2D)",
             "Create a larger simple sample mesh of mixed elements in 2D",
             self.mesh_2dmix_large),
            ("Mixed elements", "3D",
             "Create a very simple sample mesh of mixed elements in 3D",
             self.mesh_3dmix),
            ("Rectangular domain", "Quad mesh (2D)",
             "Create a quad mesh of a rectangle",
             self.mesh_rect_quad),
            ("Rectangular domain", "Triangle mesh (2D)",
             "Create a mesh of a rectangle with each quad cut into two "
             "triangles",
             self.mesh_rect_triangle),
            ("Rectangular domain", "Unstructured mesh (2D)",
             "Create an unstructured (Delaunay) triangle mesh of a "
             "rectangle",
             self.mesh_rect_unstructured),
        ]

    def _show(self, name):
        """Draw the sample mesh ``name`` (e.g. 'triangle') and return the
        viewer."""
        return MeshDrawer(self._mgr).draw(
            self._samples.make(name), name,
            title=mesh.sample.SampleMesh.title(name))

    def mesh_triangle(self):
        return self._show('triangle')

    def mesh_tetrahedron(self):
        return self._show('tetrahedron')

    def mesh_solvcon_2dtext(self):
        return self._show('solvcon_2dtext')

    def mesh_2dmix_small(self):
        return self._show('2dmix_small')

    def mesh_2dmix_large(self):
        return self._show('2dmix_large')

    def mesh_3dmix(self):
        return self._show('3dmix')

    def mesh_rect_quad(self):
        return self._show('rect_quad')

    def mesh_rect_triangle(self):
        return self._show('rect_triangle')

    def mesh_rect_unstructured(self):
        return self._show('rect_unstructured')


class SampleMeshDialog(base.PilotFeature):
    """A single Mesh-menu item that opens a dialog listing the example
    meshes, grouped by category, and creates the selected one.

    The example meshes are otherwise the bulk of the Mesh menu; collecting
    them behind one dialog keeps the menu itself for real mesh operations.
    Each contributing feature supplies its own
    ``mesh_sample_dialog_entries()`` and the controller passes the combined
    list in as ``entries``.
    """

    def __init__(self, *args, **kw):
        self._entries = kw.pop('entries', [])
        super().__init__(*args, **kw)
        self._dialog = None
        self._tree = None

    def populate_menu(self):
        self.add_action(
            "Mesh",
            text="Sample mesh dialog",
            tip="Choose an example mesh to create",
            func=self.open_dialog,
            id="mesh.sample_dialog",
            weight=10,
        )

    def open_dialog(self):
        # Build lazily and reuse: the dialog is modeless so several samples
        # can be created without reopening it.
        if self._dialog is None:
            self._dialog = self._build_dialog()
        self._dialog.show()
        self._dialog.raise_()

    def _build_dialog(self):
        dialog = QtWidgets.QDialog(self._mainWindow)
        dialog.setWindowTitle("Sample meshes")
        layout = QtWidgets.QVBoxLayout(dialog)

        tree = QtWidgets.QTreeWidget()
        tree.setHeaderHidden(True)
        groups = {}
        for category, label, tip, func in self._entries:
            group = groups.get(category)
            if group is None:
                group = QtWidgets.QTreeWidgetItem(tree, [category])
                group.setFlags(QtCore.Qt.ItemIsEnabled)
                group.setExpanded(True)
                groups[category] = group
            item = QtWidgets.QTreeWidgetItem(group, [label])
            item.setToolTip(0, tip)
            item.setData(0, QtCore.Qt.UserRole, func)
        tree.itemDoubleClicked.connect(
            lambda item, _col: self._invoke(item))
        layout.addWidget(tree)
        self._tree = tree

        buttons = QtWidgets.QHBoxLayout()
        create = QtWidgets.QPushButton("Create")
        create.setDefault(True)
        create.clicked.connect(lambda: self._invoke(tree.currentItem()))
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(dialog.close)
        buttons.addStretch(1)
        buttons.addWidget(create)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        return dialog

    def _invoke(self, item):
        """Create the mesh for ``item`` when it is a selectable leaf."""
        if item is None:
            return
        func = item.data(0, QtCore.Qt.UserRole)
        if callable(func):
            func()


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


class GmshFileDialog(base.PilotFeature):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._diag = QtWidgets.QFileDialog()
        self._diag.setFileMode(QtWidgets.QFileDialog.ExistingFile)
        self._diag.setDirectory(self._get_initial_path())
        self._diag.setWindowTitle('Open Gmsh file ...')

    def run(self):
        self._diag.open(self, QtCore.SLOT('on_finished()'))

    def populate_menu(self):
        self.add_action(
            "File",
            text="Open Gmsh file",
            tip="Open Gmsh file",
            func=self.run,
            id="file.gmsh",
            weight=10,
        )

    @QtCore.Slot()
    def on_finished(self):
        filenames = []
        for path in self._diag.selectedFiles():
            filenames.append(path)
        self._load_gmsh_file(filename=filenames[0])

    @staticmethod
    def _get_initial_path():
        """
        Search for `tests/data/rectangle.msh` and return the directory holding
        it.  If not found, return an empty string.

        :return: The holding directory in absolute path or empty string.
        """
        found = ''
        for dp in ('.', core.__file__):
            dp = os.path.dirname(os.path.abspath(dp))
            dp2 = os.path.dirname(dp)
            while dp != dp2:
                tp = os.path.join(dp, "tests", "data")
                fp = os.path.join(tp, "rectangle.msh")
                if os.path.exists(fp):
                    found = tp
                    break
                dp = dp2
                dp2 = os.path.dirname(dp)
            if found:
                break
        return found

    def _load_gmsh_file(self, filename):
        if not os.path.exists(filename):
            self._write_message(f"{filename} does not exist\n")
            return

        mh = mesh.load_gmsh(filename)
        self._write_message(f"gmsh mesh file {filename} is read\n")
        name = os.path.basename(filename)
        return MeshDrawer(self._mgr).draw(mh, name, title=name)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
