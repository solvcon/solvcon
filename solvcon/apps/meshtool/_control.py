# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Drive the mesh tool between its window, its control column, and its
document."""

from PySide6.QtCore import Qt

from . import _presenter
from . import _source

__all__ = [
    'MeshController',
]


class MeshController(object):
    """Ask the document for builds, and show the document in the window
    and the column after every build, whoever asked for it.

    Every build goes through :meth:`request`; the document tells
    :meth:`_on_built` how it went.  Neither knows a kind of source.

    :param window: The :class:`~._window.MeshWindow` to draw in.
    :param column: The :class:`~._column.ControlColumn` beside it.
    :param document: The :class:`~._document.MeshDocument` to build into;
        a mesh it already holds shows at once.
    :param title_changed: Called with the window title on a build, or
        None.
    """

    def __init__(self, window, column, document, title_changed=None):
        self.window = window
        self.column = column
        self.document = document
        self._title_changed = title_changed

        window.key_pressed = column.key_pressed = self._on_key
        document.listeners.append(self._on_built)

        column.card.show_results(None)

    def start(self):
        """Show the mesh of the document, or build the default example
        into an empty one, once the window is on screen."""
        if self.document.mesh is None:
            self.request(_source.ExampleSource())
        else:
            self._show()

    def shutdown(self):
        """Let go of the document before the window goes."""
        if self._on_built in self.document.listeners:
            self.document.listeners.remove(self._on_built)

    @property
    def view(self):
        """The 3D view of the window, or None."""
        return self.window.view

    def request(self, source):
        """Build a source into the document.  This is the one way a build
        starts, so a build that runs elsewhere later replaces this call.

        :param source: A source of :mod:`._source`.
        :return: Whether the build succeeded.
        """
        return not self.document.build(source).error

    def show_example(self, name):
        """Build and show the example ``name``."""
        return self.request(_source.ExampleSource(name=name))

    def open_gmsh(self, path):
        """Build and show the Gmsh file at ``path``."""
        return self.request(_source.GmshSource(path=path))

    def _on_built(self, entry):
        # A failed build keeps the mesh shown and says why on the card.
        if entry.error:
            self._show_summary()
            return
        self._show()

    def _show(self):
        self._draw(self.document.mesh)
        self._show_summary()

    def _show_summary(self):
        self.column.card.show_results(_presenter.summary(self.document))
        name, status = _presenter.head(self.document)
        self.window.caption.setText(name)
        self.window.status.setText(status)
        if self._title_changed is not None:
            self._title_changed(f"Mesh tool: {name}")

    def _draw(self, mh):
        view = self.view
        domain = self.window.domain
        # The old mesh's boundary lines would stay over the new mesh.
        if view is not None and view.mesh is not None:
            for ibc in range(view.mesh.nbcs):
                view.showBoundary(ibc, False)
        domain.viewer.update_mesh(mh)
        if view is None:
            return
        for ibc in range(mh.nbcs):
            view.showBoundary(ibc, True)
        view.fitCameraToScene()

    def _on_key(self, event):
        # Escape frames the mesh again.
        if Qt.Key_Escape != event.key() or self.view is None:
            return False
        self.view.fitCameraToScene()
        event.accept()
        return True

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
