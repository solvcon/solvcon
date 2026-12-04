# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Drive the mesh tool between its window, its control column, and its
document."""

from PySide6.QtCore import Qt

from ...pilot import visual

from . import _presenter
from . import _source

__all__ = [
    'MeshController',
]


class MeshController(object):
    """Ask the document for the builds the column requests, and show the
    document in the window and the column after every build, whoever
    asked for it.

    Every build goes through :meth:`request`; the document tells
    :meth:`_on_built` how it went.  Neither knows a kind of source.

    :param window: The :class:`~._window.MeshWindow` to draw in.
    :param column: The :class:`~._column.ControlColumn` beside it.
    :param document: The :class:`~._document.MeshDocument` to build into;
        a mesh it already holds shows at once.
    :param style_status: The pilot's
        :class:`~solvcon.pilot.visual.MeshStyleStatus`, told after every
        style change so View > Mesh styles follows, or None.
    :param title_changed: Called with the window title on a build, or
        None.
    :param pick_file: Called with a path when Browse is pressed; it
        returns the picked path or an empty string.  None leaves Browse
        doing nothing.
    """

    def __init__(self, window, column, document, style_status=None,
                 title_changed=None, pick_file=None):
        self.window = window
        self.column = column
        self.document = document
        self._style_status = style_status
        self._title_changed = title_changed

        source = column.source
        source.kind_picked = self._on_kind
        for kind, form in source.forms.items():
            form.requested = self.request
            form.show(document.latest(kind))
        source.forms['gmsh'].pick_file = pick_file
        display = column.display
        display.style_toggled = self.set_style
        display.layers_changed = self._show_layers
        display.boundary_toggled = self._on_boundary
        window.key_pressed = column.key_pressed = self._on_key
        document.listeners.append(self._on_built)

        if style_status is not None:
            # View > Mesh styles changes the view without the column.
            style_status.changed.connect(self._show_styles)

        self._show_styles()
        source.show_kind('rect')
        column.card.show_results(None)

    def start(self):
        """Show the mesh of the document, or build the default rectangle
        into an empty one, once the window is on screen."""
        if self.document.mesh is None:
            self.request(_source.RectangleSource())
        else:
            self._show()

    def shutdown(self):
        """Let go of the pilot and the document before the window goes."""
        if self._on_built in self.document.listeners:
            self.document.listeners.remove(self._on_built)
        if self._style_status is not None:
            self._style_status.changed.disconnect(self._show_styles)
            self._style_status = None

    @property
    def view(self):
        """The 3D view of the window, or None."""
        return self.window.view

    def request(self, source, errors=None):
        """Build a source into the document, unless a form field could not
        hold its text.  This is the one way a build starts, so a build that
        runs elsewhere later replaces this call.

        :param source: A source of :mod:`._source`.
        :param errors: ``{field: message}`` of the fields of the form that
            no source can hold, or None.
        :return: Whether the build succeeded.
        """
        if errors:
            self.column.source.forms[source.KIND].show_errors(errors)
            return False
        return not self.document.build(source).error

    def show_example(self, name):
        """Build and show the example ``name``."""
        return self.request(_source.ExampleSource(name=name))

    def open_gmsh(self, path):
        """Build and show the Gmsh file at ``path``."""
        return self.request(_source.GmshSource(path=path))

    def apply(self):
        """Build what the form of the kind picked holds."""
        form = self.column.source.form()
        return self.request(*form.read())

    def set_style(self, name, shown):
        """Show or hide the mesh style ``name`` in the view of the window.
        """
        if self.view is not None:
            self.view.showMeshStyle(name, shown)
        self._show_styles()
        if self._style_status is not None:
            self._style_status.changed.emit()

    def _on_built(self, entry):
        source = entry.source
        form = self.column.source.forms[source.KIND]
        if entry.error:
            # A source that passed its checks failed in the build itself.
            form.show_errors(source.check() or {'build': entry.error})
            self._show_summary()
            return
        form.show_errors({})
        self._show()

    def _show(self):
        document = self.document
        self._draw(document.mesh)
        source = self.column.source
        for form in source.forms.values():
            form.show_built(document.source)
        source.show_kind(document.source.KIND)
        self.column.display.show_boundaries(document.report.boundaries)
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
        self._show_layers()
        view.fitCameraToScene()

    def _show_layers(self):
        view = self.view
        if view is None:
            return
        shown = self.column.display.shown()
        view.showAxis(shown['axis'])
        view.showFeatureEdges(shown['edges'])
        view.showNormals(shown['normals'])

    def _show_styles(self):
        view = self.view
        if view is None:
            shown = {'wireframe': True}
        else:
            shown = {name: view.meshStyleShown(name)
                     for name, _ in visual.MeshStyleStatus.STYLES}
        self.column.display.show_styles(shown)

    def _on_key(self, event):
        # Escape frames the mesh again; Return applies a form that waits
        # for Apply.
        if Qt.Key_Escape == event.key() and self.view is not None:
            self.view.fitCameraToScene()
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter) and \
                not self.column.source.form().BUILDS_ON_PICK:
            self.apply()
        else:
            return False
        event.accept()
        return True

    def _on_kind(self, kind):
        form = self.column.source.forms[kind]
        source, errors = form.read()
        # A kind that builds on a pick shows its last mesh, if it has one.
        if form.BUILDS_ON_PICK and not errors and not source.check():
            self.request(source)

    def _on_boundary(self, ibc, shown):
        if self.view is not None:
            self.view.showBoundary(ibc, shown)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
