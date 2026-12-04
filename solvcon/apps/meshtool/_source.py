# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""Where a mesh comes from: a built-in example, the rectangle mesher, or a
Gmsh file."""

import dataclasses
import math
import numbers
import os

from ... import mesh

__all__ = [
    'EXAMPLES',
    'ExampleSource',
    'GmshSource',
    'RectangleSource',
    'SOURCES',
]


#: ``(category, name, label, tip)`` of every example, in list order.  The
#: list shows the dimension and the cells, so a label names the shape only.
EXAMPLES = (
    ("Basic shapes", 'triangle', "Triangle fan",
     "Three triangles around a node"),
    ("Basic shapes", 'tetrahedron', "Tetrahedron",
     "One tetrahedron"),
    ("Basic shapes", 'solvcon_2dtext', "\"solvcon\" text",
     "Quads spelling the word solvcon"),
    ("Mixed elements", '2dmix_small', "Small",
     "Triangles and a quad"),
    ("Mixed elements", '2dmix_large', "Larger",
     "Triangles and quads"),
    ("Mixed elements", '3dmix', "Four cell shapes",
     "A hexahedron, a pyramid, a tetrahedron, and a prism"),
)


def _text(value):
    return f"{value:g}"


class _Source(object):
    """What every source does: check its fields, build its mesh, and name
    it."""

    #: The kind of source, a key of :data:`SOURCES`.
    KIND = None

    def check(self):
        """Return what is wrong, ``{field: message}``, or an empty dict."""
        return {}

    def build(self):
        """Build the mesh of a valid source.

        :return: The :class:`~solvcon.core.StaticMesh`.
        :raise ValueError: Saying the first thing :meth:`check` finds wrong.
        """
        errors = self.check()
        if errors:
            raise ValueError(next(iter(errors.values())))
        # A subclass builds in _make() what its fields describe.
        return self._make()

    def title(self):
        """Return the name of the mesh."""
        raise NotImplementedError

    def replace(self, **values):
        """Return a copy with ``values`` in place, unchecked."""
        return dataclasses.replace(self, **values)


@dataclasses.dataclass(frozen=True)
class ExampleSource(_Source):
    """A built-in example mesh.

    :ivar name: The name of the example, one of :data:`EXAMPLES`.
    """

    KIND = 'example'

    name: str = 'triangle'

    def check(self):
        if any(self.name == name for _, name, _, _ in EXAMPLES):
            return {}
        return {'name': f"No example is called {self.name!r}."}

    def _make(self):
        return mesh.sample.SampleMesh().make(self.name)

    def title(self):
        return next((label for _, name, label, _ in EXAMPLES
                     if self.name == name), self.name)


@dataclasses.dataclass(frozen=True)
class RectangleSource(_Source):
    """A rectangle cut into cells by
    :class:`~solvcon.mesh.RectDomainMesher`.

    The source holds whatever it is given, so a form can carry an invalid
    edit; :meth:`check` names every field that is wrong.

    :ivar nx: The cells along x.
    :ivar ny: The cells along y.
    :ivar x0: The left edge.
    :ivar y0: The bottom edge.
    :ivar x1: The right edge.
    :ivar y1: The top edge.
    :ivar cell_type: The cells, one of :attr:`CELL_TYPES`.
    """

    KIND = 'rect'
    #: The number fields, in the order of the form.
    KEYS = ('nx', 'ny', 'x0', 'y0', 'x1', 'y1')
    INTEGERS = ('nx', 'ny')
    #: The cell types by the name the mesher takes, with what the form
    #: calls each.
    CELL_TYPES = {'unstructured': "Delaunay triangles",
                  'quad': "quadrilaterals",
                  'triangle': "split quadrilaterals"}
    RANGES = {'nx': (4, 1024), 'ny': (2, 256), 'x0': (-1e6, 1e6),
              'y0': (-1e6, 1e6), 'x1': (-1e6, 1e6), 'y1': (-1e6, 1e6)}
    #: What a message calls each field.
    TITLES = {'nx': "Cells along x", 'ny': "Cells along y",
              'x0': "Left edge", 'y0': "Bottom edge", 'x1': "Right edge",
              'y1': "Top edge",
              'cell_type': "Cell type"}

    nx: int = 32
    ny: int = 8
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 4.0
    y1: float = 1.0
    cell_type: str = 'unstructured'

    def check(self):
        errors = {}
        for name in self.KEYS:
            message = self._check_number(name)
            if message:
                errors[name] = message
        for lo, hi in (('x0', 'x1'), ('y0', 'y1')):
            # A bound already wrong says so on its own.
            if not errors.keys() & {lo, hi} and \
                    not getattr(self, lo) < getattr(self, hi):
                errors[hi] = (f"{self.TITLES[hi]} must exceed "
                              f"{self.TITLES[lo].lower()}; got "
                              f"{_text(getattr(self, hi))}.")
        if self.cell_type not in self.CELL_TYPES:
            errors['cell_type'] = (f"Cell type must be one of "
                                   f"{', '.join(self.CELL_TYPES)}.")
        return errors

    def _check_number(self, name):
        value = getattr(self, name)
        title = self.TITLES[name]
        lo, hi = self.RANGES[name]
        span = f"{_text(lo)} to {_text(hi)}"
        if isinstance(value, bool) or not isinstance(value, numbers.Real) \
                or not math.isfinite(value):
            return f"{title} must be a number in {span}; got {value!r}."
        if name in self.INTEGERS and value != int(value):
            return f"{title} must be a whole number in {span}."
        if not lo <= value <= hi:
            return f"{title} must lie in {span}; got {_text(value)}."
        return ''

    def _make(self):
        mesher = mesh.RectDomainMesher(
            nx=int(self.nx), ny=int(self.ny),
            ll=(float(self.x0), float(self.y0)),
            ur=(float(self.x1), float(self.y1)))
        return mesher.make_mesh(cell_type=self.cell_type)

    def title(self):
        # Like "Rectangle 32 x 8 Delaunay triangles".
        cells = self.CELL_TYPES.get(self.cell_type, self.cell_type)
        return f"Rectangle {_text(self.nx)} x {_text(self.ny)} {cells}"


@dataclasses.dataclass(frozen=True)
class GmshSource(_Source):
    """A Gmsh file.

    :ivar path: The path of the file.
    """

    KIND = 'gmsh'

    path: str = ''

    def check(self):
        if not self.path:
            return {'path': "Pick a Gmsh file."}
        if not os.path.isfile(self.path):
            return {'path': f"{self.path} is not a file."}
        return {}

    def _make(self):
        return mesh.load_gmsh(self.path)

    def title(self):
        return os.path.basename(self.path) or "Gmsh file"


#: The source classes by their :attr:`KIND`.
SOURCES = {cls.KIND: cls
           for cls in (ExampleSource, RectangleSource, GmshSource)}

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
