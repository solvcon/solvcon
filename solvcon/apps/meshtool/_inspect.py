# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""What the viewer reads off a mesh: its figures, what the checks find,
and the sketch of its thumbnail."""

import dataclasses

import numpy as np

from ... import core, mesh

__all__ = [
    'MeshReport',
    'cell_counts',
    'cell_text',
    'inspect',
    'sketch',
]


@dataclasses.dataclass(frozen=True)
class MeshReport(object):
    """The figures of one mesh, measured over its body entities, and what
    the checks found on it.

    :ivar ndim: The dimension.
    :ivar cells: The cell counts by shape, as :func:`cell_counts` returns.
    :ivar ncell: The cell count.
    :ivar nnode: The node count.
    :ivar nface: The face count.
    :ivar lower: The lower corner of the bounding box, or an empty tuple.
    :ivar upper: The upper corner of the bounding box, or an empty tuple.
    :ivar volumes: The least and the greatest cell volume (area in 2D), or
        an empty tuple.
    :ivar boundaries: ``((name, faces), ...)`` of the boundary groups.
    :ivar findings: ``((tone, message), ...)``, worst first, with the tone
        ``'bad'`` or ``'warn'``.
    """

    ndim: int
    cells: tuple
    ncell: int
    nnode: int
    nface: int
    lower: tuple
    upper: tuple
    volumes: tuple
    boundaries: tuple
    findings: tuple


def inspect(mh):
    """Measure a mesh and check it.

    :param mh: The :class:`~solvcon.core.StaticMesh`.
    :return: The :class:`MeshReport`.
    """
    crd = _body(mh.ndcrd)
    vol = _body(mh.clvol)
    return MeshReport(
        ndim=mh.ndim, cells=cell_counts(mh), ncell=mh.ncell,
        nnode=mh.nnode, nface=mh.nface,
        lower=tuple(crd.min(axis=0)) if crd.size else (),
        upper=tuple(crd.max(axis=0)) if crd.size else (),
        volumes=(float(vol.min()), float(vol.max())) if vol.size else (),
        boundaries=tuple((mesh.boundary_name(mh, ibc), mh.bc(ibc).nbound)
                         for ibc in range(mh.nbcs)),
        findings=_check(mh, vol))


def _count(number, noun):
    return f"{number} {noun}" + ("" if 1 == number else "s")


def _check(mh, vol):
    found = []
    # StaticMesh sums the volume of a cell from the faces' volumes taken
    # positive, so an inverted cell reads positive; only a cell that
    # collapsed shows, at zero.
    zero = int(np.count_nonzero(vol <= 0))
    if zero:
        found.append(('bad', f"{_count(zero, 'cell')} of zero volume"))
    unnamed = [ibc for ibc in range(mh.nbcs) if mesh.is_unnamed(mh, ibc)]
    if unnamed:
        faces = sum(mh.bc(ibc).nbound for ibc in unnamed)
        names = ", ".join(mesh.boundary_name(mh, ibc) for ibc in unnamed)
        found.append(('warn', f"{_count(faces, 'boundary face')} in "
                              f"unnamed groups ({names})"))
    return tuple(found)


_CELL_NAMES = (
    (core.StaticMesh.TRIANGLE, "tri"),
    (core.StaticMesh.QUADRILATERAL, "quad"),
    (core.StaticMesh.TETRAHEDRON, "tet"),
    (core.StaticMesh.HEXAHEDRON, "hex"),
    (core.StaticMesh.PRISM, "prism"),
    (core.StaticMesh.PYRAMID, "pyramid"),
)


def cell_counts(mh):
    """Return how many cells of each shape a mesh holds.

    :param mh: The :class:`~solvcon.core.StaticMesh`.
    :return: ``((shape, count), ...)`` of the shapes it holds, like
        ``(('tri', 2), ('quad', 1))``.
    """
    tpn = _body(mh.cltpn)
    counts = ((name, int(np.count_nonzero(tpn == num)))
              for num, name in _CELL_NAMES)
    return tuple((name, count) for name, count in counts if count)


def cell_text(counts):
    """Return the counts of :func:`cell_counts` as text, like ``2 tri, 1
    quad``."""
    return ", ".join(f"{count} {name}" for name, count in counts)


def sketch(mh, edges=100, aspect=2.0):
    """Return the edges of ``mh`` as seen in its list thumbnail.

    A 3D mesh is seen from the isometric direction, z up.  A mesh too
    dense or too long to read at thumbnail size is cropped to its lower
    left corner, so its cells still show.  The window is scaled into the
    unit square, centred, with y up; edges that leave it reach past the
    square, for the painter to clip.

    :param edges: About how many edges the window may hold.
    :param aspect: The longest the window may be over its width.
    :return: ``(inner, outer)``, each an array of shape ``(n, 2, 2)`` of
        segment ends; the outer edges belong to boundary faces.
    """
    crd = _body(mh.ndcrd)
    if 3 == mh.ndim:
        crd = np.column_stack(((crd[:, 0] - crd[:, 1]) * np.sqrt(0.75),
                               crd[:, 2] - (crd[:, 0] + crd[:, 1]) / 2))
    else:
        crd = crd[:, :2]
    pairs, outer = _edges(mh)
    if not len(pairs):
        empty = np.zeros((0, 2, 2))
        return empty, empty

    lower, upper = crd.min(axis=0), crd.max(axis=0)
    full = np.maximum(upper - lower, 1e-30)
    size = np.minimum(full, full.min() * aspect)
    # Edges spread about evenly, so the window keeps its share of them.
    held = len(pairs) * np.prod(size / full)
    if held > edges:
        size = size * np.sqrt(edges / held)
    inside = np.all((crd >= lower) & (crd <= lower + size * 1.0001),
                    axis=1)
    keep = inside[pairs].any(axis=1)
    pairs, outer = pairs[keep], outer[keep]

    centre = lower + size / 2
    crd = (crd - centre) / float(size.max()) + 0.5
    segments = crd[pairs]
    return segments[~outer], segments[outer]


def _edges(mh):
    """Return the edges of ``mh`` as node pairs, each once, and whether
    each lies on a boundary face."""
    fcnds = _body(mh.fcnds)
    outer_face = _body(mh.fccls)[:, 1] < 0
    edges, outer = [], []
    for ifc, row in enumerate(fcnds):
        nodes = row[1:1 + row[0]]
        # A 2D face is one edge; a 3D face is a loop of them.
        ends = (zip(nodes[:1], nodes[1:]) if 2 == len(nodes) else
                zip(nodes, np.roll(nodes, -1)))
        for one, other in ends:
            edges.append((min(one, other), max(one, other)))
            outer.append(outer_face[ifc])
    if not edges:
        return np.zeros((0, 2), dtype=int), np.zeros(0, dtype=bool)
    edges, which = np.unique(np.array(edges), axis=0, return_inverse=True)
    # A 3D edge sits in several face loops; it is outer when any of them
    # is a boundary face.
    flags = np.zeros(len(edges), dtype=bool)
    np.logical_or.at(flags, which.ravel(), np.array(outer))
    return edges, flags


def _body(array):
    """Return the entities of ``array`` after its ghosts."""
    return array.ndarray[array.nghost:]

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
