# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""What the tool reads off a mesh: its figures and what the checks
find."""

import dataclasses

import numpy as np

from ... import core, mesh

__all__ = [
    'MeshReport',
    'cell_counts',
    'cell_text',
    'inspect',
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


def _body(array):
    """Return the entities of ``array`` after its ghosts."""
    return array.ndarray[array.nghost:]

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
