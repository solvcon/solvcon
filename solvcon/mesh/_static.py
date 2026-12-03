# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Read a :class:`~solvcon.core.StaticMesh` in, and name its parts.
"""

from .. import core

__all__ = [
    'boundary_name',
    'is_unnamed',
    'load_gmsh',
]


def load_gmsh(path):
    """Read a Gmsh file into a :class:`~solvcon.core.StaticMesh`.

    :param path: The path of a Gmsh 2.2 ``.msh`` file.
    """
    with open(path, 'rb') as fobj:
        return core.Gmsh(fobj.read()).to_block()


def is_unnamed(mh, ibc):
    """Return whether a boundary group has no name.

    :param mh: The :class:`~solvcon.core.StaticMesh`.
    :param ibc: The index of the group.
    """
    # StaticMesh names the group of the boundary faces left over after
    # build_boundary "<NONAME>".
    return mh.bc(ibc).name in ('', '<NONAME>')


def boundary_name(mh, ibc):
    """Return the name of a boundary group, ``bc<ibc>`` for one without a
    name.

    :param mh: The :class:`~solvcon.core.StaticMesh`.
    :param ibc: The index of the group.
    """
    return f"bc{ibc}" if is_unnamed(mh, ibc) else mh.bc(ibc).name

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
