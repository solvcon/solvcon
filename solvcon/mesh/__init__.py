# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Mesh generation utilities, the built-in sample meshes, and mesh input.
"""

from ._regular_domain import RectDomainMesher
from ._static import boundary_name, is_unnamed, load_gmsh
from . import sample

__all__ = [
    'RectDomainMesher',
    'boundary_name',
    'is_unnamed',
    'load_gmsh',
    'sample',
]

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
