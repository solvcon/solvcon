# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from pathlib import Path

import numpy as np
import pytest

from solvcon import StaticMesh
from solvcon.apps.yamanote import mesh, odr


DATA = Path(__file__).parent / 'data'


def test_street_block():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    surface = mesh.build_map_mesh(roadmap, step=5.0)
    assert isinstance(surface, StaticMesh)
    assert surface.ncell == 0
    assert (surface.fctpn.ndarray == StaticMesh.QUADRILATERAL).all()
    vertices = surface.ndcrd.ndarray
    assert vertices.shape == (82, 3)
    assert (surface.nface, surface.nedge) == (37, 115)
    np.testing.assert_allclose(
        vertices[[0, 26, 40, 68]],
        [(0, 0, 10), (66, 6, 12), (60, 40, 22), (-6, 34, 20)])
    np.testing.assert_allclose(
        vertices[[27, 39, 69, 81], 2],
        [12 - 3.5 * np.sin(0.14), 16.2 + 3.5 * np.sin(0.14),
         20 + 3.5 * np.sin(0.14), 15.8 - 3.5 * np.sin(0.14)])
    np.testing.assert_array_equal(
        surface.fcnds.ndarray[[0, 12, 18, 31], 1:],
        [(0, 1, 3, 2), (26, 27, 29, 28), (40, 41, 43, 42), (68, 69, 71, 70)])


def test_face_groups_follow_road_serials():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    roadmap.roads = {i: roadmap.roads[i] for i in (2, 0, 3, 1)}
    surface = mesh.build_map_mesh(roadmap)

    vstart = qstart = 0
    for serial, road in roadmap.roads.items():
        points, faces = mesh.build_mesh(road)
        vend = vstart + points.shape[0]
        qend = qstart + faces.shape[0]
        np.testing.assert_array_equal(surface.ndcrd.ndarray[vstart:vend],
                                      points.ndarray)
        np.testing.assert_array_equal(surface.fcnds.ndarray[qstart:qend, 1:],
                                      faces.ndarray + vstart)
        assert (surface.fcgrp.ndarray[qstart:qend] == serial).all()
        vstart, qstart = vend, qend
    assert vstart == surface.nnode
    assert qstart == surface.nface


def test_error_names_the_road():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    roadmap.roads[2].sections.clear()
    with pytest.raises(ValueError, match='North.*no lane sections'):
        mesh.build_map_mesh(roadmap)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
