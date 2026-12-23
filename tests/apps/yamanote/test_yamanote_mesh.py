# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from copy import deepcopy
from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from solvcon import StaticMesh
from solvcon.apps.yamanote import mesh, odr


DATA = Path(__file__).parent / 'data'


def _bank_copies(count):
    root = ET.parse(DATA / 'odr_bank.xodr').getroot()
    bank = root.find('road')
    for i in range(1, count):
        road = deepcopy(bank)
        road.set('id', str(i + 1))
        for geom in road.findall('planView/geometry'):
            geom.set('x', str(float(geom.get('x')) + 80 * (i // 10)))
            geom.set('y', str(-40 * (i % 10)))
        road.find('elevationProfile/elevation').set('a', str(10 + i))
        root.append(road)
    return odr.load(BytesIO(ET.tostring(root)))


@pytest.mark.parametrize('count', [1, 2, 100])
def test_independent_banked_roads(count):
    roadmap = _bank_copies(count)
    surface, owners = mesh.build_map_mesh(roadmap)
    assert surface.nnode == 93 * count
    assert surface.nface == 60 * count

    points, faces = mesh.build_mesh(roadmap.roads[0])
    for i in range(count):
        span = owners.ranges[i]
        assert span.vertex_slice == slice(93 * i, 93 * (i + 1))
        assert span.face_slice == slice(60 * i, 60 * (i + 1))
        assert owners.serial_for_vertex(span.vertex_slice.start) == i
        assert owners.serial_for_face(span.face_slice.stop - 1) == i
        shift = (80 * (i // 10), -40 * (i % 10), i)
        np.testing.assert_allclose(surface.ndcrd.ndarray[span.vertex_slice],
                                   points.ndarray + shift, rtol=1e-6)
        np.testing.assert_array_equal(
            surface.fcnds.ndarray[span.face_slice, 1:], faces.ndarray + 93 * i)


def test_street_block():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    surface, _ = mesh.build_map_mesh(roadmap, step=5.0)
    assert isinstance(surface, StaticMesh)
    assert surface.ncell == 0 and surface.nbound == surface.nface
    assert (surface.fctpn.ndarray == StaticMesh.QUADRILATERAL).all()
    vertices = surface.ndcrd.ndarray
    assert vertices.shape == (82, 3)
    assert surface.nface == 37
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


def test_road_serials_are_independent_of_mesh_order():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    roadmap.roads = {i: roadmap.roads[i] for i in (2, 0)}
    _, owners = mesh.build_map_mesh(roadmap)
    assert owners.ranges[2].vertex_slice == slice(0, 68)
    assert owners.ranges[2].face_slice == slice(0, 33)
    assert owners.ranges[0].vertex_slice == slice(68, 130)
    assert owners.ranges[0].face_slice == slice(33, 63)
    assert owners.serial_for_vertex(67) == 2
    assert owners.serial_for_vertex(68) == 0
    assert owners.serial_for_face(32) == 2
    assert owners.serial_for_face(33) == 0
    with pytest.raises(KeyError):
        owners.ranges[1]


def test_block_ranges_use_map_serials():
    root = ET.parse(DATA / 'odr_block.xodr').getroot()
    for road, xml_id in zip(root.findall('road'), ('2', '0', '3', '1')):
        road.set('id', xml_id)
    roadmap = odr.load(BytesIO(ET.tostring(root)))
    surface, owners = mesh.build_map_mesh(roadmap)

    assert list(owners.ranges) == [0, 1, 2, 3]
    vstart = qstart = 0
    for serial, road in roadmap.roads.items():
        points, faces = mesh.build_mesh(road)
        span = owners.ranges[serial]
        assert span.serial == serial
        assert span.vertex_slice.start == vstart
        assert span.face_slice.start == qstart
        xyz = surface.ndcrd.ndarray[span.vertex_slice]
        indices = surface.fcnds.ndarray[span.face_slice, 1:]
        np.testing.assert_array_equal(xyz, points.ndarray)
        np.testing.assert_array_equal(indices, faces.ndarray + vstart)
        assert indices.min() >= vstart
        assert indices.max() < span.vertex_slice.stop
        vstart = span.vertex_slice.stop
        qstart = span.face_slice.stop
        for index in range(span.vertex_slice.start, vstart):
            assert owners.serial_for_vertex(index) == serial
        for index in range(span.face_slice.start, qstart):
            assert owners.serial_for_face(index) == serial
    assert vstart == surface.nnode
    assert qstart == surface.nface


def test_empty_face_range():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    roadmap.roads[1].length = 0.0
    _, owners = mesh.build_map_mesh(roadmap)
    assert owners.ranges[1].face_slice == slice(30, 30)
    assert owners.serial_for_vertex(62) == 1
    assert owners.serial_for_face(29) == 0
    assert owners.serial_for_face(30) == 2


def test_invalid_mesh_indices():
    _, owners = mesh.build_map_mesh(odr.load(DATA / 'odr_block.xodr'))
    for lookup, count in ((owners.serial_for_vertex, 190),
                          (owners.serial_for_face, 91)):
        for index in (-1, count):
            with pytest.raises(IndexError):
                lookup(index)
        for index in (0.5, True):
            with pytest.raises(TypeError):
                lookup(index)


def test_empty_map():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    roadmap.roads.clear()
    with pytest.raises(ValueError, match='no roads'):
        mesh.build_map_mesh(roadmap)


def test_infinite_length_on_later_road():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    roadmap.roads[1].length = float('inf')
    with pytest.raises(ValueError, match='East.*length must be finite'):
        mesh.build_map_mesh(roadmap)


def test_missing_lane_sections_on_later_road():
    roadmap = odr.load(DATA / 'odr_block.xodr')
    roadmap.roads[2].sections.clear()
    with pytest.raises(ValueError, match='North.*no lane sections'):
        mesh.build_map_mesh(roadmap)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
