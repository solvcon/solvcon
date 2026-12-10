# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from solvcon.apps.yamanote import mesh, odr


BANK = Path(__file__).parent / 'data' / 'odr_bank.xodr'
CURVE = BANK.with_name('odr_curve.xodr')


def test_bank_from_file_to_triangle_lookup():
    road = odr.load(BANK).roads[0]
    result = mesh.build_mesh(road)

    # A 60 m road at a 2 m step has 31 cross sections.
    assert result.vertices.shape == (62, 3)
    assert result.triangles.shape == (60, 3)
    assert result.elevations.tolist() == result.vertices[:, 2].tolist()

    left, right = result.vertices[0::2], result.vertices[1::2]
    # The straight has a 3% grade from 10 m and no roll.
    assert left[5] == pytest.approx((10.0, 0.0, 10.3))
    assert right[5] == pytest.approx((10.0, -4.0, 10.3))
    # The roll on the arc lifts the outer edge of the left turn.
    assert right[-1, 2] - left[-1, 2] == pytest.approx(
        4.0 * np.sin(0.08), abs=1e-5)

    a, b, c = (result.vertices[result.triangles[:, k]] for k in range(3))
    assert (np.cross(b - a, c - a)[:, 2] > 0).all()

    assert result.lookup(19) == mesh.TriangleRange(0, 20, 0, 0, -1)
    assert result.lookup(20) == mesh.TriangleRange(20, 60, 0, 1, -1)


def test_unsupported_road_records():
    curve = odr.load(CURVE).roads[0]
    with pytest.raises(NotImplementedError, match='Spiral'):
        mesh.lane_edges(curve, 30.0)

    road = odr.load(BANK).roads[0]
    shifted = replace(road, lane_offset=odr.PiecewisePoly3(
        [(0.0, 0.5, 0.0, 0.0, 0.0)]))
    with pytest.raises(NotImplementedError, match='lane offset'):
        mesh.lane_edges(shifted, 0.0)
    with pytest.raises(ValueError, match='positive'):
        mesh.build_mesh(road, step=0.0)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
