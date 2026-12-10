# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Build the triangle mesh of a road surface from its ODR records.

:func:`build_mesh` samples one :class:`~.odr.Road` along its reference line
and returns a :class:`RoadMesh`. The mesh holds the arrays that the pilot
renders as a surface colored by elevation, and the ranges that trace each
triangle back to its lane section.

The supported road has Line and Arc plan geometry and, in every lane section,
one driving lane on the right. The elevation profile sets the height of the
reference line, and the superelevation banks the lane around it. Lane offset
must be zero. Any other road raises :class:`NotImplementedError`.

All distances are in meters. ``s`` is the distance along the road reference
line. The x and y axes are the inertial plane of the map and z is the
elevation.
"""

from bisect import bisect_right
from dataclasses import dataclass
import math

import numpy as np

from . import odr

_LANE = -1


@dataclass(frozen=True)
class TriangleRange:
    """Tie a run of triangle rows to the lane that the triangles cover.

    The run is the half-open interval ``[first, stop)`` of rows in
    :attr:`RoadMesh.triangles`. The three other fields locate the lane:
    ``roadmap.roads[road_serial].sections[section_index]
    .lane_records[lane_odr_id]``.
    """

    #: First triangle row of the run.
    first: int
    #: One past the last triangle row of the run.
    stop: int
    #: Map-wide road serial, the key in RoadMap.roads.
    road_serial: int
    #: Zero-based index in Road.sections.
    section_index: int
    #: Signed lane number, the key in LaneSection.lane_records.
    lane_odr_id: int


@dataclass
class RoadMesh:
    """Hold the surface of one road as indexed triangles.

    A cross section is the pair of lane edge points at one distance along
    the road. Cross section ``k`` owns vertices ``2k`` (left edge) and
    ``2k + 1`` (right edge), where left and right are seen in the direction
    of increasing ``s``. Two triangles connect each cross section to the
    next one.
    """

    #: float32 (N, 3) positions in meters, left then right per cross section.
    vertices: np.ndarray
    #: uint32 (M, 3) rows of vertex indices, wound to face up.
    triangles: np.ndarray
    #: float32 (N,) z coordinate of each vertex, the scalar to color by.
    elevations: np.ndarray
    #: One entry per lane section, in triangle order and without gaps.
    ranges: list[TriangleRange]

    def lookup(self, row: int) -> TriangleRange:
        """Return the range that contains a triangle row.

        :param row: Zero-based row in :attr:`triangles`.
        :raises IndexError: If ``row`` is negative or past the last triangle.
        """
        if not 0 <= row < len(self.triangles):
            raise IndexError(f'triangle row {row} is out of range')
        starts = [entry.first for entry in self.ranges]
        return self.ranges[bisect_right(starts, row) - 1]


def _owner(starts, s):
    """Return the index of the record that owns the distance s.

    A record owns the distances from its own start up to the start of the
    next record, so a distance equal to a start belongs to the later record.
    The last record also owns every distance after it, which covers the end
    of the road.

    :param starts: Start distance of each record, in ascending order.
    """
    return max(bisect_right(starts, s) - 1, 0)


def _poly(profile, s):
    """Evaluate a piecewise cubic profile at s.

    :param profile: A :class:`~.odr.PiecewisePoly3`. Each cubic takes the
        distance from its own start.
    :param s: Distance in the frame that the profile starts are given in:
        along the road for elevation, from the section start for lane width.
    :return: The profile value, or 0.0 if the profile has no segment.
    """
    if not profile.segs:
        return 0.0
    start, a, b, c, d = profile.segs[
        _owner([seg[0] for seg in profile.segs], s)]
    ds = s - start
    return a + ds * (b + ds * (c + ds * d))


def _reference(road, s):
    """Return (x, y, heading) of the road reference line at s.

    The heading is in radians from the x axis.

    :raises NotImplementedError: If the plan geometry at ``s`` is not a Line
        or an Arc. The message names the geometry type and its start.
    """
    plan = road.geometries
    geom = plan[_owner([g.s0 for g in plan], s)]
    if type(geom) not in (odr.Line, odr.Arc):
        raise NotImplementedError(f'{type(geom).__name__} geometry at '
                                  f's = {geom.s0} m is not supported')
    ds = s - geom.s0
    curvature = getattr(geom, 'curvature', 0.0)
    if not curvature:
        return (geom.x0 + ds * math.cos(geom.hdg0),
                geom.y0 + ds * math.sin(geom.hdg0), geom.hdg0)

    hdg = geom.hdg0 + curvature * ds
    return (geom.x0 + (math.sin(hdg) - math.sin(geom.hdg0)) / curvature,
            geom.y0 - (math.cos(hdg) - math.cos(geom.hdg0)) / curvature, hdg)


def lane_edges(road, s):
    """Return the two edge points of the driving lane at s.

    The left edge is on the road reference line, at the height of the
    elevation profile. The right edge is one lane width to the right of it.
    The superelevation is the roll of the cross section around the reference
    line, in radians, and a positive roll lowers the right edge. A lane
    marked ``level`` ignores the roll, so both of its edges have the same
    height.

    :param road: The :class:`~.odr.Road` to evaluate.
    :param s: Distance along the road reference line, from 0 to
        ``road.length``. A distance equal to the start of a plan geometry or
        lane section belongs to that record.
    :return: ``(left, right)``, each an ``(x, y, z)`` tuple.
    :raises NotImplementedError: If the road at ``s`` is outside the
        supported subset that the module docstring describes.
    """
    x, y, hdg = _reference(road, s)
    section = road.sections[_owner([sec.s0 for sec in road.sections], s)]
    lane = section.lane_records.get(_LANE)
    if (set(section.lane_records) != {0, _LANE} or lane.type != 'driving'
            or not lane.width.segs):
        raise NotImplementedError('only one right driving lane with a width '
                                  'record is supported')
    if _poly(road.lane_offset, s):
        raise NotImplementedError('lane offset is not supported')

    z = _poly(road.refline.elevation, s)
    roll = 0.0 if lane.level else _poly(road.refline.superelevation, s)
    width = _poly(lane.width, s - section.s0)
    # The roll shortens the reach of the lane in the plane.
    reach = width * math.cos(roll)
    return (x, y, z), (x + reach * math.sin(hdg), y - reach * math.cos(hdg),
                       z - width * math.sin(roll))


def build_mesh(road, step=2.0):
    """Return the RoadMesh of a road.

    The function samples each lane section from its start at every ``step``.
    The last interval of a section is shorter when ``step`` does not divide
    the section length. Two neighboring lane sections share the two vertices at
    their common boundary, and the later section sets their position. Each
    lane section adds one :class:`TriangleRange`.

    :param road: The :class:`~.odr.Road` to mesh.
    :param step: Distance between two cross sections along the reference
        line, in meters.
    :raises ValueError: If ``step`` is not positive.
    :raises NotImplementedError: If :func:`lane_edges` does not support the
        road at a sampled distance.
    """
    if step <= 0:
        raise ValueError('step must be positive')
    # TODO: Sample by curvature instead of a fixed step, so that a sharp
    # bend gets close cross sections and a straight gets sparse ones.
    starts = [section.s0 for section in road.sections]
    stations, ranges = [], []
    for index, (s0, s1) in enumerate(zip(starts, [*starts[1:], road.length])):
        # The tolerance keeps a rounding error in s1 - s0 from adding a
        # zero-length interval. A section longer than zero keeps one interval
        # at any step.
        count = max(math.ceil((s1 - s0) / step - 1e-9), int(s1 > s0))
        first = 2 * len(stations)
        stations.extend(s0 + k * step for k in range(count))
        ranges.append(
            TriangleRange(first, first + 2 * count, road.id, index, _LANE))
    stations.append(road.length)

    vertices = np.array([point for s in stations
                         for point in lane_edges(road, s)], dtype='float32')
    # Cross section k joins the next one through the quad (2k, 2k + 1,
    # 2k + 3, 2k + 2), split so that both triangles face up.
    corner = 2 * np.arange(len(stations) - 1, dtype='uint32')
    quad = np.array([(0, 1, 3), (0, 3, 2)], dtype='uint32')
    triangles = (corner[:, None, None] + quad).reshape(-1, 3)
    return RoadMesh(vertices, triangles, vertices[:, 2].copy(), ranges)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
