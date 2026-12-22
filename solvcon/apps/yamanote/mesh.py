# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Build surface meshes for ODR roads.

build_mesh() samples one road as XYZ vertices and quad faces.
build_map_mesh() combines the road surfaces in a RoadMap and records
which vertices and faces belong to each road.
"""

from bisect import bisect_right
from dataclasses import dataclass
import math
import operator
from operator import attrgetter, itemgetter
from types import MappingProxyType

from ... import core
from . import odr


def _poly(profile, s):
    """Evaluate the piecewise cubic profile at s.

    Each segment gives the coefficients of a + b*ds + c*ds**2 + d*ds**3.
    Here ds is the distance from that segment's start to s.
    The nested evaluation uses Horner's rule (https://dlmf.nist.gov/1.11.i).
    """
    index = bisect_right(profile.segs, s, key=itemgetter(0)) - 1
    if index < 0:
        return 0.0
    start, a, b, c, d = profile.segs[index]
    ds = s - start
    return a + ds * (b + ds * (c + ds * d))


def _reference(road, s):
    """Return reference-line x, y, and heading (radians) at s."""
    geom = road.geometries[bisect_right(road.geometries, s,
                                        key=attrgetter('s0')) - 1]
    ds = s - geom.s0
    hdg = geom.hdg0
    if isinstance(geom, odr.Line) or (isinstance(geom, odr.Arc)
                                      and not geom.curvature):
        return geom.x0 + ds * math.cos(hdg), geom.y0 + ds * math.sin(hdg), hdg
    if isinstance(geom, odr.Arc):
        # The chord form also works for nearly straight arcs.
        turn = ds * geom.curvature
        chord = 2 * math.sin(turn / 2) / geom.curvature
        return (geom.x0 + chord * math.cos(hdg + turn / 2),
                geom.y0 + chord * math.sin(hdg + turn / 2), hdg + turn)
    raise NotImplementedError(f'unsupported geometry: {type(geom).__name__}')


def _cross_section(road, s, lane_ids):
    """Return XYZ points on the lane boundaries at s, from left to right."""
    section = road.sections[bisect_right(road.sections, s,
                                         key=attrgetter('s0')) - 1]
    x, y, hdg = _reference(road, s)
    z = _poly(road.refline.elevation, s)
    roll = _poly(road.refline.superelevation, s)
    points = []
    for lane_id in lane_ids:
        if lane_id == 0:
            points.append((x, y, z))
            continue
        lane = section.lane_records[lane_id]
        t = lane_id * _poly(lane.width, s - section.s0)
        angle = 0.0 if lane.level else roll
        lateral = t * math.cos(angle)
        points.append((x - lateral * math.sin(hdg),
                       y + lateral * math.cos(hdg), z + t * math.sin(angle)))
    return points


def build_mesh(road, step=2.0):
    """Return XYZ vertices and counterclockwise quad indices for one road.

    Sample lines and arcs every step meters and at each geometry, lane
    section, or profile start. Support at most one driving lane per side.
    The mesh is ordered by increasing s along the road, then from left to
    right across each cross-section.
    """
    # Check the sampling step and the lane layout used by the first row.
    if not math.isfinite(step) or step <= 0:
        raise ValueError('step must be finite and positive')
    if not math.isfinite(road.length):
        raise ValueError('road length must be finite')
    if not road.sections:
        raise ValueError('The road contains no lane sections.')
    if any(any(seg[1:]) for seg in road.lane_offset.segs):
        raise NotImplementedError('lane offset is not supported')
    lane_ids = sorted(road.sections[0].lane_records, reverse=True)
    if lane_ids not in ([1, 0, -1], [0, -1], [1, 0]):
        raise NotImplementedError('expected at most one lane on each side')

    # Keep cuts at the road end and at geometry, profile, and lane boundaries.
    record_starts = {road.length}
    record_starts.update(geom.s0 for geom in road.geometries)
    for profile in (road.refline.elevation, road.refline.superelevation):
        record_starts.update(seg[0] for seg in profile.segs)
    for section in road.sections:
        if sorted(section.lane_records, reverse=True) != lane_ids:
            raise NotImplementedError('changing lane counts are not supported')
        record_starts.add(section.s0)
        for lane_id in lane_ids:
            if lane_id == 0:
                continue
            lane = section.lane_records[lane_id]
            if lane.type != 'driving' or not lane.width.segs:
                raise NotImplementedError('expected driving lanes with widths')
            record_starts.update(section.s0 + start
                                 for start, *_ in lane.width.segs)

    # Merge evenly spaced cuts with record boundaries, counting each cut once.
    # TODO: Refine the spacing on curves.
    regular = {index * step for index in range(math.ceil(road.length / step))}
    s_samples = []
    for s in sorted(regular | record_starts):
        if s_samples and s - s_samples[-1] <= math.ulp(s):
            # Prefer a record start. At a shared boundary, activate both.
            if s in record_starts:
                s_samples[-1] = s
        else:
            s_samples.append(s)

    # Store one row of XYZ lane boundaries per cut, from left to right.
    nrow = len(s_samples)
    ncol = len(lane_ids)
    vertices = core.SimpleArrayFloat32((nrow * ncol, 3))
    for row, s in enumerate(s_samples):
        start = row * ncol
        vertices[start:start + ncol, :] = _cross_section(road, s, lane_ids)

    # Join adjacent rows with one counterclockwise quad per lane.
    quads = core.SimpleArrayUint32(((nrow - 1) * (ncol - 1), 4))
    for row in range(nrow - 1):
        for col in range(ncol - 1):
            left = row * ncol + col
            right = left + 1
            face = row * (ncol - 1) + col
            quads[face, :] = (left, right, right + ncol, left + ncol)
    return vertices, quads


@dataclass(frozen=True)
class RoadMeshRange:
    """Locate one road in the vertex and face arrays of a MapMesh.

    Both slices include the start index and exclude the stop index.
    """

    #: Key in RoadMap.roads.
    serial: int
    #: Slice of MapMesh.vertices for this road.
    vertex_slice: slice
    #: Slice of MapMesh.quads for this road.
    face_slice: slice


class MapMesh:
    """Store independent road surfaces in map coordinates.

    Each vertex and face belongs to one road. The lookup methods raise
    IndexError for negative or out-of-bounds indices and TypeError for
    booleans and non-integers.
    """

    def __init__(self, vertices, quads, ranges):
        #: XYZ coordinates of the lane boundaries, in meters.
        self.vertices = vertices
        #: Four indices into the full vertex array for each quad.
        self.quads = quads
        #: Road ranges in mesh order for binary search by vertex or face.
        self._ordered = tuple(ranges)
        #: Read-only mapping from road serial to RoadMeshRange.
        self.ranges = MappingProxyType({r.serial: r for r in self._ordered})

    def _serial(self, index, stop):
        """Find the first slice whose exclusive stop exceeds index."""
        if isinstance(index, bool):
            raise TypeError('expected an integer mesh index')
        index = operator.index(index)
        pos = bisect_right(self._ordered, index, key=stop)
        if index < 0 or pos == len(self._ordered):
            raise IndexError(index)
        return self._ordered[pos].serial

    def serial_for_vertex(self, vertex_index):
        """Return the road serial for a zero-based vertex index."""
        return self._serial(vertex_index, attrgetter('vertex_slice.stop'))

    def serial_for_face(self, face_index):
        """Return the road serial for a zero-based index into quads."""
        return self._serial(face_index, attrgetter('face_slice.stop'))


def build_map_mesh(roadmap, step=2.0):
    """Build a MapMesh from the roads in a RoadMap.

    Sample each road with build_mesh() at a spacing of step meters.
    Keep the vertices in RoadMap.roads order. Offset each quad's vertex
    indices by the number of vertices in the preceding roads.

    An empty map raises ValueError. A ValueError or NotImplementedError
    from build_mesh() includes the road name or serial.
    """
    if not roadmap.roads:
        raise ValueError('The file contains no roads.')

    meshes = []
    ranges = []
    nvertex = nquad = 0
    for serial, road in roadmap.roads.items():
        try:
            points, faces = build_mesh(road, step)
        except (ValueError, NotImplementedError) as exc:
            raise type(exc)(f'Road {road.name or serial}: {exc}') from exc
        vend = nvertex + points.shape[0]
        if vend > 2**32:
            raise ValueError('Too many vertices for 32-bit quad indices.')
        qend = nquad + faces.shape[0]
        ranges.append(RoadMeshRange(serial, slice(nvertex, vend),
                                    slice(nquad, qend)))
        meshes.append((points, faces))
        nvertex, nquad = vend, qend

    if len(meshes) == 1:
        vertices, quads = meshes[0]
    else:
        vertices = core.SimpleArrayFloat32((nvertex, 3))
        quads = core.SimpleArrayUint32((nquad, 4))
        for span, (points, faces) in zip(ranges, meshes):
            vertices.ndarray[span.vertex_slice] = points.ndarray
            start = span.vertex_slice.start
            quads.ndarray[span.face_slice] = faces.ndarray + start
    return MapMesh(vertices, quads, ranges)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
