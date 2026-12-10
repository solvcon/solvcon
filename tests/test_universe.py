# Copyright (c) 2023, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import json
import math
import unittest

import numpy as np

import solvcon
from solvcon import testing


def _bbox(world, shape_id):
    bb = world.shape_bbox(shape_id)
    return [bb.min_x, bb.min_y, bb.max_x, bb.max_y]


class WorldTB(testing.TestBase):

    def test_bezier(self):
        Point = self.Point
        World = self.World

        w = World()

        # Empty
        self.assertEqual(w.nbezier, 0)
        with self.assertRaisesRegex(
                IndexError, "World: \\(bezier\\) i 0 >= size 0"):
            w.bezier(0)

        # Add Bezier curve
        b = w.add_bezier(p0=Point(0, 0, 0), p1=Point(1, 1, 0),
                         p2=Point(3, 1, 0), p3=Point(4, 0, 0))
        self.assertEqual(w.nbezier, 1)
        with self.assertRaisesRegex(
                IndexError, "World: \\(bezier\\) i 1 >= size 1"):
            w.bezier(1)
        b2 = w.add_bezier(b=self.Bezier(p0=Point(0, 0, 1), p1=Point(1, 1, 2),
                                        p2=Point(3, 1, 3), p3=Point(4, 0, 4)))
        self.assertEqual(w.nbezier, 2)
        w.bezier(1)
        with self.assertRaisesRegex(
                IndexError, "World: \\(bezier\\) i 2 >= size 2"):
            w.bezier(2)

        # Check control points
        self.assertEqual(len(b), 4)
        self.assertEqual(list(b[0]), [0, 0, 0])
        self.assertEqual(list(b[1]), [1, 1, 0])
        self.assertEqual(list(b[2]), [3, 1, 0])
        self.assertEqual(list(b[3]), [4, 0, 0])
        self.assertEqual(len(b2), 4)
        self.assertEqual(list(b2[0]), [0, 0, 1])
        self.assertEqual(list(b2[1]), [1, 1, 2])
        self.assertEqual(list(b2[2]), [3, 1, 3])
        self.assertEqual(list(b2[3]), [4, 0, 4])

        # Check locus points
        segs = b.sample(nlocus=5)
        self.assertEqual(len(segs), 4)
        self.assert_allclose(
            list(segs[0]), [[0.0, 0.0, 0.0], [0.90625, 0.5625, 0.0]])
        self.assert_allclose(
            list(segs[1]), [[0.90625, 0.5625, 0.0], [2.0, 0.75, 0.0]])
        self.assert_allclose(
            list(segs[2]), [[2.0, 0.75, 0.0], [3.09375, 0.5625, 0.0]])
        self.assert_allclose(
            list(segs[3]), [[3.09375, 0.5625, 0.0], [4.0, 0.0, 0.0]])

    def test_beziers(self):
        cp = self.CurvePad(ndim=3)
        p0 = self.Point(0, 0, 0)
        p1 = self.Point(1, 1, 0)
        p2 = self.Point(3, 1, 0)
        p3 = self.Point(4, 0, 0)
        cp.append(p0=p0, p1=p1, p2=p2, p3=p3)

        w = self.World()
        self.assertEqual(w.nbezier, 0)
        with self.assertRaisesRegex(
                IndexError, "World: \\(bezier\\) i 0 >= size 0"):
            w.bezier(0)
        w.add_beziers(cp)
        self.assertEqual(w.nbezier, 1)
        b = w.bezier(0)

        self.assertEqual(list(b[0]), [0, 0, 0])
        self.assertEqual(list(b[1]), [1, 1, 0])
        self.assertEqual(list(b[2]), [3, 1, 0])
        self.assertEqual(list(b[3]), [4, 0, 0])

    def test_point(self):
        Point = self.Point
        World = self.World

        w = World()

        # Empty
        self.assertEqual(w.npoint, 0)
        with self.assertRaisesRegex(
                IndexError, "World: \\(point\\) i 0 >= size 0"):
            w.point(0)

        # Add a point by object
        p = w.add_point(Point(0, 1, 2))
        self.assertEqual(list(p), [0, 1, 2])
        self.assertEqual(list(w.point(0)), [0, 1, 2])
        self.assertIsNot(p, w.point(0))
        self.assertEqual(w.npoint, 1)
        with self.assertRaisesRegex(
                IndexError, "World: \\(point\\) i 1 >= size 1"):
            w.point(1)

        # Add a point by coordinate
        p = w.add_point(3.1415, 3.1416, 3.1417)
        self.assert_allclose(list(p), [3.1415, 3.1416, 3.1417])
        self.assert_allclose(list(w.point(1)), [3.1415, 3.1416, 3.1417])
        self.assertIsNot(p, w.point(1))
        self.assertEqual(w.npoint, 2)
        with self.assertRaisesRegex(
                IndexError, "World: \\(point\\) i 2 >= size 2"):
            w.point(2)

        # Add many points
        for it in range(10):
            w.add_point(3.1415 + it, 3.1416 + it, 3.1417 + it)
            self.assertEqual(w.npoint, 2 + it + 1)

        # Array/batch interface
        pndarr = w.points.pack_array().ndarray
        self.assertEqual(pndarr.shape, (12, 3))
        self.assertEqual(w.npoint, 12)

    def test_segment(self):
        Point = self.Point
        Segment = self.Segment
        World = self.World

        w = World()

        # Empty
        self.assertEqual(w.nsegment, 0)
        with self.assertRaisesRegex(
                IndexError, "World: \\(segment\\) i 0 >= size 0"):
            w.segment(0)

        # Add a segment by object
        s = w.add_segment(s=Segment(Point(0, 1, 2), Point(7.1, 8.2, 9.3)))
        self.assert_allclose(list(s), [[0, 1, 2], [7.1, 8.2, 9.3]])
        self.assert_allclose(list(w.segment(0)), [[0, 1, 2], [7.1, 8.2, 9.3]])
        self.assertIsNot(s, w.segment(0))
        self.assertEqual(w.nsegment, 1)
        with self.assertRaisesRegex(
                IndexError, "World: \\(segment\\) i 1 >= size 1"):
            w.segment(1)

        # Add a segment by coordinate
        s = w.add_segment(Point(3.1415, 3.1416, 3.1417), Point(7.1, 8.2, 9.3))
        self.assert_allclose(list(s),
                             [[3.1415, 3.1416, 3.1417], [7.1, 8.2, 9.3]])
        self.assert_allclose(list(w.segment(1)),
                             [[3.1415, 3.1416, 3.1417], [7.1, 8.2, 9.3]])
        self.assertIsNot(s, w.segment(1))
        self.assertEqual(w.nsegment, 2)
        with self.assertRaisesRegex(
                IndexError, "World: \\(segment\\) i 2 >= size 2"):
            w.segment(2)

        # Add many segments
        for it in range(11):
            w.add_segment(Point(3.1415 + it, 3.1416 + it, 3.1417 + it),
                          Point(7.1 + it, 8.2 + it, 9.3 + it))
            self.assertEqual(w.nsegment, 2 + it + 1)

        # Array/batch interface
        sndarr = w.segments.pack_array().ndarray
        self.assertEqual(sndarr.shape, (13, 6))
        self.assertEqual(w.nsegment, 13)

    def test_segments(self):
        x0arr = self.SimpleArray(array=np.array([1, 2, 3], dtype=self.dtype))
        y0arr = self.SimpleArray(array=np.array([4, 5, 6], dtype=self.dtype))
        z0arr = self.SimpleArray(array=np.array([7, 8, 9], dtype=self.dtype))
        x1arr = self.SimpleArray(array=np.array([-1, -2, -3],
                                                dtype=self.dtype))
        y1arr = self.SimpleArray(array=np.array([-4, -5, -6],
                                                dtype=self.dtype))
        z1arr = self.SimpleArray(array=np.array([-7, -8, -9],
                                                dtype=self.dtype))
        sp = self.SegmentPad(x0=x0arr, y0=y0arr, z0=z0arr,
                             x1=x1arr, y1=y1arr, z1=z1arr, clone=False)

        w = self.World()

        # Empty
        self.assertEqual(w.nsegment, 0)
        with self.assertRaisesRegex(
                IndexError, "World: \\(segment\\) i 0 >= size 0"):
            w.segment(0)
        # Add the SegmentPad
        w.add_segments(sp)
        self.assertEqual(w.nsegment, 3)

        s0 = w.segment(0)
        self.assert_allclose(list(s0[0]), [1, 4, 7])
        self.assert_allclose(list(s0[1]), [-1, -4, -7])
        s1 = w.segment(1)
        self.assert_allclose(list(s1[0]), [2, 5, 8])
        self.assert_allclose(list(s1[1]), [-2, -5, -8])
        s2 = w.segment(2)
        self.assert_allclose(list(s2[0]), [3, 6, 9])
        self.assert_allclose(list(s2[1]), [-3, -6, -9])


class WorldFp32TC(WorldTB, unittest.TestCase):

    def setUp(self):
        self.dtype = 'float32'
        self.SimpleArray = solvcon.SimpleArrayFloat32
        self.Point = solvcon.Point3dFp32
        self.Segment = solvcon.Segment3dFp32
        self.Bezier = solvcon.Bezier3dFp32
        self.SegmentPad = solvcon.SegmentPadFp32
        self.CurvePad = solvcon.CurvePadFp32
        self.World = solvcon.WorldFp32

    def assert_allclose(self, *args, **kw):
        if 'rtol' not in kw:
            kw['rtol'] = 1.e-7
        return super().assert_allclose(*args, **kw)

    def test_type(self):
        self.assertIs(solvcon.WorldFp32, self.World)


class WorldFp64TC(WorldTB, unittest.TestCase):

    def setUp(self):
        self.dtype = 'float64'
        self.SimpleArray = solvcon.SimpleArrayFloat64
        self.Point = solvcon.Point3dFp64
        self.Segment = solvcon.Segment3dFp64
        self.Bezier = solvcon.Bezier3dFp64
        self.SegmentPad = solvcon.SegmentPadFp64
        self.CurvePad = solvcon.CurvePadFp64
        self.World = solvcon.WorldFp64

    def assert_allclose(self, *args, **kw):
        if 'rtol' not in kw:
            kw['rtol'] = 1.e-15
        return super().assert_allclose(*args, **kw)

    def test_type(self):
        self.assertIs(solvcon.WorldFp64, self.World)


class WorldShapeTC(unittest.TestCase):
    """Shape registry: add, translate, remove, clear."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_add_triangle(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.nsegment, 3)
        self.assertEqual(self.w.shape_type_of(sid), "triangle")

    def test_add_multiple(self):
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.add_triangle(2, 2, 3, 2, 2, 3)
        self.assertEqual(self.w.nshape, 2)
        self.assertEqual(self.w.nsegment, 6)

    def test_ids_are_unique(self):
        s0 = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        s1 = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.assertNotEqual(s0, s1)

    def test_translate(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.translate_shape(sid, 10, 20)
        seg = self.w.segment(0)
        self.assertAlmostEqual(seg.x0, 10.0)
        self.assertAlmostEqual(seg.y0, 20.0)
        self.assertAlmostEqual(seg.x1, 11.0)
        self.assertAlmostEqual(seg.y1, 20.0)

    def test_translate_isolates_shapes(self):
        s0 = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.add_triangle(0, 0, 2, 0, 0, 2)
        self.w.translate_shape(s0, 10, 10)
        self.assertAlmostEqual(self.w.segment(0).x0, 10.0)
        self.assertAlmostEqual(self.w.segment(3).x0, 0.0)

    def test_remove(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.remove_shape(sid)
        self.assertEqual(self.w.nshape, 0)

    def test_remove_nonexistent_raises(self):
        with self.assertRaises(IndexError):
            self.w.remove_shape(999)

    def test_remove_dead_raises(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.remove_shape(sid)
        with self.assertRaises(ValueError):
            self.w.remove_shape(sid)

    def test_translate_dead_raises(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.remove_shape(sid)
        with self.assertRaises(ValueError):
            self.w.translate_shape(sid, 1, 1)

    def test_shape_type_of_dead_raises(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.remove_shape(sid)
        with self.assertRaises(ValueError):
            self.w.shape_type_of(sid)

    def test_clear(self):
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.add_triangle(2, 2, 3, 2, 2, 3)
        self.w.add_segment(
            s=solvcon.Segment3dFp64(
                solvcon.Point3dFp64(0, 0),
                solvcon.Point3dFp64(1, 1),
            )
        )
        self.w.clear()
        self.assertEqual(self.w.nshape, 0)
        self.assertEqual(self.w.nsegment, 0)


class WorldPrimitivesTC(unittest.TestCase):
    """Polyline and polygon primitives."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_polyline_is_open(self):
        sid = self.w.add_polyline([[0, 0], [1, 0], [1, 1]])
        # An open chain of n vertices owns n-1 segments.
        self.assertEqual(self.w.shape_type_of(sid), "polyline")
        self.assertEqual(self.w.nsegment, 2)

    def test_polygon_is_closed(self):
        sid = self.w.add_polygon([[0, 0], [2, 0], [2, 2]])
        # A closed chain of n vertices owns n segments; the last returns home.
        self.assertEqual(self.w.shape_type_of(sid), "polygon")
        self.assertEqual(self.w.nsegment, 3)
        self.assertEqual(_bbox(self.w, sid), [0, 0, 2, 2])

    def test_polyline_needs_two_vertices(self):
        with self.assertRaises(ValueError):
            self.w.add_polyline([[0, 0]])

    def test_polygon_needs_three_vertices(self):
        with self.assertRaises(ValueError):
            self.w.add_polygon([[0, 0], [1, 1]])


class WorldPolygonRingsTC(unittest.TestCase):
    """Multi-ring polygons: one outer ring plus zero or more holes."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_add_polygon_rings_basic(self):
        outer = [[0, 0], [4, 0], [4, 4], [0, 4]]
        hole = [[1, 2], [2, 2], [2, 1], [1, 1]]
        sid = self.w.add_polygon_rings([outer, hole])
        self.assertEqual(self.w.shape_type_of(sid), "polygon")
        self.assertEqual(self.w.nsegment, len(outer) + len(hole))
        rings = self.w.shape_rings(sid)
        self.assertEqual(len(rings), 2)
        self.assertEqual(rings[0]["role"], "outer")
        self.assertEqual(
            [list(v) for v in rings[0]["vertices"]], outer)
        self.assertEqual(rings[1]["role"], "hole")
        self.assertEqual(
            [list(v) for v in rings[1]["vertices"]], hole)

    def test_add_polygon_rings_needs_one_ring(self):
        with self.assertRaises(ValueError):
            self.w.add_polygon_rings([])

    def test_add_polygon_rings_needs_three_vertices_per_ring(self):
        with self.assertRaises(ValueError):
            self.w.add_polygon_rings([[[0, 0], [1, 1]]])

    def test_add_polygon_rings_rejects_clockwise_outer(self):
        outer = [[0, 4], [4, 4], [4, 0], [0, 0]]
        with self.assertRaises(ValueError):
            self.w.add_polygon_rings([outer])

    def test_add_polygon_rings_rejects_counterclockwise_hole(self):
        outer = [[0, 0], [4, 0], [4, 4], [0, 4]]
        hole = [[1, 1], [2, 1], [2, 2], [1, 2]]
        with self.assertRaises(ValueError):
            self.w.add_polygon_rings([outer, hole])

    def test_add_polygon_rings_rejects_degenerate_ring(self):
        collinear = [[0, 0], [1, 0], [2, 0]]
        with self.assertRaises(ValueError):
            self.w.add_polygon_rings([collinear])

    def test_add_polygon_delegates_to_rings(self):
        vertices = [[0, 0], [2, 0], [2, 2]]
        sid = self.w.add_polygon(vertices)
        rings = self.w.shape_rings(sid)
        self.assertEqual(len(rings), 1)
        self.assertEqual(rings[0]["role"], "outer")
        self.assertEqual(
            [list(v) for v in rings[0]["vertices"]], vertices)

    def test_add_polygon_rejects_clockwise_winding(self):
        with self.assertRaises(ValueError):
            self.w.add_polygon([[0, 2], [2, 2], [2, 0], [0, 0]])

    def test_multi_ring_polygon_translate(self):
        outer = [[0, 0], [4, 0], [4, 4], [0, 4]]
        hole = [[1, 2], [2, 2], [2, 1], [1, 1]]
        sid = self.w.add_polygon_rings([outer, hole])
        self.w.translate_shape(sid, 10, -5)
        rings = self.w.shape_rings(sid)
        self.assertEqual(
            [list(v) for v in rings[0]["vertices"]],
            [[x + 10, y - 5] for x, y in outer])
        self.assertEqual(
            [list(v) for v in rings[1]["vertices"]],
            [[x + 10, y - 5] for x, y in hole])

    def test_multi_ring_polygon_rotate(self):
        outer = [[1, 0], [0, 1], [-1, 0], [0, -1]]
        hole = [[0, -0.2], [-0.2, 0], [0, 0.2], [0.2, 0]]
        sid = self.w.add_polygon_rings([outer, hole])
        # A 90-degree rotation about the origin maps (x, y) -> (-y, x).
        self.w.rotate_shape(sid, math.pi / 2, 0, 0)
        rings = self.w.shape_rings(sid)
        for ring, expected in ((rings[0], outer), (rings[1], hole)):
            for (x, y), (ex, ey) in zip(ring["vertices"], expected):
                self.assertAlmostEqual(x, -ey)
                self.assertAlmostEqual(y, ex)

    def test_multi_ring_polygon_undo_redo(self):
        outer = [[0, 0], [4, 0], [4, 4], [0, 4]]
        hole = [[1, 2], [2, 2], [2, 1], [1, 1]]
        sid = self.w.add_polygon_rings([outer, hole])
        self.w.undo()
        self.assertFalse(self.w.shape_is_live(sid))
        self.w.redo()
        self.assertTrue(self.w.shape_is_live(sid))
        rings = self.w.shape_rings(sid)
        self.assertEqual(len(rings), 2)
        self.assertEqual(
            [list(v) for v in rings[0]["vertices"]], outer)
        self.assertEqual(
            [list(v) for v in rings[1]["vertices"]], hole)

    def test_add_polygon_rings_3d_round_trip(self):
        outer = [[0, 0, 1], [4, 0, 1], [4, 4, 1], [0, 4, 1]]
        hole = [[1, 2, 1], [2, 2, 1], [2, 1, 1], [1, 1, 1]]
        sid = self.w.add_polygon_rings([outer, hole])
        rings = self.w.shape_rings(sid)
        self.assertEqual(
            [list(v) for v in rings[0]["vertices"]], outer)
        self.assertEqual(
            [list(v) for v in rings[1]["vertices"]], hole)

    def test_add_polygon_rings_rejects_mixed_dimensionality(self):
        with self.assertRaises(ValueError):
            self.w.add_polygon_rings([[[0, 0], [1, 0, 1], [1, 1], [0, 1]]])

    def test_add_polygon_rings_skips_winding_check_for_3d(self):
        # A vertical wall in the XZ plane: every vertex has y == 0, so the
        # XY-projected shoelace area is always exactly zero regardless of
        # winding. Winding/degeneracy validation only applies to 2D rings.
        wall = [[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4]]
        sid = self.w.add_polygon_rings([wall])
        rings = self.w.shape_rings(sid)
        self.assertEqual(
            [list(v) for v in rings[0]["vertices"]], wall)


class WorldStateStampTC(unittest.TestCase):
    """The stamp that tells a reader the world has changed."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def _changed_by(self, act):
        """Return whether ``act`` moved the stamp."""
        before = self.w.state_stamp
        act()
        return self.w.state_stamp != before

    def test_every_way_of_adding_geometry_moves_it(self):
        # A reader compares the stamp instead of the geometry, so anything the
        # canvas would draw differently has to move it.
        p = solvcon.Point3dFp64
        path_segments = solvcon.SegmentPadFp64(ndim=2)
        path_segments.append(solvcon.Segment3dFp64(p(0, 0, 0), p(1, 0, 0)))
        path_curves = solvcon.CurvePadFp64(ndim=2)
        path_curves.append(p0=p(1, 0, 0), p1=p(1, 1, 0), p2=p(0, 1, 0),
                           p3=p(0, 0, 0))
        for name, act in (
                ("point", lambda: self.w.add_point(0, 0, 0)),
                ("segment", lambda: self.w.add_segment(
                    solvcon.Point3dFp64(0, 0, 0),
                    solvcon.Point3dFp64(1, 1, 0))),
                ("bezier", lambda: self.w.add_bezier(
                    solvcon.Point3dFp64(0, 0, 0),
                    solvcon.Point3dFp64(1, 0, 0),
                    solvcon.Point3dFp64(1, 1, 0),
                    solvcon.Point3dFp64(0, 1, 0))),
                ("line", lambda: self.w.add_line(0, 0, 1, 1)),
                ("triangle", lambda: self.w.add_triangle(0, 0, 1, 0, 0, 1)),
                ("rectangle", lambda: self.w.add_rectangle(0, 0, 1, 1)),
                ("ellipse", lambda: self.w.add_ellipse(0, 0, 2, 1)),
                ("circle", lambda: self.w.add_circle(0, 0, 1)),
                ("polyline", lambda: self.w.add_polyline([[0, 0], [1, 1]])),
                ("polygon", lambda: self.w.add_polygon(
                    [[0, 0], [1, 0], [1, 1]])),
                ("path", lambda: self.w.add_path(segments=path_segments,
                                                 curves=path_curves))):
            with self.subTest(name=name):
                self.assertTrue(self._changed_by(act))

    def test_moving_and_removing_a_shape_moves_it(self):
        sid = self.w.add_rectangle(0, 0, 2, 1)
        self.assertTrue(self._changed_by(
            lambda: self.w.translate_shape(sid, 1, 1)))
        self.assertTrue(self._changed_by(
            lambda: self.w.rotate_shape(sid, 0.5 * math.pi, 0, 0)))
        self.assertTrue(self._changed_by(lambda: self.w.remove_shape(sid)))

    def test_undo_and_redo_move_it(self):
        # They change what is drawn as much as the edit they replay, and a
        # reader that missed them would show a world that no longer exists.
        sid = self.w.add_circle(0, 0, 1)
        self.w.translate_shape(sid, 3, 0)
        self.assertTrue(self._changed_by(self.w.undo))
        self.assertTrue(self._changed_by(self.w.redo))
        self.assertTrue(self._changed_by(self.w.clear))

    def test_reading_the_world_leaves_it_alone(self):
        # Only edits move the stamp; a query that moved it would have every
        # reader redrawing on its own reads.
        sid = self.w.add_circle(0, 0, 1)
        before = self.w.state_stamp
        self.w.describe_state()
        self.w.shape_bbox(sid)
        self.w.shape_obb(sid)
        self.w.pick_shape(0, 0, 0.1)
        self.w.shape_is_live(sid)
        self.assertEqual(self.w.state_stamp, before)

    def test_reaching_past_the_world_into_its_pads_is_not_seen(self):
        # The stamp covers what goes through the world. A caller that writes
        # into the pads it hands out moves geometry behind its back, which is
        # what the accessors' own documentation warns of.
        self.w.add_segment(solvcon.Point3dFp64(0, 0, 0),
                           solvcon.Point3dFp64(1, 1, 0))
        before = self.w.state_stamp
        self.w.segments.set_at(0, 5.0, 5.0, 6.0, 6.0)
        self.assertEqual(self.w.state_stamp, before)

    def test_an_edit_that_changes_nothing_leaves_it_alone(self):
        # A drag's first event often lands on the press point, and the world
        # takes that as no move at all.
        sid = self.w.add_rectangle(0, 0, 2, 1)
        before = self.w.state_stamp
        self.w.translate_shape(sid, 0, 0)
        self.assertEqual(self.w.state_stamp, before)


class WorldUndoRedoTC(unittest.TestCase):
    """Undo and redo of shape creation."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_empty_world(self):
        self.assertFalse(self.w.can_undo)
        self.assertFalse(self.w.can_redo)
        # Undo/redo on an empty world are harmless no-ops.
        self.w.undo()
        self.w.redo()
        self.assertEqual(self.w.nshape, 0)

    def test_undo_removes_last_shape(self):
        self.w.add_circle(0, 0, 5)
        self.assertTrue(self.w.can_undo)
        self.assertFalse(self.w.can_redo)
        self.w.undo()
        self.assertEqual(self.w.nshape, 0)
        self.assertFalse(self.w.can_undo)
        self.assertTrue(self.w.can_redo)

    def test_redo_restores_shape(self):
        sid = self.w.add_circle(0, 0, 5)
        self.w.undo()
        self.w.redo()
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.shape_type_of(sid), "circle")
        self.assertTrue(self.w.can_undo)
        self.assertFalse(self.w.can_redo)

    def test_undo_redo_order(self):
        s0 = self.w.add_circle(0, 0, 1)
        s1 = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.undo()
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.shape_type_of(s0), "circle")
        with self.assertRaises(ValueError):
            self.w.shape_type_of(s1)
        self.w.undo()
        self.assertEqual(self.w.nshape, 0)

    def test_redo_restores_in_reverse(self):
        self.w.add_circle(0, 0, 1)
        self.w.add_square(0, 0, 2)
        self.w.undo()
        self.w.undo()
        self.w.redo()
        self.assertEqual(self.w.nshape, 1)
        self.w.redo()
        self.assertEqual(self.w.nshape, 2)

    def test_new_shape_clears_redo(self):
        self.w.add_circle(0, 0, 1)
        self.w.undo()
        self.assertTrue(self.w.can_redo)
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        # A fresh creation discards the redo history.
        self.assertFalse(self.w.can_redo)
        self.w.redo()
        self.assertEqual(self.w.nshape, 1)

    def test_undone_shape_not_visible(self):
        self.w.add_circle(0, 0, 1)
        self.w.undo()
        self.assertEqual(len(self.w.query_visible(-10, -10, 10, 10)), 0)
        self.w.redo()
        self.assertEqual(len(self.w.query_visible(-10, -10, 10, 10)), 1)

    def test_clear_resets_history(self):
        self.w.add_circle(0, 0, 1)
        self.w.undo()
        self.w.clear()
        self.assertFalse(self.w.can_undo)
        self.assertFalse(self.w.can_redo)


class WorldUndoRedoEditsTC(unittest.TestCase):
    """Undo and redo of edits beyond creation: a go-through that move, rotate,
    delete, and compound (drag) gestures undo and redo without raising."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_edits_undo_redo_run_through(self):
        a = self.w.add_rectangle(-2, -1, 2, 1)
        b = self.w.add_circle(5, 5, 1)
        self.w.translate_shape(a, 3, 0)
        self.w.rotate_shape(a, math.pi / 2, 0, 0)
        self.w.remove_shape(b)
        self.assertEqual(self.w.nshape, 1)
        # A drag's many incremental moves collapse into one undo step: the
        # single undo below reverts both translates yet keeps the shape.
        self.w.begin_operation()
        self.w.translate_shape(a, 1, 0)
        self.w.translate_shape(a, 1, 0)
        self.w.end_operation()
        moved_x0 = self.w.segment(0).x0
        self.w.undo()
        self.assertNotAlmostEqual(self.w.segment(0).x0, moved_x0)
        self.assertEqual(self.w.nshape, 1)
        # Unwind every remaining change, then replay them all.
        while self.w.can_undo:
            self.w.undo()
        self.assertEqual(self.w.nshape, 0)
        while self.w.can_redo:
            self.w.redo()
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.shape_type_of(a), "rectangle")


class WorldViewportTC(unittest.TestCase):
    """R-tree spatial index and viewport query."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_all_visible(self):
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.add_triangle(2, 2, 3, 2, 2, 3)
        ids = self.w.query_visible(-1, -1, 10, 10)
        self.assertEqual(len(ids), 2)

    def test_partial_visible(self):
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.add_triangle(100, 100, 101, 100, 100, 101)
        ids = self.w.query_visible(-1, -1, 2, 2)
        self.assertEqual(len(ids), 1)

    def test_none_visible(self):
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.assertEqual(len(self.w.query_visible(50, 50, 60, 60)), 0)

    def test_visible_after_translate(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.translate_shape(sid, 200, 200)
        self.assertEqual(len(self.w.query_visible(-1, -1, 2, 2)), 0)
        self.assertEqual(
            len(self.w.query_visible(199, 199, 202, 202)), 1)

    def test_visible_after_remove(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        self.w.remove_shape(sid)
        self.assertEqual(len(self.w.query_visible(-1, -1, 10, 10)), 0)


class WorldRotateTC(unittest.TestCase):
    """rotate_shape: go-through that rotation runs without raising."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_rotate_runs(self):
        sid = self.w.add_rectangle(-2, -1, 2, 1)
        self.w.rotate_shape(sid, math.pi / 2, 0, 0)
        self.assertTrue(self.w.shape_is_live(sid))

    def test_rotate_dead_raises(self):
        sid = self.w.add_line(0, 0, 1, 0)
        self.w.remove_shape(sid)
        with self.assertRaises(ValueError):
            self.w.rotate_shape(sid, 1.0, 0, 0)


class WorldPickTC(unittest.TestCase):
    """pick_shape: go-through that hit-testing runs."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_pick_runs(self):
        sid = self.w.add_rectangle(0, 0, 4, 4)
        self.assertEqual(self.w.pick_shape(2, 2, 0.1), sid)

    def test_pick_empty_world_returns_minus_one(self):
        self.assertEqual(self.w.pick_shape(0, 0, 1.0), -1)


class WorldShapeAccessorTC(unittest.TestCase):
    """shape_is_live, shape_bbox, shape_handle, shape_obb: go-through that
    each accessor runs and returns a sensibly-shaped result."""

    def setUp(self):
        self.w = solvcon.WorldFp64()
        self.sid = self.w.add_rectangle(-2, -1, 2, 1)

    def test_accessors_run(self):
        self.assertTrue(self.w.shape_is_live(self.sid))
        self.assertIsInstance(self.w.shape_bbox(self.sid),
                              solvcon.BoundBox3dFp64)
        self.assertIsInstance(self.w.shape_handle(self.sid),
                              solvcon.Point3dFp64)
        self.assertIsInstance(self.w.shape_obb(self.sid),
                              solvcon.OrientedBoundBox3dFp64)

    def test_obb_corners_are_world_points(self):
        # Corners run top-left, top-right, bottom-right, bottom-left, and the
        # handle sits on the top-left one.
        obb = self.w.shape_obb(self.sid)
        corners = [(p.x, p.y, p.z) for p in obb.corners()]
        self.assertEqual(corners,
                         [(-2, 1, 0), (2, 1, 0), (2, -1, 0), (-2, -1, 0)])
        handle = self.w.shape_handle(self.sid)
        self.assertEqual((handle.x, handle.y, handle.z), (-2, 1, 0))

    def test_dead_shape_not_live(self):
        self.w.remove_shape(self.sid)
        self.assertFalse(self.w.shape_is_live(self.sid))


class OrientedBoundBox3dTB:
    """OrientedBoundBox3d: a box that turns with the shape it wraps."""

    def _box(self):
        # 4 wide and 2 tall, centered on (1, 2).
        return self.Obb(self.BoundBox(-1, 1, 0, 3, 3, 0))

    @staticmethod
    def _corners(obb):
        return [(p.x, p.y) for p in obb.corners()]

    def test_seeded_from_an_axis_aligned_box(self):
        obb = self._box()
        self.assertEqual(self._corners(obb),
                         [(-1, 3), (3, 3), (3, 1), (-1, 1)])
        self.assertEqual((obb.center.x, obb.center.y), (1, 2))
        self.assertEqual((obb.ux, obb.uy), (1, 0))
        self.assertEqual((obb.width, obb.height), (4, 2))
        self.assertEqual((obb.half_width, obb.half_height), (2, 1))
        corner = obb.corner(0)
        self.assertEqual((corner.x, corner.y), (-1, 3))
        with self.assertRaises(IndexError):
            obb.corner(4)

    def test_translate_moves_the_center_only(self):
        obb = self._box()
        obb.translate(2, -1)
        self.assertEqual((obb.center.x, obb.center.y), (3, 1))
        self.assertEqual((obb.ux, obb.uy), (1, 0))
        self.assertEqual((obb.width, obb.height), (4, 2))
        self.assertEqual(self._corners(obb)[0], (1, 2))

    def test_rotate_turns_about_the_pivot(self):
        obb = self._box()
        obb.rotate(math.pi / 2, 1, 0)
        expected = [(obb.center.x, -1), (obb.center.y, 0),
                    (obb.ux, 0), (obb.uy, 1)]
        # The top-left corner (-1, 3) turns a quarter about (1, 0).
        corner = obb.corner(0)
        expected += [(corner.x, -2), (corner.y, -2)]
        for got, want in expected:
            self.assertAlmostEqual(got, want, places=self.places)
        self.assertEqual((obb.width, obb.height), (4, 2))

    def test_a_full_turn_in_small_steps_comes_back(self):
        # Each step rotates the axis and renormalizes it, so the box does not
        # drift off a rectangle however many steps it takes.
        obb = self._box()
        for _ in range(360):
            obb.rotate(math.pi / 180, 0, 0)
        self.assertAlmostEqual(math.hypot(obb.ux, obb.uy), 1,
                               places=self.places)
        self.assertEqual((obb.width, obb.height), (4, 2))
        for got, want in zip(self._corners(obb), self._corners(self._box())):
            self.assertAlmostEqual(got[0], want[0], places=self.places)
            self.assertAlmostEqual(got[1], want[1], places=self.places)

    def test_constructor_normalizes_the_axis(self):
        obb = self.Obb(self.Point(1, 2, 0), 3, 4, 2, 1)
        self.assertAlmostEqual(obb.ux, 0.6, places=self.places)
        self.assertAlmostEqual(obb.uy, 0.8, places=self.places)
        self.assertEqual((obb.width, obb.height), (4, 2))
        with self.assertRaises(ValueError):
            self.Obb(self.Point(0, 0, 0), 0, 0, 1, 1)
        with self.assertRaises(ValueError):
            self.Obb(self.Point(0, 0, 0), 1, 0, -1, 1)

    def test_aabb_spans_a_turned_box(self):
        obb = self._box()
        obb.rotate(math.pi / 6, 1, 2)
        box = obb.aabb()
        xs, ys = zip(*self._corners(obb))
        for got, want in ((box.min_x, min(xs)), (box.max_x, max(xs)),
                          (box.min_y, min(ys)), (box.max_y, max(ys))):
            self.assertAlmostEqual(got, want, places=self.places)

    def test_a_world_hands_out_a_copy(self):
        w = self.World()
        sid = w.add_rectangle(-1, 1, 3, 3)
        obb = w.shape_obb(sid)
        self.assertIsInstance(obb, self.Obb)
        obb.translate(5, 5)
        self.assertEqual(w.shape_obb(sid).center.x, 1)


class OrientedBoundBox3dFp32TC(OrientedBoundBox3dTB, unittest.TestCase):

    Obb = solvcon.OrientedBoundBox3dFp32
    BoundBox = solvcon.BoundBox3dFp32
    Point = solvcon.Point3dFp32
    World = solvcon.WorldFp32
    places = 3


class OrientedBoundBox3dFp64TC(OrientedBoundBox3dTB, unittest.TestCase):

    Obb = solvcon.OrientedBoundBox3dFp64
    BoundBox = solvcon.BoundBox3dFp64
    Point = solvcon.Point3dFp64
    World = solvcon.WorldFp64
    places = 9


class WorldLineTC(unittest.TestCase):
    """add_line: one segment per shape."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_add_line(self):
        sid = self.w.add_line(0, 0, 3, 4)
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.nsegment, 1)
        self.assertEqual(self.w.shape_type_of(sid), "line")
        seg = self.w.segment(0)
        self.assertAlmostEqual(seg.x0, 0.0)
        self.assertAlmostEqual(seg.y0, 0.0)
        self.assertAlmostEqual(seg.x1, 3.0)
        self.assertAlmostEqual(seg.y1, 4.0)

    def test_translate_line(self):
        sid = self.w.add_line(0, 0, 1, 1)
        self.w.translate_shape(sid, 10, 20)
        seg = self.w.segment(0)
        self.assertAlmostEqual(seg.x0, 10.0)
        self.assertAlmostEqual(seg.y0, 20.0)
        self.assertAlmostEqual(seg.x1, 11.0)
        self.assertAlmostEqual(seg.y1, 21.0)

    def test_line_visible(self):
        self.w.add_line(0, 0, 1, 1)
        self.w.add_line(100, 100, 101, 101)
        self.assertEqual(len(self.w.query_visible(-1, -1, 2, 2)), 1)


class WorldRectangleTC(unittest.TestCase):
    """add_rectangle and specialized add_square."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_add_rectangle(self):
        sid = self.w.add_rectangle(0, 0, 4, 2)
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.nsegment, 4)
        self.assertEqual(self.w.shape_type_of(sid), "rectangle")

    def test_rectangle_is_closed(self):
        self.w.add_rectangle(0, 0, 4, 2)
        # Segments form a closed loop: each endpoint shared with neighbour.
        segs = [self.w.segment(i) for i in range(4)]
        for cur, nxt in zip(segs, segs[1:] + segs[:1]):
            self.assertAlmostEqual(cur.x1, nxt.x0)
            self.assertAlmostEqual(cur.y1, nxt.y0)

    def test_add_square(self):
        sid = self.w.add_square(1, 1, 3)
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.nsegment, 4)
        self.assertEqual(self.w.shape_type_of(sid), "square")

    def test_translate_rectangle(self):
        sid = self.w.add_rectangle(0, 0, 4, 2)
        self.w.translate_shape(sid, 10, 20)
        seg = self.w.segment(0)
        self.assertAlmostEqual(seg.x0, 10.0)
        self.assertAlmostEqual(seg.y0, 20.0)
        self.assertAlmostEqual(seg.x1, 14.0)
        self.assertAlmostEqual(seg.y1, 20.0)

    def test_rectangle_visible(self):
        self.w.add_rectangle(0, 0, 1, 1)
        self.w.add_rectangle(100, 100, 101, 101)
        self.assertEqual(len(self.w.query_visible(-1, -1, 2, 2)), 1)


class WorldEllipseTC(unittest.TestCase):
    """add_ellipse and specialized add_circle."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_add_ellipse(self):
        sid = self.w.add_ellipse(0, 0, 2, 1)
        self.assertEqual(self.w.nshape, 1)
        # Ellipse owns 4 cubic Beziers (one per quadrant) and no segments.
        self.assertEqual(self.w.nbezier, 4)
        self.assertEqual(self.w.nsegment, 0)
        self.assertEqual(self.w.shape_type_of(sid), "ellipse")

    def test_add_circle(self):
        sid = self.w.add_circle(0, 0, 5)
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.nbezier, 4)
        self.assertEqual(self.w.nsegment, 0)
        self.assertEqual(self.w.shape_type_of(sid), "circle")

    def test_ellipse_is_closed(self):
        # Each quadrant's p3 must match the next quadrant's p0.
        self.w.add_ellipse(0, 0, 3, 2)
        for i in range(4):
            cur = self.w.bezier(i)
            nxt = self.w.bezier((i + 1) % 4)
            self.assertAlmostEqual(cur[3][0], nxt[0][0])
            self.assertAlmostEqual(cur[3][1], nxt[0][1])

    def test_ellipse_anchor_points(self):
        # The 4 anchor points (p0 of each quadrant) sit at the ellipse's
        # compass points.
        cx, cy, rx, ry = 5.0, -3.0, 4.0, 2.0
        self.w.add_ellipse(cx, cy, rx, ry)
        anchors = [list(self.w.bezier(i)[0]) for i in range(4)]
        expected = [
            [cx + rx, cy, 0],
            [cx, cy + ry, 0],
            [cx - rx, cy, 0],
            [cx, cy - ry, 0],
        ]
        for got, want in zip(anchors, expected):
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=12)

    def test_translate_circle(self):
        sid = self.w.add_circle(0, 0, 1)
        self.w.translate_shape(sid, 10, 0)
        # Translated center is (10, 0); every control point should shift.
        b0 = self.w.bezier(0)
        self.assertAlmostEqual(b0[0][0], 11.0)
        self.assertAlmostEqual(b0[0][1], 0.0)
        b2 = self.w.bezier(2)
        self.assertAlmostEqual(b2[0][0], 9.0)
        self.assertAlmostEqual(b2[0][1], 0.0)

    def test_circle_is_ellipse_with_equal_radii(self):
        w2 = solvcon.WorldFp64()
        self.w.add_circle(1, 2, 3)
        w2.add_ellipse(1, 2, 3, 3)
        for i in range(4):
            a = self.w.bezier(i)
            b = w2.bezier(i)
            for j in range(4):
                for k in range(3):
                    self.assertAlmostEqual(a[j][k], b[j][k], places=12)

    def test_circle_visible(self):
        self.w.add_circle(0, 0, 1)
        self.w.add_circle(100, 100, 1)
        self.assertEqual(len(self.w.query_visible(-2, -2, 2, 2)), 1)

    def test_ellipse_visible_after_translate(self):
        sid = self.w.add_ellipse(0, 0, 1, 1)
        self.w.translate_shape(sid, 200, 200)
        self.assertEqual(len(self.w.query_visible(-2, -2, 2, 2)), 0)
        self.assertEqual(len(self.w.query_visible(198, 198, 202, 202)), 1)

    def test_remove_ellipse(self):
        sid = self.w.add_ellipse(0, 0, 1, 1)
        self.w.remove_shape(sid)
        self.assertEqual(self.w.nshape, 0)
        self.assertEqual(len(self.w.query_visible(-2, -2, 2, 2)), 0)


class WorldBezierShapeTC(unittest.TestCase):
    """add_bezier_shape: one cubic Bezier per shape (curve counterpart of
    add_line). The bare add_bezier leaves the curve owned by no shape."""

    def setUp(self):
        self.w = solvcon.WorldFp64()
        self.Point = solvcon.Point3dFp64
        self.Bezier = solvcon.Bezier3dFp64

    def test_add_bezier_shape(self):
        p = self.Point
        sid = self.w.add_bezier_shape(p(0, 0, 0), p(1, 0, 0),
                                      p(2, 1, 0), p(3, 1, 0))
        self.assertEqual(self.w.nshape, 1)
        # The shape owns one cubic Bezier and no segments.
        self.assertEqual(self.w.nbezier, 1)
        self.assertEqual(self.w.nsegment, 0)
        self.assertEqual(self.w.shape_type_of(sid), "bezier")

    def test_add_bezier_shape_from_bezier(self):
        p = self.Point
        b = self.Bezier(p0=p(0, 0, 0), p1=p(1, 0, 0),
                        p2=p(2, 1, 0), p3=p(3, 1, 0))
        sid = self.w.add_bezier_shape(b=b)
        self.assertEqual(self.w.shape_type_of(sid), "bezier")
        self.assertEqual(self.w.nbezier, 1)

    def test_bare_bezier_is_not_a_shape(self):
        p = self.Point
        self.w.add_bezier(p(0, 0, 0), p(1, 0, 0), p(2, 1, 0), p(3, 1, 0))
        self.assertEqual(self.w.nshape, 0)
        self.assertEqual(self.w.nbezier, 1)

    def test_translate_bezier_shape(self):
        p = self.Point
        sid = self.w.add_bezier_shape(p(0, 0, 0), p(1, 0, 0),
                                      p(2, 1, 0), p(3, 1, 0))
        self.w.translate_shape(sid, 10, 20)
        b = self.w.bezier(0)
        self.assertAlmostEqual(b[0][0], 10.0)
        self.assertAlmostEqual(b[0][1], 20.0)
        self.assertAlmostEqual(b[3][0], 13.0)
        self.assertAlmostEqual(b[3][1], 21.0)

    def test_bezier_shape_visible(self):
        p = self.Point
        self.w.add_bezier_shape(p(0, 0, 0), p(1, 0, 0),
                                p(2, 1, 0), p(3, 1, 0))
        self.w.add_bezier_shape(p(100, 100, 0), p(101, 100, 0),
                                p(102, 101, 0), p(103, 101, 0))
        self.assertEqual(len(self.w.query_visible(-1, -1, 5, 5)), 1)

    def test_remove_bezier_shape(self):
        p = self.Point
        sid = self.w.add_bezier_shape(p(0, 0, 0), p(1, 0, 0),
                                      p(2, 1, 0), p(3, 1, 0))
        self.w.remove_shape(sid)
        self.assertEqual(self.w.nshape, 0)
        self.assertEqual(len(self.w.query_visible(-1, -1, 5, 5)), 0)


class WorldPathTC(unittest.TestCase):
    """add_path: one shape owning both straight segments and cubic Beziers,
    as an SVG <path> produces."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    @staticmethod
    def _segments(ndim=2):
        p = solvcon.Point3dFp64
        pad = solvcon.SegmentPadFp64(ndim=ndim)
        pad.append(solvcon.Segment3dFp64(p(0, 0, 0), p(2, 0, 0)))
        pad.append(solvcon.Segment3dFp64(p(2, 0, 0), p(2, 1, 0)))
        return pad

    @staticmethod
    def _curves(ndim=2):
        p = solvcon.Point3dFp64
        pad = solvcon.CurvePadFp64(ndim=ndim)
        pad.append(p0=p(2, 1, 0), p1=p(2, 3, 0), p2=p(0, 3, 0),
                   p3=p(0, 0, 0))
        return pad

    def _add_a_path(self, ndim=2):
        return self.w.add_path(segments=self._segments(ndim),
                               curves=self._curves(ndim))

    def test_add_path(self):
        sid = self._add_a_path()
        self.assertEqual(self.w.shape_type_of(sid), "path")
        self.assertEqual(self.w.nshape, 1)
        self.assertEqual(self.w.nsegment, 2)
        self.assertEqual(self.w.nbezier, 1)
        s = self.w.segment(1)
        self.assertEqual((s.x0, s.y0, s.x1, s.y1), (2, 0, 2, 1))
        b = self.w.bezier(0)
        self.assertEqual((b[1][0], b[1][1]), (2, 3))

    def test_accepts_3d_pads(self):
        sid = self._add_a_path(ndim=3)
        self.assertEqual(self.w.shape_type_of(sid), "path")

    def test_both_pads_are_required(self):
        with self.assertRaises(TypeError):
            self.w.add_path(segments=self._segments())
        with self.assertRaises(TypeError):
            self.w.add_path(curves=self._curves())
        self.assertEqual(self.w.nshape, 0)

    def test_segments_or_curves_only(self):
        # It is needed to pass an empty CurvePad if a path has only segments.
        empty_cpad = solvcon.CurvePadFp64(ndim=2)
        sid = self.w.add_path(segments=self._segments(), curves=empty_cpad)
        self.assertEqual(self.w.shape_type_of(sid), "path")

        # It is needed to pass an empty SegmentPad if a path has only curves.
        empty_spad = solvcon.SegmentPadFp64(ndim=2)
        sid = self.w.add_path(segments=empty_spad, curves=self._curves())
        self.assertEqual(self.w.shape_type_of(sid), "path")
        self.assertEqual(self.w.nshape, 2)

    def test_empty_path_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one segment"):
            self.w.add_path(segments=solvcon.SegmentPadFp64(ndim=2),
                            curves=solvcon.CurvePadFp64(ndim=2))
        self.assertEqual(self.w.nshape, 0)

    def test_bbox_spans_segments_and_curve_controls(self):
        sid = self._add_a_path()
        self.assertEqual(_bbox(self.w, sid), [0, 0, 2, 3])

    def test_translate_moves_segments_and_curves(self):
        sid = self._add_a_path()
        self.w.translate_shape(sid, 10, 20)
        s = self.w.segment(0)
        self.assertEqual((s.x0, s.y0), (10, 20))
        b = self.w.bezier(0)
        self.assertEqual((b[3][0], b[3][1]), (10, 20))

    def test_undo_and_redo(self):
        sid = self._add_a_path()
        self.w.undo()
        self.assertFalse(self.w.shape_is_live(sid))
        self.w.redo()
        self.assertEqual(self.w.shape_type_of(sid), "path")

    def test_describe_state(self):
        sid = self._add_a_path()
        state = json.loads(self.w.describe_state())
        self.assertEqual(len(state["shapes"]), 1)
        shape = state["shapes"][0]
        self.assertEqual(shape["id"], sid)
        self.assertEqual(shape["type"], "path")
        self.assertEqual(shape["segments"], [[0, 0, 2, 0], [2, 0, 2, 1]])
        self.assertEqual(len(shape["curves"]), 1)
        self.assertEqual(state["segments"], [])
        self.assertEqual(state["curves"], [])


PT = solvcon.PointType


def _pad_from_arrays(index, type_):
    return solvcon.ShapePointRefPad(
        index=solvcon.SimpleArrayUint32(
            array=np.array(index, dtype='uint32')),
        type=solvcon.SimpleArrayUint8(array=np.array(type_, dtype='uint8')))


class ShapePointRefPadTC(unittest.TestCase):

    def test_append_and_get(self):
        pad = solvcon.ShapePointRefPad()
        self.assertEqual(len(pad), 0)
        pad.append(index=2, type=PT.B3CURVE_P3)
        pad.append(5, PT.SEGMENT_P1)
        self.assertEqual(len(pad), 2)
        self.assertEqual(pad.get_at(0), (2, PT.B3CURVE_P3))
        self.assertEqual(pad.get_at(1), (5, PT.SEGMENT_P1))
        with self.assertRaises(IndexError):
            pad.get_at(2)

        pad.clear()
        self.assertEqual(len(pad), 0)

    def test_zero_filled(self):
        pad = solvcon.ShapePointRefPad(3)
        self.assertEqual(len(pad), 3)
        for i in range(3):
            self.assertEqual(pad.get_at(i), (0, PT.SEGMENT_P0))

    def test_field_arrays(self):
        pad = solvcon.ShapePointRefPad()
        pad.append(2, PT.B3CURVE_P3)
        pad.append(5, PT.SEGMENT_P1)
        self.assertEqual(list(pad.index.ndarray), [2, 5])
        self.assertEqual(list(pad.type.ndarray),
                         [int(PT.B3CURVE_P3), int(PT.SEGMENT_P1)])

    def test_construct_from_arrays(self):
        pad = _pad_from_arrays([2, 5],
                               [int(PT.B3CURVE_P3), int(PT.SEGMENT_P1)])
        self.assertEqual(pad.get_at(0), (2, PT.B3CURVE_P3))
        self.assertEqual(pad.get_at(1), (5, PT.SEGMENT_P1))

        with self.assertRaises(ValueError):
            _pad_from_arrays([2, 5], [int(PT.B3CURVE_P3)])


def _refs(*pairs):
    pad = solvcon.ShapePointRefPad()
    for index, type_ in pairs:
        pad.append(index, type_)
    return pad


class WorldMovePointsTC(unittest.TestCase):
    """move_shape_points: reshape a path by moving some of its control
    points, as node editing does."""

    # The segment end and the curve start meeting at (2, 1).
    SHARED_NODE = _refs((1, PT.SEGMENT_P1), (0, PT.B3CURVE_P0))

    def setUp(self):
        self.w = solvcon.WorldFp64()
        self.sid = self.w.add_path(segments=WorldPathTC._segments(),
                                   curves=WorldPathTC._curves())

    def _geometry(self):
        segs = [self.w.segment(i) for i in range(self.w.nsegment)]
        b = self.w.bezier(0)
        return ([(s.x0, s.y0, s.x1, s.y1) for s in segs],
                [(b[i][0], b[i][1]) for i in range(4)])

    def test_moves_only_the_referenced_points(self):
        self.w.move_shape_points(self.sid, self.SHARED_NODE, 1, 0.5)
        segs, curve = self._geometry()
        self.assertEqual(segs, [(0, 0, 2, 0), (2, 0, 3, 1.5)])
        self.assertEqual(curve, [(3, 1.5), (2, 3), (0, 3), (0, 0)])

    def test_a_drag_undoes_and_redoes_as_one_step(self):
        before = self._geometry()
        self.w.begin_operation()
        for _ in range(3):
            self.w.move_shape_points(self.sid, self.SHARED_NODE, 1, 0)
        self.w.end_operation()
        after = self._geometry()
        self.assertEqual(after[0][1], (2, 0, 5, 1))

        self.w.undo()
        self.assertEqual(self._geometry(), before)
        self.assertTrue(self.w.shape_is_live(self.sid))
        self.w.redo()
        self.assertEqual(self._geometry(), after)

    def test_a_zero_move_records_nothing(self):
        self.w.move_shape_points(self.sid, self.SHARED_NODE, 0, 0)
        self.w.move_shape_points(self.sid, _refs(), 1, 1)
        # The only undo step left is the creation of the path.
        self.w.undo()
        self.assertFalse(self.w.shape_is_live(self.sid))

    def test_a_bad_reference_raises_and_moves_nothing(self):
        before = self._geometry()
        with self.assertRaises(IndexError):
            self.w.move_shape_points(
                self.sid, _refs((0, PT.B3CURVE_P0), (5, PT.SEGMENT_P0)), 1, 1)
        # A type byte outside PointType can only come in through raw arrays.
        with self.assertRaises(IndexError):
            self.w.move_shape_points(
                self.sid, _pad_from_arrays([0], [6]), 1, 1)
        self.assertEqual(self._geometry(), before)

    def test_bbox_and_index_follow_the_points(self):
        self.w.move_shape_points(
            self.sid, _refs((0, PT.B3CURVE_P1), (0, PT.B3CURVE_P2)), 0, 5)
        self.assertEqual(_bbox(self.w, self.sid), [0, 0, 2, 8])
        self.assertIn(self.sid, self.w.query_visible(0.5, 7.5, 1.5, 8.5))

    def test_oriented_box_keeps_its_rotation(self):
        def angle():
            obb = self.w.shape_obb(self.sid)
            return math.atan2(obb.uy, obb.ux)

        self.w.rotate_shape(self.sid, math.pi / 6, 0, 0)
        before = angle()
        self.w.move_shape_points(self.sid, _refs((0, PT.B3CURVE_P1)), -2, 3)
        self.assertAlmostEqual(angle(), before)
        self.assertAlmostEqual(angle(), math.pi / 6)

    def test_a_collapsed_box_keeps_its_rotation(self):
        # A turned line squeezed to a point has no width left to read its
        # axis from, yet its box still knows the turn once the line regrows.
        w = solvcon.WorldFp64()
        sid = w.add_line(0, 0, 2, 0)
        w.rotate_shape(sid, math.pi / 2, 0, 0)
        end = _refs((0, PT.SEGMENT_P1))
        seg = w.segment(0)
        w.move_shape_points(sid, end, -seg.x1, -seg.y1)
        self.assertEqual(w.shape_obb(sid).width, 0)
        w.move_shape_points(sid, end, 0, 3)
        obb = w.shape_obb(sid)
        self.assertAlmostEqual(math.atan2(obb.uy, obb.ux), math.pi / 2)
        self.assertAlmostEqual(obb.width, 3)
        self.assertAlmostEqual(obb.height, 0)

    def test_a_dead_shape_raises(self):
        self.w.remove_shape(self.sid)
        with self.assertRaises(ValueError):
            self.w.move_shape_points(self.sid, self.SHARED_NODE, 1, 1)


class WorldMovePointsRetypeTC(unittest.TestCase):
    """move_shape_points on a shape whose type fixes its geometry: the
    shape takes the general type its new geometry still fits."""

    # The corner (2, 1) of add_rectangle(0, 0, 2, 1), where its second
    # segment ends and its third begins.
    CORNER = _refs((1, PT.SEGMENT_P1), (2, PT.SEGMENT_P0))

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def _corners(self, sid):
        return [list(v) for v in self.w.shape_rings(sid)[0]["vertices"]]

    def test_a_rectangle_becomes_a_polygon(self):
        sid = self.w.add_rectangle(0, 0, 2, 1)
        self.w.move_shape_points(sid, self.CORNER, 1, 1)
        self.assertEqual(self.w.shape_type_of(sid), "polygon")
        rings = self.w.shape_rings(sid)
        self.assertEqual(len(rings), 1)
        self.assertEqual(rings[0]["role"], "outer")
        self.assertEqual(self._corners(sid),
                         [[0, 0], [2, 0], [3, 2], [0, 1]])

    def test_a_square_becomes_a_polygon(self):
        sid = self.w.add_square(0, 0, 1)
        self.w.move_shape_points(sid, _refs((0, PT.SEGMENT_P0)), 1, 0)
        self.assertEqual(self.w.shape_type_of(sid), "polygon")

    def test_an_ellipse_and_a_circle_become_paths(self):
        for sid in (self.w.add_ellipse(0, 0, 2, 1),
                    self.w.add_circle(5, 0, 1)):
            self.w.move_shape_points(sid, _refs((0, PT.B3CURVE_P1)), 0, 1)
            self.assertEqual(self.w.shape_type_of(sid), "path")

    def test_other_types_keep_their_type(self):
        shapes = {
            "line": self.w.add_line(0, 0, 1, 0),
            "polyline": self.w.add_polyline([[0, 0], [1, 0], [1, 1]]),
            "polygon": self.w.add_polygon([[0, 0], [1, 0], [1, 1]]),
            "triangle": self.w.add_triangle(0, 0, 1, 0, 0, 1),
        }
        for name, sid in shapes.items():
            self.w.move_shape_points(sid, _refs((0, PT.SEGMENT_P0)), 1, 1)
            self.assertEqual(self.w.shape_type_of(sid), name)

    def test_undo_restores_the_type_and_redo_retypes(self):
        sid = self.w.add_rectangle(0, 0, 2, 1)
        before = self._corners_of_segments()
        self.w.begin_operation()
        for _ in range(3):
            self.w.move_shape_points(sid, self.CORNER, 1, 0)
        self.w.end_operation()
        after = self._corners_of_segments()

        self.w.undo()
        self.assertEqual(self.w.shape_type_of(sid), "rectangle")
        self.assertEqual(self._corners_of_segments(), before)
        self.w.redo()
        self.assertEqual(self.w.shape_type_of(sid), "polygon")
        self.assertEqual(self._corners_of_segments(), after)

    def test_a_drag_back_to_the_start_still_undoes(self):
        sid = self.w.add_circle(0, 0, 1)
        self.w.begin_operation()
        self.w.move_shape_points(sid, _refs((0, PT.B3CURVE_P1)), 1, 0)
        self.w.move_shape_points(sid, _refs((0, PT.B3CURVE_P1)), -1, 0)
        self.w.end_operation()
        self.assertEqual(self.w.shape_type_of(sid), "path")
        # The undo step is the retype, not the creation of the circle.
        self.w.undo()
        self.assertTrue(self.w.shape_is_live(sid))
        self.assertEqual(self.w.shape_type_of(sid), "circle")

    def _corners_of_segments(self):
        return [(s.x0, s.y0) for s in
                (self.w.segment(i) for i in range(self.w.nsegment))]


class WorldDuplicateShapeTC(unittest.TestCase):
    """duplicate_shape: a moved copy of a shape as it stands, with undo."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def corners(self, sid):
        return [(round(c.x, 9), round(c.y, 9))
                for c in self.w.shape_obb(sid).corners()]

    def test_the_copy_is_moved_and_the_source_stays(self):
        sid = self.w.add_rectangle(-2, -1, 2, 1)
        copy = self.w.duplicate_shape(sid, 10, -5)
        self.assertNotEqual(copy, sid)
        self.assertEqual(self.w.nshape, 2)
        self.assertEqual(self.w.nsegment, 8)
        self.assertEqual(self.w.shape_type_of(copy), "rectangle")
        self.assertEqual(self.corners(sid),
                         [(-2, 1), (2, 1), (2, -1), (-2, -1)])
        self.assertEqual(self.corners(copy),
                         [(8, -4), (12, -4), (12, -6), (8, -6)])
        # The copy owns its own segments: moving it leaves the source.
        self.w.translate_shape(copy, 1, 0)
        self.assertEqual(self.corners(sid)[0], (-2, 1))

    def test_a_turned_shape_copies_its_turned_box(self):
        sid = self.w.add_rectangle(-2, -1, 2, 1)
        self.w.rotate_shape(sid, math.pi / 4, 0.0, 0.0)
        copy = self.w.duplicate_shape(sid, 3, 0)
        self.assertEqual(self.corners(copy),
                         [(round(x + 3, 9), y)
                          for x, y in self.corners(sid)])

    def test_the_copy_keeps_the_style_and_goes_on_top(self):
        sid = self.w.add_ellipse(0, 0, 2, 1)
        other = self.w.add_line(0, 0, 1, 1)
        self.w.set_shape_style(sid, solvcon.ShapeStyle(
            stroke_color=0x3D2B1FFF, fill_color=0xFFFFFFFF,
            stroke_style=solvcon.StrokeStyle.DOT))
        copy = self.w.duplicate_shape(sid, 1, 1)
        self.assertEqual(self.w.shape_style(copy), self.w.shape_style(sid))
        self.assertEqual(self.w.draw_order(), [sid, other, copy])
        center = self.w.shape_obb(copy).center
        self.assertAlmostEqual(center.x, 1)
        self.assertAlmostEqual(center.y, 1)

    def test_a_polygon_copies_its_rings(self):
        outer = [[0, 0], [4, 0], [4, 4], [0, 4]]
        hole = [[1, 2], [2, 2], [2, 1], [1, 1]]
        sid = self.w.add_polygon_rings([outer, hole])
        copy = self.w.duplicate_shape(sid, 10, 0)
        rings = self.w.shape_rings(copy)
        self.assertEqual([r["role"] for r in rings], ["outer", "hole"])
        self.assertEqual([list(v) for v in rings[1]["vertices"]],
                         [[x + 10, y] for x, y in hole])

    def test_undo_removes_the_copy_and_redo_restores_it(self):
        sid = self.w.add_circle(0, 0, 1)
        copy = self.w.duplicate_shape(sid, 2, 0)
        self.w.undo()
        self.assertFalse(self.w.shape_is_live(copy))
        self.assertTrue(self.w.shape_is_live(sid))
        self.w.redo()
        self.assertEqual(self.w.shape_type_of(copy), "circle")
        self.assertEqual(self.corners(copy)[0], (1, 1))

    def test_a_dead_shape_cannot_be_copied(self):
        sid = self.w.add_line(0, 0, 1, 1)
        self.w.remove_shape(sid)
        with self.assertRaises(ValueError):
            self.w.duplicate_shape(sid)


class ShapeStyleTC(unittest.TestCase):
    """ShapeStyle: a stroke and a fill, checked as they are set."""

    def test_the_default_draws_with_the_theme(self):
        style = solvcon.ShapeStyle()
        self.assertEqual(style.stroke_color, 0)
        self.assertEqual(style.stroke_width, 0.0)
        self.assertEqual(style.fill_color, 0)
        self.assertEqual(style.stroke_style, solvcon.StrokeStyle.SOLID)
        self.assertFalse(style.has_fill)

    def test_keywords_and_properties(self):
        style = solvcon.ShapeStyle(stroke_width=2.0,
                                   stroke_style=solvcon.StrokeStyle.DASH)
        style.fill_color = 0x11223380
        self.assertEqual(style.stroke_width, 2.0)
        self.assertEqual(style.stroke_style, solvcon.StrokeStyle.DASH)
        self.assertTrue(style.has_fill)
        style.fill_color = 0x11223300
        self.assertFalse(style.has_fill)

    def test_equality_compares_every_field(self):
        style = solvcon.ShapeStyle(stroke_color=0xFF0000FF)
        self.assertEqual(style, solvcon.ShapeStyle(stroke_color=0xFF0000FF))
        self.assertNotEqual(style, solvcon.ShapeStyle())

    def test_a_bad_width_raises_and_keeps_the_old_one(self):
        style = solvcon.ShapeStyle(stroke_width=3.0)
        for width in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                style.stroke_width = width
            with self.assertRaises(ValueError):
                solvcon.ShapeStyle(stroke_width=width)
        self.assertEqual(style.stroke_width, 3.0)

    def test_a_bad_stroke_style_raises(self):
        with self.assertRaises(TypeError):
            solvcon.ShapeStyle(stroke_style="dash")

    def test_repr_shows_colors_in_hex(self):
        style = solvcon.ShapeStyle(stroke_color=0x3D2B1FFF, stroke_width=4.5,
                                   fill_color=0xFFFFFFFF,
                                   stroke_style=solvcon.StrokeStyle.DOT)
        self.assertEqual(
            repr(style),
            "ShapeStyle(stroke_color=0x3d2b1fff, stroke_width=4.5, "
            "fill_color=0xffffffff, stroke_style=StrokeStyle.DOT)")


class WorldShapeStyleTC(unittest.TestCase):
    """set_shape_style: how the canvas draws a shape, with undo."""

    PLAIN = solvcon.ShapeStyle()
    INKED = solvcon.ShapeStyle(stroke_color=0x3D2B1FFF, stroke_width=4.5,
                               fill_color=0xFFFFFFFF,
                               stroke_style=solvcon.StrokeStyle.DOT)

    def setUp(self):
        self.w = solvcon.WorldFp64()
        self.sid = self.w.add_ellipse(0, 0, 2, 1)

    def test_a_new_shape_has_the_plain_style(self):
        self.assertEqual(self.w.shape_style(self.sid), self.PLAIN)

    def test_set_and_read_back(self):
        self.w.set_shape_style(self.sid, self.INKED)
        self.assertEqual(self.w.shape_style(self.sid), self.INKED)

    def test_the_style_read_back_is_a_copy(self):
        style = self.w.shape_style(self.sid)
        style.stroke_width = 2.0
        self.assertEqual(self.w.shape_style(self.sid), self.PLAIN)
        self.w.set_shape_style(self.sid, style)
        self.assertEqual(self.w.shape_style(self.sid).stroke_width, 2.0)

    def test_undo_and_redo(self):
        self.w.set_shape_style(self.sid, self.INKED)
        self.w.undo()
        self.assertEqual(self.w.shape_style(self.sid), self.PLAIN)
        self.assertTrue(self.w.shape_is_live(self.sid))
        self.w.redo()
        self.assertEqual(self.w.shape_style(self.sid), self.INKED)

    def test_edits_in_one_operation_undo_together(self):
        self.w.begin_operation()
        for width in (1.0, 2.0, 3.0):
            self.w.set_shape_style(self.sid,
                                   solvcon.ShapeStyle(stroke_width=width))
        self.w.end_operation()
        self.w.undo()
        self.assertEqual(self.w.shape_style(self.sid), self.PLAIN)

    def test_an_unchanged_style_records_nothing(self):
        self.w.set_shape_style(self.sid, self.PLAIN)
        # The only undo step left is the creation of the ellipse.
        self.w.undo()
        self.assertFalse(self.w.shape_is_live(self.sid))

    def test_a_style_moves_the_state_stamp(self):
        before = self.w.state_stamp
        self.w.set_shape_style(self.sid,
                               solvcon.ShapeStyle(fill_color=0xFF0000FF))
        self.assertNotEqual(self.w.state_stamp, before)

    def test_new_shapes_take_the_default_style(self):
        self.w.set_default_shape_style(self.INKED)
        self.assertEqual(self.w.default_shape_style(), self.INKED)
        sid = self.w.add_line(0, 0, 1, 1)
        self.assertEqual(self.w.shape_style(sid), self.INKED)
        # The shape made before keeps its own style.
        self.assertEqual(self.w.shape_style(self.sid), self.PLAIN)


class WorldScaleShapeTC(unittest.TestCase):
    """Scale a shape along the sides of its box, about a fixed pivot."""

    def corners(self, sid):
        return [(round(c.x, 9), round(c.y, 9))
                for c in self.w.shape_obb(sid).corners()]

    def setUp(self):
        self.w = solvcon.WorldFp64()
        # Box corners (-2, 1), (2, 1), (2, -1), (-2, -1).
        self.sid = self.w.add_rectangle(-2, -1, 2, 1)

    def test_the_pivot_stays_and_the_sides_stretch(self):
        self.w.scale_shape(self.sid, 2.0, 3.0, -2.0, -1.0)
        self.assertEqual(self.corners(self.sid),
                         [(-2, 5), (6, 5), (6, -1), (-2, -1)])
        # The rectangle's own segments moved with its box.
        for i in range(4):
            seg = self.w.segment(i)
            for x, y in ((seg.x0, seg.y0), (seg.x1, seg.y1)):
                self.assertIn((round(x, 9), round(y, 9)),
                              self.corners(self.sid))

    def test_a_turned_shape_stretches_along_its_own_sides(self):
        self.w.rotate_shape(self.sid, math.pi / 2, 0.0, 0.0)
        obb = self.w.shape_obb(self.sid)
        width, height = obb.width, obb.height
        self.w.scale_shape(self.sid, 2.0, 1.0, obb.center.x, obb.center.y)
        obb = self.w.shape_obb(self.sid)
        self.assertAlmostEqual(obb.width, 2 * width)
        self.assertAlmostEqual(obb.height, height)
        # The box's own x axis now runs along world y, so the world extent
        # grows in y, not x.
        xs, ys = zip(*self.corners(self.sid))
        self.assertAlmostEqual(max(ys) - min(ys), 2 * width)
        self.assertAlmostEqual(max(xs) - min(xs), height)

    def test_a_drag_of_steps_is_one_undo_step(self):
        before = self.corners(self.sid)
        self.w.begin_operation()
        for _ in range(3):
            self.w.scale_shape(self.sid, 1.5, 0.5, 2.0, 1.0)
        self.w.end_operation()
        self.w.undo()
        self.assertEqual(self.corners(self.sid), before)
        # The next step back is the rectangle's creation.
        self.w.undo()
        self.assertFalse(self.w.shape_is_live(self.sid))
        self.w.redo()
        self.w.redo()
        obb = self.w.shape_obb(self.sid)
        self.assertAlmostEqual(obb.width, 4 * 1.5 ** 3)
        self.assertAlmostEqual(obb.height, 2 * 0.5 ** 3)

    def test_an_uneven_scale_turns_a_circle_into_an_ellipse(self):
        sid = self.w.add_circle(0, 0, 1)
        self.w.scale_shape(sid, 1.0, 1.0, 0.0, 0.0)
        self.w.scale_shape(sid, 2.0, 2.0, 0.0, 0.0)
        self.assertEqual(self.w.shape_type_of(sid), "circle")
        self.w.begin_operation()
        self.w.scale_shape(sid, 1.0001, 1.0001, 0.0, 0.0)
        self.w.scale_shape(sid, 2.0, 1.0, 0.0, 0.0)
        self.w.end_operation()
        self.assertEqual(self.w.shape_type_of(sid), "ellipse")
        self.w.undo()
        self.assertEqual(self.w.shape_type_of(sid), "circle")
        self.w.redo()
        self.assertEqual(self.w.shape_type_of(sid), "ellipse")

    def test_a_factor_must_be_positive(self):
        before = self.corners(self.sid)
        for sx, sy in ((0.0, 1.0), (1.0, -2.0), (math.nan, 1.0)):
            with self.assertRaises(ValueError):
                self.w.scale_shape(self.sid, sx, sy, 0.0, 0.0)
        self.assertEqual(self.corners(self.sid), before)
        # Nothing was recorded: the one undo step is the creation.
        self.w.undo()
        self.assertFalse(self.w.shape_is_live(self.sid))


class WorldDrawOrderTC(unittest.TestCase):
    """The stack the canvas paints from: which shape covers which."""

    def setUp(self):
        self.w = solvcon.WorldFp64()
        self.a = self.w.add_circle(0, 0, 1)
        self.b = self.w.add_circle(1, 0, 1)
        self.c = self.w.add_circle(2, 0, 1)

    def order(self):
        return self.w.draw_order()

    def test_a_new_shape_goes_on_top(self):
        self.assertEqual(self.order(), [self.a, self.b, self.c])

    def test_front_and_back(self):
        self.w.bring_to_front(self.a)
        self.assertEqual(self.order(), [self.b, self.c, self.a])
        self.w.send_to_back(self.c)
        self.assertEqual(self.order(), [self.c, self.b, self.a])

    def test_forward_and_backward_step_one_shape(self):
        self.w.bring_forward(self.a)
        self.assertEqual(self.order(), [self.b, self.a, self.c])
        self.w.send_backward(self.c)
        self.assertEqual(self.order(), [self.b, self.c, self.a])

    def test_a_step_skips_a_removed_shape(self):
        # A removed shape keeps its place for undo but covers nothing, so a
        # step past it would look like no move at all.
        self.w.remove_shape(self.b)
        self.w.bring_forward(self.a)
        self.assertEqual(self.order(), [self.c, self.a])
        self.w.undo()
        self.w.undo()
        self.assertEqual(self.order(), [self.a, self.b, self.c])

    def test_each_move_undoes_and_redoes(self):
        self.w.bring_to_front(self.a)
        self.w.send_backward(self.c)
        self.w.undo()
        self.assertEqual(self.order(), [self.b, self.c, self.a])
        self.w.undo()
        self.assertEqual(self.order(), [self.a, self.b, self.c])
        self.w.redo()
        self.w.redo()
        self.assertEqual(self.order(), [self.c, self.b, self.a])

    def test_a_move_at_the_end_of_the_stack_records_nothing(self):
        self.w.bring_to_front(self.c)
        self.w.bring_forward(self.c)
        self.w.send_to_back(self.a)
        self.w.send_backward(self.a)
        # The only undo step left is the creation of the last circle.
        self.w.undo()
        self.assertEqual(self.order(), [self.a, self.b])

    def test_moves_in_one_operation_undo_together(self):
        self.w.begin_operation()
        self.w.bring_forward(self.a)
        self.w.bring_forward(self.a)
        self.w.end_operation()
        self.assertEqual(self.order(), [self.b, self.c, self.a])
        self.w.undo()
        self.assertEqual(self.order(), [self.a, self.b, self.c])

    def test_a_dead_shape_raises(self):
        self.w.remove_shape(self.a)
        with self.assertRaises(ValueError):
            self.w.bring_to_front(self.a)


class WorldDescribeStateTC(unittest.TestCase):
    """describe_state(level="basic"): JSON serialization of visible state."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def test_empty_world(self):
        # Locks the schema shape and the default level.
        self.assertEqual(
            self.w.describe_state(),
            '{"shapes":[],"segments":[],"curves":[],"points":[]}')

    def test_triangle_segments(self):
        sid = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        state = json.loads(self.w.describe_state(level="basic"))
        self.assertEqual(len(state["shapes"]), 1)
        shape = state["shapes"][0]
        self.assertEqual(shape["id"], sid)
        self.assertEqual(shape["type"], "triangle")
        self.assertEqual(shape["bbox"], [0, 0, 1, 1])
        self.assertEqual(shape["segments"],
                         [[0, 0, 1, 0], [1, 0, 0, 1], [0, 1, 0, 0]])
        self.assertEqual(shape["curves"], [])

    def test_circle_curves(self):
        self.w.add_circle(0, 0, 1)
        shape = json.loads(self.w.describe_state())["shapes"][0]
        self.assertEqual(shape["type"], "circle")
        self.assertEqual(shape["bbox"], [-1, -1, 1, 1])
        self.assertEqual(shape["segments"], [])
        self.assertEqual(len(shape["curves"]), 4)
        for curve in shape["curves"]:
            self.assertEqual(len(curve), 4)  # four control points
            for ctrl in curve:
                self.assertEqual(len(ctrl), 2)  # 2D: x, y only
        # First quadrant sweeps from (1, 0) to (0, 1).
        self.assertEqual(shape["curves"][0][0], [1, 0])
        self.assertEqual(shape["curves"][0][3], [0, 1])

    def test_bezier_shape_curves(self):
        p = solvcon.Point3dFp64
        sid = self.w.add_bezier_shape(p(0, 0, 0), p(1, 0, 0),
                                      p(2, 1, 0), p(3, 1, 0))
        state = json.loads(self.w.describe_state())
        shape = state["shapes"][0]
        self.assertEqual(shape["id"], sid)
        self.assertEqual(shape["type"], "bezier")
        self.assertEqual(shape["segments"], [])
        self.assertEqual(len(shape["curves"]), 1)
        self.assertEqual(shape["curves"][0],
                         [[0, 0], [1, 0], [2, 1], [3, 1]])
        # The shape owns its curve, so it is not also a bare top-level curve.
        self.assertEqual(state["curves"], [])

    def test_bare_segment_and_curve(self):
        # add_segment / add_bezier create geometry no shape owns, but it
        # still renders, so it appears under top-level segments/curves.
        p = solvcon.Point3dFp64
        self.w.add_segment(p(0, 0), p(1, 2))
        self.w.add_bezier(p(0, 0), p(1, 0), p(2, 1), p(3, 1))
        state = json.loads(self.w.describe_state())
        self.assertEqual(state["shapes"], [])
        self.assertEqual(state["segments"], [[0, 0, 1, 2]])
        self.assertEqual(len(state["curves"]), 1)
        self.assertEqual(state["curves"][0][0], [0, 0])
        self.assertEqual(state["curves"][0][3], [3, 1])

    def test_shape_curves_are_not_double_reported(self):
        # A circle's curves belong to the shape; they must not also appear as
        # bare top-level curves.
        self.w.add_circle(0, 0, 1)
        state = json.loads(self.w.describe_state())
        self.assertEqual(len(state["shapes"][0]["curves"]), 4)
        self.assertEqual(state["curves"], [])

    def test_coordinate_precision(self):
        # describe_state serializes through the shared JSON tool, whose
        # number format keeps six decimal places.
        self.w.add_point(1.0 / 3.0, 2.5, 0)
        pt = json.loads(self.w.describe_state())["points"][0]
        self.assertAlmostEqual(pt[0], 0.333333, places=6)
        self.assertEqual(pt[1], 2.5)

    def test_free_points(self):
        self.w.add_point(1, 2, 3)
        self.w.add_point(-4, 5, 6)
        state = json.loads(self.w.describe_state())
        # z is not rendered, so only x, y appear.
        self.assertEqual(state["points"], [[1, 2], [-4, 5]])

    def test_dead_shapes_excluded(self):
        keep = self.w.add_triangle(0, 0, 1, 0, 0, 1)
        drop = self.w.add_circle(10, 10, 1)
        self.w.remove_shape(drop)
        state = json.loads(self.w.describe_state())
        ids = [s["id"] for s in state["shapes"]]
        self.assertEqual(ids, [keep])
        # The dead circle does not render, so its curves must not leak into
        # the bare arrays either.
        self.assertEqual(state["curves"], [])
        self.assertEqual(state["segments"], [])

    def test_deterministic(self):
        def build(w):
            w.add_circle(0, 0, 1)
            w.add_rectangle(-2, -2, 2, 2)
            w.add_point(1, 1, 0)
        build(self.w)
        other = solvcon.WorldFp64()
        build(other)
        # Stable across repeated calls and equal across equal worlds.
        self.assertEqual(self.w.describe_state(), self.w.describe_state())
        self.assertEqual(self.w.describe_state(), other.describe_state())

    def test_unknown_level_raises(self):
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        with self.assertRaises(ValueError):
            self.w.describe_state(level="bogus")

    def test_fp32(self):
        w = solvcon.WorldFp32()
        w.add_line(0, 0, 1, 1)
        shape = json.loads(w.describe_state())["shapes"][0]
        self.assertEqual(shape["type"], "line")
        self.assertEqual(shape["segments"], [[0, 0, 1, 1]])


class WorldDescribeDiagnosticsTC(unittest.TestCase):
    """describe_state(level="diagnostics"): derived facts."""

    def setUp(self):
        self.w = solvcon.WorldFp64()

    def diag(self):
        state = json.loads(self.w.describe_state(level="diagnostics"))
        return state["diagnostics"]

    def assert_one_degeneracy(self, shape, kind, reason):
        degs = self.diag()["degeneracies"]
        self.assertEqual(
            degs, [{"shape": shape, "type": kind, "reason": reason}])

    def test_basic_omits_diagnostics(self):
        # Crossing geometry must not leak diagnostics into the basic level.
        self.w.add_line(0, 0, 2, 2)
        self.w.add_line(0, 2, 2, 0)
        self.assertNotIn("diagnostics", json.loads(self.w.describe_state()))

    def test_diagnostics_is_superset_of_basic(self):
        self.w.add_triangle(0, 0, 1, 0, 0, 1)
        basic = json.loads(self.w.describe_state(level="basic"))
        full = json.loads(self.w.describe_state(level="diagnostics"))
        for key in ("shapes", "segments", "curves", "points"):
            self.assertEqual(full[key], basic[key])
        self.assertIn("diagnostics", full)

    def test_clean_world_empty_diagnostics(self):
        self.w.add_triangle(0, 0, 4, 0, 0, 3)
        self.w.add_circle(10, 10, 1)
        diag = self.diag()
        self.assertEqual(diag["intersections"], [])
        self.assertEqual(diag["degeneracies"], [])

    def test_crossing_lines(self):
        a = self.w.add_line(0, 0, 2, 2)
        b = self.w.add_line(0, 2, 2, 0)
        hits = self.diag()["intersections"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["shapes"], [a, b])
        self.assertEqual(hits[0]["point"], [1, 1])

    def test_parallel_lines_no_crossing(self):
        self.w.add_line(0, 0, 2, 0)
        self.w.add_line(0, 1, 2, 1)
        self.assertEqual(self.diag()["intersections"], [])

    def test_shared_vertices_not_reported(self):
        # A triangle's edges meet only at its vertices (endpoints), which are
        # not proper crossings.
        self.w.add_triangle(0, 0, 4, 0, 0, 3)
        self.assertEqual(self.diag()["intersections"], [])

    def test_touching_endpoint_not_reported(self):
        # An endpoint resting on another segment's interior (a T-junction) is
        # endpoint contact, not a proper crossing.
        self.w.add_line(0, 0, 2, 0)
        self.w.add_line(1, 0, 1, 2)
        self.assertEqual(self.diag()["intersections"], [])

    def test_line_through_triangle(self):
        # The classic invisible bug: a line slices two triangle edges.
        tri = self.w.add_triangle(0, 0, 4, 0, 0, 4)
        line = self.w.add_line(-1, 1, 5, 1)
        hits = self.diag()["intersections"]
        self.assertEqual(len(hits), 2)
        for hit in hits:
            self.assertEqual(hit["shapes"], [tri, line])
        points = sorted(hit["point"] for hit in hits)
        self.assertEqual(points, [[0, 1], [3, 1]])

    def test_bare_segments_crossing(self):
        p = solvcon.Point3dFp64
        self.w.add_segment(p(0, 0), p(2, 2))
        self.w.add_segment(p(0, 2), p(2, 0))
        hits = self.diag()["intersections"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["shapes"], [-1, -1])
        self.assertEqual(hits[0]["point"], [1, 1])

    def test_removed_shape_excluded(self):
        self.w.add_line(0, 0, 2, 2)
        drop = self.w.add_line(0, 2, 2, 0)
        self.w.remove_shape(drop)
        self.assertEqual(self.diag()["intersections"], [])

    def test_undone_shape_excluded(self):
        # An undone shape is dead, so it drops out of the diagnostics, and
        # redo brings it and its crossing back. This matches how the basic
        # level treats dead shapes, now against undo/redo.
        self.w.add_line(0, 0, 2, 2)
        self.w.add_line(0, 2, 2, 0)
        self.assertEqual(len(self.diag()["intersections"]), 1)
        self.w.undo()
        self.assertEqual(self.diag()["intersections"], [])
        self.w.redo()
        self.assertEqual(len(self.diag()["intersections"]), 1)

    def test_collinear_triangle(self):
        sid = self.w.add_triangle(0, 0, 1, 1, 2, 2)
        self.assert_one_degeneracy(sid, "triangle", "collinear")

    def test_zero_radius_circle(self):
        sid = self.w.add_circle(0, 0, 0)
        self.assert_one_degeneracy(sid, "circle", "zero-radius")

    def test_zero_area_rectangle(self):
        sid = self.w.add_rectangle(0, 0, 2, 0)
        self.assert_one_degeneracy(sid, "rectangle", "zero-area")

    def test_zero_length_line(self):
        sid = self.w.add_line(1, 1, 1, 1)
        self.assert_one_degeneracy(sid, "line", "zero-length")

    def test_coincident_bezier(self):
        p = solvcon.Point3dFp64
        sid = self.w.add_bezier_shape(p(1, 1, 0), p(1, 1, 0),
                                      p(1, 1, 0), p(1, 1, 0))
        self.assert_one_degeneracy(sid, "bezier", "coincident-controls")

    def test_bare_zero_length_segment(self):
        p = solvcon.Point3dFp64
        self.w.add_segment(p(3, 3), p(3, 3))
        self.assert_one_degeneracy(-1, "segment", "zero-length")

    def test_healthy_shapes_no_degeneracies(self):
        self.w.add_triangle(0, 0, 4, 0, 0, 3)
        self.w.add_circle(10, 10, 2)
        self.w.add_rectangle(-5, -5, -1, -2)
        self.assertEqual(self.diag()["degeneracies"], [])

    def test_fractional_crossing_point(self):
        # A crossing whose point has fractional coordinates and whose two
        # parameters differ (t=1/6, s=1/2), guarding the 6-decimal serializer
        # and a t-vs-s mixup in the point computation.
        a = self.w.add_line(0, 0, 3, 3)
        b = self.w.add_line(0, 1, 1, 0)
        hits = self.diag()["intersections"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["shapes"], [a, b])
        self.assertEqual(hits[0]["point"], [0.5, 0.5])

    def test_shape_crossing_bare_segment(self):
        # A mixed pair: the slots carry the live shape id and the bare -1.
        p = solvcon.Point3dFp64
        sid = self.w.add_line(0, 0, 2, 2)
        self.w.add_segment(p(0, 2), p(2, 0))
        hits = self.diag()["intersections"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["shapes"], [sid, -1])
        self.assertEqual(hits[0]["point"], [1, 1])

    def test_near_miss_not_crossing(self):
        # The vertical segment stops just short of the horizontal one, so the
        # near parameter falls outside (0, 1) and nothing is reported.
        self.w.add_line(0, 0, 2, 0)
        self.w.add_line(1, 0.0001, 1, 2)
        self.assertEqual(self.diag()["intersections"], [])

    def test_collinear_overlap_not_crossing(self):
        # Two segments on the same line overlap but share no single crossing
        # point, so the collinear short-circuit reports nothing.
        self.w.add_line(0, 0, 4, 0)
        self.w.add_line(2, 0, 6, 0)
        self.assertEqual(self.diag()["intersections"], [])

    def test_zero_one_axis_ellipse(self):
        sid = self.w.add_ellipse(0, 0, 0, 5)
        self.assert_one_degeneracy(sid, "ellipse", "zero-radius")

    def test_healthy_ellipse_no_degeneracy(self):
        self.w.add_ellipse(0, 0, 3, 1)
        self.assertEqual(self.diag()["degeneracies"], [])

    def test_zero_area_square(self):
        sid = self.w.add_square(0, 0, 0)
        self.assert_one_degeneracy(sid, "square", "zero-area")

    def test_multiple_degeneracies_ordered(self):
        # Documented order: live shapes by id, then bare segments, then bare
        # curves.
        p = solvcon.Point3dFp64
        tri = self.w.add_triangle(0, 0, 1, 1, 2, 2)
        cir = self.w.add_circle(5, 5, 0)
        self.w.add_segment(p(8, 8), p(8, 8))
        self.w.add_bezier(p(9, 9), p(9, 9), p(9, 9), p(9, 9))
        self.assertEqual(self.diag()["degeneracies"], [
            {"shape": tri, "type": "triangle", "reason": "collinear"},
            {"shape": cir, "type": "circle", "reason": "zero-radius"},
            {"shape": -1, "type": "segment", "reason": "zero-length"},
            {"shape": -1, "type": "bezier",
             "reason": "coincident-controls"},
        ])

    def test_deterministic(self):
        def build(w):
            w.add_line(0, 0, 2, 2)
            w.add_line(0, 2, 2, 0)
            w.add_circle(5, 5, 0)
        build(self.w)
        other = solvcon.WorldFp64()
        build(other)
        self.assertEqual(
            self.w.describe_state(level="diagnostics"),
            self.w.describe_state(level="diagnostics"))
        self.assertEqual(
            self.w.describe_state(level="diagnostics"),
            other.describe_state(level="diagnostics"))

    def test_fp32(self):
        w = solvcon.WorldFp32()
        w.add_line(0, 0, 2, 2)
        w.add_line(0, 2, 2, 0)
        diag = json.loads(
            w.describe_state(level="diagnostics"))["diagnostics"]
        self.assertEqual(len(diag["intersections"]), 1)
        self.assertEqual(diag["intersections"][0]["point"], [1, 1])

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
