# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The Qt-free model of the mesh tool: the sources check and build, and
the inspection measures the body of a mesh."""

import os
import unittest

from solvcon.apps.meshtool import (ExampleSource, GmshSource,
                                   RectangleSource, inspect)

DATA = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "data")


def _gmsh(name):
    return GmshSource(path=os.path.join(DATA, name))


class SourceTC(unittest.TestCase):

    def test_the_rectangle_names_every_wrong_field(self):
        source = RectangleSource(nx=2.5, ny=1000, x0=1.0, x1=0.5,
                                 cell_type='hex')
        errors = source.check()
        self.assertEqual({'nx', 'ny', 'x1', 'cell_type'}, set(errors))
        self.assertIn("2 to 256", errors['ny'])
        # A bound already wrong is not also told it is out of order.
        self.assertEqual({'x0'}, set(RectangleSource(x0="a").check()))

    def test_each_kind_names_what_it_misses(self):
        self.assertEqual({'path'}, set(GmshSource().check()))
        self.assertIn("is not a file", _gmsh("nope.msh").check()['path'])
        self.assertEqual({'name'}, set(ExampleSource(name='nope').check()))

    def test_each_kind_builds_its_mesh(self):
        self.assertEqual(32, RectangleSource(nx=8, ny=4, cell_type='quad')
                         .build().ncell)
        self.assertEqual(4, _gmsh("mixed_tq.msh").build().ncell)
        self.assertEqual(3, ExampleSource(name='triangle').build().ncell)
        with self.assertRaisesRegex(ValueError, "Cells along x"):
            RectangleSource(nx=3).build()

    def test_the_title_names_the_mesh(self):
        self.assertEqual("Rectangle 48 x 8 quadrilaterals",
                         RectangleSource(nx=48, cell_type='quad').title())
        self.assertEqual("mixed_tq.msh", _gmsh("mixed_tq.msh").title())
        self.assertEqual("Four cell shapes",
                         ExampleSource(name='3dmix').title())


class InspectTC(unittest.TestCase):

    def test_the_counts_leave_the_ghosts_out(self):
        mh = RectangleSource(nx=8, ny=4, cell_type='quad').build()
        report = inspect(mh)
        self.assertEqual((('quad', 32),), report.cells)
        self.assertEqual((0.0, 0.0), report.lower)
        self.assertEqual((('left', 4), ('top', 8), ('bottom', 8),
                          ('right', 4)), report.boundaries)
        self.assertEqual((), report.findings)

    def test_zero_volume_comes_before_unnamed_groups(self):
        mh = _gmsh("gmsh_triangle.msh").build()
        mh.clvol.ndarray[mh.ngstcell] = 0.0
        self.assertEqual(
            (('bad', "1 cell of zero volume"),
             ('warn', "3 boundary faces in unnamed groups (bc0)")),
            inspect(mh).findings)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
