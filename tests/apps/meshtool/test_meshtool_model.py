# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The Qt-free model of the mesh tool: the sources check and build, the
document keeps its mesh through a failed build, the inspection measures
the body of a mesh, and the presenter words it."""

import os
import unittest

import numpy as np

from solvcon.apps.meshtool import (ExampleSource, GmshSource, MeshDocument,
                                   RectangleSource, inspect, sketch,
                                   summary)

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


class MeshDocumentTC(unittest.TestCase):

    def test_a_failed_build_keeps_the_mesh_and_tells_the_listeners(self):
        doc = MeshDocument()
        told = []
        doc.listeners.append(told.append)
        self.assertFalse(doc.build(RectangleSource(nx=8, ny=4)).error)
        mesh, report = doc.mesh, doc.report
        entry = doc.build(_gmsh("nope.msh"))
        self.assertIn("is not a file", entry.error)
        self.assertIs(mesh, doc.mesh)
        self.assertIs(report, doc.report)
        self.assertEqual(doc.history, told)

    def test_latest_is_the_last_source_of_a_kind_or_its_defaults(self):
        doc = MeshDocument()
        self.assertEqual(RectangleSource(), doc.latest('rect'))
        doc.build(RectangleSource(nx=8))
        doc.build(RectangleSource(nx=3))
        doc.build(ExampleSource(name='3dmix'))
        # A rectangle that failed to build is not the latest.
        self.assertEqual(8, doc.latest('rect').nx)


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


class PresenterTC(unittest.TestCase):

    def test_the_card_reads_the_report(self):
        doc = MeshDocument()
        doc.build(_gmsh("gmsh_triangle.msh"))
        card = summary(doc)
        rows = dict(card.rows)
        self.assertEqual("gmsh_triangle.msh", rows['mesh'])
        # One cell shape needs no breakdown.
        self.assertNotIn("(", rows['cells'])
        self.assertIn("cell area", rows)
        # Each interval holds together; a line breaks between them.
        self.assertIn("\u00a0", rows['box'])
        self.assertEqual('warn', card.note[1])
        doc.build(_gmsh("nope.msh"))
        self.assertEqual('bad', summary(doc).note[1])


class SketchTC(unittest.TestCase):

    def test_a_small_mesh_fills_the_unit_square(self):
        mh = RectangleSource(nx=4, ny=2, x1=2.0, cell_type='quad').build()
        inner, outer = sketch(mh)
        # 22 edges of a 4 x 2 grid: the 12 on the rim and the 10 inside.
        self.assertEqual((10, 12), (len(inner), len(outer)))
        both = np.concatenate([inner, outer])
        self.assertEqual((0.0, 1.0), (both.min(), both.max()))

    def test_a_dense_mesh_is_cropped_to_a_corner(self):
        mh = RectangleSource(nx=40, ny=10, cell_type='quad').build()
        inner, outer = sketch(mh, edges=50)
        self.assertLess(len(inner) + len(outer), 120)
        both = np.concatenate([inner, outer])
        self.assertAlmostEqual(0.0, both[..., 0].min())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
