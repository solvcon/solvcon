# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The mesh tool wired into a pilot that is not on screen."""

import os
import unittest
from unittest import mock

from solvcon import testing

try:
    from solvcon import pilot
    if pilot.enable:
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPalette
        from PySide6.QtWidgets import QApplication, QWidget
        from solvcon.apps.meshtool import _app, _document, _source
except ImportError:
    pilot = None

DATA = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "data")


def _delete_later_now():
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _key(widget, key):
    """Press and release ``key`` on ``widget``.  QtTest is not in every
    PySide6 build, so the events are sent as it would send them."""
    for kind in (QEvent.KeyPress, QEvent.KeyRelease):
        QApplication.sendEvent(widget, QKeyEvent(kind, key, Qt.NoModifier))


@testing.requires_pilot
class MeshToolAppTC(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mgr = pilot.RManager.instance.setUp()
        cls.app_config = pilot.panel.AppConfig(mgr=cls.mgr)
        cls.app_config.populate_menu()
        cls.style_status = pilot.visual.MeshStyleStatus(mgr=cls.mgr)
        cls.app = _app.MeshToolApp(mgr=cls.mgr, app_config=cls.app_config,
                                   style_status=cls.style_status)
        cls.app.populate_menu()

    def setUp(self):
        self.area = self.mgr.mdiArea
        self.area.closeAllSubWindows()
        QApplication.processEvents()
        # Each test opens on the default mesh, not on the last test's.
        self.app.document = _document.MeshDocument()

    def tearDown(self):
        self.app.close()
        self.area.closeAllSubWindows()
        QApplication.processEvents()
        _delete_later_now()

    def test_the_window_detaches_like_every_app_window(self):
        self.app.open()
        self.assertIsNotNone(self.app.detacher)
        first = self.app.subwindow.systemMenu().actions()[0]
        self.assertEqual("Detach to Own Window", first.text())

    def test_the_column_follows_a_style_set_from_the_menu(self):
        self.app.open()
        box = self.app.column.display.styles['surface']
        self.assertFalse(box.isChecked())
        # What View > Mesh styles does to the view it reaches.
        self.app.window.view.showMeshStyle('surface', True)
        self.style_status.changed.emit()
        self.assertTrue(box.isChecked())

    def test_the_window_hides_the_one_behind(self):
        behind = QWidget()
        behind.setAutoFillBackground(True)
        palette = behind.palette()
        palette.setColor(QPalette.Window, QColor(255, 0, 0))
        behind.setPalette(palette)
        self.mgr.addSubWindow(behind).showMaximized()
        self.app.open()
        QApplication.processEvents()
        viewport = self.area.viewport()
        # The grab lays the window out, so the head is measured after it.
        image = viewport.grab().toImage()
        window = self.app.window
        # Right of the caption text, where no child paints.
        head = QPoint(window.width() // 2,
                      window.caption.geometry().center().y())
        at = window.mapTo(viewport, head) * image.devicePixelRatio()
        self.assertNotEqual(QColor(255, 0, 0), image.pixelColor(at))

    def test_a_failed_build_says_why_and_outlines_no_field(self):
        self.app.open()
        source = self.app.column.source.forms['rect']
        failure = RuntimeError("Delaunay refinement did not converge")
        with mock.patch.object(_source.RectangleSource, '_make',
                               side_effect=failure):
            self.assertFalse(self.app.controller.apply())
        self.assertEqual([], source.invalid_fields())
        self.assertEqual(str(failure), source.error_text())

    def test_a_long_row_keeps_the_card_width(self):
        self.app.open()
        control, card = self.app.controller, self.app.column.card
        QApplication.processEvents()
        width = card.width()
        # Its cells row lists four cell types.
        self.assertTrue(control.show_example('3dmix'))
        QApplication.processEvents()
        self.assertLessEqual(card.minimumSizeHint().width(), width)

    def test_a_warning_reads_apart_from_an_error(self):
        self.app.open()
        control, note = self.app.controller, self.app.column.card._note

        def ink():
            QApplication.processEvents()
            note.ensurePolished()
            return note.palette().color(QPalette.WindowText)

        # The examples name no boundary, which the checks warn about.
        self.assertTrue(control.show_example('3dmix'))
        warn = ink()
        self.assertFalse(control.open_gmsh(os.path.join(DATA, "nope.msh")))
        self.assertNotEqual(warn, ink())

    def test_a_reopened_window_shows_the_last_mesh(self):
        self.app.open()
        self.assertTrue(self.app.controller.show_example('3dmix'))
        self.app.close()
        QApplication.processEvents()
        _delete_later_now()
        self.app.open()
        self.assertEqual(3, self.app.window.view.mesh.ndim)
        self.assertEqual("Four cell shapes", self.app.window.caption.text())
        self.assertEqual("Mesh tool: Four cell shapes",
                         self.app.subwindow.windowTitle())

    def test_a_second_open_brings_the_same_window_back(self):
        self.app.open()
        first = self.app.subwindow
        self.app.open()
        self.assertIs(first, self.app.subwindow)
        self.assertEqual("Mesh tool",
                         self.mgr.menu_model.action("app.meshtool").text())

    def test_a_build_from_the_document_shows_in_the_window(self):
        self.app.open()
        # What a build from the console does.
        self.app.document.build(_source.ExampleSource(name='3dmix'))
        self.assertEqual(3, self.app.window.view.mesh.ndim)
        self.assertEqual("Four cell shapes", self.app.window.caption.text())
        self.assertIn("built in", self.app.window.status.text())
        self.assertEqual('example', self.app.column.source.kind())

    def test_sources_build_into_the_one_view(self):
        self.app.open()
        control = self.app.controller
        count = len(self.area.subWindowList())
        self.assertTrue(control.show_example('3dmix'))
        self.assertEqual(3, control.document.mesh.ndim)
        self.assertTrue(control.open_gmsh(os.path.join(DATA,
                                                       "rectangle.msh")))
        self.assertIn("unnamed", self.app.column.card.note())
        self.assertEqual(count, len(self.area.subWindowList()))

    def _drag(self, start, end, button, modifiers):
        widget = self.app.window.domain.widget

        def send(kind, at, pressed):
            at = QPointF(at)
            QApplication.postEvent(widget, QMouseEvent(
                kind, at, widget.mapToGlobal(at), button, pressed,
                modifiers))
            QApplication.processEvents()

        send(QEvent.MouseButtonPress, start, button)
        send(QEvent.MouseMove, (start + end) / 2, button)
        send(QEvent.MouseMove, end, button)
        send(QEvent.MouseButtonRelease, end, Qt.NoButton)

    def assert_carried(self, button, modifiers=None):
        if modifiers is None:
            modifiers = Qt.NoModifier
        view, widget = self.app.window.view, self.app.window.domain.widget
        start = QPoint(widget.width() // 2, widget.height() // 2)
        end = start + QPoint(40, 25)
        grabbed = view.pickCell(start.x(), start.y())['point']
        self._drag(start, end, button, modifiers)
        landed = view.pickCell(end.x(), end.y())['point']
        for a, b in zip(grabbed, landed):
            self.assertAlmostEqual(a, b, places=3)

    def test_a_2d_drag_carries_the_grabbed_point(self):
        self.app.open()
        self.assertTrue(self.app.controller.open_gmsh(
            os.path.join(DATA, "rectangle.msh")))
        QApplication.processEvents()
        self.assert_carried(Qt.LeftButton)

    def test_a_3d_pan_carries_the_grabbed_point(self):
        self.app.open()
        # The default sample is 2D; the 3D one after it orbits.
        self.assertTrue(self.app.controller.show_example('3dmix'))
        QApplication.processEvents()
        self.assertEqual("orbit", self.app.window.view.cameraMode)
        self.assert_carried(Qt.RightButton)
        self.app.window.view.resetCamera()
        self.assert_carried(Qt.LeftButton, Qt.ShiftModifier)

    def test_apply_marks_what_is_wrong_and_keeps_the_mesh(self):
        self.app.open()
        control = self.app.controller
        shown = control.document.mesh
        source = self.app.column.source.forms['rect']
        source.fields['x1'].setText("-1")
        self.assertFalse(control.apply())
        self.assertEqual(['x1'], source.invalid_fields())
        self.assertIs(shown, control.document.mesh)
        source.fields['x1'].setText("2")
        self.assertTrue(control.apply())
        self.assertEqual(2.0, control.document.source.x1)

    def test_the_list_holds_every_example_in_order(self):
        self.app.open()
        examples = self.app.column.source.forms['example'].examples
        self.assertEqual([name for _, name, _, _ in _source.EXAMPLES],
                         examples.names())
        # The list grows to its rows; the column scrolls it.
        self.assertFalse(examples.verticalScrollBar().isVisible())
        self.assertGreaterEqual(examples.height(),
                                examples.viewport().childrenRect().height())

    def test_the_arrow_keys_walk_the_examples_past_a_header(self):
        self.app.open()
        control = self.app.controller
        self.assertTrue(control.show_example('solvcon_2dtext'))
        examples = self.app.column.source.forms['example'].examples
        examples.setFocus()
        _key(examples, Qt.Key_Down)
        # "Mixed elements" sits between the two.
        self.assertEqual('2dmix_small', control.document.source.name)
        _key(examples, Qt.Key_Up)
        self.assertEqual('solvcon_2dtext', control.document.source.name)

    def test_the_layers_follow_their_boxes_and_a_new_mesh(self):
        self.app.open()
        control = self.app.controller
        boxes = self.app.column.display.layers
        view = self.app.window.view
        boxes['normals'].setChecked(True)
        self.assertTrue(view.normalsShown)
        self.assertIn("normals", self.app.column.display.summary())
        # A new mesh keeps what the boxes say.
        self.assertTrue(control.show_example('3dmix'))
        self.assertTrue(view.normalsShown)
        boxes['normals'].setChecked(False)
        self.assertFalse(view.normalsShown)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
