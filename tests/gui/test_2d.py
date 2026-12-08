# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import os
import tempfile
import unittest

import numpy as np

import solvcon
from solvcon import testing

try:
    from solvcon import pilot
    from PySide6.QtGui import QImage
except ImportError:
    pilot = None


def _load_rgba(path):
    """Load a PNG into an (height, width, 4) RGBA uint8 array of pixels.

    The pixels are physical (device) pixels: a HiDPI capture is larger than
    the widget's logical size by the device-pixel ratio.
    """
    img = QImage(path)
    assert not img.isNull(), "QImage failed to load %s" % path
    img = img.convertToFormat(QImage.Format.Format_RGBA8888)
    width, height = img.width(), img.height()
    # bytesPerLine may pad the scanline past width * 4, so reshape on the
    # full stride (in pixels) and then slice the padding off.
    stride = img.bytesPerLine() // 4
    arr = np.frombuffer(bytes(img.constBits()), dtype='uint8')
    return arr.reshape(height, stride, 4)[:, :width, :].copy()


def _send_mouse(widget, kind, x, y, modifiers=None):
    """Post a synthetic left-button mouse event to ``widget``, with keyboard
    ``modifiers`` held (none by default).
    """
    from PySide6 import QtCore, QtGui, QtWidgets
    kinds = {
        'press': (QtCore.QEvent.Type.MouseButtonPress,
                  QtCore.Qt.LeftButton, QtCore.Qt.LeftButton),
        'move': (QtCore.QEvent.Type.MouseMove,
                 QtCore.Qt.NoButton, QtCore.Qt.LeftButton),
        'hover': (QtCore.QEvent.Type.MouseMove,
                  QtCore.Qt.NoButton, QtCore.Qt.NoButton),
        'release': (QtCore.QEvent.Type.MouseButtonRelease,
                    QtCore.Qt.LeftButton, QtCore.Qt.NoButton),
        'dblclick': (QtCore.QEvent.Type.MouseButtonDblClick,
                     QtCore.Qt.LeftButton, QtCore.Qt.LeftButton),
    }
    etype, button, buttons = kinds[kind]
    pos = QtCore.QPointF(x, y)
    glob = widget.mapToGlobal(pos.toPoint())
    if modifiers is None:
        modifiers = QtCore.Qt.NoModifier
    event = QtGui.QMouseEvent(etype, pos, QtCore.QPointF(glob), button,
                              buttons, modifiers)
    QtWidgets.QApplication.sendEvent(widget, event)


def _send_key(widget, key, modifiers=None):
    """Post a synthetic key press of ``key`` to ``widget``, with keyboard
    ``modifiers`` held (none by default).
    """
    from PySide6 import QtCore, QtGui, QtWidgets
    if modifiers is None:
        modifiers = QtCore.Qt.NoModifier
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers)
    QtWidgets.QApplication.sendEvent(widget, event)


@testing.requires_live_window
class R2DWidgetSelectToolTC(unittest.TestCase):
    """Drive the select tool through select, move, rotate, and deselect."""

    @classmethod
    def setUpClass(cls):
        cls.mgr = pilot.RManager.instance.setUp()

    def setUp(self):
        from PySide6 import QtWidgets
        self.widget = self.mgr.add2DWidget()
        self.widget.setDrawTool("select")
        self.world = solvcon.WorldFp64()
        # A rectangle centered on the origin.
        self.sid = self.world.add_rectangle(-2, -1, 2, 1)
        self.widget.updateWorld(self.world)
        v = solvcon.ViewTransform2dFp64()
        v.pan(100.0, 100.0)
        v.zoom = 20.0
        # Set the view before showing so the resize auto-centering, which a
        # well-formed transform disables, leaves the mapping deterministic.
        self.widget.setViewTransform(v)
        self.mgr.show()
        self.sub = self.mgr.mdiArea.subWindowList()[-1]
        self.sub.show()
        self.mgr.mdiArea.setActiveSubWindow(self.sub)
        # The PySide6 widget wraps the same C++ object the handle above does.
        self.target = self.sub.widget()
        QtWidgets.QApplication.processEvents()

    def test_selecting_from_outside_ends_an_active_drag(self):
        """A caller that moves the selection mid-gesture leaves the canvas
        holding a drag on a shape it no longer selects; the gesture ends the
        way a release ends it."""
        from PySide6 import QtCore
        other = self.world.add_circle(20, 20, 2)
        _send_mouse(self.target, 'press', 100, 100)
        self.assertEqual(self.widget.selectedShape, self.sid)
        held = self.world.segment(0).x0

        self.widget.selectedShape = other
        _send_mouse(self.target, 'move', 160, 100)
        # The shape the gesture had hold of stays where the drag left it, and
        # the cursor the drag put on comes off.
        self.assertAlmostEqual(self.world.segment(0).x0, held)
        self.assertEqual(self.target.cursor().shape(), QtCore.Qt.ArrowCursor)
        _send_mouse(self.target, 'release', 160, 100)
        # The undo bracket the press opened closed with the gesture, so the
        # move is one step and the world is not left mid-operation.
        self.assertTrue(self.world.can_undo)

    def test_select_move_rotate_run_through(self):
        orig_x0 = self.world.segment(0).x0
        # Press on the shape to select it, then drag to move it.
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'move', 140, 100)
        _send_mouse(self.target, 'release', 140, 100)
        self.assertEqual(self.widget.selectedShape, self.sid)
        moved_x0 = self.world.segment(0).x0
        self.assertNotAlmostEqual(moved_x0, orig_x0)
        # The whole move drag is a single undo step: one undo restores the
        # original position, and one redo replays the move.
        self.world.undo()
        self.assertAlmostEqual(self.world.segment(0).x0, orig_x0)
        self.world.redo()
        self.assertAlmostEqual(self.world.segment(0).x0, moved_x0)
        # Grab the rotate handle and swing it.
        hx, hy = self.widget.rotateHandleScreen
        _send_mouse(self.target, 'press', hx, hy)
        _send_mouse(self.target, 'move', hx + 30, hy + 30)
        _send_mouse(self.target, 'release', hx + 30, hy + 30)
        # The rotate drag is one undo step too: undo returns to the moved (not
        # the original) state, so the rotation alone is reverted.
        self.world.undo()
        self.assertAlmostEqual(self.world.segment(0).x0, moved_x0)
        # Switching tools drops the selection.
        self.widget.setDrawTool("circle")
        self.assertEqual(self.widget.selectedShape, -1)

    # The rectangle's box on screen spans x 60 to 140 and y 80 to 120.
    OUTSIDE_CORNERS = ((52, 72), (148, 72), (148, 128), (52, 128))

    def test_hovering_just_outside_a_corner_shows_the_rotate_cursor(self):
        from PySide6 import QtCore
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        for x, y in self.OUTSIDE_CORNERS:
            _send_mouse(self.target, 'hover', x, y)
            self.assertEqual(self.target.cursor().shape(),
                             QtCore.Qt.BitmapCursor, (x, y))
        # Inside the box a press moves the shape, and far off it pans, so
        # neither shows the rotate cursor: the canvas sets no cursor of its
        # own and the one it inherits shows.
        for x, y in ((130, 110), (200, 200)):
            _send_mouse(self.target, 'hover', x, y)
            self.assertFalse(
                self.target.testAttribute(QtCore.Qt.WA_SetCursor), (x, y))

    def test_a_drag_from_outside_any_corner_rotates_as_one_step(self):
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        before = [(c.x, c.y) for c in self.world.shape_obb(self.sid).corners()]
        x, y = self.OUTSIDE_CORNERS[2]
        _send_mouse(self.target, 'press', x, y)
        _send_mouse(self.target, 'move', 100, 135)
        _send_mouse(self.target, 'move', 60, 130)
        _send_mouse(self.target, 'release', 60, 130)
        # A rotation keeps the center and turns the box, where a move would
        # have shifted every corner the same way.
        obb = self.world.shape_obb(self.sid)
        self.assertAlmostEqual(obb.center.x, 0.0)
        self.assertAlmostEqual(obb.center.y, 0.0)
        self.assertNotAlmostEqual(obb.corners()[0].x, before[0][0])
        self.world.undo()
        after = self.world.shape_obb(self.sid).corners()
        for corner, (bx, by) in zip(after, before):
            self.assertAlmostEqual(corner.x, bx)
            self.assertAlmostEqual(corner.y, by)

    CORNERS = ((60, 80), (140, 80), (140, 120), (60, 120))

    def _box(self):
        return [(round(c.x, 9), round(c.y, 9))
                for c in self.world.shape_obb(self.sid).corners()]

    def test_a_corner_shows_a_scale_cursor_unlike_the_rotate_one(self):
        from PySide6 import QtCore
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        _send_mouse(self.target, 'hover', *self.OUTSIDE_CORNERS[2])
        rotate = self.target.cursor().pixmap().toImage()
        for x, y in self.CORNERS:
            _send_mouse(self.target, 'hover', x, y)
            cursor = self.target.cursor()
            self.assertEqual(cursor.shape(), QtCore.Qt.BitmapCursor, (x, y))
            self.assertNotEqual(cursor.pixmap().toImage(), rotate, (x, y))

    def test_a_corner_drag_scales_about_the_opposite_corner(self):
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        before = self._box()
        # Drag the bottom-right corner 20 px right and 20 px down: one world
        # unit each way at zoom 20, so the 4 x 2 box grows to 5 x 3.
        _send_mouse(self.target, 'press', 140, 120)
        _send_mouse(self.target, 'move', 150, 130)
        _send_mouse(self.target, 'move', 160, 140)
        _send_mouse(self.target, 'release', 160, 140)
        self.assertEqual(self._box(), [(-2, 1), (3, 1), (3, -2), (-2, -2)])
        self.world.undo()
        for (x, y), (bx, by) in zip(self._box(), before):
            self.assertAlmostEqual(x, bx)
            self.assertAlmostEqual(y, by)

    def test_a_shift_corner_drag_keeps_the_proportions(self):
        from PySide6 import QtCore
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        shift = QtCore.Qt.ShiftModifier
        _send_mouse(self.target, 'press', 140, 120)
        _send_mouse(self.target, 'move', 180, 125, shift)
        _send_mouse(self.target, 'release', 180, 125, shift)
        obb = self.world.shape_obb(self.sid)
        # The wider pull, 6 of 4 units, sets both sides.
        self.assertAlmostEqual(obb.width, 6.0)
        self.assertAlmostEqual(obb.height, 3.0)

    def test_a_corner_drag_past_the_pivot_stops_short_of_it(self):
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        _send_mouse(self.target, 'press', 140, 120)
        _send_mouse(self.target, 'move', 20, 40)
        _send_mouse(self.target, 'release', 20, 40)
        obb = self.world.shape_obb(self.sid)
        self.assertGreater(obb.width, 0.0)
        self.assertGreater(obb.height, 0.0)
        self.assertEqual(self._box()[0], (-2, 1))

    def test_drawing_a_shape_hands_it_to_the_select_tool(self):
        # The menu and toolbox read the manager's tool, so it follows too.
        self.mgr.setDrawTool("rectangle")
        _send_mouse(self.target, 'press', 150, 130)
        _send_mouse(self.target, 'move', 190, 160)
        _send_mouse(self.target, 'release', 190, 160)
        self.assertEqual(self.widget.drawTool, "select")
        self.assertEqual(self.mgr.drawTool, "select")
        self.assertEqual(self.widget.selectedShape, self.world.nshape - 1)

    def test_a_click_that_draws_nothing_keeps_the_draw_tool(self):
        self.mgr.setDrawTool("rectangle")
        _send_mouse(self.target, 'press', 150, 130)
        _send_mouse(self.target, 'release', 150, 130)
        self.assertEqual(self.widget.drawTool, "rectangle")
        self.assertEqual(self.world.nshape, 1)

    def _center(self):
        c = self.world.shape_obb(self.sid).center
        return round(c.x, 9), round(c.y, 9)

    def test_arrow_keys_nudge_the_selection_a_step_at_a_time(self):
        from PySide6 import QtCore
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        # One screen pixel is 0.05 at zoom 20, and Shift steps ten of them.
        # Up is up on screen, which is +y in the world.
        _send_key(self.target, QtCore.Qt.Key_Right)
        self.assertEqual(self._center(), (0.05, 0))
        _send_key(self.target, QtCore.Qt.Key_Up, QtCore.Qt.ShiftModifier)
        self.assertEqual(self._center(), (0.05, 0.5))
        _send_key(self.target, QtCore.Qt.Key_Left)
        _send_key(self.target, QtCore.Qt.Key_Down)
        self.assertEqual(self._center(), (0, 0.45))
        # Each press is an undo step of its own.
        self.world.undo()
        self.assertEqual(self._center(), (0.0, 0.5))

    def test_arrow_keys_move_nothing_without_a_selection(self):
        from PySide6 import QtCore
        _send_key(self.target, QtCore.Qt.Key_Right)
        self.assertEqual(self._center(), (0, 0))
        # No step was recorded: the next undo takes the shape's creation back.
        self.world.undo()
        self.assertFalse(self.world.shape_is_live(self.sid))

    def test_duplicate_selects_a_copy_down_and_right(self):
        _send_mouse(self.target, 'press', 100, 100)
        _send_mouse(self.target, 'release', 100, 100)
        self.mgr.menu_model.action("edit.duplicate").trigger()
        copy = self.widget.selectedShape
        self.assertNotEqual(copy, self.sid)
        self.assertEqual(self.world.nshape, 2)
        # Ten screen pixels are 0.5 at zoom 20; down on screen is -y.
        c = self.world.shape_obb(copy).center
        self.assertEqual((round(c.x, 9), round(c.y, 9)), (0.5, -0.5))
        self.assertEqual(self._center(), (0, 0))
        self.world.undo()
        self.assertFalse(self.world.shape_is_live(copy))

    def test_duplicate_copies_nothing_without_a_selection(self):
        self.mgr.menu_model.action("edit.duplicate").trigger()
        self.assertEqual(self.world.nshape, 1)
        self.assertEqual(self.widget.duplicateSelection(), -1)

    def test_a_selected_line_shows_its_own_stroke(self):
        # A line's box is flat, so its outline would lie on the line and
        # paint the selection color over the stroke.
        line = self.world.add_line(-2, -2, 2, -2)
        style = self.world.shape_style(line)
        style["stroke_color"] = 0xFF0000FF
        self.world.set_shape_style(line, **style)
        _send_mouse(self.target, 'press', 100, 140)
        _send_mouse(self.target, 'release', 100, 140)
        self.assertEqual(self.widget.selectedShape, line)
        image = self.target.grab().toImage()
        dpr = image.devicePixelRatio()
        for x in (75, 90, 110, 125):
            got = image.pixelColor(round(x * dpr), round(140 * dpr))
            # Antialiasing softens the red a little, never into the blue.
            self.assertGreater(got.red(), 200, x)
            self.assertLess(got.blue(), 100, x)

    def test_a_draw_tool_shows_no_rotate_cursor(self):
        from PySide6 import QtCore
        self.widget.setDrawTool("circle")
        _send_mouse(self.target, 'hover', *self.OUTSIDE_CORNERS[0])
        self.assertEqual(self.target.cursor().shape(), QtCore.Qt.CrossCursor)


class NodeEditTB:
    """Set up a path and a rectangle for the node-edit tests."""

    # Screen points under the view below (pan 100, 100; zoom 20): on the
    # path's bottom segment, inside the rectangle, on empty space, and at the
    # curve's first control point (2, 3).
    ON_PATH = (120, 100)
    ON_RECT = (240, 90)
    EMPTY = (300, 100)
    HANDLE = (140, 40)

    @classmethod
    def setUpClass(cls):
        cls.mgr = pilot.RManager.instance.setUp()

    def setUp(self):
        from PySide6 import QtWidgets
        self.widget = self.mgr.add2DWidget()
        self.widget.setDrawTool("select")
        self.world = solvcon.WorldFp64()
        p = solvcon.Point3dFp64
        spad = solvcon.SegmentPadFp64(ndim=2)
        spad.append(solvcon.Segment3dFp64(p(0, 0, 0), p(2, 0, 0)))
        spad.append(solvcon.Segment3dFp64(p(2, 0, 0), p(2, 1, 0)))
        cpad = solvcon.CurvePadFp64(ndim=2)
        cpad.append(p0=p(2, 1, 0), p1=p(2, 3, 0), p2=p(0, 3, 0),
                    p3=p(0, 0, 0))
        self.path = self.world.add_path(segments=spad, curves=cpad)
        self.rect = self.world.add_rectangle(6, 0, 8, 1)
        self.widget.updateWorld(self.world)
        v = solvcon.ViewTransform2dFp64()
        v.pan(100.0, 100.0)
        v.zoom = 20.0
        self.widget.setViewTransform(v)
        self.mgr.show()
        self.sub = self.mgr.mdiArea.subWindowList()[-1]
        self.sub.show()
        self.mgr.mdiArea.setActiveSubWindow(self.sub)
        self.target = self.sub.widget()
        QtWidgets.QApplication.processEvents()

    def _double_click(self, x, y):
        # Qt delivers the second press of a double-click as the double-click
        # event itself.
        for kind in ('press', 'release', 'dblclick', 'release'):
            _send_mouse(self.target, kind, x, y)

    def _click(self, x, y):
        _send_mouse(self.target, 'press', x, y)
        _send_mouse(self.target, 'release', x, y)

    def _shows_selection_color_at(self, x, y, name="selection"):
        from PySide6.QtGui import QColor
        image = self.target.grab().toImage()
        dpr = image.devicePixelRatio()
        got = image.pixelColor(round(x * dpr), round(y * dpr))
        return got == QColor(*self.widget.canvasPalette[name])


@testing.requires_live_window
class R2DWidgetNodeEditTC(NodeEditTB, unittest.TestCase):
    """Enter and leave node-edit mode on a shape, and see its handles."""

    def test_double_click_enters_on_a_path_or_a_basic_shape(self):
        self._double_click(*self.ON_PATH)
        self.assertEqual(self.widget.editingShape, self.path)
        self.assertEqual(self.widget.selectedShape, self.path)
        self._double_click(*self.ON_RECT)
        self.assertEqual(self.widget.editingShape, self.rect)
        self.assertEqual(self.widget.selectedShape, self.rect)

    def test_enter_key_enters_only_on_a_selected_shape(self):
        from PySide6 import QtCore
        _send_key(self.target, QtCore.Qt.Key_Return)
        self.assertEqual(self.widget.editingShape, -1)
        self._click(*self.ON_RECT)
        _send_key(self.target, QtCore.Qt.Key_Return)
        self.assertEqual(self.widget.editingShape, self.rect)
        self._click(*self.ON_PATH)
        _send_key(self.target, QtCore.Qt.Key_Return)
        self.assertEqual(self.widget.editingShape, self.path)

    def test_escape_leaves(self):
        from PySide6 import QtCore
        self.widget.editingShape = self.path
        _send_key(self.target, QtCore.Qt.Key_Escape)
        self.assertEqual(self.widget.editingShape, -1)
        # Leaving the mode keeps the path selected.
        self.assertEqual(self.widget.selectedShape, self.path)

    def test_click_outside_the_path_leaves(self):
        self.widget.editingShape = self.path
        self._click(*self.EMPTY)
        self.assertEqual(self.widget.editingShape, -1)
        self.assertEqual(self.widget.selectedShape, -1)

        # A click on another shape leaves the mode and selects that shape.
        self.widget.editingShape = self.path
        self._click(*self.ON_RECT)
        self.assertEqual(self.widget.editingShape, -1)
        self.assertEqual(self.widget.selectedShape, self.rect)

    def test_dragging_the_path_in_the_mode_does_not_move_it(self):
        self.widget.editingShape = self.path
        x0 = self.world.segment(0).x0
        _send_mouse(self.target, 'press', *self.ON_PATH)
        _send_mouse(self.target, 'move', self.ON_PATH[0] + 40,
                    self.ON_PATH[1])
        _send_mouse(self.target, 'release', self.ON_PATH[0] + 40,
                    self.ON_PATH[1])
        self.assertAlmostEqual(self.world.segment(0).x0, x0)
        self.assertEqual(self.widget.editingShape, self.path)

    def test_only_a_live_shape_can_enter(self):
        self.world.remove_shape(self.rect)
        self.widget.editingShape = self.rect
        self.assertEqual(self.widget.editingShape, -1)
        self.widget.setDrawTool("circle")
        self.widget.editingShape = self.path
        self.assertEqual(self.widget.editingShape, -1)

    def test_the_mode_ends_with_its_tool_world_or_path(self):
        self.widget.editingShape = self.path
        self.widget.setDrawTool("circle")
        self.assertEqual(self.widget.editingShape, -1)

        self.widget.setDrawTool("select")
        self.widget.editingShape = self.path
        self.widget.updateWorld(self.world)
        self.assertEqual(self.widget.editingShape, -1)

        self.widget.editingShape = self.path
        self.world.remove_shape(self.path)
        self.assertEqual(self.widget.editingShape, -1)

    def test_the_handles_are_drawn_only_in_the_mode(self):
        self.assertFalse(self._shows_selection_color_at(*self.HANDLE))
        self.widget.editingShape = self.path
        self.assertTrue(self._shows_selection_color_at(*self.HANDLE))


@testing.requires_live_window
class R2DWidgetNodeMoveTC(NodeEditTB, unittest.TestCase):
    """Select and drag nodes and handles of a path in node-edit mode."""

    # Screen points of the nodes (0, 0), (2, 0), and (2, 1), where (2, 1)
    # joins the second segment to the curve and (0, 0) joins the curve back
    # to the first segment. One world unit is 20 pixels, with y up.
    NODE_00 = (100, 100)
    NODE_20 = (140, 100)
    NODE_21 = (140, 80)

    def setUp(self):
        super().setUp()
        self.widget.editingShape = self.path

    def _shift_click(self, x, y):
        from PySide6 import QtCore
        shift = QtCore.Qt.ShiftModifier
        _send_mouse(self.target, 'press', x, y, shift)
        _send_mouse(self.target, 'release', x, y, shift)

    def _drag(self, start, end):
        # Move in two steps so the drag merges several moves into one.
        mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        _send_mouse(self.target, 'press', *start)
        _send_mouse(self.target, 'move', *mid)
        _send_mouse(self.target, 'move', *end)
        _send_mouse(self.target, 'release', *end)

    def _geometry(self):
        segs = [self.world.segment(i) for i in range(2)]
        b = self.world.bezier(0)
        return ([(s.x0, s.y0, s.x1, s.y1) for s in segs],
                [(b[i][0], b[i][1]) for i in range(4)])

    def _nodes(self):
        nodes = self.widget.selectedNodes
        self.assertIsInstance(nodes, solvcon.PointPadFp64)
        self.assertEqual(nodes.ndim, 2)
        return nodes.pack_array().tolist()

    def _handle(self):
        h = self.widget.selectedHandle
        self.assertIsInstance(h, solvcon.Point3dFp64)
        return (h.x, h.y)

    def test_click_selects_a_node_and_shift_click_toggles(self):
        self._click(*self.NODE_21)
        self.assertEqual(self._nodes(), [[2, 1]])
        self._click(*self.NODE_20)
        self.assertEqual(self._nodes(), [[2, 0]])

        self._shift_click(*self.NODE_21)
        self.assertEqual(sorted(self._nodes()), [[2, 0], [2, 1]])
        self._shift_click(*self.NODE_20)
        self.assertEqual(self._nodes(), [[2, 1]])
        self.assertIsNone(self.widget.selectedHandle)

    def test_double_click_on_a_node_keeps_the_selection(self):
        self._click(*self.NODE_21)
        self._shift_click(*self.NODE_00)
        self._double_click(*self.NODE_21)
        self.assertEqual(sorted(self._nodes()), [[0, 0], [2, 1]])
        self.assertEqual(self.widget.editingShape, self.path)

    def test_click_selects_a_handle_alone(self):
        self._click(*self.NODE_21)
        self._click(*self.HANDLE)
        self.assertEqual(self._handle(), (2, 3))
        self.assertEqual(self._nodes(), [])

        self._click(*self.NODE_21)
        self.assertIsNone(self.widget.selectedHandle)

    def test_the_selection_is_drawn_in_the_node_selection_color(self):
        red = "node_selection"
        self.assertFalse(self._shows_selection_color_at(*self.NODE_21, red))
        self._click(*self.NODE_21)
        self.assertTrue(self._shows_selection_color_at(*self.NODE_21, red))

        self.assertFalse(self._shows_selection_color_at(*self.HANDLE, red))
        self._click(*self.HANDLE)
        self.assertTrue(self._shows_selection_color_at(*self.HANDLE, red))
        self.assertFalse(self._shows_selection_color_at(*self.NODE_21, red))

    def test_click_on_the_path_drops_the_selection(self):
        self._click(*self.NODE_21)
        self._click(*self.ON_PATH)
        self.assertEqual(self._nodes(), [])
        self.assertEqual(self.widget.editingShape, self.path)

    def test_dragging_a_shared_node_moves_its_pieces_and_handle(self):
        self._drag(self.NODE_21, (160, 80))
        segs, curve = self._geometry()
        self.assertEqual(segs, [(0, 0, 2, 0), (2, 0, 3, 1)])
        self.assertEqual(curve, [(3, 1), (3, 3), (0, 3), (0, 0)])
        self.assertEqual(self._nodes(), [[3, 1]])
        self.assertEqual(self.widget.editingShape, self.path)

    def test_dragging_a_rectangle_corner_makes_it_a_polygon(self):
        # The corner (8, 1) of the rectangle, and one unit right of it.
        self.widget.editingShape = self.rect
        self._drag((260, 80), (280, 80))
        self.assertEqual(self.world.shape_type_of(self.rect), "polygon")
        corners = [list(v) for v in
                   self.world.shape_rings(self.rect)[0]["vertices"]]
        self.assertEqual(corners, [[6, 0], [8, 0], [9, 1], [6, 1]])
        self.assertEqual(self.widget.editingShape, self.rect)

        self.world.undo()
        self.assertEqual(self.world.shape_type_of(self.rect), "rectangle")

    def test_dragging_a_handle_moves_only_it(self):
        self._drag(self.HANDLE, (140, 20))
        segs, curve = self._geometry()
        self.assertEqual(segs, [(0, 0, 2, 0), (2, 0, 2, 1)])
        self.assertEqual(curve, [(2, 1), (2, 4), (0, 3), (0, 0)])
        self.assertEqual(self._handle(), (2, 4))

    def test_dragging_moves_every_selected_node(self):
        self._click(*self.NODE_21)
        self._shift_click(*self.NODE_00)
        self._drag(self.NODE_21, (140, 60))
        segs, curve = self._geometry()
        self.assertEqual(segs, [(0, 1, 2, 0), (2, 0, 2, 2)])
        self.assertEqual(curve, [(2, 2), (2, 4), (0, 4), (0, 1)])

    def test_a_drag_undoes_as_one_step(self):
        before = self._geometry()
        self._drag(self.NODE_21, (160, 60))
        self.assertNotEqual(self._geometry(), before)
        self.world.undo()
        self.assertEqual(self._geometry(), before)
        self.assertTrue(self.world.shape_is_live(self.path))
        self.assertEqual(self.widget.editingShape, self.path)


@testing.requires_live_window
class R2DWidgetThemeTC(unittest.TestCase):
    """The painted frame follows the theme, not just the palette the widget
    reports. Whether a canvas is themed can only be settled on the pixels.
    """

    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()
        self.widget = self.mgr.add2DWidget()

    def tearDown(self):
        # The manager is a shared singleton, so restore the default mode to
        # keep the tests independent of the order they run in.
        self.mgr.set_theme("system")

    def _dominant_color(self):
        """The most common color in an offscreen render of an empty canvas.

        On a world with no geometry the backdrop covers nearly every pixel,
        with only the grid, the axes, and the origin marker over it, so the
        winner is the backdrop the renderer filled with. Reading the most
        common color rather than a fixed pixel keeps the test off the grid
        lines, whose spacing shifts with the view.
        """
        self.widget.updateWorld(solvcon.WorldFp64())
        self.widget.resetView()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "theme.png")
            self.assertTrue(
                self.widget.saveImage(path, pilot.Overlay2dOptions()))
            pixels = _load_rgba(path)[:, :, :3].astype('uint32')
        # Pack each pixel into one integer first: np.unique over a 1-D array
        # is a plain sort, while over rows (axis=0) it takes a much slower
        # void-dtype lexsort.
        packed = ((pixels[:, :, 0] << 16)
                  | (pixels[:, :, 1] << 8) | pixels[:, :, 2]).ravel()
        values, counts = np.unique(packed, return_counts=True)
        winner = int(values[counts.argmax()])
        return (winner >> 16, (winner >> 8) & 0xff, winner & 0xff)

    def test_the_rendered_backdrop_is_the_themed_one(self):
        for mode in ("light", "dark"):
            with self.subTest(mode=mode):
                self.mgr.set_theme(mode)
                self.assertEqual(self._dominant_color(),
                                 self.widget.canvasPalette["background"])


@testing.requires_live_window
class PainterToolboxTC(unittest.TestCase):
    """Run-through coverage of the Painter toolbox and the 'Create blank 2D
    canvas' flow.

    The painter is still a prototype, so these stay at the run-through
    level -- open the flow and drive it without crashing -- and leave
    detailed behavioral assertions for future work. They drive live widgets
    (docks, focus changes, mouse gestures), so they are skipped under the
    offscreen Qt platform like the other interactive pilot tests; the
    draw-tool API itself is covered headlessly by
    R2DWidgetWorldTC.test_draw_tool_round_trip.
    """

    @classmethod
    def setUpClass(cls):
        cls.mgr = pilot.RManager.instance.setUp()

    def test_create_blank_canvas_shows_toolbox(self):
        """'Create blank 2D canvas' opens an empty, focused canvas on the
        select tool and brings up the Painter toolbox.
        """
        from solvcon.pilot.canvas import _canvas_gui
        from solvcon.pilot import painter as _painter
        painter = _painter.Painter(mgr=self.mgr)
        canvas = _canvas_gui.Canvas(mgr=self.mgr, painter=painter)
        widget = canvas._create_blank_2d_canvas()
        self.assertIsNotNone(painter._dock)
        self.assertEqual(widget.drawTool, "select")

    def test_draw_across_blank_canvases(self):
        """The PR's manual test: create two blank canvases and rubber-band a
        circle onto each in turn, exercising tool routing and the 2D path's
        handling of multiple canvases and rapid focus changes. Surviving the
        gestures without a crash is the assertion.
        """
        import gc
        from PySide6 import QtWidgets
        from solvcon.pilot.canvas import _canvas_gui
        from solvcon.pilot import painter as _painter
        painter = _painter.Painter(mgr=self.mgr)
        canvas = _canvas_gui.Canvas(mgr=self.mgr, painter=painter)
        first = canvas._create_blank_2d_canvas()
        second = canvas._create_blank_2d_canvas()
        del first, second
        gc.collect()
        self.mgr.show()
        area = self.mgr.mdiArea
        subs = list(area.subWindowList())
        for sub in subs:
            sub.show()
        QtWidgets.QApplication.processEvents()
        self.mgr.setDrawTool("circle")
        # Select each canvas in turn and rubber-band a circle onto it.
        for _ in range(3):
            for sub in subs:
                area.setActiveSubWindow(sub)
                QtWidgets.QApplication.processEvents()
                target = sub.widget()
                _send_mouse(target, 'press', 40, 40)
                _send_mouse(target, 'move', 110, 100)
                _send_mouse(target, 'release', 110, 100)
                QtWidgets.QApplication.processEvents()
        self.assertIn(self.mgr.currentR2DWidget().drawTool,
                      ("select", "circle"))

    def test_press_then_repaint_with_circle_tool_does_not_crash(self):
        """The zero-radius preview used to crash because the painter's pen
        was uninitialized until the first paint event, so pressing without
        moving then forcing a repaint triggered a null pointer dereference.
        """
        from PySide6 import QtWidgets
        from solvcon.pilot.canvas import _canvas_gui
        from solvcon.pilot import painter as _painter
        painter = _painter.Painter(mgr=self.mgr)
        canvas = _canvas_gui.Canvas(mgr=self.mgr, painter=painter)
        canvas._create_blank_2d_canvas()
        self.mgr.show()
        sub = self.mgr.mdiArea.subWindowList()[-1]
        sub.show()
        self.mgr.setDrawTool("circle")
        target = sub.widget()
        QtWidgets.QApplication.processEvents()
        # Press without moving, then force the synchronous repaint the
        # zero-radius preview used to crash on.
        _send_mouse(target, 'press', 60, 60)
        target.repaint()
        QtWidgets.QApplication.processEvents()
        _send_mouse(target, 'release', 60, 60)
        # Surviving the repaint is the assertion; the canvas still answers.
        self.assertEqual(self.mgr.currentR2DWidget().drawTool, "circle")

    def test_each_shape_tool_commits_expected_type(self):
        """Each shape tool maps one rubber-band gesture onto the matching
        World primitive: drawing grows the canvas world by a single shape of
        the expected type. This covers the 2-point -> add_* mapping in C++
        that the headless round-trip test cannot reach.
        """
        from PySide6 import QtWidgets
        from solvcon.pilot.canvas import _canvas_gui
        from solvcon.pilot import painter as _painter
        painter = _painter.Painter(mgr=self.mgr)
        canvas = _canvas_gui.Canvas(mgr=self.mgr, painter=painter)
        canvas._create_blank_2d_canvas()
        world = canvas._blank_worlds[-1]
        self.mgr.show()
        sub = self.mgr.mdiArea.subWindowList()[-1]
        sub.show()
        self.mgr.mdiArea.setActiveSubWindow(sub)
        target = sub.widget()
        QtWidgets.QApplication.processEvents()
        # The shape tools, paired with the shape type each one commits.
        shapes = [("line", "line"), ("triangle", "triangle"),
                  ("rectangle", "rectangle"), ("ellipse", "ellipse"),
                  ("circle", "circle"), ("curve", "bezier")]
        for index, (tool, shape) in enumerate(shapes):
            self.mgr.setDrawTool(tool)
            _send_mouse(target, 'press', 40, 40)
            _send_mouse(target, 'move', 120, 100)
            _send_mouse(target, 'release', 120, 100)
            QtWidgets.QApplication.processEvents()
            self.assertEqual(world.nshape, index + 1)
            self.assertEqual(world.shape_type_of(index), shape)


if __name__ == '__main__':
    unittest.main()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
