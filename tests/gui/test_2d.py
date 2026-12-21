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


def _send_key(widget, key):
    """Post a synthetic key press of ``key`` to ``widget``.
    """
    from PySide6 import QtCore, QtGui, QtWidgets
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key,
                            QtCore.Qt.NoModifier)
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
    """Enter and leave node-edit mode on a path, and see its handles."""

    def test_double_click_enters_only_on_a_path(self):
        self._double_click(*self.ON_RECT)
        self.assertEqual(self.widget.editingShape, -1)
        self._double_click(*self.ON_PATH)
        self.assertEqual(self.widget.editingShape, self.path)
        self.assertEqual(self.widget.selectedShape, self.path)

    def test_enter_key_enters_only_on_a_selected_path(self):
        from PySide6 import QtCore
        self._click(*self.ON_RECT)
        _send_key(self.target, QtCore.Qt.Key_Return)
        self.assertEqual(self.widget.editingShape, -1)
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

    def test_only_a_live_path_can_enter(self):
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
class R2DWidgetCurveToolTC(unittest.TestCase):
    """Place curve points by clicking, then keep them with a double-click
    or Enter, or drop them with Esc."""

    @classmethod
    def setUpClass(cls):
        cls.mgr = pilot.RManager.instance.setUp()

    def setUp(self):
        from PySide6 import QtWidgets
        self.widget = self.mgr.add2DWidget()
        self.world = solvcon.WorldFp64()
        self.widget.updateWorld(self.world)
        # One world unit is 20 pixels, with the origin at (100, 100), y up.
        v = solvcon.ViewTransform2dFp64()
        v.pan(100.0, 100.0)
        v.zoom = 20.0
        self.widget.setViewTransform(v)
        self.widget.setDrawTool("curve")
        self.mgr.show()
        self.sub = self.mgr.mdiArea.subWindowList()[-1]
        self.sub.show()
        self.mgr.mdiArea.setActiveSubWindow(self.sub)
        self.target = self.sub.widget()
        QtWidgets.QApplication.processEvents()

    def _click(self, x, y):
        _send_mouse(self.target, 'press', x, y)
        _send_mouse(self.target, 'release', x, y)

    def _key(self, name):
        from PySide6 import QtCore
        _send_key(self.target, getattr(QtCore.Qt, name))

    def _double_click(self, x, y):
        for kind in ('press', 'release', 'dblclick', 'release'):
            _send_mouse(self.target, kind, x, y)

    def test_enter_commits_one_path_through_every_point(self):
        # The world points (0, 0), (2, 2), (4, 0), and (6, 2).
        for x, y in ((100, 100), (140, 60), (180, 100), (220, 60)):
            self._click(x, y)
        self.assertEqual(self.world.nshape, 0)
        self._key("Key_Return")
        self.assertEqual(self.world.nshape, 1)
        self.assertEqual(self.world.shape_type_of(0), "path")
        self.assertEqual(self.world.nbezier, 3)
        self.assertEqual(self.world.nsegment, 0)
        ends = [(self.world.bezier(i)[0], self.world.bezier(i)[3])
                for i in range(3)]
        self.assertEqual([(p0[0], p0[1], p3[0], p3[1]) for p0, p3 in ends],
                         [(0, 0, 2, 2), (2, 2, 4, 0), (4, 0, 6, 2)])

    def test_curves_join_smoothly(self):
        for x, y in ((100, 100), (140, 60), (180, 100)):
            self._click(x, y)
        self._key("Key_Return")
        # At the shared point (2, 2) the incoming and outgoing handles lie
        # on one line, so the path has no corner there.
        first, second = self.world.bezier(0), self.world.bezier(1)
        into = (first[3][0] - first[2][0], first[3][1] - first[2][1])
        out = (second[1][0] - second[0][0], second[1][1] - second[0][1])
        self.assertAlmostEqual(into[0] * out[1] - into[1] * out[0], 0)
        self.assertGreater(into[0] * out[0] + into[1] * out[1], 0)

    def test_enter_waits_for_a_second_point(self):
        self._click(100, 100)
        self._key("Key_Return")
        self.assertEqual(self.world.nshape, 0)
        self._click(140, 100)
        self._key("Key_Return")
        self.assertEqual(self.world.nshape, 1)
        self.assertEqual(self.world.nbezier, 1)

    def test_a_double_click_commits_at_its_point(self):
        self._click(100, 100)
        self._click(140, 60)
        self._double_click(180, 100)
        self.assertEqual(self.world.nshape, 1)
        self.assertEqual(self.world.nbezier, 2)
        end = self.world.bezier(1)[3]
        self.assertEqual((end[0], end[1]), (4, 0))

        # The double-click ends the gesture, so a later click starts anew.
        self._click(220, 60)
        self._key("Key_Return")
        self.assertEqual(self.world.nshape, 1)

    def test_a_double_click_waits_for_a_second_point(self):
        self._double_click(140, 100)
        self.assertEqual(self.world.nshape, 0)
        self._click(180, 100)
        self._key("Key_Return")
        self.assertEqual(self.world.nbezier, 1)

    def test_esc_drops_the_points(self):
        self._click(100, 100)
        self._click(140, 60)
        self._key("Key_Escape")
        self._key("Key_Return")
        self.assertEqual(self.world.nshape, 0)

    def test_a_tool_switch_drops_the_points(self):
        self._click(100, 100)
        self._click(140, 60)
        self.widget.setDrawTool("select")
        self.widget.setDrawTool("curve")
        self._click(180, 100)
        self._key("Key_Return")
        self.assertEqual(self.world.nshape, 0)

    def test_one_undo_removes_the_whole_path(self):
        for x, y in ((100, 100), (140, 60), (180, 100)):
            self._click(x, y)
        self._key("Key_Return")
        self.world.undo()
        self.assertFalse(self.world.shape_is_live(0))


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
        # The drag tools, paired with the shape type each one commits.
        shapes = [("line", "line"), ("triangle", "triangle"),
                  ("rectangle", "rectangle"), ("ellipse", "ellipse"),
                  ("circle", "circle")]
        for index, (tool, shape) in enumerate(shapes):
            self.mgr.setDrawTool(tool)
            _send_mouse(target, 'press', 40, 40)
            _send_mouse(target, 'move', 120, 100)
            _send_mouse(target, 'release', 120, 100)
            QtWidgets.QApplication.processEvents()
            self.assertEqual(world.nshape, index + 1)
            self.assertEqual(world.shape_type_of(index), shape)

        # The curve tool takes clicked points and commits them on Enter.
        from PySide6 import QtCore
        self.mgr.setDrawTool("curve")
        for x, y in ((40, 40), (80, 100), (120, 40)):
            _send_mouse(target, 'press', x, y)
            _send_mouse(target, 'release', x, y)
        _send_key(target, QtCore.Qt.Key_Return)
        QtWidgets.QApplication.processEvents()
        self.assertEqual(world.nshape, len(shapes) + 1)
        self.assertEqual(world.shape_type_of(len(shapes)), "path")


if __name__ == '__main__':
    unittest.main()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
