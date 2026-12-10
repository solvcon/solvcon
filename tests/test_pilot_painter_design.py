# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""
Tests for the Design page of the Painter inspector.
"""

import math
import unittest

import solvcon
from solvcon import testing

try:
    from solvcon import pilot
    from solvcon.pilot import painter as _painter
    from solvcon.pilot.painter import _design
    from PySide6 import QtGui
except ImportError:
    pilot = None


class _StubCanvas:
    """Stand-in for the 2D canvas, so a test can set the selection directly.

    :class:`PainterDesignCanvasTC` covers the live canvas path, including
    selection written from outside a mouse gesture.
    """

    def __init__(self, world):
        self.world = world
        self.selectedShape = -1
        self.repaints = 0

    def requestRepaint(self):
        self.repaints += 1


@testing.requires_pilot
class PainterDesignPageTC(unittest.TestCase):
    """What the page shows for a selection, and what an edit writes back."""

    @classmethod
    def setUpClass(cls):
        # No window needed, only a live QGuiApplication to hold a widget.
        pilot.RManager.instance.setUp()

    def setUp(self):
        self.world = solvcon.WorldFp64()
        # A rectangle centered on the origin, 4 wide and 2 tall.
        self.sid = self.world.add_rectangle(-2, -1, 2, 1)
        self.canvas = _StubCanvas(self.world)
        self.page = _design.DesignPage()
        self.page.set_canvas_source(lambda: self.canvas)

    def _select(self, shape_id):
        self.canvas.selectedShape = shape_id
        self.page.refresh()

    def _header(self):
        return self.page._name.text()

    def _values(self):
        return {letter: field.value()
                for letter, field in self.page.fields.items()}

    def _commit(self, letter, text):
        """Type ``text`` into a field and finish the edit, as Enter does."""
        field = self.page.fields[letter]
        field.edit.setText(text)
        field.edit.textEdited.emit(text)
        field.edit.editingFinished.emit()

    def test_nothing_selected_leaves_the_page_empty(self):
        self.assertEqual(self._header(),
                         _design.DesignPage.EMPTY_TEXT)
        self.assertTrue(self.page._badge.isHidden())
        self.assertTrue(self.page._icon.isHidden())
        for letter, field in self.page.fields.items():
            with self.subTest(letter=letter):
                self.assertFalse(field.isEnabled())
                self.assertEqual(field.edit.text(), "")

    def test_selection_fills_the_header_and_the_position(self):
        self._select(self.sid)
        self.assertEqual(self._header(), f"Rectangle {self.sid}")
        self.assertFalse(self.page._badge.isHidden())
        self.assertFalse(self.page._icon.pixmap().isNull())
        self.assertEqual(self._values(), {"X": 0, "Y": 0, "W": 4, "H": 2})
        for letter, field in self.page.fields.items():
            with self.subTest(letter=letter):
                self.assertFalse(field.edit.isReadOnly())

    def test_the_size_is_the_shape_own_box(self):
        # A quarter turn leaves the rectangle 4 by 2; only the axis-aligned
        # span it covers swaps, and that is not what the fields show.
        self.world.rotate_shape(self.sid, 0.5 * math.pi, 0.0, 0.0)
        self._select(self.sid)
        self.assertAlmostEqual(self.page.fields["W"].value(), 4)
        self.assertAlmostEqual(self.page.fields["H"].value(), 2)

    def test_picking_another_shape_refreshes_the_page(self):
        # A pick moves no geometry, so a poll watching the world would miss it.
        other = self.world.add_circle(10, 10, 3)
        self._select(self.sid)
        self._select(other)
        self.assertEqual(self._header(), f"Circle {other}")
        self.assertEqual(self._values(), {"X": 10, "Y": 10, "W": 6, "H": 6})

    def test_editing_x_moves_the_shape_and_repaints(self):
        self._select(self.sid)
        self._commit("X", "5")
        self.assertAlmostEqual(self.page.fields["X"].value(), 5)
        self.assertAlmostEqual(self.world.shape_obb(self.sid).corner(0).x, 3)
        self.assertEqual(self.canvas.repaints, 1)
        # The whole edit is a single undo step, and the fields follow it back.
        self.world.undo()
        self.page.refresh()
        self.assertAlmostEqual(self.page.fields["X"].value(), 0)

    def test_editing_w_resizes_the_shape_about_its_center(self):
        self._select(self.sid)
        self._commit("W", "10")
        obb = self.world.shape_obb(self.sid)
        self.assertAlmostEqual(obb.width, 10)
        self.assertAlmostEqual(obb.height, 2)
        self.assertAlmostEqual(obb.center.x, 0)
        self.assertAlmostEqual(obb.center.y, 0)
        self.assertEqual(self.canvas.repaints, 1)
        self.world.undo()
        self.page.refresh()
        self.assertAlmostEqual(self.page.fields["W"].value(), 4)

    def test_editing_h_resizes_a_turned_shape_along_its_own_side(self):
        # H is the box's own height, so the turned shape grows across its
        # long side and keeps its turn.
        self.world.rotate_shape(self.sid, 0.25 * math.pi, 0.0, 0.0)
        self._select(self.sid)
        self._commit("H", "5")
        obb = self.world.shape_obb(self.sid)
        self.assertAlmostEqual(obb.width, 4)
        self.assertAlmostEqual(obb.height, 5)

    def test_a_size_that_is_not_a_length_is_refused(self):
        self._select(self.sid)
        for text in ("0", "-3", "inf"):
            with self.subTest(text=text):
                self._commit("W", text)
                self.assertEqual(self.page.fields["W"].edit.text(), "4")
        self.assertEqual(self.canvas.repaints, 0)

    def test_a_line_has_no_height_to_resize(self):
        # Scaling zero by any factor is still zero, so the edit cannot land.
        line = self.world.add_line(0, 0, 3, 0)
        self._select(line)
        self._commit("H", "2")
        self.assertEqual(self.page.fields["H"].edit.text(), "0")
        self.assertEqual(self.canvas.repaints, 0)
        self._commit("W", "6")
        self.assertAlmostEqual(self.world.shape_obb(line).width, 6)

    def test_an_edit_that_changes_nothing_writes_nothing(self):
        # Text that parses to the value already shown, and text that does
        # not parse at all.
        self._select(self.sid)
        self._commit("Y", "0")
        self._commit("X", "not a number")
        self.assertEqual(self.canvas.repaints, 0)
        self.assertEqual(self.page.fields["X"].edit.text(), "0")

    def test_a_finished_edit_does_not_commit_again(self):
        # Enter leaves the field focused and its text as typed, so the value
        # can move on underneath it; the next focus change must not write the
        # old text back over that. Nothing maps a window here, so the focus
        # the sequence turns on is stubbed.
        field = self.page.fields["X"]
        field.edit.hasFocus = lambda: True
        self._select(self.sid)
        self._commit("X", "5")
        self.world.undo()
        self.page.refresh()
        field.edit.editingFinished.emit()
        self.assertEqual(self.canvas.repaints, 1)
        self.assertAlmostEqual(self.world.shape_obb(self.sid).corner(0).x, -2)

    def test_the_page_fits_the_designed_inspector(self):
        # Four editors asking for a line of text each would open the dock
        # wider than the inspector the design draws.
        self.assertLessEqual(self.page.sizeHint().width(),
                             _painter.PainterPanel._INSPECTOR_WIDTH)

    def test_leaving_a_field_untouched_moves_nothing(self):
        # The field shows a rounded value, so a focus change on a field nobody
        # typed in would otherwise commit the rounding error as a move.
        self.world.translate_shape(self.sid, 1.0 / 3.0, 0.0)
        self._select(self.sid)
        self.page.fields["X"].edit.editingFinished.emit()
        self.assertEqual(self.canvas.repaints, 0)
        self.assertAlmostEqual(self.page.fields["X"].value(), 1.0 / 3.0)

    def test_a_non_finite_edit_never_reaches_the_shape(self):
        # A shape moved to nan or inf is not brought back by undo.
        self._select(self.sid)
        for text in ("nan", "1e400"):
            with self.subTest(text=text):
                self._commit("X", text)
                self.assertEqual(self.canvas.repaints, 0)
                self.assertAlmostEqual(
                    self.world.shape_obb(self.sid).corner(0).x, -2)

    def test_extreme_coordinates_never_break_the_shape(self):
        # A shape this far out still reports a finite center, and a move is
        # turned away whether the step itself overflows or only the far corner
        # does once a finite step lands on it.
        far = self.world.add_rectangle(4e307, -1, 6e307, 1)
        self._select(far)
        self.assertTrue(math.isfinite(self.page.fields["X"].value()))
        for text in ("1.7e308", "-1.6e308"):
            with self.subTest(text=text):
                self._commit("X", text)
                self.assertEqual(self.canvas.repaints, 0)
                self.assertTrue(all(
                    math.isfinite(corner.x) and math.isfinite(corner.y)
                    for corner in self.world.shape_obb(far).corners()))

    def test_a_dead_selection_leaves_the_page_empty(self):
        # The canvas keeps the id it stored, and a query on a dead one throws.
        self._select(self.sid)
        self.world.remove_shape(self.sid)
        self.page.refresh()
        self.assertEqual(self._header(),
                         _design.DesignPage.EMPTY_TEXT)
        self.assertFalse(self.page.fields["X"].isEnabled())

    def test_closing_the_canvas_clears_the_page(self):
        # The page asks for the canvas again on every read.
        self._select(self.sid)
        self.canvas = None
        self.page.refresh()
        self.assertEqual(self._header(),
                         _design.DesignPage.EMPTY_TEXT)

    def test_stroke_and_fill_show_the_selection_style(self):
        self.world.set_shape_style(self.sid, solvcon.ShapeStyle(
            stroke_color=0x3D2B1FFF, stroke_width=4.5, fill_color=0xFFFFFFFF,
            stroke_style=solvcon.StrokeStyle.DOT))
        self._select(self.sid)
        editor = self.page.appearance
        self.assertTrue(editor.stroke.isEnabled())
        self.assertEqual(editor.style(), self.world.shape_style(self.sid))
        self.assertEqual(editor.target.text(), f"Selected: shape {self.sid}")

    def test_an_edit_styles_the_selection_as_one_undo_step(self):
        self._select(self.sid)
        editor = self.page.appearance
        editor.set_width("3")
        editor.fill_color.pick(0x112233FF)
        style = self.world.shape_style(self.sid)
        self.assertEqual(style.stroke_width, 3.0)
        self.assertEqual(style.fill_color, 0x112233FF)
        self.assertGreater(self.canvas.repaints, 0)
        self.world.undo()
        self.assertEqual(self.world.shape_style(self.sid).fill_color, 0)
        self.assertEqual(self.world.shape_style(self.sid).stroke_width, 3.0)

    def test_a_color_with_the_top_bit_set_reaches_the_selection(self):
        # 0xRRGGBBAA with a red of 0x80 or more overflows a signed 32-bit
        # signal argument, which dropped such a pick before it reached the
        # shape.
        self._select(self.sid)
        editor = self.page.appearance
        editor.stroke_color.pick(0xFF0000FF)
        editor.fill_color.pick(0x80FF00FF)
        style = self.world.shape_style(self.sid)
        self.assertEqual(style.stroke_color, 0xFF0000FF)
        self.assertEqual(style.fill_color, 0x80FF00FF)

    def test_with_nothing_selected_the_edit_sets_new_shapes(self):
        editor = self.page.appearance
        self.assertEqual(editor.target.text(),
                         _design.DesignPage.DEFAULT_TARGET)
        dash = solvcon.StrokeStyle.DASH
        editor.set_stroke_style(dash)
        self.assertEqual(self.world.default_shape_style().stroke_style, dash)
        self.assertEqual(self.world.shape_style(self.sid).stroke_style,
                         solvcon.StrokeStyle.SOLID)
        sid = self.world.add_line(0, 0, 1, 1)
        self.assertEqual(self.world.shape_style(sid).stroke_style, dash)

    def test_a_bad_width_is_dropped(self):
        self._select(self.sid)
        editor = self.page.appearance
        for text in ("wide", "-1", "nan", "99"):
            with self.subTest(text=text):
                editor.set_width(text)
                self.assertEqual(
                    self.world.shape_style(self.sid).stroke_width, 0.0)
                self.assertEqual(editor.width_edit.text(), "")

    def test_the_fill_chips_turn_the_fill_on_and_off(self):
        self._select(self.sid)
        editor = self.page.appearance
        editor.filled.click()
        self.assertEqual(self.world.shape_style(self.sid).fill_color,
                         0xFFFFFFFF)
        editor.no_fill.click()
        self.assertEqual(self.world.shape_style(self.sid).fill_color, 0)

    def test_arrange_moves_the_selection_in_the_stack(self):
        above = self.world.add_circle(0, 0, 1)
        self.assertFalse(self.page.arrange.isEnabled())
        self._select(self.sid)
        self.assertTrue(self.page.arrange.isEnabled())
        self.page.arrange_buttons["bring_to_front"].click()
        self.assertEqual(self.world.draw_order(), [above, self.sid])
        self.assertGreater(self.canvas.repaints, 0)
        self.page.arrange_buttons["send_backward"].click()
        self.assertEqual(self.world.draw_order(), [self.sid, above])

    def test_arrange_without_a_selection_does_nothing(self):
        self.assertFalse(_design.arrange(self.canvas, "bring_to_front"))
        self.assertFalse(_design.arrange(None, "bring_to_front"))

    def test_without_a_canvas_the_style_sections_are_disabled(self):
        self.canvas = None
        self.page.refresh()
        self.assertFalse(self.page.appearance.stroke.isEnabled())
        self.assertFalse(self.page.appearance.fill.isEnabled())

    def test_sections_the_model_cannot_fill_are_greyed_out(self):
        self.assertEqual(list(self.page.placeholders),
                         ["Grid & snap", "Layers"])
        for title, section in self.page.placeholders.items():
            with self.subTest(title=title):
                self.assertFalse(section.isEnabled())
                self.assertIn("needs", section.toolTip())

    def test_the_page_restyles_with_the_palette(self):
        # A color captured once would survive a theme switch as is.
        self._select(self.sid)
        before = self.page.styleSheet()
        icon = self.page._icon.pixmap().toImage()
        palette = QtGui.QPalette(self.page.palette())
        palette.setColor(QtGui.QPalette.Window, QtGui.QColor("black"))
        palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor("white"))
        palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor("red"))
        self.page.setPalette(palette)
        self.assertNotEqual(self.page.styleSheet(), before)
        self.assertNotEqual(self.page._icon.pixmap().toImage(), icon)


@testing.requires_pilot
class PainterArrangeMenuTC(unittest.TestCase):
    """The Canvas/Arrange menu restacks the focused canvas's selection."""

    @classmethod
    def setUpClass(cls):
        cls.mgr = pilot.RManager.instance.setUp()
        _painter.Painter(mgr=cls.mgr).populate_menu()

    def test_each_move_has_an_item_and_a_key(self):
        for how, label, key in _design.ARRANGE:
            with self.subTest(how=how):
                action = self.mgr.menu_model.action("canvas.arrange." + how)
                self.assertEqual(action.text(), label)
                self.assertEqual(action.shortcut().toString(), key)

    def test_each_item_moves_the_selection(self):
        # A new canvas takes the manager's draw tool, and a draw tool
        # refuses a selection. An earlier test in the same pilot may have
        # left one, so pick the select tool and restore the old one after.
        self.addCleanup(self.mgr.setDrawTool, self.mgr.drawTool)
        widget = self.mgr.add2DWidget()
        self.mgr.setDrawTool("select")
        # Five shapes, bottom first, with the middle one selected: two
        # above and two below it give each move a stack of its own.
        stacks = {
            "bring_to_front": [0, 1, 3, 4, 2],
            "bring_forward": [0, 1, 3, 2, 4],
            "send_backward": [0, 2, 1, 3, 4],
            "send_to_back": [2, 0, 1, 3, 4],
        }
        for how, _label, _key in _design.ARRANGE:
            with self.subTest(how=how):
                world = solvcon.WorldFp64()
                shapes = [world.add_circle(x, 0, 1) for x in range(5)]
                widget.updateWorld(world)
                widget.selectedShape = shapes[2]
                self.assertEqual(widget.selectedShape, shapes[2])
                self.mgr.menu_model.action(
                    "canvas.arrange." + how).trigger()
                self.assertEqual(world.draw_order(),
                                 [shapes[i] for i in stacks[how]])


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
