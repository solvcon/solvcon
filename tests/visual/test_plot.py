# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Tests for the widget that paints a plot model.

The plot is a widget, not a window, so it is checked here rather than in
the window lane: a manager for the QApplication and a filled model are all
it takes to map the axes and render the curves.
"""

import math
import os
import tempfile
import unittest

import numpy as np

import solvcon
from solvcon import testing

try:
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QImage, QMouseEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication, QWidget
    from solvcon import pilot
    from solvcon.pilot.visual import _plot
except ImportError:
    pilot = None
    _plot = None


def _array(values):
    return solvcon.SimpleArrayFloat64(array=np.array(values, dtype='float64'))


def _wheel(widget, pos, degrees):
    """Turn the wheel by ``degrees`` with the cursor at ``pos``."""
    pos = QPointF(pos)
    event = QWheelEvent(pos, widget.mapToGlobal(pos), QPoint(),
                        QPoint(0, round(degrees * 8)), Qt.NoButton,
                        Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def _mouse(widget, kind, pos, button, buttons):
    pos = QPointF(pos)
    event = QMouseEvent(kind, pos, widget.mapToGlobal(pos), button, buttons,
                        Qt.NoModifier)
    QApplication.sendEvent(widget, event)


def _drag(widget, start, end):
    """Hold the left button at ``start`` and let it go at ``end``."""
    _mouse(widget, QEvent.MouseButtonPress, start, Qt.LeftButton,
           Qt.LeftButton)
    _mouse(widget, QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton)
    _mouse(widget, QEvent.MouseButtonRelease, end, Qt.LeftButton,
           Qt.NoButton)


@testing.requires_pilot
class LinePlotWidgetTC(unittest.TestCase):
    """What the widget maps and what it draws."""

    @classmethod
    def setUpClass(cls):
        # The manager owns the QApplication the widget needs to exist.
        pilot.RManager.instance.setUp()

    def _filled(self, xs, ys, **kw):
        widget = _plot.LinePlotWidget(**kw)
        series = widget.add_series("curve")
        series.set_data(_array(xs), _array(ys))
        widget.refresh()
        return widget

    def test_a_lineplot_with_no_data_draws_nothing_and_survives(self):
        widget = _plot.LinePlotWidget(title="empty")
        widget.refresh()
        self.assertIsNone(widget.limits())
        widget.resize(300, 200)
        self.assertFalse(widget.grab().isNull())

    def test_the_axes_are_scaled_apart(self):
        # A step count against a small quantity share no scale, so the
        # model's own view, which carries one zoom, would flatten one of
        # them to nothing.  Each axis is stretched onto the frame here.
        widget = self._filled([0.0, 1000.0], [0.0, 1e-3])
        widget.resize(320, 240)
        rect = widget._lineplot_rect()
        to_screen = widget._mapper(rect)
        limits = widget.limits()
        low = to_screen(limits.xmin, limits.ymin)
        high = to_screen(limits.xmax, limits.ymax)
        self.assertAlmostEqual(rect.left(), low.x())
        self.assertAlmostEqual(rect.bottom(), low.y())
        self.assertAlmostEqual(rect.left() + rect.width(), high.x())
        self.assertAlmostEqual(rect.bottom() - rect.height(), high.y())

    def test_the_model_scales_the_lineplot(self):
        # The box drawn in is the model's autoscale rather than a second
        # rule here, so the margin the model carries is what opens it.
        widget = self._filled([0.0, 1.0, 2.0], [5.0, 5.0, 5.0])
        self.assertEqual(widget.model.view_limits(), widget.limits())
        tight = widget.limits()
        widget.model.margin = 0.5
        widget.refresh()
        loose = widget.limits()
        self.assertLess(loose.ymin, tight.ymin)
        self.assertGreater(loose.ymax, tight.ymax)

    def test_a_log_lineplot_maps_the_exponents(self):
        widget = self._filled([1.0, 2.0, 3.0], [1e-1, 1e-3, 1e-5],
                              log_y=True)
        limits = widget.limits()
        # The limits are reported in the space that was drawn, so a decade
        # of data is a unit of ordinate.
        self.assertLess(limits.ymin, -5.0)
        self.assertGreater(limits.ymax, -1.0)

    def test_a_log_lineplot_drops_what_it_cannot_place(self):
        # Zero and negative values have no logarithm; keeping them would
        # break the whole curve rather than leave a gap in it.
        widget = self._filled([1.0, 2.0, 3.0, 4.0],
                              [1e-2, 0.0, -1.0, 1e-4], log_y=True)
        drawn = widget._points(widget.model.series(0))
        self.assertEqual([1.0, 4.0], [x for x, _ in drawn])
        self.assertTrue(all(math.isfinite(y) for _, y in drawn))

    def test_a_colored_series_leaves_the_cycle_alone(self):
        widget = _plot.LinePlotWidget()
        gray = pilot.PlotColor(128, 128, 128, 255)
        fixed = widget.add_series("fixed", color=gray)
        plain = widget.add_series("plain")
        self.assertEqual(gray, fixed.color)
        self.assertEqual(pilot.plot_cycle_color(0), plain.color)
        self.assertEqual(pilot.plot_cycle_color(1),
                         widget.add_series("next").color)

    def test_markers_thin_a_plateau_and_keep_a_jump(self):
        widget = _plot.LinePlotWidget()
        widget.add_series("line")
        widget.add_series("marks", marker=4.0)
        points = [QPointF(float(it), 0.0 if it < 50 else 100.0)
                  for it in range(100)]
        marked = widget._marked(points, 4.0)
        self.assertLess(len(marked), 20)
        self.assertIn(50.0, [p.x() for p in marked])

    def test_the_curve_is_painted_between_the_axes(self):
        # The widget draws rather than lays out, so only rendering says
        # whether it works.  A rising line has to leave ink off the
        # frame's own edges.
        widget = self._filled([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        widget.resize(320, 240)
        pixmap = widget.grab()
        image = pixmap.toImage()
        self.assertFalse(image.isNull())
        scale = pixmap.devicePixelRatio()
        rect = widget._lineplot_rect()
        background = image.pixelColor(round(rect.left() * scale) + 4,
                                      round(rect.top() * scale) + 4)
        inked = 0
        for step in range(1, 20):
            at = step / 20.0
            point = widget._mapper(rect)(2.0 * at, 2.0 * at)
            color = image.pixelColor(round(point.x() * scale),
                                     round(point.y() * scale))
            inked += int(color != background)
        self.assertGreater(inked, 10)

    def test_a_sparse_lineplot_draws_every_point(self):
        # A plot no denser than its pixels draws what it drew before the
        # cut existed, leaving out only what it left out before.
        for log_y in (False, True):
            widget = self._filled([1.0, 2.0, 3.0, 4.0, 5.0],
                                  [1e-2, 0.0, float('nan'), -1.0, 1e-4],
                                  log_y=log_y)
            widget.resize(320, 240)
            series = widget.model.series(0)
            self.assertEqual(
                widget._points(series),
                widget._drawn_points(series, widget._lineplot_rect()))

    def test_a_dense_lineplot_paints_a_bounded_polyline_with_its_spike(self):
        # Painting every sample of a long run stalls the window, so the
        # polyline is cut to the pixel columns, and a lone spike in it
        # still shows.
        xs = np.linspace(0.0, 1.0, 200000, dtype='float64')
        ys = np.zeros(len(xs), dtype='float64')
        ys[107400] = 5.0
        widget = self._filled(xs, ys)
        widget.resize(320, 240)
        painted = []

        def drawn_points(series, rect):
            points = _plot.LinePlotWidget._drawn_points(widget, series, rect)
            painted.append(points)
            return points

        widget._drawn_points = drawn_points
        widget.grab()
        columns = math.ceil(widget._lineplot_rect().width()
                            * widget.devicePixelRatioF())
        self.assertTrue(painted)
        for points in painted:
            self.assertLessEqual(len(points), 4 * columns)
            self.assertIn((xs[107400], 5.0), points)

    def test_the_saved_image_is_what_the_widget_draws(self):
        widget = self._filled([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        widget.resize(320, 240)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "lineplot.png")
            widget.save_image(path)
            saved = QImage(path)
        self.assertFalse(saved.isNull())
        drawn = widget.grab().toImage().convertToFormat(saved.format())
        self.assertEqual(drawn, saved)

    def test_a_path_naming_no_format_is_refused(self):
        widget = self._filled([0.0, 1.0], [0.0, 1.0])
        widget.resize(320, 240)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "lineplot.unknown")
            with self.assertRaises(OSError):
                widget.save_image(path)
            self.assertFalse(os.path.exists(path))

    def test_the_context_menu_offers_to_save_the_image(self):
        widget = self._filled([0.0, 1.0], [0.0, 1.0])
        texts = [action.text() for action in widget._context_menu().actions()]
        self.assertIn("Save image...", texts)


@testing.requires_pilot
class LinePlotNavigationTC(unittest.TestCase):
    """How the wheel, a drag, and a double-click move the drawn view."""

    @classmethod
    def setUpClass(cls):
        # The manager owns the QApplication the widget needs to exist.
        pilot.RManager.instance.setUp()

    def setUp(self):
        self.widget = _plot.LinePlotWidget()
        self.widget.add_series("curve").set_data(_array([0.0, 10.0]),
                                                 _array([0.0, 10.0]))
        self.widget.refresh()
        self.widget.resize(320, 240)
        self.rect = self.widget._lineplot_rect()

    def _spans(self):
        limits = self.widget.limits()
        return limits.xmax - limits.xmin, limits.ymax - limits.ymin

    def _under_x_ticks(self):
        return QPoint(self.rect.center().x(), self.rect.bottom() + 10)

    def _beside_y_ticks(self):
        return QPoint(self.rect.left() - 10, self.rect.center().y())

    def test_the_wheel_zooms_about_the_cursor(self):
        at = QPoint(self.rect.left() + 50, self.rect.top() + 40)
        held = self.widget._to_data(QPointF(at))
        xspan, yspan = self._spans()
        _wheel(self.widget, at, 90.0)
        # A quarter revolution zooms in by the fourth root of two, and the
        # point under the cursor stays under it.
        self.assertAlmostEqual(xspan / 2 ** 0.25, self._spans()[0])
        self.assertAlmostEqual(yspan / 2 ** 0.25, self._spans()[1])
        for expected, actual in zip(held, self.widget._to_data(QPointF(at))):
            self.assertAlmostEqual(expected, actual)
        _wheel(self.widget, at, -90.0)
        self.assertAlmostEqual(xspan, self._spans()[0])
        self.assertAlmostEqual(yspan, self._spans()[1])

    def test_the_wheel_over_the_tick_labels_zooms_one_axis(self):
        before = self.widget.limits()
        _wheel(self.widget, self._under_x_ticks(), 90.0)
        after = self.widget.limits()
        self.assertLess(after.xmax - after.xmin, before.xmax - before.xmin)
        self.assertEqual((before.ymin, before.ymax), (after.ymin, after.ymax))

        before = after
        _wheel(self.widget, self._beside_y_ticks(), 90.0)
        after = self.widget.limits()
        self.assertEqual((before.xmin, before.xmax), (after.xmin, after.xmax))
        self.assertLess(after.ymax - after.ymin, before.ymax - before.ymin)

    def test_the_wheel_over_the_title_does_nothing(self):
        before = self.widget.limits()
        _wheel(self.widget, QPoint(self.rect.center().x(), 4), 90.0)
        self.assertEqual(before, self.widget.limits())
        self.assertTrue(self.widget.model.auto_view)

    def test_a_drag_carries_the_held_point_with_the_cursor(self):
        start = QPoint(self.rect.left() + 60, self.rect.top() + 50)
        end = QPoint(self.rect.left() + 140, self.rect.top() + 90)
        held = self.widget._to_data(QPointF(start))
        _drag(self.widget, start, end)
        for expected, actual in zip(held, self.widget._to_data(QPointF(end))):
            self.assertAlmostEqual(expected, actual)

    def test_a_drag_over_the_tick_labels_pans_one_axis(self):
        before = self.widget.limits()
        start = self._under_x_ticks()
        _drag(self.widget, start, start + QPoint(40, 20))
        after = self.widget.limits()
        self.assertLess(after.xmin, before.xmin)
        self.assertEqual((before.ymin, before.ymax), (after.ymin, after.ymax))

    def test_a_navigated_view_holds_until_it_is_reset(self):
        _wheel(self.widget, self.rect.center(), 90.0)
        held = self.widget.limits()
        # More data arrives, as while a run marches; the view stays put.
        self.widget.model.series(0).set_data(_array([0.0, 20.0]),
                                             _array([0.0, 20.0]))
        self.widget.refresh()
        self.assertEqual(held, self.widget.limits())
        # A double-click follows the data again.
        center = self.rect.center()
        _mouse(self.widget, QEvent.MouseButtonDblClick, center,
               Qt.LeftButton, Qt.LeftButton)
        self.assertTrue(self.widget.model.auto_view)
        self.assertGreater(self.widget.limits().xmax, 20.0)

    def test_a_log_lineplot_navigates_the_exponents(self):
        widget = _plot.LinePlotWidget(log_y=True)
        widget.add_series("curve").set_data(_array([1.0, 2.0, 3.0]),
                                            _array([1e-1, 1e-3, 1e-5]))
        widget.refresh()
        widget.resize(320, 240)
        rect = widget._lineplot_rect()
        before = widget.limits()
        _wheel(widget, QPoint(rect.left() - 10, rect.center().y()), 90.0)
        after = widget.limits()
        self.assertLess(after.ymax - after.ymin, before.ymax - before.ymin)
        # The zoom is held through a refresh, then dropped on a reset.
        widget.refresh()
        self.assertEqual(after, widget.limits())
        widget.reset_view()
        self.assertEqual(before, widget.limits())


@testing.requires_pilot
class SaveLinePlotDialogTC(unittest.TestCase):
    """File -> Save line plot finds the plot in the current window."""

    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()
        self.mgr.mdiArea.closeAllSubWindows()
        self.feature = _plot.SaveLinePlotDialog(mgr=self.mgr)

    def tearDown(self):
        # The manager is a singleton; a window left open would be the
        # current one for every later test.
        self.mgr.mdiArea.closeAllSubWindows()

    def test_the_file_menu_holds_the_action(self):
        from solvcon.pilot.base import _gui
        mgr = _gui.controller.build()
        act = mgr.menu_model.action("file.save_line_plot")
        self.assertIsNotNone(act)
        self.assertIn(
            "Save line plot",
            [a.text() for a in mgr.menu_model.menu("File").actions()])

    def test_a_window_without_a_plot_saves_nothing(self):
        self.assertIsNone(self.feature.current_plot())
        self.assertFalse(self.feature.run())

    def test_the_plot_in_the_current_window_is_found(self):
        host = QWidget()
        plot = _plot.LinePlotWidget(parent=host)
        subwin = self.mgr.addSubWindow(host)
        self.mgr.mdiArea.setActiveSubWindow(subwin)
        self.assertIs(self.feature.current_plot(), plot)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
