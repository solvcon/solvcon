# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The chrome of the sub-windows and of the dock panels: one bar drawn
from the palette, its buttons, and the note of a panel."""

import os
import unittest

try:
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QHoverEvent
    from PySide6.QtWidgets import QApplication, QDockWidget, QWidget
    from solvcon import pilot
    from solvcon.pilot import _pilot_core, _style, panel
    from solvcon.pilot.base import _gui
    from solvcon import apps  # noqa: F401
except ImportError:
    pilot = None


#: The property the chrome keeps the hover of a detach button in.
_DETACH_HOVER = "solvconChromeDetachHover"
_CHROME_ENV = "SOLVCON_PILOT_CHROME"


def _settle():
    for _ in range(10):
        QApplication.processEvents()


@unittest.skipIf(pilot is None or not pilot.enable, "pilot is disabled")
class ChromeTC(unittest.TestCase):

    def setUp(self):
        self.mgr = _gui.controller.build()
        self.mgr.show()
        self.area = self.mgr.mdiArea
        self.area.closeAllSubWindows()
        self.app = _gui.controller.apps["shocktube"]
        self.app.open()
        self.sub = self.app.subwindow
        _settle()

    def tearDown(self):
        self.mgr.set_theme('light')
        self.area.closeAllSubWindows()
        _settle()

    def test_python_reads_the_metrics_the_style_paints_from(self):
        metrics = _style.chrome_metrics()
        self.assertEqual(24, metrics['bar_height'])
        self.assertEqual(_style.TEXT_CONTRAST, metrics['text_contrast'])
        self.assertEqual(_style.GRAPHIC_CONTRAST,
                         metrics['graphic_contrast'])
        self.assertTrue(_pilot_core.chrome_enabled())

    def test_the_bar_takes_its_height_on_every_platform(self):
        height = _style.chrome_metrics()['bar_height']
        self.sub.showNormal()
        _settle()
        self.assertEqual(height, self.sub.widget().geometry().top())
        self.sub.showMaximized()
        _settle()
        self.assertEqual(height, self.sub.widget().geometry().top())

    def test_the_square_bar_takes_no_frame_mask(self):
        # A frame mask rounds the corners on Fusion, and a sub-window resized
        # while hidden keeps the mask of its old size.
        sub = self.mgr.addSubWindow(QWidget())
        sub.resize(320, 240)
        self.assertTrue(sub.mask().isEmpty())

    def test_the_detach_button_sits_left_of_maximize_and_close(self):
        x, y, width, height = _pilot_core.chrome_detach_rect(400)
        metrics = _style.chrome_metrics()
        self.assertEqual(metrics['button_side'], width)
        self.assertEqual(metrics['button_side'], height)
        room = 400 - (x + width)
        self.assertEqual(metrics['bar_margin'] + 2 * (
            metrics['button_side'] + metrics['button_gap']), room)
        self.assertEqual((metrics['bar_height'] - height) // 2, y)

    def test_the_strip_leaves_the_problem_to_the_bar(self):
        self.assertFalse(self.sub.widget().strip.problem_shown())
        self.assertIn("Shock tube", self.sub.windowTitle())

    def test_a_window_of_its_own_shows_the_problem_in_its_strip(self):
        strip = self.sub.widget().strip
        self.app.detacher.detach()
        _settle()
        self.assertTrue(strip.problem_shown())
        self.app.detacher.attach()
        _settle()
        self.assertFalse(strip.problem_shown())

    def test_the_detach_button_lets_go_of_its_hover_as_the_window_leaves(
            self):
        # The window leaves under the cursor and never hears the leave that
        # would clear the hover, so it would come back highlighted.
        self.sub.showNormal()
        _settle()
        x, y, width, height = _pilot_core.chrome_detach_rect(
            self.sub.width())
        point = QPointF(x + width / 2, y + height / 2)
        QApplication.sendEvent(self.sub, QHoverEvent(
            QEvent.HoverMove, point, point, QPointF(0, 0)))
        self.assertTrue(self.sub.property(_DETACH_HOVER))
        self.app.detacher.detach()
        _settle()
        self.app.detacher.attach()
        _settle()
        self.assertFalse(self.sub.property(_DETACH_HOVER))

    def test_native_turns_the_chrome_off(self):
        # The area and the docks read the switch as they are set up, once
        # a run, so only the switch can be tried in this process.
        saved = os.environ.get(_CHROME_ENV)
        os.environ[_CHROME_ENV] = "native"
        try:
            self.assertFalse(_pilot_core.chrome_enabled())
            self.assertFalse(panel.DockChrome(mgr=self.mgr).enabled)
        finally:
            if saved is None:
                del os.environ[_CHROME_ENV]
            else:
                os.environ[_CHROME_ENV] = saved
        self.assertTrue(_pilot_core.chrome_enabled())

    def test_detach_heads_the_system_menu(self):
        first = self.sub.systemMenu().actions()[0]
        self.assertEqual("Detach to Own Window", first.text())

    def test_the_system_menu_shows_no_platform_icons(self):
        actions = [a for a in self.sub.systemMenu().actions()
                   if not a.icon().isNull()]
        self.assertTrue(actions)
        for action in actions:
            self.assertFalse(action.isIconVisibleInMenu(), action.text())

    def test_a_floating_panel_keeps_the_bar_without_a_native_frame(self):
        # Qt gives a floating dock a frame of the window system only off
        # X11 and Wayland; elsewhere it draws a plain title of its own.
        main = self.mgr.mainWindow
        dock = next(d for d in main.findChildren(QDockWidget)
                    if "Console" == d.windowTitle())
        bar = dock.titleBarWidget()
        dock.setFloating(True)
        _settle()
        if panel.native_float_frame():
            self.assertIsNone(dock.titleBarWidget())
        else:
            self.assertIs(bar, dock.titleBarWidget())
            self.assertFalse(bar.isHidden())
            self.assertEqual("Dock Console",
                             bar.buttons['float'].accessibleName())
        dock.setFloating(False)
        _settle()
        self.assertIs(bar, dock.titleBarWidget())
        self.assertEqual("Float Console",
                         bar.buttons['float'].accessibleName())

    def test_a_docked_panel_wears_the_bar(self):
        main = self.mgr.mainWindow
        dock = next(d for d in main.findChildren(QDockWidget)
                    if "Console" == d.windowTitle())
        bar = dock.titleBarWidget()
        self.assertIsInstance(bar, panel.DockTitleBar)
        self.assertEqual("Console", dock.accessibleName())
        self.assertEqual("Close Console",
                         bar.buttons['close'].accessibleName())
        self.assertEqual(_style.chrome_metrics()['bar_height'],
                         bar.height())

    def test_app_config_names_the_window_it_follows(self):
        config = _gui.controller.app_config
        self.assertEqual("Shock tube",
                         config.dock.titleBarWidget().note.full_text)

    def test_app_config_names_the_window_left_when_one_closes(self):
        # The window activated after the close holds no config, so the
        # panel keeps showing the one it falls back to.
        config = _gui.controller.app_config
        plain = self.mgr.addSubWindow(QWidget())
        plain.show()
        other = _gui.controller.apps["obsrefl"]
        other.open()
        _settle()
        note = config.dock.titleBarWidget().note
        self.assertNotEqual("Shock tube", note.full_text)
        self.area.setActiveSubWindow(plain)
        other.close()
        _settle()
        self.assertIs(self.app.column, config._stack.currentWidget())
        self.assertEqual("Shock tube", note.full_text)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
