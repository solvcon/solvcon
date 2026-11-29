# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""The chrome of the sub-windows, of the dock panels, and of the tabbed
view: one bar drawn from the palette, its buttons, and the note of a
panel."""

import os
import unittest

try:
    from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
    from PySide6.QtGui import QAction, QContextMenuEvent, QHoverEvent
    from PySide6.QtWidgets import (QApplication, QDockWidget, QTabBar,
                                   QWidget)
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


@unittest.skipIf(pilot is None or not pilot.enable, "pilot is disabled")
class TabbedChromeTC(unittest.TestCase):

    def setUp(self):
        self.mgr = _gui.controller.build()
        self.mgr.show()
        # Earlier tests may leave the main window narrower than the tabs.
        self.saved_size = self.mgr.mainWindow.size()
        self.mgr.mainWindow.resize(1400, 900)
        self.area = self.mgr.mdiArea
        self.area.closeAllSubWindows()
        for name in ("obsrefl", "shocktube"):
            _gui.controller.apps[name].open()
        self.tabbed = next(
            a for a in self.mgr.mainWindow.findChildren(QAction)
            if "window.layout.tabbed" == a.objectName())
        self.metrics = _style.chrome_metrics()
        self._set_tabbed(True)

    def tearDown(self):
        self._set_tabbed(False)
        self.area.closeAllSubWindows()
        self.mgr.mainWindow.resize(self.saved_size)
        _settle()

    def _set_tabbed(self, on):
        self.tabbed.setChecked(on)
        _settle()

    def _bar(self):
        return next(b for b in self.area.findChildren(QTabBar)
                    if b.isVisible())

    def _assert_closes_on_the_right(self, bar):
        side, margin = self.metrics['button_side'], self.metrics['bar_margin']
        for index in range(bar.count()):
            self.assertIsNone(bar.tabButton(index, QTabBar.LeftSide))
            button = bar.tabButton(index, QTabBar.RightSide)
            rect = bar.tabRect(index)
            self.assertEqual(side, button.width())
            self.assertEqual(rect.right() - margin, button.geometry().right())
            self.assertEqual(rect.center().y(), button.geometry().center().y())

    def test_the_tab_bar_takes_the_height_of_the_bar(self):
        bar = self._bar()
        self.assertEqual(self.metrics['bar_height'], bar.height())
        self.assertFalse(bar.expanding())

    def test_a_tab_takes_its_close_button_on_the_right(self):
        self._assert_closes_on_the_right(self._bar())

    def test_a_tab_sizes_to_its_title_within_the_range(self):
        bar = self._bar()
        widths = [bar.tabRect(i).width() for i in range(bar.count())]
        for width in widths:
            self.assertLessEqual(self.metrics['tab_min_width'], width)
            self.assertLessEqual(width, self.metrics['tab_max_width'])
        # The titles differ in length, so do the tabs: none stretches.
        self.assertNotEqual(widths[0], widths[1])
        self.assertLess(sum(widths), bar.width())
        # The style elides the title as it draws it, in the chrome type;
        # the bar would elide it ahead in its own, larger font.
        self.assertEqual(Qt.ElideNone, bar.elideMode())
        self.assertEqual("Shock tube: Sod", bar.tabText(1))

    def test_a_right_click_on_a_tab_offers_its_window_to_detach(self):
        # The bar of a sub-window and its detach button are hidden while
        # the area shows tabs; the menu of the tab, which the area opens,
        # carries Detach first.
        bar = self._bar()
        seen, owners = [], []
        for sub in self.area.subWindowList():
            menu = sub.systemMenu()

            def read_and_close(menu=menu, sub=sub):
                seen.append([a.text() for a in menu.actions()
                             if a.isVisible()])
                owners.append(sub)
                # The area runs the menu in a loop of its own.
                QTimer.singleShot(0, menu.close)

            menu.aboutToShow.connect(read_and_close)

        def close_any_popup():
            popup = QApplication.activePopupWidget()
            if popup is not None:
                popup.close()

        # Any other menu would run its loop with nothing to end it.
        guard = QTimer(bar)
        guard.timeout.connect(close_any_popup)
        guard.start(500)
        point = bar.tabRect(0).center()
        QApplication.sendEvent(bar, QContextMenuEvent(
            QContextMenuEvent.Mouse, point, bar.mapToGlobal(point)))
        guard.stop()
        self.assertEqual(1, len(seen))
        self.assertIs(self.area.subWindowList()[0], owners[0])
        self.assertEqual("Detach to Own Window", seen[0][0])
        self.assertNotIn("&Move", seen[0])

    def test_a_tab_added_later_takes_the_chrome_close_button(self):
        sub = self.mgr.addSubWindow(QWidget())
        sub.setWindowTitle("Plain")
        sub.show()
        _settle()
        bar = self._bar()
        self.assertEqual(3, bar.count())
        self._assert_closes_on_the_right(bar)
        self.assertTrue(
            bar.tabButton(2, QTabBar.RightSide).property("solvconChrome"))
        sub.close()

    def test_the_tab_bar_comes_back_dressed_and_its_close_buttons_work(self):
        # The area makes a new bar each time the view turns tabbed, and from
        # the second time adds the tabs, with their close buttons on the
        # side of the platform, before the bar is dressed. The bar finds
        # the button of a tab on the side the style names, so a button left
        # on the other side would close nothing.
        self._set_tabbed(False)
        self._set_tabbed(True)
        bar = self._bar()
        self._assert_closes_on_the_right(bar)
        title = bar.tabText(0)
        bar.tabButton(0, QTabBar.RightSide).click()
        _settle()
        self.assertNotIn(title, [s.windowTitle()
                                 for s in self.area.subWindowList()])

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
