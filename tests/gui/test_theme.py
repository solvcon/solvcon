# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import json
import os
import re
import unittest

import solvcon
from solvcon import setting, testing

try:
    from solvcon import pilot
    from solvcon.pilot.base import _gui
    from solvcon.pilot.panel import _profiling
    from PySide6 import QtWidgets
    from PySide6.QtGui import QColor, QPalette
except ImportError:
    pilot = None


@testing.requires_live_window
class ThemeManagerTC(unittest.TestCase):
    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()

    def tearDown(self):
        # The manager is a shared singleton, so restore the default mode to
        # keep the tests independent of the order they run in.
        self.mgr.set_theme("system")

    def _window_lightness(self):
        app = QtWidgets.QApplication.instance()
        return app.palette().color(QPalette.Window).lightness()

    def test_platform_is_recognized(self):
        self.assertIn(self.mgr.theme_platform, ("linux", "mac", "windows"))

    def test_dark_mode_paints_a_dark_window(self):
        self.mgr.set_theme("dark")
        self.assertEqual(self.mgr.theme_mode, "dark")
        self.assertEqual(self.mgr.theme_variant, "dark")
        self.assertLess(self._window_lightness(), 100)

    def test_light_mode_paints_a_light_window(self):
        self.mgr.set_theme("light")
        self.assertEqual(self.mgr.theme_mode, "light")
        self.assertEqual(self.mgr.theme_variant, "light")
        self.assertGreater(self._window_lightness(), 150)

    def test_switching_back_and_forth_repaints_each_time(self):
        self.mgr.set_theme("dark")
        dark = self._window_lightness()
        self.mgr.set_theme("light")
        light = self._window_lightness()
        self.assertLess(dark, light)

    def test_unknown_mode_falls_back_to_system(self):
        self.mgr.set_theme("solarized")
        self.assertEqual(self.mgr.theme_mode, "system")


@testing.requires_live_window
class ThemeMenuTC(unittest.TestCase):
    def setUp(self):
        # The theme menu is built in Python by the controller, so build the
        # full bar rather than only the C++ manager.
        self.mgr = _gui.controller.build()
        self.model = self.mgr.menu_model

    def tearDown(self):
        # The manager is a shared singleton, so restore the default mode to
        # keep the tests independent of the order they run in.
        self.mgr.set_theme("system")

    def _window_lightness(self):
        app = QtWidgets.QApplication.instance()
        return app.palette().color(QPalette.Window).lightness()

    def test_theme_menu_lists_the_three_modes(self):
        # The Theme menu also carries the look choices, so filter to the mode
        # actions by their object-name prefix.
        items = [a.text() for a in self.model.menu("View/Theme").actions()
                 if a.objectName().startswith("theme.mode_")]
        self.assertEqual(items, ["Follow system", "Light", "Dark"])

    def test_theme_group_is_exclusive_and_defaults_to_system(self):
        group = self.model.group("theme.mode")
        self.assertEqual(len(group.actions()), 3)
        self.assertTrue(group.isExclusive())
        checked = group.checkedAction()
        self.assertIsNotNone(checked)
        self.assertEqual(checked.objectName(), "theme.mode_system")

    def test_honored_modes_are_enabled_on_this_platform(self):
        # Linux, macOS, and Windows all follow the system and can force a
        # variant, so every mode is offered rather than greyed.
        for mode in ("system", "light", "dark"):
            action = self.model.action("theme.mode_" + mode)
            self.assertTrue(action.isEnabled())

    def test_dark_action_paints_a_dark_window(self):
        self.model.action("theme.mode_dark").trigger()
        self.assertEqual(self.mgr.theme_mode, "dark")
        self.assertEqual(self.mgr.theme_variant, "dark")
        self.assertLess(self._window_lightness(), 100)

    def test_light_action_paints_a_light_window(self):
        self.model.action("theme.mode_light").trigger()
        self.assertEqual(self.mgr.theme_mode, "light")
        self.assertEqual(self.mgr.theme_variant, "light")
        self.assertGreater(self._window_lightness(), 150)

    def test_set_theme_keeps_the_menu_check_in_step(self):
        self.mgr.set_theme("dark")
        group = self.model.group("theme.mode")
        # Scripting the theme should move the radio check too, so the menu
        # never disagrees with the applied palette.
        checked = group.checkedAction()
        self.assertEqual(checked.objectName(), "theme.mode_dark")

    def test_menu_follows_a_higher_layer(self):
        group = self.model.group("theme.mode")
        with setting.override("pilot.theme.mode", "dark"):
            self.assertEqual(group.checkedAction().objectName(),
                             "theme.mode_dark")
            # The click is saved for later but cannot win over the higher
            # layer, so the radio and the palette stay dark and the tooltip
            # says why.
            light = self.model.action("theme.mode_light")
            light.trigger()
            self.assertEqual(self.mgr.theme_mode, "dark")
            self.assertEqual(group.checkedAction().objectName(),
                             "theme.mode_dark")
            self.assertIn("test layer", light.toolTip())
        self.assertEqual(self.mgr.theme_mode, "light")
        self.assertEqual(group.checkedAction().objectName(),
                         "theme.mode_light")


@testing.requires_live_window
class ThemeLookTC(unittest.TestCase):
    def setUp(self):
        # The theme menu is built in Python by the controller, so build the
        # full bar rather than only the C++ manager.
        self.mgr = _gui.controller.build()
        self.model = self.mgr.menu_model
        self.app = QtWidgets.QApplication.instance()

    def tearDown(self):
        # The manager is a shared singleton, so restore the controlled default
        # to keep the tests independent of the order they run in.
        self.mgr.set_look("curated")
        self.mgr.set_theme("system")

    def test_look_menu_lists_the_two_looks(self):
        items = [a.text() for a in self.model.menu("View/Theme").actions()
                 if a.objectName().startswith("theme.look_")]
        self.assertEqual(items, ["System colors", "Curated colors"])

    def test_look_group_is_exclusive_and_defaults_to_curated(self):
        group = self.model.group("theme.look")
        self.assertEqual(len(group.actions()), 2)
        self.assertTrue(group.isExclusive())
        self.assertEqual(group.checkedAction().objectName(),
                         "theme.look_curated")

    def test_both_looks_are_enabled_on_this_platform(self):
        for look in ("system", "curated"):
            self.assertTrue(
                self.model.action("theme.look_" + look).isEnabled())

    def test_curated_look_paints_the_curated_dark_window(self):
        self.mgr.set_look("curated")
        self.mgr.set_theme("dark")
        self.assertEqual(self.mgr.theme_look, "curated")
        self.assertLess(
            self.app.palette().color(QPalette.Window).lightness(), 100)

    def test_system_look_uses_the_native_style_palette(self):
        self.mgr.set_look("system")
        self.assertEqual(self.mgr.theme_look, "system")
        native = self.app.style().standardPalette().color(QPalette.Window)
        self.assertEqual(self.app.palette().color(QPalette.Window), native)

    def test_look_menu_check_follows_scripting(self):
        self.mgr.set_look("system")
        group = self.model.group("theme.look")
        self.assertEqual(group.checkedAction().objectName(),
                         "theme.look_system")


@testing.requires_live_window
class ThemePolishTC(unittest.TestCase):
    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()
        self.app = QtWidgets.QApplication.instance()

    def tearDown(self):
        self.mgr.set_look("curated")
        self.mgr.set_theme("system")

    def test_accent_role_matches_the_highlight(self):
        self.mgr.set_look("curated")
        self.mgr.set_theme("light")
        pal = self.app.palette()
        self.assertEqual(pal.color(QPalette.Accent),
                         pal.color(QPalette.Highlight))

    def test_curated_look_adds_a_supplemental_stylesheet(self):
        self.mgr.set_look("curated")
        self.assertIn("QToolTip", self.app.styleSheet())

    def test_system_look_clears_the_stylesheet(self):
        self.mgr.set_look("system")
        self.assertEqual(self.app.styleSheet(), "")

    def test_mode_and_look_persist_across_sessions(self):
        self.mgr.set_theme("dark")
        self.mgr.set_look("system")
        # A new session reads these back through the same store to start on the
        # last chosen theme.
        path = os.path.join(os.environ["SOLVCON_CONFIG_HOME"],
                            "settings.json")
        with open(path, encoding="utf-8") as fobj:
            saved = json.load(fobj)["settings"]
        self.assertEqual(saved["pilot.theme.mode"], "dark")
        self.assertEqual(saved["pilot.theme.look"], "system")

    def test_session_override_shadows_the_saved_choice(self):
        reg = solvcon.core.ToggleRegistry.instance
        self.mgr.set_theme("dark")
        reg.set("pilot.theme.mode", "light", layer="session",
                source="--set")
        try:
            self.app.processEvents()
            self.assertEqual(self.mgr.theme_mode, "light")
            # The user's pick is saved but the override stays in force.
            self.mgr.set_theme("dark")
            self.assertEqual(self.mgr.theme_mode, "light")
            ex = reg.explain("pilot.theme.mode")
            self.assertEqual(ex["layers"]["user"]["value"], "dark")
        finally:
            reg.unset("pilot.theme.mode", layer="session")
            self.app.processEvents()
        self.assertEqual(self.mgr.theme_mode, "dark")


@testing.requires_live_window
class ThemeCanvasTC(unittest.TestCase):
    """The 2D canvas fills every pixel itself instead of letting the style
    paint a widget, so it follows the theme only because the manager hands it
    the canvas colors on creation and again on each switch.
    """

    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()
        self.app = QtWidgets.QApplication.instance()

    def tearDown(self):
        # The manager is a shared singleton, so restore the default mode to
        # keep the tests independent of the order they run in.
        self.mgr.set_theme("system")

    @staticmethod
    def _backdrop_lightness(canvas):
        return QColor(*canvas.canvasPalette["background"]).lightness()

    def test_an_open_canvas_follows_a_later_switch(self):
        # The canvas is opened first and the theme changed after, the path
        # that used to leave a dark canvas sitting in a light window.
        canvas = self.mgr.add2DWidget()
        self.mgr.set_theme("dark")
        self.assertLess(self._backdrop_lightness(canvas), 100)
        self.mgr.set_theme("light")
        self.assertGreater(self._backdrop_lightness(canvas), 150)

    def test_a_new_canvas_starts_on_the_current_theme(self):
        # A canvas opened after the switch must not wait for the next one.
        self.mgr.set_theme("dark")
        dark = self._backdrop_lightness(self.mgr.add2DWidget())
        self.mgr.set_theme("light")
        light = self._backdrop_lightness(self.mgr.add2DWidget())
        self.assertLess(dark, light)

    def test_the_canvas_is_a_sheet_rather_than_more_chrome(self):
        # Under the light theme the drawing surface is brighter than the
        # window around it, so the canvas reads as paper on a desk instead of
        # merging into the panels.
        self.mgr.set_theme("light")
        canvas = self.mgr.add2DWidget()
        self.assertGreater(
            self._backdrop_lightness(canvas),
            self.app.palette().color(QPalette.Window).lightness())


@testing.requires_live_window
class ThemeConsolePanelTC(unittest.TestCase):
    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()
        self.app = QtWidgets.QApplication.instance()

    def tearDown(self):
        # The manager is a shared singleton, so restore the default mode to
        # keep the tests independent of the order they run in.
        self.mgr.set_theme("system")

    def _command_dock(self):
        for dock in self.mgr.mainWindow.findChildren(QtWidgets.QDockWidget):
            if "Console" == dock.windowTitle():
                return dock
        self.fail("the console dock is not in the main window")

    def _command_edits(self):
        # The composer is the one plain-text editor under the dock. Deliver
        # the posted palette-change events and polish it so its palette
        # resolves against the current application palette before it is
        # read. Polishing every text edit in the process instead would
        # repolish widgets this test says nothing about.
        self.app.processEvents()
        edits = self._command_dock().findChildren(QtWidgets.QPlainTextEdit)
        self.assertEqual(len(edits), 1)
        for edit in edits:
            edit.ensurePolished()
        return edits

    def test_composer_does_not_force_its_own_text_palette(self):
        # The composer never overrides the Text or Base brush, so it follows
        # the application theme like every other widget.
        active = QPalette.Active
        for edit in self._command_edits():
            palette = edit.palette()
            self.assertFalse(palette.isBrushSet(active, QPalette.Text))
            self.assertFalse(palette.isBrushSet(active, QPalette.Base))

    def test_composer_text_is_light_under_the_dark_theme(self):
        self.mgr.set_theme("dark")
        for edit in self._command_edits():
            self.assertGreater(
                edit.palette().color(QPalette.Text).lightness(), 150)

    def test_composer_text_is_dark_under_the_light_theme(self):
        self.mgr.set_theme("light")
        for edit in self._command_edits():
            self.assertLess(
                edit.palette().color(QPalette.Text).lightness(), 100)


@testing.requires_live_window
class ThemePanelTC(unittest.TestCase):
    """A dock panel mixes the shades the palette does not give it into a
    style sheet of its own, so it follows the theme only because the switch
    reaches it as a palette change.

    That the shades come off the palette at all is
    ``tests/test_pilot_panel_style.py``'s subject; this is the switch.
    """

    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()

    def tearDown(self):
        # The manager is a shared singleton, so restore the default mode to
        # keep the tests independent of the order they run in.
        self.mgr.set_theme("system")

    @staticmethod
    def _sheet_lightness(tree):
        """The average lightness of the colors the tree's rules name."""
        colors = re.findall(r"#[0-9a-fA-F]{6}", tree.styleSheet())
        return sum(QColor(name).lightness() for name in colors) / len(colors)

    def test_an_open_profiling_tree_follows_a_later_switch(self):
        # The tree is built first and the theme changed after, the path that
        # used to leave a dark tree sitting in a light panel.
        tree = _profiling._ResultTree()
        self.mgr.set_theme("dark")
        dark = self._sheet_lightness(tree)
        self.mgr.set_theme("light")
        self.assertLess(dark, self._sheet_lightness(tree))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
