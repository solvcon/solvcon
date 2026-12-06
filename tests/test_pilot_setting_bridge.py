# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""
Tests for the binding between a Qt widget and a declared setting.
"""

import gc
import unittest
import weakref

from solvcon import core, setting, testing
from solvcon.setting import Bool, Choice, Int, Setting

try:
    from solvcon import pilot
    if pilot.enable:
        from PySide6 import QtCore, QtGui, QtWidgets
        from solvcon.pilot.base._setting_bridge import bind_setting
except ImportError:
    pilot = None


@testing.requires_pilot
class SettingBridgeTC(unittest.TestCase):

    def setUp(self):
        self.mgr = pilot.RManager.instance.setUp()
        self.reg = core.ToggleRegistry()
        setting.declare([
            Setting("pilot.draw.tool", Choice("select", "line", "rectangle"),
                    "select", "The active draw tool.", "pilot.draw",
                    category="preference"),
            Setting("pilot.view.grid", Bool(), False, "Show the grid.",
                    "pilot.view"),
            Setting("pilot.view.ticks", Int(min=2, max=20), 5,
                    "Ticks per axis.", "pilot.view"),
        ], self.reg)
        self.window = QtWidgets.QWidget()

    def tearDown(self):
        self.window.deleteLater()
        QtWidgets.QApplication.processEvents()

    def _drain(self):
        QtWidgets.QApplication.processEvents()

    def _group(self):
        group = QtGui.QActionGroup(self.window)
        for name in ("select", "line", "rectangle"):
            act = QtGui.QAction(name.title(), self.window)
            act.setCheckable(True)
            act.setData(name)
            group.addAction(act)
        return group

    def test_action_group_binds_a_choice(self):
        group = self._group()
        bind_setting(group, "pilot.draw.tool", registry=self.reg, save=False)
        self.assertTrue(group.actions()[0].isChecked())
        group.actions()[2].trigger()
        self.assertEqual(self.reg["pilot.draw.tool"], "rectangle")
        self.assertEqual(self.reg.explain("pilot.draw.tool")["layer"], "user")
        # A change from elsewhere reaches the widget on the UI thread.
        self.reg.set("pilot.draw.tool", "line", layer="runtime")
        self._drain()
        self.assertTrue(group.actions()[1].isChecked())

    def test_override_snaps_back_and_says_why(self):
        box = QtWidgets.QCheckBox("Grid", self.window)
        box.setToolTip("Show the grid")
        bind_setting(box, "pilot.view.grid", registry=self.reg, save=False)
        self.reg.set("pilot.view.grid", True, layer="session",
                     source="--set")
        self._drain()
        self.assertTrue(box.isChecked())
        self.assertIn("session layer (--set)", box.toolTip())
        box.setChecked(False)
        self.assertTrue(box.isChecked())
        self.assertFalse(self.reg.explain(
            "pilot.view.grid")["layers"]["user"]["value"])
        self.reg.unset("pilot.view.grid", layer="session")
        self._drain()
        self.assertFalse(box.isChecked())
        self.assertEqual(box.toolTip(), "Show the grid")

    def test_combo_and_spin(self):
        combo = QtWidgets.QComboBox(self.window)
        for name in ("select", "line", "rectangle"):
            combo.addItem(name.title(), name)
        spin = QtWidgets.QSpinBox(self.window)
        spin.setRange(0, 100)
        bind_setting(combo, "pilot.draw.tool", registry=self.reg, save=False)
        bind_setting(spin, "pilot.view.ticks", registry=self.reg, save=False)
        self.assertEqual(spin.value(), 5)
        combo.activated.emit(1)
        self.assertEqual(self.reg["pilot.draw.tool"], "line")
        spin.setValue(8)
        self.assertEqual(self.reg["pilot.view.ticks"], 8)
        # A value the setting rejects never reaches the registry, and the
        # widget goes back to the effective value.
        spin.setValue(50)
        self.assertEqual(self.reg["pilot.view.ticks"], 8)
        self.assertEqual(spin.value(), 8)

    def test_destroyed_widget_releases_the_bridge(self):
        box = QtWidgets.QCheckBox("Grid", self.window)
        bridge = weakref.ref(bind_setting(box, "pilot.view.grid",
                                          registry=self.reg, save=False))
        box.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(
            None, QtCore.QEvent.DeferredDelete)
        del box
        gc.collect()
        self.assertIsNone(bridge())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
