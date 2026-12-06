# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import unittest

from solvcon import core, setting
from solvcon.agent import settings as agent_settings
from solvcon.setting import Choice, Setting


class AgentSettingsTC(unittest.TestCase):

    def setUp(self):
        self.reg = core.ToggleRegistry()
        setting.declare([
            Setting("pilot.theme.mode", Choice("system", "light", "dark"),
                    "system", "Color scheme.", "pilot.theme",
                    category="preference"),
            Setting("pilot.secret.flag", Choice("off", "on"), "off",
                    "Not for the agent.", "pilot",
                    layers=["user", "session"]),
        ], self.reg)
        self.ex = agent_settings.Executor(self.reg, validate_results=True)

    def test_list_and_explain(self):
        r = self.ex.run({"op": "list_settings", "prefix": "pilot.theme."})
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.value["settings"], [{
            "key": "pilot.theme.mode", "value": "system",
            "layer": "default", "doc": "Color scheme."}])
        r = self.ex.run({"op": "explain_setting", "key": "pilot.theme.mode"})
        self.assertEqual(r.value["choices"], ["system", "light", "dark"])

    def test_set_writes_the_runtime_layer_only(self):
        self.reg.set("pilot.theme.mode", "dark", layer="user")
        r = self.ex.run({"op": "set_setting", "key": "pilot.theme.mode",
                         "value": "light"})
        self.assertTrue(r.ok, r.error)
        ex = self.reg.explain("pilot.theme.mode")
        self.assertEqual(ex["layer"], "runtime")
        self.assertEqual(ex["source"], "agent")
        self.assertEqual(ex["layers"]["user"]["value"], "dark")
        r = self.ex.run({"op": "reset_setting", "key": "pilot.theme.mode"})
        self.assertEqual(r.value["value"], "dark")

    def test_refusals(self):
        r = self.ex.run({"op": "set_setting", "key": "pilot.secret.flag",
                         "value": "on"})
        self.assertFalse(r.ok)
        self.assertIn("runtime layer may not", r.error)
        r = self.ex.run({"op": "set_setting", "key": "pilot.theme.mode",
                         "value": "blue"})
        self.assertIn("not one of the choices", r.error)
        r = self.ex.run({"op": "explain_setting", "key": "no.such"})
        self.assertIn("not declared", r.error)
        r = self.ex.run({"op": "reset_setting", "key": "pilot.secret.flag"})
        self.assertFalse(r.ok)
        self.assertIn("runtime layer may not", r.error)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
