# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import unittest

from solvcon import core, setting
from solvcon.setting import Bool, Choice, Int, Real, Setting


def _reg(*decls):
    """A fresh registry holding ``decls``."""
    reg = core.ToggleRegistry()
    setting.declare(decls, reg)
    return reg


def _flag(key='app.demo.flag', **kw):
    return Setting(key, Bool(), False, doc="A flag.", owner="test", **kw)


def _mode():
    return Setting("pilot.theme.mode", Choice("system", "light", "dark"),
                   default="system", doc="Color scheme.", owner="pilot.theme",
                   category="preference")


class DeclarationTC(unittest.TestCase):

    def test_key_grammar(self):
        valid = core.ToggleRegistry.valid_key
        self.assertTrue(valid("pilot.theme.mode"))
        self.assertTrue(valid("a2.b_c"))
        for bad in ("", "Pilot", "a..b", "a.", ".a", "a.2b", "a-b"):
            self.assertFalse(valid(bad), bad)
        with self.assertRaisesRegex(ValueError, "key grammar"):
            _reg(_flag("Bad.Key"))

    def test_doc_and_owner_are_required(self):
        with self.assertRaisesRegex(ValueError, "doc and owner"):
            _reg(Setting("a.b", Bool(), False, doc="", owner="x"))

    def test_redeclare_compares_the_whole_declaration(self):
        reg = _reg(Setting("app.n", Int(max=10), 1, doc="d", owner="o"))
        with self.assertRaisesRegex(ValueError, "declared differently"):
            setting.declare([Setting("app.n", Int(max=5), 1, doc="d",
                                     owner="o")], reg)
        with self.assertRaisesRegex(ValueError, "declared differently"):
            setting.declare([Setting("app.n", Int(max=10), 1, doc="d",
                                     owner="o", layers=("user",))], reg)

    def test_redeclare(self):
        reg = _reg(_flag())
        setting.declare([_flag()], reg)
        with self.assertRaisesRegex(ValueError, "declared differently"):
            reg.declare(**dict(_flag().fields(), default=True))

    def test_leaf_and_namespace_conflict(self):
        reg = _reg(_flag("a.b"))
        with self.assertRaisesRegex(ValueError, "under the leaf"):
            setting.declare([_flag("a.b.c")], reg)
        with self.assertRaisesRegex(ValueError, "namespace of"):
            setting.declare([_flag("a")], reg)

    def test_invalid_default(self):
        with self.assertRaisesRegex(ValueError, "out of range"):
            _reg(Setting("a.n", Int(min=0, max=3), 5, doc="d", owner="o"))
        with self.assertRaisesRegex(ValueError, "not one of the choices"):
            _reg(Setting("a.c", Choice("x", "y"), "z", doc="d", owner="o"))


class ValueTC(unittest.TestCase):

    def test_types_are_checked(self):
        reg = _reg(_flag(), Setting("a.n", Int(min=1, max=64), 4, doc="d",
                                    owner="o"),
                   Setting("a.x", Real(), 1.0, doc="d", owner="o"))
        with self.assertRaisesRegex(ValueError, "expected a bool"):
            reg["app.demo.flag"] = 1
        with self.assertRaisesRegex(ValueError, "out of range"):
            reg["a.n"] = 65
        with self.assertRaisesRegex(ValueError, "expected an integer"):
            reg["a.n"] = 2.5
        reg["a.x"] = 3
        self.assertEqual(reg["a.x"], 3.0)
        self.assertIsInstance(reg["a.x"], float)

    def test_choice(self):
        reg = _reg(_mode())
        reg["pilot.theme.mode"] = "dark"
        self.assertEqual(reg["pilot.theme.mode"], "dark")
        self.assertEqual(reg.choice_index("pilot.theme.mode"), 2)
        with self.assertRaisesRegex(ValueError, "not one of"):
            reg["pilot.theme.mode"] = "blue"

    def test_undeclared_read_raises(self):
        reg = _reg()
        with self.assertRaisesRegex(IndexError, "not declared"):
            reg["no.such.key"]

    def test_namespace_view(self):
        reg = _reg(_mode(), _flag("pilot.view.keys"))
        view = setting.ns("pilot", reg)
        self.assertEqual(view.theme.mode, "system")
        view.theme.mode = "light"
        self.assertEqual(reg["pilot.theme.mode"], "light")
        # A key named like a method stays reachable by item access.
        self.assertFalse(reg["pilot.view.keys"])


class LayerTC(unittest.TestCase):

    def test_higher_layer_wins_and_explain(self):
        reg = _reg(_mode())
        reg.set("pilot.theme.mode", "dark", layer="user", source="f.json")
        reg.set_text("pilot.theme.mode", "light", layer="session",
                     source="--set")
        self.assertEqual(reg["pilot.theme.mode"], "light")
        ex = reg.explain("pilot.theme.mode")
        self.assertEqual(ex["layer"], "session")
        self.assertEqual(ex["source"], "--set")
        self.assertEqual(ex["default"], "system")
        self.assertEqual(ex["layers"]["user"],
                         {"value": "dark", "source": "f.json"})
        reg.unset("pilot.theme.mode", layer="session")
        self.assertEqual(reg["pilot.theme.mode"], "dark")
        self.assertIn("from the user layer", setting.explain(
            "pilot.theme.mode", reg))

    def test_layers_field_limits_writers(self):
        reg = _reg(_flag(layers=["session", "test"]))
        with self.assertRaisesRegex(ValueError, "runtime layer may not"):
            reg["app.demo.flag"] = True
        reg.set("app.demo.flag", True, layer="session")
        self.assertTrue(reg["app.demo.flag"])

    def test_report(self):
        reg = _reg(_mode(), _flag())
        reg.set("pilot.theme.mode", "dark", layer="user", source="f.json")
        self.assertEqual(reg.report(),
                         "pilot.theme.mode = dark  [user: f.json]\n")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
