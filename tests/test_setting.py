# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import json
import os
import random
import tempfile
import threading
import time
import unittest

try:
    import fcntl
except ImportError:
    fcntl = None

import solvcon
from solvcon import core, setting
from solvcon.setting import Bool, Choice, Int, Real, Setting, String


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

    def test_string_cannot_be_live(self):
        with self.assertRaisesRegex(ValueError, "cannot be live"):
            _reg(Setting("a.s", String(), "", doc="d", owner="o",
                         mode="live"))
        reg = _reg(Setting("a.s", String(), "x", doc="d", owner="o"))
        self.assertEqual(reg.spec("a.s")["mode"], "lookup")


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

    def test_shadowed_write_fires_nothing(self):
        reg = _reg(_mode())
        seen = []
        watch = reg.on_change("pilot.theme.mode", seen.append)
        reg.set("pilot.theme.mode", "light", layer="session")
        reg.set("pilot.theme.mode", "dark", layer="user")
        self.assertEqual(reg["pilot.theme.mode"], "light")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["new"], "light")
        self.assertTrue(watch.active)

    def test_layers_field_limits_writers(self):
        reg = _reg(_flag(layers=["session", "test"]))
        with self.assertRaisesRegex(ValueError, "runtime layer may not"):
            reg["app.demo.flag"] = True
        reg.set("app.demo.flag", True, layer="session")
        self.assertTrue(reg["app.demo.flag"])

    def test_session_sources(self):
        reg = _reg(_mode(), Setting("a.n", Int(), 1, doc="d", owner="o"))
        env = {"SOLVCON_SETTINGS": json.dumps({"a.n": 5,
                                               "pilot.theme.mode": "dark"})}
        rest = setting.apply_session(
            ["prog", "--set", "pilot.theme.mode=light", "--set=a.n=7", "x"],
            env, reg)
        self.assertEqual(rest, ["prog", "x"])
        self.assertEqual(reg["pilot.theme.mode"], "light")
        self.assertEqual(reg["a.n"], 7)
        self.assertEqual(reg.explain("a.n")["source"], "--set")

    def test_bad_session_value_is_reported_not_raised(self):
        reg = _reg(Setting("a.n", Int(), 1, doc="d", owner="o"))
        reg.apply_set_arguments(["a.n=many"])
        self.assertEqual(reg["a.n"], 1)
        (warning,) = reg.warnings()
        self.assertEqual(warning["key"], "a.n")
        self.assertIn("not an integer", warning["message"])

    def test_override(self):
        reg = _reg(_flag())
        with setting.override("app.demo.flag", True, reg):
            self.assertTrue(reg["app.demo.flag"])
            self.assertEqual(reg.explain("app.demo.flag")["layer"], "test")
        self.assertFalse(reg["app.demo.flag"])

    def test_report(self):
        reg = _reg(_mode(), _flag())
        reg.set("pilot.theme.mode", "dark", layer="user", source="f.json")
        self.assertEqual(reg.report(),
                         "pilot.theme.mode = dark  [user: f.json]\n")


class ModeTC(unittest.TestCase):

    def test_latched(self):
        reg = _reg(Setting("core.threads", Int(min=1), 4, doc="Threads.",
                           owner="core", mode="latched"))
        reg.set("core.threads", 8, layer="session")
        self.assertEqual(reg["core.threads"], 8)
        # After the first read only a saved user change is accepted, and it
        # waits for a restart.
        reg.set("core.threads", 2, layer="user")
        self.assertEqual(reg["core.threads"], 8)
        self.assertTrue(reg.explain("core.threads")["restart_pending"])
        with self.assertRaisesRegex(ValueError, "latched"):
            reg["core.threads"] = 16

    def test_latched_user_reset_waits_for_restart(self):
        reg = _reg(Setting("core.threads", Int(min=1), 4, doc="Threads.",
                           owner="core", mode="latched"))
        reg.set("core.threads", 8, layer="user", source="settings.json")
        self.assertEqual(reg["core.threads"], 8)
        reg.unset("core.threads", layer="user")
        ex = reg.explain("core.threads")
        self.assertEqual((ex['value'], ex['source']), (8, "settings.json"))
        self.assertTrue(ex["restart_pending"])

    def test_override_releases_a_latched_key(self):
        reg = _reg(Setting("core.threads", Int(min=1), 4, doc="Threads.",
                           owner="core", mode="latched"))
        with setting.override("core.threads", 2, reg):
            self.assertEqual(reg["core.threads"], 2)
        self.assertEqual(reg["core.threads"], 4)
        self.assertEqual(reg.explain("core.threads")["layer"], "default")


class PendingTC(unittest.TestCase):

    def test_late_declaration_applies_pending(self):
        reg = _reg()
        reg.apply_set_arguments(["app.late.n=3"])
        self.assertEqual(reg.pending_keys(), ["app.late.n"])
        with self.assertRaisesRegex(IndexError, "pending value"):
            reg["app.late.n"]
        setting.declare([Setting("app.late.n", Int(), 1, doc="d",
                                 owner="o")], reg)
        self.assertEqual(reg["app.late.n"], 3)
        self.assertEqual(reg.pending_keys(), [])

    def test_settle_reports_typos_and_rejected_values(self):
        reg = _reg(_mode())
        reg.apply_set_arguments(["pilot.theme.mode=drak",
                                 "pilot.theme.mod=dark"])
        lines = setting.settle(reg)
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^pilot\.theme\.mode \(--set\): ")
        self.assertEqual(lines[1], "pilot.theme.mod: matches no declared "
                                   "setting; the value is ignored")
        # Each is told once.
        self.assertEqual(reg.warnings(), [])
        self.assertTrue(reg.settled)

    def test_settle(self):
        reg = _reg()
        reg.apply_set_arguments(["app.typo=1"])
        self.assertEqual(reg.settle(), ["app.typo"])
        with self.assertRaisesRegex(ValueError, "not declared"):
            reg["app.other"] = 1
        reg2 = _reg()
        reg2.apply_set_arguments(["app.typo=1"])
        with self.assertRaisesRegex(RuntimeError, "app.typo"):
            reg2.settle(strict=True)

    def test_family(self):
        reg = _reg()
        reg.apply_set_arguments(["agent.backend.local.url=http://x"])
        setting.declare_family(
            "agent.backend.*",
            Setting("", String(), "", doc="A backend knob.", owner="agent"),
            reg)
        self.assertEqual(reg["agent.backend.local.url"], "http://x")
        reg["agent.backend.remote.model"] = "m1"
        self.assertEqual(reg.spec("agent.backend.remote.model")["owner"],
                         "agent")

    def test_nested_family_takes_the_longest_prefix(self):
        reg = _reg()
        setting.declare_family(
            "app.*", Setting("", Bool(), False, doc="d", owner="o"), reg)
        setting.declare_family(
            "app.solver.*", Setting("", Int(), 1, doc="d", owner="o"), reg)
        reg["app.solver.steps"] = 5
        self.assertEqual(reg["app.solver.steps"], 5)
        reg["app.verbose"] = True
        self.assertIs(reg["app.verbose"], True)

    def test_retired_key(self):
        reg = _reg(_mode())
        reg.retire("pilot.theme", "pilot.theme.mode", "2999-01-01")
        reg.set("pilot.theme", "dark", layer="user")
        self.assertEqual(reg["pilot.theme.mode"], "dark")
        self.assertIn("retired", reg.warnings()[0]["message"])
        reg.retire("pilot.old", "pilot.theme.mode", "2000-01-01")
        with self.assertRaisesRegex(ValueError, "removed on 2000-01-01"):
            reg["pilot.old"] = "dark"


class BatchTC(unittest.TestCase):

    def test_batch_fires_each_key_once(self):
        reg = _reg(_mode(), _flag())
        seen = []
        watch = reg.on_change("", seen.append)
        with setting.batch(reg):
            reg["pilot.theme.mode"] = "dark"
            reg["pilot.theme.mode"] = "light"
            reg["app.demo.flag"] = True
            # Nothing is applied until the batch exits.
            self.assertEqual(reg["pilot.theme.mode"], "system")
            self.assertEqual(seen, [])
        self.assertEqual(sorted(c["key"] for c in seen),
                         ["app.demo.flag", "pilot.theme.mode"])
        mode = [c for c in seen if c["key"] == "pilot.theme.mode"][0]
        self.assertEqual((mode["old"], mode["new"]), ("system", "light"))
        del watch

    def test_failed_batch_applies_nothing(self):
        reg = _reg(_mode())
        with self.assertRaises(ValueError):
            with setting.batch(reg):
                reg["pilot.theme.mode"] = "dark"
                reg["pilot.theme.mode"] = "blue"
        self.assertEqual(reg["pilot.theme.mode"], "system")

    def test_batch_checks_every_write_before_applying(self):
        reg = _reg(_mode(), Setting("app.n", Int(), 1, doc="d", owner="o",
                                    layers=("user", "runtime")))
        seen = []
        watch = reg.on_change("", seen.append)
        with self.assertRaisesRegex(ValueError, "session layer may not"):
            with setting.batch(reg):
                reg["pilot.theme.mode"] = "dark"
                reg.set("app.n", 2, layer="session")
        self.assertEqual(reg["pilot.theme.mode"], "system")
        self.assertEqual(seen, [])
        del watch

    def test_aborted_inner_batch_keeps_the_outer(self):
        reg = _reg(_mode(), _flag())
        with setting.batch(reg):
            reg["pilot.theme.mode"] = "dark"
            try:
                with setting.batch(reg):
                    reg["app.demo.flag"] = True
                    raise KeyError("inner")
            except KeyError:
                pass
            self.assertEqual(reg["pilot.theme.mode"], "system")
        self.assertEqual(reg["pilot.theme.mode"], "dark")
        self.assertFalse(reg["app.demo.flag"])

    def test_prefix_subscription(self):
        reg = _reg(_mode(), _flag("pilot.view.axis"), _flag())
        seen = []
        watch = reg.on_change("pilot.", lambda c: seen.append(c["key"]))
        reg["pilot.theme.mode"] = "dark"
        reg["pilot.view.axis"] = True
        reg["app.demo.flag"] = True
        self.assertEqual(seen, ["pilot.theme.mode", "pilot.view.axis"])
        watch.unsubscribe()
        reg["pilot.theme.mode"] = "light"
        self.assertEqual(len(seen), 2)


class FileTC(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "settings.json")

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, data):
        with open(self.path, "w", encoding="utf-8") as fobj:
            fobj.write(data if isinstance(data, str) else json.dumps(data))

    def _read(self):
        with open(self.path, encoding="utf-8") as fobj:
            return json.load(fobj)

    def test_round_trip_keeps_unknown_keys(self):
        self._write({"format": 1, "settings": {
            "pilot.theme.mode": "dark", "future.key": [1, 2],
            "other.key": 3}})
        reg = _reg(_mode(), _flag())
        reg.load_user_file(self.path)
        self.assertEqual(reg["pilot.theme.mode"], "dark")
        self.assertEqual(reg.explain("pilot.theme.mode")["source"],
                         self.path)
        reg.set("app.demo.flag", True, layer="user")
        # Session and runtime values never reach the file.
        reg.set("pilot.theme.mode", "light", layer="session")
        reg.save_user_file()
        self.assertEqual(self._read(), {"format": 1, "settings": {
            "app.demo.flag": True, "future.key": [1, 2], "other.key": 3,
            "pilot.theme.mode": "dark"}})

    def test_save_merges_with_another_writer(self):
        self._write({"format": 1, "settings": {}})
        one = _reg(_mode(), _flag())
        two = _reg(_mode(), _flag())
        one.load_user_file(self.path)
        two.load_user_file(self.path)
        one.set("pilot.theme.mode", "dark", layer="user")
        two.set("app.demo.flag", True, layer="user")
        one.save_user_file()
        two.save_user_file()
        self.assertEqual(self._read()["settings"], {
            "app.demo.flag": True, "pilot.theme.mode": "dark"})
        # Unsetting a user value removes it from the file.
        one.unset("pilot.theme.mode", layer="user")
        one.save_user_file()
        self.assertEqual(self._read()["settings"], {"app.demo.flag": True})

    @unittest.skipIf(fcntl is None, "the file lock is POSIX only")
    def test_write_during_a_save_reaches_the_next_save(self):
        self._write({"format": 1, "settings": {}})
        reg = _reg(_mode())
        reg.load_user_file(self.path)
        reg.set("pilot.theme.mode", "dark", layer="user")
        # Hold the save at its file lock, after it has taken its snapshot of
        # the dirty keys, and change the key meanwhile.
        with open(self.path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            saver = threading.Thread(target=reg.save_user_file)
            saver.start()
            # Nothing signals that the save has reached the lock, so wait. A
            # heavily loaded machine may need longer, and the test then fails
            # spuriously.
            time.sleep(0.3)
            reg.set("pilot.theme.mode", "light", layer="user")
            fcntl.flock(lock, fcntl.LOCK_UN)
        saver.join()
        self.assertEqual(self._read()["settings"],
                         {"pilot.theme.mode": "dark"})
        reg.save_user_file()
        self.assertEqual(self._read()["settings"],
                         {"pilot.theme.mode": "light"})

    def test_bad_file_never_raises(self):
        self._write('{"format": 1, "settings": {"pilot.theme.mode": }')
        reg = _reg(_mode())
        reg.load_user_file(self.path)
        self.assertEqual(reg["pilot.theme.mode"], "system")
        (warning,) = reg.warnings()
        self.assertIn("line 1 column", warning["message"])

    def test_bad_value_keeps_default(self):
        self._write({"format": 1, "settings": {"pilot.theme.mode": "blue"}})
        reg = _reg(_mode())
        reg.load_user_file(self.path)
        self.assertEqual(reg["pilot.theme.mode"], "system")
        self.assertEqual(reg.warnings()[0]["source"], self.path)

    def test_newer_format_is_read_only(self):
        self._write({"format": 99, "settings": {"pilot.theme.mode": "dark"}})
        reg = _reg(_mode())
        reg.load_user_file(self.path)
        self.assertEqual(reg["pilot.theme.mode"], "dark")
        reg.set("pilot.theme.mode", "light", layer="user")
        with self.assertRaisesRegex(RuntimeError, "newer format"):
            reg.save_user_file()

    def test_pending_user_value_survives_save(self):
        self._write({"format": 1, "settings": {"app.later.n": 2}})
        reg = _reg(_flag())
        reg.load_user_file(self.path)
        reg.set("app.demo.flag", True, layer="user")
        reg.save_user_file()
        self.assertEqual(self._read()["settings"]["app.later.n"], 2)

    def test_parser_survives_mutations(self):
        text = json.dumps({"format": 1, "settings": {
            "pilot.theme.mode": "dark", "a.b": [1, {"c": "\u00e9"}],
            "a.n": -1.5e3}})
        rng = random.Random(1022)
        alphabet = '{}[]",:\\0123456789.eE+-truefalsn \t\n\u00e9'
        for _ in range(2000):
            chars = list(text)
            for _ in range(rng.randint(1, 4)):
                pos = rng.randrange(len(chars))
                op = rng.randrange(3)
                if op == 0:
                    del chars[pos]
                elif op == 1:
                    chars.insert(pos, rng.choice(alphabet))
                else:
                    chars[pos] = rng.choice(alphabet)
            self._write("".join(chars))
            reg = _reg(_mode())
            reg.load_user_file(self.path)
            self.assertIn(reg["pilot.theme.mode"], ("system", "dark"))
        self._write("[" * 100000)
        reg = _reg(_mode())
        reg.load_user_file(self.path)
        self.assertIn("too deep", reg.warnings()[0]["message"])

    def test_config_home_matches_python(self):
        self.assertEqual(core.ToggleRegistry.config_home(),
                         solvcon.config.Config.config_home())


class HygieneTC(unittest.TestCase):

    def test_unread_keys(self):
        reg = _reg(_flag("a.read"), _flag("a.unread"),
                   _flag("a.gui", gui_only=True))
        reg["a.read"]
        self.assertEqual(reg.unread_keys(), ["a.unread"])

    def test_lifecycle(self):
        reg = _reg(_flag("a.rel", category="release"),
                   _flag("a.exp", category="experiment",
                         expires="2026-01-01"),
                   _flag("a.ok", category="experiment",
                         expires="2027-01-01"))
        reg.retire("a.gone", "a.ok", "2026-06-01")
        self.assertEqual(reg.check_lifecycle("2026-11-22"), [
            "a.exp: expired on 2026-01-01",
            "a.rel: a release key needs an expiry date",
            "a.gone: retired key past its removal date 2026-06-01"])

    def test_run_record(self):
        reg = _reg(_mode(), _flag())
        reg.set("pilot.theme.mode", "dark", layer="session", source="--set")
        record = setting.run_record({"mach": 3.0}, reg)
        self.assertEqual(record["parameters"], {"mach": 3.0})
        self.assertEqual(record["settings"], {"pilot.theme.mode": {
            "value": "dark", "layer": "session", "source": "--set"}})

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
