# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import importlib.util
import os
import pathlib
import tempfile
import unittest

_PATH = (pathlib.Path(__file__).resolve().parents[1] / 'contrib' / 'lint'
         / 'check_toggles.py')
if not _PATH.exists():
    # An installed package is tested outside the source tree, where the lint
    # script does not exist.
    raise unittest.SkipTest(f'{_PATH} is only in the source tree')
_spec = importlib.util.spec_from_file_location('check_toggles', _PATH)
check_toggles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_toggles)


CPP = '''
void declare(ToggleRegistry & reg)
{
    reg.declare(ToggleSpec{
        .key = "core.debug.check",
        .type = ToggleType::Bool,
        .default_value = false,
        .doc = "Check.",
        .owner = "core",
        .category = ToggleCategory::Debug,
    });
    reg.declare(ToggleSpec{
        .key = "core.exp.fast",
        .doc = "Fast path.",
        .owner = "core",
        .category = ToggleCategory::Experiment,
        .expires = "2026-01-01",
    });
    bool const on = reg.get_as<bool>("core.debug.check");
    bool const typo = reg.get_as<bool>("core.debug.chekc");
}
'''

PY = '''
SETTINGS = [
    Setting("pilot.draw.tool", Choice("select", "line"), "select",
            "The draw tool.", "pilot.draw", category="preference"),
    Setting("pilot.view.grid", Bool(), False, doc="Show the grid.",
            owner="", category="release"),
]
registry()["pilot.draw.tool"]
registry()["agent.backend.local.url"]
reg.declare_family("agent.backend.*", spec)
reg.retire("pilot.tool", "pilot.draw.tool", "2026-06-01")
'''


class CheckTogglesTC(unittest.TestCase):

    def test_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            os.makedirs(root / 'cpp')
            os.makedirs(root / 'solvcon')
            (root / 'cpp' / 'a.cpp').write_text(CPP)
            (root / 'solvcon' / 'a.py').write_text(PY)
            declared, problems = check_toggles.scan(root, '2026-11-22')
        self.assertEqual(sorted(declared), [
            'core.debug.check', 'core.exp.fast', 'pilot.draw.tool',
            'pilot.view.grid'])
        text = '\n'.join(problems)
        self.assertIn('"core.exp.fast" expired on 2026-01-01', text)
        self.assertIn('"pilot.view.grid" needs a doc and an owner', text)
        self.assertIn('the release key "pilot.view.grid" needs an expiry',
                      text)
        self.assertIn('retired key "pilot.tool" was due', text)
        self.assertIn('"core.debug.chekc" matches no declaration', text)
        self.assertNotIn('agent.backend.local.url', text)
        self.assertEqual(len(problems), 5)

    def test_quotes_and_comments(self):
        cpp = r'''
void declare(ToggleRegistry & reg)
{
    reg.declare(ToggleSpec{
        .key = "core.pipe.size",
        // The user's pick, in inches.
        .doc = "A 5\" pipe.",
        .owner = "core",
    });
    reg.declare(ToggleSpec{.key = "core.other", .doc = "d", .owner = "o"});
    reg.get_as<bool>("core.other");
}
'''
        py = ("reg.declare_family('app.knob.*', spec)\n"
              "registry()['app.knob.size']\n")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            os.makedirs(root / 'cpp')
            os.makedirs(root / 'solvcon')
            (root / 'cpp' / 'a.cpp').write_text(cpp)
            (root / 'solvcon' / 'a.py').write_text(py)
            declared, problems = check_toggles.scan(root, '2026-11-22')
        self.assertEqual(sorted(declared), ['core.other', 'core.pipe.size'])
        self.assertEqual(problems, [])

    def test_tree_is_clean(self):
        root = _PATH.parents[2]
        _, problems = check_toggles.scan(root, '2026-11-22')
        self.assertEqual(problems, [])

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
