# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import solvcon
from solvcon import pilot
from solvcon import testing


class _Case(unittest.TestCase):

    def test_nothing(self):
        pass


def _skip_reason(case):
    return getattr(case, '__unittest_skip_why__', None)


def _pilot_state(enabled):
    cause = None if enabled else ImportError('No module named PySide6')
    return mock.patch.multiple(pilot, enable=enabled, import_error=cause)


class RequiresPilotTC(unittest.TestCase):

    def test_keeps_case_with_pilot(self):
        with _pilot_state(True):
            case = testing.requires_pilot(type('C', (_Case,), {}))
        self.assertIsNone(_skip_reason(case))

    def test_skips_case_without_pilot(self):
        with _pilot_state(False):
            case = testing.requires_pilot(type('C', (_Case,), {}))
        self.assertTrue(case.__unittest_skip__)
        self.assertEqual('pilot is not available: No module named PySide6',
                         _skip_reason(case))


class RequiresLiveWindowTC(unittest.TestCase):

    def _decorate(self, enabled, no_window):
        with _pilot_state(enabled), \
                mock.patch.object(testing, 'NO_LIVE_WINDOW', no_window):
            return testing.requires_live_window(type('C', (_Case,), {}))

    def test_keeps_case_with_pilot_and_window(self):
        self.assertIsNone(_skip_reason(self._decorate(True, False)))

    def test_skips_case_without_window(self):
        reason = _skip_reason(self._decorate(True, True))
        self.assertEqual('pilot windows need a real window surface', reason)

    def test_names_missing_pilot_first(self):
        reason = _skip_reason(self._decorate(False, True))
        self.assertEqual('pilot is not available: No module named PySide6',
                         reason)


@testing.requires_pilot
class DisposeWidgetTC(unittest.TestCase):

    def test_the_widget_and_its_children_go_at_once(self):
        import shiboken6
        from PySide6.QtWidgets import QLabel, QWidget
        pilot.RManager.instance.setUp()
        widget = QWidget()
        child = QLabel(widget)
        testing.dispose_widget(widget)
        self.assertFalse(shiboken6.isValid(widget))
        self.assertFalse(shiboken6.isValid(child))
        # A widget deleted already, by a test or by Qt, is passed over.
        testing.dispose_widget(widget)


class SuiteIsolationTC(unittest.TestCase):

    @unittest.skipIf(solvcon.clinfo.populated,
                     'the pilot reads the configuration before pytest starts')
    def test_a_run_leaves_the_configuration_of_the_user_alone(self):
        # Importing solvcon moves a theme out of an old pilot.ini, so the file
        # changes if anything imports solvcon before the scratch directory.
        with tempfile.TemporaryDirectory() as root:
            config_dir = os.path.join(root, 'solvcon')
            os.mkdir(config_dir)
            path = os.path.join(config_dir, 'pilot.ini')
            text = '[theme]\nmode=dark\n'
            with open(path, 'w') as fobj:
                fobj.write(text)
            env = dict(os.environ, XDG_CONFIG_HOME=root)
            env.pop('SOLVCON_CONFIG_HOME', None)
            target = f'{__file__}::RequiresPilotTC'
            done = subprocess.run(
                [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider',
                 target], env=env, capture_output=True, text=True)
            self.assertEqual(0, done.returncode, done.stdout + done.stderr)
            self.assertEqual(['pilot.ini'], os.listdir(config_dir))
            with open(path) as fobj:
                self.assertEqual(text, fobj.read())

    @testing.requires_pilot
    def test_hides_a_window_but_not_its_children(self):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QLabel, QWidget
        pilot.RManager.instance.setUp()
        with mock.patch.dict(os.environ, SOLVCON_TEST_SHOW_WINDOWS=''):
            isolation = testing.SuiteIsolation(None)
        isolation.pytest_collection_finish()
        self.addCleanup(QApplication.instance().removeEventFilter,
                        isolation._hider)
        window = QWidget()
        self.addCleanup(testing.dispose_widget, window)
        child = QLabel(window)
        window.show()
        hidden = Qt.WidgetAttribute.WA_DontShowOnScreen
        self.assertTrue(window.testAttribute(hidden))
        self.assertFalse(child.testAttribute(hidden))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
