# Copyright (c) 2023, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

import os
import unittest

import numpy as np

__all__ = [
    'TestBase',
    'NO_LIVE_WINDOW',
    'requires_pilot',
    'requires_live_window',
    'dispose_widget',
    'SuiteIsolation',
]


class TestBase:

    def assert_allclose(self, *args, **kw):
        if 'rtol' not in kw:
            kw['rtol'] = 1.e-12
        return np.testing.assert_allclose(*args, **kw)


# The offscreen platform cannot back a live window; neither can the headless
# Windows CI runner, whose WARP software rasterizer faults on one.
NO_LIVE_WINDOW = ((os.getenv('QT_QPA_PLATFORM') or '').startswith('offscreen')
                  or ('nt' == os.name and bool(os.getenv('GITHUB_ACTIONS'))))


def _missing_pilot():
    # Import on use, so a test module that needs no GUI never loads the pilot.
    from . import pilot
    if pilot.enable:
        return None
    return f'pilot is not available: {pilot.import_error}'


def requires_pilot(obj):
    """Skip a test case or method when the pilot GUI is not available."""
    reason = _missing_pilot()
    if reason is None:
        return obj
    return unittest.skip(reason)(obj)


def requires_live_window(obj):
    """Skip unless the pilot runs and can map a real top-level window."""
    reason = _missing_pilot()
    if reason is not None:
        return unittest.skip(reason)(obj)
    if NO_LIVE_WINDOW:
        return unittest.skip('pilot windows need a real window surface')(obj)
    return obj


def dispose_widget(widget):
    """Delete a widget a test built, at once, rather than leave it to the
    collector.

    A widget class that overrides ``event()`` in Python runs Python while Qt
    walks every widget in a theme repolish, so the collector can run there
    too.  A leaked widget it frees then is one Qt is still walking, and the
    pilot crashes.

    :param widget: The widget, which may already be deleted.
    """
    import shiboken6
    if shiboken6.isValid(widget):
        shiboken6.delete(widget)


class SuiteIsolation:
    """A pytest plugin for test suite isolation: it keeps a whole run of GUI
    tests off the screen and out of the user's configuration.

    Importing solvcon already reads the configuration, and may rewrite it, so
    the ``conftest.py`` that registers the plugin has to name a scratch
    directory before its first import of solvcon::

        def pytest_configure(config):
            home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            config.add_cleanup(home.cleanup)
            env = pytest.MonkeyPatch()
            config.add_cleanup(env.undo)
            env.setenv('SOLVCON_CONFIG_HOME', home.name)
            from solvcon import testing
            config.pluginmanager.register(testing.SuiteIsolation(home.name))

    Windows stay live but never reach the screen, unless
    ``SOLVCON_TEST_SHOW_WINDOWS=ON`` is exported.

    :param config_home: The scratch directory ``SOLVCON_CONFIG_HOME`` names.
    """

    def __init__(self, config_home):
        show = (os.getenv('SOLVCON_TEST_SHOW_WINDOWS') or '').upper()
        self._show_windows = show in ('1', 'ON', 'YES', 'TRUE')
        self._config_home = config_home
        self._hider = None

    # pytest also calls this hook on a plugin registered while it runs.
    def pytest_configure(self):
        self._redirect_settings()
        self._reset_theme()

    # Importing the pilot test modules is what creates the application, so
    # the end of collection is the earliest moment to hide its windows.  Every
    # test setup tries again, for an application that first appears later.
    def pytest_collection_finish(self):
        self._hide_windows()

    def pytest_runtest_setup(self):
        self._hide_windows()

    def _redirect_settings(self):
        # A running pilot loaded the user's settings file before pytest
        # started, and every save would write that file.
        from . import core
        core.ToggleRegistry.instance.load_user_file(
            os.path.join(self._config_home, 'settings.json'))

    def _reset_theme(self):
        # A running pilot also read the saved theme before pytest started.
        if _qt_application() is None:
            return
        from . import pilot
        mgr = pilot.RManager.instance
        mgr.set_theme('system')
        mgr.set_look('curated')

    def _hide_windows(self):
        if self._hider is not None or self._show_windows:
            return
        app = _qt_application()
        if app is None:
            return
        self._hider = _build_window_hider()
        app.installEventFilter(self._hider)


def _qt_application():
    try:
        from PySide6 import QtWidgets
    except ImportError:
        return None
    return QtWidgets.QApplication.instance()


def _build_window_hider():
    from PySide6 import QtCore, QtWidgets

    class WindowHider(QtCore.QObject):
        # WA_DontShowOnScreen leaves a window created, laid out, and painted
        # into its backing store, so the tests keep a live window surface.
        # The offscreen QPA platform has none, and skips the window tests.
        def eventFilter(self, obj, event):
            if (QtCore.QEvent.Type.Show == event.type()
                    and isinstance(obj, QtWidgets.QWidget)
                    and obj.isWindow()):
                obj.setAttribute(
                    QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            return False

    return WindowHider()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
