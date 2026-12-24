# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
Isolate the test suite, and report the settings that no test read.
"""


import tempfile

import pytest


def pytest_configure(config):
    home = tempfile.TemporaryDirectory(prefix='solvcon-test-config-',
                                       ignore_cleanup_errors=True)
    config.add_cleanup(home.cleanup)
    env = pytest.MonkeyPatch()
    config.add_cleanup(env.undo)
    env.setenv('SOLVCON_CONFIG_HOME', home.name)
    # Importing solvcon reads the configuration and may rewrite it, so the
    # import has to wait for the line above.
    from solvcon import testing
    config.pluginmanager.register(testing.SuiteIsolation(home.name))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """List the declared settings no test read, the keys that may be dead.

    Each worker of a parallel run holds its own registry, so the report needs
    a serial run (``PYTEST_JOBS=1``) of the whole suite.
    """
    if getattr(config.option, "numprocesses", None):
        return
    try:
        from solvcon import core
    except ImportError:
        return
    unread = core.ToggleRegistry.instance.unread_keys()
    if unread:
        terminalreporter.section("settings no test read")
        for key in unread:
            terminalreporter.line(key)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
