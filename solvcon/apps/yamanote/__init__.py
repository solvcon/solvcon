# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Traffic simulation of the Yamanote Line and its surrounding streets."""

from ... import pilot

if pilot.enable:
    from . import _app
    pilot.register_app("yamanote", _app.build_app)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
