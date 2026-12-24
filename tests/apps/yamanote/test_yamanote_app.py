# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from pathlib import Path
from unittest.mock import patch

from solvcon import testing


@testing.requires_pilot
def test_road_dialog_starts_in_sample_directory():
    from PySide6.QtWidgets import QFileDialog

    from solvcon import pilot
    from solvcon.apps.yamanote._app import YamanoteApp

    app = YamanoteApp(mgr=pilot.RManager.instance)
    with patch.object(QFileDialog, 'getOpenFileName',
                      return_value=('', '')) as dialog:
        app.open()
    data = Path(__file__).resolve().parent / 'data'
    assert dialog.call_args.args[2] == str(data)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
