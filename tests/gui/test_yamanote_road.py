# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

import math
from pathlib import Path
import unittest
from unittest.mock import patch

from solvcon import testing


@testing.requires_live_window
class YamanoteRoadTC(unittest.TestCase):
    def _open_roads(self, filename):
        from PySide6.QtWidgets import QFileDialog

        from solvcon import apps  # noqa: F401
        from solvcon.pilot.base import _gui

        mgr = _gui.controller.build()
        mdi = mgr.mdiArea
        data = Path(__file__).parents[1] / 'apps' / 'yamanote' / 'data'
        path = str(data / filename)
        with patch.object(QFileDialog, 'getOpenFileName',
                          return_value=(path, '')) as dialog:
            mgr.menu_model.action('app.yamanote.road').trigger()
        self.assertEqual(Path(dialog.call_args.args[2]), data.resolve())
        view = mgr.currentR3DWidget()
        self.assertIsNotNone(view)
        self.addCleanup(mdi.activeSubWindow().close)
        return view

    def test_draw_banked_road_from_menu(self):
        view = self._open_roads('odr_bank.xodr')
        self.assertEqual(view.windowTitle, 'Bank')
        low, high = view.scalarRange
        self.assertAlmostEqual(low, 10.0, places=5)
        self.assertAlmostEqual(high, 11.8 + 4 * math.sin(0.08), places=5)

    def test_shared_elevation_range(self):
        view = self._open_roads('odr_block.xodr')
        self.assertEqual(view.windowTitle, 'Street block')
        low, high = view.scalarRange
        self.assertAlmostEqual(low, 10 - 3.5 * math.sin(0.16), places=5)
        self.assertAlmostEqual(high, 22 + 3.5 * math.sin(0.24), places=5)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
