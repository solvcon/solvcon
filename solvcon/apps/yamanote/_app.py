# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from pathlib import Path
from xml.etree.ElementTree import ParseError

from PySide6.QtWidgets import QFileDialog, QMessageBox

from ... import core
from ...pilot import base
from . import mesh, odr


class YamanoteApp(base.PilotFeature):
    def populate_menu(self):
        """Add the road viewer to the Yamanote menu."""
        self.add_action("App/Yamanote", "Visualize roads",
                        "Open an XODR file and draw all roads",
                        self.open, id="app.yamanote.road")

    def open(self):
        """Choose an XODR file and draw all roads in Pilot."""
        root = Path(__file__).resolve().parents[3]
        data = root / "tests" / "apps" / "yamanote" / "data"
        start_dir = str(data) if data.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self._mgr.mainWindow, "Open roads", start_dir,
            "OpenDRIVE files (*.xodr)")
        if not path:
            return
        try:
            roadmap = odr.load(path)
            surface = mesh.build_map_mesh(roadmap)
        except (OSError, ParseError, ValueError, NotImplementedError) as exc:
            QMessageBox.warning(self._mgr.mainWindow, "Open roads", str(exc))
            return
        view = self._mgr.add3DWidget()
        title = roadmap.label or Path(path).stem
        if len(roadmap.roads) == 1:
            title = roadmap.roads[0].name or title
        view.windowTitle = title
        view.updateMesh(surface)
        elevation = core.SimpleArrayFloat32(
            array=surface.ndcrd.ndarray[:, 2].astype('float32'))
        view.colorSurfaceByNodeValue(elevation, "Elevation (m)")


def build_app(controller):
    """Create the Yamanote app for the Pilot controller."""
    return YamanoteApp(mgr=controller.mgr)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
