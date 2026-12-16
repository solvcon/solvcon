# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from pathlib import Path
from xml.etree.ElementTree import ParseError

from PySide6.QtWidgets import QFileDialog, QMessageBox

from ...pilot import base
from . import mesh, odr


class YamanoteApp(base.PilotFeature):
    def populate_menu(self):
        """Add the road viewer to the Yamanote menu."""
        self.add_action("App/Yamanote", "Visualize one road",
                        "Open an XODR file and draw its first road",
                        self.open, id="app.yamanote.road")

    def open(self):
        """Choose an XODR file and draw its first road in Pilot."""
        root = Path(__file__).resolve().parents[3]
        data = root / "tests" / "apps" / "yamanote" / "data"
        start_dir = str(data) if data.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self._mgr.mainWindow, "Open road", start_dir,
            "OpenDRIVE files (*.xodr)")
        if not path:
            return
        try:
            roads = odr.load(path).roads
            if not roads:
                raise ValueError("The file contains no roads.")
            road = roads[0]
            if not road.sections:
                raise ValueError("The road contains no lane sections.")
            vertices, quads = mesh.build_mesh(road)
        except (OSError, ParseError, ValueError, NotImplementedError) as exc:
            QMessageBox.warning(self._mgr.mainWindow, "Open road", str(exc))
            return
        view = self._mgr.add3DWidget()
        view.windowTitle = road.name
        elevations = vertices[:, 2]
        view.updateScalarField(vertices, elevations, quads)
        view.setScalarBarTitle("Elevation (m)")
        view.showScalarBar(True)


def build_app(controller):
    """Create the Yamanote app for the Pilot controller."""
    return YamanoteApp(mgr=controller.mgr)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
