# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The mesh tool.

It shows one mesh at a time, from a built-in example, the rectangle
mesher, or a Gmsh file, with a summary of the mesh and the checks it
fails.  The sources, the document, the inspection, and the presenter
import without Qt.
"""

from ... import pilot

__all__, __getattr__, __dir__ = pilot.lazy_exports(__name__, {
    '_app': ['MeshToolApp'],
    '_column': ['ControlColumn'],
    '_control': ['MeshController'],
    '_document': ['BuildEntry', 'MeshDocument'],
    '_inspect': ['MeshReport', 'cell_counts', 'cell_text', 'inspect',
                 'sketch'],
    '_examples': ['ExampleList'],
    '_presenter': ['Summary', 'head', 'summary'],
    '_source': ['EXAMPLES', 'ExampleSource', 'GmshSource',
                'RectangleSource', 'SOURCES'],
    '_window': ['MeshWindow'],
}, ungated=('_document', '_inspect', '_presenter', '_source'))

if pilot.enable:
    from . import _app
    pilot.register_app("meshtool", _app.build_app)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
