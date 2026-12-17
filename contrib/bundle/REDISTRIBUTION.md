# Pilot redistribution materials

`prepare-with-aqt.sh` collects materials under `build/bundle-deps/tools/legal`.
The `sources/` directory contains upstream qtbase, qtsvg and pyside-setup
source archives. The `notices/` directory contains their top-level license
texts, Python standalone build metadata and notices, Tk, itcl and thread
licenses, and the installed pybind11 license. Review Python standalone's
license directory for the Tcl notice. The archives include optional components
that may not be distributed.

The Qt license texts alone do not contain all component copyright notices.
Component-specific attribution metadata and referenced files are in the source
archives. Review these against the actual distributed binaries and retain the
applicable copyright notices, including those for bundled third-party code.
Review the installed Python packages and their notices as well. The prepared
materials are not a complete inventory or a verification of compliance.

The bundle script copies the prepared materials into
`Contents/Resources/third-party`. Before distribution, review whether they
provide the applicable notices and corresponding source for the actual release.
In particular, check whether additional Qt modules such as ShaderTools are
distributed and need their own source and notices.

For Qt, PySide6 and shiboken6 under LGPLv3, the GNU LGPLv3 and GPLv3 texts
are in `notices/qtbase/LICENSES/`. The bundled
source archives came from:

- https://download.qt.io/official_releases/qt/6.11/6.11.1/submodules/qtbase-everywhere-src-6.11.1.tar.xz
- https://download.qt.io/official_releases/qt/6.11/6.11.1/submodules/qtsvg-everywhere-src-6.11.1.tar.xz
- https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.11.1-src/pyside-setup-everywhere-src-6.11.1.tar.xz

Recipients must be able to modify and replace the relevant libraries and
reverse engineer Pilot to debug those modifications. Review this and other
applicable requirements before release.

To test a modified copy, work outside the disk image. Build compatible arm64
shared libraries for the bundled Python and Qt ABIs. Replace the matching
libraries in `Contents/Frameworks`, plugins in `Contents/PlugIns`, and
bindings under `Contents/lib/python3.14/site-packages`. Preserve install
names and relative loader paths. The bundle process changes loader paths,
removes unused files, selects arm64 and signs the installed binaries.

For local testing with the macOS command line tools, sign the modified copy
and check its signature before running it:

```sh
codesign --force --deep --sign - pilot.app
codesign --verify --deep --strict pilot.app
```

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
