#!/bin/bash
#
# Prepare the pinned dependencies used to build the self-contained macOS Pilot
# bundle. The script creates isolated tools and relocatable SDK prefixes under
# build/bundle-deps for bundle-with-aqt.sh.
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUNDLE_REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

QT_VERSION=6.11.1
PYTHON_VERSION=3.14.7
PYTHON_RELEASE=20260929
DEPS_ROOT="$BUNDLE_REPO_ROOT/build/bundle-deps"
TOOLS_PREFIX="$DEPS_ROOT/tools"
SDK_ROOT="$DEPS_ROOT/sdk"
# aqt always installs under <output>/<Qt version>/<architecture>.
SDK_PREFIX="$SDK_ROOT/$QT_VERSION/macos"
AQT_CONFIG=${AQT_CONFIG:-$BUNDLE_REPO_ROOT/thirdparty/aqt_settings.ini}

[[ "$(uname -s)" == "Darwin" ]] || {
    echo "macOS is required for macOS bundle dependencies" >&2
    exit 1
}

[[ "$(uname -m)" == "arm64" ]] || {
    echo "Apple Silicon macOS is required for macOS bundle dependencies" >&2
    exit 1
}

tmp=$(mktemp -d -t solvcon-bundle-deps)
trap 'rm -rf "$tmp"' EXIT

PYTHON_ARCHIVE="cpython-${PYTHON_VERSION}+${PYTHON_RELEASE}-aarch64-apple-darwin-install_only.tar.gz"
PYTHON_URL="https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/$PYTHON_ARCHIVE"
curl --fail --location --retry 3 --output "$tmp/$PYTHON_ARCHIVE" \
    "$PYTHON_URL"
[[ "$(shasum -a 256 "$tmp/$PYTHON_ARCHIVE" | cut -d' ' -f1)" == \
    0211ccf04c5e0a0feb0b9bf1148030e1f6a31b8eae624f13919a7752a4e3dc79 ]] || {
    echo "Python archive SHA-256 mismatch" >&2
    exit 1
}

rm -rf "$TOOLS_PREFIX" "$SDK_ROOT"
mkdir -p "$TOOLS_PREFIX" "$SDK_PREFIX"
tar -xzf "$tmp/$PYTHON_ARCHIVE" --strip-components=1 -C "$TOOLS_PREFIX"
tar -xzf "$tmp/$PYTHON_ARCHIVE" --strip-components=1 -C "$SDK_PREFIX"

"$TOOLS_PREFIX/bin/python3" -I -m pip --isolated install \
    'pip-system-certs==5.3' 'aqtinstall==3.3.0' 'py7zr==1.1.0' \
    'cmake==4.4.3' 'pybind11==3.1.0' 'uv==0.13.9'

LEGAL="$TOOLS_PREFIX/legal"
mkdir -p "$LEGAL/notices" "$LEGAL/sources"
download_legal() {
    local url="$1" file="$2" expected="$3"
    curl --fail --location --retry 3 --output "$file" "$url"
    [[ "$(shasum -a 256 "$file" | cut -d' ' -f1)" == "$expected" ]] || {
        echo "SHA-256 mismatch: $file" >&2
        exit 1
    }
}
qt_source() {
    local name="$1" url="$2" hash="$3" archive
    archive="$LEGAL/sources/$name.tar.xz"
    download_legal "$url" "$archive" "$hash"
    mkdir -p "$LEGAL/notices/$name"
    tar -xf "$archive" -C "$LEGAL/notices/$name" --strip-components=1 \
        "$name-everywhere-src-$QT_VERSION/LICENSES"
}
qt_source qtbase "https://download.qt.io/official_releases/qt/6.11/$QT_VERSION/submodules/qtbase-everywhere-src-$QT_VERSION.tar.xz" \
    d9594a31228aa23ad6b531719a29b45f0f3989fe6c136d45767ea179f233c1ac
qt_source qtsvg "https://download.qt.io/official_releases/qt/6.11/$QT_VERSION/submodules/qtsvg-everywhere-src-$QT_VERSION.tar.xz" \
    7f3cf02f4824bf03c2c5859ea6db173bf1482a1daf24e6cdf7bc78cfa26a8a94
qt_source pyside-setup "https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-$QT_VERSION-src/pyside-setup-everywhere-src-$QT_VERSION.tar.xz" \
    6ffd9835bb0dd2c56f061d62f1616bb1707cfc0202b80e3165d6be087f3965e2

download_legal "https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/cpython-$PYTHON_VERSION%2B$PYTHON_RELEASE-aarch64-apple-darwin-pgo%2Blto-full.tar.zst" \
    "$tmp/python-full.tar.zst" bb9d0ff426393b23c6787c89808c538b5b271a97a76de167990d138ab5822407
mkdir -p "$LEGAL/notices/python-build-standalone"
"$TOOLS_PREFIX/bin/python3" -I - "$tmp/python-full.tar.zst" \
    "$LEGAL/notices/python-build-standalone" <<'PY'
import sys
import tarfile

with tarfile.open(sys.argv[1], 'r|zst') as archive:
    for member in archive:
        if (member.name == 'python/PYTHON.json'
                or member.name.startswith('python/licenses/')):
            archive.extract(member, path=sys.argv[2], filter='data')
PY
download_legal "https://raw.githubusercontent.com/tcltk/tk/core-9-0-4/license.terms" \
    "$LEGAL/notices/tk-license.terms" 2cde822b93ca16ae535c954b7dfe658b4ad10df2a193628d1b358f1765e8b198
download_legal "https://raw.githubusercontent.com/tcltk/itcl/itcl-4-3-8/license.terms" \
    "$LEGAL/notices/itcl-license.terms" b61edfaeead97546bc62b1f205b046f2e440b83bfc517bc0932b93bc3d505865
download_legal "https://raw.githubusercontent.com/tcltk/thread/thread-3-0-6/license.terms" \
    "$LEGAL/notices/thread-license.terms" 0a03981c40f7813ce6ddbdfce9882020bcfd696ea044b21ef07619ed9b86abae
cp "$TOOLS_PREFIX"/lib/python*/site-packages/pybind11-3.1.0.dist-info/licenses/LICENSE \
    "$LEGAL/notices/pybind11-LICENSE"

# qtbase supplies Core, Gui, Widgets, plugins, and deployment tools. Svg is a
# separate base archive, while ShaderTools is an extra module.
AQT_CONFIG="$AQT_CONFIG" "$TOOLS_PREFIX/bin/python3" -I -m aqt install-qt \
    mac desktop "$QT_VERSION" clang_64 --outputdir "$SDK_ROOT" \
    --archives qtbase qtsvg --modules qtshadertools

for component in Core Gui Widgets Svg ShaderTools; do
    config="$SDK_PREFIX/lib/cmake/Qt6$component/Qt6${component}Config.cmake"
    [[ -f "$config" ]] || {
        echo "AQT installation is missing Qt6$component" >&2
        exit 1
    }
done

# The SDK packages are pinned by uv.lock next to this script.
UV_PROJECT_ENVIRONMENT="$SDK_PREFIX" "$TOOLS_PREFIX/bin/uv" sync \
    --project "$SCRIPT_DIR" --python "$SDK_PREFIX/bin/python3" \
    --locked --no-build
pyside_version=$("$SDK_PREFIX/bin/python3" -I -c \
    'import importlib.metadata as m; print(m.version("PySide6-Essentials"))')
[[ "$pyside_version" == "$QT_VERSION" ]] || {
    echo "uv.lock pins PySide6-Essentials $pyside_version, not $QT_VERSION" >&2
    exit 1
}

PYSIDE_DIR=$("$SDK_PREFIX/bin/python3" -I -c \
    'import os, PySide6; print(os.path.dirname(PySide6.__file__))')
PYSIDE_QT_LIB="$PYSIDE_DIR/Qt/lib"
[[ -d "$PYSIDE_QT_LIB" ]] || {
    echo "PySide6 wheel is missing its Qt runtime" >&2
    exit 1
}

# Pilot links against AQT Qt, while PySide6 normally resolves Qt from its
# wheel. Redirect PySide6 before the build so both sides load the SDK's Qt
# instead of conflicting copies.
rm -rf "$PYSIDE_QT_LIB"
ln -s ../../../.. "$PYSIDE_QT_LIB"

"$SDK_PREFIX/bin/python3" -I - <<'PY'
import importlib.util
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets
import shiboken6

if importlib.util.find_spec("PySide6.QtMultimedia") is not None:
    raise SystemExit("unexpected PySide6.QtMultimedia binding")
PY

echo "Tools prefix: $TOOLS_PREFIX"
echo "SDK prefix: $SDK_PREFIX"

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
