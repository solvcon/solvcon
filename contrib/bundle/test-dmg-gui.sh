#!/bin/bash
set -euo pipefail

dmg=${1:?Usage: test-dmg-gui.sh path/to/pilot.dmg}
tests="$(cd "$(dirname "$0")/../../tests" && pwd)"
tmp=$(mktemp -d -t solvcon-dmg-gui)
mnt="$tmp/mount"
mounted=0
cleanup() {
    if [[ $mounted == 1 ]]; then
        hdiutil detach -quiet "$mnt" || hdiutil detach -force "$mnt" || return 1
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT
mkdir "$mnt" "$tmp/home"
hdiutil attach -nobrowse -readonly -mountpoint "$mnt" "$dmg"
mounted=1
bin="$mnt/pilot.app/Contents/MacOS/pilot"
[[ -x "$bin" ]] || { echo "Missing pilot.app in $dmg" >&2; exit 1; }

# Keep pytest outside the signed app. MCAP must use the bundled codecs.
pip=(python3 -I -m pip --isolated install --only-binary=:all: --target "$tmp/tools")
"${pip[@]}" 'pytest==9.1.1'
"${pip[@]}" --no-deps 'mcap==1.3.0'

cd "$tmp"
env -i HOME="$tmp/home" PATH=/usr/bin:/bin TMPDIR="$tmp" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$tmp/tools" \
    SOLVCON_TEST_SHOW_WINDOWS=ON \
    "$bin" --mode=python -m pytest -v -ra -p no:cacheprovider \
    --import-mode=importlib --rootdir="$tests" "$tests/gui"

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
