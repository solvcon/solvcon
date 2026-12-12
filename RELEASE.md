# Release the Pilot DMG

The `release.yml` workflow builds one Apple Silicon DMG, verifies it on a
fresh runner, and creates a GitHub draft for a version tag. It never publishes.

- Push `vX.Y.Z` or a prerelease tag such as `v0.1.0-rc.1` to build and draft it.
- Run the workflow on a branch for a preview. This creates artifacts only.
- Run it on an existing version tag to build and draft that release. The
  tag must contain the workflow version you want to run.

```sh
gh workflow run release.yml --ref v0.1.0-rc.1
```

The build uploads `pilot.dmg` once. Only use the
artifact after the `verify` job passes. The Actions run number is the app's
build number. The numeric part of the tag is its version.
The draft attaches the same DMG bytes as `pilot-<tag>-macos-arm64.dmg` and
includes its SHA-256 verification command. The draft links back to
the run. It lists the minimum macOS version (26.0 for this first release),
the version actually tested, and the signing and installation caveats.

Write the release notes in GitHub, confirm the tag still points to the tested
commit, and verify the attached DMG against its checksum before publishing.
Download it on a clean Apple Silicon Mac and install and open it from Finder
to check the first-launch Gatekeeper behavior.
If an upload was interrupted, recover the missing files from the verified run
without replacing the draft's notes. Reruns do not change existing releases.

## Local verification

On an Apple Silicon Mac with an active desktop session, run:

```sh
export PILOT_RELEASE_TAG=v0.1.0-rc.1 PILOT_MIN_MACOS=26.0
make bundle-prepare
make bundle-precheck
make bundle
make bundle-test
make bundle-guitest
```

Local builds use build number `1` unless you set `PILOT_BUILD_NUMBER`.
`bundle-test` checks the mounted bundle, imports its runtime modules, and
smoke-tests Pilot. `bundle-guitest` uses host Python 3.14 and pip to prepare
test tools outside the app, then runs the GUI suite in the bundled app.
Review pytest's skip reasons before publishing.

<!-- vim: set ft=markdown ff=unix fenc=utf8 et sw=2 sts=2 tw=79: -->
