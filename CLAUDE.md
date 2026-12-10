# Agent Instructions

This file provides guidance to AI coding agents working in this repository
(Claude Code, Codex, and Cursor). `AGENTS.md` at the repo root and
`.cursor/AGENTS.md` are symlinks to this file.

## Project Overview

solvcon is a hybrid C++/Python library for solving conservation laws using the
space-time Conservation Element and Solution Element (CESE) method with
unstructured meshes. The codebase emphasizes:

- High-performance numerical computing through C++ with Python bindings
- Multi-dimensional array operations and contiguous buffer management
- One-dimensional solvers demonstrating the CESE method
- Qt-based GUI (pilot) for spatial data visualization
- Integrated runtime profiler for performance analysis

## Agent Tooling (Claude Code, Codex, and Cursor)

This repository ships `.claude/`, `.codex/`, `.agents/`, and `.cursor/`
directories with hooks, skills, and settings tuned to this codebase. General
behavioral rules live in `contrib/prompt/general-rule.md` (not auto-imported).
This section indexes the tools.

### Codex (`.codex/` and `.agents/`)

- `AGENTS.md` at the repository root is a symlink to `CLAUDE.md`.
- `.agents/skills/` is the repository skill location recognized by Codex.
  It holds one symlink per shared skill in `.claude/skills/`, plus
  `code-review` and `simplify`, which Claude Code ships built in. A new
  shared skill needs its symlink here too.
- A skill that the user must invoke by name sets both
  `disable-model-invocation: true` in `SKILL.md` (Claude Code and Cursor)
  and `policy.allow_implicit_invocation: false` in `agents/openai.yaml`
  (Codex).
- `.codex/config.toml` configures the Codex TUI status line with the model,
  project, branch, context, token, and subscription-usage fields.
- `.codex/hooks.json` wires Codex `PreToolUse` and `PostToolUse` events to the
  shared hook scripts, including the AI-attribution check on `Bash`.
- `.codex/hooks/` is a symlink to `.claude/hooks/`.
- Project hooks load only for a trusted repository. Review and trust them with
  `/hooks` when Codex first discovers them.

### Cursor (`.cursor/`)

- `cli.json` -- project shell/file permissions (translated from
  `.claude/settings.json`; `Shell(...)` replaces Claude's `Bash(...)`).
- `hooks.json` -- `postToolUse` on `Write|StrReplace` and `afterFileEdit` on
  `Write|TabWrite`, wired to the shared `check-source.sh` script, plus
  `beforeShellExecution` wired to `check-ai-attribution.py`.
- `hooks/` -- symlink to `.claude/hooks/`.
- `skills/` -- symlink to `.claude/skills/`. Cursor also loads
  `.agents/skills/`, so it sees the Codex-only skills too.
- `AGENTS.md` -- symlink to `CLAUDE.md` at the repo root.
- `statusline.sh` -- symlink to `.claude/statusline.sh`. Point your
  `~/.cursor/cli-config.json` `statusLine.command` at
  `$PROJECT/.cursor/statusline.sh` (or `.claude/statusline.sh`).

## Claude Code Tooling

### Skills (`.claude/skills/`)

- `cpp-style-review` -- judgment-call C++ review (`m_` prefix, function-body
  placement, `SimpleCollector` preference, pybind11 binding split,
  `const_cast`). Scoped to `git diff`. Invoke after editing files in `cpp/`
  or `gtests/`.
- `python-style-review` -- judgment-call Python review (naming, test intent,
  project conventions). Scoped to `git diff`. Invoke after editing files in
  `solvcon/` or `tests/`.

Skills inherit the caller's model rather than pinning their own. Deterministic
style checks (ASCII, trailing whitespace, modeline, 79-char Python lines) are
owned by hooks, not skills.

### Hooks (`.claude/hooks/`)

- `check-source.sh` -- PostToolUse on `Write|Edit` of source files.  Surfaces
  non-ASCII bytes, trailing whitespace, missing modeline, and Python `>79`
  chars; exits 2 with `path:line -- rule -- fix`.
- `check-doc-images.sh` -- PreToolUse on `Bash`.  Blocks a `git commit` that
  stages a raster or pre-rendered image blob (`.png`, `.jpg`, `.svg`, `.eps`,
  `.pdf`, ...) under `doc/`; exits 2 with the offending paths. Documentation
  schematics are authored as `.tex` PSTricks rendered by `pstake`, so an image
  blob means a build artifact is being checked in instead of its source.
- `check-ai-attribution.py` -- PreToolUse on `Bash`, and Cursor
  `beforeShellExecution`.  Blocks a git or gh write (`git commit`, `gh pr
  create`, ...) whose message, body, or message file credits an AI agent.
  It sees only what the command line carries, so a message typed into
  `$EDITOR` is beyond it.

### Settings (`.claude/settings.json`)

- `permissions.allow` whitelists the safe `make` targets, `cmake`, `pytest`,
  lint/format tools, and read-only git/gh. `make clean` and `make cmakeclean`
  deliberately prompt.
- `permissions.deny` hard-blocks only `sudo` and `rm -rf` of root/home.
  Destructive git operations (force-push, `git reset --hard`, `git clean -fd`)
  are discouraged but not blocked -- use them deliberately and only when asked.
- `hooks` wires the scripts above (`check-source.sh` on `Write|Edit`,
  `check-doc-images.sh` and `check-ai-attribution.py` on `Bash`).
- `statusLine` runs `.claude/statusline.sh` -- shows model, project, branch
  (with `*` if dirty), and context-window usage.

## Build, Test, Lint, Format

All workflows are driven through `make` from the repo root. The Makefile sets
`PYTHONPATH=$(SOLVCON_ROOT)` so the in-tree `_solvcon` extension is picked up
without installation, and works around macOS SIP stripping `DYLD_LIBRARY_PATH`.

**Build**

- `make` -- build the `_solvcon` Python extension (default target).
- `make pilot` -- build the Qt pilot GUI binary.
- `make doc` -- build the HTML documentation into `doc/build/html`.
- `make clean` / `make cmakeclean` -- remove build artifacts.

Build through `make` unless you are instructed otherwise. The configure knobs
live in `CMakePresets.json`, which is checked in and shared; `make` selects one
and layers the environment on top of it, so an activated dependency environment
already reaches the build. Select another with `make CMAKE_PRESET=<name>`.

`CMakeUserPresets.json` belongs to the users (and IDE) for their manual
operations, not to an agent. Its presets are named `ide-*`. Agents never
configure, build, or test through an `ide-*` preset, and create the file only
when asked to set an IDE up.

**Test**

- `make pytest` -- full Python test suite.
- `make pytest PYTEST_OPTS="tests/test_buffer.py::SimpleArrayBasicTC::test_sort"`
  -- run a single test or subset; `PYTEST_OPTS` is forwarded verbatim to
  pytest.
- The pytest targets run in `PYTEST_JOBS` processes (default: the processor
  count). `PYTEST_JOBS=1` runs them serially.
- `make run_pilot_pytest` -- Python tests that require the pilot GUI;
  accepts `PYTEST_OPTS` and `PYTEST_JOBS` the same way. It runs one pilot
  when `SOLVCON_TEST_SHOW_WINDOWS=ON`.
- The GUI tests build real windows but keep them off the screen, so a test run
  does not take over the desktop (`tests/conftest.py`). Export
  `SOLVCON_TEST_SHOW_WINDOWS=ON` to watch the windows instead, which hands
  them the desktop and the keyboard for the length of the run.
- Tests that need a real top-level window live under `tests/gui/`;
  everything else lives in `tests/`. CI selects between them by path, so a
  new window test filed outside `tests/gui/` runs where no window can back
  it. `make pytest` runs both, `make pytest-fast` skips `tests/gui/`, and
  `make pytest-gui` runs only it. `tests/gui/README.md` states the rule and
  `make checktests` enforces it.
- `make gtest` -- build and run the full C++ test suite.
- `./build/reldbg<pyvminor>/gtests/run_gtest --gtest_filter=Suite.Test` -- run
  a single gtest after `make gtest` has built the binary
  (`<pyvminor>` is the Python major+minor, e.g. `314`).
- `make pyprof` -- run profiling benchmarks; results land in
  `profiling/results/`.

**Lint** (`make lint` runs all seven)

- `make cformat` -- check C++ formatting (read-only; use
  `make FORCE_CLANG_FORMAT=inplace cformat` to fix).
- `make cinclude` -- check `#include` ordering and style.
- `make flake8` -- Python style and 79-char line limit.
- `make checkascii` -- reject non-ASCII bytes in source.
- `make checktws` -- reject trailing whitespace.
- `make checktests` -- reject a test filed in the wrong lane (see below).
- `make checkapps` -- reject code outside an application that imports it.
  An application owns everything specific to solving one problem set. See
  `doc/source/application/index.md` for the definition.

**Format**

Automatic formatting is still work in progress. Do not run `make format` or
`make pyformat`.

Any target whose tool (`clang-format`, `flake8`) is missing prints an install
hint and exits 1. `make cformat` also warns when the local `clang-format` major
version differs from the CI pin (`CLANG_FORMAT_CI_VERSION` in the Makefile).

Build variables such as `CMAKE_BUILD_TYPE`, `BUILD_QT`, and `SOLVCON_PROFILE`
are set in `setup.mk` or as environment variables.

## Architecture

### Hybrid C++/Python Design

solvcon uses a dual-layer hybrid architecture:

1. **C++ Core** (`cpp/solvcon/`): High-performance numerical code
   - Compiled to native libraries with pybind11 bindings
   - Exposed to Python through the `_solvcon` extension module

2. **Python Interface** (`solvcon/`): High-level API and utilities
   - Imports C++ components via `from .core import *`
   - Provides Python-native functionality (plotting, utilities, etc.)

### C++ Component Structure

C++ core lives in `cpp/solvcon/`. `spacetime/` is an old, incorrect CESE
implementation kept for reference only -- do not extend it.

### Testing Structure

Python tests are the default. Prefer writing tests in Python (`tests/`); reach
for C++ gtest only when the code cannot or should not be exercised from Python
-- for example, internals with no Python binding, or behavior that must be
verified at the C++ level.

- **Python tests** (`tests/`): pytest-based, files named `test_*.py`. The
  preferred place for tests.
- **C++ tests** (`gtests/`): googletest-based, files named
  `test_nopython_*.cpp`. Use only when Python cannot or should not reach the
  code under test.
- **Profiling benchmarks** (`profiling/`): files named `profile_*.py`.

See "Build, Test, Lint, Format" above for the `make` invocations.

## Code Style

`STYLE.md` is the canonical source. At a glance:

- **Line economy and breathing room**: Keep a single thought compact (group
  short declarations, do not spread simple logic across many lines), but let a
  longer body breathe by separating its distinct steps with one blank line.
  Do not pad short blocks, and do not compress a function into an unbroken
  wall of statements. Always respect the linting line-width limits; never
  sacrifice them to shorten the line count. See `STYLE.md` "Line Economy and
  Breathing Room".
- **C++**: 4-space indent, `m_` prefix on member vars, angle-bracket includes,
  C++23, prefer `SimpleCollector` / `small_vector` over STL for fundamentals.
  No hard line-width limit; a line up to ~120 chars is fine. Do not wrap C++
  down to the Python 79/80 limit when generating or editing code.
- **Python**: PEP-8, 79-char hard limit, flake8.
- **Comments**: Default to none. Add one only for what the code cannot say
  (the why, units, invariants, a non-obvious algorithm). Never restate the
  code, narrate a step, or label obvious structure. When in doubt, leave it
  out. See `STYLE.md` "Comments" for examples.
- **All source**: UTF-8, Unix LF, ASCII-only, no trailing whitespace, modeline
  at EOF.
- **Documentation schematics**: author figures as `.tex` PSTricks sources
  rendered by `solvcon/pstake` (symlinked into `doc/ext/`) at build time. Never
  check in image blobs (`.png`, `.jpg`, `.svg`, `.eps`, `.pdf`, ...) under
  `doc/`; commit the `.tex` source instead, so the figure stays diffable and
  rebuilds from source.

How style is enforced in this repo:

- `.claude/hooks/check-source.sh` owns the deterministic checks (ASCII bytes,
  trailing whitespace, modeline at EOF, Python `>79`-char lines).
- `.claude/hooks/check-doc-images.sh` blocks committing image blobs under
  `doc/`, keeping schematics in `.tex`/PSTricks form (rendered by `pstake`).
- `.claude/hooks/check-ai-attribution.py` blocks a commit message or GitHub
  body that credits an AI agent, keeping the log and PR prose human-authored.
- The `cpp-style-review` and `python-style-review` skills in
  `.claude/skills/` own the judgment-call rules (`m_` prefix in context,
  function-body placement, container choice, pybind11 binding split, test
  intent). They are scoped to `git diff`.

For the full rule set with examples, see `STYLE.md`.

## Pull Request Guidelines

When opening a pull request, reference the related issue (e.g., "Related to
Issue #725") instead of using closing keywords like "close #725", "closes
#725", or "fixes #725". We do not let PR and commit log comments to mandate
the management.

Whenever you write "Related to" (or "For"), name the kind of every number:
"Issue #1234" or "PR #5677", e.g. "Related to Issue #1234 and PR #5677". A
bare "#1234" does not tell the reader whether to look for an issue or a pull
request.

Commit messages and PR bodies are human-authored. Do not add a
`Co-Authored-By:` trailer naming an AI agent, a "Generated with" line, or the
robot emoji. The `check-ai-attribution.py` hook enforces this rule.

Before pushing to a PR branch, run the tests and `make lint`, and invoke the
matching style-review skill for the changed files. Report the actual results;
never declare the branch clean without having run the checks.

Write the PR subject and body against the real diff. Keep the body short and
accurate; never describe changes the diff does not contain. When editing an
existing PR (e.g. `gh pr edit`), change only what was asked and preserve the
current title, including any prefix such as a series label.

Keep every PR reviewable. When a change grows beyond roughly 500 changed
lines, split it into stacked PRs, and present the split plan (branches and
per-branch line counts) for confirmation before creating the branches.

## Writing Style for Prose

This applies to every passage you write for humans: code comments, commit
messages, PR and issue descriptions and comments, and documentation.

- Minimize em-dashes (the "--" rendered as a long dash, or the Unicode `U+2014`
  character). They are hard to read. Prefer a comma, a colon, parentheses, or
  two separate sentences. Reserve a dash only when no other punctuation reads
  as clearly.
- Source files are ASCII-only (see "Code Style"), so never emit the Unicode
  em-dash, en-dash, or "smart quotes" in them. The same restraint is expected
  in GitHub prose even though GitHub accepts Unicode.
- Write plainly. Short sentences beat long ones strung together with dashes.
- Do not hard-wrap GitHub prose. When you create, update, or comment on an
  issue or pull request, write one line per paragraph and let it wrap on its
  own. Manual line breaks mid-paragraph render as ragged text on GitHub. This
  no-wrap rule is for GitHub prose only; source files keep their linting
  line-width limits. The source-file line limit is the opposite habit, so
  check this deliberately: before you present or post any GitHub prose, verify
  each paragraph is a single unbroken line. Two consecutive non-blank prose
  lines mean a paragraph was wrapped; rejoin it. The `create-pr` skill has a
  mechanical guardrail for this.

## Development Workflow

### Dependencies

Install scripts available in `contrib/dependency/`

### Virtual Environments

**IMPORTANT**: Using Python virtual environments (venv, conda) is **strongly
discouraged** for solvcon development. The project is designed to work with
system Python. Virtual environment bugs are not actively resolved.

Use https://github.com/solvcon/devenv to build dependency from source and
install in user space. Do not install dependency system-wide. Installation of
any dependency requires user review and consent.

### Platform-Specific Notes

**macOS**: System Integrity Protection (SIP) may interfere with
`DYLD_LIBRARY_PATH`. The Makefile sets `PYTHONPATH` as a workaround.

## Continuous Integration

Workflows live in `.github/workflows/`; helper scripts live in `contrib/ci/`.
Keep a workflow step's `run:` block short: a single command or a few lines of
glue. When a step needs real logic (loops, conditionals, more than roughly ten
lines, or anything you would want to run locally), put it in a script under
`contrib/ci/` and have the workflow call that script, as `cache_cleanup.yml`
calls `contrib/ci/prune-caches.sh`. YAML-embedded scripts cannot be linted,
tested, or run outside CI, so a long inline block is a maintenance liability.
When you touch an existing step that already carries a long inline script,
move that script into `contrib/ci/` as part of the change.

## Profiling System

solvcon includes an integrated runtime profiler:

1. Enable with `SOLVCON_PROFILE=ON` during build
2. Mark a region with `CallProfilerProbe` and read the results through
   `call_profiler` (`reset()`, `result()`)
3. Run profiling scripts with `make pyprof`
4. Results written to `profiling/results/`

## Qt GUI Development

The pilot application (`cpp/binary/pilot/`) is a standalone Qt6-based viewer:

- Requires `BUILD_QT=ON` (default)
- Uses PySide6 for Python-Qt integration
- Resource files in `resources/pilot/`
- Can be disabled with `BUILD_QT=OFF` for headless builds

## Common Development Patterns

### Adding a New C++ Component

1. Create a directory under `cpp/solvcon/`.
2. Add header files with proper include guards.
3. Update `cpp/solvcon/CMakeLists.txt` to include new sources.
4. Add pybind11 bindings if Python access is needed.
5. Write tests. Prefer Python tests in `tests/`; add a `gtests/` test only
   when the behavior cannot or should not be exercised from Python.

### Adding Python-Only Functionality

1. Add a module to `solvcon/`.
2. Update `solvcon/__init__.py` if needed.
3. Write tests in `tests/`.
4. Update `setup.py` packages list if adding a new package.

### Memory Management

- Use `ConcreteBuffer` for raw memory.
- Use `SimpleArray` for typed multi-dimensional arrays.
- Buffers support both ownership and non-owning views.
- Python and C++ share the same buffer memory (zero-copy).

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
