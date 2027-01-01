# AGENTS.md

This file provides project-scoped guidance to AI agents and contributors working in this repository.

## Project Overview

`pylibhmm` provides Python bindings for `libhmm` using `nanobind` and `scikit-build-core`.
Layout: `docs/DEVELOPMENT.md` (Repository layout); `tests/` holds the pytest suite.

## Architecture

`_core` is a single nanobind extension module built via scikit-build-core.
`CMakeLists.txt` prefers a local `../libhmm` checkout over the pinned
`FetchContent` tag when present (dev-loop speed), so a local build may not
use the pinned libhmm version. The pin lives only in `CMakeLists.txt`'s
`GIT_TAG`; never restate it in docs — see PLAN.md Cross-Repo Dependencies.
`_common.h` conversions are copy-based by default; the one exception,
`obs_matrix_views()`, builds non-owning views directly into the caller's
NumPy buffer for the MV distributions' `fit()`/`fit_weighted()` bindings,
safe only because the views are consumed synchronously within that same
call. **Do not extend this zero-copy pattern to any binding that would
retain the views beyond the call's lifetime** — that's a silent
use-after-free, not a test failure.

Keep `__init__.py` signatures aligned with `_core.cpp`, and hand-edit the
`.pyi` stubs when signatures change: no generator exists, so stubs drift
silently. Full rules: `docs/DEVELOPMENT.md`.

## Session Start

**Requires Python ≥ 3.11.** Follow the standard architecture-check ritual:
[SESSION-START.md](https://github.com/OldCrow/standards/blob/main/SESSION-START.md).

## Build Commands

Run from the repository root; the commands are the same on all platforms:

```bash
python -m pip install -e ".[test]" -Ccmake.build-type=Release
python -m pytest tests -v --tb=short
```

`pip install -e` (scikit-build-core) is the authoritative build.
`CMakePresets.json` exists only for direct-CMake debugging.

## Platform-Specific Notes

- The active Python, the extension, and `libhmm` must target the same
  architecture; a mismatch fails at import and reads like a packaging bug.
  `libhmm` SIMD selection is architecture-dependent, so check the
  architecture on every platform (mandatory on Windows).
- Floors (macOS 13, GCC ≥ 12 / Clang ≥ 14, MSVC and the Visual Studio
  generator): `docs/COMPATIBILITY.md`. Toolchain setup and generator rules:
  [WINDOWS-TOOLCHAIN.md](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md),
  [CMAKE-HOUSE-STYLE.md](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md).

## Linting

Run `python -m pre_commit run --all-files` (ruff, whitespace, YAML/JSON
hooks; config in `.pre-commit-config.yaml` and `pyproject.toml`) and
`bash scripts/lint-cpp.sh` (cppcheck on the binding layer). CI enforces both.
Run bare `mypy`, never `mypy src/pylibhmm`: `__init__.pyi` shadows
`__init__.py`, so a directory target silently skips the `.py` body.
`docs/DEVELOPMENT.md` (Linting) has the rest.

Pyright reads `[tool.pyright]` from the directory its server starts in. The
pyright-lsp plugin starts it in the session's working directory, so a session
opened above this repo type-checks against the system Python: the repo
`.venv` and the editable install are invisible, and `reportMissingModuleSource`
fires on the compiled `_core` import (seen 2026-09-01). That warning is not a
repo defect. Open the session in the repo, or run `pyright src/pylibhmm` from
the repo root, which is the authoritative check.

## CI / Validation

Fleet-wide workflow rules (runner budget, bounded parallelism, ISA hazards on
hosted runners, action pinning, wheel builds):
[CI House Style](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md).
Wheel builds follow the fleet wheel contract
([§9](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md#9-wheel-builds-pylibhmm-pylibstats));
the standard is the single copy, so do not restate it here.
The release checklist is in `docs/DEVELOPMENT.md`.

`main` requires verified signatures. No check is required on
`main`: read the PR's CI run, then merge by hand with a merge commit
(`gh pr merge --merge`), which keeps the signed commits; a squash replaces
them. Rebase-merge and auto-merge are disabled. Documentation-only pushes to
`main` start no CI run (`paths-ignore`).

## Reading map — load on demand, not preemptively
- Full architecture detail (build model, dependency resolution,
  `_common.h`/`__init__.py` design, type-stub policy), linting detail,
  release checklist → `docs/DEVELOPMENT.md`.
- Public class/method surface → `docs/API.md`.
- Wheel/platform compatibility considerations → `docs/COMPATIBILITY.md`.
- libhmm ↔ pylibhmm parity work (verified behavior, intentional
  divergences, open items) → `docs/PARITY.md`; check before and update
  after any binding-parity review.
- What each repo document is for, and how they cross-reference →
  [DOC-CONVENTIONS.md](https://github.com/OldCrow/standards/blob/main/DOC-CONVENTIONS.md).
- Session state, decisions, open items → `PLAN.md`.

## Open Items
See PLAN.md for current status, in-progress work, and open questions.
