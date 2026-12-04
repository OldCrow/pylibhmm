# AGENTS.md

This file provides project-scoped guidance to AI agents and contributors working in this repository.

## Project Overview

`pylibhmm` provides Python bindings for `libhmm` using `nanobind` and `scikit-build-core`.

Primary goals:

- expose core `libhmm` modeling/training APIs to Python
- provide NumPy-friendly interfaces
- keep Python stubs and docs in sync with native bindings

Key paths:

- `CMakeLists.txt` — native build wiring and libhmm dependency strategy
- `src/pylibhmm/_core.cpp` — binding definitions
- `src/pylibhmm/_common.h` — NumPy conversion helpers
- `src/pylibhmm/__init__.py` — Python wrappers/validation
- `src/pylibhmm/__init__.pyi`, `src/pylibhmm/_core.pyi` — type stubs
- `tests/` — pytest coverage
- `docs/` — API and contributor docs
- `docs/PARITY.md` — libhmm ↔ pylibhmm parity ledger (verified behavior,
  intentional divergences, open items); check it before and update it
  after any binding-parity review

## Architecture

`_core` is a single nanobind extension module built via scikit-build-core.
`CMakeLists.txt` prefers a local `../libhmm` checkout over the pinned
`FetchContent` tag when present (dev-loop speed); the pin itself lives
only in `CMakeLists.txt`'s `GIT_TAG`, never restated in docs — see PLAN.md
Cross-Repo Dependencies. `_common.h` conversions are copy-based by
default; the one exception, `obs_matrix_views()`, builds non-owning views
directly into the caller's NumPy buffer for the MV distributions'
`fit()`/`fit_weighted()` bindings, safe only because the views are
consumed synchronously within that same call. **Do not extend this
zero-copy pattern to any binding that would retain the views beyond the
call's lifetime** — that's a silent use-after-free, not a test failure.

Full build-model, dependency-resolution, `__init__.py`-validation, and
type-stub detail: `docs/DEVELOPMENT.md`.

## Session Start

**Requires Python ≥ 3.11.** Follow the standard architecture-check ritual:
[SESSION-START.md](https://github.com/OldCrow/standards/blob/main/SESSION-START.md).

## Build Commands

Run from the repository root:

```bash
# macOS/Linux
python -m pip install -e ".[test]"   # installs package (editable) + test dependencies
python -m pytest tests -v --tb=short
```

```powershell
# Windows
python -m pip install -e ".[test]"
python -m pytest tests -v --tb=short
```

### CMake standard

Full rules: [CMake House Style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md)
in the fleet standards repo; this section is self-sufficient for this repo. pylibhmm is built via
scikit-build-core (the `pip install -e` path above is primary and
authoritative); `CMakePresets.json` (schema 6, min CMake 3.25) exists only
for direct-CMake dev/debugging (e.g. exercising the extension module build
outside pip): `release` → `build/`, `debug` → `build-debug/`. No project
extras, no `generator` field. Deviation: prefers a local `../libhmm`
sibling checkout over the pinned FetchContent tag when present —
dev-loop speed; the FetchContent pin is what's exercised on machines
without the sibling (e.g. CI).

## Platform-Specific Notes

**Minimum macOS:** 13 Ventura, inherited from `libhmm` v4. Catalina (10.15)
is not supported; the `LIBHMM_ALLOW_UNSUPPORTED_CATALINA_HOMEBREW_LIBCXX`
option it used was removed in libhmm v4 (see libhmm MIGRATION.md).

Build and test are the same on all three platforms — only the shell differs:

```bash
python -m pip install -e ".[test]" -Ccmake.build-type=Release
python -m pytest tests -v --tb=short
```

### macOS

- `pylibhmm` prefers local `../libhmm` when present; otherwise it fetches `libhmm` at the pinned `GIT_TAG` (see `CMakeLists.txt`) via FetchContent.
- Ensure the active Python and `libhmm` build target the same architecture.

### Linux

- Requires GCC ≥ 12 or Clang ≥ 14 for C++20 support.
- If `libhmm` is not found locally, CMake fetches it automatically at the pinned `GIT_TAG` (see `CMakeLists.txt`).

### Windows (MSVC)

- Toolchain floor and install routes: [WINDOWS-TOOLCHAIN.md §1](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md#1-one-time-setup).
- Don't pin a generator locally — see
  [WINDOWS-TOOLCHAIN.md §3](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md)
  and [CMAKE-HOUSE-STYLE.md](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md).
- `libhmm` SIMD selection and resulting binaries are architecture-dependent; keep the architecture check mandatory.

#### Windows toolchain setup

pylibhmm needs no per-session `vcvars` activation — the Visual Studio
CMake generator locates its own toolchain (VS-generator case only;
non-VS generators and direct `cl.exe` use still need it). See
[WINDOWS-TOOLCHAIN.md](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md)
for one-time setup, the Smart App Control note, and the CMake version
requirement.

## Coding Conventions

1. Keep wrapper signatures (`__init__.py`) aligned with `_core.cpp`.
2. Update stubs whenever API signatures change (hand-edit — see Architecture).
3. Add tests for each new bound class/method.
4. Keep documentation concise and accurate.

### Linting

**Pre-commit** (`.pre-commit-config.yaml`): trailing-whitespace,
end-of-file-fixer, mixed-line-ending (LF), check-yaml/json,
check-merge-conflict, check-case-conflict, check-added-large-files, and ruff
(check + format). Enable locally with `python -m pip install pre-commit`, then
`python -m pre_commit install`. The `precommit` CI job runs the same config on
all files and is the gate; the local hook is opt-in per clone.

**Python** (`src/pylibhmm`, `tests/`, `examples/`, `.pyi` stubs included):
ruff via pre-commit, config in `pyproject.toml`; its only version pin is the
hook `rev`. Rules: `B`/`E`/`F`/`I`/`UP` — `B` (flake8-bugbear) was
adopted at 0.12.0 after confirming every previously-blind
`pytest.raises(Exception)` site actually raises `ValueError` (nanobind's
translation of `std::invalid_argument`); tests now assert that exact type.
`.pyi` stubs are exempt from the line-length rule (compact single-line
signatures are idiomatic there).
```bash
python -m pre_commit run ruff-check --all-files
python -m pre_commit run ruff-format --all-files   # applied repo-wide at v0.11.1+ (issue #13)
```
pyright runs via the editor/agent language server only, not CI (`[tool.pyright]`
points it at `.venv` so `numpy` and the editable install resolve); baseline
is 0 errors. mypy is adopted (issue #16) and runs in CI (`[tool.mypy]` in
`pyproject.toml`): it targets `src/pylibhmm/__init__.py` explicitly, not the
`src/pylibhmm` directory — `__init__.pyi` sits next to it, and mypy's
stub-shadowing rule means a directory/package target resolves to the `.pyi`
and silently skips the `.py` body. `disallow_untyped_defs` and
`check_untyped_defs` are on; not full `strict`.
```bash
mypy
```

**C++ binding layer** (`_core.cpp`, `_common.h`): its own cppcheck
invocation, `scripts/lint-cpp.sh`, not a copy of libhmm's — it needs
`--language=c++` explicit (cppcheck misparses `_common.h` as C otherwise)
and suppresses findings from libhmm's own headers by path (libhmm's
concern, not this repo's). Suppression list otherwise matches libhmm's.
```bash
bash scripts/lint-cpp.sh
```

## CI / Validation

Fleet-wide workflow rules (runner budget, bounded parallelism, ISA hazards on
hosted runners, action pinning, wheel builds):
[CI House Style](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md).

`ci.yml` runs a `precommit` job (the same hook config on all files) and a
`lint` job (mypy, `scripts/lint-cpp.sh`).

Wheel builds follow the fleet wheel contract
([CI House Style §9](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md#9-wheel-builds-pylibhmm-pylibstats)),
settled here at v0.10.0. §9 carries the rules and the incidents behind them,
this repo's 0.9.2/0.9.3 `requires-python` mismatch included. Do not restate
them here — the standard is the single copy.

Release checklist:

1. `pytest` passes on local platform.
2. CI matrix passes on Linux/macOS/Windows.
3. API docs and stubs updated.
4. Wheel portability considerations reviewed against `docs/COMPATIBILITY.md`.
5. `pre-commit run --all-files` (ruff check/format included) and `scripts/lint-cpp.sh` pass (enforced by ci.yml's `precommit` and `lint` jobs; ruff is pinned by the hook `rev` in `.pre-commit-config.yaml` — bump it deliberately).

PRs merge by squash or rebase; merge commits are disabled. No check is
required on `main`, so GitHub auto-merge would merge at once: read the PR's
CI run, then merge by hand. Documentation-only pushes to `main` start no CI
run (`paths-ignore`).

## Reading map — load on demand, not preemptively
- Full architecture detail (build model, dependency resolution,
  `_common.h`/`__init__.py` design, type-stub policy) → `docs/DEVELOPMENT.md`.
- Public class/method surface → `docs/API.md`.
- Wheel/platform compatibility considerations → `docs/COMPATIBILITY.md`.
- libhmm ↔ pylibhmm parity work (verified behavior, intentional
  divergences, open items) → `docs/PARITY.md`; check before and update
  after any binding-parity review.
- Session bootstrap ritual → [SESSION-START.md](https://github.com/OldCrow/standards/blob/main/SESSION-START.md).
- CMake conventions in depth → [CMAKE-HOUSE-STYLE.md](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md).
- Windows toolchain setup in depth → [WINDOWS-TOOLCHAIN.md](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md).
- CI/workflow rules fleet-wide → [CI-HOUSE-STYLE.md](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md).
- What each repo document is for, and how they cross-reference →
  [DOC-CONVENTIONS.md](https://github.com/OldCrow/standards/blob/main/DOC-CONVENTIONS.md).
- Session state, decisions, open items → `PLAN.md`.

## Open Items
See PLAN.md for current status, in-progress work, and open questions.
