# pylibhmm — Plan / Status

## Decided [DERIVED]
- Bindings via nanobind + scikit-build-core.
- Prefers a local `../libhmm` checkout when present; otherwise
  `FetchContent`-fetches the pinned release tag.
- NumPy ⇔ libhmm conversion is copy-based by default (owned libhmm value
  types on the way in, capsule-owned heap buffers on the way out); the one
  documented exception is `obs_matrix_views()`'s transient zero-copy spans
  into the input array, scoped to a single bound call — see AGENTS.md
  Architecture.
- `__init__.pyi` / `_core.pyi` are hand-written, not tool-generated.
- pyright is the editor/agent type checker (2026-09-01): config in
  `pyproject.toml` `[tool.pyright]`, venv-aware, not run in CI. Its first
  pass caught `_core.pyi` declaring `save_hmm(filepath, hmm)` while the
  binding and wrapper use `(hmm, filepath)`; stub corrected.
- Python tooling: ruff adopted, config in `pyproject.toml`; rules
  `B`/`E`/`F`/`I`/`UP` (`B` adopted at 0.12.0 after the B017 triage).
  mypy adopted 2026-09-19 (issue #16): `[tool.mypy]` targets
  `src/pylibhmm/__init__.py` explicitly (not the `src/pylibhmm` directory —
  `__init__.pyi` shadows it under mypy's normal package resolution, which
  would silently skip the `.py` body); `disallow_untyped_defs` +
  `check_untyped_defs` + `warn_unused_ignores` + `warn_redundant_casts` +
  `warn_return_any`, not full `strict`. Runs in ci.yml's `lint` job next to
  ruff. Zero `type: ignore` needed. Fixed two `__init__.pyi` mismatches
  found during the pass: `load_hmm()` returns the raw `_core.Hmm` (it does
  not reconstruct the validating `Hmm` wrapper the way `from_json`/
  `load_json` do) — stub corrected to `_core.Hmm`; `ModelCriteria` is a
  `typing.NamedTuple` at runtime but the stub declared a plain class with a
  `__new__` — stub corrected to subclass `NamedTuple`.
- Parity ledger (2026-09-02): `docs/PARITY.md` records verified binding
  behavior, intentional divergences, and open items for the
  libhmm ↔ pylibhmm boundary. Check before / update after any
  binding-parity review; don't back-fill claims for unaudited surfaces.
- Windows toolchain (2026-09-02): no CMake generator pin on dev
  machines — CMake auto-selects the newest installed VS (this machine:
  VS 2026 / MSVC 14.51 after an in-place 2022 upgrade). Minimum is
  VS 2022+ with the C++20 workload; toolset reproducibility is CI's
  job. See AGENTS.md Windows notes.
- C++ binding tooling: `scripts/lint-cpp.sh` — cppcheck with its own
  invocation (not a copy of libhmm's), requiring `--language=c++` for
  `_common.h` and a path-based suppression for libhmm's own headers.
  Verified clean as of 2026-07-14.
- **CI and tooling [2026-11-11]** (rules and incidents: CI House Style §1,
  §6, §8).
  - Runner labels float, except two in `wheels.yml`, each with its reason
    beside it (#48): `ubuntu-24.04-arm` (no floating arm64 Linux label)
    and `macos-15-intel` (see Known Gaps).
  - The canaries run weekly (Saturday; `ci.yml` 03:20, `wheels.yml` 03:25
    UTC). A `canary-report` job in each opens a "Canary failed" issue, or
    comments on the open one (#49). `pin-currency` therefore runs weekly.
    Saturday because macOS runners are least contended then; GitHub starts
    scheduled runs hours late.
  - A change to lint-tool pins only skips the build matrix (`changes` job).
  - Pre-commit (#50): file-hygiene hooks and ruff, enforced by a
    `precommit` CI job on all files. ruff left the `lint` job; the hook
    `rev` is its only pin (0.17.4 since #52). `.gitattributes` sets LF.
  - Dependabot updates the hook revs (`pre-commit` ecosystem).
  - `reviewdog/action-actionlint` stays at v1.83.0 or newer (#51).

## GitHub Synchronization [DERIVED]
Last reconciled against live GitHub state: 2026-09-02.
- GitHub is the collaborator-facing source for issues and milestones; this
  PLAN.md is the agent-facing durable project state. Keep both in sync.
- When creating, closing, reopening, retitling, or moving a GitHub issue or
  milestone, update this section in the same change set or note why it could
  not be updated.
- Reconcile this section against live GitHub state when either is true:
  (a) the task at hand involves reading the backlog to decide what to work
  on next, or creating/closing/retitling/moving an issue or milestone, or
  (b) more than 7 days have passed since the "Last reconciled" date above.
  Skip the check for tasks that don't touch the backlog or this file at
  all — a per-session or per-task refresh regardless of relevance is
  wasted effort in one direction and a rubber stamp in the other. Update
  the "Last reconciled" date whenever this section is actually re-checked,
  whether or not anything had drifted.
- Convention: open (actionable) milestones/issues are fully itemized here;
  closed/historical ones are summarized as counts only.

## GitHub Milestones [DERIVED]
- None currently exist in this repository (checked 2026-07-14).

## GitHub Issues Without Milestone [DERIVED]
- Open issues: 1 as of 2026-09-02 (live GitHub state not re-checked this
  session — see below):
  - #16 Adopt mypy: annotate __init__.py wrapper surface — implemented on
    branch `chore/mypy-adoption` (2026-09-19), not committed/merged, so
    left open here; close on GitHub once that branch merges.
- Closed issues: 10 as of 2026-09-02 (#12 lint-in-CI; #13 format pass;
  #14 B017 triage + B rule adopted; #25/#26 v4.4.0 API bound — shipped
  in 0.12.0; #15 pin-currency CI job, see Cross-Repo Dependencies; fetch
  full list via `gh issue list --state closed --json
  number,title,milestone -q '.[] | select(.milestone == null)'` if ever
  needed).

## In Progress [OPEN]
- **0.12.1 SHIPPED 2026-09-19** (travel session): PR #30 squash-merged
  (`7d6351b`), main CI green, signed tag v0.12.1 pushed [user-approved],
  wheels green on all five targets + sdist, PyPI 0.12.1 live, GitHub
  release published. Typing-only patch, same libhmm pin: mypy adopted
  (#16 closed) and two stub corrections (`ModelCriteria` NamedTuple;
  `load_hmm` returns raw `_core.Hmm`). Whether `load_hmm` SHOULD rebuild
  the validating wrapper like `load_json` is filed as #31 (options: wrap,
  keep documented, or deprecate the XML path harder); unmilestoned.
- (none currently tracked — populate as work starts)

## Known Gaps [OPEN]
- mypy adoption: **implemented 2026-09-19** (issue #16), on branch
  `chore/mypy-adoption`, not yet merged. `__init__.py`'s wrapper surface
  (`set_pi`, `set_trans`, calculator/trainer `__init__`s, `pi`/`trans`/
  `sequences`/`observations` params, etc.) is now fully annotated; see
  Decided for config and the two `__init__.pyi` fixes it surfaced.
  Retained here until the branch merges.
- Lint-in-CI: **closed 2026-09-02** (issue #12). ci.yml's `lint` job runs
  `ruff check` + `ruff format --check` (ruff version-pinned in the
  workflow — bump deliberately) and `scripts/lint-cpp.sh` (libhmm headers
  cloned at the CMakeLists.txt `GIT_TAG` pin). Retained as the record of
  where lint enforcement lives.
- Stale FetchContent pin risk: **closed 2026-07-24** (issue #15). This
  repo prefers a local `../libhmm` checkout when present, so the pin could
  silently drift on any machine that always has a fresh local libhmm
  alongside it. Now caught mechanically by the `pin-currency` canary job —
  see Cross-Repo Dependencies. Retained here as a record of why the check
  exists, not as an open gap.
- **macOS x86_64 wheels still need the last Intel runner** [OPEN,
  2026-11-11]. Cross-building x86_64 on `macos-latest` failed on libhmm
  v4.4.1 (Actions run 43053531058: `unknown target CPU 'armv8-a'`),
  because libhmm chose its SIMD path from the build host. libhmm fixed
  that on `main` (libhmm #149) but has not released it. Next: when a
  libhmm release carries #149, bump `GIT_TAG`, replace the two macOS
  wheel jobs with one `macos-latest` job building `x86_64 arm64`, and
  dispatch `wheels.yml` to confirm before the next tag.

## Cross-Repo Dependencies [OPEN]
Pins libhmm via `FetchContent` at the `GIT_TAG` in `CMakeLists.txt` —
**that line is the single source of truth and the version is deliberately
not restated in prose here or anywhere else.** Restated copies drifted
before (libhmm's own PLAN.md carried a wrong value and a fabricated
"lag"); the rule now is to read the tag from `CMakeLists.txt`, never from
documentation.

Currency is enforced mechanically, not by prose: the `pin-currency` job in
the weekly CI canary compares `GIT_TAG` against libhmm's newest release
tag and fails on mismatch (GitHub issue #15).

**Done 2026-08-26**: pin bumped to libhmm v4.4.1 (correctness patch,
released the same day), CI green on the bump commit, pylibhmm to 0.11.1 —
patch on the 0.11.0 precedent (parent patch → binding patch; users observe
the ten fixes). No binding-surface change: libhmm v4.4.1 adds only
documented throws (out-span guard, StudentT μ, JSON pi/trans validation),
which surface through the bindings as the C++ exceptions nanobind already
translates. Release status: see the tag/PyPI record in CHANGELOG v0.11.1.

From the v4.4.0 bump: libhmm's v4.4.0 API additions (topology
constraints, `fit_best_of_n()`, `sample()`, `clone()`) — BOUND 2026-09-02
(#25/#26, shipped as pylibhmm 0.12.0). No remaining binding gap against
the pinned libhmm v4.4.1.

**Done 2026-08-16 at the libhmm v4.3.0 bump**: the seven forced
`set(... FORCE)` option lines are deleted from the `FetchContent` branch, so
both dependency paths now converge on libhmm's `PROJECT_IS_TOP_LEVEL`
defaults. v4.3.0 retired the unprefixed spellings outright, so forcing them
had become a no-op as well as unnecessary.

Buildability of the pinned path is separately and continuously covered:
CI has no `../libhmm` sibling, so every CI run already exercises
`FetchContent`. Verified manually on macOS/AppleClang 2026-07-24 —
configure + build + 55-symbol import against the pin, clean. Note that
buildability and currency are different questions; CI covers the first on
every run, the second only weekly.

## Build-Stack Standardization (2026-07-23) [DERIVED]
Cross-repo effort tracked in the fleet standards repo
([record](https://github.com/OldCrow/standards/blob/main/records/BUILD-STANDARDIZATION-PLAN.md)).
Commits: `7e6db1d` (minimal CMakePresets.json, CMake minimum bumped to
3.25), `7a06b42` (local-source path adopts libhmm's `LIBHMM_*` option
names — coordinated with libhmm `8b0b6f7`; the local path forces
nothing, relying on libhmm's `PROJECT_IS_TOP_LEVEL` defaults). The
`FetchContent` path kept forcing the old unprefixed names off only until
the pin moved past libhmm's rename; that ended at the v4.3.0 bump
(`c48008c`, 2026-08-16 — see Cross-Repo Dependencies), so both paths now
converge on the same defaults. AGENTS.md's "Dependency resolution order"
section matches.

## Wheel Build Contract (2026-08-16) [DERIVED]
Settled at v0.10.0, after the shipped 0.9.2/0.9.3 declared
`requires-python >= 3.11` while building no cp311 wheel — metadata admitted
users the wheel set did not serve, so pip handed them the sdist and a local
libhmm compile. Three rules, all of which failed silently before:

- **The interpreter set is an ALLOWLIST** (`CIBW_BUILD`), never a denylist. A
  denylist cannot express "nothing ships untested": it fails open for every
  interpreter upstream adds, and for prefixes it does not literally match
  (`cp314-*` misses free-threaded `cp314t-`). `musllinux` stays under
  `CIBW_SKIP` — an ABI axis orthogonal to the interpreter set, applied after
  `CIBW_BUILD`.
- **The allowlist is DEFINED as "what ci.yml's matrix covers."** Adding an
  interpreter to one without the other makes the rule decoration. This is why
  ci.yml gained free-threaded 3.14t; pylibstats still ships `cp314t-*` with no
  3.14t row and has the gap this repo closed.
- **`requires-python` must match the built set.** Narrowing the wheels without
  narrowing the metadata is the 0.9.2 defect, and it is invisible in CI.

`wheel.py-api = "cp312"` and `${SKBUILD_SABI_COMPONENT}` on
`find_package(Python)` are a PAIR — the first only TAGS a wheel abi3, the
second is what actually builds one. Setting the first alone yields an
abi3-tagged, version-locked binary that installs on 3.13+ and then fails to
import, and **CI cannot detect it**, because cibuildwheel tests each wheel on
the interpreter that built it — the one version where the broken form works.
Check it directly instead: the module must be `_core.pyd`/`_core.so` importing
`python3.dll`/`libpython3.so`, not a version-stamped name against
`python312.*`. Keeping cp313/cp314 in the allowlist (they emit no extra wheel)
is what makes cibuildwheel install the abi3 wheel on interpreters it was not
built with, which is the only check that closes the class.

cibuildwheel is pinned, not floating: unpinned, the interpreter set it knows
about grows on upstream's schedule rather than ours.

Published as a fleet standard 2026-08-16:
[CI House Style §9](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md#9-wheel-builds-pylibhmm-pylibstats),
merged with pylibstats' twin incidents. AGENTS.md's CI/Validation section
carries the day-to-day summary; this section stays as the incident record
behind the rules.

## Next Steps
Bindings catch-up track, decided 2026-09-02 (user delegated the
catch-up-vs-widen call; catch-up chosen — the C++ fleet is at a natural
pause after corvus v1.0.0, the v4.4.0 additions are stable shipped API
that the adoption round will not change, and deferring only stacks the
gap onto the adoption-era bump, muddying a behavior-change release with
a feature surface). Order is deliberate — format before feature work so
the feature diffs are clean, format before CI wiring so a format check
can go in green:
1. #13 `ruff format` pass as its own change. DONE 2026-09-02: 13 files
   reformatted (ruff 0.16.5), `ruff check` green, 165/165 tests pass.
2. #25 + #26 bind the libhmm v4.4.0 additions → release as 0.12.0
   (minor). DONE 2026-09-02: all six surfaces bound (scalar + `_mv`
   variants), 38 new tests, 203/203 pass. #14 rode along as planned —
   triage answer: every flagged site raises `ValueError`
   (std::invalid_argument via nanobind); `B` enabled in ruff. Toolchain
   note: this machine's VS 2022 was upgraded in place to VS 2026 (v18,
   MSVC 14.51); builds verified with CMake generator auto-detection and
   AGENTS.md's hard generator pin dropped (reproducibility is CI's job).
3. #12 wire `ruff check` + `scripts/lint-cpp.sh` into CI. DONE
   2026-09-02: `lint` job added to ci.yml (see Known Gaps for the
   design). Catch-up track complete.

Session close 2026-09-02: the whole track shipped and is green end to
end — v0.12.0 tagged and released on GitHub, wheels published to PyPI
(11 files), CI green on every run including the new lint job's first
two exercises. Two post-tag commits sit on main ahead of the release
(will ride the next release): the parity ledger (`docs/PARITY.md`,
c0353c4) and the negative-seed ValueError fix (025133b, 204/204 tests).

Next up:
- The libhmm adoption-era pin bump when the corvus adoption spike lands
  upstream (minor if numbers users observe change — the 0.6.x
  pylibstats precedent). The next release also carries the two post-tag
  commits above.
- ~~#16 mypy~~ — DONE 2026-09-19 (merged as PR #30, shipped in 0.12.1).
- **Return from travel 2026-09-28.** Cross-repo task order:
  [CORVUS-ADOPTION-WORKPLAN.md](https://github.com/OldCrow/standards/blob/main/records/CORVUS-ADOPTION-WORKPLAN.md).
  This repo's share: the #31 `load_hmm` wrapper decision (any machine),
  then the pin bump after libhmm's patch.
  ~~[OPEN] `Python 3.14t` CI failure~~ **RESOLVED 2026-10-04.** From
  2026-09-28 the `ubuntu-latest / Python 3.14t` job failed at CMake
  Python discovery (`Could NOT find Python (missing: Interpreter
  Development.Module)`) in BOTH pylibstats and pylibhmm. Cause, upstream:
  scikit-build-core 1.1.0 set `Python_FIND_ABI` for free-threaded builds,
  and CMake 3.30–4.1.1 then cannot find `Development.Module`
  (scikit-build/scikit-build-core#1597). 1.1.1 (2026-10-02) sets it only
  on CMake 4.1.2+. The `<1.1` cap (2026-09-28) is replaced by
  `>=0.10,!=1.1.0,<1.2`; the exclusion keeps every resolver off 1.1.0.
  Discriminator: pylibhmm #34 failed on 1.1.0 and pylibstats #25 passed
  on 1.1.1, both with CPython 3.14.8t and CMake 3.31.6 — so 1.1.1, not
  the runner's Python bump, is the fix. `[tool.scikit-build]` now
  requires `cmake.version = ">=4.1.2"` (2026-10-04), upstream's
  supported CMake for free-threaded builds; scikit-build-core fetches it
  from PyPI over the runners' 3.31.6. No release bump — it ships with the
  next version. Rule: CI House Style §9.
  Keep pylibstats and pylibhmm on the same scikit-build-core bound; the
  `Python 3.14t` job is the gate for any bound change.
- Parity-ledger backlog (no issue filed): pre-0.12.0 surfaces are
  unaudited in ledger terms; audit opportunistically when touching
  them. One low-severity open item recorded in the ledger.
