# Compatibility notes

## Python and compiler support

- Python: 3.11+
- C++: C++20 compiler
- CMake: 3.25+
- Linux: GCC >= 12 or Clang >= 14 (C++20). Without a local `../libhmm`,
  CMake fetches libhmm at the pinned `GIT_TAG`.
- macOS: 13 Ventura minimum, inherited from `libhmm` v4. Catalina (10.15) is
  unsupported; the `LIBHMM_ALLOW_UNSUPPORTED_CATALINA_HOMEBREW_LIBCXX` option
  it used was removed in libhmm v4 (see libhmm MIGRATION.md). Build the
  extension and `libhmm` for the same architecture as the active Python.
- Windows (MSVC): the Visual Studio CMake generator locates its own
  toolchain, so no per-session `vcvars` activation; non-VS generators and
  direct `cl.exe` use still need it. Do not pin a generator locally. Setup,
  Smart App Control and CMake version:
  [WINDOWS-TOOLCHAIN.md](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md).

## libhmm version

The binding builds against the `libhmm` tag named by `GIT_TAG` in
`CMakeLists.txt`. That line is the only place the version is stated, and
the weekly `pin-currency` CI job reads it there.

## SIMD and wheel portability

`libhmm` build defaults target the build machine CPU (`-march=native` on GCC/Clang or CPU-selected `/arch` on MSVC). This is ideal for local development and benchmarks, but binary wheels require additional controls to avoid producing architecture-specific artifacts that fail on older CPUs.

Current recommendation:

1. Validate source builds first on all target OSes.
2. Enable wheel publishing only after finalizing a portable SIMD policy for dependency builds.

## Local source preference

`pylibhmm` CMake uses `../libhmm` when available to support side-by-side development with the local C++ project.
