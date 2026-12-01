# Native CPU kernels

XTA builds its bulk CPU kernels ahead of time as a C++17 extension for CPython.
Platform wheels include the extension, so launching an installed wheel needs no
compiler. The CPU extension is independent of the native detector scheduler and
CUDA. Numerical operations stop with a diagnostic if a compatible CPU extension
cannot be loaded. CLI help and version discovery do not need it.

## Running from source

Use the same Python interpreter that will run XTA. Install setuptools, the
CPython development headers, and a C++17 compiler. On Windows, use MSVC Build
Tools and the Windows SDK. The CPU extension uses the Python buffer protocol and
does not need NumPy headers. The Unix CPU extension requests `-O3` and keeps the
strict floating-point flags. The build recipe adds no target ISA flags.
Supported x86-64 GCC, Clang and MSVC builds contain three runtime-selected
tiers: **AVX-512, AVX2 and baseline SSE2/scalar**. The module entry points and
capability checks remain at the baseline ISA. No global `-march` or `/arch`
switch is needed to include the wide kernels, and strict floating-point flags
remain in force.
Linux CPU and scheduler builds omit debug sections and hide internal symbols;
the Python module entry points remain exported. The source and build recipes
remain available for an explicitly prepared debugging build. These changes
reduce deployment and hashing bytes without requiring a newer global ISA.

## SIMD dispatch and cluster checks

The runtime chooses the highest eligible tier once CPU and OS register support
have been checked. AVX2 requires AVX/AVX2, FMA, POPCNT, XSAVE/OSXSAVE and enabled
XMM/YMM state. AVX-512 additionally requires F/BW/DQ/VL and enabled opmask/full
ZMM state. A missing feature or OS state selects the lower tier. Other target
architectures use their baseline implementation.

| Kernel group | Wide operations |
|---|---|
| Dense and packed masks | Foreground counts, bounding boxes, packing, unpacking and CVOL counts |
| Retina | Ordered per-channel FMA accumulation and mask/confidence merge |
| Cartesian gray8 rendering | Unfused temporal interpolation with explicit ties-to-even output |
| Confidence and journal | Score masking/merge, rank packing, journal mask/score encoding and masked rank assignment |
| Reconciliation | Per-pixel vote counts and float32 sums in original group order |

Coordinate geometry, trigonometry and other routines without a listed variant
retain their ordinary implementations. The selected tier is a dispatch ceiling:
short rows, non-unit strides, alias-sensitive operations and scalar tails can
use narrower or baseline code. Public output bytes and counts are checked across
tiers; internal Retina NaN payload bits are not part of its mask/score output.

TTA/PTA/LTA preflight prints one line per process, for example:

```text
Native CPU SIMD dispatch: avx512 (available: baseline, avx2, avx512; compiled: baseline, avx2, avx512).
```

TTA execution provenance also records `native_cpu_simd`. To inspect a copied
checkout without running inference:

```text
python -B -c "from XTA.native_cpu import load_native_cpu; print(load_native_cpu().simd_info())"
```

This fallback concerns the native extension; Python and other dependencies keep
their own platform requirements. The private `_set_simd_test_tier` hook exists
for qualification, can only select supported tiers, and must be restored after
a test. It does not change CPU capabilities or mask instructions used by other
libraries. There is no new production environment switch.

For a warmed local kernel comparison, use:

```text
python -B tools/benchmark_native_simd.py --output-dir ../Scratch/Experiments/TASK_NAME/simd-benchmark --warmup-seconds 60
```

This checks complete public outputs on every sample and records medians for
each available tier. It measures individual local calls, not cluster throughput.

```text
python -B tools/build_native_cpu.py
```

Source builds default to the Git-ignored `build/native/native-cpu` directory.
Keep its complete keyed subdirectories and JSON receipts when copying the
checkout. Matching Windows and Linux artifacts can coexist: the key includes
the source identity, platform and Python ABI. No environment variables are
needed when launching the copied source with the matching interpreter.

Explicit `XTA_NATIVE_CPU_BINARY` and `XTA_NATIVE_CPU_ARTIFACTS` overrides take
precedence. Without overrides, the loader checks the bundled directory first,
then the legacy user cache: `%LOCALAPPDATA%\XTA\native-cpu` on Windows, or
`$XDG_CACHE_HOME/xta/native-cpu` / `~/.cache/xta/native-cpu` on Linux. A malformed
matching entry is rejected; a stale source or other-platform key is not used.
To use an external directory, pass `--artifacts-dir DIRECTORY` and set
`XTA_NATIVE_CPU_ARTIFACTS` to it. In-checkout artifacts are allowed only beneath
`build/native`, with symlink escapes rejected.

The tool prints the extension path. You can also select that path with
`XTA_NATIVE_CPU_BINARY` in a matching source checkout. Keep the adjacent
`native_cpu_build.json` receipt together with the extension. The source loader
checks the native build source fingerprint, CPython ABI, and binary digest.
Rebuild with the selected interpreter if any native build input changes.
Both artifact identities include `setup.py`, so a change to that shared recipe
requires new CPU and scheduler artifacts for source launches.
Launches load an existing matching artifact and never start a CPU compiler.

## Preparing a Linux file-copy deployment from Windows

```text
python -B tools/build_linux_native_cache.py --evidence-dir ../Scratch/Experiments/TASK_NAME/native-build
```

The local WSL driver builds the Linux CPython 3.12 CPU/scheduler pair with
Sapphire Rapids tuning and portable ISA dispatch. It stages compilation and
logs in Scratch, checks ELF dependencies and actual imports without allowing
compiler subprocesses, and publishes both keys under `build/native`. It checks
the compiler profile as well as the normal source/ABI/binary receipt before
reusing a local build. The retained cluster library requirements are an offline
baseline; an actual cluster import remains a separate deployment check.

Copy `build/native` together with the source. Git clones, Git-based exports
and source-only archives normally omit this ignored directory. Existing explicit
native cache/binary overrides still take precedence and may need updating.
The scheduler follows the same discovery rules under `native-scheduler`.

After both current Linux artifacts validate, the paired tool retires recognized
older keys for that Linux/Python target. Other targets and unknown files are
preserved. Failed builds keep the previous pair, and cleanup failures are
reported without forcing removal. Keep `build/native` during routine cleanup;
logs, compiler inputs and test fixtures stay in Scratch. The 30-minute agent
refresh rule is documented in the repository's `AGENTS.md`.

## Building a wheel

```text
python -m pip wheel . --no-deps --wheel-dir PATH_OUTSIDE_CHECKOUT
```

A standard platform wheel includes the CPU extension and the native TTA
scheduler. Release qualification explicitly builds the CPU extension in its
own evidence directory before running repository tests. See the
[maintenance guide](maintenance.md) for packaging and qualification checks.
