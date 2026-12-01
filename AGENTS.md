# Naming

Use descriptive names for project functions and files. Keep personal names
out of those identifiers and filenames.

# Long-turn native builds and copied deployments

For XTA work, record the active turn's start once. Prefer the Codex thread
metadata `turns[].startedAt` (the current thread ID is available as
`CODEX_THREAD_ID`); otherwise record the first clock reading and identify it as
a lower bound. Preserve that start across compaction and clarifying messages
about the same work. Do not repeatedly poll elapsed time.

Make one elapsed-time check near the end of the turn, after source edits settle.
If the work has taken more than 30 minutes, the coordinator must verify/refresh
the current Linux deployment cache before the final response:

```text
python -B tools/build_linux_native_cache.py --evidence-dir ../Scratch/Experiments/TASK_NAME/native-build
```

Use a task-specific evidence directory. The command reuses verified matching
keys and compiles only missing native inputs; ordinary unrelated Python edits
do not require recompilation. Do not wait for the threshold merely to trigger
a build. Explicit build requests and validation of native changes can require
earlier builds. If source changes after a build, ensure the final cache still
matches. Subagents report changes; only the coordinator publishes the pair.
If the local toolchain is unavailable or a build fails, report that accurately
and preserve the previous artifacts.

User-approved cleanup exception (2026-11-28): `build/native/` is the persistent,
Git-ignored deployment directory. Keep its validated binaries and receipts
during routine cleanup so a file copy of the checkout carries them to the
cluster. Other generated build/dist/egg-info output, logs, compiler toolchains
and test artifacts remain disposable or belong in Scratch as before.

Keep only the latest validated CPU/scheduler pair for each refreshed target.
Publish and verify both new artifacts before retiring recognized older keys
for that platform/Python ABI. Failed builds must not remove the previous pair.
Do not remove unrelated files, other targets, symlinks or entries that cannot
be safely retired. Never kill processes to clean a cache. Windows and Linux
artifacts are separate targets and may coexist. See Scratch's AGENTS.md for
the existing WSL/toolchain locations and `docs/native_cpu.md` for deployment.

# Release numbering

Before changing an actual release version, creating a release commit/tag, or
publishing, check the proposed transition against the latest released version
on the intended base ancestry. Check all local release tags for collisions and
consult the History map below for existing aliases. When publishing, check
remote refs as well; report remote state as unverified if unavailable.

Run `python -B tools/check_release_version.py --target-version MAJOR.MINOR.PATCH`
before making a release commit/tag. Omit `--target-version` to check committed
HEAD. Qualification and source-bundle creation run this check automatically.
Only pass `--acknowledge-gap vFROM:vTO --reason "..."` when the user has already
accepted that exact deviation; never invent a reason to make the check pass.

- Normal increments from `M.m.p` are `M.m.(p+1)`, `M.(m+1).0`, or `(M+1).0.0`.
  A normal minor/major increment does not require filling unused patch numbers.
- Warn the user before a proposed operation introduces an unexplained gap,
  starts a series above `.0`/`.0.0`, or reuses a release label for different
  source. State the previous version, proposed version, and missing/conflicting
  identities; distinguish another-branch, local-only, and development versions.
  Pause that versioning operation until the user acknowledges the deviation,
  unless that exact deviation was already explicitly accepted. Continue any
  independent work. Normal increments require no extra confirmation.
- A development version, source ZIP, or uncommitted snapshot does not count as
  a committed/tagged release. Keep development and release provenance distinct.
- Do not renumber, retag, rewrite history, or invent/backfill a checkpoint to
  conceal a gap. Those actions require explicit user direction. Do not repeat
  warnings about already documented/accepted historical gaps unrelated to the
  proposed operation.
- Before reporting a release complete, verify that its source version, launcher,
  commit message and tag agree, and state whether the commit/tag is local or
  published. Commits and tags still occur only when requested.

# Historical release identities

Before interpreting History, Results, old qualification reports, or release
baselines, read the [version/commit map](../Scratch/Data/XTA/History/release/version_migrations.json)
and [interpretation rules](../Scratch/Data/XTA/History/release/README.md#historical-release-identities).
In a worktree, resolve these from the canonical History directory:
`%USERPROFILE%\Documents\ChatGPT\Scratch\Data\XTA\History`.

On 2026-10-05, the listed old v24 releases became v23 and old v25 releases became
v24. Old evidence retains its original labels, paths, bytes, and hashes. A bare
v24 label can belong to either numbering scheme; never resolve it by name alone.
Use the exact commit mapping and retained source manifests. Development/dirty
run labels do not establish source equivalence, even when their base commit maps.
In new analysis, state both the original label and its renamed release equivalent
when known. Do not apply this migration to future releases or unrelated versions.
