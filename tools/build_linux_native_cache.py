"""Prepare a copyable Linux CPython 3.12 native cache using the local WSL toolchain."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DISTRO = "Cerebras-Simulator"
TOOLCHAIN = "Experiments/native-migration-20261126/validation/linux/toolchain"
LINUX_PYTHON = (
    "Experiments/pre-run-tuning-20261126/deployment/"
    "codec-prebuild-proof-7841aa7cc30d0f17/venvs/ultralytics/bin/python"
)
PROFILE_NAME = "linux_build_profile.json"
CACHE_VARS = (
    "XTA_NATIVE_CPU_BINARY", "XTA_NATIVE_SCHEDULER_BINARY",
    "XTA_NATIVE_CPU_ARTIFACTS", "XTA_NATIVE_SCHEDULER_CACHE", "XTA_BUILD_EXTENSION",
)
CLUSTER_SYMBOL_LIMITS = {"GLIBC": (2, 38), "GLIBCXX": (3, 4, 30), "CXXABI": (1, 3, 9), "GCC": (3, 4)}
# General-dynamic C++ thread-local storage uses the glibc loader's public
# __tls_get_addr ABI. Keep this exact x86-64 SONAME, not a loader wildcard.
CORE_LIBRARIES = {"libc.so.6", "libm.so.6", "libstdc++.so.6", "libgcc_s.so.1",
                  "ld-linux-x86-64.so.2"}


def evidence_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("The evidence directory must be outside the source checkout")
    return path


def workspace_scratch() -> Path:
    """Use the main checkout's sibling Scratch even from a linked worktree."""
    if (ROOT / ".git").is_file():
        common = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            encoding="utf-8",
        ).strip()
        return Path(common).parent.parent / "Scratch"
    return ROOT.parent / "Scratch"


def windows_command(args, evidence: Path) -> list[str]:
    prefix = ["wsl.exe", "--distribution", args.wsl_distro, "--exec"]

    def linux_path(path: str | Path) -> str:
        if isinstance(path, str) and path.startswith("/"):
            return path
        windows_path = Path(path).expanduser().resolve().as_posix()
        result = subprocess.check_output([*prefix, "wslpath", "-a", "-u", windows_path], encoding="utf-8")
        return result.removesuffix("\n").removesuffix("\r")

    scratch = workspace_scratch() if not (args.linux_python and args.toolchain) else None
    python = linux_path(args.linux_python or scratch / LINUX_PYTHON)
    kit = linux_path(args.toolchain or scratch / TOOLCHAIN)
    script = linux_path(Path(__file__))
    return [*prefix, python, "-X", "utf8", "-B", script, "--linux-stage", "--toolchain", kit,
            "--evidence-dir", linux_path(evidence)]


def compiler_environment(kit: Path) -> dict[str, str]:
    libraries = kit / "usr/lib/x86_64-linux-gnu"
    gcc_dir = kit / "usr/lib/gcc/x86_64-linux-gnu/13"
    cc = str(kit / "usr/bin/x86_64-linux-gnu-gcc-13")
    cxx = str(kit / "usr/bin/x86_64-linux-gnu-g++-13")
    for tool in (cc, cxx):
        if not os.access(tool, os.X_OK):
            raise ValueError(f"The local GCC 13 toolchain is missing {tool}")
    flags = [f"--sysroot={kit}", f"-B{gcc_dir}/", f"-B{libraries}/", f"-I{kit / 'usr/include/python3.12'}",
             "-O3", "-mtune=sapphirerapids"]
    text_flags = shlex.join(flags)
    python_packages = (kit / "usr/lib/python3/dist-packages", kit / "python-wheels-site",
                       Path("/usr/lib/python3/dist-packages"))
    return {
        "CC": shlex.quote(cc), "CXX": shlex.quote(cxx), "CFLAGS": text_flags, "CXXFLAGS": text_flags,
        "LDFLAGS": text_flags,
        "LDSHARED": shlex.join([cxx, "-shared", *flags]),
        "LD_LIBRARY_PATH": os.pathsep.join(map(str, (libraries, libraries / "lapack", libraries / "blas"))),
        "PYTHONPATH": os.pathsep.join(map(str, python_packages)),
        "PATH": os.pathsep.join((str(kit / "usr/bin"), "/usr/bin", "/bin")),
        "LC_ALL": "C", "XTA_BUILD_INTEL": "none",
    }


def check_build_dependencies(env: dict, evidence: Path) -> str:
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-c", "import setuptools; print(setuptools.__version__)"],
        cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = evidence / "build-dependencies.log"
    log.write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"The selected Linux Python could not import setuptools. See {log}")
    return result.stdout.strip().splitlines()[-1]


@dataclass(frozen=True)
class Artifact:
    kind: str
    key: str
    binary: Path

    @property
    def receipt_name(self) -> str:
        return f"native_{self.kind}_build.json"

    def directory(self, cache: Path) -> Path:
        return cache / f"native-{self.kind}" / self.key


def current_artifacts(root: Path) -> tuple[Artifact, Artifact]:
    from XTA import native_cpu_build as cpu, native_scheduler_build as scheduler

    cpu_identity = cpu._identity()
    scheduler_identity = scheduler._build_identity()
    return (
        Artifact("cpu", cpu._destination(root, cpu_identity).name, Path(cpu_identity["filename"])),
        Artifact("scheduler", scheduler._destination(root, scheduler_identity).name,
                 Path("XTA") / scheduler_identity["filename"]),
    )


def validate_profile(directory: Path, artifact: Artifact, profile: dict) -> None:
    current = {"profile": profile, "binary_sha256": sha256((directory / artifact.binary).read_bytes()).hexdigest()}
    try:
        previous = json.loads((directory / PROFILE_NAME).read_bytes())
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Cannot reuse {directory}: missing or unreadable Linux compiler profile") from error
    if previous != current:
        raise RuntimeError(f"Cannot reuse {directory}: Linux compiler profile or binary bytes differ")


def audit_elf(output: str) -> dict:
    if "ELF64" not in output or "Advanced Micro Devices X86-64" not in output:
        raise RuntimeError("The native extension is not an ELF64 x86-64 binary")
    needed = set(re.findall(r"Shared library: \[([^\]]+)\]", output))
    if needed - CORE_LIBRARIES or re.search(r"\((?:RPATH|RUNPATH)\)", output):
        raise RuntimeError("The native extension has unexpected runtime library dependencies or search paths")
    if re.search(r"\bName:\s*GLIBC_PRIVATE\b", output):
        raise RuntimeError("The native extension depends on a private glibc ABI")
    versions = {}
    for name, limit in CLUSTER_SYMBOL_LIMITS.items():
        matches = re.findall(rf"Name: {name}_([0-9.]+)", output)
        if matches:
            maximum = max(tuple(map(int, entry.split("."))) for entry in matches)
            versions[name] = ".".join(map(str, maximum))
            if maximum > limit:
                raise RuntimeError(f"The extension requires {name}_{versions[name]}, beyond the observed cluster baseline")
    return {"needed_libraries": sorted(needed), "minimum_symbol_versions": versions}


def build_artifact(artifact: Artifact, destination: Path, staging: Path, evidence: Path, profile: dict, env: dict):
    installed = artifact.directory(destination)
    if installed.resolve() != installed:
        raise RuntimeError(f"Refusing a linked native build path: {installed}")
    if installed.exists():
        validate_profile(installed, artifact, profile)
        return installed, True

    flag = "--artifacts-dir" if artifact.kind == "cpu" else "--cache-dir"
    builder = ROOT / "tools" / f"build_native_{artifact.kind}.py"
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(builder), flag, str(staging / f"native-{artifact.kind}")],
        cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = evidence / f"{artifact.kind}-build.log"
    log.write_text(result.stdout, encoding="utf-8")
    staged = artifact.directory(staging)
    if result.returncode or not (staged / artifact.binary).is_file():
        raise RuntimeError(f"The {artifact.kind} build failed. See {log}")
    digest = sha256((staged / artifact.binary).read_bytes()).hexdigest()
    (staged / PROFILE_NAME).write_text(json.dumps({"profile": profile, "binary_sha256": digest}, indent=2) + "\n")
    return staged, False


def publish_artifact(directory: Path, destination: Path, artifact: Artifact, profile: dict) -> Path:
    target = artifact.directory(destination)
    if target.resolve() != target:
        raise RuntimeError(f"Refusing a linked native build path: {target}")
    if directory != target and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        # Copy to a sibling to allow an atomic publish even when the build ran on another drive.
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=target.parent) as temporary:
            copied = Path(temporary) / artifact.key
            shutil.copytree(directory, copied)
            try:
                copied.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    validate_profile(target, artifact, profile)
    return target


def previous_entries(destination: Path, artifacts: tuple[Artifact, ...]) -> list[tuple[Artifact, Path]]:
    """Snapshot existing directory names so concurrent publications are left alone."""
    entries = []
    for artifact in artifacts:
        parent = artifact.directory(destination).parent
        if parent.resolve() == parent and parent.is_dir():
            entries.extend((artifact, path) for path in parent.iterdir()
                           if path.name != artifact.key and re.fullmatch(r"[0-9a-f]{64}", path.name))
    return entries


def recognized_old_entry(destination: Path, artifact: Artifact, directory: Path) -> bool:
    parent = artifact.directory(destination).parent
    if (directory.parent != parent or directory.resolve() != directory or not directory.is_dir()
            or not directory.is_relative_to(destination) or directory.name == artifact.key
            or re.fullmatch(r"[0-9a-f]{64}", directory.name) is None):
        return False
    receipt_path = directory / artifact.receipt_name
    binary = directory / artifact.binary
    # Leave directories with foreign files or links alone, even if a receipt looks familiar.
    children = list(directory.iterdir())
    allowed = {artifact.receipt_name, artifact.binary.parts[0], PROFILE_NAME}
    if any(child.name not in allowed or child.is_symlink() for child in children):
        return False
    profile = directory / PROFILE_NAME
    if profile.exists() and not profile.is_file():
        return False
    if artifact.kind == "scheduler" and (not binary.parent.is_dir() or list(binary.parent.iterdir()) != [binary]):
        return False
    if binary.is_symlink() or not binary.is_file() or not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_bytes())
    except (OSError, ValueError):
        return False
    if not isinstance(receipt, dict) or any(receipt.get(key) != value for key, value in {
        "schema": f"xta.native_{artifact.kind}_build/1", "platform": "linux-x86_64",
        "python_abi": "cpython-312", "filename": artifact.binary.name,
    }.items()):
        return False
    binary_digest = receipt.pop("binary_sha256", None)
    fingerprint = sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()
    return fingerprint == directory.name and sha256(binary.read_bytes()).hexdigest() == binary_digest


def retire_previous_entries(destination: Path, entries: list[tuple[Artifact, Path]]) -> dict[str, list]:
    result = {"retired": [], "retained": []}
    for artifact, directory in entries:
        try:
            if not recognized_old_entry(destination, artifact, directory):
                result["retained"].append({"path": str(directory), "reason": "different target or unrecognized entry"})
                continue
            shutil.rmtree(directory)
            result["retired"].append(str(directory))
        except (OSError, RuntimeError) as error:
            result["retained"].append({"path": str(directory), "reason": str(error)})
    return result


SMOKE = """
from array import array
import os
from pathlib import Path
import subprocess
import sys

source, cpu_path, scheduler_path, explicit = sys.argv[1:]
sys.path.insert(0, source)
if explicit == '1':
    os.environ['XTA_NATIVE_CPU_BINARY'] = cpu_path
    os.environ['XTA_NATIVE_SCHEDULER_BINARY'] = scheduler_path

def no_child(*args, **kwargs):
    raise RuntimeError('Native verification cannot spawn the compiler or other processes')

subprocess.Popen = no_child
from XTA.native_cpu import load_native_cpu
from XTA.native_scheduler import PreparedWorkScheduler, require_native_scheduler
cpu = load_native_cpu()
require_native_scheduler(tiles=True)
scheduler = sys.modules['XTA._prepared_scheduler']
if Path(cpu.__file__).resolve() != Path(cpu_path) or Path(scheduler.__file__).resolve() != Path(scheduler_path):
    raise RuntimeError('The native loader selected a different cache artifact')
data = memoryview(array('I', [0xBF800000, 0xC1200000, 0x3F800000]))[::-1]
if cpu.max_float32_magnitude_bits(data) != 0x41200000:
    raise RuntimeError('The native CPU kernel returned the wrong result')
with PreparedWorkScheduler(1, 256, 2):
    pass
print('Both exact native extensions passed the import and runtime smoke check.')
"""


def smoke(paths: list[Path], evidence: Path, env: dict, *, explicit: bool) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-B", "-c", SMOKE, str(ROOT), *map(str, paths), str(int(explicit))],
        cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = evidence / ("staged-smoke.log" if explicit else "bundled-smoke.log")
    log.write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Native import verification failed. See {log}")


def publish_current_pair(destination, artifacts, directories, evidence, env, profile, previous):
    pairs = list(zip(artifacts, directories, strict=True))
    smoke([directory / artifact.binary for artifact, directory in pairs], evidence, env, explicit=True)
    if current_artifacts(destination) != artifacts:
        raise RuntimeError("The native sources changed during the local build. Run the command again")
    installed = [publish_artifact(directory, destination, artifact, profile) / artifact.binary
                 for artifact, directory in pairs]
    smoke(installed, evidence, env, explicit=False)
    if current_artifacts(destination) != artifacts:
        raise RuntimeError("The native sources changed during verification. Previous cache entries were retained")
    return installed, retire_previous_entries(destination, previous)


def run_linux(kit: Path, evidence: Path) -> int:
    if sys.implementation.cache_tag != "cpython-312" or sysconfig.get_platform() != "linux-x86_64":
        raise RuntimeError("Use a Linux x86-64 CPython 3.12 interpreter for this cluster cache")
    evidence.mkdir(parents=True, exist_ok=True)
    evidence = Path(tempfile.mkdtemp(prefix="linux-native-", dir=evidence))
    print(f"Linux native cache evidence: {evidence}", flush=True)
    destination = ROOT / "build/native"
    if destination.resolve() != destination:
        raise RuntimeError(f"Refusing a linked native build root: {destination}")
    sys.path.insert(0, str(ROOT))
    artifacts = current_artifacts(destination)
    previous = previous_entries(destination, artifacts)
    compile_settings = compiler_environment(kit)
    source_env = {key: value for key, value in os.environ.items() if key not in CACHE_VARS}
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONOPTIMIZE", "CPATH",
                "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "CPPFLAGS"):
        source_env.pop(key, None)
    env = {**source_env, **compile_settings, "PYTHONDONTWRITEBYTECODE": "1"}
    compiler = subprocess.check_output([*shlex.split(env["CXX"]), "--version"], env=env, text=True).splitlines()[0]
    profile = {"version": 1, "compiler": compiler, "python": sys.version,
               "compiler_sha256": {
                   key: sha256(Path(shlex.split(env[key])[0]).read_bytes()).hexdigest() for key in ("CC", "CXX")
               },
               "build_environment": compile_settings}
    record = {"profile": profile, "source": str(ROOT), "cache": str(destination),
              "target_cluster_load_verified": False, "artifacts": {}}
    start = time.perf_counter()

    def build(artifact, staging):
        started = time.perf_counter()
        directory, reused = build_artifact(artifact, destination, staging, evidence, profile, env)
        binary = directory / artifact.binary
        inspected = subprocess.check_output(["readelf", "-W", "-h", "-d", "-V", str(binary)], env=env, text=True)
        (evidence / f"{artifact.kind}-elf.log").write_text(inspected, encoding="utf-8")
        record["artifacts"][artifact.kind] = dict(key=artifact.key, reused=reused,
            seconds=time.perf_counter() - started, receipt=json.loads((directory / artifact.receipt_name).read_bytes()),
            **audit_elf(inspected))
        return directory

    try:
        profile["setuptools"] = check_build_dependencies(env, evidence)
        with tempfile.TemporaryDirectory(prefix="stage-", dir=evidence) as temporary:
            staging = Path(temporary)
            with ThreadPoolExecutor(max_workers=len(artifacts)) as workers:
                directories = list(workers.map(lambda item: build(item, staging), artifacts))
            installed, record["cleanup"] = publish_current_pair(
                destination, artifacts, directories, evidence, source_env, profile, previous,
            )
            for artifact, path in zip(artifacts, installed, strict=True):
                record["artifacts"][artifact.kind]["binary"] = str(path)
                print(f"{artifact.kind}: {path}", flush=True)
            for retained in record["cleanup"]["retained"]:
                print(f"Retained {retained['path']}: {retained['reason']}", flush=True)
        record["status"] = "verified"
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        record["seconds"] = time.perf_counter() - start
        (evidence / "build-receipt.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True, type=Path, help="Directory outside the checkout for build evidence")
    parser.add_argument("--wsl-distro", default=DEFAULT_DISTRO)
    parser.add_argument("--toolchain", help="Path to the isolated Linux GCC 13 toolchain kit")
    parser.add_argument("--linux-python", help="Linux CPython 3.12 executable in the WSL distribution")
    parser.add_argument("--linux-stage", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        evidence = evidence_root(args.evidence_dir)
        if args.linux_stage:
            if not args.toolchain:
                raise ValueError("The Linux build stage requires --toolchain")
            return run_linux(Path(args.toolchain).resolve(), evidence)
        if os.name != "nt":
            raise ValueError("Run this driver using Windows Python to invoke the configured WSL distribution")
        return subprocess.run(windows_command(args, evidence), cwd=ROOT).returncode
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
