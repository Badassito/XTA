from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from tools import build_linux_native_cache as tool

PROFILE_NAME = tool.PROFILE_NAME


def test_windows_wrapper_passes_paths_with_spaces_as_single_arguments(tmp_path, monkeypatch):
    script = tmp_path / "copied checkout/tools/build_linux_native_cache.py"
    evidence = tmp_path / "task evidence"
    monkeypatch.setattr(tool, "ROOT", script.parents[1])
    monkeypatch.setattr(tool, "__file__", str(script))
    calls = []

    def wslpath(command, *, encoding):
        calls.append(command)
        return f"/mnt/c/translated path {len(calls)}\n"

    monkeypatch.setattr(tool.subprocess, "check_output", wslpath)
    args = SimpleNamespace(wsl_distro="Test Linux", toolchain=None, linux_python="/opt/other env/bin/python")
    prefix = ["wsl.exe", "--distribution", "Test Linux", "--exec"]
    assert tool.windows_command(args, evidence) == [
        *prefix, "/opt/other env/bin/python", "-X", "utf8", "-B", "/mnt/c/translated path 2",
        "--linux-stage", "--toolchain", "/mnt/c/translated path 1", "--evidence-dir", "/mnt/c/translated path 3",
    ]
    expected = [tmp_path / "Scratch" / tool.TOOLCHAIN, script, evidence]
    assert calls == [[*prefix, "wslpath", "-a", "-u", path.resolve().as_posix()] for path in expected]


def test_linked_worktree_uses_main_checkout_scratch(tmp_path, monkeypatch):
    checkout = tmp_path / "worktrees" / "linked copy"
    checkout.mkdir(parents=True)
    (checkout / ".git").write_text("gitdir: unused")
    monkeypatch.setattr(tool, "ROOT", checkout)
    common = tmp_path / "main workspace" / "repo" / ".git"

    def git_common_dir(command, *, encoding):
        assert command == ["git", "-C", str(checkout), "rev-parse", "--path-format=absolute", "--git-common-dir"]
        return f"{common}\n"

    monkeypatch.setattr(tool.subprocess, "check_output", git_common_dir)
    assert tool.workspace_scratch() == tmp_path / "main workspace" / "Scratch"


def test_tool_refuses_evidence_inside_source_but_accepts_sibling(tmp_path, monkeypatch):
    source = tmp_path / "copied checkout"
    monkeypatch.setattr(tool, "ROOT", source)
    assert tool.evidence_root(tmp_path / "scratch evidence") == tmp_path / "scratch evidence"
    with pytest.raises(ValueError, match="outside the source checkout"):
        tool.evidence_root(source / "build" / "logs")


def test_linux_build_preflight_resolves_system_setuptools_in_child_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(tool.os, "access", lambda _tool, _mode: True)
    kit = tmp_path / "toolchain kit"
    env = tool.compiler_environment(kit)
    assert env["PYTHONPATH"].split(os.pathsep) == [str(kit / "usr/lib/python3/dist-packages"),
        str(kit / "python-wheels-site"), str(Path("/usr/lib/python3/dist-packages"))]

    def probe(command, **options):
        assert options["env"] is env
        assert command[-2:] == ["-c", "import setuptools; print(setuptools.__version__)"]
        return subprocess.CompletedProcess(command, 0, stdout="68.1.2\n")

    monkeypatch.setattr(tool.subprocess, "run", probe)
    assert tool.check_build_dependencies(env, tmp_path) == "68.1.2"
    assert (tmp_path / "build-dependencies.log").read_text() == "68.1.2\n"


def fake_artifact(directory, artifact, profile, content=b"verified binary"):
    binary = directory / artifact.binary
    binary.parent.mkdir(parents=True)
    binary.write_bytes(content)
    (directory / PROFILE_NAME).write_text(json.dumps(
        {"profile": profile, "binary_sha256": sha256(content).hexdigest()},
    ))


def test_matching_cache_skips_subprocess_and_rejects_profile_or_binary_mismatch(tmp_path, monkeypatch):
    artifact = tool.Artifact("cpu", "key", Path("cpu.so"))
    cache = tmp_path / "build/native"
    target = artifact.directory(cache)
    profile = {"compiler": "GCC 13", "flags": "-mtune=sapphirerapids"}
    fake_artifact(target, artifact, profile)

    def no_compiler(*args, **kwargs):
        pytest.fail("An existing key cannot start the compiler")

    monkeypatch.setattr(tool.subprocess, "run", no_compiler)
    assert tool.build_artifact(artifact, cache, tmp_path / "stage", tmp_path, profile, {}) == (target, True)
    with pytest.raises(RuntimeError, match="profile or binary bytes differ"):
        tool.build_artifact(artifact, cache, tmp_path / "stage", tmp_path, {**profile, "compiler": "GCC 14"}, {})
    (target / artifact.binary).write_bytes(b"damaged binary")
    with pytest.raises(RuntimeError, match="profile or binary bytes differ"):
        tool.build_artifact(artifact, cache, tmp_path / "stage", tmp_path, profile, {})
    assert (target / artifact.binary).read_bytes() == b"damaged binary"


def test_publish_copies_profile_without_replacing_occupied_key(tmp_path):
    artifact = tool.Artifact("scheduler", "key", Path("XTA/scheduler.so"))
    stage = tmp_path / "stage"
    destination = tmp_path / "source/build/native"
    profile = {"compiler": "GCC 13"}
    fake_artifact(stage, artifact, profile)
    installed = tool.publish_artifact(stage, destination, artifact, profile)
    assert installed == destination / "native-scheduler/key"
    assert (installed / artifact.binary).read_bytes() == b"verified binary"
    assert not list(installed.parent.glob(".publish-*"))
    with pytest.raises(RuntimeError, match="profile or binary bytes differ"):
        tool.publish_artifact(stage, destination, artifact, {"compiler": "GCC 14"})
    assert (installed / artifact.binary).read_bytes() == b"verified binary"
    assert (installed / PROFILE_NAME).read_bytes() == (stage / PROFILE_NAME).read_bytes()


def old_artifact(cache, artifact, label, *, abi="cpython-312", platform="linux-x86_64"):
    identity = {"schema": f"xta.native_{artifact.kind}_build/1", "platform": platform,
                "python_abi": abi, "filename": artifact.binary.name, "source_sha256": label}
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = cache / f"native-{artifact.kind}" / key
    binary = directory / artifact.binary
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"previous")
    (directory / artifact.receipt_name).write_text(json.dumps(
        {**identity, "binary_sha256": sha256(binary.read_bytes()).hexdigest()},
    ))
    return directory


@pytest.mark.parametrize("failed_smoke", [None, "staged", "published"])
def test_only_successful_pair_retires_previous_recognized_linux_keys(tmp_path, monkeypatch, failed_smoke):
    destination = tmp_path / "source/build/native"
    artifacts = (tool.Artifact("cpu", "a" * 64, Path("cpu.so")),
                 tool.Artifact("scheduler", "b" * 64, Path("XTA/scheduler.so")))
    cpu, scheduler = artifacts
    stale_cpu = old_artifact(destination, cpu, "previous cpu")
    stale_scheduler = old_artifact(destination, scheduler, "previous scheduler")
    other_abi = old_artifact(destination, cpu, "other ABI", abi="cpython-313")
    other_platform = old_artifact(destination, cpu, "other platform", platform="win-amd64")
    foreign = old_artifact(destination, cpu, "contains user file")
    (foreign / "local-notes.txt").write_text("keep")
    unknown = destination / "native-cpu/misc-files"
    unknown.mkdir()
    previous = tool.previous_entries(destination, artifacts)
    concurrent = old_artifact(destination, scheduler, "published during build")
    profile = {"compiler": "GCC 13"}
    staged = [artifact.directory(tmp_path / "stage") for artifact in artifacts]
    for artifact, directory in zip(artifacts, staged, strict=True):
        fake_artifact(directory, artifact, profile)

    def fake_smoke(paths, evidence, env, *, explicit):
        assert stale_cpu.is_dir() and stale_scheduler.is_dir(), "Previous pair was removed before verification"
        assert all(path.is_file() for path in paths)
        if failed_smoke == ("staged" if explicit else "published"):
            raise RuntimeError("simulated verification failure")

    monkeypatch.setattr(tool, "smoke", fake_smoke)
    monkeypatch.setattr(tool, "current_artifacts", lambda _: artifacts)
    if failed_smoke:
        with pytest.raises(RuntimeError, match="simulated verification failure"):
            tool.publish_current_pair(destination, artifacts, staged, tmp_path, {}, profile, previous)
        assert stale_cpu.is_dir() and stale_scheduler.is_dir()
        if failed_smoke == "staged":
            assert all(not artifact.directory(destination).exists() for artifact in artifacts)
    else:
        installed, cleanup = tool.publish_current_pair(destination, artifacts, staged, tmp_path, {}, profile, previous)
        assert set(cleanup["retired"]) == {str(stale_cpu), str(stale_scheduler)}
        assert not stale_cpu.exists() and not stale_scheduler.exists()
        assert all(path.is_file() for path in installed)
    assert all(path.is_dir() for path in (other_abi, other_platform, foreign, unknown, concurrent))
    assert (foreign / "local-notes.txt").read_text() == "keep"


def test_failed_retirement_reports_and_keeps_directory(tmp_path, monkeypatch):
    artifact = tool.Artifact("cpu", "a" * 64, Path("cpu.so"))
    destination = tmp_path / "build/native"
    directory = old_artifact(destination, artifact, "previous")

    def locked(path):
        assert path == directory
        raise PermissionError("binary still in use")

    monkeypatch.setattr(tool.shutil, "rmtree", locked)
    outcome = tool.retire_previous_entries(destination, [(artifact, directory)])
    assert outcome == {"retired": [], "retained": [{"path": str(directory), "reason": "binary still in use"}]}
    assert directory.is_dir()


ELF = """
Class: ELF64
Machine: Advanced Micro Devices X86-64
(NEEDED) Shared library: [libc.so.6]
(NEEDED) Shared library: [libstdc++.so.6]
Name: GLIBC_2.9
Name: GLIBC_2.38
Name: GLIBCXX_3.4.30
Name: CXXABI_1.3.9
"""


def test_elf_audit_uses_numeric_version_comparison():
    assert tool.audit_elf(ELF) == {
        "needed_libraries": ["libc.so.6", "libstdc++.so.6"],
        "minimum_symbol_versions": {"GLIBC": "2.38", "GLIBCXX": "3.4.30", "CXXABI": "1.3.9"},
    }


def test_elf_audit_accepts_public_glibc_thread_local_storage_runtime():
    result = tool.audit_elf(ELF + '\n(NEEDED) Shared library: [ld-linux-x86-64.so.2]\nName: GLIBC_2.3')
    assert 'ld-linux-x86-64.so.2' in result['needed_libraries']
    assert result['minimum_symbol_versions']['GLIBC'] == '2.38'


@pytest.mark.parametrize("problem", ["Name: GLIBC_2.39", "Name: GLIBCXX_3.4.31",
                                     "Name: GLIBC_PRIVATE", "(NEEDED) Shared library: [ld-linux-aarch64.so.1]",
                                     "Name: CXXABI_1.3.10", "(RUNPATH) Library runpath: [/build]",
                                     "(NEEDED) Shared library: [libunexpected.so.1]"])
def test_elf_audit_rejects_incompatible_dependencies(problem):
    with pytest.raises(RuntimeError):
        tool.audit_elf(ELF + problem)
