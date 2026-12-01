"""Source cache selection preserves portability and receipt validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from XTA import native_cpu_build as cpu, native_scheduler_build as scheduler


@pytest.fixture(params=["cpu", "scheduler"])
def cache(request, tmp_path, monkeypatch):
    kind = request.param
    source = tmp_path / "source"
    legacy = tmp_path / "user-cache" / f"native-{kind}"
    if kind == "cpu":
        module = cpu
        source_attr = "SOURCE_ROOT"
        root_env = module.ARTIFACTS_ENV
        user_root = "_user_artifacts_root"
        root = module._artifacts_root
        identity_fn = "_identity"
        find = module.find_native_cpu_binary
        build = module.build_native_cpu
        compile_fn = "_compile"
        error = module.NativeCpuBuildError
    else:
        module = scheduler
        source_attr = "_SOURCE_ROOT"
        root_env = module.CACHE_ENV
        user_root = "_user_cache_root"
        root = module._cache_root
        identity_fn = "_build_identity"
        find = module.find_native_scheduler_binary
        build = module.build_native_scheduler
        compile_fn = "_compile_extension"
        error = module.NativeSchedulerBuildError

    identity = {"filename": f"_{kind}.compatible.so", "platform": "linux-x86_64", "python_abi": "cpython-312"}
    monkeypatch.setattr(module, source_attr, source)
    monkeypatch.setattr(module, user_root, lambda: legacy)
    monkeypatch.setattr(module, identity_fn, lambda *_: identity.copy())
    monkeypatch.delenv(root_env, raising=False)
    monkeypatch.delenv(module.BINARY_ENV, raising=False)

    def unexpected_build(*_):
        pytest.fail("a cache lookup or cache hit must not start a compiler")

    monkeypatch.setattr(module, compile_fn, unexpected_build)

    def artifact(root_dir, receipt_identity=None):
        receipt_identity = identity if receipt_identity is None else receipt_identity
        destination = module._destination(root_dir, receipt_identity)
        parent = destination if kind == "cpu" else destination / "XTA"
        parent.mkdir(parents=True, exist_ok=True)
        binary = parent / receipt_identity["filename"]
        data = f"{kind} fixture artifact\n".encode("ascii")
        binary.write_bytes(data)
        receipt = {**receipt_identity, "binary_sha256": hashlib.sha256(data).hexdigest()}
        (destination / module._RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
        return binary

    def find_path():
        result = find()
        return result.path if isinstance(result, cpu.CpuArtifact) else result

    return SimpleNamespace(module=module, kind=kind, source=source, source_attr=source_attr, legacy=legacy,
                           identity=identity, root_env=root_env, root=root, find=find_path,
                           build=build, error=error, artifact=artifact)


def test_default_cache_relocates_with_checkout_and_ignores_foreign_platform(cache, tmp_path, monkeypatch):
    root = cache.root()
    assert root == cache.source / "build" / "native" / f"native-{cache.kind}"
    cache.artifact(root, dict(cache.identity, filename=f"_{cache.kind}.foreign.pyd", platform="win-amd64"))
    assert cache.find() is None
    local = cache.artifact(root)
    assert cache.find() == cache.build() == local

    copied = tmp_path / "copied-source"
    shutil.copytree(cache.source, copied)
    monkeypatch.setattr(cache.module, cache.source_attr, copied)
    assert cache.find() == cache.build() == copied / local.relative_to(cache.source)


def test_explicit_overrides_and_default_legacy_fallback(cache, tmp_path, monkeypatch):
    legacy = cache.artifact(cache.legacy)
    assert cache.find() == legacy
    bundled = cache.artifact(cache.root())
    assert cache.find() == bundled

    override = tmp_path / "override"
    monkeypatch.setenv(cache.root_env, str(override))
    assert cache.find() is None
    configured = cache.artifact(override)
    assert cache.find() == cache.build() == configured

    monkeypatch.setenv(cache.module.BINARY_ENV, str(bundled))
    assert cache.find() == bundled


@pytest.mark.parametrize("mismatch", ["digest", "python_abi"])
def test_invalid_matching_bundle_is_not_silently_replaced_by_legacy_cache(cache, mismatch):
    local = cache.artifact(cache.root())
    cache.artifact(cache.legacy)
    if mismatch == "digest":
        local.write_bytes(b"tampered")
    else:
        directory = local.parent if cache.kind == "cpu" else local.parent.parent
        receipt_path = directory / cache.module._RECEIPT
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt_path.write_text(json.dumps(dict(receipt, python_abi="cpython-313")), encoding="utf-8")
    with pytest.raises(cache.error, match="source, ABI or .*digest"):
        cache.find()
    with pytest.raises(cache.error, match="source, ABI or .*digest"):
        cache.build()


def test_configured_source_paths_must_be_under_bundled_cache(cache, monkeypatch):
    unsafe = cache.source / "native"
    binary = cache.artifact(unsafe)
    monkeypatch.setenv(cache.root_env, str(unsafe))
    with pytest.raises(cache.error, match="build/native"):
        cache.find()
    monkeypatch.setenv(cache.module.BINARY_ENV, str(binary))
    with pytest.raises(cache.error, match="build/native"):
        cache.find()


def test_bundle_links_cannot_escape_into_source(cache):
    wanted = cache.root()
    other_source_directory = cache.source / "native"
    cache.artifact(other_source_directory)
    wanted.parent.mkdir(parents=True)
    try:
        wanted.symlink_to(other_source_directory, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"directory symlinks unavailable: {error}")
    with pytest.raises(cache.error, match="build/native"):
        cache.find()
    with pytest.raises(cache.error, match="build/native"):
        cache.build()
