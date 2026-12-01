"""Bounded discovery overlap before any TTA processing begins."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from .env_flags import env_flag
from .unification.tta_manifest import (
    _file_identity,
    _sweep_startup_cache_path,
    _write_sweep_startup_cache,
)


def _probe_source(
    input_path: Path,
    source_identity: Mapping[str, Any],
    probe: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    cache_path = _sweep_startup_cache_path("source", Path(source_identity["path"]))
    if cache_path is None:
        return probe(input_path)
    cached = None
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    if cached is not None and cached.get("source") != dict(source_identity):
        raise RuntimeError(f"TTA source artifact changed within confidence sweep: {input_path}")
    # This setting selects tail-timestamp discovery ("0") versus a complete packet scan ("1").
    mode = "1" if env_flag("YOLO_TTA_FRAME_COUNT_FULL_SCAN", False) else "0"
    probes = {} if cached is None else cached["probes"]
    if mode in probes:
        return dict(probes[mode])
    info = probe(input_path)
    if _file_identity(input_path) != dict(source_identity):
        raise RuntimeError(f"TTA source artifact changed during startup discovery: {input_path}")
    probes[mode] = info
    _write_sweep_startup_cache(cache_path, {"source": dict(source_identity), "probes": probes})
    return info


@dataclass(frozen=True)
class StartupDiscovery:
    input_path: Path
    source_before: dict[str, Any]
    source_info: dict[str, Any]
    identity_future: Future[dict[str, Any]]

    def finish(self) -> dict[str, Any]:
        """Join model discovery before using artifact identities or model weights."""
        identities = self.identity_future.result()
        source_after = _file_identity(self.input_path)
        if self.source_before != source_after or dict(identities['source']) != self.source_before:
            raise RuntimeError(
                'TTA source artifact changed during startup discovery; refusing mixed '
                f'probe/provenance results: path={self.input_path}'
            )
        return identities


def start_tta_startup_discovery(
    *,
    input_path: Path,
    capture_identities: Callable[[], dict[str, Any]],
    probe: Callable[[Path], dict[str, Any]],
    invalidate_manifest: Callable[[], None],
    executor: ThreadPoolExecutor,
) -> StartupDiscovery:
    """Return after source discovery while the caller-owned executor reads model digests."""
    invalidate_manifest()
    source_before = _file_identity(input_path)
    identity_future = executor.submit(capture_identities)
    source_info = _probe_source(input_path, source_before, probe)
    if _file_identity(input_path) != source_before:
        raise RuntimeError(
            'TTA source artifact changed during startup discovery; refusing mixed '
            f'probe/provenance results: path={input_path}'
        )
    return StartupDiscovery(input_path, source_before, source_info, identity_future)


def capture_and_probe_tta_startup(
    *,
    input_path: Path,
    capture_identities: Callable[[], dict[str, Any]],
    probe: Callable[[Path], dict[str, Any]],
    invalidate_manifest: Callable[[], None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Discover source metadata and identities for callers without speculative decode."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='tta-startup-identity') as executor:
        discovery = start_tta_startup_discovery(
            input_path=input_path, capture_identities=capture_identities, probe=probe,
            invalidate_manifest=invalidate_manifest, executor=executor,
        )
        return discovery.finish(), discovery.source_info
