"""Persistent PTA render-worker process state, tasks, and pool ownership.

Normal CPU process workers use spawn plus named shared-memory payloads.  The
external GPU augmentation path prefers fork for its CUDA owners where the host
supports it and otherwise spawns them with the policy reloaded by content hash.
This module is the canonical multiprocessing owner and never imports
:mod:`XTA.pta`.
"""

from __future__ import annotations

import atexit
import importlib
import multiprocessing
import os
import pickle
import queue
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover
    raise RuntimeError("OpenCV is required: pip install opencv-python") from exc

try:
    from tqdm import tqdm  # type: ignore
except Exception as exc:  # pragma: no cover
    raise RuntimeError("tqdm is required: pip install tqdm") from exc

from . import geometry as shared_geometry
from .env_flags import env_flag
from .runtime import runtime_telemetry, runtime_telemetry_phase, runtime_trace_event, shutdown_runtime_observability
from .pta_augmentation import (
    LoadedAugmentation,
    LoadedGpuAugmentation,
    OfflineAugmentation,
    inspect_augmentation_definition,
    load_augmentation_definition,
    load_gpu_augmentation_definition,
)
from .pta_dataset import OutputCandidate
from .pta_phase_transport import RenderCompletion, RenderResultQueue, RenderWindow, index_render_tasks
from .pta_worker_retirement import WorkerMappingFence
from .pta_binary import candidate_binary_output_path, publish_binary_mask_payloads
from .pta_publication import (
    NvjpegCudaFenceError,
    _encode_nvjpeg_batch,
    _publish_nvjpeg_batch_atomically,
    _write_nvjpeg_batch_atomically,
    candidate_output_paths,
    candidate_semantic_output_path,
    ensure_output_parent_once,
    mask_to_yolo_lines,
    mask_has_yolo_polygon,
    MASK_POLYGON_FAST_FOREGROUND_MIN_PIXELS,
    parse_output_image_format,
    publish_semantic_mask_payloads,
    resolve_deferred_foregrounds,
    write_image,
    write_selected_candidate_version,
    write_semantic_index_mask,
    write_semantic_mask,
    write_yolo_lines,
    yolo_label_window,
)
from .pta_rendering import (
    RenderFrameSource,
    RenderPlan,
    encoded_channel_source_positions,
    extract_padded_tile,
    render_channel_formatted_images,
    render_plan_frame_mask_source,
    render_plan_frame_source,
    render_shared_tile_images,
    resize_centered,
    _require_pta_canonical_plan,
)
from .pta_scheduler import (
    gpu_memory_candidate_limit as _gpu_memory_candidate_limit,
    is_cuda_out_of_memory as _is_cuda_out_of_memory,
    iter_compatible_work_batches as _gpu_multi_source_work_batches,
    should_flush_ready_gpu_work as _should_flush_ready_gpu_work,
    split_work_batch as _split_gpu_work_batch,
)


class _StemmedSource(Protocol):
    stem: str


class PreparedRenderVolume(Protocol):
    """Structural parent-side input consumed by :meth:`install_phase`."""

    src: _StemmedSource
    label_enabled: bool
    plans: Sequence[RenderPlan]
    volume_for_render: np.ndarray
    mask_for_render: np.ndarray
    semantic_coverage_for_render: Optional[np.ndarray]
    volume_render_block: Optional["SharedBlock"]
    mask_render_block: Optional["SharedBlock"]
    semantic_coverage_render_block: Optional["SharedBlock"]


_WARNING_EXAMPLE_LIMIT = 12


def _retain_deterministic_warning_examples(
    existing: List[str], candidates: Iterable[str],
) -> None:
    """Keep the lexicographically first examples, independent of arrival order."""

    existing.extend(str(candidate) for candidate in candidates)
    existing.sort()
    del existing[_WARNING_EXAMPLE_LIMIT:]

@dataclass
class WarningLog:
    counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    examples: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, key: str, msg: str = "") -> None:
        with self.lock:
            self.counts[str(key)] += 1
            if msg:
                _retain_deterministic_warning_examples(
                    self.examples[str(key)], (str(msg),),
                )

    def merge_from(self, other: "WarningLog", *, include_keys: Optional[set[str]] = None, exclude_keys: Optional[set[str]] = None) -> None:
        include = include_keys
        exclude = exclude_keys or set()
        with self.lock:
            for key, count in other.counts.items():
                if include is not None and key not in include:
                    continue
                if key in exclude:
                    continue
                self.counts[str(key)] += int(count)
                _retain_deterministic_warning_examples(
                    self.examples[str(key)], other.examples.get(key, ()),
                )

    def summary_lines(self) -> List[str]:
        with self.lock:
            counts = {str(key): int(count) for key, count in self.counts.items()}
            examples = {
                str(key): tuple(sorted(str(example) for example in values))
                for key, values in self.examples.items()
            }
        lines: List[str] = ["Warnings:"]
        if not counts:
            lines.append("  none")
            return lines
        for key in sorted(counts):
            lines.append(f"  {key}: {counts[key]}")
            for ex in examples.get(key, ())[:_WARNING_EXAMPLE_LIMIT]:
                lines.append(f"    example: {ex}")
        return lines

def bind_current_thread_to_cpus(cpus: Sequence[int]) -> bool:
    if not cpus or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, {int(x) for x in cpus})
        return True
    except Exception:
        return False

try:
    from multiprocessing import shared_memory as _shared_memory  # type: ignore
except Exception:  # pragma: no cover
    _shared_memory = None  # type: ignore[assignment]


class SharedBlock:
    """One named POSIX shared-memory block owned by the parent process.

    Volumes, masks, and per-phase metadata travel to the persistent
    render pool through these blocks instead of per-volume COW forks.  The
    parent creates and unlinks; workers attach untracked (see
    _attach_shm_untracked) so the resource tracker does not reap or warn
    about blocks it does not own.
    """

    def __init__(self, nbytes: int):
        if _shared_memory is None:
            raise RuntimeError("multiprocessing.shared_memory is unavailable on this platform")
        self.nbytes = max(1, int(nbytes))
        self.shm = _shared_memory.SharedMemory(create=True, size=self.nbytes)
        self.released = False

    @property
    def name(self) -> str:
        return str(self.shm.name)

    def ndarray(self, shape: Tuple[int, ...], dtype: object = np.uint8) -> np.ndarray:
        return np.ndarray(tuple(int(x) for x in shape), dtype=np.dtype(dtype), buffer=self.shm.buf)

    def release(self) -> None:
        """Close the parent mapping (best effort) and unlink the name.

        A still-exported buffer (live ndarray view) makes close() raise
        BufferError; unlink alone is then sufficient - the memory is freed
        once every mapping in every process is gone.
        """
        if self.released:
            return
        self.released = True
        try:
            self.shm.close()
        except BufferError:
            pass
        except Exception:
            pass
        try:
            self.shm.unlink()
        except Exception:
            pass


def _attach_shm_untracked(name: str):
    """Attach an existing shared-memory block without resource_tracker ownership."""
    try:
        return _shared_memory.SharedMemory(name=str(name), track=False)  # type: ignore[call-arg]
    except TypeError:
        shm = _shared_memory.SharedMemory(name=str(name))
        # Windows mappings have kernel handle lifetime. Pool children on
        # older POSIX Python share the parent's tracker; unregistering here
        # would remove the parent's own registration for this shared name.
        if os.name == "nt" or _WORKER_MAPPING_FENCE is not None:
            return shm
        # An independently launched interpreter has a separate tracker.
        try:
            from multiprocessing import resource_tracker
            resource_tracker.unregister(getattr(shm, "_name", "/" + str(name).lstrip("/")), "shared_memory")
        except Exception:
            pass
        return shm


ArrayAllocator = Callable[[Tuple[int, ...]], Tuple[np.ndarray, Optional[SharedBlock]]]


def make_volume_allocator(use_shared: bool) -> ArrayAllocator:
    """Return an allocator for zero-initialized uint8 volume-sized arrays.

    The process backend allocates through SharedBlock so loaders write volumes
    directly into pool-visible memory; the thread backend and direct callers
    get ordinary arrays.  Shared pages arrive zero-filled, so both branches
    satisfy callers that rely on zeros (e.g. label rasterization).
    """

    def _alloc(shape: Tuple[int, ...]) -> Tuple[np.ndarray, Optional[SharedBlock]]:
        dims = tuple(int(x) for x in shape)
        if not use_shared:
            return np.zeros(dims, dtype=np.uint8), None
        block = SharedBlock(int(np.prod(dims, dtype=np.int64)))
        return block.ndarray(dims, np.uint8), block

    return _alloc


def ensure_shared_uint8(arr: np.ndarray, block: Optional[SharedBlock], allocator: Optional[ArrayAllocator]) -> Tuple[np.ndarray, Optional[SharedBlock]]:
    """Return a contiguous uint8 array backed by a SharedBlock when required.

    Pass-through when the array is already block-backed or no shared allocator
    is in play; otherwise copy once into a fresh block (cubic-resize and NRRD
    paths produce ordinary arrays).
    """
    if block is not None or allocator is None:
        return np.ascontiguousarray(arr, dtype=np.uint8), block
    out, new_block = allocator(tuple(int(x) for x in arr.shape))
    if new_block is None:
        return np.ascontiguousarray(arr, dtype=np.uint8), None
    np.copyto(out, np.asarray(arr, dtype=np.uint8))
    return out, new_block

_WORKER_STATIC: Dict[str, object] = {}

# CUDA state is deliberately child-local.  The GPU-policy pool starts (fork where
# available, otherwise spawn) before source decode or any CUDA context exists;
# each owner then builds its runtime in the initializer while the parent prepares.
_WORKER_GPU_DEVICE_ID: Optional[int] = None
_WORKER_GPU_RUNTIME: Optional[Dict[str, object]] = None
_WORKER_GPU_RUNTIME_ERROR: Optional[Exception] = None
_WORKER_GPU_CODEC_WARNING_EMITTED = False
_WORKER_GPU_BATCH_CAP_WARNING_EMITTED = False
# Formatted traceback from failed worker setup or teardown; every task raises it.
_WORKER_INITIALIZER_ERROR: Optional[str] = None
_WORKER_OBSERVABILITY_FINALIZER = None


def _owner_option_enabled(name: str) -> bool:
    """Default-on GPU-owner start-up overlap; 0 restores first-task behavior."""
    return env_flag(name, True)


_THREAD_AFFINITY_LOCK = threading.Lock()
_THREAD_AFFINITY_NEXT = 0


def _render_worker_initializer(
    worker_cpu_order: Sequence[int] = (),
    gpu_device_ids: Sequence[int] = (),
    gpu_cpu_sets: Sequence[Sequence[int]] = (),
    worker_static_payload: Optional[Mapping[str, object]] = None,
    mapping_fence: Optional[WorkerMappingFence] = None,
) -> None:
    global _WORKER_MAPPING_FENCE, _WORKER_MAPPING_RANK
    global _WORKER_GPU_DEVICE_ID, _WORKER_GPU_RUNTIME, _WORKER_GPU_RUNTIME_ERROR
    global _WORKER_GPU_CODEC_WARNING_EMITTED, _WORKER_GPU_BATCH_CAP_WARNING_EMITTED
    global _WORKER_INITIALIZER_ERROR, _WORKER_OBSERVABILITY_FINALIZER
    # Pool exit skips atexit; sample after the GPU publication finalizer (15).
    from multiprocessing.util import Finalize
    if _WORKER_OBSERVABILITY_FINALIZER is None or not _WORKER_OBSERVABILITY_FINALIZER.still_active():
        _WORKER_OBSERVABILITY_FINALIZER = Finalize(None, shutdown_runtime_observability, exitpriority=10)
    _WORKER_INITIALIZER_ERROR = None
    if worker_static_payload is not None:
        try:
            _initialize_spawned_worker_static_context(worker_static_payload)
        except Exception:
            # Pool respawns a worker whose initializer raises, without end, while
            # the parent waits for results.  The worker stays up and every task
            # raises this error, so the run fails through the result path.
            _WORKER_INITIALIZER_ERROR = traceback.format_exc()
            return
    previous_runtime = _WORKER_GPU_RUNTIME
    if previous_runtime is not None:
        try:
            render_pool_finalizer = previous_runtime.get("render_pool_finalizer")
            if render_pool_finalizer is not None:
                render_pool_finalizer()
            _join_intensity_prestage(previous_runtime)
            publication = previous_runtime.get("publication_resources")
            if publication is not None:
                publication.close()
                publication.finalizer.cancel()
            if previous_runtime.get("categorical_volume_owner") is not None:
                from .pta_cuda_masks import retire_gpu_categorical_volume

                retire_gpu_categorical_volume(previous_runtime)
            from .spherical_host_cache import close_spherical_host_cache

            close_spherical_host_cache(previous_runtime.get("azimuthal_renderer"))
            for key in ("intensity_prestage_finalizer", "categorical_volume_finalizer",
                        "spherical_host_cache_finalizer"):
                finalizer = previous_runtime.get(key)
                if finalizer is not None:
                    finalizer.cancel()
        except Exception:
            _WORKER_INITIALIZER_ERROR = traceback.format_exc()
            return
    _WORKER_GPU_DEVICE_ID = None
    _WORKER_GPU_RUNTIME = None
    _WORKER_GPU_RUNTIME_ERROR = None
    _WORKER_GPU_CODEC_WARNING_EMITTED = False
    _WORKER_GPU_BATCH_CAP_WARNING_EMITTED = False
    # A module can be imported and used by more than one pool over the life of
    # a spawned interpreter in tests/embedders.  Never let an earlier pool's
    # shared-memory attachments leak into a later worker contract.
    _WORKER_PAYLOAD_CACHE.clear()
    _WORKER_VOLUME_IDENTITY_BY_POINTER.clear()
    _WORKER_NATIVE_INTENSITY_BY_POINTER.clear()
    for state in _WORKER_GEN_CACHE.values():
        for shm in state.get("shms", ()):  # type: ignore[union-attr]
            try:
                shm.close()
            except Exception:
                pass
    _WORKER_GEN_CACHE.clear()
    _WORKER_MAPPING_FENCE = mapping_fence
    if mapping_fence is not None:
        try:
            _WORKER_MAPPING_RANK = mapping_fence.register(os.getpid())
            mapping_fence.listen(_WORKER_MAPPING_RANK, _WORKER_TASK_LOCK, _retire_worker_generations)
        except Exception:
            _WORKER_INITIALIZER_ERROR = traceback.format_exc()
            return
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    identity = getattr(multiprocessing.current_process(), "_identity", ())
    worker_index = max(0, int(identity[0]) - 1) if identity else 0
    if gpu_device_ids:
        rank = int(worker_index) % len(gpu_device_ids)
        _WORKER_GPU_DEVICE_ID = int(gpu_device_ids[rank])
        _WORKER_GPU_RUNTIME = None
        local_cpus = tuple(int(x) for x in gpu_cpu_sets[rank]) if rank < len(gpu_cpu_sets) else tuple()
        if local_cpus:
            bind_current_thread_to_cpus(local_cpus)
            _WORKER_STATIC['gpu_render_threads'] = max(
                1, min(int(_WORKER_STATIC.get('gpu_render_threads', 1)), len(local_cpus)))
        elif worker_cpu_order:
            bind_current_thread_to_cpus((int(worker_cpu_order[rank % len(worker_cpu_order)]),))
        if _owner_option_enabled("YOLO_TTA_PTA_GPU_OWNER_PREWARM"):
            # The pool does not wait for initializers, so this overlaps the
            # parent's load and preparation; the parent stays CUDA-cold.  Pool
            # respawns a worker whose initializer raises, so the first task
            # handles a failure instead.
            try:
                with runtime_telemetry().span('pta.worker.gpu_runtime_prewarm'):
                    _gpu_runtime_for_worker()
            except Exception as exc:
                _WORKER_GPU_RUNTIME_ERROR = exc
                runtime_telemetry().fallback('pta.worker.gpu_runtime_prewarm', exc)
                print(f"Warning: PTA GPU owner warm-up failed on cuda:{_WORKER_GPU_DEVICE_ID} "
                      f"({type(exc).__name__}: {exc}); the first task handles it.", flush=True)
    elif worker_cpu_order:
        bind_current_thread_to_cpus((int(worker_cpu_order[worker_index % len(worker_cpu_order)]),))


def _render_thread_initializer(worker_cpu_order: Sequence[int] = ()) -> None:
    global _THREAD_AFFINITY_NEXT
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    if not worker_cpu_order:
        return
    with _THREAD_AFFINITY_LOCK:
        worker_index = int(_THREAD_AFFINITY_NEXT)
        _THREAD_AFFINITY_NEXT += 1
    bind_current_thread_to_cpus((int(worker_cpu_order[worker_index % len(worker_cpu_order)]),))


def set_worker_static_context(
    *,
    out_dir: Path,
    split_active: bool,
    image_format: str,
    png_compression: int,
    jpeg_quality: int,
    jpeg_encode_backend: str,
    gpu_batch_size: int,
    gpu_render_threads: int,
    gpu_device_ids: Sequence[int],
    augmentation: Optional[OfflineAugmentation],
    save_images: bool = True,
    save_labels: bool = True,
    save_binary: bool = False,
    save_semantic: bool = False,
    tiff_encode_backend: str = "auto",
) -> None:
    """Install run-constant worker state.  Must run before the pool is created."""
    _WORKER_STATIC.clear()
    _WORKER_STATIC.update({
        "out_dir": out_dir,
        "split_active": bool(split_active),
        "image_format": str(image_format),
        "png_compression": int(png_compression),
        "jpeg_quality": int(jpeg_quality),
        "jpeg_encode_backend": str(jpeg_encode_backend),
        "tiff_encode_backend": str(tiff_encode_backend),
        "gpu_batch_size": int(gpu_batch_size),
        "gpu_render_threads": max(1, int(gpu_render_threads)),
        "gpu_device_ids": tuple(int(x) for x in gpu_device_ids),
        "augmentation": augmentation,
        "save_images": bool(save_images),
        "save_labels": bool(save_labels),
        "save_binary": bool(save_binary),
        "save_semantic": bool(save_semantic),
    })


def _spawn_worker_static_payload() -> Dict[str, object]:
    """Return a picklable worker contract for the spawn process path.

    Loaded Albumentations pipelines and GPU policy factories contain thread
    locals, closures, and imported module objects, so they must never be
    pickled.  A spawned child instead receives the already-validated
    definition identity (CPU or GPU) and reloads it from the authoritative
    file.  The content digest is checked before import so a policy changed
    between parent preflight and pool startup is rejected.  GPU owners also
    receive the selected CUDA device ids.
    """

    if not _WORKER_STATIC:
        raise RuntimeError("PTA render worker static context has not been initialized")
    augmentation = _WORKER_STATIC.get("augmentation")
    augmentation_definition: Optional[Dict[str, str]] = None
    gpu_ids: Tuple[int, ...] = ()
    if isinstance(augmentation, (LoadedAugmentation, LoadedGpuAugmentation)):
        augmentation_definition = {
            "kind": "gpu" if isinstance(augmentation, LoadedGpuAugmentation) else "cpu",
            "path": str(augmentation.path),
            "content_sha256": str(augmentation.content_sha256),
            "export_name": str(augmentation.export_name),
        }
        if isinstance(augmentation, LoadedGpuAugmentation):
            gpu_ids = tuple(int(x) for x in _WORKER_STATIC.get("gpu_device_ids", ()))  # type: ignore[union-attr]
    elif augmentation is not None:
        raise TypeError(
            "PTA process workers support no augmentation, a LoadedAugmentation, or a "
            f"LoadedGpuAugmentation; got {type(augmentation).__name__}"
        )
    return {
        "schema": "pta.v18.spawn-worker-static/1",
        "out_dir": str(Path(_WORKER_STATIC["out_dir"])),
        "split_active": bool(_WORKER_STATIC["split_active"]),
        "image_format": str(_WORKER_STATIC["image_format"]),
        "png_compression": int(_WORKER_STATIC["png_compression"]),
        "jpeg_quality": int(_WORKER_STATIC["jpeg_quality"]),
        "jpeg_encode_backend": str(_WORKER_STATIC["jpeg_encode_backend"]),
        "tiff_encode_backend": str(_WORKER_STATIC.get("tiff_encode_backend", "auto")),
        "gpu_batch_size": int(_WORKER_STATIC["gpu_batch_size"]),
        "gpu_render_threads": int(_WORKER_STATIC.get("gpu_render_threads", 1)),
        "gpu_device_ids": gpu_ids,
        "augmentation_definition": augmentation_definition,
        "save_images": bool(_WORKER_STATIC.get("save_images", True)),
        "save_labels": bool(_WORKER_STATIC.get("save_labels", True)),
        "save_binary": bool(_WORKER_STATIC.get("save_binary", False)),
        "save_semantic": bool(_WORKER_STATIC.get("save_semantic", False)),
    }


def _initialize_spawned_worker_static_context(payload: Mapping[str, object]) -> None:
    """Install and validate one explicit static contract in a spawned child."""

    if str(payload.get("schema", "")) != "pta.v18.spawn-worker-static/1":
        raise RuntimeError(
            "Unsupported PTA spawn worker static schema: "
            f"{payload.get('schema')!r}"
        )
    augmentation: Optional[OfflineAugmentation] = None
    gpu_device_ids = tuple(int(x) for x in payload.get("gpu_device_ids", ()))  # type: ignore[union-attr]
    definition_payload = payload.get("augmentation_definition")
    if definition_payload is not None:
        if not isinstance(definition_payload, Mapping):
            raise TypeError("PTA spawn augmentation definition must be a mapping")
        kind = str(definition_payload.get("kind", ""))
        if kind not in {"cpu", "gpu"}:
            raise RuntimeError(f"Unsupported PTA spawn augmentation definition kind: {kind!r}")
        label = kind.upper()
        path = Path(str(definition_payload["path"])).expanduser().resolve()
        expected_sha256 = str(definition_payload["content_sha256"])
        expected_export = str(definition_payload["export_name"])
        inspected = inspect_augmentation_definition(str(path))
        if inspected.content_sha256 != expected_sha256 or inspected.export_name != expected_export:
            raise RuntimeError(
                f"PTA {label} augmentation policy changed after parent preflight; refusing to "
                f"import it in a spawned worker: {path}"
            )
        if kind == "gpu":
            augmentation = load_gpu_augmentation_definition(str(path))
        else:
            augmentation = load_augmentation_definition(str(path))
        if (
            augmentation.content_sha256 != expected_sha256
            or augmentation.export_name != expected_export
        ):
            raise RuntimeError(
                f"PTA {label} augmentation identity changed while loading it in a spawned worker: "
                f"{path}"
            )
        if kind == "gpu":
            if not isinstance(augmentation, LoadedGpuAugmentation):
                raise TypeError(f"PTA spawn GPU definition did not load a GPU policy: {path}")
            if not gpu_device_ids:
                raise RuntimeError("PTA spawn GPU augmentation contract has no CUDA device ids")

    _WORKER_STATIC.clear()
    _WORKER_STATIC.update({
        "out_dir": Path(str(payload["out_dir"])),
        "split_active": bool(payload["split_active"]),
        "image_format": str(payload["image_format"]),
        "png_compression": int(payload["png_compression"]),
        "jpeg_quality": int(payload["jpeg_quality"]),
        "jpeg_encode_backend": str(payload["jpeg_encode_backend"]),
        "tiff_encode_backend": str(payload.get("tiff_encode_backend", "auto")),
        "gpu_batch_size": int(payload["gpu_batch_size"]),
        "gpu_render_threads": max(1, int(payload.get("gpu_render_threads", 1))),
        "gpu_device_ids": gpu_device_ids,
        "augmentation": augmentation,
        "save_images": bool(payload.get("save_images", True)),
        "save_labels": bool(payload.get("save_labels", True)),
        "save_binary": bool(payload.get("save_binary", False)),
        "save_semantic": bool(payload.get("save_semantic", False)),
    })


@dataclass(frozen=True)
class FrameRenderTask:
    """Every retained item/version derived from one rendered source frame."""
    plan_idx: int
    frame_idx: int
    items: Tuple[Tuple[str, Tuple[OutputCandidate, ...]], ...]  # (item_key, candidates)


@dataclass(frozen=True)
class GpuFrameBatchTask:
    """Several frame renders coalesced into one device-feeding work unit."""

    frames: Tuple[FrameRenderTask, ...]


@dataclass
class DeferredForegroundCounts:
    original_foreground: int = 0
    original_background: int = 0
    augmented_foreground: int = 0
    augmented_background: int = 0
    transverse_frames: set[int] = field(default_factory=set)

    def merge(self, other: "DeferredForegroundCounts") -> None:
        for name in ("original_foreground", "original_background", "augmented_foreground", "augmented_background"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.transverse_frames.update(other.transverse_frames)


def _deferred_task_candidates(task):
    frames = task.frames if isinstance(task, GpuFrameBatchTask) else (task,)
    return [candidate for frame in frames for _key, candidates in frame.items
            for candidate in candidates if getattr(candidate, "foreground_deferred", "")]


def _deferred_foreground_counts(candidates) -> DeferredForegroundCounts:
    result = DeferredForegroundCounts()
    for candidate in candidates:
        if candidate.foreground_deferred:
            raise RuntimeError("Deferred source classification was not resolved before publication")
        kind = "original" if int(candidate.augmentation_index) == 0 else "augmented"
        name = kind + ("_foreground" if candidate.foreground else "_background")
        setattr(result, name, getattr(result, name) + 1)
        if kind == "original" and candidate.foreground and candidate.is_transverse and not candidate.is_tile:
            result.transverse_frames.add(int(candidate.frame_idx))
    return result


def _frame_render_candidate_count(task: FrameRenderTask) -> int:
    return sum(len(candidates) for _item_key, candidates in task.items)


def batch_gpu_frame_tasks(
    tasks: Sequence[FrameRenderTask],
    *,
    candidate_limit: int,
) -> List[GpuFrameBatchTask]:
    """Pack frame tasks without exceeding the requested device batch target.

    A frame remains atomic so its shared render is never repeated. Oversized
    frames form a one-frame batch and are microbatched by the execution path.
    """

    limit = max(1, int(candidate_limit))
    batches: List[GpuFrameBatchTask] = []
    pending: List[FrameRenderTask] = []
    pending_count = 0
    for task in tasks:
        task_count = _frame_render_candidate_count(task)
        if pending and pending_count + task_count > limit:
            batches.append(GpuFrameBatchTask(tuple(pending)))
            pending = []
            pending_count = 0
        pending.append(task)
        pending_count += task_count
        if pending_count >= limit:
            batches.append(GpuFrameBatchTask(tuple(pending)))
            pending = []
            pending_count = 0
    if pending:
        batches.append(GpuFrameBatchTask(tuple(pending)))
    return batches


def build_phase_render_tasks(
    plans: Sequence[RenderPlan], candidates: Sequence[OutputCandidate], *, gpu_batch_size: int = 0,
) -> Sequence[object]:
    """Index the deterministic frame order and materialize only requested envelopes."""
    return index_render_tasks(plans, candidates, gpu_batch_size, FrameRenderTask, GpuFrameBatchTask)


def projection_phase_summary(
    plans: Sequence[RenderPlan],
    candidates: Sequence[OutputCandidate],
) -> Tuple[Tuple[str, int, int], ...]:
    """Return ordered ``(family, count, cumulative_end)`` projection phases."""

    counts_by_tag: Dict[str, int] = defaultdict(int)
    for candidate in candidates:
        counts_by_tag[str(candidate.parent_view_tag)] += 1
    family_counts: Dict[str, int] = {}
    family_order: List[str] = []
    for plan in plans:
        count = int(counts_by_tag.get(str(plan.tag), 0))
        if count <= 0:
            continue
        shared_view = plan.view.shared_view
        if plan.view.family == "cpr":
            family = "cpr"
        elif shared_view is not None and shared_geometry.is_spherical_view(shared_view):
            family = 'spherical'
        elif shared_view is not None and shared_geometry.is_radial_view(shared_view):
            family = 'radial'
        elif shared_view is not None and shared_geometry.is_azimuthal_view(shared_view):
            family = (
                "tilted-azimuthal"
                if shared_geometry.is_tilted_azimuthal_view(shared_view)
                else "upright-azimuthal"
            )
        elif shared_view is not None and shared_geometry.is_tilted_view(shared_view):
            family = "tilted-cartesian"
        else:
            family = "cartesian"
        if family not in family_counts:
            family_counts[family] = 0
            family_order.append(family)
        family_counts[family] += count
    cumulative = 0
    summary: List[Tuple[str, int, int]] = []
    for family in family_order:
        count = int(family_counts[family])
        cumulative += count
        summary.append((family, count, cumulative))
    return tuple(summary)


def _derive_item_arrays(
    source: RenderFrameSource, plan: RenderPlan, item_key: str, *, need_image: bool = True,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    if item_key == "full":
        if source.mask_full is None or (need_image and source.img_full is None):
            raise RuntimeError(f"Full output requested without a rendered full frame for {plan.tag}")
        return source.img_full, source.mask_full
    shared_arrays = source.tile_arrays.get(str(item_key))
    if shared_arrays is not None:
        if need_image and shared_arrays[0] is None:
            raise RuntimeError(f"Tile {item_key!r} requested without a rendered image for {plan.tag}")
        return shared_arrays
    if source.mask_canvas is None or (need_image and source.img_canvas is None):
        raise RuntimeError(f"Tile output requested without a rendered canvas for {plan.tag}")
    for tile in plan.tile_layout:
        if tile.tile_tag == item_key:
            tile_img_out = None
            if source.img_canvas is not None:
                tile_img = extract_padded_tile(source.img_canvas, tile.x, tile.y, tile.cfg.tile_size)
                tile_img_out = resize_centered(tile_img, tile.out_w, tile.out_h, cv2.INTER_LINEAR)
            tile_mask = extract_padded_tile(source.mask_canvas, tile.x, tile.y, tile.cfg.tile_size)
            tile_mask_out = resize_centered(tile_mask, tile.out_w, tile.out_h, cv2.INTER_NEAREST_EXACT)
            return tile_img_out, tile_mask_out
    raise RuntimeError(f"Unknown tile item {item_key!r} for plan {plan.tag}")


def _render_semantic_coverage_item(
    coverage: Optional[np.ndarray], plan: RenderPlan, frame_idx: int, item_key: str,
) -> Optional[np.ndarray]:
    if coverage is None:
        return None
    tile = next((item for item in plan.tile_layout if item.tile_tag == item_key), None)
    if tile is not None and tile.shared_job is not None:
        assert plan.view.shared_view is not None
        return np.ascontiguousarray((shared_geometry.render_categorical_tile_for_job(
            coverage, plan.view.shared_view, tile.shared_job, int(frame_idx),
        ) > 0).astype(np.uint8))
    full, canvas = render_plan_frame_mask_source(
        mask=coverage, plan=plan, idx=int(frame_idx), need_canvas=tile is not None,
    )
    if tile is None:
        return full
    if canvas is None:
        raise RuntimeError(f"Semantic coverage tile {plan.tag}/{item_key} has no canvas")
    cropped = extract_padded_tile(canvas, tile.x, tile.y, tile.cfg.tile_size)
    return resize_centered(cropped, tile.out_w, tile.out_h, cv2.INTER_NEAREST_EXACT)


def _require_gpu_semantic_coverage_contract(policy: object, coverage: Optional[np.ndarray]) -> None:
    if coverage is None or getattr(policy, "mask_independent_geometry", False) is True:
        return
    # The apply_batch single-source fallback can only replay, so extra masks need apply_batch_many.
    if (getattr(policy, "supports_extra_masks", False) is True
            and callable(getattr(policy, "apply_batch_many", None))):
        return
    raise RuntimeError(
        "Forced partial semantic masks with GPU augmentation require a policy that "
        "declares mask_independent_geometry = True, or supports_extra_masks = True with "
        "apply_batch_many(..., extra_masks=...). Annotation coverage is either replayed, "
        "which is safe only when spatial transforms do not depend on mask contents, or "
        "warped in the same apply_batch_many call as the foreground mask."
    )


def _derive_gpu_item_source(
    source: RenderFrameSource,
    plan: RenderPlan,
    item_key: str,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Return an output-grid ROI, sharing in-bounds crops that need no resize."""
    if item_key == "full":
        if source.img_full is None or source.mask_full is None:
            raise RuntimeError(f"Full output requested without a rendered full frame for {plan.tag}")
        return source.img_full, source.mask_full, (
            int(source.img_full.shape[0]),
            int(source.img_full.shape[1]),
        )
    shared_arrays = source.tile_arrays.get(str(item_key))
    if shared_arrays is not None:
        image, mask = shared_arrays
        if image is None:
            raise RuntimeError(f"GPU tile input requires a rendered image for {plan.tag}/{item_key}")
        return image, mask, (int(image.shape[0]), int(image.shape[1]))
    if source.img_canvas is None or source.mask_canvas is None:
        raise RuntimeError(f"Tile output requested without a rendered canvas for {plan.tag}")
    for tile in plan.tile_layout:
        if tile.tile_tag == item_key:
            tile_img = extract_padded_tile(source.img_canvas, tile.x, tile.y, tile.cfg.tile_size)
            tile_mask = extract_padded_tile(source.mask_canvas, tile.x, tile.y, tile.cfg.tile_size)
            output_size = (int(tile.out_h), int(tile.out_w))
            if tile_mask.shape != output_size:
                tile_img = resize_centered(tile_img, tile.out_w, tile.out_h, cv2.INTER_LINEAR)
                tile_mask = resize_centered(tile_mask, tile.out_w, tile.out_h, cv2.INTER_NEAREST_EXACT)
            return tile_img, tile_mask, output_size
    raise RuntimeError(f"Unknown tile item {item_key!r} for plan {plan.tag}")


def _gpu_runtime_for_worker() -> Dict[str, object]:
    """Initialize one policy and optional nvJPEG encoder per persistent rank."""
    global _WORKER_GPU_RUNTIME, _WORKER_GPU_RUNTIME_ERROR
    if _WORKER_GPU_RUNTIME_ERROR is not None:
        # The first task sees a failed warm-up as it would a lazy build: an
        # error after the runtime was published is raised once; otherwise this
        # task builds it again and raises any failure itself.
        error, _WORKER_GPU_RUNTIME_ERROR = _WORKER_GPU_RUNTIME_ERROR, None
        if _WORKER_GPU_RUNTIME is not None:
            raise error
    if _WORKER_GPU_RUNTIME is not None:
        return _WORKER_GPU_RUNTIME
    augmentation = _WORKER_STATIC.get("augmentation")
    if not isinstance(augmentation, LoadedGpuAugmentation):
        raise RuntimeError("Internal error: GPU runtime requested without a GPU augmentation definition")
    if _WORKER_GPU_DEVICE_ID is None:
        raise RuntimeError("Internal error: GPU render worker has no assigned CUDA device")
    try:
        torch = importlib.import_module("torch")
    except Exception as exc:
        raise RuntimeError(
            "GPU offline augmentation requires a CUDA-enabled PyTorch installation"
        ) from exc
    if not bool(torch.cuda.is_available()):
        raise RuntimeError("PyTorch reports CUDA unavailable inside the GPU render rank")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    device_id = int(_WORKER_GPU_DEVICE_ID)
    torch.cuda.set_device(device_id)
    device = f"cuda:{device_id}"
    policy = augmentation.build_for_device(
        device=device,
        batch_size=int(_WORKER_STATIC["gpu_batch_size"]),
    )

    azimuthal_renderer = None
    azimuthal_renderer_error = ""
    try:
        cuda_backend = importlib.import_module(".cuda_backend", package=__package__)
        azimuthal_renderer = cuda_backend._GpuWorkerRenderEngine(device)
    except Exception as exc:
        azimuthal_renderer_error = f"{type(exc).__name__}: {exc}"

    encoder = None
    nvimgcodec = None
    codec_error = ""
    nvtiff_encoder = None
    nvtiff_error = ""
    image_format = parse_output_image_format(str(_WORKER_STATIC["image_format"]))
    codec_request = str(_WORKER_STATIC["jpeg_encode_backend"])
    if image_format == "jpg" and codec_request in {"auto", "nvjpeg"}:
        try:
            nvimgcodec = importlib.import_module("nvidia.nvimgcodec")
            # nvJPEG's CUDA encoder still performs part of its work on the
            # CPU.  Restricting it to GPU_ONLY makes the framework reject
            # otherwise valid CUDA-resident samples as unprocessable.
            nvjpeg_backend = nvimgcodec.Backend(nvimgcodec.BackendKind.HYBRID_CPU_GPU)
            encoder_lanes = max(
                1,
                min(4, int(_WORKER_STATIC.get("gpu_render_threads", 1))),
            )
            encoder = nvimgcodec.Encoder(
                device_id=device_id,
                max_num_cpu_threads=encoder_lanes,
                backends=[nvjpeg_backend],
                # Global nvImageCodec options require a leading colon. Several
                # bounded lanes allow a JPEG batch to use the otherwise-idle
                # CPU/GPU encode capacity without creating another CUDA owner.
                options=f":num_cuda_streams={encoder_lanes}",
            )
        except Exception as exc:
            if codec_request == "nvjpeg":
                raise RuntimeError(
                    "--output_format nvjpeg requires a working "
                    "nvidia-nvimgcodec-cu12 or nvidia-nvimgcodec-cu13 installation "
                    "matching the active CUDA major version"
                ) from exc
            encoder = None
            nvimgcodec = None
            codec_error = f"{type(exc).__name__}: {exc}"
    tiff_codec_request = str(_WORKER_STATIC.get("tiff_encode_backend", "auto"))
    if image_format == "tif" and tiff_codec_request in {"auto", "nvtiff"}:
        try:
            nvtiff_module = importlib.import_module(".nvtiff_backend", package=__package__)
            cuda_version = str(getattr(torch.version, "cuda", "") or "")
            cuda_major = int(cuda_version.split(".", 1)[0]) if cuda_version else None
            nvtiff_encoder = nvtiff_module.NvTiffBackend(
                device_id,
                cuda_major=cuda_major,
            )
            atexit.register(nvtiff_encoder.close)
        except Exception as exc:
            if tiff_codec_request == "nvtiff":
                raise RuntimeError(
                    "--output_format nvtiff requires nvTIFF 0.8 or newer; install "
                    "nvidia-nvtiff-cu13 for CUDA 13 or nvidia-nvtiff-cu12 for CUDA 12"
                ) from exc
            nvtiff_error = f"{type(exc).__name__}: {exc}"
    codec_version = str(getattr(nvimgcodec, "__version__", "")).split(".")[:2]
    reusable_codestreams = (
        encoder is not None and len(codec_version) == 2 and all(part.isdigit() for part in codec_version)
        and tuple(map(int, codec_version)) >= (0, 9)
        and callable(getattr(nvimgcodec, "CodeStream", None))
    )
    _WORKER_GPU_RUNTIME = {
        "torch": torch,
        "policy": policy,
        "device_id": device_id,
        "encoder": encoder,
        "nvimgcodec": nvimgcodec,
        "nvjpeg_code_streams": [] if reusable_codestreams else None,
        "codec_error": codec_error,
        "nvtiff_encoder": nvtiff_encoder,
        "nvtiff_error": nvtiff_error,
        "azimuthal_renderer": azimuthal_renderer,
        "azimuthal_renderer_error": azimuthal_renderer_error,
        "azimuthal_render_lock": threading.Lock(),
        "azimuthal_renderer_announced": False,
        "azimuthal_renderer_manifest_announced": False,
        "cartesian_renderer_announced": False,
        "cartesian_renderer_manifest_announced": False,
        "tilted_renderer_announced": False,
        "tilted_renderer_manifest_announced": False,
        "azimuthal_renderer_fallback_announced": False,
        "cartesian_renderer_fallback_announced": False,
        "tilted_renderer_fallback_announced": False,
        "cuda_projection_disabled_families": set(),
    }
    from .spherical_host_cache import (
        close_spherical_host_cache_reference, install_spherical_host_cache,
    )
    host_cache = install_spherical_host_cache(
        azimuthal_renderer,
        owner_count=max(1, len(_WORKER_STATIC.get("gpu_device_ids", ()))),
    )
    if host_cache is not None:
        import weakref
        from multiprocessing.util import Finalize

        _WORKER_GPU_RUNTIME["spherical_host_cache"] = host_cache
        runtime_telemetry().register_sample_provider('pta.cuda.spherical_host_cache', host_cache.snapshot)
        # Host-only owners retire after publication (15) and categorical CUDA
        # ownership (14), without keeping an otherwise unused engine alive.
        _WORKER_GPU_RUNTIME["spherical_host_cache_finalizer"] = Finalize(
            None, close_spherical_host_cache_reference,
            args=(weakref.ref(host_cache),), exitpriority=13,
        )
    return _WORKER_GPU_RUNTIME


def _gpu_volume_memory_snapshot(runtime: Mapping[str, object]) -> Dict[str, object]:
    """Report allocator and live source ownership without retaining tensors."""
    values: Dict[str, object] = {}
    cuda = runtime["torch"].cuda
    device_id = int(runtime["device_id"])
    try:
        free, total = cuda.mem_get_info(device_id)
        values.update(free_bytes=int(free), total_bytes=int(total),
                      allocated_bytes=int(cuda.memory_allocated(device_id)),
                      reserved_bytes=int(cuda.memory_reserved(device_id)))
    except Exception as exc:
        # Telemetry must not change admission or hide a later fence failure.
        values["allocator_sample_error"] = f"{type(exc).__name__}: {exc}"
    renderer = runtime.get("azimuthal_renderer")
    owner = runtime.get("categorical_volume_owner")
    values["intensity_source_bytes"] = int(getattr(
        getattr(renderer, "_volume_gpu", None), "nbytes", 0))
    mask = getattr(owner, "mask_gpu", None)
    coverage = getattr(owner, "coverage_gpu", None)
    values["categorical_source_bytes"] = int(getattr(mask, "nbytes", 0)) + (
        0 if coverage is mask else int(getattr(coverage, "nbytes", 0)))
    return values


def _prepare_gpu_volume_task(
    runtime: Dict[str, object], *, identity: object, generation: int,
    wait_prestage: bool = True,
) -> None:
    """Switch source owners at a drained, serial process-worker task boundary.

    The previous task has joined its render futures and publication queues.
    Classification tasks share these owners and must use the same boundary.
    This is deliberately not called by the concurrent CPU thread backend.
    An early intensity upload is joined here, except that a same-source
    classification task may run while it continues.
    """
    if runtime.get("gpu_volume_handoff_error"):
        raise RuntimeError(f"PTA GPU volume handoff previously failed: {runtime['gpu_volume_handoff_error']}")
    resources = runtime.get("publication_resources")
    if resources is not None and (
        bool(getattr(resources, "poisoned", False)) or bool(getattr(resources, "closed", False))
    ):
        raise RuntimeError("PTA GPU volume handoff requires a healthy publication worker")
    key = (int(generation), identity)
    renderer = runtime.get("azimuthal_renderer")
    prestage = runtime.get("intensity_prestage")
    if prestage is not None and (wait_prestage or runtime.get("gpu_volume_task_key") != key
                                 or not prestage.is_alive()):
        with runtime_telemetry().span('pta.worker.intensity_prestage_wait'):
            _join_intensity_prestage(runtime)
    if runtime.get("gpu_volume_task_key") == key:
        # A running early upload is this source's admission attempt.
        if renderer is not None and "intensity_prestage" not in runtime:
            renderer.arm_residency_retry()
        owner = runtime.get("categorical_volume_owner")
        if owner is not None:
            owner.arm_residency_retry()
        return

    previous = runtime.get("gpu_volume_task_key")
    before = _gpu_volume_memory_snapshot(runtime)
    try:
        with runtime_telemetry().span('pta.worker.gpu_volume_handoff'):
            with runtime["torch"].cuda.device(int(runtime["device_id"])):
                # Fence every device stream before releasing any source owner.
                # Never interpret an unfenced CUDA failure as safe CPU fallback.
                runtime["torch"].cuda.synchronize(int(runtime["device_id"]))
                from .pta_cuda_masks import retire_gpu_categorical_volume

                retire_gpu_categorical_volume(runtime)
                if renderer is not None:
                    renderer.retire_volume_array()
                from .spherical_host_cache import reset_spherical_host_cache

                reset_spherical_host_cache(renderer)
    except BaseException as exc:
        runtime["gpu_volume_handoff_error"] = f"{type(exc).__name__}: {exc}"
        # Pool transports Exceptions; a BaseException could strand the task.
        raise RuntimeError("PTA GPU volume sources could not be safely retired") from exc

    runtime["gpu_volume_task_key"] = key
    runtime.pop("source_residency_telemetry_key", None)
    runtime.pop("cpr_geometry_keys", None)
    runtime.pop("intensity_prestage_key", None)
    after = _gpu_volume_memory_snapshot(runtime)
    fields = dict(device_id=int(runtime["device_id"]), generation=int(generation),
                  previous_generation=None if previous is None else int(previous[0]),
                  source_identity=identity, memory_before=before, memory_after=after)
    runtime_telemetry().gauge('pta.worker.gpu_volume_handoff', fields)
    runtime_trace_event('pta.gpu_volume_transition', **fields)


def _prepare_gpu_payload_task(payload: Mapping[str, object], *, wait_prestage: bool = True) -> None:
    """Retire device owners before attaching or evicting shared host mappings."""
    if _WORKER_GPU_DEVICE_ID is None:
        return
    identity = tuple(payload.get(name) for name in (
        "volume_shm", "mask_shm", "semantic_coverage_shm", "native_intensity_shm"))
    _prepare_gpu_volume_task(
        _gpu_runtime_for_worker(), identity=identity, generation=int(payload["gen"]),
        wait_prestage=wait_prestage)


def _join_intensity_prestage(runtime: Mapping[str, object]) -> None:
    """Wait for an early intensity upload; the upload thread never raises."""
    thread = runtime.pop("intensity_prestage", None) if isinstance(runtime, dict) else None
    if thread is not None:
        thread.join()


def _render_uses_cuda_intensity(runtime: Mapping[str, object], plans: Sequence[RenderPlan]) -> bool:
    """Static gates of the CUDA intensity paths below; a miss only skips an early upload."""
    disabled = runtime.get("cuda_projection_disabled_families", set())
    for plan in plans:
        view = getattr(plan.view, "shared_view", None)
        if str(plan.channel_variant.kind) not in {"gray", "rgb", "custom"}:
            continue
        if getattr(plan.view, "family", None) == "cpr":
            family = "cpr" if getattr(plan.view, "cpr_geometry", None) is not None else None
        elif view is None:
            family = None
        elif shared_geometry.is_spherical_view(view):
            family = "spherical"
        elif shared_geometry.is_radial_view(view):
            family = "radial"
        elif shared_geometry.is_azimuthal_view(view):
            family = "azimuthal"
        elif shared_geometry.is_tilted_view(view):
            family = "tilted"
        elif shared_geometry.physical_view_name(view) in {"transverse", "sagittal", "coronal"}:
            family = "cartesian"
        else:
            family = None
        if family is not None and family not in disabled and _owner_option_enabled(
                f"YOLO_TTA_PTA_GPU_{family.upper()}_RENDER"):
            return True
    return False


def _maybe_prestage_render_intensity(
    runtime: Dict[str, object], plans: Sequence[RenderPlan], volume: np.ndarray,
) -> None:
    """Start the first render task's native-T upload once classification owns the GPU.

    It runs after this generation's categorical source was admitted, so the
    admission order and arguments match the render path's first call.  The
    parent's remaining classification and planning then hide the upload.
    """
    key = runtime.get("gpu_volume_task_key")
    renderer, lock = runtime.get("azimuthal_renderer"), runtime.get("azimuthal_render_lock")
    pointer = int(volume.__array_interface__["data"][0])
    native = _WORKER_NATIVE_INTENSITY_BY_POINTER.get(pointer)
    if (key is None or native is None or renderer is None or lock is None
            or runtime.get("intensity_prestage_key") == key or "intensity_prestage" in runtime
            or getattr(runtime.get("categorical_volume_owner"), "mask_gpu", None) is None
            or getattr(renderer, "_volume_key", None) is not None
            or not _owner_option_enabled("YOLO_TTA_PTA_GPU_INTENSITY_PRESTAGE")
            or not _render_uses_cuda_intensity(runtime, plans)):
        return
    runtime["intensity_prestage_key"] = key
    identity = _WORKER_VOLUME_IDENTITY_BY_POINTER.get(pointer, f"array:{pointer}")
    if "intensity_prestage_finalizer" not in runtime:
        from multiprocessing.util import Finalize

        # Join before publication (15) and categorical (14) owners retire.
        runtime["intensity_prestage_finalizer"] = Finalize(
            None, _join_intensity_prestage, args=(runtime,), exitpriority=16)
    thread = threading.Thread(target=_prestage_render_intensity, name="pta-intensity-prestage",
                              args=(runtime, renderer, lock, native, identity, key), daemon=True)
    thread.start()  # Registered only once started, so every boundary can join it.
    runtime["intensity_prestage"] = thread


def _prestage_render_intensity(runtime, renderer, lock, native, identity, key) -> None:
    """Background upload; any failure leaves the upload to the first render task."""
    source, logical_t = native
    torch, device_id = runtime["torch"], int(runtime["device_id"])
    fields: Dict[str, object] = dict(device_id=device_id, generation=int(key[0]),
                                     source_bytes=int(source.nbytes), mode="skipped")
    try:
        from .cuda_backend import gpu_render_reserve_bytes
        from .pta_cuda_masks import _reserve_bytes as categorical_reserve_bytes

        with runtime_telemetry().span('pta.worker.intensity_prestage'), lock, torch.cuda.device(device_id):
            free_bytes, _total = torch.cuda.mem_get_info(device_id)
            fields["free_bytes"] = int(free_bytes)
            # Tight admission, and its cache flush, stay with the first render
            # task; classification still running keeps its categorical reserve.
            if (renderer._volume_key is None and int(free_bytes) >= int(source.nbytes) + max(
                    gpu_render_reserve_bytes(), categorical_reserve_bytes())):
                # Native-T never uses the texture reserve, so this is the render path's call.
                fields["mode"] = str(renderer.ensure_volume_array(
                    source, identity=identity, resize_to_t=logical_t,
                    require_azimuthal_texture=False))
                if fields["mode"] != "resident":
                    # Leave a fresh admission to the first render task, as before.
                    renderer.retire_volume_array()
        runtime_telemetry().gauge('pta.worker.intensity_prestage', fields)
    except Exception as exc:
        runtime_telemetry().fallback('pta.worker.intensity_prestage', exc)
        print(f"Warning: PTA early intensity upload skipped ({type(exc).__name__}: {exc}); "
              "the first render task performs it.", flush=True)


def _nvjpeg_encode_params(nvimgcodec: object, *, quality: int, channel_kind: str) -> object:
    kwargs: Dict[str, object] = {
        "quality_type": nvimgcodec.QualityType.QUALITY,  # type: ignore[attr-defined]
        "quality_value": int(quality),
    }
    if str(channel_kind) == "gray":
        kwargs["color_spec"] = nvimgcodec.ColorSpec.GRAY  # type: ignore[attr-defined]
        kwargs["chroma_subsampling"] = nvimgcodec.ChromaSubsampling.CSS_GRAY  # type: ignore[attr-defined]
    elif str(channel_kind) == "rgb":
        kwargs["color_spec"] = nvimgcodec.ColorSpec.SRGB  # type: ignore[attr-defined]
    return nvimgcodec.EncodeParams(**kwargs)  # type: ignore[attr-defined]


def _nvjpeg_samples_nhwc(images_nchw: object, *, channel_kind: str) -> object:
    """Convert a uint8 NCHW batch to nvImageCodec's interleaved HWC layout.

    nvImageCodec represents even a one-channel image as a three-dimensional
    HxWx1 buffer.  Dropping the channel axis for grayscale produces HxW
    tensors that can be wrapped but cannot be encoded by nvJPEG.
    """
    if int(images_nchw.ndim) != 4:  # type: ignore[attr-defined]
        raise ValueError(f"GPU JPEG input must be NCHW, got shape={tuple(images_nchw.shape)}")  # type: ignore[attr-defined]
    channels = int(images_nchw.shape[1])  # type: ignore[attr-defined]
    if str(channel_kind) == "gray":
        if channels != 1:
            raise ValueError(f"Grayscale GPU JPEG input must have one channel, got {channels}")
    elif str(channel_kind) == "rgb":
        if channels != 3:
            raise ValueError(f"RGB GPU JPEG input must have three channels, got {channels}")
    else:
        raise ValueError("GPU JPEG encoding supports gray or RGB channel formats")
    return images_nchw.permute(0, 2, 3, 1).contiguous()  # type: ignore[attr-defined]


def _nvjpeg_wrap_samples(
    nvimgcodec: object,
    samples: Sequence[object],
    *,
    channel_kind: str,
    cuda_stream: int,
) -> Sequence[object]:
    """Wrap external CUDA buffers with explicit format metadata when supported."""
    as_images = getattr(nvimgcodec, "as_images", None)
    if not callable(as_images):
        return samples

    kwargs: Dict[str, object] = {"cuda_stream": int(cuda_stream)}
    sample_format_type = getattr(nvimgcodec, "SampleFormat", None)
    color_spec_type = getattr(nvimgcodec, "ColorSpec", None)
    if str(channel_kind) == "gray":
        sample_format = getattr(sample_format_type, "I_Y", None)
        color_spec = getattr(color_spec_type, "GRAY", None)
    elif str(channel_kind) == "rgb":
        sample_format = getattr(sample_format_type, "I_RGB", None)
        color_spec = getattr(color_spec_type, "SRGB", None)
    else:
        raise ValueError("GPU JPEG encoding supports gray or RGB channel formats")
    if sample_format is not None:
        kwargs["sample_format"] = sample_format
    if color_spec is not None:
        kwargs["color_spec"] = color_spec

    try:
        return as_images(samples, **kwargs)
    except TypeError:
        # Older nvImageCodec builds exposed as_images before adding the
        # sample_format/color_spec keyword overrides.  The HWC shapes supplied
        # above still allow those builds to infer I_Y or I_RGB correctly.
        return as_images(samples, cuda_stream=int(cuda_stream))


def _write_gpu_image_batch(
    *,
    runtime: Mapping[str, object],
    images_nchw: object,
    indices: Sequence[int],
    paths: Sequence[Path],
    channel_kind: str,
    image_format: str,
    png_compression: int,
    jpeg_quality: int,
    publication: Optional[object] = None,
    deferred_label_payloads: Sequence[Tuple[Path, List[str]]] = (),
    deferred_semantic_payloads: Sequence[Tuple[Path, np.ndarray, Optional[np.ndarray]]] = (),
    semantic_indices_ready: bool = False,
) -> Optional[str]:
    """Encode CUDA images with nvJPEG/nvTIFF, or return an auto-fallback note."""
    if not indices:
        return None
    if len(indices) != len(paths):
        raise RuntimeError(f"GPU image/path batch mismatch: images={len(indices)}, paths={len(paths)}")
    torch = runtime["torch"]
    if len(indices) == int(images_nchw.shape[0]) and all(  # type: ignore[attr-defined]
        int(index) == position for position, index in enumerate(indices)
    ):
        selected = images_nchw
    else:
        index_tensor = torch.as_tensor(list(int(x) for x in indices), device=images_nchw.device)  # type: ignore[attr-defined]
        selected = images_nchw.index_select(0, index_tensor)  # type: ignore[attr-defined]
    for path in paths:
        ensure_output_parent_once(path)

    encoder = runtime.get("encoder")
    nvimgcodec = runtime.get("nvimgcodec")
    codec_request = str(_WORKER_STATIC["jpeg_encode_backend"])
    tiff_codec_request = str(_WORKER_STATIC.get("tiff_encode_backend", "auto"))
    fallback_note: Optional[str] = None
    parsed_format = parse_output_image_format(image_format)
    if parsed_format == "tif" and (
        str(channel_kind) == "custom" or tiff_codec_request == "nvtiff"
    ):
        nvtiff_encoder = runtime.get("nvtiff_encoder")
        if nvtiff_encoder is not None:
            try:
                stream = torch.cuda.current_stream(device=int(runtime["device_id"]))  # type: ignore[attr-defined]
                for sample_index, path in enumerate(paths):
                    sample = selected[int(sample_index)]
                    if str(channel_kind) == 'custom':
                        nvtiff_encoder.write_multipage_lzw(
                            path, sample.contiguous(), cuda_stream=int(stream.cuda_stream))
                    else:
                        nvtiff_encoder.write_image_lzw(
                            path, sample.permute(1, 2, 0).contiguous(),
                            cuda_stream=int(stream.cuda_stream))
                return None
            except Exception as exc:
                if tiff_codec_request == "nvtiff":
                    raise RuntimeError("nvTIFF multipage encoding failed") from exc
                fallback_note = f"{type(exc).__name__}: {exc}"
                if isinstance(runtime, dict):
                    try:
                        nvtiff_encoder.close()
                    except Exception:
                        pass
                    runtime["nvtiff_encoder"] = None
                    runtime["nvtiff_error"] = fallback_note
        elif tiff_codec_request == "nvtiff":
            raise RuntimeError(
                "nvTIFF was explicitly requested but no encoder is active: "
                f"{runtime.get('nvtiff_error') or 'no diagnostic'}"
            )
        elif runtime.get("nvtiff_error"):
            fallback_note = str(runtime["nvtiff_error"])
    if parsed_format == "jpg" and encoder is not None and nvimgcodec is not None:
        try:
            stream = torch.cuda.current_stream(device=int(runtime["device_id"]))  # type: ignore[attr-defined]
            samples_tensor = _nvjpeg_samples_nhwc(selected, channel_kind=str(channel_kind))
            samples = [samples_tensor[index] for index in range(int(samples_tensor.shape[0]))]
            wrapped = _nvjpeg_wrap_samples(
                nvimgcodec,
                samples,
                channel_kind=str(channel_kind),
                cuda_stream=int(stream.cuda_stream),
            )
            output_streams = None
            cached_streams = runtime.get("nvjpeg_code_streams")
            if isinstance(cached_streams, list) and len(paths) <= max(1, int(_WORKER_STATIC.get("gpu_batch_size", 1))):
                # Encoded bytes detach before the next serial encoder call.
                while len(cached_streams) < len(paths):
                    cached_streams.append(nvimgcodec.CodeStream())  # type: ignore[attr-defined]
                output_streams = cached_streams[:len(paths)]
            encode_kwargs = dict(
                encoder=encoder,
                images=wrapped,
                final_paths=paths,
                params=_nvjpeg_encode_params(
                    nvimgcodec,
                    quality=int(jpeg_quality),
                    channel_kind=str(channel_kind),
                ),
                cuda_stream=stream,
                synchronize_device=(
                    lambda: torch.cuda.synchronize(int(runtime["device_id"]))
                ),
                input_owners=(images_nchw, selected, samples_tensor),
                output_streams=output_streams,
            )
            if publication is None:
                _write_nvjpeg_batch_atomically(**encode_kwargs)
            else:
                # Claim the host batch slot before allocating CodeStreams. Once
                # the encoded size is known, charge its bytes before submission.
                with publication.reserve_host() as host_slot:
                    with publication.measure('jpeg_encode_and_fence'):
                        encoded = _encode_nvjpeg_batch(**encode_kwargs)
                    label_bytes = _label_payload_bytes(deferred_label_payloads)
                    semantic_bytes = sum(
                        mask.nbytes + (0 if coverage is None else coverage.nbytes)
                        for _path, mask, coverage in deferred_semantic_payloads
                    )
                    with publication.measure('host_queue_wait'):
                        host_slot.resize(encoded.nbytes + label_bytes + semantic_bytes)
                    def publish_encoded_and_metadata():
                        overlap = bool(
                            semantic_indices_ready and deferred_semantic_payloads
                            and env_flag('PTA_SEMANTIC_PNG_OVERLAP', True)
                        )
                        semantic_futures = []
                        semantic_completed: List[Optional[float]] = []
                        semantic_started = time.perf_counter()
                        first_error: Optional[BaseException] = None
                        if overlap:
                            semantic_completed = [None] * len(deferred_semantic_payloads)
                            def write_one_semantic(index, path, mask, coverage):
                                try:
                                    if coverage is not None:
                                        raise ValueError('Precombined semantic masks must not carry coverage')
                                    write_semantic_index_mask(path, mask)
                                finally:
                                    semantic_completed[index] = time.perf_counter()
                            try:
                                for index, (path, mask, coverage) in enumerate(deferred_semantic_payloads):
                                    semantic_futures.append(publication.label_executor.submit(
                                        write_one_semantic, index, path, mask, coverage))
                            except BaseException as exc:
                                first_error = exc
                        if first_error is None:
                            try:
                                _publish_nvjpeg_batch_atomically(encoded, executor=publication.file_executor)
                                _publish_label_payloads(deferred_label_payloads, publication.file_executor)
                            except BaseException as exc:
                                first_error = exc
                        if overlap:
                            for future in semantic_futures:
                                try:
                                    future.result()
                                except BaseException as exc:
                                    if first_error is None:
                                        first_error = exc
                                    elif hasattr(first_error, 'add_note'):
                                        first_error.add_note(f'Additional semantic PNG failure: {exc}')
                            finished = [value for value in semantic_completed if value is not None]
                            if finished and hasattr(publication, 'add_time'):
                                publication.add_time('semantic_png_write', max(finished) - semantic_started)
                        elif deferred_semantic_payloads and first_error is None:
                            try:
                                with publication.measure('semantic_png_write'):
                                    publish_semantic_mask_payloads(
                                        deferred_semantic_payloads,
                                        executor=publication.file_executor,
                                        class_indices_ready=semantic_indices_ready,
                                    )
                            except BaseException as exc:
                                first_error = exc
                        if first_error is not None:
                            raise first_error
                    host_slot.submit(publish_encoded_and_metadata)
            return None
        except NvjpegCudaFenceError:
            # A failed device fence must never start an OpenCV fallback or a
            # second encoder against buffers whose ownership is unresolved.
            raise
        except Exception as exc:
            if codec_request == "nvjpeg":
                raise RuntimeError("nvJPEG batch encoding failed") from exc
            fallback_note = f"{type(exc).__name__}: {exc}"
            if isinstance(runtime, dict):
                runtime["encoder"] = None
                runtime["nvimgcodec"] = None
                runtime["nvjpeg_code_streams"] = None
                runtime["codec_error"] = fallback_note

    host = selected.detach().to("cpu").numpy()
    for batch_index, path in enumerate(paths):
        sample = host[batch_index]
        if str(channel_kind) == "gray":
            sample_out = np.ascontiguousarray(sample[0])
        elif str(channel_kind) == "rgb":
            sample_out = np.ascontiguousarray(np.transpose(sample, (1, 2, 0)))
        elif str(channel_kind) == "custom":
            sample_out = np.ascontiguousarray(np.transpose(sample, (1, 2, 0)))
        else:
            raise ValueError("GPU augmentation CPU-encode fallback received an unknown channel kind")
        write_image(
            path,
            sample_out,
            int(png_compression),
            channel_kind=str(channel_kind),
            jpeg_quality=int(jpeg_quality),
        )
    return fallback_note


def _label_payload_bytes(payloads: Sequence[Tuple[Path, Sequence[str]]]) -> int:
    return sum(sum(len(line.encode('utf-8')) + 1 for line in lines)
               for _, lines in payloads)


def _publish_label_payloads(payloads, executor=None) -> None:
    """Join every admitted file operation before propagating its first error."""
    if executor is None:
        for path, lines in payloads:
            write_yolo_lines(lines, path)
        return
    futures = []
    error = None
    for path, lines in payloads:
        try:
            futures.append(executor.submit(write_yolo_lines, lines, path))
        except BaseException as exc:
            error = exc
            break
    for future in futures:
        try:
            future.result()
        except BaseException as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error


@dataclass(frozen=True)
class _GpuItemWork:
    """One rendered source item and the candidate versions derived from it."""

    candidates: Tuple[OutputCandidate, ...]
    image: object
    mask: object
    output_size: Tuple[int, int]
    channel_kind: str
    context: str
    channel_count: int = 1
    ready_event: Optional[object] = None
    semantic_coverage: Optional[object] = None
    categorical_ready_event: Optional[object] = None


def _gpu_identity_fast_path_eligible(
    work: Sequence[_GpuItemWork],
    seeds: Sequence[Sequence[Optional[int]]],
) -> bool:
    """Return whether originals can bypass an external identity grid warp."""

    if not work or len(work) != len(seeds):
        return False
    channel_kind = str(work[0].channel_kind)
    if channel_kind not in {"gray", "rgb", "custom"}:
        return False
    for item, item_seeds in zip(work, seeds):
        if len(item.candidates) != len(item_seeds) or any(seed is not None for seed in item_seeds):
            return False
        image_shape = tuple(int(x) for x in item.image.shape)
        if str(item.channel_kind) != channel_kind:
            return False
        if channel_kind == "gray" and len(image_shape) != 2:
            return False
        if channel_kind == "rgb" and (len(image_shape) != 3 or image_shape[2] != 3):
            return False
        if channel_kind == "custom" and (
            len(image_shape) != 3
            or image_shape[2] != int(item.channel_count)
            or int(item.channel_count) < 1
        ):
            return False
        if tuple(image_shape[:2]) != tuple(int(x) for x in item.output_size):
            return False
        if tuple(int(x) for x in item.mask.shape) != tuple(image_shape[:2]):
            return False
    return True


def _apply_gpu_identity_batch_many(
    runtime: Mapping[str, object],
    work: Sequence[_GpuItemWork],
    *,
    include_images: bool = True,
) -> Tuple[object, object]:
    """Upload identity masks and, when requested, already-rendered original images."""

    torch = runtime["torch"]
    device = f"cuda:{int(runtime['device_id'])}"
    image_sources = None
    if include_images:
        channel_kind = str(work[0].channel_kind)
        cuda_images = [bool(getattr(item.image, "is_cuda", False)) for item in work]
        if any(cuda_images) and not all(cuda_images):
            raise ValueError("GPU identity publication cannot mix host and CUDA source images")
        if all(cuda_images):
            expected_device = torch.device(device)
            image_planes = []
            for item in work:
                image = item.image
                if getattr(image, "dtype", None) != torch.uint8:
                    raise TypeError("GPU-rendered identity sources must be torch.uint8")
                if torch.device(getattr(image, "device", None)) != expected_device:
                    raise ValueError(
                        "GPU-rendered identity source is on the wrong device: "
                        f"expected {expected_device}, got {getattr(image, 'device', None)}"
                    )
                if channel_kind == "gray":
                    image_planes.append(image.unsqueeze(0))
                elif channel_kind in {"rgb", "custom"}:
                    image_planes.append(image.permute(2, 0, 1))
                else:
                    raise ValueError(
                        f"GPU identity publication does not support channel kind {channel_kind!r}"
                    )
            image_sources = torch.stack(image_planes, dim=0).contiguous()
        else:
            image_arrays = [
                np.ascontiguousarray(np.asarray(item.image), dtype=np.uint8)
                for item in work
            ]
            if channel_kind == "gray":
                image_nchw = np.stack(image_arrays, axis=0)[:, None, :, :]
            elif channel_kind in {"rgb", "custom"}:
                image_nchw = np.transpose(np.stack(image_arrays, axis=0), (0, 3, 1, 2))
            else:
                raise ValueError(
                    f"GPU identity publication does not support channel kind {channel_kind!r}"
                )
            image_host = torch.from_numpy(np.ascontiguousarray(image_nchw)).pin_memory()
            image_sources = image_host.to(device, non_blocking=True)
    source_mask_required = any(
        bool(candidate.label_enabled)
        for item in work
        for candidate in item.candidates
    )
    total_candidates = sum(len(item.candidates) for item in work)
    if source_mask_required:
        cuda_masks = [bool(getattr(item.mask, "is_cuda", False)) for item in work]
        if all(cuda_masks):
            expected_device = torch.device(device)
            for item in work:
                if getattr(item.mask, "dtype", None) != torch.uint8:
                    raise TypeError("GPU-rendered categorical masks must be torch.uint8")
                if torch.device(getattr(item.mask, "device", None)) != expected_device:
                    raise ValueError("GPU-rendered categorical mask is on the wrong device")
            mask_sources = torch.stack([item.mask for item in work], dim=0).contiguous()
        else:
            # A mixed batch is possible when one source fails GPU admission.
            # Upload only its host mask; keep admitted CUDA masks on device.
            mask_planes = []
            for item in work:
                if bool(getattr(item.mask, "is_cuda", False)):
                    mask_planes.append(item.mask)
                else:
                    mask_array = np.ascontiguousarray(
                        (np.asarray(item.mask) > 0).astype(np.uint8)
                    )
                    mask_planes.append(
                        torch.from_numpy(mask_array).pin_memory().to(
                            device, non_blocking=True
                        )
                    )
            mask_sources = torch.stack(mask_planes, dim=0).contiguous()
    else:
        # The publisher does not inspect mask pixels for an unlabeled batch.
        # Retain the NHW contract as a zero-strided device view without
        # allocating or transferring one full blank mask per candidate.
        out_h, out_w = (int(value) for value in work[0].output_size)
        mask_sources = torch.zeros(
            (1, 1, 1),
            device=device,
            dtype=torch.uint8,
        ).expand(total_candidates, out_h, out_w)

    if all(len(item.candidates) == 1 for item in work):
        return image_sources, mask_sources

    if image_sources is None and not source_mask_required:
        return None, mask_sources

    source_indices = torch.as_tensor(
        [
            source_index
            for source_index, item in enumerate(work)
            for _candidate in item.candidates
        ],
        device=device,
        dtype=torch.int64,
    )
    return (
        (image_sources.index_select(0, source_indices).contiguous()
         if image_sources is not None else None),
        (
            mask_sources.index_select(0, source_indices).contiguous()
            if source_mask_required
            else mask_sources
        ),
    )


def _zero_mask_view(height: int, width: int) -> np.ndarray:
    """Return a shape-correct, zero-strided unlabeled mask without a raster allocation."""

    return np.broadcast_to(
        np.zeros((1, 1), dtype=np.uint8),
        (int(height), int(width)),
    )


def _gpu_policy_host_image(image: object) -> np.ndarray:
    """Return the legacy writable NumPy policy input for a CUDA-rendered source."""

    if bool(getattr(image, "is_cuda", False)):
        image = image.detach().to("cpu").numpy()  # type: ignore[union-attr]
    return np.ascontiguousarray(np.asarray(image), dtype=np.uint8)


def _gpu_policy_source_images(
    policy: object,
    batch: Sequence[_GpuItemWork],
) -> Tuple[Tuple[object, ...], bool]:
    """Choose the zero-copy CUDA policy contract when every source supports it."""

    cuda_sources = bool(batch) and all(
        bool(getattr(item.image, "is_cuda", False)) for item in batch
    )
    cuda_masks = all(bool(getattr(item.mask, "is_cuda", False)) for item in batch)
    # Bundled policies with CUDA mask support require image and mask sources to
    # share one memory domain. A rejected categorical-volume admission can
    # leave a CUDA intensity image with a CPU fallback mask.
    if (
        cuda_sources
        and bool(getattr(policy, "supports_cuda_sources", False))
        and (not bool(getattr(policy, "supports_cuda_masks", False)) or cuda_masks)
    ):
        return tuple(item.image for item in batch), True
    return tuple(_gpu_policy_host_image(item.image) for item in batch), False


def _gpu_policy_source_masks(
    policy: object,
    batch: Sequence[_GpuItemWork],
    *,
    cuda_images: bool,
) -> Tuple[object, ...]:
    """Keep categorical sources on CUDA for a policy that accepts them."""

    if cuda_images and batch and all(bool(getattr(item.mask, "is_cuda", False)) for item in batch):
        if bool(getattr(policy, "supports_cuda_masks", False)):
            return tuple(item.mask for item in batch)
    return tuple(
        np.ascontiguousarray(
            item.mask.detach().to("cpu").numpy()
            if bool(getattr(item.mask, "is_cuda", False))
            else item.mask,
            dtype=np.uint8,
        )
        for item in batch
    )


def _wait_for_gpu_work_ready(
    runtime: Mapping[str, object],
    batch: Sequence[_GpuItemWork],
) -> None:
    """Order policy/publication after asynchronous CUDA projection events."""

    events: List[object] = []
    seen: set[int] = set()
    for item in batch:
        for event in (item.ready_event, item.categorical_ready_event):
            if event is None or id(event) in seen:
                continue
            seen.add(id(event))
            events.append(event)
    if not events:
        return
    torch = runtime["torch"]
    consumer_stream = torch.cuda.current_stream(device=int(runtime["device_id"]))
    for event in events:
        consumer_stream.wait_event(event)
    for item in batch:
        for tensor in (item.image, item.mask, item.semantic_coverage):
            record_stream = getattr(tensor, "record_stream", None)
            if bool(getattr(tensor, "is_cuda", False)) and callable(record_stream):
                record_stream(consumer_stream)


def _resolve_gpu_source_foregrounds(runtime, work):
    pending = [item for item in work if any(
        getattr(candidate, "foreground_deferred", "") for candidate in item.candidates)]
    if not pending:
        return {}
    _wait_for_gpu_work_ready(runtime, pending)
    torch = runtime["torch"]
    reductions = []
    support = {}
    for item in pending:
        source = item.mask
        if not bool(getattr(source, "is_cuda", False)):
            source = np.asarray(source)
            coverage = item.semantic_coverage
            if tuple(source.shape) != tuple(item.output_size):
                out_h, out_w = item.output_size
                source = resize_centered(source, out_w, out_h, cv2.INTER_NEAREST_EXACT)
                if coverage is not None:
                    coverage = resize_centered(coverage, out_w, out_h, cv2.INTER_NEAREST_EXACT)
            resolve_deferred_foregrounds(item.candidates, source, coverage)
            if tuple(item.mask.shape) == tuple(item.output_size):
                known = source if item.semantic_coverage is None else np.logical_and(source, item.semantic_coverage)
                support[(id(item.mask), id(item.semantic_coverage))] = bool(np.any(known))
            continue
        if tuple(source.shape) != tuple(item.output_size):
            raise RuntimeError("Deferred CUDA source classification requires the canonical output grid")
        known = source if item.semantic_coverage is None else ((source > 0) & (item.semantic_coverage > 0))
        reductions.append((item, known, torch.count_nonzero(known)))
    if not reductions:
        return support
    counts = torch.stack([entry[2] for entry in reductions]).to("cpu").tolist()
    for (item, known, _count), count in zip(reductions, counts):
        support[(id(item.mask), id(item.semantic_coverage))] = int(count) > 0
        mode = next(candidate.foreground_deferred for candidate in item.candidates if candidate.foreground_deferred)
        if mode == "semantic":
            foreground = int(count) > 0
        elif 0 < int(count) < MASK_POLYGON_FAST_FOREGROUND_MIN_PIXELS:
            foreground = mask_has_yolo_polygon(known.to("cpu").numpy())
        else:
            foreground = int(count) >= MASK_POLYGON_FAST_FOREGROUND_MIN_PIXELS
        for candidate in item.candidates:
            if candidate.foreground_deferred:
                candidate.foreground = foreground
                candidate.foreground_deferred = ""
    return support


def _gpu_source_mask_nonempty(
    runtime: Mapping[str, object], batch: Sequence[_GpuItemWork], *, include_coverage: bool = True,
    known_support=None,
) -> object:
    """Capture true source occupancy before policies can reuse or modify masks."""
    torch = runtime["torch"]
    values = []
    any_cuda = False
    for item in batch:
        coverage = item.semantic_coverage if include_coverage else None
        support_key = (id(item.mask), id(coverage))
        if known_support is not None and support_key in known_support:
            values.extend([known_support[support_key]] * len(item.candidates))
            continue
        is_cuda = bool(getattr(item.mask, "is_cuda", False) or getattr(coverage, "is_cuda", False))
        if is_cuda:
            source = torch.as_tensor(item.mask, device=f"cuda:{int(runtime['device_id'])}")
            if coverage is not None:
                source = (source > 0) & (torch.as_tensor(coverage, device=source.device) > 0)
            nonempty = source.reshape(-1).any(dim=0)
            any_cuda = True
        else:
            source = np.asarray(item.mask)
            nonempty = bool(np.any(source if coverage is None else np.logical_and(source, coverage)))
        values.extend([nonempty] * len(item.candidates))
    if any_cuda:
        return torch.stack([torch.as_tensor(value, device=f"cuda:{int(runtime['device_id'])}") for value in values])
    return tuple(values)


def _cpr_projection_fallback(runtime, reason):
    """Record a capability fallback without describing CPU work as CUDA."""
    if isinstance(runtime, dict):
        reasons = runtime.setdefault("cpr_projection_fallback_reasons", set())
        if str(reason) not in reasons:
            reasons.add(str(reason))
            runtime_telemetry().fallback("pta.render.cpr")
            print(f"Warning: PTA CPR CUDA projection unavailable ({reason}); using CPU reslicing.")


def _gpu_projected_cpr_item_image(runtime, volume, plan, frame_idx, item_key):
    """Reuse the ordinary resident source and bounded native-plane cache."""
    if not env_flag("YOLO_TTA_PTA_GPU_CPR_RENDER", True):
        _cpr_projection_fallback(runtime, "disabled by YOLO_TTA_PTA_GPU_CPR_RENDER")
        return None
    if "cpr" in runtime.get("cuda_projection_disabled_families", set()):
        return None
    renderer, lock = runtime.get("azimuthal_renderer"), runtime.get("azimuthal_render_lock")
    if renderer is None or lock is None:
        _cpr_projection_fallback(runtime, runtime.get("azimuthal_renderer_error") or "no resident renderer")
        return None
    if str(plan.channel_variant.kind) not in {"gray", "rgb", "custom"}:
        _cpr_projection_fallback(runtime, "unsupported channel layout")
        return None
    geometry = plan.view.cpr_geometry
    if geometry is None:
        return None
    from .pta_cuda_masks import _cpr_native_cuda, _cpr_item_from_native

    try:
        with runtime_telemetry().span("pta.render.intensity.cpr"), lock:
            pointer = int(volume.__array_interface__["data"][0])
            identity = _WORKER_VOLUME_IDENTITY_BY_POINTER.get(pointer, f"array:{pointer}")
            native = _WORKER_NATIVE_INTENSITY_BY_POINTER.get(pointer)
            source, logical_t = native if native is not None else (volume, None)
            mode = renderer.ensure_volume_array(
                source, identity=identity,
                **({"resize_to_t": logical_t} if logical_t is not None else {}),
                require_azimuthal_texture=bool(runtime.get("azimuthal_texture_required", False)),
            )
            if str(mode) != "resident":
                _cpr_projection_fallback(runtime, "source residency not admitted")
                return None
            torch = runtime["torch"]
            geometry_keys = runtime.setdefault("cpr_geometry_keys", {})
            entry = geometry_keys.get(id(geometry))
            if entry is None or entry[0] is not geometry:
                entry = (geometry, str(geometry.manifest()["centerline_sha256"]))
                geometry_keys[id(geometry)] = entry
            channel_kind = str(plan.channel_variant.kind)
            addresses = (tuple(max(0, min(geometry.num_slices - 1, int(frame_idx) + int(offset)))
                               for offset in plan.channel_variant.offsets)
                         if channel_kind == "custom" else (int(frame_idx),))
            cache = renderer._native_u8_plane_cache
            planes = {}
            with torch.cuda.device(int(runtime["device_id"])), torch.cuda.stream(renderer._stream):
                for index in dict.fromkeys(addresses):
                    key = ("pta_cpr", entry[1], int(geometry.width), int(index))
                    plane = cache.get(key)
                    if plane is None:
                        plane = _cpr_native_cuda(
                            renderer._volume_gpu, geometry, index, torch=torch, stream=renderer._stream,
                            resize_to_t=logical_t,
                        )
                        cache[key] = plane
                        while len(cache) > renderer._native_plane_cache_entries():
                            cache.popitem(last=False)
                    cache.move_to_end(key)
                    planes[index] = _cpr_item_from_native(
                        plane, plan, item_key, torch=torch, categorical=False)
                first = planes[addresses[0]]
                image = (first if channel_kind == "gray" else
                         first.unsqueeze(2).expand(-1, -1, 3).contiguous() if channel_kind == "rgb" else
                         torch.stack([planes[index] for index in addresses], dim=2).contiguous())
                ready = torch.cuda.Event()
                ready.record(renderer._stream)
            runtime_telemetry().gauge("pta.render.cpr.cuda", {
                "device_id": int(runtime["device_id"]), "native_t_active": native is not None,
                "resident_source_bytes": int(source.nbytes), "logical_source_bytes": int(volume.nbytes),
                "parent_shape": [int(geometry.height), int(geometry.width)],
                "shared_source_owner": True,
            })
            if not bool(runtime.get("cpr_renderer_announced")):
                runtime["cpr_renderer_announced"] = True
                print("PTA CPR intensity projection: resident CUDA sampler active; native uint8 patches "
                      "remain on device through policy/publication; source allocation shared with ordinary views.")
            return image, ready
    except Exception as exc:
        if getattr(renderer, "_array_source_fence_error", None):
            raise
        try:
            renderer._stream.synchronize()
        except Exception as fence_error:
            raise RuntimeError("PTA CPR CUDA work could not be safely fenced before fallback") from fence_error
        runtime.setdefault("cuda_projection_disabled_families", set()).add("cpr")
        _cpr_projection_fallback(runtime, f"{type(exc).__name__}: {exc}")
        return None


@runtime_telemetry_phase('pta.render.intensity')
def _gpu_projected_item_image(
    runtime: Mapping[str, object],
    volume: np.ndarray,
    plan: RenderPlan,
    frame_idx: int,
    item_key: str,
) -> Optional[Tuple[object, object]]:
    """Render one canonical physical-view intensity item on CUDA."""

    if getattr(plan.view, "family", None) == "cpr":
        return _gpu_projected_cpr_item_image(runtime, volume, plan, frame_idx, item_key)
    shared_view = plan.view.shared_view
    radial_view = bool(
        shared_view is not None and shared_geometry.is_radial_view(shared_view)
    )
    spherical_view = bool(
        shared_view is not None and shared_geometry.is_spherical_view(shared_view)
    )
    azimuthal_view = bool(
        shared_view is not None and shared_geometry.is_azimuthal_view(shared_view)
    )
    tilted_view = bool(
        shared_view is not None
        and shared_geometry.is_tilted_view(shared_view)
        and not azimuthal_view
        and not radial_view
        and not spherical_view
    )
    cartesian_view = bool(
        shared_view is not None
        and not azimuthal_view
        and not radial_view
        and not spherical_view
        and not tilted_view
        and shared_geometry.physical_view_name(shared_view)
        in {"transverse", "sagittal", "coronal"}
    )
    if (
        shared_view is None
        or not (cartesian_view or azimuthal_view or radial_view or spherical_view or tilted_view)
        or str(plan.channel_variant.kind) not in {"gray", "rgb", "custom"}
    ):
        return None
    gate_name = (
        "YOLO_TTA_PTA_GPU_SPHERICAL_RENDER"
        if spherical_view else "YOLO_TTA_PTA_GPU_RADIAL_RENDER"
        if radial_view else "YOLO_TTA_PTA_GPU_AZIMUTHAL_RENDER"
        if azimuthal_view
        else (
            "YOLO_TTA_PTA_GPU_TILTED_RENDER"
            if tilted_view
            else "YOLO_TTA_PTA_GPU_CARTESIAN_RENDER"
        )
    )
    if not env_flag(gate_name, True):
        return None
    family_key = (
        "spherical" if spherical_view else "radial" if radial_view else (
            "azimuthal" if azimuthal_view else ("tilted" if tilted_view else "cartesian")
        )
    )
    if family_key in runtime.get("cuda_projection_disabled_families", set()):
        return None
    renderer = runtime.get("azimuthal_renderer")
    lock = runtime.get("azimuthal_render_lock")
    if renderer is None or lock is None:
        fallback_key = f"{family_key}_renderer_fallback_announced"
        if isinstance(runtime, dict) and not bool(runtime.get(fallback_key)):
            runtime[fallback_key] = True
            print(
                "Warning: PTA resident CUDA view renderer is unavailable "
                f"({runtime.get('azimuthal_renderer_error') or 'no diagnostic'}); using CPU projection."
            )
        return None
    if str(item_key) == "full":
        _require_pta_canonical_plan(
            plan,
            "intensity",
            backend="cuda",
        )
        output_height = int(plan.aff.out_h)
        output_width = int(plan.aff.out_w)
        output_to_source = np.asarray(plan.aff.M_out_to_src, dtype=np.float32)
    else:
        tile = next(
            (candidate for candidate in plan.tile_layout if str(candidate.tile_tag) == str(item_key)),
            None,
        )
        if tile is None or tile.shared_job is None:
            return None
        _require_pta_canonical_plan(
            plan,
            "intensity",
            tile=tile,
            backend="cuda",
        )
        output_height = int(tile.out_h)
        output_width = int(tile.out_w)
        output_to_source = np.asarray(tile.shared_job.M_out_to_src, dtype=np.float32)

    try:
        timing_family = ('tilted_azimuthal' if azimuthal_view
                         and shared_geometry.is_tilted_azimuthal_view(shared_view) else family_key)
        with runtime_telemetry().span(f'pta.render.intensity.{timing_family}'), lock:  # type: ignore[attr-defined]
            volume_identity = _WORKER_VOLUME_IDENTITY_BY_POINTER.get(
                int(volume.__array_interface__["data"][0]),
                f"array:{int(volume.__array_interface__['data'][0])}",
            )
            native_intensity = _WORKER_NATIVE_INTENSITY_BY_POINTER.get(
                int(volume.__array_interface__['data'][0]))
            source_volume, logical_t = native_intensity if native_intensity is not None else (volume, None)
            mode = renderer.ensure_volume_array(  # type: ignore[union-attr]
                source_volume,
                identity=volume_identity,
                **({'resize_to_t': logical_t} if logical_t is not None else {}),
                require_azimuthal_texture=bool(
                    runtime.get("azimuthal_texture_required", True)
                ),
            )
            residency_key = (volume_identity, tuple(source_volume.shape), tuple(volume.shape), str(mode))
            if isinstance(runtime, dict) and runtime.get('source_residency_telemetry_key') != residency_key:
                runtime['source_residency_telemetry_key'] = residency_key
                resident = str(mode) == 'resident'
                runtime_telemetry().gauge('pta.render.source_residency', {
                    'mode': str(mode), 'native_t_active': resident and native_intensity is not None,
                    'source_shape_tyx': list(source_volume.shape), 'logical_shape_tyx': list(volume.shape),
                    'source_bytes': int(source_volume.nbytes), 'logical_bytes': int(volume.nbytes),
                    'uploaded_bytes': int(source_volume.nbytes) if resident else 0,
                    'saved_resident_bytes': max(0, int(volume.nbytes-source_volume.nbytes)) if resident else 0,
                    'azimuthal_texture_admitted': bool(getattr(renderer, '_azimuthal_texture_admitted', False)),
                    'native_t_texture_bypass_reason': (
                        'preserve_virtual_gray8_rounding' if resident and native_intensity is not None else None),
                    **getattr(renderer, '_source_residency_timings', {}),
                })
            if str(mode) != "resident":
                return None
            torch = runtime["torch"]
            channel_kind = str(plan.channel_variant.kind)
            if channel_kind == "custom":
                if plan.source_encoded_indices:
                    source_positions, missing = encoded_channel_source_positions(
                        plan.source_encoded_indices,
                        int(frame_idx),
                        plan.channel_variant.offsets,
                    )
                    if source_positions is None:
                        return None
                    addresses = tuple((int(position), False) for position in source_positions)
                else:
                    addresses = tuple(
                        shared_geometry.channel_view_slice_source(
                            shared_view,
                            int(frame_idx) + int(offset),
                        )
                        for offset in plan.channel_variant.offsets
                    )
            else:
                addresses = ((int(frame_idx), False),)

            native_by_address: Dict[Tuple[int, bool], object] = {}
            with torch.cuda.stream(renderer._stream):  # type: ignore[union-attr]
                for source_index, mirror_u in dict.fromkeys(addresses):
                    if radial_view or spherical_view or azimuthal_view:
                        if bool(mirror_u) and not azimuthal_view:
                            raise RuntimeError('Shell channels clamp along radius and cannot mirror azimuthal-u')
                        # Full frames, tiles and channel neighbors reuse the same bounded native cache.
                        native_u8 = renderer._render_native_u8_plane_cached(  # type: ignore[union-attr]
                            shared_view, int(source_index),
                        )
                        if bool(mirror_u):
                            native_u8 = torch.flip(native_u8, dims=(1,))
                        rendered_u8 = renderer.warp_native_uint8_frame(  # type: ignore[union-attr]
                            native_u8.contiguous(), output_to_source,
                            int(output_height), int(output_width),
                        )
                    elif tilted_view:
                        if bool(mirror_u):
                            raise RuntimeError("Tilted Cartesian addressing cannot mirror azimuthal-u")
                        rendered = renderer.render_tilted_grid_resident(  # type: ignore[union-attr]
                            shared_view,
                            output_to_source,
                            int(source_index),
                            int(output_height),
                            int(output_width),
                        )
                        rendered_u8 = rendered.round().clamp_(0.0, 255.0).to(
                            torch.uint8
                        ).contiguous()
                    else:
                        if bool(mirror_u):
                            raise RuntimeError("Cartesian addressing cannot mirror azimuthal-u")
                        rendered_u8 = renderer.render_cartesian_grid_resident(  # type: ignore[union-attr]
                            shared_view,
                            output_to_source,
                            int(source_index),
                            int(output_height),
                            int(output_width),
                        )
                    native_by_address[(int(source_index), bool(mirror_u))] = rendered_u8
                first_native = native_by_address[addresses[0]]
                if channel_kind == "gray":
                    image = first_native
                elif channel_kind == "rgb":
                    image = first_native.unsqueeze(2).expand(-1, -1, 3).contiguous()
                else:
                    image = torch.stack(
                        [native_by_address[address] for address in addresses],
                        dim=2,
                    ).contiguous()
                ready_event = torch.cuda.Event()
                ready_event.record(renderer._stream)  # type: ignore[union-attr]
            announced_key = (
                "spherical_renderer_announced"
                if spherical_view else "radial_renderer_announced"
                if radial_view else "azimuthal_renderer_announced"
                if azimuthal_view
                else (
                    "tilted_renderer_announced"
                    if tilted_view
                    else "cartesian_renderer_announced"
                )
            )
            if isinstance(runtime, dict) and not bool(runtime.get(announced_key)):
                runtime[announced_key] = True
                family_label = (
                    "Spherical"
                    if spherical_view else "Radial"
                    if radial_view else "Azimuthal"
                    if azimuthal_view
                    else ("Tilted Cartesian" if tilted_view else "Cartesian")
                )
                print(
                    f"PTA {family_label} intensity projection: TTA resident CUDA renderer active; "
                    "projected uint8 sources remain on device through CUDA policy/publication."
                )
            return image, ready_event
    except Exception as exc:
        if getattr(renderer, "_array_source_fence_error", None):
            # The renderer still owns buffers whose CUDA readers could not be
            # fenced. Propagate the failure instead of entering CPU fallback.
            raise
        if isinstance(runtime, dict):
            disabled = runtime.setdefault("cuda_projection_disabled_families", set())
            disabled.add(family_key)
            fallback_key = f"{family_key}_renderer_fallback_announced"
            if not bool(runtime.get(fallback_key)):
                runtime[fallback_key] = True
                print(
                    "Warning: PTA CUDA view projection failed "
                    f"({type(exc).__name__}: {exc}); using CPU projection for this worker."
                )
        return None


@runtime_telemetry_phase('pta.render.source_group')
def _render_gpu_item_group(
    volume: np.ndarray,
    mask: np.ndarray,
    plan: RenderPlan,
    frame_idx: int,
    items: Sequence[Tuple[str, Tuple[OutputCandidate, ...]]],
    runtime: Optional[Mapping[str, object]] = None,
    semantic_coverage: Optional[np.ndarray] = None,
    *,
    _preprojected_image=None,
) -> Tuple[_GpuItemWork, ...]:
    """Render a source group on CUDA where admitted, preserving CPU fallbacks."""

    is_cpr = getattr(getattr(plan, "view", None), "family", None) == "cpr"
    tile_by_tag = {str(tile.tile_tag): tile for tile in plan.tile_layout}
    plan_channel_count = max(
        1,
        int(getattr(getattr(plan, "channel_variant", None), "channel_count", 1)),
    )
    source_mask_required = any(
        bool(candidate.label_enabled)
        for _item_key, candidates in items
        for candidate in candidates
    )
    if runtime is not None and is_cpr and len(items) > 1:
        projections = []
        for item_key, _candidates in items:
            projection = _gpu_projected_item_image(runtime, volume, plan, frame_idx, str(item_key))
            if projection is None:
                break
            projections.append(projection)
        else:
            return tuple(
                work for item, projection in zip(items, projections)
                for work in _render_gpu_item_group(
                    volume, mask, plan, frame_idx, (item,), runtime, semantic_coverage,
                    _preprojected_image=projection,
                )
            )
    if runtime is not None and len(items) == 1:
        item_key, candidates = items[0]
        gpu_projection = _preprojected_image or _gpu_projected_item_image(
            runtime,
            volume,
            plan,
            int(frame_idx),
            str(item_key),
        )
        if gpu_projection is not None:
            gpu_image, gpu_ready_event = gpu_projection
            if str(item_key) == "full":
                output_size = (
                    int(gpu_image.shape[0]),
                    int(gpu_image.shape[1]),
                )
            else:
                tile = next(
                    (
                        candidate
                        for candidate in plan.tile_layout
                        if str(candidate.tile_tag) == str(item_key)
                    ),
                    None,
                )
                if tile is None or (tile.shared_job is None and not is_cpr):
                    raise RuntimeError(
                        f"CUDA-rendered PTA tile {plan.tag}/{item_key} has no canonical tile job"
                    )
                output_size = (int(tile.out_h), int(tile.out_w))
            categorical_projection = None
            if bool(getattr(gpu_image, "is_cuda", False)) and (
                source_mask_required or semantic_coverage is not None
            ):
                from .pta_cuda_masks import render_gpu_categorical_item

                volume_identity = _WORKER_VOLUME_IDENTITY_BY_POINTER.get(
                    int(volume.__array_interface__["data"][0]),
                    f"array:{int(volume.__array_interface__['data'][0])}",
                )
                with runtime_telemetry().span('pta.render.categorical'):
                    categorical_projection = render_gpu_categorical_item(
                        runtime,
                        mask,
                        semantic_coverage,
                        plan,
                        int(frame_idx),
                        str(item_key),
                        identity=f"{volume_identity}:mask:{int(mask.__array_interface__['data'][0])}",
                    )
            if categorical_projection is not None:
                item_mask, item_coverage, categorical_ready_event = categorical_projection
            else:
                categorical_ready_event = None
                if is_cpr and source_mask_required:
                    _cpr_projection_fallback(runtime, "categorical source residency not admitted")
                if source_mask_required:
                    if str(item_key) == "full":
                        item_mask, _mask_canvas = render_plan_frame_mask_source(
                            mask=mask,
                            plan=plan,
                            idx=int(frame_idx),
                            need_canvas=False,
                        )
                    elif is_cpr:
                        _full, canvas = render_plan_frame_mask_source(
                            mask=mask, plan=plan, idx=int(frame_idx), need_canvas=True)
                        if canvas is None:
                            raise RuntimeError("CPR categorical fallback has no parent canvas")
                        cropped = extract_padded_tile(canvas, tile.x, tile.y, tile.cfg.tile_size)
                        item_mask = resize_centered(cropped, tile.out_w, tile.out_h, cv2.INTER_NEAREST_EXACT)
                    else:
                        item_mask = shared_geometry.render_categorical_tile_for_job(
                            mask,
                            plan.view.shared_view,
                            tile.shared_job,
                            int(frame_idx),
                        )
                    item_mask = np.ascontiguousarray(
                        (np.asarray(item_mask) > 0).astype(np.uint8)
                    )
                else:
                    item_mask = _zero_mask_view(*output_size)
                item_coverage = _render_semantic_coverage_item(
                    semantic_coverage, plan, int(frame_idx), str(item_key),
                )
            return (
                _GpuItemWork(
                    candidates=tuple(candidates),
                    image=gpu_image,
                    mask=item_mask,
                    output_size=output_size,
                    channel_kind=str(candidates[0].channel_kind),
                    context=f"{plan.tag}/{item_key}/frame={int(frame_idx) + 1:04d}",
                    channel_count=plan_channel_count,
                    ready_event=gpu_ready_event,
                    semantic_coverage=item_coverage,
                    categorical_ready_event=categorical_ready_event,
                ),
            )
    if len(items) == 1 and str(items[0][0]) != "full":
        item_key, candidates = items[0]
        tile = tile_by_tag[str(item_key)]
        if tile.shared_job is not None:
            assert plan.view.shared_view is not None
            tile_image = render_shared_tile_images(
                volume=volume,
                plan=plan,
                tile=tile,
                idx=int(frame_idx),
            )
            tile_mask = (
                shared_geometry.render_categorical_tile_for_job(
                    mask,
                    plan.view.shared_view,
                    tile.shared_job,
                    int(frame_idx),
                )
                if source_mask_required
                else _zero_mask_view(int(tile_image.shape[0]), int(tile_image.shape[1]))
            )
            return (
                _GpuItemWork(
                    candidates=tuple(candidates),
                    image=np.ascontiguousarray(tile_image, dtype=np.uint8),
                    mask=(
                        np.ascontiguousarray((np.asarray(tile_mask) > 0).astype(np.uint8))
                        if source_mask_required
                        else tile_mask
                    ),
                    output_size=(int(tile.out_h), int(tile.out_w)),
                    channel_kind=str(candidates[0].channel_kind),
                    context=f"{plan.tag}/{item_key}/frame={int(frame_idx) + 1:04d}",
                    channel_count=plan_channel_count,
                    semantic_coverage=_render_semantic_coverage_item(
                        semantic_coverage, plan, int(frame_idx), str(item_key),
                    ),
                ),
            )

    need_canvas = any(str(item_key) != "full" for item_key, _ in items)
    image_full, image_canvas = render_channel_formatted_images(
        volume=volume,
        plan=plan,
        idx=int(frame_idx),
        need_canvas=need_canvas,
    )
    if source_mask_required:
        mask_full, mask_canvas = render_plan_frame_mask_source(
            mask=mask,
            plan=plan,
            idx=int(frame_idx),
            need_canvas=need_canvas,
        )
    else:
        mask_full = _zero_mask_view(int(image_full.shape[0]), int(image_full.shape[1]))
        mask_canvas = (
            _zero_mask_view(int(image_canvas.shape[0]), int(image_canvas.shape[1]))
            if image_canvas is not None
            else None
        )
    source = RenderFrameSource(image_full, mask_full, image_canvas, mask_canvas)
    rendered: List[_GpuItemWork] = []
    for item_key, candidates in items:
        item_image, item_mask, output_size = _derive_gpu_item_source(source, plan, str(item_key))
        rendered.append(
            _GpuItemWork(
                candidates=tuple(candidates),
                image=item_image,
                mask=item_mask,
                output_size=output_size,
                channel_kind=str(candidates[0].channel_kind),
                context=f"{plan.tag}/{item_key}/frame={int(frame_idx) + 1:04d}",
                channel_count=plan_channel_count,
                semantic_coverage=_render_semantic_coverage_item(
                    semantic_coverage, plan, int(frame_idx), str(item_key),
                ),
            )
        )
    return tuple(rendered)


@runtime_telemetry_phase('pta.publish.validate')
def _validate_gpu_policy_batch(
    *, runtime, batch_images, batch_masks, candidates, output_size,
    channel_kind, channel_count=None,
):
    """Validate cheap shape/ownership metadata before asynchronous snapshots."""
    torch = runtime["torch"]
    expected = len(candidates)
    if not bool(getattr(batch_images, "is_cuda", False)) or not bool(getattr(batch_masks, "is_cuda", False)):
        raise TypeError("GPU policy outputs must remain CUDA tensors")
    if getattr(batch_images, "dtype", None) != torch.uint8 or getattr(batch_masks, "dtype", None) != torch.uint8:
        raise TypeError("GPU policy outputs must be torch.uint8")
    expected_device = torch.device(f"cuda:{int(runtime['device_id'])}")
    image_device = torch.device(getattr(batch_images, "device", None))
    mask_device = torch.device(getattr(batch_masks, "device", None))
    if image_device != expected_device or mask_device != expected_device:
        raise ValueError(
            "GPU policy outputs must remain on their assigned device: "
            f"expected {expected_device}, got images={image_device}, masks={mask_device}"
        )
    if int(batch_images.ndim) != 4 or int(batch_images.shape[0]) != expected:
        raise ValueError(f"GPU image batch must be NCHW with N={expected}, got {tuple(batch_images.shape)}")
    expected_h, expected_w = int(output_size[0]), int(output_size[1])
    expected_channels = int(
        channel_count
        if channel_count is not None
        else (1 if str(channel_kind) == "gray" else 3)
    )
    if str(channel_kind) == "gray" and expected_channels != 1:
        raise ValueError(f"Gray GPU output requires one channel, got {expected_channels}")
    if str(channel_kind) == "rgb" and expected_channels != 3:
        raise ValueError(f"RGB GPU output requires three channels, got {expected_channels}")
    if str(channel_kind) == "custom" and expected_channels < 1:
        raise ValueError("Custom GPU output requires at least one channel")
    expected_image_shape = (expected, expected_channels, expected_h, expected_w)
    if tuple(int(x) for x in batch_images.shape) != expected_image_shape:
        raise ValueError(
            "GPU image batch has the wrong channel/spatial shape: "
            f"expected {expected_image_shape}, got {tuple(batch_images.shape)}"
        )
    if int(batch_masks.ndim) == 4 and int(batch_masks.shape[1]) == 1:
        batch_masks = batch_masks[:, 0]
    if int(batch_masks.ndim) != 3 or int(batch_masks.shape[0]) != expected:
        raise ValueError(f"GPU mask batch must be NHW with N={expected}, got {tuple(batch_masks.shape)}")
    expected_mask_shape = (expected, expected_h, expected_w)
    if tuple(int(x) for x in batch_masks.shape) != expected_mask_shape:
        raise ValueError(
            "GPU mask batch has the wrong spatial shape: "
            f"expected {expected_mask_shape}, got {tuple(batch_masks.shape)}"
        )

    return batch_masks


def _gpu_mask_bounds(torch, masks):
    """Return each NHW mask's inclusive [y0, y1, x0, x1]; empty masks have y1 = x1 = -1."""
    bounds = []
    for flags in (masks.any(dim=2), masks.any(dim=1)):
        length = int(flags.shape[1])
        bounds.append(length - (flags * torch.arange(length, 0, -1, device=flags.device)).amax(dim=1))
        bounds.append((flags * torch.arange(1, length + 1, device=flags.device)).amax(dim=1) - 1)
    return torch.stack(bounds, dim=1)


def _download_gpu_mask_windows(torch, masks, windows):
    """Pack (index, y0, y1, x0, x1) windows of NHW masks on device; download once."""
    sizes = [(y1 - y0) * (x1 - x0) for _index, y0, y1, x0, x1 in windows]
    frame_pixels = len(windows) * int(masks.shape[1]) * int(masks.shape[2])
    with runtime_telemetry().span('pta.publish.label_window_download', windows=len(windows),
                                  window_pixels=sum(sizes), frame_pixels=frame_pixels):
        packed = torch.empty(sum(sizes), dtype=masks.dtype, device=masks.device)
        offset = 0
        for (index, y0, y1, x0, x1), size in zip(windows, sizes):
            packed[offset:offset + size].view(y1 - y0, x1 - x0).copy_(masks[index, y0:y1, x0:x1])
            offset += size
        host = packed.to("cpu").numpy()
    crops, offset = [], 0
    for (_index, y0, y1, x0, x1), size in zip(windows, sizes):
        crops.append(host[offset:offset + size].reshape(y1 - y0, x1 - x0))
        offset += size
    return crops


def _publish_gpu_policy_batch(
    *,
    runtime: Mapping[str, object],
    batch_images: object,
    batch_masks: object,
    candidates: Sequence[OutputCandidate],
    output_size: Tuple[int, int],
    channel_kind: str,
    local_warnings: WarningLog,
    channel_count: Optional[int] = None,
    publication: Optional[object] = None,
    semantic_coverage_masks: Optional[object] = None,
    source_mask_nonempty: object,
    private_identity_zeros: bool = False,
) -> Tuple[int, Dict[str, int]]:
    """Validate and publish one flat CUDA policy result batch."""

    global _WORKER_GPU_CODEC_WARNING_EMITTED
    static = _WORKER_STATIC
    torch = runtime["torch"]
    expected = len(candidates)
    if bool(getattr(source_mask_nonempty, "is_cuda", False)):
        source_mask_nonempty = source_mask_nonempty.detach().to("cpu").tolist()
    if len(source_mask_nonempty) != expected:
        raise ValueError("GPU source-mask occupancy must match the candidate batch")
    batch_masks = _validate_gpu_policy_batch(
        runtime=runtime, batch_images=batch_images, batch_masks=batch_masks,
        candidates=candidates, output_size=output_size, channel_kind=channel_kind,
        channel_count=channel_count)

    out_dir: Path = static["out_dir"]  # type: ignore[assignment]
    split_active = bool(static["split_active"])
    image_format = str(static["image_format"])
    save_images = bool(static.get("save_images", True))
    save_labels = bool(static.get("save_labels", True))
    save_binary = bool(static.get("save_binary", False))
    save_semantic = bool(static.get("save_semantic", False))
    # The usual semantic export requests images and masks only. Combine class
    # and ignore ids before download so each plane crosses the bus once, and
    # avoid a full CPU mask conversion in every PNG writer.
    semantic_indices_ready = bool(
        save_semantic and not (save_labels or save_binary)
        and isinstance(batch_masks, getattr(torch, "Tensor", ()))
    )
    with (publication.measure('mask_download') if publication is not None else nullcontext()):
        # A device-side reduction is enough for background/flip decisions. Full
        # masks cross PCIe only when labels or binary masks were requested.
        mask_indices = [
            index for index, candidate in enumerate(candidates)
            if (save_labels or save_binary or save_semantic) and bool(candidate.label_enabled)
            # Known-empty sources already produce empty polygon labels. Keep
            # the output occupancy reduction above to reject synthesized masks,
            # and retain full planes for binary/semantic/coverage contracts.
            and (save_binary or save_semantic or semantic_coverage_masks is not None
                 or bool(source_mask_nonempty[index]))
        ]
        crop_label_masks = bool(mask_indices and not (save_binary or save_semantic)
                                and semantic_coverage_masks is None)
        mask_semantics_required = any(
            bool(candidate.label_enabled) or not bool(candidate.foreground)
            for candidate in candidates
        )
        if mask_semantics_required and not private_identity_zeros:
            decision_masks = batch_masks
            if semantic_coverage_masks is not None:
                coverage_for_decision = semantic_coverage_masks
                if int(coverage_for_decision.ndim) == 4 and int(coverage_for_decision.shape[1]) == 1:
                    coverage_for_decision = coverage_for_decision[:, 0]
                decision_masks = batch_masks * (coverage_for_decision > 0)
            if crop_label_masks:
                with runtime_telemetry().span('pta.publish.mask_bounds'):
                    mask_bounds = _gpu_mask_bounds(torch, decision_masks.detach()).to("cpu").tolist()
                mask_nonempty = [bounds[1] >= 0 for bounds in mask_bounds]
            else:
                with runtime_telemetry().span('pta.publish.mask_occupancy'):
                    mask_nonempty = decision_masks.detach().any(dim=2).any(dim=1).to("cpu").tolist()
        else:
            # Unlabeled candidates carry no mask-dependent keep/drop semantics.
            # Avoid launching a reduction over the expanded zero-mask view.
            mask_nonempty = [False] * expected
        label_indices = [
            index
            for index, candidate in enumerate(candidates)
            if save_labels and bool(candidate.label_enabled)
        ]
        host_label_masks: Dict[int, np.ndarray] = {}
        label_origins: Dict[int, Tuple[int, int]] = {}
        host_semantic_masks: Dict[int, np.ndarray] = {}
        all_masks_selected = len(mask_indices) == expected
        frame_shape = (int(batch_masks.shape[1]), int(batch_masks.shape[2]))
        # Polygon-only exports need just each foreground window. Without
        # coverage the bounds above are those of each validated uint8 label mask.
        if crop_label_masks:
            windows = []
            for index in mask_indices:
                window = yolo_label_window(mask_bounds[index], frame_shape)
                if window is None:
                    host_label_masks[index] = np.zeros((0, 0), np.uint8)
                else:
                    windows.append((index, *window))
            if windows:
                crops = _download_gpu_mask_windows(torch, batch_masks.detach(), windows)
                for (index, y0, _y1, x0, _x1), crop in zip(windows, crops):
                    host_label_masks[index] = crop
                    label_origins[index] = (x0, y0)
        elif mask_indices:
            device_indices = None if all_masks_selected else torch.as_tensor(
                mask_indices,
                device=batch_masks.device,
                dtype=torch.int64,
            )
            selected_masks = (batch_masks if all_masks_selected
                              else batch_masks.index_select(0, device_indices)).detach()
            if not semantic_indices_ready:
                downloaded_masks = selected_masks.to("cpu").numpy()
                host_label_masks = {
                    int(candidate_index): np.ascontiguousarray(downloaded_masks[offset])
                    for offset, candidate_index in enumerate(mask_indices)
                }
            if semantic_indices_ready:
                semantic_device = (selected_masks > 0).to(torch.uint8)
                if semantic_coverage_masks is not None:
                    coverage_masks = semantic_coverage_masks
                    if int(coverage_masks.ndim) == 4 and int(coverage_masks.shape[1]) == 1:
                        coverage_masks = coverage_masks[:, 0]
                    if tuple(int(x) for x in coverage_masks.shape) != tuple(int(x) for x in batch_masks.shape):
                        raise ValueError("GPU semantic coverage batch shape differs from foreground masks")
                    selected_coverage = (coverage_masks if all_masks_selected
                                         else coverage_masks.index_select(0, device_indices))
                    semantic_device.masked_fill_(selected_coverage == 0, 255)
                downloaded_semantics = semantic_device.to("cpu").numpy()
                host_semantic_masks = {
                    int(candidate_index): np.ascontiguousarray(downloaded_semantics[offset])
                    for offset, candidate_index in enumerate(mask_indices)
                }
        host_coverage_masks: Dict[int, np.ndarray] = {}
        if save_semantic and not semantic_indices_ready and semantic_coverage_masks is not None and mask_indices:
            coverage_masks = semantic_coverage_masks
            if int(coverage_masks.ndim) == 4 and int(coverage_masks.shape[1]) == 1:
                coverage_masks = coverage_masks[:, 0]
            if tuple(int(x) for x in coverage_masks.shape) != tuple(int(x) for x in batch_masks.shape):
                raise ValueError("GPU semantic coverage batch shape differs from foreground masks")
            selected_coverage = (coverage_masks if all_masks_selected
                                 else coverage_masks.index_select(0, device_indices))
            selected_coverage = selected_coverage.detach().to("cpu").numpy()
            host_coverage_masks = {
                int(candidate_index): np.ascontiguousarray(selected_coverage[offset])
                for offset, candidate_index in enumerate(mask_indices)
            }
    def labels_for(index):
        candidate = candidates[index]
        if not bool(source_mask_nonempty[index]):
            return []
        mask_for_label = host_label_masks[index]
        if index in host_coverage_masks:
            mask_for_label = np.where(host_coverage_masks[index] > 0, mask_for_label, 0)
        origin = label_origins.get(index)
        return mask_to_yolo_lines(
            mask_for_label, warnings=local_warnings,
            context=f'{candidate.volume_name} {candidate.output_tag} frame {int(candidate.frame_idx) + 1:04d}',
            known_empty=not bool(source_mask_nonempty[index]),
            frame_shape=None if origin is None else frame_shape, origin=origin or (0, 0))

    label_lines_by_index = None
    if publication is not None and label_indices:
        with publication.measure('polygon_labels'):
            # Every item owns a distinct host plane; warning aggregation already
            # uses a lock and deterministic bounded examples. Preserve order.
            label_lines_by_index = dict(zip(label_indices,
                publication.label_executor.map(labels_for, label_indices)))

    keep_indices: List[int] = []
    image_paths: List[Path] = []
    label_payloads: List[Tuple[Path, List[str]]] = []
    binary_payloads: List[Tuple[Path, np.ndarray]] = []
    semantic_payloads: List[Tuple[Path, np.ndarray, Optional[np.ndarray]]] = []
    flips_by_subset: Dict[str, int] = {}
    for local_index, cand in enumerate(candidates):
        is_nonempty = bool(mask_nonempty[local_index])
        if not bool(source_mask_nonempty[local_index]) and is_nonempty:
            raise RuntimeError(
                f"GPU augmentation synthesized a mask for known-background candidate {cand}"
            )
        img_path, lbl_path = candidate_output_paths(
            out_dir,
            cand,
            split_active=split_active,
            image_format=image_format,
        )
        label_lines: Optional[List[str]] = None
        if save_labels and cand.label_enabled and lbl_path is not None:
            label_lines = (label_lines_by_index[local_index] if label_lines_by_index is not None
                           else labels_for(local_index))
            if (int(cand.augmentation_index) > 0 and bool(cand.foreground)
                    and not label_lines and not (save_semantic and is_nonempty)):
                local_warnings.add(
                    "augmented_foreground_flip_dropped",
                    f"{cand.volume_name}/{cand.output_tag}/frame={int(cand.frame_idx) + 1:04d}/tag={cand.augmentation_tag}",
                )
                subset_key = cand.split_subset or "all"
                flips_by_subset[subset_key] = int(flips_by_subset.get(subset_key, 0)) + 1
                continue
        elif (
            int(cand.augmentation_index) > 0
            and bool(cand.foreground)
            and bool(cand.label_enabled)
            and not is_nonempty
        ):
            local_warnings.add(
                "augmented_foreground_flip_dropped",
                f"{cand.volume_name}/{cand.output_tag}/frame={int(cand.frame_idx) + 1:04d}/tag={cand.augmentation_tag}",
            )
            subset_key = cand.split_subset or "all"
            flips_by_subset[subset_key] = int(flips_by_subset.get(subset_key, 0)) + 1
            continue
        keep_indices.append(int(local_index))
        if save_images:
            image_paths.append(img_path)
        if save_labels and label_lines is not None and lbl_path is not None:
            label_payloads.append((lbl_path, label_lines))
        if save_binary and cand.label_enabled:
            binary_payloads.append((
                candidate_binary_output_path(out_dir, cand, split_active=split_active),
                host_label_masks[local_index],
            ))
        if save_semantic and cand.label_enabled:
            semantic_payloads.append((
                candidate_semantic_output_path(out_dir, cand, split_active=split_active),
                (host_semantic_masks if semantic_indices_ready else host_label_masks)[local_index],
                None if semantic_indices_ready else host_coverage_masks.get(local_index),
            ))

    fallback_note = None
    metadata_with_images = bool(publication is not None and save_images and keep_indices
        and parse_output_image_format(image_format) == 'jpg'
        and str(static['jpeg_encode_backend']) == 'nvjpeg'
        and runtime.get('encoder') is not None and runtime.get('nvimgcodec') is not None)
    if save_images and keep_indices:
        fallback_note = _write_gpu_image_batch(
            runtime=runtime,
            images_nchw=batch_images,
            indices=keep_indices,
            paths=image_paths,
            channel_kind=str(channel_kind),
            image_format=image_format,
            png_compression=int(static["png_compression"]),
            jpeg_quality=int(static["jpeg_quality"]),
            publication=publication,
            deferred_label_payloads=label_payloads if metadata_with_images else (),
            deferred_semantic_payloads=semantic_payloads if metadata_with_images else (),
            semantic_indices_ready=semantic_indices_ready,
        )
    if fallback_note and not _WORKER_GPU_CODEC_WARNING_EMITTED:
        local_warnings.add(
            (
                "nvtiff_encode_fallback_to_opencv"
                if parse_output_image_format(image_format) == "tif"
                and str(channel_kind) == "custom"
                else "nvjpeg_encode_fallback_to_opencv"
            ),
            fallback_note,
        )
        _WORKER_GPU_CODEC_WARNING_EMITTED = True
    if publication is None:
        _publish_label_payloads(label_payloads)
    elif label_payloads and not metadata_with_images:
        publication.submit_host(_label_payload_bytes(label_payloads),
            lambda: _publish_label_payloads(label_payloads, publication.file_executor))
    if binary_payloads:
        if publication is None:
            publish_binary_mask_payloads(binary_payloads)
        else:
            publication.submit_host(sum(mask.nbytes for _path, mask in binary_payloads),
                lambda: publish_binary_mask_payloads(binary_payloads))
    if semantic_payloads and not metadata_with_images:
        def publish_semantics() -> None:
            with (publication.measure('semantic_png_write') if publication is not None else nullcontext()):
                publish_semantic_mask_payloads(
                    semantic_payloads,
                    executor=(publication.file_executor if publication is not None else None),
                    class_indices_ready=semantic_indices_ready,
                )
        if publication is None:
            publish_semantics()
        else:
            publication.submit_host(
                sum(mask.nbytes + (0 if known is None else known.nbytes)
                    for _path, mask, known in semantic_payloads),
                publish_semantics,
            )
    return len(keep_indices), flips_by_subset


def execute_gpu_frame_batch_task(
    volume: np.ndarray,
    mask: np.ndarray,
    plans: Sequence[RenderPlan],
    task: GpuFrameBatchTask,
    semantic_coverage: Optional[np.ndarray] = None,
) -> Tuple[int, Dict[str, int], Dict[str, int], Dict[str, List[str]], DeferredForegroundCounts]:
    """Overlap bounded CPU frame rendering with memory-safe GPU policy calls."""

    global _WORKER_GPU_BATCH_CAP_WARNING_EMITTED
    deferred_candidates = _deferred_task_candidates(task)
    runtime = _gpu_runtime_for_worker()
    if isinstance(runtime, dict):
        runtime["azimuthal_texture_required"] = any(
            plan.view.shared_view is not None
            and shared_geometry.is_azimuthal_view(plan.view.shared_view)
            for plan in plans
        )
    policy = runtime["policy"]
    if semantic_coverage is not None:
        _require_gpu_semantic_coverage_contract(policy, semantic_coverage)
    apply_batch_many = getattr(policy, "apply_batch_many", None)
    extra_masks_capable = getattr(policy, "supports_extra_masks", False) is True
    if not callable(apply_batch_many):
        written = 0
        flips_by_subset: Dict[str, int] = {}
        warnings = WarningLog()
        warnings.add(
            "gpu_policy_single_source_fallback",
            "External GPU policy has no apply_batch_many(); device batches cannot span source items",
        )
        for frame_task in task.frames:
            part_written, part_flips, counts, examples, _classification = execute_gpu_render_task(
                volume,
                mask,
                plans,
                frame_task,
                semantic_coverage,
            )
            written += int(part_written)
            for subset, count in part_flips.items():
                flips_by_subset[subset] = int(flips_by_subset.get(subset, 0)) + int(count)
            _merge_worker_warning_payload(warnings, counts, examples)
        return (
            written,
            flips_by_subset,
            {str(key): int(count) for key, count in warnings.counts.items()},
            {str(key): [str(x) for x in values] for key, values in warnings.examples.items()},
            _deferred_foreground_counts(deferred_candidates),
        )

    local_warnings = WarningLog()
    codec_error = str(runtime.get("codec_error") or "")
    if codec_error:
        local_warnings.add("nvjpeg_encode_fallback_to_opencv", codec_error)
    total_written = 0
    total_flips: Dict[str, int] = {}
    requested_batch_size = max(1, int(_WORKER_STATIC["gpu_batch_size"]))

    from .pta_gpu_publication import publication_resources
    resources = publication_resources(runtime,
        cpu_threads=int(_WORKER_STATIC.get('gpu_render_threads', 1)))
    publication = None

    def merge_published(result):
        nonlocal total_written
        batch_written, batch_flips = result
        total_written += int(batch_written)
        for subset, count in batch_flips.items():
            total_flips[subset] = int(total_flips.get(subset, 0)) + int(count)

    def _consume_rendered_work(
        work: Sequence[_GpuItemWork], *, candidate_limit: int,
    ) -> None:
        global _WORKER_GPU_BATCH_CAP_WARNING_EMITTED
        nonlocal total_written
        source_occupancy = _resolve_gpu_source_foregrounds(runtime, work)
        effective_batch_size = candidate_limit
        if (
            effective_batch_size < requested_batch_size
            and not _WORKER_GPU_BATCH_CAP_WARNING_EMITTED
        ):
            local_warnings.add(
                "gpu_batch_size_vram_capped",
                f"requested={requested_batch_size}, effective={effective_batch_size}",
            )
            _WORKER_GPU_BATCH_CAP_WARNING_EMITTED = True

        for initial_batch in _gpu_multi_source_work_batches(
            work,
            candidate_limit=effective_batch_size,
        ):
            pending_batches: List[Tuple[_GpuItemWork, ...]] = [tuple(initial_batch)]
            while pending_batches:
                batch = pending_batches.pop(0)
                flat_candidates = tuple(
                    candidate
                    for item in batch
                    for candidate in item.candidates
                )
                if any(
                    int(candidate.augmentation_index) > 0
                    and (candidate.augmentation_seed is None or not candidate.augmentation_tag)
                    for candidate in flat_candidates
                ):
                    raise RuntimeError("GPU augmented candidate is missing its seed or tag")
                seeds = tuple(
                    tuple(
                        None
                        if int(candidate.augmentation_index) == 0
                        else int(candidate.augmentation_seed)  # type: ignore[arg-type]
                        for candidate in item.candidates
                    )
                    for item in batch
                )
                identity = _gpu_identity_fast_path_eligible(batch, seeds)
                private_identity_zeros = identity and not any(
                    bool(candidate.label_enabled) for candidate in flat_candidates)
                pixels = len(flat_candidates) * int(batch[0].output_size[0]) * int(batch[0].output_size[1])
                mask_bytes = 1 if private_identity_zeros else 2 * pixels
                batch_bytes = 2 * pixels * int(batch[0].channel_count) + mask_bytes
                if not private_identity_zeros and any(
                    getattr(item, "semantic_coverage", None) is not None for item in batch
                ):
                    batch_bytes += mask_bytes
                admission = publication.reserve(batch_bytes) if publication is not None else nullcontext()
                with admission as reservation:
                    result = semantic_coverage_masks = _coverage_images = coverage_batch = None
                    coverage_warped = False
                    try:
                        with (resources.measure('policy_call_wall') if resources is not None else nullcontext()):
                            _wait_for_gpu_work_ready(runtime, batch)
                            if private_identity_zeros:
                                source_mask_nonempty = (False,) * len(flat_candidates)
                            else:
                                source_mask_nonempty = _gpu_source_mask_nonempty(
                                    runtime, batch, include_coverage=bool(_WORKER_STATIC.get("save_semantic", False)),
                                    known_support=source_occupancy,
                                )
                            if not private_identity_zeros and bool(_WORKER_STATIC.get("save_semantic", False)) and any(
                                item.semantic_coverage is not None for item in batch
                            ):
                                coverage_batch = tuple(replace(
                                    item,
                                    mask=(item.semantic_coverage if item.semantic_coverage is not None
                                          else (
                                              runtime["torch"].ones_like(item.mask)
                                              if bool(getattr(item.mask, "is_cuda", False))
                                              else np.ones_like(item.mask, dtype=np.uint8)
                                          )),
                                ) for item in batch)
                            if identity:
                                result = _apply_gpu_identity_batch_many(runtime, batch)
                                if coverage_batch is not None:
                                    _, semantic_coverage_masks = _apply_gpu_identity_batch_many(
                                        runtime, coverage_batch, include_images=False,
                                    )
                            else:
                                policy_images, zero_copy_cuda_sources = _gpu_policy_source_images(
                                    policy,
                                    batch,
                                )
                                if (
                                    any(bool(getattr(item.image, "is_cuda", False)) for item in batch)
                                    and not zero_copy_cuda_sources
                                    and not bool(runtime.get("cuda_source_policy_fallback_announced"))
                                ):
                                    local_warnings.add(
                                        "gpu_policy_cuda_source_fallback",
                                        "policy/source capabilities require host staging; projected images cross CUDA->CPU->CUDA",
                                    )
                                    if isinstance(runtime, dict):
                                        runtime["cuda_source_policy_fallback_announced"] = True
                                extra_policy_masks = {}
                                if coverage_batch is not None and extra_masks_capable:
                                    # One call warps coverage with the images' sampled geometry.
                                    extra_policy_masks["extra_masks"] = _gpu_policy_source_masks(
                                        policy, coverage_batch, cuda_images=zero_copy_cuda_sources,
                                    )
                                    coverage_warped = True
                                result = apply_batch_many(
                                    images=policy_images,
                                    masks=_gpu_policy_source_masks(
                                        policy, batch, cuda_images=zero_copy_cuda_sources,
                                    ),
                                    seeds=seeds,
                                    output_size=batch[0].output_size,
                                    **extra_policy_masks,
                                )
                                if coverage_batch is not None and not coverage_warped:
                                    _coverage_images, semantic_coverage_masks = apply_batch_many(
                                        images=policy_images,
                                        masks=_gpu_policy_source_masks(
                                            policy, coverage_batch,
                                            cuda_images=zero_copy_cuda_sources,
                                        ),
                                        seeds=seeds,
                                        output_size=batch[0].output_size,
                                    )
                                    if not bool(runtime["torch"].equal(result[0], _coverage_images)):
                                        raise RuntimeError(
                                            "GPU policy changed image geometry when semantic coverage replaced "
                                            "the foreground mask. Forced partial semantic export requires "
                                            "mask-independent GPU geometry."
                                        )
                                    _coverage_images = None
                    except Exception as exc:
                        if _is_cuda_out_of_memory(exc) and len(flat_candidates) > 1:
                            # Release a successful first pass before retrying failed coverage work.
                            result = semantic_coverage_masks = _coverage_images = coverage_batch = None
                            try:
                                runtime["torch"].cuda.empty_cache()
                            except Exception:
                                pass
                            left, right = _split_gpu_work_batch(batch)
                            pending_batches[0:0] = [left, right]
                            local_warnings.add(
                                "gpu_batch_oom_reduced",
                                f"failed_candidates={len(flat_candidates)}, retry_candidates="
                                f"{sum(len(item.candidates) for item in left)}/"
                                f"{sum(len(item.candidates) for item in right)}",
                            )
                            continue
                        contexts = ", ".join(item.context for item in batch[:3])
                        raise RuntimeError(
                            f"GPU multi-source policy failed for {len(batch)} item(s) "
                            f"({contexts}): {type(exc).__name__}: {exc}"
                        ) from exc
                    if coverage_warped:
                        if not isinstance(result, (tuple, list)) or len(result) != 3:
                            raise TypeError(
                                "GPU policy declaring supports_extra_masks must return "
                                "(images_nchw, masks_nhw, extra_masks_nhw) when extra_masks is given"
                            )
                        semantic_coverage_masks = result[2]
                        result = (result[0], result[1])
                    if not isinstance(result, (tuple, list)) or len(result) != 2:
                        raise TypeError("GPU policy apply_batch_many() must return (images_nchw, masks_nhw)")
                    publish_kwargs = dict(
                        runtime=runtime, batch_images=result[0], batch_masks=result[1],
                        candidates=flat_candidates, output_size=batch[0].output_size,
                        channel_kind=batch[0].channel_kind,
                        channel_count=int(batch[0].channel_count), local_warnings=local_warnings,
                        semantic_coverage_masks=semantic_coverage_masks,
                        source_mask_nonempty=source_mask_nonempty)
                    if publication is None:
                        merge_published(_publish_gpu_policy_batch(**publish_kwargs))
                    else:
                        publish_kwargs['batch_masks'] = _validate_gpu_policy_batch(
                            **{key: value for key, value in publish_kwargs.items()
                               if key not in {'local_warnings', 'semantic_coverage_masks', 'source_mask_nonempty'}})
                        if private_identity_zeros:
                            # Neither these private one-byte backings nor their broadcast
                            # views are exposed to the next external policy invocation.
                            publication.submit(reservation, publish_kwargs, private_identity_zeros=True)
                        else:
                            publication.submit(reservation, publish_kwargs)
                    # Do not retain a previous policy result while allocating the
                    # next one. Asynchronous publication owns its snapshots/inputs.
                    del result
                    del publish_kwargs
                    semantic_coverage_masks = coverage_batch = None

    publication_context = (resources.task(_publish_gpu_policy_batch, merge_published)
                           if resources is not None else nullcontext())
    with publication_context as publication:
        render_jobs: List[
            Tuple[RenderPlan, int, Tuple[Tuple[str, Tuple[OutputCandidate, ...]], ...]]
        ] = []
        for frame_task in task.frames:
            plan = plans[int(frame_task.plan_idx)]
            tile_by_tag = {str(tile.tile_tag): tile for tile in plan.tile_layout}
            canvas_group: List[Tuple[str, Tuple[OutputCandidate, ...]]] = []
            for item_key, candidates in frame_task.items:
                if str(item_key) == "full":
                    canvas_group.append((str(item_key), tuple(candidates)))
                    continue
                tile = tile_by_tag[str(item_key)]
                if tile.shared_job is None:
                    canvas_group.append((str(item_key), tuple(candidates)))
                else:
                    render_jobs.append(
                        (plan, int(frame_task.frame_idx), ((str(item_key), tuple(candidates)),))
                    )
            if canvas_group:
                render_jobs.append((plan, int(frame_task.frame_idx), tuple(canvas_group)))

        render_threads = max(1, int(_WORKER_STATIC.get("gpu_render_threads", 1)))
        # Keep at most two render jobs per thread live. A job can produce host
        # or CUDA tensors; completed results stay in this bounded window while
        # policy execution and publication consume earlier work.
        max_in_flight = 2 * render_threads
        next_job = 0
        ready: List[_GpuItemWork] = []
        executor = runtime.get("render_pool")
        if executor is None and render_jobs:
            from multiprocessing.util import Finalize

            executor = ThreadPoolExecutor(max_workers=render_threads, thread_name_prefix="pta-gpu-render")
            runtime["render_pool"] = executor
            runtime["render_pool_finalizer"] = Finalize(None, executor.shutdown, exitpriority=16)
        pending: Dict[Future, int] = {}
        try:
            def _fill_render_window() -> None:
                nonlocal next_job
                while next_job < len(render_jobs) and len(pending) < max_in_flight:
                    plan, frame_idx, items = render_jobs[next_job]
                    future = executor.submit(
                        _render_gpu_item_group,
                        volume,
                        mask,
                        plan,
                        frame_idx,
                        items,
                        runtime,
                        semantic_coverage,
                    )
                    pending[future] = int(next_job)
                    next_job += 1

            _fill_render_window()
            while pending:
                done, _not_done = wait(tuple(pending), return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda item: pending[item]):
                    pending.pop(future)
                    completed_items = tuple(future.result())
                    for item in completed_items:
                        if any(bool(candidate.label_enabled) for candidate in item.candidates):
                            local_warnings.add(
                                "pta_cuda_categorical_items"
                                if bool(getattr(item.mask, "is_cuda", False))
                                else "pta_cpu_categorical_items"
                            )
                    ready.extend(completed_items)
                _fill_render_window()
                effective = _gpu_memory_candidate_limit(
                    runtime,
                    ready,
                    requested_limit=requested_batch_size,
                )
                ready_candidates = sum(len(item.candidates) for item in ready)
                if _should_flush_ready_gpu_work(
                    ready_candidates=ready_candidates,
                    effective_candidate_limit=effective,
                    producer_drained=(next_job >= len(render_jobs) and not pending),
                ):
                    # Keep shape tails for following renders, but retain at most
                    # two device batches plus the bounded producer window.
                    flush_partial = bool(
                        (next_job >= len(render_jobs) and not pending)
                        or ready_candidates >= 2 * effective
                    )
                    retained: List[_GpuItemWork] = []
                    for batch in _gpu_multi_source_work_batches(
                        ready, candidate_limit=effective,
                    ):
                        if flush_partial or sum(len(item.candidates) for item in batch) >= effective:
                            _consume_rendered_work(batch, candidate_limit=effective)
                        else:
                            retained.extend(batch)
                    ready = retained
        finally:
            # The task's source arrays must remain live until every render settles.
            if pending:
                for future in pending:
                    future.cancel()
                wait(tuple(pending))

    if (
        bool(runtime.get("cpr_renderer_announced"))
        and not bool(runtime.get("cpr_renderer_manifest_announced"))
    ):
        local_warnings.add(
            "pta_cuda_cpr_projection_active",
            "Resident CUDA CPR intensity sampler active; ordinary-view source allocation reused",
        )
        if isinstance(runtime, dict):
            runtime["cpr_renderer_manifest_announced"] = True
    if (
        bool(runtime.get("cartesian_renderer_announced"))
        and not bool(runtime.get("cartesian_renderer_manifest_announced"))
    ):
        local_warnings.add(
            "pta_cuda_cartesian_projection_active",
            "TTA resident Cartesian intensity projector active",
        )
        if isinstance(runtime, dict):
            runtime["cartesian_renderer_manifest_announced"] = True
    if (
        bool(runtime.get("spherical_renderer_announced"))
        and not bool(runtime.get("spherical_renderer_manifest_announced"))
    ):
        local_warnings.add(
            'pta_cuda_spherical_projection_active',
            'TTA resident Spherical QSC intensity projector active',
        )
        if isinstance(runtime, dict):
            runtime['spherical_renderer_manifest_announced'] = True
    if (
        bool(runtime.get("radial_renderer_announced"))
        and not bool(runtime.get("radial_renderer_manifest_announced"))
    ):
        local_warnings.add(
            'pta_cuda_radial_projection_active',
            'TTA resident Radial shell intensity projector active',
        )
        if isinstance(runtime, dict):
            runtime['radial_renderer_manifest_announced'] = True
    if (
        bool(runtime.get("azimuthal_renderer_announced"))
        and not bool(runtime.get("azimuthal_renderer_manifest_announced"))
    ):
        local_warnings.add(
            "pta_cuda_azimuthal_projection_active",
            "TTA resident CUDA intensity projector active",
        )
        if isinstance(runtime, dict):
            runtime["azimuthal_renderer_manifest_announced"] = True
    if (
        bool(runtime.get("tilted_renderer_announced"))
        and not bool(runtime.get("tilted_renderer_manifest_announced"))
    ):
        local_warnings.add(
            "pta_cuda_tilted_projection_active",
            "TTA fused Tilted Cartesian intensity projector active",
        )
        if isinstance(runtime, dict):
            runtime["tilted_renderer_manifest_announced"] = True
    return (
        total_written,
        total_flips,
        {str(key): int(count) for key, count in local_warnings.counts.items()},
        {str(key): [str(x) for x in values] for key, values in local_warnings.examples.items()},
        _deferred_foreground_counts(deferred_candidates),
    )


def execute_gpu_render_task(
    volume: np.ndarray,
    mask: np.ndarray,
    plans: Sequence[RenderPlan],
    task: object,
    semantic_coverage: Optional[np.ndarray] = None,
) -> Tuple[int, Dict[str, int], Dict[str, int], Dict[str, List[str]], DeferredForegroundCounts]:
    """Execute one grouped source-frame task on a persistent GPU rank."""
    global _WORKER_GPU_CODEC_WARNING_EMITTED
    if isinstance(task, GpuFrameBatchTask):
        return execute_gpu_frame_batch_task(volume, mask, plans, task, semantic_coverage)
    if not isinstance(task, FrameRenderTask):
        raise RuntimeError(f"Unsupported GPU render task type: {type(task).__name__}")
    deferred_candidates = _deferred_task_candidates(task)
    runtime = _gpu_runtime_for_worker()
    torch = runtime["torch"]
    policy = runtime["policy"]
    if semantic_coverage is not None:
        _require_gpu_semantic_coverage_contract(policy, semantic_coverage)
    static = _WORKER_STATIC
    out_dir: Path = static["out_dir"]  # type: ignore[assignment]
    split_active = bool(static["split_active"])
    image_format = str(static["image_format"])
    png_compression = int(static["png_compression"])
    jpeg_quality = int(static["jpeg_quality"])
    save_images = bool(static.get("save_images", True))
    save_labels = bool(static.get("save_labels", True))
    save_binary = bool(static.get("save_binary", False))
    save_semantic = bool(static.get("save_semantic", False))
    gpu_batch_size = max(1, int(static["gpu_batch_size"]))
    local_warnings = WarningLog()
    codec_error = str(runtime.get("codec_error") or "")
    if codec_error and not _WORKER_GPU_CODEC_WARNING_EMITTED:
        local_warnings.add(
            "nvjpeg_encode_fallback_to_opencv",
            codec_error,
        )
        _WORKER_GPU_CODEC_WARNING_EMITTED = True

    written = 0
    flips_by_subset: Dict[str, int] = {}
    plan = plans[int(task.plan_idx)]
    item_keys = {str(item_key) for item_key, _ in task.items}
    plan = replace(plan, tile_layout=tuple(tile for tile in plan.tile_layout if str(tile.tile_tag) in item_keys))
    source = render_plan_frame_source(
        volume=volume,
        mask=mask,
        plan=plan,
        idx=int(task.frame_idx),
        need_canvas=any(item_key != "full" for item_key, _ in task.items),
        need_full="full" in item_keys,
    )
    for item_key, candidates in task.items:
        item_image, item_mask, output_size = _derive_gpu_item_source(source, plan, str(item_key))
        item_coverage = _render_semantic_coverage_item(
            semantic_coverage, plan, int(task.frame_idx), str(item_key),
        ) if save_semantic else None
        if any(candidate.foreground_deferred for candidate in candidates):
            classification_mask = item_mask
            classification_coverage = item_coverage
            if tuple(item_mask.shape) != tuple(output_size):
                out_h, out_w = output_size
                classification_mask = resize_centered(item_mask, out_w, out_h, cv2.INTER_NEAREST_EXACT)
                if item_coverage is not None:
                    classification_coverage = resize_centered(item_coverage, out_w, out_h, cv2.INTER_NEAREST_EXACT)
            resolve_deferred_foregrounds(candidates, classification_mask, classification_coverage)
        source_nonempty = bool(np.any(item_mask if item_coverage is None
                                     else np.logical_and(item_mask, item_coverage)))
        for chunk_start in range(0, len(candidates), gpu_batch_size):
            chunk = list(candidates[chunk_start:chunk_start + gpu_batch_size])
            seeds: List[Optional[int]] = []
            for cand in chunk:
                if int(cand.augmentation_index) == 0:
                    seeds.append(None)
                elif cand.augmentation_seed is None or not cand.augmentation_tag:
                    raise RuntimeError(f"GPU augmented candidate is missing its seed or tag: {cand}")
                else:
                    seeds.append(int(cand.augmentation_seed))
            try:
                batch_result = policy.apply_batch(
                    image=item_image,
                    mask=item_mask,
                    seeds=seeds,
                    output_size=tuple(int(x) for x in output_size),
                )
                coverage_result = None
                if item_coverage is not None:
                    _coverage_images, coverage_result = policy.apply_batch(
                        image=item_image,
                        mask=item_coverage,
                        seeds=seeds,
                        output_size=tuple(int(x) for x in output_size),
                    )
                    if not bool(torch.equal(batch_result[0], _coverage_images)):
                        raise RuntimeError(
                            "GPU policy changed image geometry when semantic coverage replaced "
                            "the foreground mask. Forced partial semantic export requires "
                            "mask-independent GPU geometry."
                        )
                    _coverage_images = None
            except Exception as exc:
                raise RuntimeError(
                    f"GPU policy failed for {plan.tag}/{item_key}/frame={int(task.frame_idx)+1:04d}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            if not isinstance(batch_result, (tuple, list)) or len(batch_result) != 2:
                raise TypeError("GPU policy apply_batch() must return (images_nchw, masks_nhw)")
            batch_images, batch_masks = batch_result
            if not bool(getattr(batch_images, "is_cuda", False)) or not bool(getattr(batch_masks, "is_cuda", False)):
                raise TypeError("GPU policy outputs must remain CUDA tensors")
            if getattr(batch_images, "dtype", None) != torch.uint8 or getattr(batch_masks, "dtype", None) != torch.uint8:
                raise TypeError("GPU policy outputs must be torch.uint8")
            if int(batch_images.ndim) != 4 or int(batch_images.shape[0]) != len(chunk):
                raise ValueError(f"GPU image batch must be NCHW with N={len(chunk)}, got {tuple(batch_images.shape)}")
            if int(batch_masks.ndim) == 4 and int(batch_masks.shape[1]) == 1:
                batch_masks = batch_masks[:, 0]
            if int(batch_masks.ndim) != 3 or int(batch_masks.shape[0]) != len(chunk):
                raise ValueError(f"GPU mask batch must be NHW with N={len(chunk)}, got {tuple(batch_masks.shape)}")
            if tuple(int(x) for x in batch_images.shape[-2:]) != tuple(int(x) for x in output_size):
                raise ValueError(
                    f"GPU image output size {tuple(batch_images.shape[-2:])} != requested {output_size}"
                )
            if tuple(int(x) for x in batch_masks.shape[-2:]) != tuple(int(x) for x in output_size):
                raise ValueError(
                    f"GPU mask output size {tuple(batch_masks.shape[-2:])} != requested {output_size}"
                )

            host_masks = batch_masks.detach().to("cpu").numpy()
            host_coverage = coverage_result.detach().to("cpu").numpy() if coverage_result is not None else None
            if host_coverage is not None and host_coverage.ndim == 4 and int(host_coverage.shape[1]) == 1:
                host_coverage = host_coverage[:, 0]
            keep_indices: List[int] = []
            image_paths: List[Path] = []
            label_payloads: List[Tuple[Path, List[str]]] = []
            binary_payloads: List[Tuple[Path, np.ndarray]] = []
            semantic_payloads: List[Tuple[Path, np.ndarray, Optional[np.ndarray]]] = []
            for local_index, cand in enumerate(chunk):
                mask_out = np.ascontiguousarray((host_masks[local_index] > 0).astype(np.uint8))
                known_mask_out = (
                    mask_out if host_coverage is None
                    else np.where(host_coverage[local_index] > 0, mask_out, 0)
                )
                if not source_nonempty and np.any(known_mask_out):
                    raise RuntimeError(
                        f"GPU augmentation synthesized a mask for known-background candidate {cand}"
                    )
                img_path, lbl_path = candidate_output_paths(
                    out_dir,
                    cand,
                    split_active=split_active,
                    image_format=image_format,
                )
                label_lines: Optional[List[str]] = None
                if cand.label_enabled and lbl_path is not None and (save_labels or not (save_binary or save_semantic)):
                    label_context = f"{cand.volume_name} {cand.output_tag} frame {int(cand.frame_idx)+1:04d}"
                    label_lines = mask_to_yolo_lines(
                        known_mask_out,
                        warnings=local_warnings,
                        context=label_context,
                        known_empty=not source_nonempty,
                    )
                    if (int(cand.augmentation_index) > 0 and bool(cand.foreground)
                            and not label_lines and not (save_semantic and np.any(known_mask_out))):
                        local_warnings.add(
                            "augmented_foreground_flip_dropped",
                            f"{cand.volume_name}/{cand.output_tag}/frame={int(cand.frame_idx)+1:04d}/tag={cand.augmentation_tag}",
                        )
                        subset_key = cand.split_subset or "all"
                        flips_by_subset[subset_key] = int(flips_by_subset.get(subset_key, 0)) + 1
                        continue
                elif ((save_binary or save_semantic) and cand.label_enabled and int(cand.augmentation_index) > 0
                      and bool(cand.foreground) and not np.any(known_mask_out)):
                    local_warnings.add(
                        "augmented_foreground_flip_dropped",
                        f"{cand.volume_name}/{cand.output_tag}/frame={int(cand.frame_idx)+1:04d}/tag={cand.augmentation_tag}",
                    )
                    subset_key = cand.split_subset or "all"
                    flips_by_subset[subset_key] = int(flips_by_subset.get(subset_key, 0)) + 1
                    continue
                keep_indices.append(int(local_index))
                if save_images:
                    image_paths.append(img_path)
                if save_labels and label_lines is not None and lbl_path is not None:
                    label_payloads.append((lbl_path, label_lines))
                if save_binary and cand.label_enabled:
                    binary_payloads.append((
                        candidate_binary_output_path(out_dir, cand, split_active=split_active), mask_out,
                    ))
                if save_semantic and cand.label_enabled:
                    semantic_payloads.append((
                        candidate_semantic_output_path(out_dir, cand, split_active=split_active),
                        mask_out, None if host_coverage is None else host_coverage[local_index],
                    ))

            fallback_note = None
            if save_images:
                fallback_note = _write_gpu_image_batch(
                    runtime=runtime,
                    images_nchw=batch_images,
                    indices=keep_indices,
                    paths=image_paths,
                    channel_kind=str(chunk[0].channel_kind),
                    image_format=image_format,
                    png_compression=png_compression,
                    jpeg_quality=jpeg_quality,
                )
            if fallback_note and not _WORKER_GPU_CODEC_WARNING_EMITTED:
                local_warnings.add(
                    (
                        "nvtiff_encode_fallback_to_opencv"
                        if parse_output_image_format(image_format) == "tif"
                        and str(chunk[0].channel_kind) == "custom"
                        else "nvjpeg_encode_fallback_to_opencv"
                    ),
                    fallback_note,
                )
                _WORKER_GPU_CODEC_WARNING_EMITTED = True
            for lbl_path, label_lines in label_payloads:
                write_yolo_lines(label_lines, lbl_path)
            publish_binary_mask_payloads(binary_payloads)
            for semantic_path, foreground, known in semantic_payloads:
                write_semantic_mask(semantic_path, foreground, known)
            written += len(keep_indices)
            # This path publishes synchronously; no device output is needed by the next call.
            batch_result = batch_images = batch_masks = coverage_result = None

    warn_counts = {str(key): int(count) for key, count in local_warnings.counts.items()}
    warn_examples = {str(key): [str(x) for x in examples] for key, examples in local_warnings.examples.items()}
    return written, flips_by_subset, warn_counts, warn_examples, _deferred_foreground_counts(deferred_candidates)


@runtime_telemetry_phase('pta.worker.task')
def execute_render_task(volume: np.ndarray, mask: np.ndarray, plans: Sequence[RenderPlan], task: object, semantic_coverage: Optional[np.ndarray] = None) -> Tuple[int, Dict[str, int], Dict[str, int], Dict[str, List[str]], DeferredForegroundCounts]:
    """Execute one source-frame task.

    Runs inside a persistent spawned process worker (normal), a GPU-policy
    owner (forked where available, else spawned), or a thread; run-constant
    state comes from _WORKER_STATIC.  Returns the written count, flip-dropped
    counts keyed by split subset (for the realized-cap trim), and the worker-local warning
    payload for the parent to merge.
    """
    static = _WORKER_STATIC
    if isinstance(static.get("augmentation"), LoadedGpuAugmentation):
        return execute_gpu_render_task(volume, mask, plans, task, semantic_coverage)
    deferred_candidates = _deferred_task_candidates(task)
    augmentation: Optional[OfflineAugmentation] = static["augmentation"]  # type: ignore[assignment]
    out_dir: Path = static["out_dir"]  # type: ignore[assignment]
    split_active = bool(static["split_active"])
    image_format = str(static["image_format"])
    png_compression = int(static["png_compression"])
    jpeg_quality = int(static["jpeg_quality"])
    local_warnings = WarningLog()
    written = 0
    flips_by_subset: Dict[str, int] = {}

    def _write_versions(
        candidates: Sequence[OutputCandidate],
        item_image: Optional[np.ndarray],
        item_mask: np.ndarray,
        item_coverage: Optional[np.ndarray],
    ) -> None:
        nonlocal written
        resolve_deferred_foregrounds(candidates, item_mask, item_coverage)
        # Item arrays are task-local (warp/resize outputs), so replays reuse
        # them directly under the single-private-copy contract.
        for cand in candidates:
            outcome = write_selected_candidate_version(
                cand=cand,
                image=item_image,
                mask=item_mask,
                out_dir=out_dir,
                split_active=split_active,
                image_format=image_format,
                png_compression=png_compression,
                jpeg_quality=jpeg_quality,
                warnings=local_warnings,
                augmentation=augmentation if isinstance(augmentation, LoadedAugmentation) else None,
                inputs_are_private=True,
                save_images=bool(static.get("save_images", True)),
                save_labels=bool(static.get("save_labels", True)),
                save_binary=bool(static.get("save_binary", False)),
                save_semantic=bool(static.get("save_semantic", False)),
                semantic_coverage=item_coverage,
            )
            if outcome == "written":
                written += 1
            else:
                subset_key = cand.split_subset or "all"
                flips_by_subset[subset_key] = int(flips_by_subset.get(subset_key, 0)) + 1

    if isinstance(task, FrameRenderTask):
        plan = plans[int(task.plan_idx)]
        item_keys = {str(item_key) for item_key, _ in task.items}
        plan = replace(plan, tile_layout=tuple(tile for tile in plan.tile_layout if str(tile.tile_tag) in item_keys))
        # CPU augmentation policies can use intensity to transform masks even
        # when image publication is disabled. Identity versions consume only masks.
        need_image = bool(static.get("save_images", True)) or any(
            int(candidate.augmentation_index) > 0 for _, candidates in task.items for candidate in candidates
        )
        source = render_plan_frame_source(
            volume=volume, mask=mask, plan=plan, idx=int(task.frame_idx), need_image=need_image,
            need_canvas=any(item_key != "full" for item_key, _ in task.items),
            need_full="full" in item_keys,
        )
        for item_key, candidates in task.items:
            item_image, item_mask = _derive_item_arrays(source, plan, str(item_key), need_image=need_image)
            if str(item_key) == "full":
                item_plan = plan.canonical_plan
            else:
                item_plan = next(
                    (
                        tile.canonical_plan
                        for tile in plan.tile_layout
                        if str(tile.tile_tag) == str(item_key)
                    ),
                    None,
                )
            if plan.view.shared_view is not None and item_plan is None:
                raise RuntimeError(
                    f"shared PTA item {plan.tag}/{item_key} has no canonical RasterPlan"
                )
            item_coverage = _render_semantic_coverage_item(
                semantic_coverage, plan, int(task.frame_idx), str(item_key),
            ) if bool(static.get("save_semantic", False)) else None
            _write_versions(candidates, item_image, item_mask, item_coverage)
    else:
        raise RuntimeError(f"Unknown render task type: {type(task).__name__}")

    warn_counts = {str(key): int(count) for key, count in local_warnings.counts.items()}
    warn_examples = {str(key): [str(x) for x in examples] for key, examples in local_warnings.examples.items()}
    return written, flips_by_subset, warn_counts, warn_examples, _deferred_foreground_counts(deferred_candidates)


# Worker-side caches for the process backend: per-phase metadata and
# per-generation volume/mask attachments.  A worker can legitimately hold two
# generations at once (pipelined volume k drains while volume k+1 renders),
# so eviction keeps the newest two.
_WORKER_PAYLOAD_CACHE: Dict[str, Dict[str, object]] = {}
_WORKER_GEN_CACHE: Dict[int, Dict[str, object]] = {}
_WORKER_VOLUME_IDENTITY_BY_POINTER: Dict[int, str] = {}
_WORKER_NATIVE_INTENSITY_BY_POINTER: Dict[int, Tuple[np.ndarray, int]] = {}
_WORKER_MAPPING_FENCE: Optional[WorkerMappingFence] = None
_WORKER_MAPPING_RANK = -1
_WORKER_TASK_LOCK = threading.Lock()


def _retire_worker_generations(cutoff: int) -> int:
    """Release the source only after all CPU and device readers have settled."""
    runtime = _WORKER_GPU_RUNTIME
    device_source = runtime.get("gpu_volume_task_key") if runtime is not None else None
    if device_source is not None and 0 <= device_source[0] <= cutoff:
        _prepare_gpu_volume_task(runtime, identity=None, generation=-1)
    for gen in [gen for gen in _WORKER_GEN_CACHE if gen <= cutoff]:
        state = _WORKER_GEN_CACHE.pop(gen)
        pointer = int(state["volume"].__array_interface__["data"][0])
        _WORKER_NATIVE_INTENSITY_BY_POINTER.pop(pointer, None)
        _WORKER_VOLUME_IDENTITY_BY_POINTER.pop(pointer, None)
        mappings = state.pop("shms")
        state.clear()
        for mapping in mappings:
            mapping.close()
    for name in [name for name, payload in _WORKER_PAYLOAD_CACHE.items() if payload["gen"] <= cutoff]:
        del _WORKER_PAYLOAD_CACHE[name]
    return min(_WORKER_GEN_CACHE, default=-1)


def _process_mapping_reader(task):
    @wraps(task)
    def guarded(*args, **kwargs):
        with _WORKER_TASK_LOCK:
            return task(*args, **kwargs)
    return guarded


def _native_intensity_payload(prep: PreparedRenderVolume) -> Dict[str, object]:
    """Keep logical CPU fallback while optionally uploading the smaller native T."""
    if not env_flag('YOLO_TTA_PTA_GPU_NATIVE_T', False):
        return {}
    native = getattr(prep.src, 'volume', None)
    block = getattr(prep.src, 'volume_block', None)
    logical = prep.volume_for_render
    if (block is None or not isinstance(native, np.ndarray) or native.dtype != np.uint8
            or native.ndim != 3 or not native.flags.c_contiguous
            or logical.ndim != 3 or native.shape[1:] != logical.shape[1:]
            or native.shape[0] >= logical.shape[0]):
        return {}
    return {'native_intensity_shm': block.name,
            'native_intensity_shape': tuple(int(x) for x in native.shape)}


def _worker_load_payload(payload_name: str, payload_nbytes: int) -> Dict[str, object]:
    cached = _WORKER_PAYLOAD_CACHE.get(payload_name)
    if cached is not None:
        return cached
    # Serialized process tasks are the only readers. One installed plan per
    # rank suffices even when classification and rendering share a generation.
    _WORKER_PAYLOAD_CACHE.clear()
    shm = _attach_shm_untracked(payload_name)
    try:
        with runtime_telemetry().span('pta.worker.phase_payload_unpickle'):
            with shm.buf[:int(payload_nbytes)] as serialized:
                payload: Dict[str, object] = pickle.loads(serialized)
    finally:
        try:
            shm.close()
        except Exception:
            pass
    _WORKER_PAYLOAD_CACHE[payload_name] = payload
    return payload


def _worker_volume_arrays(payload: Mapping[str, object]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    gen = int(payload["gen"])  # type: ignore[arg-type]
    state = _WORKER_GEN_CACHE.get(gen)
    if state is None:
        volume_shm = _attach_shm_untracked(str(payload["volume_shm"]))
        mask_shm = (_attach_shm_untracked(str(payload["mask_shm"]))
                    if payload["mask_shm"] is not None else None)
        volume = np.ndarray(tuple(int(x) for x in payload["volume_shape"]), dtype=np.uint8, buffer=volume_shm.buf)  # type: ignore[arg-type]
        mask_shape = tuple(int(x) for x in payload["mask_shape"])
        mask = (np.ndarray(mask_shape, dtype=np.uint8, buffer=mask_shm.buf)
                if mask_shm is not None else np.broadcast_to(np.uint8(0), mask_shape))
        coverage_shm = (
            _attach_shm_untracked(str(payload["semantic_coverage_shm"]))
            if payload.get("semantic_coverage_shm") is not None else None
        )
        coverage = (
            np.ndarray(tuple(int(x) for x in payload["semantic_coverage_shape"]), dtype=np.uint8, buffer=coverage_shm.buf)
            if coverage_shm is not None else None
        )
        native_shm = (_attach_shm_untracked(str(payload['native_intensity_shm']))
                      if payload.get('native_intensity_shm') is not None else None)
        native_volume = (np.ndarray(tuple(payload['native_intensity_shape']), dtype=np.uint8,
                                    buffer=native_shm.buf) if native_shm is not None else None)
        state = {"volume": volume, "mask": mask, "semantic_coverage": coverage,
                 "native_intensity": native_volume,
                 "shms": [shm for shm in (volume_shm, mask_shm, coverage_shm, native_shm) if shm is not None]}
        if native_volume is not None:
            _WORKER_NATIVE_INTENSITY_BY_POINTER[int(volume.__array_interface__['data'][0])] = (
                native_volume, int(volume.shape[0]))
        _WORKER_VOLUME_IDENTITY_BY_POINTER[
            int(volume.__array_interface__["data"][0])
        ] = f"shm:{payload['volume_shm']}"
        _WORKER_GEN_CACHE[gen] = state
        # Production process tasks already fenced the previous CUDA source on
        # entry. Direct array-only callers retain the historical two-entry cache.
        cutoff = gen - (1 if _WORKER_MAPPING_FENCE is not None else 2)
        oldest = _retire_worker_generations(cutoff)
        if _WORKER_MAPPING_FENCE is not None:
            _WORKER_MAPPING_FENCE.mapped(_WORKER_MAPPING_RANK, oldest)
    return state["volume"], state["mask"], state["semantic_coverage"]  # type: ignore[return-value]


def _execute_traced_render_task(payload, task, volume, mask, semantic_coverage):
    fields = {"generation": int(payload.get("gen", -1)), "stem": str(payload.get("stem", ""))}
    runtime_trace_event('pta.worker_task_start', **fields)
    try:
        result = execute_render_task(volume, mask, payload["plans"], task, semantic_coverage)
    except BaseException as exc:
        runtime_trace_event('pta.worker_task_end', **fields, status='error', error_type=type(exc).__name__)
        raise
    runtime_trace_event('pta.worker_task_end', **fields, status='complete')
    return result


def _raise_if_worker_initializer_failed() -> None:
    if _WORKER_INITIALIZER_ERROR is not None:
        raise RuntimeError(
            f"PTA render worker initializer failed in process {os.getpid()}:\n"
            f"{_WORKER_INITIALIZER_ERROR}"
        )


@_process_mapping_reader
def _render_task_entry(job: Tuple[str, int, object]) -> Tuple[int, Dict[str, int], Dict[str, int], Dict[str, List[str]], DeferredForegroundCounts]:
    """Process-pool entry: resolve shared-memory payload + volume, run the task."""
    _raise_if_worker_initializer_failed()
    payload_name, payload_nbytes, task = (str(job[0]), int(job[1]), job[2])
    payload = _worker_load_payload(payload_name, payload_nbytes)
    _prepare_gpu_payload_task(payload)
    volume, mask, semantic_coverage = _worker_volume_arrays(payload)
    return _execute_traced_render_task(payload, task, volume, mask, semantic_coverage)


@_process_mapping_reader
def _classification_task_entry(job: Tuple[str, int, object]):
    from .pta_gpu_classification import classify_task

    _raise_if_worker_initializer_failed()
    payload_name, payload_nbytes, task = str(job[0]), int(job[1]), job[2]
    payload = _worker_load_payload(payload_name, payload_nbytes)
    _prepare_gpu_payload_task(payload, wait_prestage=False)
    volume, mask, coverage = _worker_volume_arrays(payload)
    volume_identity = _WORKER_VOLUME_IDENTITY_BY_POINTER[int(volume.__array_interface__['data'][0])]
    identity = f"{volume_identity}:mask:{int(mask.__array_interface__['data'][0])}"
    runtime = _gpu_runtime_for_worker()
    result = classify_task(runtime, mask, payload['plans'],
                           task, identity=identity, coverage=coverage)
    try:
        _maybe_prestage_render_intensity(runtime, payload['plans'], volume)
    except Exception as exc:
        # Optional overlap: the first render task still uploads, as before.
        runtime_telemetry().fallback('pta.worker.intensity_prestage', exc)
    return result


def _render_task_entry_thread(payload: Mapping[str, object], task_idx: int) -> Tuple[int, Dict[str, int], Dict[str, int], Dict[str, List[str]], DeferredForegroundCounts]:
    """Thread-backend entry: the payload holds direct array references."""
    tasks: Sequence[object] = payload["tasks"]  # type: ignore[assignment]
    return _execute_traced_render_task(payload, tasks[int(task_idx)], payload["volume"], payload["mask"], payload.get("semantic_coverage"))


def _merge_worker_warning_payload(target: WarningLog, counts: Mapping[str, int], examples: Mapping[str, Sequence[str]]) -> None:
    with target.lock:
        for key, count in counts.items():
            target.counts[str(key)] += int(count)
        for key, exs in examples.items():
            _retain_deterministic_warning_examples(
                target.examples[str(key)], exs,
            )


def resolve_render_backend(requested: str) -> str:
    req = str(requested or "auto").strip().lower()
    if req not in {"auto", "process", "thread"}:
        raise ValueError("--worker_backend must be one of: auto, process, thread")
    if req == "thread":
        return "thread"
    try:
        multiprocessing.get_context("spawn")
    except Exception as exc:
        if req == "process":
            raise RuntimeError(
                "--worker_backend process requires multiprocessing spawn support"
            ) from exc
        return "thread"
    else:
        return "process"


def gpu_fork_render_backend_available() -> bool:
    """Whether PTA GPU-policy owners can use the preferred fork start method."""

    if not hasattr(os, "fork"):
        return False
    try:
        multiprocessing.get_context("fork")
    except Exception:
        return False
    return True


@dataclass
class RenderPhaseHandle:
    """One installed phase: its task list plus the pool-visible payload."""
    payload_name: str
    payload_nbytes: int
    payload_block: Optional[SharedBlock]
    tasks: Sequence[object]
    payload: Optional[Dict[str, object]]  # thread backend: direct reference


class _PhasePayloadWriter:
    """Count protocol-5 bytes or write the same stream into an admitted block."""

    def __init__(self, destination=None):
        self.destination = destination
        self.size = 0

    def write(self, data):
        with memoryview(data).cast("B") as view:
            end = self.size + len(view)
            if self.destination is not None:
                self.destination[self.size:end] = view
            self.size = end


@dataclass
class VolumeRenderProgress:
    """Parent-side accounting for one volume's single render phase."""
    stem: str
    warnings: WarningLog
    pbar: Optional[tqdm] = None
    pending_a: int = 0
    written: int = 0
    flips_by_subset: Dict[str, int] = field(default_factory=dict)
    foreground_counts: DeferredForegroundCounts = field(default_factory=DeferredForegroundCounts)


class PersistentRenderPool:
    """One render pool for the entire run.

    Normal process rendering uses module-importable ``spawn`` workers, matching
    TTA's process-safety convention and avoiding inherited runtime/thread state.
    The active external GPU augmentation path prefers ``fork`` for its CUDA
    owners where the host supports it and otherwise uses ``spawn``, reloading
    the policy by content hash.  Volumes reach either process path through
    named shared-memory blocks;
    phase metadata travels the same way; bounded tasks arrive individually.
    The thread backend keeps one
    ThreadPoolExecutor and shares parent arrays directly.  Results arrive on a
    queue as (meta, result, exception) tuples so the parent can interleave
    phases of adjacent volumes (G5).
    """

    def __init__(
        self,
        *,
        backend: str,
        workers: int,
        worker_cpu_order: Sequence[int] = (),
        gpu_device_ids: Sequence[int] = (),
        gpu_cpu_sets: Sequence[Sequence[int]] = (),
    ):
        self.backend = str(backend)
        self.workers = max(1, int(workers))
        self.gpu_device_ids = tuple(int(device) for device in gpu_device_ids)
        self.results = RenderResultQueue(self)
        self._pool = None
        self._executor: Optional[ThreadPoolExecutor] = None
        affinity_order = tuple(int(x) for x in worker_cpu_order)
        if self.backend == "process":
            gpu_ids = tuple(int(x) for x in gpu_device_ids)
            gpu_sets = tuple(tuple(int(cpu) for cpu in cpus) for cpus in gpu_cpu_sets)
            if gpu_ids and gpu_fork_render_backend_available():
                process_ctx = multiprocessing.get_context("fork")
                worker_static_payload: Optional[Mapping[str, object]] = None
                self.start_method = "fork"
            else:
                process_ctx = multiprocessing.get_context("spawn")
                worker_static_payload = _spawn_worker_static_payload()
                self.start_method = "spawn"
            self._mapping_fence = WorkerMappingFence(process_ctx, self.workers)
            if os.name == "posix" and sys.version_info < (3, 13):
                # A forked worker must inherit the same tracker even when the
                # first source allocation happens after pool startup.
                from multiprocessing import resource_tracker
                resource_tracker.ensure_running()
            self._pool = process_ctx.Pool(
                processes=self.workers,
                initializer=_render_worker_initializer,
                initargs=(
                    affinity_order,
                    gpu_ids,
                    gpu_sets,
                    worker_static_payload,
                    self._mapping_fence,
                ),
            )
        else:
            self.start_method = "thread"
            self._executor = ThreadPoolExecutor(
                max_workers=self.workers,
                thread_name_prefix="pretrain-render",
                initializer=_render_thread_initializer,
                initargs=(affinity_order,),
            )

    def retire_generation(self, generation: int) -> None:
        if self._pool is not None:
            self._mapping_fence.retire_through(generation, lambda: {
                worker.pid for worker in self._pool._pool if worker.is_alive()})

    def install_phase(self, *, gen: int, prep: PreparedRenderVolume, tasks: Sequence[object]) -> RenderPhaseHandle:
        if self.backend != "process":
            payload: Dict[str, object] = {
                "gen": int(gen),
                "stem": str(prep.src.stem),
                "plans": list(prep.plans),
                "tasks": tasks,
                "volume": prep.volume_for_render,
                "mask": prep.mask_for_render,
                "semantic_coverage": prep.semantic_coverage_for_render,
            }
            return RenderPhaseHandle("", 0, None, tasks, payload)
        if prep.volume_render_block is None or (prep.mask_render_block is None and getattr(prep, "label_enabled", True)):
            raise RuntimeError(f"{prep.src.stem}: process render backend requires shared-memory volume/mask blocks")
        payload = {
            "gen": int(gen),
            "stem": str(prep.src.stem),
            "volume_shm": prep.volume_render_block.name,
            "volume_shape": tuple(int(x) for x in prep.volume_for_render.shape),
            "mask_shm": prep.mask_render_block.name if prep.mask_render_block is not None else None,
            "mask_shape": tuple(int(x) for x in prep.mask_for_render.shape),
            "semantic_coverage_shm": (
                prep.semantic_coverage_render_block.name
                if prep.semantic_coverage_render_block is not None else None
            ),
            "semantic_coverage_shape": (
                tuple(int(x) for x in prep.semantic_coverage_for_render.shape)
                if prep.semantic_coverage_for_render is not None else None
            ),
            "plans": list(prep.plans),
        }
        payload.update(_native_intensity_payload(prep))
        with runtime_telemetry().span('pta.phase_payload.install'):
            counter = _PhasePayloadWriter()
            array_bytes = 0

            def include_buffer(buffer):
                nonlocal array_bytes
                with buffer.raw() as raw:
                    array_bytes += raw.nbytes
                return True  # Keep array bytes in band in both passes.

            pickle.Pickler(counter, protocol=pickle.HIGHEST_PROTOCOL,
                           buffer_callback=include_buffer).dump(payload)
            nbytes = counter.size
            admit_payload = getattr(self, "admit_phase_payload", None)
            if admit_payload is not None:
                # Arrays carry their dense storage. Compact scalar opcodes,
                # strings and containers expand into private Python objects.
                private_estimate = array_bytes + 16 * (nbytes - array_bytes) + 4096
                admit_payload(gen, nbytes, private_estimate)
            block = SharedBlock(nbytes)
            try:
                writer = _PhasePayloadWriter(block.shm.buf)
                pickle.Pickler(writer, protocol=pickle.HIGHEST_PROTOCOL).dump(payload)
                if writer.size != nbytes:
                    raise RuntimeError("PTA phase metadata changed during installation")
            except BaseException:
                block.release()
                raise
        runtime_telemetry().gauge('pta.phase_payload', {
            'bytes': nbytes, 'tasks': len(tasks), 'generation': int(gen),
        })
        return RenderPhaseHandle(block.name, nbytes, block, tasks, None)

    def _dispatch_render(self, handle, meta, argument, byte_count):
        results = self.results

        def success(result):
            results.put(RenderCompletion(meta, result, None, byte_count))

        def failed(error):
            results.put(RenderCompletion(meta, None, error, byte_count))

        if self._pool is not None:
            self._pool.apply_async(_render_task_entry,
                ((handle.payload_name, int(handle.payload_nbytes), argument),),
                callback=success, error_callback=failed)
        else:
            assert handle.payload is not None and self._executor is not None

            def _on_done(fut: Future) -> None:
                if fut.cancelled():
                    return
                exc = fut.exception()
                if exc is not None:
                    failed(exc)
                else:
                    success(fut.result())

            self._executor.submit(_render_task_entry_thread, handle.payload, argument).add_done_callback(_on_done)

    @runtime_telemetry_phase('pta.phase.submit')
    def submit_phase(self, handle: RenderPhaseHandle, *, meta: Tuple[object, ...], progress=None) -> int:
        """Register this phase and fill available credits without waiting for the collector."""
        if not hasattr(self, '_render_window'):
            self._render_window = RenderWindow(getattr(self, 'workers', 1))
        if progress is None and len(handle.tasks):
            # An older caller may supply its progress map only when it drains.
            # Keep one accumulator for work folded by an intervening classifier.
            progress = VolumeRenderProgress(stem=str(meta[0]), warnings=WarningLog(),
                                            pending_a=len(handle.tasks))
            self._render_window.unclaimed[int(meta[0])] = (len(handle.tasks), progress)
        self._render_window.add(handle, meta, progress)
        self._render_window.fill(self._dispatch_render, pack=self._pool is not None)
        return len(handle.tasks)

    def classify_foregrounds(self, prep, *, gen: int, jobs, selected_items=None):
        """Classify on the CUDA owners through a dedicated result stream; parent stays CUDA-cold.

        Tasks queue FIFO behind any render tasks already submitted, so an owner
        switches volumes only at a drained task boundary.
        """
        from .pta_gpu_classification import iter_classification_tasks, classification_stats

        if not isinstance(jobs, Sequence):
            jobs = list(jobs)
        stats = classification_stats()
        if self._pool is None or not self.gpu_device_ids:
            stats['cpu_jobs'] = len(jobs)
            return {}, jobs if isinstance(jobs, list) else list(jobs), stats
        if not jobs:
            return {}, [], stats
        window = getattr(self, '_render_window', None)
        if window is not None and window.phases:
            # Queue the earlier generation first. Its remaining worker tail can
            # overlap classification on a free owner without returning to an old volume.
            drain_render_results(self, window.progress, until=lambda: not window.phases)
        tasks = iter_classification_tasks(prep.plans, jobs, selected_items=selected_items,
                                          semantic=bool(prep.semantic_foreground))
        handle = self.install_phase(gen=gen, prep=prep, tasks=())
        truth, remaining, error, settled = {}, [], None, False
        with tqdm(total=len(jobs), desc=f'Classifying original frames/tiles {prep.src.stem} [CUDA]') as progress:
            try:
                results = queue.SimpleQueue()
                pending, exhausted, first = 0, False, True
                while pending or not exhausted:
                    while not exhausted and pending < 2 * getattr(self, 'workers', 1):
                        task = next(tasks, None)
                        if task is None:
                            exhausted = True
                            break
                        self._pool.apply_async(_classification_task_entry,
                            ((handle.payload_name, handle.payload_nbytes, task),),
                            callback=lambda result: results.put((result, None)),
                            error_callback=lambda exc: results.put((None, exc)))
                        pending += 1
                    if not pending:
                        break
                    with (runtime_telemetry().span('pta.classify.gpu.first_result')
                          if first else nullcontext()):
                        result, failure = results.get()
                    first = False
                    pending -= 1
                    if failure is not None:
                        # Stop producing and join every admitted reader before unlinking.
                        exhausted = True
                        if error is None:
                            error = failure
                        continue
                    foregrounds, declined, measured = result
                    truth.update(foregrounds)
                    remaining.extend(declined)
                    for name in stats:
                        if name != 'backend':
                            stats[name] += int(measured[name])
                    progress.update(int(measured['gpu_jobs']) + int(measured['cpu_jobs']))
                settled = True
            except BaseException:
                self.close(terminate=True)
                settled = True
                raise
            finally:
                if settled and handle.payload_block is not None:
                    handle.payload_block.release()
        if error is not None:
            raise RuntimeError('PTA GPU foreground classification failed') from error
        remaining_set = set(remaining)
        remaining = [job for job in jobs if job in remaining_set]
        runtime_telemetry().gauge('pta.classification.gpu', stats)
        print(f"PTA GPU classification: backend={stats['backend']}, "
              f"GPU jobs={stats['gpu_jobs']}, CPU jobs={stats['cpu_jobs']}, "
              f"queries={stats['gpu_queries']}, count batches={stats['count_batches']}, "
              f"tiny polygon checks={stats['sparse_polygon_checks']}", flush=True)
        return truth, remaining, stats

    def close(self, *, terminate: bool = False) -> None:
        window = getattr(self, '_render_window', None)
        if not terminate and window is not None and window.phases:
            try:
                drain_render_results(self, window.progress, until=lambda: window.count == 0)
            except BaseException:
                self.close(terminate=True)
                raise
        if window is not None:
            window.phases.clear()
            window.staged = None
            window.progress.clear()
            window.unclaimed.clear()
        if self._pool is not None:
            if terminate:
                self._pool.terminate()
            else:
                self._mapping_fence.stop()
                self._pool.close()
            self._pool.join()
            self._pool = None
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=terminate)
            self._executor = None


@runtime_telemetry_phase('pta.render.wait')
def drain_render_results(pool: PersistentRenderPool, progress_by_gen: Mapping[int, VolumeRenderProgress], *, until: Callable[[], bool]) -> None:
    """Consume pool results (from any in-flight volume) until `until` holds."""
    if until():
        return
    window = getattr(pool, '_render_window', None)
    if window is not None and progress_by_gen is not window.progress:
        for gen in tuple(window.unclaimed.keys() & progress_by_gen.keys()):
            total, previous = window.unclaimed.pop(gen)
            current = progress_by_gen[gen]
            consumed = total - previous.pending_a
            if consumed:
                current.pending_a -= consumed
                current.written += previous.written
                current.foreground_counts.merge(previous.foreground_counts)
                for subset, count in previous.flips_by_subset.items():
                    current.flips_by_subset[subset] = current.flips_by_subset.get(subset, 0) + count
                _merge_worker_warning_payload(current.warnings, previous.warnings.counts, previous.warnings.examples)
                if current.pbar is not None:
                    current.pbar.update(previous.written + sum(previous.flips_by_subset.values()))
            if current.pending_a:
                window.progress[gen] = current
    take_result = (pool.results.get_for_reduction if isinstance(pool.results, RenderResultQueue)
                   else pool.results.get)
    while not until():
        try:
            completion = take_result(timeout=0.05)
        except queue.Empty:
            continue
        meta, result, exc = completion
        gen, phase = int(meta[0]), str(meta[1])
        progress = progress_by_gen[gen]
        if exc is not None:
            raise RuntimeError(f"Render task failed for {progress.stem} (phase {phase})") from exc
        assert result is not None
        written, flips_by_subset, warn_counts, warn_examples, foreground_counts = result
        progress.written += int(written)
        progress.foreground_counts.merge(foreground_counts)
        task_flips = 0
        for subset_key, count in flips_by_subset.items():
            progress.flips_by_subset[str(subset_key)] = int(progress.flips_by_subset.get(str(subset_key), 0)) + int(count)
            task_flips += int(count)
        _merge_worker_warning_payload(progress.warnings, warn_counts, warn_examples)
        progress.pending_a -= 1
        if progress.pbar is not None:
            progress.pbar.update(int(written) + task_flips)
        if isinstance(completion, RenderCompletion):
            window = pool._render_window
            window.consumed(completion)
            if progress.pending_a == 0:
                window.progress.pop(gen, None)
            window.fill(pool._dispatch_render, pack=pool._pool is not None)

__all__ = [
    "ArrayAllocator",
    "FrameRenderTask",
    "GpuFrameBatchTask",
    "PersistentRenderPool",
    "PreparedRenderVolume",
    "RenderPhaseHandle",
    "SharedBlock",
    "VolumeRenderProgress",
    "WarningLog",
    "batch_gpu_frame_tasks",
    "bind_current_thread_to_cpus",
    "build_phase_render_tasks",
    "drain_render_results",
    "ensure_shared_uint8",
    "execute_gpu_frame_batch_task",
    "execute_gpu_render_task",
    "execute_render_task",
    "gpu_fork_render_backend_available",
    "make_volume_allocator",
    "projection_phase_summary",
    "resolve_render_backend",
    "set_worker_static_context",
]
