"""Bounded source-coordinate pull projection for spherical QSC shell patches.

All radii share one face lattice. Radius and face-pixel selection happen in
global coordinates before patch offsets, so overlapping patches agree on
nearest-neighbor ties. Faces are closed: their incident edges and corners may
contribute independently to the caller's ordinary OR union.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
import math
import operator
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import numpy as np

from .spherical_projection_bounds import spherical_output_bounds
from .spherical_projection_cuda import SphericalCudaProjectionUnsafeFailure
from .cylindrical_cuda_projection import RadialEncodedBlock, RadialEncodedSlice, _MAX_ENCODED_SLICES
from .env_flags import env_flag
from .runtime import allocate_workspace_array, close_memmap_array_without_flush, runtime_telemetry
from .workspace import _cpu_count

if TYPE_CHECKING:
    from .geometry import ViewInfo


_PULL_CHUNK_VOXELS = 128 * 1024
_OUTPUT_BLOCK_BYTES = 8 * 1024 * 1024
_INFLIGHT_WORK_BYTES = 256 * 1024 * 1024
_CHUNK_BYTES_PER_VOXEL = 384
_COMPILED_CHUNK_BYTES_PER_VOXEL = 8
_CPU_ENCODED_SLICE_BYTES = 1024
_CUDA_RECHECK_SLICES = 8
_CUDA_RECHECK_SECONDS = 1.0


@dataclass(frozen=True)
class SphericalCpuEncodedBlock(RadialEncodedBlock):
    pull_voxels: int = 0
    scan_voxels: int = 0


def spherical_cuda_backproject_enabled():
    return env_flag('YOLO_TTA_GPU_SPHERICAL_BACKPROJECT', True)


def _close_spherical_cuda_resources(projector, lease, *, timings=None):
    def release():
        started = time.perf_counter()
        try:
            lease.release()
        finally:
            if timings is not None:
                timings['close_lease_release_seconds'] = time.perf_counter() - started

    try:
        if projector is not None:
            projector.close()
    except SphericalCudaProjectionUnsafeFailure as exc:
        exc.stage_lease = lease
        raise
    except BaseException:
        release()
        raise
    else:
        release()


class _SphericalCudaStage:
    def __init__(self, projector, lease):
        self.projector, self.lease = projector, lease
        self.device_index = int(lease.device_index)
        self.max_block_depth = int(projector.max_block_depth)
        self.close_seconds = self.close_lease_release_seconds = 0.0

    def project(self, first, count):
        return self.projector.project(first, count)

    def project_encoded(self, first, count, packed=False):
        return self.projector.project_encoded(first, count, packed=packed)

    def project_rank_crops(self, first, count):
        return self.projector.project_rank_crops(first, count)

    def close(self):
        if self.lease is None:
            return
        started = time.perf_counter()
        timings = {}
        try:
            _close_spherical_cuda_resources(self.projector, self.lease, timings=timings)
        except SphericalCudaProjectionUnsafeFailure:
            raise
        except BaseException:
            self.lease = None
            raise
        else:
            self.lease = None
        finally:
            self.close_seconds = time.perf_counter() - started
            self.close_lease_release_seconds = timings.get('close_lease_release_seconds', 0.0)


def _try_spherical_cuda_stage(source, view, shape, bboxes, *, quiet=False,
                              scalar_max=False, block_bytes=None, upload_bytes=None, purpose=None,
                              retry_state=None, acquire_lease=None):
    """Start an admitted projector, leaving the floor's retirement path unchanged."""
    def unavailable(reason):
        if retry_state is not None:
            retry_state.update(reason=reason, retryable=False)

    if not spherical_cuda_backproject_enabled():
        unavailable('spherical_cuda_disabled')
        if not quiet:
            print(f'Spherical CUDA disabled {view.name}: using bounded CPU projection.', flush=True)
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            unavailable('cuda_device_unavailable')
            if not quiet:
                print(f'Spherical CUDA fallback {view.name}: CUDA unavailable; using CPU.', flush=True)
            return None
    except Exception as exc:
        unavailable('cuda_runtime_unavailable')
        if not quiet:
            print(f'Spherical CUDA fallback {view.name}: runtime unavailable ({exc}); using CPU.', flush=True)
        return None
    from .backprojection import (_try_acquire_main_process_gpu_stage, _cancel_main_process_spherical_retirement_request,
                                 _try_acquire_main_process_overlap_gpu_stage, _decline_main_process_overlap)
    from .spherical_projection_cuda import SphericalCudaProjector
    options = {}
    if scalar_max:
        options['scalar_max'] = True
    if block_bytes is not None:
        options['block_bytes'] = int(block_bytes)
    if upload_bytes is not None:
        options['upload_bytes'] = int(upload_bytes)
    purpose = purpose or f'Spherical source projection {view.name}'

    if acquire_lease is not None:
        from .spherical_projection_cpu import SphericalCpuProjectionUnavailable
        from .spherical_projection_cuda import SphericalCudaProjectionUnavailable

        lease = acquire_lease(torch)
        if lease is None:
            return None
        projector = None
        try:
            if getattr(lease, 'overlap', False):
                options['max_device_bytes'] = int(lease.budget_bytes)
            projector = SphericalCudaProjector(source, view, shape, bboxes, int(lease.device_index), **options)
            return _SphericalCudaStage(projector, lease)
        except SphericalCudaProjectionUnsafeFailure as exc:
            exc.stage_lease = lease
            raise
        except (SphericalCudaProjectionUnavailable, SphericalCpuProjectionUnavailable, MemoryError) as exc:
            _close_spherical_cuda_resources(projector, lease)
            unavailable('spherical_projector_unavailable')
            if retry_state is not None:
                retry_state['unavailable_code'] = type(exc).__name__
            return None
        except BaseException:
            _close_spherical_cuda_resources(projector, lease)
            raise

    lease = _try_acquire_main_process_overlap_gpu_stage(torch, purpose)
    if lease is not None:
        # Shared with inference: the projector must fit the reserved slice.
        projector = None
        try:
            projector = SphericalCudaProjector(source, view, shape, bboxes, int(lease.device_index),
                                               max_device_bytes=int(lease.budget_bytes), **options)
            return _SphericalCudaStage(projector, lease)
        except SphericalCudaProjectionUnsafeFailure as exc:
            exc.stage_lease = lease
            raise
        except Exception as exc:
            _close_spherical_cuda_resources(projector, lease)
            _decline_main_process_overlap(purpose)
            if not quiet:
                print(f'Spherical CUDA overlap declined {view.name} ({exc}); trying an exclusive GPU turn.', flush=True)
        except BaseException:
            _close_spherical_cuda_resources(projector, lease)
            raise

    lease = _try_acquire_main_process_gpu_stage(torch, purpose)
    if lease is None:
        if not quiet:
            print(f'Spherical CUDA fallback {view.name}: eligible devices are busy or retiring; using CPU.', flush=True)
        return None
    projector = None
    try:
        projector = SphericalCudaProjector(source, view, shape, bboxes, int(lease.device_index), **options)
        return _SphericalCudaStage(projector, lease)
    except SphericalCudaProjectionUnsafeFailure as exc:
        exc.stage_lease = lease
        raise
    except Exception as exc:
        _cancel_main_process_spherical_retirement_request(purpose, failed=True)
        _close_spherical_cuda_resources(projector, lease)
        if not quiet:
            print(f'Spherical CUDA fallback {view.name}: admission/preflight failed ({exc}); using CPU.', flush=True)
        return None
    except BaseException:
        _close_spherical_cuda_resources(projector, lease)
        raise


def _ordered_spherical_cuda_blocks(stage, depth, packed=None, *, first_z=0):
    """Overlap one bounded device producer with the preceding host consumer."""
    size = max(1, int(stage.max_block_depth))
    project = stage.project if packed is None else lambda z, n: stage.project_encoded(z, n, packed=packed)
    starts = iter(range(int(first_z), depth, size))
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='spherical-cuda-project') as pool:
        future = None
        try:
            first = next(starts, None)
            if first is None:
                return
            future = pool.submit(project, first, min(size, depth - first))
            for following in starts:
                block = future.result()
                future = pool.submit(project, following, min(size, depth - following))
                yield first, block
                del block
                first = following
            yield first, future.result()
        finally:
            if future is not None:
                future.cancel()


def _project_spherical_block(source, view, radii, rotation, shape, first_z, count, bboxes=None,
                             output_bounds=None, cancel_event=None, cpu_pull=None):
    """Project one CPU block with the required compiled float64 pull."""
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError('Spherical CPU block retired before publication')
    if cpu_pull is None:
        cpu_pull = _select_spherical_cpu_pull(source, view, radii, rotation, shape, bboxes)
    if output_bounds is None:
        block = np.empty((count, shape[1], shape[2]), dtype=np.uint8)
        z0, z1, first_pixel, stop_pixel = first_z, first_z + count, 0, shape[1] * shape[2]
    else:
        block = np.zeros((count, shape[1], shape[2]), dtype=np.uint8)
        z0, z1, y0, y1, x0, x1 = output_bounds.block(first_z, count)
        if z0 == z1 or y0 == y1 or x0 == x1:
            return block
        first_pixel, stop_pixel = y0 * shape[2], y1 * shape[2]
        rectangle_pull = getattr(cpu_pull, 'rectangle', None)
        width = x1 - x0
        if callable(rectangle_pull) and width < shape[2] and width <= _PULL_CHUNK_VOXELS:
            rows_per_chunk = _PULL_CHUNK_VOXELS // width
            for z in range(z0, z1):
                for row in range(y0, y1, rows_per_chunk):
                    if cancel_event is not None and cancel_event.is_set():
                        raise CancelledError('Spherical CPU block retired before publication')
                    end = min(row + rows_per_chunk, y1)
                    crop = rectangle_pull(source, view, radii, rotation, shape, z, 0, (end - row) * width,
                                          bboxes, bounds_yx=(row, end, x0, x1))
                    block[z - first_z, row:end, x0:x1] = crop.reshape(end - row, width)
            return block
    for z in range(z0, z1):
        local_z = z - first_z
        plane = block[local_z].reshape(-1)
        for first in range(first_pixel, stop_pixel, _PULL_CHUNK_VOXELS):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError('Spherical CPU block retired before publication')
            stop = min(stop_pixel, first + _PULL_CHUNK_VOXELS)
            plane[first:stop] = cpu_pull(
                source, view, radii, rotation, shape, z, first, stop, bboxes,
            )
    return block


def _select_spherical_cpu_pull(source, view, radii, rotation, shape, bboxes):
    """Admit the required compiled CPU pull before any output is published."""
    from .spherical_projection_cpu import prepare_spherical_chunk_native, SphericalCpuProjectionUnavailable
    try:
        return prepare_spherical_chunk_native(source, view, radii, rotation, shape, bboxes)
    except SphericalCpuProjectionUnavailable as exc:
        raise SphericalCpuProjectionUnavailable(
            f'Spherical compiled CPU projection unavailable for {view.name}: {exc}'
        ) from exc


def _project_spherical_encoded_block(source, view, radii, rotation, shape, first_z, count,
                                     bboxes=None, output_bounds=None, cancel_event=None,
                                     cpu_pull=None, *, packed=False):
    """Produce exact tight crops on the bounded CPU worker, before publication.

    The conservative bounds never replace the categorical pull's final tests.
    The compiled pull skips X outside the bounds. Only the bounded X/Y crop is
    scanned by the encoder.
    """
    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError('Spherical CPU block retired before publication')

    from .native_cpu import kernels

    check_cancelled()
    if cpu_pull is None:
        cpu_pull = _select_spherical_cpu_pull(source, view, radii, rotation, shape, bboxes)
    if output_bounds is None:
        output_bounds = spherical_output_bounds(view, shape, bboxes)
    z0, z1, y0, y1, x0, x1 = output_bounds.block(first_z, count)
    records, payloads = [], []
    offset = pull_voxels = scan_voxels = 0
    rectangle_pull = getattr(cpu_pull, 'rectangle', None)
    for z in range(first_z, first_z + count):
        check_cancelled()
        if not (z0 <= z < z1) or y0 == y1 or x0 == x1:
            records.append(RadialEncodedSlice(z, 0, 0, 0, 0, 0, offset, 0))
            continue
        rectangular = callable(rectangle_pull)
        plane = np.empty((y1 - y0, x1 - x0 if rectangular else shape[2]), dtype=np.uint8)
        flat = plane.reshape(-1)
        base, end = (0, flat.size) if rectangular else (y0 * shape[2], y1 * shape[2])
        for first in range(base, end, _PULL_CHUNK_VOXELS):
            check_cancelled()
            stop = min(end, first + _PULL_CHUNK_VOXELS)
            if rectangular:
                flat[first - base:stop - base] = rectangle_pull(
                    source, view, radii, rotation, shape, z, first, stop, bboxes,
                    bounds_yx=(y0, y1, x0, x1))
            else:
                flat[first - base:stop - base] = cpu_pull(
                    source, view, radii, rotation, shape, z, first, stop, bboxes)
        pull_voxels += end - base
        region = plane if rectangular else plane[:, x0:x1]
        scan_voxels += region.size
        check_cancelled()
        source_plane = region[np.newaxis]
        meta = kernels.dense_mask_metadata(source_plane, 0, 1)
        ry0, ry1, rx0, rx1, foreground = map(int, meta[0])
        if not foreground:
            records.append(RadialEncodedSlice(z, 0, 0, 0, 0, 0, offset, 0))
            del plane, flat, region, source_plane
            continue
        if packed:
            data = np.empty((ry1 - ry0) * ((rx1 - rx0 + 7) // 8), dtype=np.uint8)
            kernels.dense_mask_encode(source_plane, 0, meta, data)
        else:
            data = np.array(region[ry0:ry1, rx0:rx1], dtype=np.uint8, order='C', copy=True).reshape(-1)
        records.append(RadialEncodedSlice(z, y0 + ry0, y0 + ry1, x0 + rx0, x0 + rx1,
                                          foreground, offset, int(data.size)))
        payloads.append(data)
        offset += int(data.size)
        del plane, flat, region, source_plane
    check_cancelled()
    payload = (np.concatenate(payloads) if len(payloads) > 1 else payloads[0]
               if payloads else np.empty(0, dtype=np.uint8))
    return SphericalCpuEncodedBlock(first_z, tuple(records), payload, bool(packed),
                                    pull_voxels, scan_voxels)


def _spherical_block_schedule(depth, plane_bytes, workers, *, compact=False, compiled=False):
    block_depth = max(1, min(depth, _OUTPUT_BLOCK_BYTES // max(1, plane_bytes)))
    legacy_chunk_bytes = min(plane_bytes, _PULL_CHUNK_VOXELS) * _CHUNK_BYTES_PER_VOXEL
    legacy_worker_bytes = plane_bytes * block_depth + legacy_chunk_bytes
    legacy_worker_count = max(1, min(int(workers), _cpu_count(), math.ceil(depth / block_depth),
                                     max(1, _INFLIGHT_WORK_BYTES // max(1, legacy_worker_bytes))))
    if compact:
        block_depth = min(block_depth, _MAX_ENCODED_SLICES)
    chunk_bytes = min(plane_bytes, _PULL_CHUNK_VOXELS) * (
        _COMPILED_CHUNK_BYTES_PER_VOXEL if compact and compiled else _CHUNK_BYTES_PER_VOXEL)
    worker_bytes = plane_bytes * block_depth + chunk_bytes
    if compact:
        # A block can transiently retain individual crops, their concatenation,
        # one bounded projection plane, and its small Python wire records.
        worker_bytes += plane_bytes * (block_depth + 1) + block_depth * _CPU_ENCODED_SLICE_BYTES
    # Rectangular compiled compact pulls retain no coordinate arrays. Bound
    # their readers by the caller's CPU allocation and their own workspace.
    # Dense and nonrectangular paths keep the conservative ceiling.
    worker_limit = min(int(workers), _cpu_count()) if compact and compiled else legacy_worker_count
    worker_count = max(1, min(worker_limit, math.ceil(depth / block_depth),
                              max(1, _INFLIGHT_WORK_BYTES // max(1, worker_bytes))))
    return block_depth, worker_count


def _ordered_spherical_blocks(project, depth, plane_bytes, workers, *, first_z=0, cancel_event=None,
                               compact=False, compiled=False, while_waiting=None):
    """Yield ordered results, or a None block when the caller acquired CUDA.

    The promotion notification leaves the generator open so the owner can time
    its close/join and retain the borrowed source until every CPU reader stops.
    """
    block_depth, worker_count = _spherical_block_schedule(
        depth - first_z, plane_bytes, workers, compact=compact, compiled=compiled)
    starts = iter(range(first_z, depth, block_depth))
    if worker_count == 1 and while_waiting is None:
        for first in starts:
            yield first, project(first, min(block_depth, depth - first))
        return
    pending = deque()

    def wait_for_block(future):
        if while_waiting is None:
            return True, future.result()
        while True:
            try:
                return True, future.result(timeout=_CUDA_RECHECK_SECONDS)
            except TimeoutError:
                # A worker's own TimeoutError is a projection failure, not a
                # signal to retry admission or silently abandon its result.
                if future.done():
                    return True, future.result()
                if while_waiting():
                    return False, None

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix='spherical-project') as pool:
        future = None
        try:
            for first in starts:
                pending.append((first, pool.submit(project, first, min(block_depth, depth - first))))
                if len(pending) >= worker_count:
                    z, future = pending.popleft()
                    ready, block = wait_for_block(future)
                    if not ready:
                        yield z, None
                        return
                    yield z, block
                    del block
                    future = None
            while pending:
                z, future = pending.popleft()
                ready, block = wait_for_block(future)
                if not ready:
                    yield z, None
                    return
                yield z, block
                del block
                future = None
        finally:
            if cancel_event is not None:
                cancel_event.set()
            if future is not None:
                future.cancel()
            for _, future in pending:
                future.cancel()
            # Executor shutdown joins running readers before the caller may
            # release the borrowed mask, even if a sink or producer failed.


def _validate_spherical_projection(source, view, out_shape_tyx, known_slice_bboxes):
    if str(view.family) != 'spherical':
        raise ValueError('Spherical shell projection requires a Spherical view')
    if source.ndim != 3 or min(source.shape) <= 0:
        raise ValueError('Spherical projection requires a nonempty three-dimensional mask')
    if source.shape[0] != int(view.num_slices):
        raise ValueError('Spherical mask depth differs from its shell trajectory')
    work = (int(view.full_t), int(view.full_h), int(view.full_w))
    if min(work) <= 0:
        raise ValueError('Spherical projection requires positive working dimensions')
    shape = tuple(int(n) for n in (work if out_shape_tyx is None else out_shape_tyx))
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError('Spherical projection requires positive source output dimensions')
    radii = np.asarray(view.spherical_radii, dtype=np.float64)
    minimum, maximum = float(view.spherical_min_radius), float(view.spherical_max_radius)
    if (radii.shape != (source.shape[0],) or not np.isfinite(radii).all()
            or not math.isfinite(minimum) or not math.isfinite(maximum)
            or minimum <= 0 or maximum < minimum
            or radii[0] != minimum or radii[-1] != maximum
            or np.any(np.diff(radii) <= 0)
            or maximum > (min(work) - 1) / 2.0):
        raise ValueError('Spherical trajectory does not match its bounded global radius grid')
    from .spherical_sampling import validate_spherical_coverage
    validate_spherical_coverage(view, radii)
    face, intervals = int(view.spherical_face), int(view.spherical_face_intervals)
    origin_u, origin_v = int(view.spherical_u_origin), int(view.spherical_v_origin)
    if (face != view.spherical_face or not 0 <= face < 6
            or intervals != view.spherical_face_intervals or intervals <= 0
            or origin_u != view.spherical_u_origin or origin_v != view.spherical_v_origin
            or not -int(view.src_w) < origin_u <= intervals
            or not -int(view.src_h) < origin_v <= intervals
            or int(view.spherical_patch_size) <= 0
            or int(view.src_h) != int(view.spherical_patch_size)
            or int(view.src_w) != int(view.spherical_patch_size)):
        raise ValueError('Spherical face patch does not match its native lattice')
    rotation = np.asarray(view.spherical_rotation_xyz, dtype=np.float64)
    if rotation.shape == (9,):
        rotation = rotation.reshape(3, 3)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-12, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-12, rtol=0)):
        raise ValueError('Spherical cube rotation must be a proper orthogonal XYZ matrix')
    bboxes = None
    if known_slice_bboxes is not None:
        raw_boxes = np.asarray(known_slice_bboxes)
        if raw_boxes.dtype.kind not in 'iu':
            raise ValueError('Spherical source bounding boxes must be integer pixel bounds')
        bboxes = np.ascontiguousarray(raw_boxes, dtype=np.int64)
        if (bboxes.shape != (source.shape[0], 4) or np.any(bboxes < 0)
                or np.any(bboxes[:, 0] > bboxes[:, 1]) or np.any(bboxes[:, 2] > bboxes[:, 3])
                or np.any(bboxes[:, 1] > source.shape[1]) or np.any(bboxes[:, 3] > source.shape[2])):
            raise ValueError('Spherical source bounding boxes do not match the processing mask grid')
    return radii, rotation, shape, bboxes


def backproject_spherical_volume_to_volume(
    spherical_mask_mm: np.ndarray,
    spherical_view: 'ViewInfo',
    out_path: Path,
    desc: str,
    *,
    prefer_memory: bool = True,
    reserve_bytes: int = 0,
    workers: int = 1,
    out_shape_tyx: Optional[Tuple[int, int, int]] = None,
    projection_block_callback: Optional[Callable[[int, np.ndarray], None]] = None,
    sink_only: bool = False,
    known_slice_bboxes: Optional[np.ndarray] = None,
):
    """Pull one QSC face-patch trajectory into caller-owned source geometry.

    Dense output is path-backed, matching the other nonlinear projectors.
    Sink-only output allocates no complete output volume and publishes bounded
    blocks in source-z order. Input masks are borrowed and never modified.
    The nearest radius is global, with exact midpoints assigned inward; row
    and column nearest ties use NumPy's round-to-even on the global lattice.
    Native destination centers use cancellation-free centered scaling. Closed
    radius endpoints admit only eight float64 epsilons of relative roundoff at
    each limit; this does not add a voxel-scale shell or change declared radii.
    """
    from .backprojection import (
        SinkOnlyProjectionResult, _emit_projection_block_callback,
        _abort_projection_block_callback, _emit_projection_empty_range,
        _cancel_main_process_spherical_retirement_request,
    )

    source = np.asarray(spherical_mask_mm)
    radii, rotation, shape, bboxes = _validate_spherical_projection(
        source, spherical_view, out_shape_tyx, known_slice_bboxes,
    )
    cpu_bounds = spherical_output_bounds(spherical_view, shape, bboxes)
    if sink_only and projection_block_callback is None:
        raise ValueError('Spherical sink-only projection requires a block consumer')
    stage = None
    output = None
    failed = False
    callback_aborted = False
    started = time.perf_counter()
    cpu_cancel = threading.Event()
    metrics_lock = threading.Lock()
    cpu_worker_s = 0.0
    cpu_cancelled_blocks = 0
    cpu_result_wait_s = cpu_publish_s = gpu_result_wait_s = gpu_publish_s = 0.0
    admission_probe_s = cpu_reader_drain_s = 0.0
    admission_attempts = 0
    cpu_compact_slices = cpu_empty_slices = cpu_payload_bytes = 0
    cpu_compact_pull_voxels = cpu_compact_scan_voxels = 0

    def try_stage(*, quiet=False):
        nonlocal admission_attempts, admission_probe_s
        admission_attempts += 1
        probe_started = time.perf_counter()
        try:
            return _try_spherical_cuda_stage(source, spherical_view, shape, bboxes, quiet=quiet)
        finally:
            admission_probe_s += time.perf_counter() - probe_started

    try:
        encoded_format = getattr(projection_block_callback, 'encoded_slice_format', None)
        compact_supported = bool(sink_only and encoded_format in ('raw_u8', 'packbits_little')
                                 and callable(getattr(projection_block_callback, 'consume_encoded_block', None)))
        empty_consumer = callable(getattr(projection_block_callback, 'consume_empty_range', None))
        if (cpu_bounds is not None and cpu_bounds.voxel_count == 0
                and (not compact_supported or empty_consumer)):
            runtime_telemetry().gauge('projection.spherical.backend', 'empty_bounds')
            if not sink_only:
                output = allocate_workspace_array(
                    shape=shape, dtype=np.uint8, path=Path(out_path), desc=f'{desc} workspace',
                    prefer_memory=False, prefer_memfd=False, reserve_bytes=int(reserve_bytes), initialize_zero=False,
                )
                output.fill(0)
                flush = getattr(output, 'flush', None)
                if callable(flush):
                    flush()
            if projection_block_callback is not None:
                block_depth = (shape[0] if empty_consumer else
                               _spherical_block_schedule(shape[0], shape[1] * shape[2], workers)[0])
                try:
                    for first in range(0, shape[0], block_depth):
                        _emit_projection_empty_range(projection_block_callback, first,
                            min(block_depth, shape[0] - first), shape[1:], desc=desc, required=sink_only)
                except Exception:
                    callback_aborted = True
                    raise
            return output if output is not None else SinkOnlyProjectionResult(shape)
        stage = try_stage()
        cpu_setup_started = time.perf_counter()
        cpu_pull = (_select_spherical_cpu_pull(source, spherical_view, radii, rotation, shape, bboxes)
                    if stage is None else None)
        cpu_setup_seconds = time.perf_counter() - cpu_setup_started
        cpu_backend = 'unused' if stage is not None else 'native_f64_bounded'
        cpu_compact = bool(compact_supported)
        cpu_rectangular = bool(cpu_compact and callable(getattr(cpu_pull, 'rectangle', None)))
        compact = bool(compact_supported and (stage is not None or cpu_compact))
        packed = encoded_format == 'packbits_little'
        # The range consumer can write canonical empty records without a
        # projector job or a dense staging plane.
        z_start, z_stop = (cpu_bounds.z0, cpu_bounds.z1) if (
            compact_supported and empty_consumer and cpu_bounds is not None) else (0, shape[0])
        plane_bytes = shape[1] * shape[2]
        cpu_plane_bytes = (cpu_bounds.y1 - cpu_bounds.y0) * (cpu_bounds.x1 - cpu_bounds.x0) if (
            cpu_rectangular and cpu_bounds is not None) else plane_bytes
        block_depth, actual_workers = _spherical_block_schedule(
            z_stop - z_start, cpu_plane_bytes, workers, compact=cpu_compact, compiled=cpu_rectangular)
        if stage is not None:
            block_depth, actual_workers = stage.max_block_depth, 1
        backend = f'cpu_{cpu_backend}' if stage is None else ('cuda_direct_qsc_compact' if compact else 'cuda_direct_qsc')
        runtime_telemetry().gauge('projection.spherical.backend', backend)
        runtime_telemetry().gauge('projection.spherical.cpu_backend', cpu_backend)
        runtime_telemetry().gauge('projection.spherical.cpu_setup_seconds', cpu_setup_seconds)
        runtime_telemetry().gauge('projection.spherical.workers', actual_workers)
        runtime_telemetry().gauge('projection.spherical.block_depth', block_depth)
        print(f'Spherical projection start {spherical_view.name}: backend={backend}, '
              f'workers={actual_workers}, block_z={block_depth}, source={source.shape}, output={shape}'
              f', cpu_compact_enabled={int(cpu_compact)}'
              + (f', device=cuda:{stage.device_index}, payload={encoded_format if compact else "dense"}'
                 if stage is not None else ''), flush=True)
        if not sink_only:
            output = allocate_workspace_array(
                shape=shape, dtype=np.uint8, path=Path(out_path), desc=f'{desc} workspace',
                prefer_memory=False, prefer_memfd=False, reserve_bytes=int(reserve_bytes), initialize_zero=False,
            )

        def project(first, count):
            nonlocal cpu_worker_s, cpu_cancelled_blocks
            work_started = time.perf_counter()
            cancelled = False
            try:
                project_cpu = _project_spherical_encoded_block if cpu_compact else _project_spherical_block
                return project_cpu(
                    source, spherical_view, radii, rotation, shape, first, count,
                    bboxes, cpu_bounds, cancel_event=cpu_cancel, cpu_pull=cpu_pull,
                    **({'packed': packed} if cpu_compact else {}),
                )
            except CancelledError:
                cancelled = True
                raise
            finally:
                elapsed = time.perf_counter() - work_started
                with metrics_lock:
                    cpu_worker_s += elapsed
                    cpu_cancelled_blocks += int(cancelled)

        def emit_empty(first, stop):
            nonlocal callback_aborted
            try:
                _emit_projection_empty_range(projection_block_callback, first, stop-first,
                    shape[1:], desc=desc, required=sink_only)
            except Exception:
                callback_aborted = True  # The callback has already been aborted.
                raise

        emit_empty(0, z_start)
        next_z, cpu_slices, cuda_slices = z_start, 0, 0
        recheck_at = z_start + max(1, int(_CUDA_RECHECK_SLICES))
        recheck_time = time.monotonic() + _CUDA_RECHECK_SECONDS

        def promote_cpu():
            nonlocal stage, compact, backend, recheck_at, recheck_time
            if (next_z >= z_stop or stage is not None
                    or (next_z < recheck_at and time.monotonic() < recheck_time)
                    or not spherical_cuda_backproject_enabled()):
                return False
            recheck_at = next_z + max(1, int(_CUDA_RECHECK_SLICES))
            recheck_time = time.monotonic() + _CUDA_RECHECK_SECONDS
            candidate = try_stage(quiet=True)
            if candidate is None:
                return False
            stage = candidate
            compact = compact_supported
            backend = 'cuda_direct_qsc_compact' if compact else 'cuda_direct_qsc'
            runtime_telemetry().gauge('projection.spherical.backend', backend)
            runtime_telemetry().gauge('projection.spherical.workers', 1)
            runtime_telemetry().gauge('projection.spherical.block_depth', stage.max_block_depth)
            print(f'Spherical projection promoted {spherical_view.name}: '
                  f'CPU completed z=[0,{next_z}); continuing on cuda:{stage.device_index} '
                  f'with backend={backend}', flush=True)
            return True

        while next_z < z_stop:
            cpu_blocks = stage is None
            blocks = (_ordered_spherical_cuda_blocks(stage, z_stop, packed if compact else None, first_z=next_z)
                      if stage is not None else _ordered_spherical_blocks(
                          project, z_stop, cpu_plane_bytes, workers, first_z=next_z,
                          cancel_event=cpu_cancel, compact=cpu_compact, compiled=cpu_rectangular,
                          while_waiting=promote_cpu if spherical_cuda_backproject_enabled() else None))
            try:
                while True:
                    wait_started = time.perf_counter()
                    probe_before_wait = admission_probe_s
                    try:
                        z, block = next(blocks)
                    except StopIteration:
                        if cpu_blocks:
                            cpu_result_wait_s += max(0., time.perf_counter() - wait_started
                                                     - (admission_probe_s - probe_before_wait))
                        break
                    if cpu_blocks:
                        cpu_result_wait_s += max(0., time.perf_counter() - wait_started
                                                 - (admission_probe_s - probe_before_wait))
                    else:
                        gpu_result_wait_s += time.perf_counter() - wait_started
                    if cpu_blocks and stage is not None:
                        # The pending CPU block was never published. Closing
                        # below cancels and joins it before CUDA resumes at z.
                        break
                    if z != next_z:
                        raise RuntimeError('Spherical projection duplicated or skipped an output slice')
                    count = len(block.records) if compact else len(block)
                    if not compact and (count <= 0 or z + count > z_stop):
                        raise RuntimeError('Spherical projection returned an invalid output block size')
                    publish_started = time.perf_counter()
                    if output is not None:
                        output[z:z + count] = block
                    if compact:
                        expected_depth = block_depth if cpu_blocks else stage.max_block_depth
                        if (block.first_z != z or bool(block.packed) != packed
                                or count != min(expected_depth, z_stop - z)):
                            raise RuntimeError('Spherical encoded block identity/format/count differs from its request')
                        empty_consumer = getattr(projection_block_callback, 'consume_empty_range', None)
                        if cpu_blocks and block.payload.size == 0 and callable(empty_consumer):
                            try:
                                canonical = (block.payload.dtype == np.uint8 and block.payload.ndim == 1
                                    and block.payload.flags.c_contiguous
                                    and all(operator.index(record.z) == z + index
                                        and all(operator.index(getattr(record, field)) == 0
                                            for field in ('y0', 'y1', 'x0', 'x1', 'foreground', 'offset', 'size'))
                                        for index, record in enumerate(block.records)))
                            except (AttributeError, TypeError, ValueError, OverflowError):
                                canonical = False
                            if not canonical:
                                raise RuntimeError('Spherical CPU empty block metadata is not canonical')
                            empty_consumer(z, count)
                        else:
                            projection_block_callback.consume_encoded_block(
                                z, block.records, block.payload, packed=packed)
                        if cpu_blocks:
                            cpu_compact_slices += count
                            cpu_empty_slices += sum(record.foreground == 0 for record in block.records)
                            cpu_payload_bytes += int(block.payload.size)
                            cpu_compact_pull_voxels += block.pull_voxels
                            cpu_compact_scan_voxels += block.scan_voxels
                    else:
                        try:
                            _emit_projection_block_callback(
                                projection_block_callback, z, block, desc=desc, required=bool(sink_only),
                            )
                        except Exception:
                            callback_aborted = True  # The compatibility helper already aborted it.
                            raise
                    if cpu_blocks:
                        cpu_publish_s += time.perf_counter() - publish_started
                    else:
                        gpu_publish_s += time.perf_counter() - publish_started
                    next_z += count
                    if stage is None:
                        cpu_slices += count
                    else:
                        cuda_slices += count
                    del block
                    if cpu_blocks and promote_cpu():
                        break
            finally:
                # Before switching backends, settle all unconsumed CPU futures.
                # Their output was never published; GPU resumes at next_z only.
                # Cooperative cancellation bounds each running reader's remaining
                # work to its current pull chunk; joining still owns source lifetime.
                drain_started = time.perf_counter()
                if cpu_blocks:
                    cpu_cancel.set()
                blocks.close()
                if cpu_blocks:
                    cpu_reader_drain_s += time.perf_counter() - drain_started
        emit_empty(z_stop, shape[0])
        if output is not None:
            flush = getattr(output, 'flush', None)
            if callable(flush):
                flush()
    except BaseException as exc:
        failed = True
        if sink_only and not callback_aborted:
            _abort_projection_block_callback(projection_block_callback, exc)
        close_memmap_array_without_flush(output)
        raise
    finally:
        _cancel_main_process_spherical_retirement_request(f'Spherical source projection {spherical_view.name}')
        if stage is not None:
            try:
                stage.close()
            except SphericalCudaProjectionUnsafeFailure:
                raise
            except BaseException as exc:
                if not failed:
                    close_memmap_array_without_flush(output)
                    raise
                print(f'Spherical CUDA cleanup failed {spherical_view.name}: {exc}', flush=True)

    # Report only after successful cleanup has returned the GPU stage lease.
    if stage is not None:
        for name in ('kernel_seconds', 'metadata_seconds', 'pack_seconds', 'd2h_seconds',
                     'metadata_d2h_bytes', 'payload_d2h_bytes', 'dense_d2h_bytes', 'source_h2d_bytes',
                     'roi_projection_voxels', 'roi_skipped_blocks', 'constructor_seconds', 'preflight_seconds',
                     'preflight_mode', 'preflight_pixels', 'source_upload_seconds',
                     'source_pack_seconds', 'source_pack_backend', 'geometry_upload_seconds',
                     'source_upload_pipeline', 'source_upload_stage_bytes', 'source_upload_copy_count',
                     'source_upload_stream_fences', 'source_upload_lane_wait_seconds',
                     'block_budget_bytes', 'max_block_depth', 'output_buffer_bytes',
                     'required_device_bytes', 'admission_free_bytes',
                     'gpu_projection_blocks', 'projection_stream_fences',
                     'close_seconds', 'close_sync_seconds', 'close_owner_clear_seconds',
                     'close_device_pool_seconds', 'close_pinned_pool_seconds'):
            runtime_telemetry().gauge(f'projection.spherical.{name}', getattr(stage.projector, name, None))
    metrics = '' if stage is None else ''.join(
        f', {name}={getattr(stage.projector, name, None)}' for name in
        ('source_h2d_bytes', 'metadata_d2h_bytes', 'payload_d2h_bytes', 'dense_d2h_bytes',
         'roi_projection_voxels', 'roi_skipped_blocks', 'constructor_seconds', 'preflight_seconds',
         'preflight_mode', 'preflight_pixels', 'source_upload_seconds',
         'source_pack_seconds', 'source_pack_backend', 'geometry_upload_seconds',
         'source_upload_pipeline', 'source_upload_stage_bytes', 'source_upload_copy_count',
         'source_upload_stream_fences', 'source_upload_lane_wait_seconds',
         'block_budget_bytes', 'max_block_depth', 'output_buffer_bytes',
         'required_device_bytes', 'admission_free_bytes',
         'gpu_projection_blocks', 'projection_stream_fences',
         'kernel_seconds', 'metadata_seconds', 'pack_seconds', 'd2h_seconds',
         'close_seconds', 'close_sync_seconds', 'close_owner_clear_seconds',
         'close_device_pool_seconds', 'close_pinned_pool_seconds'))
    if stage is not None:
        runtime_telemetry().gauge('projection.spherical.close_stage_seconds', getattr(stage, 'close_seconds', 0.0))
        runtime_telemetry().gauge('projection.spherical.close_lease_release_seconds',
                                  getattr(stage, 'close_lease_release_seconds', 0.0))
        metrics += (f', close_stage_seconds={getattr(stage, "close_seconds", 0.0)}'
                    f', close_lease_release_seconds={getattr(stage, "close_lease_release_seconds", 0.0)}')
    print(f'Spherical projection complete {spherical_view.name}: backend={backend}, '
          f'total_s={time.perf_counter() - started:.6f}, cpu_slices={cpu_slices}, '
          f'cuda_slices={cuda_slices}, certified_empty_slices={shape[0] - (z_stop - z_start)}, '
          f'admission_attempts={admission_attempts}, '
          f'admission_probe_s={admission_probe_s:.6f}, cpu_worker_s={cpu_worker_s:.6f}, '
          f'cpu_result_wait_s={cpu_result_wait_s:.6f}, cpu_publish_s={cpu_publish_s:.6f}, '
          f'cpu_reader_drain_s={cpu_reader_drain_s:.6f}, cpu_cancelled_blocks={cpu_cancelled_blocks}, '
          f'gpu_result_wait_s={gpu_result_wait_s:.6f}, gpu_publish_s={gpu_publish_s:.6f}'
          f', cpu_backend={cpu_backend}, cpu_setup_seconds={cpu_setup_seconds:.6f}'
          f', cpu_compact_slices={cpu_compact_slices}, cpu_empty_slices={cpu_empty_slices}'
          f', cpu_payload_bytes={cpu_payload_bytes}, cpu_compact_pull_voxels={cpu_compact_pull_voxels}'
          f', cpu_compact_scan_voxels={cpu_compact_scan_voxels}'
          f'{metrics}', flush=True)
    return output if output is not None else SinkOnlyProjectionResult(shape)
