"""Bounded PTA publication lanes owned by one persistent CUDA worker.

Policy outputs are cloned before the next call, including for custom policies
that reuse their return buffers. A private stream consumes those clones. Only
settled, independently owned encoded bytes reach the host publication queue.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
import threading
import time

from .env_flags import env_flag
from .pta_batch_pipeline import OrderedBatchPipeline
from .pta_publication import semantic_png_backend
from .runtime import runtime_telemetry, runtime_telemetry_phase


_QUARANTINED_PUBLICATIONS: list[object] = []


def _byte_limit(name: str, default_mib: int) -> int:
    value = int(os.environ.get(name, str(default_mib)))
    if value < 1:
        raise ValueError(f'{name} must be a positive MiB count')
    return value * 1024**2


@dataclass(frozen=True)
class _GpuBatch:
    kwargs: dict
    ready: object
    source_owners: tuple


def _snapshot_charge(owners, private_zero_indices, metadata):
    """Bytes retained from source storage plus the contiguous snapshots to be allocated."""
    storage_bytes, copies = {}, 0
    for index, tensor in enumerate(owners + metadata):
        logical = math.prod(int(value) for value in tensor.shape)
        if hasattr(tensor, 'element_size'):
            logical *= tensor.element_size()
        # A policy may return a slice of a larger allocation or several aliases.
        storage_method = getattr(tensor, 'untyped_storage', None)
        if storage_method is not None:
            storage = storage_method()
            key, size = (str(tensor.device), storage.data_ptr()), storage.nbytes()
        else:
            key = id(tensor)
            size = 1 if index in private_zero_indices else logical
        storage_bytes[key] = size
        if index < len(owners) and index not in private_zero_indices:
            copies += logical
    return sum(storage_bytes.values()) + copies


class GpuPublicationResources:
    """Persistent executors, CUDA stream and host queue for a render worker."""

    def __init__(self, runtime: dict, *, cpu_threads: int):
        self.runtime = runtime
        self.torch = runtime['torch']
        self.device = int(runtime['device_id'])
        # Charge both the borrowed result and its independent snapshot. Keeping
        # the borrowed owner also supports tensors backed by external allocators.
        self.gpu_bytes = _byte_limit('PTA_GPU_PUBLICATION_GPU_MIB', 2048)
        self.host_bytes = _byte_limit('PTA_GPU_PUBLICATION_HOST_MIB', 512)
        self.cpu_threads = max(1, min(4, int(cpu_threads)))
        self.file_threads = max(1, min(
            int(cpu_threads), int(os.environ.get('PTA_GPU_PUBLICATION_FILE_THREADS', '8')),
        ))
        with self.torch.cuda.device(self.device):
            self.stream = self.torch.cuda.Stream(device=self.device)
        self.gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pta-publish-gpu')
        self.host_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pta-publish-host')
        self.host = OrderedBatchPipeline(
            self._write_host, capacity=2, max_pending_bytes=self.host_bytes,
            executor=self.host_executor)
        self.label_executor = ThreadPoolExecutor(max_workers=self.cpu_threads, thread_name_prefix='pta-polygons')
        self.file_executor = ThreadPoolExecutor(max_workers=self.file_threads, thread_name_prefix='pta-files')
        self.poisoned = False
        self.closed = False
        self.timings: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()
        self.report_interval = max(0, int(os.environ.get('PTA_GPU_PUBLICATION_REPORT_SEC', '60')))
        self.last_report = time.perf_counter()
        self.last_report_timings: dict[str, float] = {}
        self.last_report_images = 0
        from multiprocessing.util import Finalize
        self.finalizer = Finalize(self, _finalize_resources, (self,), exitpriority=15)
        runtime_telemetry().register_sample_provider('pta.publication', self.snapshot)
        print(f'PTA GPU publication pipeline cuda:{self.device}: depth=2, '
              f'GPU outputs={self.gpu_bytes / 1024**2:.0f} MiB, '
              f'encoded queue={self.host_bytes / 1024**2:.0f} MiB, '
              f'semantic_png={semantic_png_backend()}, '
              f'polygon workers={self.cpu_threads}, file workers={self.file_threads}; '
              'oversized batches run exclusively.', flush=True)

    @contextmanager
    def measure(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            with self.lock:
                self.timings[name] = self.timings.get(name, 0.) + time.perf_counter() - started

    def snapshot(self):
        """Reuse publication measurements; overlapping wall times are not additive."""
        with self.lock:
            return {'device': self.device, 'counts': dict(self.counts),
                    'stage_wall_seconds': dict(self.timings),
                    'stage_times_overlap': True, 'closed': self.closed,
                    'gpu_queue_limit_bytes': self.gpu_bytes,
                    'host_queue_limit_bytes': self.host_bytes}

    def add_time(self, name, seconds):
        with self.lock:
            self.timings[name] = self.timings.get(name, 0.) + float(seconds)

    def _write_host(self, operation):
        with self.measure('host_publication'):
            return operation()

    def task(self, consume, on_result):
        if self.poisoned or self.closed:
            raise RuntimeError('PTA GPU publication worker is closed or failed')
        return GpuPublicationTask(self, consume, on_result)

    def report_if_due(self):
        """Expose long-running host/GPU stalls before the volume completes."""
        if not self.report_interval:
            return
        now = time.perf_counter()
        with self.lock:
            elapsed = now - self.last_report
            if elapsed < self.report_interval:
                return
            images = self.counts.get('images', 0)
            image_delta = images - self.last_report_images
            stage_deltas = {
                name: seconds - self.last_report_timings.get(name, 0.)
                for name, seconds in self.timings.items()
            }
            self.last_report = now
            self.last_report_images = images
            self.last_report_timings = dict(self.timings)
        stages = ', '.join(
            f'{name}={seconds:.1f}s' for name, seconds in sorted(stage_deltas.items())
            if seconds >= 0.05
        )
        print(f'PTA publication window cuda:{self.device}: '
              f'{image_delta} images/{elapsed:.1f}s={image_delta / elapsed:.1f}/s, '
              f'{stages}. Stage wall times overlap.', flush=True)

    def quarantine(self, payload):
        self.poisoned = True
        _QUARANTINED_PUBLICATIONS.append((self, payload))

    @runtime_telemetry_phase('pta.publish.resources_drain')
    def close(self):
        if self.closed:
            return
        # Keep downstream executors alive until every upstream task has joined.
        self.gpu_executor.shutdown(wait=True)
        try:
            self.host.close()
        finally:
            self.host_executor.shutdown(wait=True)
            self.label_executor.shutdown(wait=True)
            self.file_executor.shutdown(wait=True)
            self.closed = True
            final_sample = self.snapshot()
            runtime_telemetry().register_sample_provider('pta.publication', lambda: final_sample)
        if not self.poisoned:
            try:
                self.stream.synchronize()
            except BaseException as exc:
                self.quarantine(self.stream)
                raise RuntimeError('PTA publication stream could not be fenced during shutdown') from exc
        values = ', '.join(f'{name}={seconds:.3f}s' for name, seconds in sorted(self.timings.items()))
        print(f'PTA GPU publication totals cuda:{self.device}: '
              f'batches={self.counts.get("batches", 0)}, images={self.counts.get("images", 0)}, '
              f'batch_range={self.counts.get("batch_min", 0)}..{self.counts.get("batch_max", 0)}, {values}. '
              'Stage wall times overlap and are not additive.', flush=True)


def _finalize_resources(resources):
    try:
        resources.close()
    except BaseException as exc:
        # Submitted tasks fence their own work before reporting success. A
        # shutdown error must still be visible, without dropping retained owners.
        import sys
        print(f'PTA publication shutdown failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)


class GpuPublicationTask:
    def __init__(self, resources, consume, on_result):
        self.resources = resources
        self.consume = consume
        self.label_executor = resources.label_executor
        self.file_executor = resources.file_executor
        self.host = resources.host
        self.gpu = OrderedBatchPipeline(
            self._consume_gpu, capacity=2, max_pending_bytes=resources.gpu_bytes,
            executor=resources.gpu_executor, on_result=on_result)

    def measure(self, name):
        return self.resources.measure(name)

    def add_time(self, name, seconds):
        self.resources.add_time(name, seconds)

    def reserve(self, byte_count):
        if self.resources.poisoned:
            raise RuntimeError('PTA GPU publication worker failed; no further policy batches may launch')
        try:
            with self.measure('gpu_queue_wait'):
                return self.gpu.reserve(byte_count)
        except BaseException as exc:
            self.resources.poisoned = True
            if not isinstance(exc, Exception):
                raise RuntimeError(f'PTA background publication stopped: {type(exc).__name__}: {exc}') from exc
            raise

    def submit(self, reservation, kwargs, *, private_identity_zeros=False):
        torch = self.resources.torch
        images, masks = kwargs['batch_images'], kwargs['batch_masks']
        coverage = kwargs.get('semantic_coverage_masks')
        owners = (images, masks) + ((coverage,) if coverage is not None else ())
        occupancy = kwargs.get('source_mask_nonempty')
        metadata = (occupancy,) if getattr(occupancy, 'is_cuda', False) else ()
        if private_identity_zeros and any(candidate.label_enabled for candidate in kwargs['candidates']):
            # Any path that exports mask pixels uses a funded dense snapshot.
            private_identity_zeros = False
        # Only the worker's internal identity branch issues this provenance.
        # A custom policy can return an expanded view of its own mutable scalar.
        zero_indices = range(1, len(owners)) if private_identity_zeros else ()
        with torch.cuda.device(self.resources.device):
            producer = torch.cuda.current_stream(self.resources.device)
            # The original API permits reuse on the next policy call. Owning a
            # reference alone would not prevent the policy overwriting storage.
            retained = list(owners + metadata)
            try:
                charge = _snapshot_charge(owners, zero_indices, metadata)
                if charge != reservation.byte_count:
                    reservation.resize(charge)
                with self.measure('output_snapshot'):
                    for value in owners + metadata:
                        value.record_stream(producer)
                    images = images.clone(memory_format=torch.contiguous_format)
                    retained.append(images)
                    if not private_identity_zeros:
                        masks = masks.clone(memory_format=torch.contiguous_format)
                        retained.append(masks)
                    if coverage is not None and not private_identity_zeros:
                        coverage = coverage.clone(memory_format=torch.contiguous_format)
                        retained.append(coverage)
                    ready = torch.cuda.Event()
                    ready.record(producer)
                    retained.append(ready)
                payload_kwargs = dict(kwargs, batch_images=images, batch_masks=masks)
                if private_identity_zeros:
                    payload_kwargs['private_identity_zeros'] = True
                if 'semantic_coverage_masks' in kwargs:
                    payload_kwargs['semantic_coverage_masks'] = coverage
                payload = _GpuBatch(payload_kwargs, ready, owners + metadata)
                reservation.submit(payload)
            except BaseException:
                try:
                    producer.synchronize()
                except BaseException as fence_error:
                    self.resources.quarantine((tuple(retained), producer))
                    raise RuntimeError('PTA output snapshot could not be fenced after queue submission failed') from fence_error
                raise

    def submit_host(self, byte_count, operation):
        # Host CodeStreams are already immutable here. Admission bounds retained
        # batches; the encoder can additionally own one batch being produced.
        with self.measure('host_queue_wait'):
            reservation = self.host.reserve(byte_count)
        with reservation:
            reservation.submit(operation)

    def reserve_host(self):
        """Reserve a host batch slot before the encoder allocates CodeStreams."""
        with self.measure('host_queue_wait'):
            return self.host.reserve(0)

    def _consume_gpu(self, payload):
        resource = self.resources
        if resource.poisoned:
            resource.quarantine(payload)
            raise RuntimeError('PTA publication was stopped after an unfenced CUDA failure')
        torch, stream = resource.torch, resource.stream
        with torch.cuda.device(resource.device), torch.cuda.stream(stream):
            try:
                stream.wait_event(payload.ready)
                occupancy = payload.kwargs.get('source_mask_nonempty')
                for value in (payload.kwargs['batch_images'], payload.kwargs['batch_masks'],
                              payload.kwargs.get('semantic_coverage_masks'),
                              occupancy if getattr(occupancy, 'is_cuda', False) else None):
                    if value is None:
                        continue
                    value.record_stream(stream)
                try:
                    result = self.consume(**payload.kwargs, publication=self)
                except BaseException:
                    resource.poisoned = True
                    raise
                with resource.lock:
                    size = int(payload.kwargs['batch_images'].shape[0])
                    resource.counts['batches'] = resource.counts.get('batches', 0) + 1
                    resource.counts['images'] = resource.counts.get('images', 0) + size
                    resource.counts['batch_min'] = min(resource.counts.get('batch_min', size), size)
                    resource.counts['batch_max'] = max(resource.counts.get('batch_max', size), size)
                resource.report_if_due()
                return result
            finally:
                try:
                    with self.measure('consumer_fence'):
                        stream.synchronize()
                except BaseException as exc:
                    resource.quarantine(payload)
                    # RuntimeError crosses multiprocessing.Pool's error channel;
                    # a BaseException would kill its worker and strand the task.
                    raise RuntimeError('PTA CUDA publication could not fence its owners; worker stopped') from exc

    @runtime_telemetry_phase('pta.publish.task_drain')
    def close(self):
        error = None
        try:
            self.gpu.close()
        except BaseException as exc:
            error = exc
        try:
            # The GPU consumer was the only host-queue producer. Ownership now
            # transfers to this collector, after that consumer has fully drained.
            if self.host.pending_count:
                self.host.drain()
        except BaseException as exc:
            if error is None:
                error = exc
            elif hasattr(error, 'add_note'):
                error.add_note(f'Additional PTA host publication failure: {exc}')
        if error is not None:
            self.resources.poisoned = True
            if not isinstance(error, Exception):
                raise RuntimeError(f'PTA background publication stopped: {type(error).__name__}: {error}') from error
            raise error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except BaseException as cleanup_error:
            if exc is None:
                raise
            if hasattr(exc, 'add_note'):
                exc.add_note(f'PTA publication drain failed: {cleanup_error}')
        return False


def publication_resources(runtime: dict, *, cpu_threads: int):
    if not env_flag('PTA_GPU_PUBLICATION_PIPELINE', True):
        return None
    torch = runtime.get('torch')
    cuda = getattr(torch, 'cuda', None)
    # CPU/mock backends retain their synchronous contract. Real GPU owners have
    # already validated CUDA availability before entering this path.
    if not all(callable(getattr(cuda, name, None)) for name in ('Stream', 'Event', 'device', 'is_available')):
        return None
    if not cuda.is_available():
        return None
    resources = runtime.get('publication_resources')
    if resources is None:
        resources = GpuPublicationResources(runtime, cpu_threads=cpu_threads)
        runtime['publication_resources'] = resources
    return resources
