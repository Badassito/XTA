"""Private, opt-in source-grid packed handoff for exact additive TTA sweep children."""
from collections import Counter
from dataclasses import fields
import errno
import json
import os
from pathlib import Path
import shutil
import threading
from types import MappingProxyType

import numpy as np

from .interpolation import CTILE_INDEX_DTYPE, INTERNAL_PACKED_CVOL_FORMAT, NrrdLayerRef, RawBBoxMaskStore
from .json_publication import write_json_atomic
from .native_cpu import kernels


# The audited stock union example has no code that inspects component payloads,
# supplies custom decisions, or changes which components count.
STOCK_UNION_SHA256 = 'b45ca3d69bcf22f3c7c748896a630a80cd0b82c78388d235fcfc6bb24226b5f3'
SCHEMA = 'xta.private_packed_sweep_handoff/1'
FILES = ('chunks.bin', 'index.bin', 'meta.json')
REF_FIELDS = {item.name for item in fields(NrrdLayerRef)} - {'path', 'live_array'}


def stock_additive_union(settings, policy):
    if not settings.enabled:
        return policy is None
    if settings.sha256 != STOCK_UNION_SHA256 or not isinstance(policy, dict):
        return False
    from .reconciliation_policy import validate_policy
    return policy == validate_policy(dict(
        name='union', mode='union', grouping='views', min_sources=1,
        min_prediction_sources=0, threshold=0., proposal_policy_sha256=STOCK_UNION_SHA256,
    ))


def eligible_source_layer(ref, shape):
    return (ref is not None and tuple(ref.shape) == tuple(shape)
            and ref.source == 'fullframe' and ref.stage == 'pre_interpolation'
            and ref.mask_kind == 'yolo' and ref.layer_role == 'additive_component'
            and ref.recomposition_op == 'union' and ref.live_array is None
            and ref.storage_format == INTERNAL_PACKED_CVOL_FORMAT
            and not ref.interpolation_backend and not ref.extrapolation_provenance
            and not ref.proposal_evidence_path and not ref.gate_support_identity
            and not ref.upstream_interpolation_policy_identity)


class PublishedUnionComponent:
    """Settled component metadata for the sink and stock reconciliation report.

    There is deliberately no payload path. No projection, writer or other
    component reader should be able to open this descriptor.
    """

    def __init__(self, metadata, shape):
        if (not isinstance(metadata, dict) or set(metadata) != REF_FIELDS
                or tuple(metadata['shape']) != tuple(shape)
                or any(metadata[name] != expected for name, expected in {
                    'source': 'fullframe', 'stage': 'pre_interpolation', 'mask_kind': 'yolo',
                    'layer_role': 'additive_component', 'recomposition_op': 'union',
                    'storage_format': INTERNAL_PACKED_CVOL_FORMAT,
                }.items())
                or any(metadata[name] for name in ('interpolation_backend', 'extrapolation_provenance',
                    'proposal_evidence_path', 'gate_support_identity', 'upstream_interpolation_policy_identity'))):
            raise ValueError('Packed handoff component is not an eligible native additive layer')
        self.metadata = MappingProxyType(dict(metadata))

    def __getattr__(self, name):
        if name in self.metadata:
            return self.metadata[name]
        raise AttributeError(name)


def _store_stamp(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f'Invalid packed handoff directory: {path}')
    result = {}
    for filename in FILES:
        member = path / filename
        if not member.is_file() or member.is_symlink():
            raise ValueError(f'Invalid packed handoff payload: {member}')
        value = member.stat()
        result[filename] = [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns]
    return result


def _allocate_slots(stream, start, size):
    # Reserve real blocks before writing any previously committed plane. A
    # failed new reservation can leave the source on its original CVOL path.
    allocate = getattr(os, 'posix_fallocate', None)
    if allocate is not None:
        try:
            allocate(stream.fileno(), start, size)
            return
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
    zeros = bytes(min(size, 1024 * 1024))
    stream.seek(start)
    written = 0
    while written < size:
        data = memoryview(zeros)[:min(len(zeros), size - written)]
        count = stream.write(data)
        if count is None or count <= 0:
            raise OSError(errno.EIO, 'Short write while reserving packed handoff')
        written += count


class _CutoffUnion:
    def __init__(self, root, shape):
        self.root = root
        self.shape = shape
        self.row_bytes = (shape[2] + 7) // 8
        self.plane_bytes = shape[1] * self.row_bytes
        self.size_bytes = 0
        self.offsets = np.full(shape[0], -1, dtype=np.int64)
        self.lock = threading.Lock()
        self.members = {}
        root.mkdir()
        chunks = root / 'chunks.bin'
        try:
            self.stream = chunks.open('x+b', buffering=0)
        except BaseException:
            chunks.unlink(missing_ok=True)
            root.rmdir()
            raise

    def _merge_crop(self, offset, y0, x0, y1, x1, crop, buffer):
        size = (y1 - y0) * self.row_bytes
        local = memoryview(buffer)[:size]
        self.stream.seek(offset)
        complete = 0
        while complete < size:
            count = self.stream.readinto(local[complete:])
            if not count:
                raise IOError('Short read from reserved packed handoff crop rows')
            complete += count
        packed = np.frombuffer(local, dtype=np.uint8).reshape(y1 - y0, self.row_bytes)
        kernels.or_packed_crop_into_plane(packed, crop, 0, x0, x1 - x0)
        self.stream.seek(offset)
        complete = 0
        while complete < size:
            count = self.stream.write(local[complete:])
            if not count:
                raise IOError('Short write to reserved packed handoff crop rows')
            complete += count

    def append(self, view_key, token, source, reserve):
        with self.lock:
            if view_key in self.members:
                raise ValueError('Duplicate projected packed handoff view')
            occupied = np.flatnonzero(source.index['kind'])
            fresh = occupied[self.offsets[occupied] < 0]
            if not occupied.size:
                return False
            # Reserve one reusable full-plane buffer before altering any data.
            try:
                buffer = bytearray(self.plane_bytes)
            except MemoryError:
                return False
            if fresh.size:
                amount = len(fresh) * self.plane_bytes
                if not reserve(self.stream, self.size_bytes, amount):
                    return False
                self.offsets[fresh] = self.size_bytes + np.arange(len(fresh), dtype=np.int64) * self.plane_bytes
                self.size_bytes += amount
            for raw_z in occupied:
                z = int(raw_z)
                entry = source.read_encoded_slice_crop(z)
                if entry is None:
                    raise ValueError('Packed handoff source index lost a crop')
                y0, x0, y1, x1, crop = entry
                row_offset = int(self.offsets[z]) + y0 * self.row_bytes
                self._merge_crop(row_offset, y0, x0, y1, x1, crop, buffer)
            self.members[view_key] = token
            return True

    def close(self):
        self.stream.close()

    def seal(self):
        with self.lock:
            self.close()
            index = np.zeros(self.shape[0], dtype=CTILE_INDEX_DTYPE)
            occupied = np.flatnonzero(self.offsets >= 0)
            index['kind'][occupied] = 1
            index['offset'][occupied] = self.offsets[occupied]
            index['payload_size'][occupied] = self.plane_bytes
            index['y1'][occupied] = self.shape[1]
            index['x1'][occupied] = self.shape[2]
            index['payload_nbytes'][occupied] = self.shape[1] * self.shape[2]
            index.tofile(self.root / 'index.bin')
            write_json_atomic(self.root / 'meta.json', dict(
                format=INTERNAL_PACKED_CVOL_FORMAT, shape=list(self.shape), dtype='bool',
                logical_dtype_in_pipeline='uint8_0_or_1', chunking='slice',
                precodec='numpy_packbits_axis_x_little', compressor='none',
                bbox_per_chunk=True, zero_chunk_elision=True,
                index_dtype='ctile-index-v2-raw', index_record_bytes=CTILE_INDEX_DTYPE.itemsize,
            ), durable=False)
            return {'members': self.members, 'files': _store_stamp(self.root)}


class PackedSweepHandoff:
    """Per-cutoff unions grow by at most one packed slot for each source plane."""

    def __init__(self, root, shape, sweep_id, model, cutoffs):
        from .runtime import path_is_memory_backed
        self.root = root
        self.shape = tuple(shape)
        self.sweep_id = sweep_id
        self.model = model
        self.cutoffs = frozenset(cutoffs)
        self.unions = {}
        self.declines = Counter()
        self.lock = threading.Lock()
        self.allocation_lock = threading.Lock()
        self.storage_bytes = 0
        self.backing_bytes = 0
        self.sealed = False
        self.invalid = False
        self.root.mkdir()
        self.memory_backed = path_is_memory_backed(root)

    def _reserve(self, stream, start, size, allowance):
        with self.allocation_lock:
            free = shutil.disk_usage(self.root).free
            reserve = min(8 * 1024**3, free // 20)
            live_allowance = min(allowance, free - reserve)
            if self.memory_backed:
                from .sam_resources import physical_sam_headroom
                live_allowance = min(live_allowance, physical_sam_headroom())
            if size > live_allowance:
                self.declines['scratch_headroom'] += 1
                return False
            before = os.fstat(stream.fileno())
            try:
                _allocate_slots(stream, start, size)
            except (OSError, MemoryError) as error:
                if isinstance(error, OSError) and error.errno not in (
                        errno.ENOSPC, getattr(errno, 'EDQUOT', -1), errno.ENOMEM):
                    raise
                # Earlier slots remain complete. No OR for this view has run.
                stream.truncate(start)
                self.declines['slot_preallocation'] += 1
                return False
            self.storage_bytes += size
            after = os.fstat(stream.fileno())
            self.backing_bytes += ((after.st_blocks - before.st_blocks) * 512
                                   if hasattr(after, 'st_blocks') else size)
            return True

    def append(self, cutoff, view_key, token, ref, allowance):
        if not eligible_source_layer(ref, self.shape):
            return None
        with self.lock:
            if self.sealed or self.invalid or cutoff not in self.cutoffs:
                raise RuntimeError('Packed handoff generation is unavailable')
            union = self.unions.get(cutoff)
            if union is None:
                try:
                    union = self.unions[cutoff] = _CutoffUnion(self.root / _cutoff_path(cutoff), self.shape)
                except (OSError, MemoryError) as error:
                    if isinstance(error, OSError) and error.errno not in (
                            errno.ENOSPC, getattr(errno, 'EDQUOT', -1), errno.ENOMEM):
                        raise
                    with self.allocation_lock:
                        self.declines['store_creation'] += 1
                    return None
        source = None
        growth = 0

        def reserve(stream, start, size):
            nonlocal growth
            if not self._reserve(stream, start, size, allowance - growth):
                return False
            growth += size
            return True

        try:
            source = RawBBoxMaskStore.open(ref.path, mmap_payload=True)
            if (not source._packbits_payload or source.shape != self.shape
                    or source.meta.get('logical_dtype_in_pipeline') != 'uint8_0_or_1'):
                raise ValueError('Published projected store differs from its packed handoff ref')
            return growth if union.append(view_key, token, source, reserve) else None
        except BaseException:
            with self.lock:
                self.invalid = True
            raise
        finally:
            if source is not None:
                source.close()

    def seal(self):
        with self.lock:
            if self.invalid or self.sealed:
                raise RuntimeError('Cannot seal an invalid or already sealed packed handoff')
            cutoffs = {}
            for cutoff, union in sorted(self.unions.items()):
                if union.members:
                    cutoffs[str(cutoff)] = union.seal()
                else:
                    union.close()
                    (union.root / 'chunks.bin').unlink()
                    union.root.rmdir()
            write_json_atomic(self.root / 'sealed.json', dict(schema=SCHEMA, sweep_id=self.sweep_id,
                model=self.model, shape=list(self.shape), cutoffs=cutoffs), durable=False)
            self.sealed = True

    def close(self):
        for union in self.unions.values():
            union.close()


def _cutoff_path(cutoff):
    return f'conf_{cutoff:03d}.cvol'


def load_packed_handoff(root, cutoff, *, sweep_id, model, shape):
    if not root.exists():
        return None, {}
    if root.is_symlink():
        raise ValueError('Invalid packed handoff root')
    manifest = json.loads((root / 'sealed.json').read_text(encoding='utf-8'))
    if any(manifest.get(key) != value for key, value in
           dict(schema=SCHEMA, sweep_id=sweep_id, model=model, shape=list(shape)).items()):
        raise ValueError('Sealed packed handoff identity differs from this cutoff')
    record = manifest['cutoffs'].get(str(cutoff))
    if record is None:
        return None, {}
    path = root / _cutoff_path(cutoff)
    if _store_stamp(path) != record['files']:
        raise ValueError('Sealed packed handoff changed')
    members = record['members']
    if (not isinstance(members, dict) or not members
            or any(not isinstance(key, str) or not isinstance(token, str) or len(token) != 64
                   for key, token in members.items())):
        raise ValueError('Invalid sealed packed handoff membership')
    return NrrdLayerRef(
        key='private_packed_sweep_union', name='Private packed sweep union', path=path,
        shape=shape, storage_format=INTERNAL_PACKED_CVOL_FORMAT, model_name=model,
    ), members
