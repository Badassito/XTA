"""Private packed staging for the selected editable review grids."""
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .interpolation import INTERNAL_PACKED_CVOL_FORMAT, IncrementalRawBBoxMaskStoreWriter, RawBBoxMaskStore
from .packed_dense_source import DENSE_PACKED_CONTROL_BYTES, MAX_DENSE_PACKED_BLOCK_SLICES, encode_dense_fields


# The input belongs to the caller. Bound the extra packed payload and control
# arrays together, including the writer's private snapshot of the numeric rows.
_REVIEW_PACK_PAYLOAD_BYTES = 1024**2 - DENSE_PACKED_CONTROL_BYTES


class DiscardedRaster:
    """Allow a mirror consumer to use the regular restore without a native file."""

    def write(self, payload):
        return memoryview(payload).nbytes

    def write_zeros(self, size):
        return size


class PackedReviewRaster:
    """Convert the ordered restore stream into a sealed, sparse binary layer."""

    def __init__(self, destination, shape):
        path = Path(destination)
        if path.exists():
            raise FileExistsError(f'Review layer staging already exists: {path}')
        self.shape = tuple(shape)
        self.slice_bytes = self.shape[1] * self.shape[2]
        plane_bound = int(self.shape[1]) * ((int(self.shape[2]) + 7) // 8)
        self._batch_slices = min(MAX_DENSE_PACKED_BLOCK_SLICES,
                                 _REVIEW_PACK_PAYLOAD_BYTES // max(1, plane_bound))
        self.position = 0
        self.writer = IncrementalRawBBoxMaskStoreWriter(
            shape=self.shape, store_dir=path, format_name=INTERNAL_PACKED_CVOL_FORMAT,
            desc='Editable review layer',
        )

    def write(self, payload):
        data = np.frombuffer(payload, dtype=np.uint8).reshape(-1, *self.shape[1:])
        start = self.position
        stop = start + len(data)
        if start < 0 or stop > self.shape[0]:
            raise ValueError(f'{self.writer.desc}: projection callback block [{start},{stop}) is out of range')
        if not self._batch_slices or not len(data) or self.writer.failed:
            self.writer.consume(start, data)
        else:
            try:
                for first in range(0, len(data), self._batch_slices):
                    count = min(self._batch_slices, len(data) - first)
                    fields, packed = encode_dense_fields(
                        data, first, count, output_first=start + first,
                        max_payload_bytes=_REVIEW_PACK_PAYLOAD_BYTES,
                    )
                    self.writer.consume_encoded_fields(start + first, fields, packed, packed=True)
                    del fields, packed  # Release this batch before allocating the next.
            except Exception as error:
                self.writer.abort(error)
                raise
        self.position = stop
        return data.nbytes

    def write_zeros(self, size):
        count, remainder = divmod(size, self.slice_bytes)
        if remainder:
            raise ValueError('Review staging expects complete raster planes')
        self.writer.consume_empty_range(self.position, count)
        self.position += count
        return size

    def finalize(self):
        return self.writer.finalize()

    def discard(self):
        self.writer.discard()


def stage_review_volume(destination, volume):
    """Store the mirror tee's exact output without writing an intermediate NRRD."""
    raster = PackedReviewRaster(destination, volume.shape)
    try:
        for start in range(0, len(volume), 16):
            raster.write(volume[start:start + 16])
        return raster.finalize()
    except BaseException:
        raster.discard()
        raise


def layer_file_identities(directory):
    from .tta_sweep_branch_manifest import layer_payload_identity

    return {name: layer_payload_identity(directory / name)
            for name in ('chunks.bin', 'index.bin', 'meta.json')}


def _layer_record(entry, cutoff, review_id, grid_id):
    from .sweep_publication import _identifier, _role

    role = _role(entry)
    logical_id = _identifier(entry['model_name'], entry['layer_key'] or entry['suffix'], entry['suffix'], role)
    return dict(entry, logical_id=logical_id, role=role, cutoff_cent=cutoff,
                segment_id='xta_' + _identifier(review_id, grid_id, cutoff, logical_id),
                color_rgb=entry['segment_color_rgb'])


def _source_digest(store):
    digest = hashlib.sha256(json.dumps(store.meta, sort_keys=True, allow_nan=False).encode())
    digest.update(store.index)
    return digest


def _open_layer(path, shape, *, mmap_payload):
    store = RawBBoxMaskStore.open(path, mmap_payload=mmap_payload)
    if store.shape != tuple(shape) or store.meta['format'] != INTERNAL_PACKED_CVOL_FORMAT:
        store.close()
        raise ValueError(f'Review layer source has the wrong shape or raster format: {path}')
    return store


def review_layers(entries, paths, shape, cutoff, review_id, grid_id, *, source_hashes=None):
    """Keep one packed source open through its last synchronous archive write."""
    from .review_archive import PackedReviewLayer

    for i, (entry, path) in enumerate(zip(entries, paths, strict=True)):
        record = _layer_record(entry, cutoff, review_id, grid_id)
        with ExitStack() as resources:
            store = resources.enter_context(closing(_open_layer(path, shape, mmap_payload=source_hashes is None)))
            positions = np.flatnonzero(store.index['kind'])
            read_crop = store.read_encoded_slice_crop
            if source_hashes is not None:
                digest = _source_digest(store)
                stream = resources.enter_context(store.chunks_path.open('rb'))

                def read_crop(z):
                    # Hash and retile the same immutable bytes from one open
                    # descriptor, even if the private source is later replaced.
                    crop = store.read_encoded_slice_crop(z, payload_stream=stream)
                    digest.update(crop[-1])
                    return crop

            yield PackedReviewLayer(record, positions, read_crop, tuple(store.meta['segment_extent_ijk']),
                                    store.meta['stats']['foreground_voxels'])
            if source_hashes is not None and digest.hexdigest() != source_hashes[i]:
                raise ValueError(f'Review contribution source digest changed: {path}')


def write_review_contribution(path, *, entries, paths, metadata):
    """Seal existing CVOLs into a small private handoff covered by the scalar receipt."""
    from .run_transport import _publish_fresh

    members = []
    for entry, source in zip(entries, paths, strict=True):
        version = layer_file_identities(source)
        with (closing(_open_layer(source, metadata['shape'], mmap_payload=False)) as store,
              store.chunks_path.open('rb') as stream):
            digest = _source_digest(store)
            for z in np.flatnonzero(store.index['kind']):
                digest.update(store.read_encoded_slice_crop(z, payload_stream=stream)[-1])
            members.append(dict(entry=entry, sha256=digest.hexdigest()))
        if layer_file_identities(source) != version:
            raise ValueError(f'Review layer changed while sealing its contribution: {source}')
    raw = json.dumps(dict(schema='xta.packed_review_contribution/1', metadata=metadata, members=members),
                     separators=(',', ':'), allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.review-seal-', dir=path.parent) as directory:
        stage = Path(directory) / 'contribution.json'
        stage.write_bytes(raw)
        _publish_fresh(stage, path)
    return hashlib.sha256(raw).hexdigest()


def read_review_contribution(path, expected_digest, source_dir):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError('Review contribution differs from the scalar receipt')
    document = json.loads(raw)
    if document['schema'] != 'xta.packed_review_contribution/1':
        raise ValueError('Invalid packed review contribution')
    metadata = document['metadata']
    members = document['members']
    entries = [member['entry'] for member in members]
    paths = []
    for entry in entries:
        name = entry['filename']
        if not name or Path(name).name != name or name in ('.', '..') or '/' in name or '\\' in name:
            raise ValueError('Review contribution has an invalid layer filename')
        source = source_dir / (name + '.cvol')
        if source.resolve() != source or any((source / part).is_symlink()
                                              for part in ('index.bin', 'chunks.bin', 'meta.json')):
            raise ValueError('Review contribution layer is outside its private grid directory')
        paths.append(source)
    layers = review_layers(entries, paths, metadata['shape'], metadata['cutoffs'][0], metadata['sweep_id'],
                           metadata['grid_id'], source_hashes=[member['sha256'] for member in members])
    return metadata, layers
