"""Authenticate worker manifest bytes and preserve complete annotated planes."""
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from XTA.lta_execution import _hard_positive_volume, _load_chain_manifest, _restore_authoritative_slices
from XTA.lta_outputs import LtaRecompositionOp
from XTA.lta_postprocessing import _parallel_apply_layer
from XTA.lta_tiles import rasterize_polygons_to_shape
from XTA.lta_union_artifacts import read_union_array
from XTA.lta_workers import LtaWorkerResult


def test_chain_manifest_parses_the_authenticated_bytes_after_file_replacement(tmp_path, monkeypatch):
    path = (tmp_path / 'manifest.json').resolve()
    authentic = b'{"status":"complete","work_id":"chain","union":"verified"}'
    replacement = b'{"status":"complete","work_id":"chain","union":"modified"}'
    path.write_bytes(authentic)
    result = LtaWorkerResult(
        work_id='chain', attempt_token='attempt', kind='chain', execution_device_id=0, worker_pid=1,
        artifact_path=str(path), artifact_sha256=hashlib.sha256(authentic).hexdigest(),
        artifact_size_bytes=len(authentic),
    )
    original_open = Path.open
    replaced = False

    def replace_after_first_read(open_path, mode='r', *args, **kwargs):
        nonlocal replaced
        if open_path == path and mode == 'rb' and not replaced:
            with original_open(open_path, mode, *args, **kwargs) as stream:
                snapshot = stream.read()
            path.write_bytes(replacement)
            replaced = True
            return io.BytesIO(snapshot)
        return original_open(open_path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', replace_after_first_read)
    assert _load_chain_manifest(result)['union'] == 'verified'
    assert path.read_bytes() == replacement
    with pytest.raises(RuntimeError, match='changed after completion'):
        _load_chain_manifest(result)


def test_chain_manifest_bounds_reads_by_the_authenticated_size(tmp_path, monkeypatch):
    path = tmp_path / 'manifest.json'
    path.write_bytes(b'replaced')
    result = SimpleNamespace(artifact_path=str(path), artifact_size_bytes=32,
                             artifact_sha256='0' * 64)
    reads = []

    class BoundedSource(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            assert size == 33
            return super().read(size)

    monkeypatch.setattr(Path, 'open', lambda *_args, **_kwargs: BoundedSource(b'x' * 64))
    with pytest.raises(RuntimeError, match='changed after completion'):
        _load_chain_manifest(result)
    assert reads == [33]


def test_sparse_authoritative_planes_restore_negatives_and_recompose_exactly(tmp_path):
    shape = (5, 17, 23)
    positive, background = 3, 1
    source = SimpleNamespace(frame_count=shape[0], height=shape[1], width=shape[2])
    polygon = SimpleNamespace(points=((.32, .23), (.57, .26), (.41, .44)))
    annotations = (
        SimpleNamespace(frame_position=positive, polygons=(polygon,)),
        SimpleNamespace(frame_position=background, polygons=()),
    )
    manual = np.zeros(shape, np.uint8)
    manual[positive] = rasterize_polygons_to_shape((polygon,), height=shape[1], width=shape[2])
    artifact = _hard_positive_volume(source, annotations, path=tmp_path / 'hard-positive.pack')
    assert artifact.size_bytes < manual[0].nbytes
    np.testing.assert_array_equal(read_union_array(artifact), manual)

    initial = (np.indices(shape).sum(axis=0) % 2).astype(np.uint8)
    restored = initial.copy()
    _restore_authoritative_slices(restored, artifact, (background, positive))
    expected = initial.copy()
    expected[background] = 0
    expected[positive] = manual[positive]
    np.testing.assert_array_equal(restored, expected)

    for operation, expected in (
        (LtaRecompositionOp.SELECT, manual),
        (LtaRecompositionOp.UNION, initial | manual),
        (LtaRecompositionOp.SUBTRACT_FROM_PREVIOUS_CHECKPOINT, initial & (1 - manual)),
    ):
        result = initial.copy()
        _parallel_apply_layer(result, artifact, operation, workers=2, layer_id='manual')
        np.testing.assert_array_equal(result, expected, err_msg=operation.value)
