"""Selected layer formats share the established raster and sweep handoff."""
from dataclasses import replace
from contextlib import closing
import io
from pathlib import Path
import threading

import numpy as np
import pytest

from XTA import nrrd_compression, outputs
from XTA.native_review_store import NativeReviewStore
from XTA.reconciliation_io import read_layer_manifest
from XTA.tta_sweep_view_publication import ViewMajorPublication, branch_run_id
from tests.test_nrrd_cropped_layers import SHAPE, _layers
from tests.test_tta_sweep_view_publication import SHAPE as SWEEP_SHAPE, publish


@pytest.fixture
def preview(monkeypatch):
    monkeypatch.setenv('YOLO_TTA_NRRD_GPU_MIRROR_TEE', '0')
    monkeypatch.setenv('YOLO_TTA_NRRD_LAYER_ZSHARDS', '1')
    monkeypatch.delenv('XTA_YOLO_SWEEP_XTAREVIEW_STAGE_ROOT', raising=False)
    codec = nrrd_compression._nrrd_member_codec_spec('zlib')
    monkeypatch.setattr(nrrd_compression, '_require_nrrd_member_codec', lambda **_: codec)
    return outputs.LowQualityDownbinSpec('0.5', '0p5', .5, (6, 15, 16))


def _sink(root, preview, *, full=(), cutoff=.405):
    return outputs.NrrdLayerSink(
        nrrd_dir=root / 'nrrd', stem='case', output_shape_tyx=SHAPE, max_workers=2,
        low_quality_specs=[preview] if preview is not None else [], low_quality_root=root / 'low_quality',
        run_id='run', full_quality_formats=full, cutoff=cutoff, source_path=Path('scan.mkv'),
        output_root=root, review_scratch_dir=root.parent / 'scratch',
    )


def _publish(sink, layers):
    try:
        for name, ref in layers:
            sink.submit_layer(ref, name)
        sink.wait()
    finally:
        sink.shutdown()
    return sink.write_manifest()


def _family_archive(sink, stage, destination):
    from XTA.confidence_sweep import _archive_inputs
    from XTA.sweep_publication import SweepArchiveWriter

    grids = {f'low_quality/{spec.token}': spec.output_shape_t_y_x for spec in sink.low_quality_specs}
    ownership = dict(xtareview_grids=list(sink.staged_review_grids()), xtareview_seals=sink.staged_review_seals())
    inputs = _archive_inputs(ownership, grids, stage, sink.cutoff_cent)
    assert not list(stage.rglob('*.xtareview'))
    writer = SweepArchiveWriter(destination, sweep_id='family', cutoffs=[sink.cutoff_cent],
                                expected_grids=grids, native_shape=sink.output_shape)
    try:
        writer.submit(sink.cutoff_cent, inputs)
        [record] = writer.finish()
    finally:
        writer.abort()
    return destination.parent / record['path']


@pytest.mark.parametrize('formats', [('xtareview',), ('nrrd', 'xtareview')])
def test_preview_without_native_files_keeps_exact_legacy_raster(tmp_path, preview, formats):
    sources = _layers(tmp_path / 'source')
    baseline = _sink(tmp_path / 'baseline', preview, full=('nrrd',))
    _publish(baseline, sources)
    candidate = _sink(tmp_path / 'candidate', replace(preview, formats=formats))
    assert _publish(candidate, sources) is None

    paths = candidate.published_paths()
    grid = 'low_quality/0p5'
    assert set(paths) == {grid}
    assert set(paths[grid]) == set(formats)
    assert not candidate.nrrd_dir.exists()
    assert bool(list((tmp_path / 'candidate').rglob('*.seg.nrrd'))) == ('nrrd' in formats)
    reference_manifest = baseline.published_paths()[grid]['nrrd']
    with read_layer_manifest(reference_manifest, workspace=tmp_path, include_all_layers=True) as reference:
        originals = {layer.metadata['segment_name']: layer.read_slab(0, reference.shape_tyx[0])
                     for layer in reference}
    with NativeReviewStore(paths[grid]['xtareview']) as store:
        assert store.shape == (6, 15, 16)
        assert store.source_record['confidence_threshold_exact'] == .405
        assert store.source_record['source_stem'] == 'scan'
        assert len(store.layers) == len(originals)
        for lid, layer in store.layers.items():
            actual = store.read_region(lid, store.cutoffs[0], tuple((0, n) for n in store.shape))
            np.testing.assert_array_equal(actual, originals[layer['name']])


def test_sweep_adopts_preview_archive_layer_without_native_files(tmp_path, monkeypatch, preview):
    stage = tmp_path / 'stage'
    monkeypatch.setenv('XTA_YOLO_SWEEP_XTAREVIEW_STAGE_ROOT', str(stage))
    spec = replace(preview, formats=('xtareview',))
    root = tmp_path / 'branch'
    sources = dict(_layers(tmp_path / 'source'))
    detector = replace(sources['live'], stage='pre_interpolation')
    producer = _sink(root, spec, cutoff=.8)
    try:
        layer_token = producer.submit_layer(detector, 'detector')
        receipt = producer.wait_published_layer(detector, 'detector', output_path=layer_token)
    finally:
        producer.shutdown()
    assert receipt['files']['native'] is None
    assert not layer_token.exists()
    assert set(receipt['files']['review']) == {'low_quality/0p5'}

    consumer = _sink(root, spec, cutoff=.8)
    wrong_format = {**receipt, 'files': {**receipt['files'], 'review': {}}}
    with pytest.raises(ValueError, match='review payloads'):
        consumer.adopt_published_layer(detector, wrong_format)
    assert consumer.layer_count() == 0
    assert consumer.adopt_published_layer(detector, receipt) == layer_token
    _publish(consumer, [('global', sources['global'])])
    assert consumer.staged_review_grids() == ('low_quality/0p5',)
    assert consumer.published_paths() == {}
    assert not root.exists()
    with NativeReviewStore(_family_archive(consumer, stage, tmp_path / 'family-review')) as store:
        assert store.cutoffs == (80,)
        assert sorted(layer['role'] for layer in store.layers.values()) == ['direct', 'global']


def test_native_archive_and_preview_nrrd_are_independent(tmp_path, preview):
    sources = _layers(tmp_path / 'sources')
    sink = _sink(tmp_path / 'mixed', replace(preview, formats=('nrrd',)), full=('xtareview',))
    assert _publish(sink, sources) is None
    products = sink.published_paths()
    assert set(products['native']) == {'xtareview'}
    assert set(products['low_quality/0p5']) == {'nrrd'}
    assert not sink.nrrd_dir.exists()
    assert not list((sink.output_root / 'low_quality').rglob('*.xtareview'))
    with NativeReviewStore(products['native']['xtareview']) as store:
        assert store.shape == SHAPE
        region = tuple((0, n) for n in SHAPE)
        mask = store.read_region(store.global_layer_id, store.cutoffs[0], region)
        np.testing.assert_array_equal(mask, dict(sources)['global'].live_array)


def test_eager_sweep_can_deliver_archive_only(tmp_path, monkeypatch, preview):
    from XTA import assembly
    from XTA.geometry import ViewInfo

    family, work = tmp_path / 'family', tmp_path / 'work'
    archive_stage = work / 'archives'
    monkeypatch.setenv('XTA_YOLO_SWEEP_XTAREVIEW_STAGE_ROOT', str(archive_stage))
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_ROLE', 'produce')
    preview = replace(preview, output_shape_t_y_x=(2, 4, 4), formats=('xtareview',))

    def make_owner(cutoff):
        branch = family / 'confidence_cutoffs' / f'conf_{cutoff:03d}'
        sink = outputs.NrrdLayerSink(
            nrrd_dir=branch / 'nrrd', stem='case', output_shape_tyx=SWEEP_SHAPE, max_workers=2,
            low_quality_specs=[preview], low_quality_root=branch / 'low_quality',
            run_id=branch_run_id('test', cutoff), full_quality_formats=(), cutoff=cutoff/100,
        )
        owner = ViewMajorPublication(
            family_root=family, workspace=work, sweep_id='test', cutoffs_hundredths=(50, 70, 100),
            current_cutoff=cutoff, scalar_sink=sink, source_shape_tyx=SWEEP_SHAPE,
            model_name='detector', task='segment', min_conf=0., confidence_floor_by_backend={'gpu': .5},
        )
        return owner, sink

    view = ViewInfo(name='transverse__tta_a0', num_slices=3, src_h=8, src_w=8,
                    pad_mode='pad', family='orthogonal', physical_view_name='transverse',
                    full_t=3, full_h=8, full_w=8, tta_aug_id='a0')
    owner, floor = make_owner(50)
    try:
        refs = publish(owner, view, score_lanes=False)
        assert refs[70] is not None
        owner.finish_floor()
    finally:
        owner.close()
        floor.shutdown()

    consumer, sink = make_owner(70)
    try:
        assert consumer.adopt_view(view) == (refs[70], 6)
        monkeypatch.setattr(assembly, 'nrrd_layer_sink', lambda: sink)
        mask = np.zeros(SWEEP_SHAPE, np.uint8)
        mask[:, 2:6, 2:6] = 1
        assembly.materialize_nrrd_global_layer(
            mask, model_name='detector', source='global', mask_kind='union',
            stage='final_output_after_all_postprocessing', temp_dir=work, include_empty=True,
            volume_is_immutable=True,
        )
        sink.write_manifest()
        assert not list(family.rglob('*.nrrd'))
        path = _family_archive(sink, archive_stage, tmp_path / 'family-review')
        with NativeReviewStore(path) as archive:
            assert len(archive.layers) == 2
            region = tuple((0, n) for n in archive.shape)
            layers = [archive.read_region(lid, 70, region) for lid in archive.layers]
            assert layers[0].any()
            np.testing.assert_array_equal(*layers)
    finally:
        sink.shutdown()
        consumer.close()


@pytest.mark.parametrize('damage', ['seal', 'payload'])
def test_late_contribution_failure_retires_writer_and_preserves_prior_publication(tmp_path, monkeypatch, damage):
    from XTA import review_layer_sources
    from XTA.confidence_sweep import _archive_inputs
    from XTA.review_archive import ReviewLayer, _metadata, write_review_archive
    from XTA.sweep_publication import SweepArchiveWriter
    from tests.test_review_archive import GEOMETRY

    shape = (2, 3, 13)
    mask = np.zeros(shape, np.uint8)
    mask[1, 1, [3, 4, 7]] = 1
    public = write_review_archive(
        tmp_path / 'previous.xtareview', review_id='scalar', grid_id='native', shape_tyx=shape,
        native_shape_tyx=shape, geometry=GEOMETRY, cutoffs_cent=(50,),
        layers=[ReviewLayer(dict(logical_id='global', role='global', cutoff_cent=50), lambda a, b: mask[a:b])],
    )
    before = public.read_bytes()
    stage = tmp_path / 'sources'
    grids, inputs = {'native': shape}, {}
    for cutoff in (50, 80):
        branch = stage / f'conf_{cutoff:03d}'
        source = branch / '.layers' / 'native' / 'global.cvol'
        review_layer_sources.stage_review_volume(source, mask)
        metadata = _metadata('scalar', 'native', shape, shape, GEOMETRY, (cutoff,), None, (2, 3, 8),
                             {'confidence_threshold_exact': cutoff / 100}, None)
        row = dict(filename='global', source='global', stage='final_output_after_all_postprocessing',
                   model_name='model', layer_key='global', suffix='global', segment_color_rgb=[1, 0, 0])
        descriptor = branch / 'native.contribution.json'
        seal = review_layer_sources.write_review_contribution(descriptor, entries=[row], paths=[source],
                                                             metadata=metadata)
        inputs[cutoff] = _archive_inputs(dict(xtareview_grids=['native'], xtareview_seals={'native': seal}),
                                         grids, stage, cutoff)
    assert not list(stage.rglob('*.xtareview'))
    if damage == 'payload':
        # Same length, count, bounding box and valid encoding. A metadata/stat
        # check alone would accept this moved voxel.
        payload = source / 'chunks.bin'
        assert payload.read_bytes() == b'\x13'
        payload.write_bytes(b'\x15')
    else:
        descriptor.write_bytes(descriptor.read_bytes() + b' ')
    started, resume = threading.Event(), threading.Event()
    read = review_layer_sources.read_review_contribution

    def gated_read(path, *args):
        if path.parent.name == 'conf_050':
            started.set()
            assert resume.wait(10)
        return read(path, *args)

    monkeypatch.setattr(review_layer_sources, 'read_review_contribution', gated_read)
    destination = tmp_path / 'family'
    writer = SweepArchiveWriter(destination, sweep_id='family', cutoffs=(50, 80), expected_grids=grids,
                                native_shape=shape)
    try:
        writer.submit(50, inputs[50])
        assert started.wait(10)
        writer.submit(80, inputs[80])
        assert not destination.exists()
        resume.set()
        with pytest.raises(ValueError, match='digest changed|differs from the scalar receipt'):
            writer.finish()
    finally:
        resume.set()
        writer.abort()
    assert not destination.exists()
    assert not list(tmp_path.glob('.review-archives.atomic-result-*'))
    assert public.read_bytes() == before


def test_streamed_crop_snapshot_uses_record_offsets_and_survives_last_owner(tmp_path):
    from XTA.interpolation import RawBBoxMaskStore
    from XTA.review_layer_sources import stage_review_volume

    shape = (4, 3, 13)
    mask = np.zeros(shape, np.uint8)
    mask[0, 1, [1, 3, 6]] = 1
    mask[3, 0:2, [4, 12]] = 1
    path = tmp_path / 'crops'
    stage_review_volume(path, mask)

    class Reads(io.BytesIO):
        def read(self, size=-1):
            assert size > 0
            requests.append((self.tell(), size))
            return super().read(size)

    requests = []
    with closing(RawBBoxMaskStore.open(path, mmap_payload=True)) as store:
        payload = (path / 'chunks.bin').read_bytes()
        with Reads(payload) as stream:
            # Empty positions do not touch the cursor. Nonempty positions can
            # be requested out of order through the same open descriptor.
            later = store.read_encoded_slice_crop(3, payload_stream=stream)[-1]
            assert store.read_encoded_slice_crop(1, payload_stream=stream) is None
            first = store.read_encoded_slice_crop(0, payload_stream=stream)[-1]
            assert requests == [(int(store.index[z]['offset']), int(store.index[z]['payload_size'])) for z in (3, 0)]
            stream.seek(0)
            stream.write(bytes(len(payload)))
        with Reads(payload[:-1]) as truncated, pytest.raises(OSError, match='short read'):
            store.read_encoded_slice_crop(3, payload_stream=truncated)
    assert not first.flags.writeable and not later.flags.writeable
    np.testing.assert_array_equal(np.unpackbits(first, axis=1, count=6, bitorder='little'), mask[0, 1:2, 1:7])
    np.testing.assert_array_equal(np.unpackbits(later, axis=1, count=9, bitorder='little'), mask[3, :2, 4:13])
