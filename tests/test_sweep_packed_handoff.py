"""Scoped producer-to-consumer packed union ownership and exactness."""
from contextlib import closing
import errno
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from XTA.geometry import ViewInfo
from XTA.interpolation import INTERNAL_PACKED_CVOL_FORMAT, NrrdLayerRef, RawBBoxMaskStore, write_raw_bbox_mask_store
from XTA.outputs import NrrdLayerSink
from XTA.reconciliation_policy import load_reconciliation_policy, resolve_reconciliation
from XTA.reconciliation_runtime import reconcile_tta_layers
from XTA.sweep_packed_handoff import PackedSweepHandoff, load_packed_handoff, stock_additive_union
from XTA.tta_sweep_view_publication import ViewMajorPublication, branch_run_id


CUTS = (50, 70, 100)
SHAPE = (3, 8, 19)


def owner(root, cutoff, enabled=True):
    branch = root / 'family' / 'confidence_cutoffs' / f'conf_{cutoff:03d}'
    sink = NrrdLayerSink(nrrd_dir=branch / 'nrrd', stem='case', output_shape_tyx=SHAPE, max_workers=2,
                        run_id=branch_run_id('packed-case', cutoff))
    publication = ViewMajorPublication(
        family_root=root / 'family', workspace=root / 'work', sweep_id='packed-case',
        cutoffs_hundredths=CUTS, current_cutoff=cutoff, scalar_sink=sink, source_shape_tyx=SHAPE,
        model_name='detector', task='segment', min_conf=0., confidence_floor_by_backend={'gpu': .5},
    )
    publication.configure_packed_handoff(enabled)
    return publication, sink


def component_view(name):
    return ViewInfo(name=name, num_slices=SHAPE[0], src_h=SHAPE[1], src_w=SHAPE[2], pad_mode='clamp',
                    family='orthogonal', physical_view_name='transverse', full_t=SHAPE[0],
                    full_h=SHAPE[1], full_w=SHAPE[2])


def source_ref(tmp_path, data, name, *, storage=INTERNAL_PACKED_CVOL_FORMAT):
    path = tmp_path / f'{name}.cvol'
    write_raw_bbox_mask_store(data, path, format_name=storage)
    return NrrdLayerRef(key=name, name=name, path=path, shape=tuple(data.shape),
        storage_format=storage, model_name='detector', view_name=name,
        physical_view_name=name, source='fullframe', mask_kind='yolo', stage='pre_interpolation')


def stock_settings():
    path = Path(__file__).resolve().parents[1] / 'XTA/examples/external_reconciliation/union.py'
    return resolve_reconciliation(SimpleNamespace(reconciliation=path, reconciliation_memory_mib=8))


def test_packed_sweep_uses_published_outputs_and_one_exact_private_union(tmp_path, monkeypatch):
    from XTA.finalization import try_assemble_preprojected_union_groups
    monkeypatch.delenv('XTA_YOLO_SWEEP_PROJECTED_GIB', raising=False)
    monkeypatch.setenv('YOLO_TTA_GPU_BACKPROJECT', '0')
    monkeypatch.setattr('XTA.finalization.should_use_in_memory_workspace', lambda amount: True)
    producer, floor = owner(tmp_path, 50)
    view = component_view('transverse__tta_a0')
    target = np.zeros(SHAPE, dtype=np.uint8)
    target[0, 2:5, 7:15] = 1
    target[2, 1:4, 17:] = 1
    empty = np.zeros(SHAPE[1:], dtype=np.uint8)
    try:
        projected = producer.publish_view_family(
            view, native_shape=SHAPE, read_mask_plane=lambda cutoff, z: target[z] if cutoff == 70 else empty,
            read_score_plane=None, counts_by_cutoff={70: 2, 100: 0},
        )
        assert projected[100] is None
        assert not hasattr(projected[70], 'path')
        assert not list((tmp_path / 'work/view_publication/projected').rglob('*.cvol'))
        branch = tmp_path / 'family/confidence_cutoffs/conf_070/nrrd'
        assert len(list(branch.glob('*.seg.nrrd'))) == 1
        producer.finish_floor()
    finally:
        producer.close()
        floor.shutdown()
    consumer, sink = owner(tmp_path, 70)
    try:
        ref, predictions = consumer.adopt_view(view)
        assert ref is None and predictions == 2
        descriptor, = consumer.packed_components
        assert not hasattr(descriptor, 'path')
        assert descriptor.view_name == view.name
        consumer.finish_floor()
        packed = try_assemble_preprojected_union_groups(
            ((consumer.packed_union_ref,),), np.zeros(SHAPE, dtype=np.uint8), workers=1,
        )
        assert packed is not None
        np.testing.assert_array_equal(packed.volume, target)
        cfg = stock_settings()
        policy = load_reconciliation_policy(cfg)
        assert stock_additive_union(cfg, policy)
        options = dict(
            views=[view], source_shape_tyx=SHAPE, processing_shape_tyx=SHAPE,
            settings=cfg, output_dir=tmp_path / 'report', workspace=tmp_path / 'reconciliation',
            assembled_union=packed.volume, packed_union=packed, publish_report=False,
        )
        result, report = reconcile_tta_layers([], policy=policy, packed_components=(descriptor,), **options)
        np.testing.assert_array_equal(result, target)
        assert report['layer_count'] == 1
        assert report['counts']['retained_voxels'] == int(target.sum())
        assert report['execution']['component_payload_reads'] == 0
        assert f'detector/{descriptor.key}' in report['layers']
        with pytest.raises(ValueError, match='prepared stock additive union'):
            reconcile_tta_layers([], policy=dict(policy, decide=lambda *args: None),
                                 packed_components=(descriptor,), **options)
    finally:
        consumer.close()
        sink.shutdown()


def test_unfunded_cutoff_and_non_native_layers_keep_original_stores(tmp_path, monkeypatch):
    monkeypatch.setattr('XTA.runtime.path_is_memory_backed', lambda path: False)
    shape = SHAPE
    native = np.zeros(shape, dtype=np.uint8)
    native[:, 2:4, 5:9] = 1
    ref = source_ref(tmp_path, native, 'native')
    reduced = source_ref(tmp_path, native[:, :, :9].copy(), 'reduced')
    root = tmp_path / 'packed'
    handoff = PackedSweepHandoff(root, shape, 'case', 'detector', (70, 90))
    try:
        assert handoff.append(70, 'view', 'a' * 64, ref, 1) is None
        assert handoff.append(70, 'view', 'a' * 64, ref, 1) is None
        assert handoff.append(90, 'view', 'b' * 64, reduced, 1_000_000) is None
        assert ref.path.is_dir() and reduced.path.is_dir()
        handoff.seal()
        assert load_packed_handoff(root, 70, sweep_id='case', model='detector', shape=shape) == (None, {})
    finally:
        handoff.close()


def test_covering_two_overlapping_crops_and_exact_cutoff_union(tmp_path, monkeypatch):
    monkeypatch.setattr('XTA.runtime.path_is_memory_backed', lambda path: False)
    left = np.zeros(SHAPE, dtype=np.uint8)
    right = np.zeros_like(left)
    left[:, 3:6, 1:10] = 1
    right[1:, 4:7, 5:19] = 1
    root = tmp_path / 'packed'
    handoff = PackedSweepHandoff(root, SHAPE, 'case', 'detector', (70, 90))
    try:
        assert handoff.append(70, 'left', 'a' * 64, source_ref(tmp_path, left, 'left'), 1_000_000) == 72
        assert handoff.append(70, 'right', 'b' * 64, source_ref(tmp_path, right, 'right'), 0) == 0
        with pytest.raises(FileNotFoundError):
            load_packed_handoff(root, 70, sweep_id='case', model='detector', shape=SHAPE)
        handoff.seal()
        ref, members = load_packed_handoff(root, 70, sweep_id='case', model='detector', shape=SHAPE)
        assert members == {'left': 'a' * 64, 'right': 'b' * 64}
        with closing(RawBBoxMaskStore.open(ref.path)) as store:
            actual = np.stack([store.decode_slice(z) for z in range(SHAPE[0])])
        np.testing.assert_array_equal(actual, left | right)
        with (ref.path / 'chunks.bin').open('ab') as stream:
            stream.write(b'\0')
        with pytest.raises(ValueError, match='changed'):
            load_packed_handoff(root, 70, sweep_id='case', model='detector', shape=SHAPE)
    finally:
        handoff.close()


def test_enospc_declines_before_creating_any_consumable_generation(tmp_path, monkeypatch):
    monkeypatch.setattr('XTA.runtime.path_is_memory_backed', lambda path: False)
    def fail(*args):
        raise OSError(errno.ENOSPC, 'injected preallocation error')
    monkeypatch.setattr('XTA.sweep_packed_handoff._allocate_slots', fail)
    root = tmp_path / 'packed'
    handoff = PackedSweepHandoff(root, SHAPE, 'case', 'detector', (70,))
    ref = source_ref(tmp_path, np.ones(SHAPE, dtype=np.uint8), 'native')
    try:
        assert handoff.append(70, 'view', 'x' * 64, ref, 1_000_000) is None
        assert handoff.storage_bytes == 0
        assert ref.path.is_dir()
        handoff.seal()
        assert [path.name for path in root.iterdir()] == ['sealed.json']
        assert load_packed_handoff(root, 70, sweep_id='case', model='detector', shape=SHAPE) == (None, {})
    finally:
        handoff.close()
