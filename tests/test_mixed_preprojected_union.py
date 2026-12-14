"""Mixed reduced-grid and output-grid cutoff layers retain physical-group semantics."""
from dataclasses import replace

import numpy as np
import pytest

from XTA import finalization
from XTA.interpolation import INTERNAL_PACKED_CVOL_FORMAT, NrrdLayerRef, write_raw_bbox_mask_store
from XTA.media import resize_binary_plane_to_output_xy
from XTA.native_cpu import kernels


def _layer(folder, key, mask):
    path = folder / f'{key}.cvol'
    write_raw_bbox_mask_store(mask, path, format_name=INTERNAL_PACKED_CVOL_FORMAT)
    return NrrdLayerRef(key=key, name=key, path=path, shape=mask.shape,
                        storage_format=INTERNAL_PACKED_CVOL_FORMAT)


@pytest.mark.parametrize('workers', [1, 3])
def test_mixed_union_packs_native_refs_and_preserves_physical_restore_groups(tmp_path, monkeypatch, workers):
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: True)
    shape = (2, 2, 3)
    native = np.zeros(shape, np.uint8)
    native[1, 1, 2] = 1
    native_refs = [_layer(tmp_path, f'native-{i}', native) for i in range(2)]

    # Two pixels in a 32x32 area bin round to zero individually; four round
    # to one. The two first-column sources belong to the same physical group.
    # The two second-column sources belong to different physical groups.
    def sparse_pair(column, prefix):
        a = np.zeros((2, 64, 96), np.uint8)
        b = np.zeros_like(a)
        left = 32 * column
        a[0, 0, left:left + 2] = 1
        b[0, 31, left + 30:left + 32] = 1
        return (_layer(tmp_path, prefix + '-a', a), _layer(tmp_path, prefix + '-b', b))

    together = sparse_pair(0, 'together')
    apart = sparse_pair(1, 'apart')
    groups = ((native_refs[0],), (*together, native_refs[1]), (apart[0],), (apart[1],))
    reference = np.zeros(shape, np.uint8)
    for group in groups:
        finalization._union_projected_layer_refs_grouped_into_volume(group, reference, workers=workers)
    assert np.count_nonzero(reference) == 2
    assert reference[0, 0, 0] == reference[1, 1, 2] == 1
    assert reference[0, 0, 1] == 0

    packed_refs = []
    assemble = finalization.try_assemble_preprojected_packed_union

    def record_bulk(refs, *args, **kwargs):
        packed_refs.extend(ref.key for ref in refs)
        return assemble(refs, *args, **kwargs)

    monkeypatch.setattr(finalization, 'try_assemble_preprojected_packed_union', record_bulk)
    destination = np.zeros(shape, np.uint8)
    receipt = finalization.try_assemble_preprojected_union_groups(groups, destination, workers=workers)
    assert native_refs[0].key in packed_refs
    assert receipt.volume is destination
    assert receipt.count_source == 'mixed_packed_union_count'
    assert receipt.foreground_voxels == int(np.count_nonzero(reference))
    np.testing.assert_array_equal(destination, reference)


def test_empty_native_and_nonempty_reduced_cannot_yield_an_empty_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: True)
    destination = np.zeros((3, 3, 5), np.uint8)
    empty = _layer(tmp_path, 'empty', destination)
    reduced = np.zeros((2, 2, 3), np.uint8)
    reduced[1, 1, 2] = 1
    ref = _layer(tmp_path, 'nonempty', reduced)
    expected = np.zeros_like(destination)
    finalization._union_projected_layer_refs_grouped_into_volume((ref,), expected)
    assert expected.any()
    result = finalization.try_assemble_preprojected_union_groups(((empty,), (ref,)), destination, workers=2)
    assert result.foreground_voxels == int(np.count_nonzero(expected))
    assert result.count_source == 'mixed_packed_union_count'
    np.testing.assert_array_equal(destination, expected)


def test_native_only_keeps_original_count_and_refusal_leaves_destination_untouched(tmp_path, monkeypatch):
    destination = np.zeros((2, 3, 7), np.uint8)
    values = np.zeros_like(destination)
    values[:, 1, 1:4] = 1
    native = _layer(tmp_path, 'native', values)
    reduced = _layer(tmp_path, 'reduced', np.ones((1, 2, 3), np.uint8))
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: True)
    result = finalization.try_assemble_preprojected_union_groups(((native,),), destination, workers=1)
    assert result.count_source == 'packed_union_expansion' and result.foreground_voxels == 6
    np.testing.assert_array_equal(destination, values)
    marker = np.full_like(destination, 127)
    for groups in ((), ((reduced,),), ((replace(native, storage_format='raw_u8'),),)):
        assert finalization.try_assemble_preprojected_union_groups(groups, marker, workers=1) is None
        assert (marker == 127).all()
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: False)
    assert finalization.try_assemble_preprojected_union_groups(((native,), (reduced,)), marker, workers=1) is None
    assert (marker == 127).all()


def test_missing_later_reduced_store_cannot_produce_a_success_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: True)
    destination = np.zeros((3, 2, 5), np.uint8)
    native = _layer(tmp_path, 'native', np.ones_like(destination))
    missing = replace(native, key='missing', path=tmp_path/'missing.cvol', shape=(3, 1, 4))
    with pytest.raises((FileNotFoundError, OSError, ValueError)):
        finalization.try_assemble_preprojected_union_groups(((native,), (missing,)), destination, workers=1)


def test_packed_nearest_crop_matches_global_indices_and_preserves_other_bits():
    rng = np.random.default_rng(492015)
    for h, w, out_h, out_w in (
        (3, 1, 5, 17), (9, 19, 9, 19), (7, 13, 4, 25), (8, 17, 15, 8),
        (6, 32, 13, 32), (12, 23, 12, 29), (9, 25, 16, 40),
    ):
        for _ in range(45):
            y0, x0 = rng.integers((h, w))
            y1, x1 = rng.integers((y0 + 1, x0 + 1), (h + 1, w + 1))
            mask = np.zeros((h, w), dtype=np.uint8)
            inside = mask[y0:y1, x0:x1]
            inside[:] = rng.integers(0, 2, size=inside.shape)
            crop = np.packbits(inside, axis=1, bitorder='little')
            if inside.shape[1] % 8:
                crop[:, -1] |= np.uint8((255 << (inside.shape[1] % 8)) & 255)
            original = rng.integers(0, 2, size=(out_h, out_w), dtype=np.uint8)
            packed = np.packbits(original, axis=1, bitorder='little')
            expected = original | resize_binary_plane_to_output_xy(mask, out_h, out_w)
            kernels.or_packed_nearest_crop(packed, crop, y0, x0, x1 - x0, h, w, out_w)
            np.testing.assert_array_equal(packed, np.packbits(expected, axis=1, bitorder='little'))


def test_packed_nearest_crop_rejects_unsafe_inputs_before_writing():
    target = np.zeros((4, 2), np.uint8)
    crop = np.full((2, 1), 255, np.uint8)
    for invalid in (
        (target[:2, :1].copy(), -1, 0, 4, 3, 8, 12),
        (target[:2, :1], 0, 0, 4, 3, 8, 12),
        (target[:2], 0, 0, 12, 3, 12, 12),
        (crop, 2, 0, 4, 3, 8, 12),
        (crop, 0, 7, 2, 3, 8, 12),
        (crop, 0, 0, 12, 3, 16, 12),
        (crop, 0, 0, 4, 3, 8, 17),
        (crop, 0, 0, 4, 4, 14, 12),
        (crop, 0, 0, 4, 1 << 32, 8, 12),
    ):
        with pytest.raises(ValueError):
            kernels.or_packed_nearest_crop(target, *invalid)
        assert not target.any()


@pytest.mark.parametrize('workers', [1, 3])
@pytest.mark.parametrize('source_shape', [(4, 11, 17), (9, 7, 17), (1, 19, 27), (3, 35, 11)])
def test_sparse_group_merges_without_dense_restore_or_second_count(
        tmp_path, monkeypatch, workers, source_shape):
    shape = (4, 19, 27)
    native = np.zeros(shape, np.uint8)
    native[2, 7:12, 8:14] = 1
    original = _layer(tmp_path, 'source', native)
    empty = _layer(tmp_path, 'empty', np.zeros(source_shape, np.uint8))
    members = []
    for i in range(2):
        reduced = np.zeros(source_shape, np.uint8)
        reduced[0, 1, 1 + i] = 1
        if source_shape[0] > 1:
            reduced[-1, -2:, -3:] = 1
        reduced[source_shape[0] // 2, 3:5, 5 + i:8 + i] = 1
        members.append(_layer(tmp_path, f'reduced{i}', reduced))
    group = (*members, empty, _layer(tmp_path, 'overlap', native))
    expected = native.copy()
    finalization._union_projected_layer_refs_grouped_into_volume(
        group, expected, workers=1, desc='Reference group')

    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: True)
    monkeypatch.setattr(finalization, '_finish_restored_union',
                        lambda *_: pytest.fail('Sparse group took the dense restore path'))
    metrics = {}
    monkeypatch.setattr(finalization.runtime_telemetry(), 'gauge', metrics.__setitem__)
    actual = np.zeros(shape, np.uint8)
    receipt = finalization.try_assemble_preprojected_union_groups(
        ((original,), group), actual, workers=workers)
    assert receipt.count_source == 'mixed_packed_union_count'
    assert receipt.foreground_voxels == np.count_nonzero(expected)
    np.testing.assert_array_equal(actual, expected)
    routes = metrics['tta.preprojected_union.restore_groups']
    assert routes['packed'] == 1 and 0 < routes['packed_visit_bound'] < actual.size


def test_packed_and_dense_restore_coexist_without_double_counting(tmp_path, monkeypatch):
    shape = (4, 19, 27)
    original = _layer(tmp_path, 'native', np.zeros(shape, np.uint8))
    # Corners create maximum-size boxes even with only two foreground voxels.
    corners = np.zeros((9, 13, 21), np.uint8)
    corners[:, 0, 0] = corners[:, -1, -1] = 1
    broad = _layer(tmp_path, 'corners', corners)
    sparse = np.zeros_like(corners)
    sparse[4, 5:7, 6:9] = 1
    nearest = _layer(tmp_path, 'nearest', sparse)
    area_mask = np.zeros((4, 38, 54), np.uint8)
    area_mask[0, :2, :2] = 1
    area = _layer(tmp_path, 'area', area_mask)
    groups = ((original,), (broad,), (nearest,), (area,))
    expected = np.zeros(shape, np.uint8)
    for group in groups:
        finalization._union_projected_layer_refs_grouped_into_volume(group, expected)
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: True)
    metrics = {}
    monkeypatch.setattr(finalization.runtime_telemetry(), 'gauge', metrics.__setitem__)
    actual = np.zeros(shape, np.uint8)
    receipt = finalization.try_assemble_preprojected_union_groups(groups, actual, workers=3)
    assert receipt.foreground_voxels == np.count_nonzero(expected)
    np.testing.assert_array_equal(actual, expected)
    routes = metrics['tta.preprojected_union.restore_groups']
    assert routes['packed'] == routes['area'] == routes['broad'] == 1


def test_failed_packed_restore_keeps_destination_unmodified_and_closes_readers(tmp_path, monkeypatch):
    shape = (3, 9, 17)
    native = _layer(tmp_path, 'native', np.ones(shape, np.uint8))
    reduced = np.zeros((2, 7, 9), np.uint8)
    reduced[0, 1, 3] = reduced[1, -1, -1] = 1
    ref = _layer(tmp_path, 'reduced', reduced)
    (ref.path / 'chunks.bin').write_bytes(b'\x01')
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda _required: True)
    original_close = finalization.RawBBoxMaskStore.close
    closed = []

    def close(store):
        closed.append(store.root)
        original_close(store)

    monkeypatch.setattr(finalization.RawBBoxMaskStore, 'close', close)
    output = np.zeros(shape, np.uint8)
    with pytest.raises(OSError, match='short read'):
        finalization.try_assemble_preprojected_union_groups(((native,), (ref,)), output, workers=2)
    assert not output.any()
    assert closed == [native.path, ref.path]


def test_destination_cannot_alias_projected_payload(tmp_path):
    shape = (2, 4, 7)
    native = _layer(tmp_path, 'native', np.ones(shape, np.uint8))
    ref = _layer(tmp_path, 'reduced', np.ones((2, 24, 24), np.uint8))
    path = ref.path / 'chunks.bin'
    before = path.read_bytes()
    target = np.memmap(path, mode='r+', shape=shape, dtype=np.uint8)
    assert finalization.try_assemble_preprojected_union_groups(
        ((native,), (ref,)), target, workers=1) is None
    assert path.read_bytes() == before


def test_admission_charges_indexes_per_group_and_preserves_the_other_route(tmp_path, monkeypatch):
    shape = (4, 19, 27)
    original = _layer(tmp_path, 'native', np.zeros(shape, np.uint8))
    small = np.zeros((1, 8, 9), np.uint8)
    small[0, 3, 1] = 1
    large = np.zeros((20, 8, 9), np.uint8)
    large[4, 3, 1] = large[-1, 5, 6] = 1
    groups = ((original,), (_layer(tmp_path, 'large', large),), (_layer(tmp_path, 'small', small),))
    # 2,052 B destination, 304 B packed, 72 B metadata, and either 48 B
    # or 960 B of index. Only the larger index exceeds this allowance.
    monkeypatch.setattr(finalization, 'should_use_in_memory_workspace', lambda value: value <= 2500)
    metrics = {}
    monkeypatch.setattr(finalization.runtime_telemetry(), 'gauge', metrics.__setitem__)
    expected = np.zeros(shape, np.uint8)
    for group in groups:
        finalization._union_projected_layer_refs_grouped_into_volume(group, expected)
    actual = np.zeros(shape, np.uint8)
    receipt = finalization.try_assemble_preprojected_union_groups(groups, actual, workers=3)
    np.testing.assert_array_equal(actual, expected)
    assert receipt.foreground_voxels == np.count_nonzero(expected)
    routes = metrics['tta.preprojected_union.restore_groups']
    assert routes['workspace'] == routes['packed'] == 1
