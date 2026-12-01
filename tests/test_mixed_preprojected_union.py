"""Mixed reduced-grid and output-grid cutoff layers retain physical-group semantics."""
from dataclasses import replace

import numpy as np
import pytest

from XTA import finalization
from XTA.interpolation import INTERNAL_PACKED_CVOL_FORMAT, NrrdLayerRef, write_raw_bbox_mask_store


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
