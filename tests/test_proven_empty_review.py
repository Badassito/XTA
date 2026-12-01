"""A live empty proof bypasses raster reads without trusting absent stores."""
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from XTA import assembly, outputs
from XTA.interpolation import INTERNAL_PACKED_CVOL_FORMAT, NrrdLayerRef, RawBBoxMaskStore


SHAPE = (2, 8, 10)
EMPTY_EXTENT = (0, -1, 0, -1, 0, -1)


def _write_review_layer(ref, root, mirror_shape):
    mirror_path = root / 'preview.nrrd'
    mirrors = [] if mirror_shape is None else [(mirror_shape, mirror_path)]
    mirror_review_paths = {} if mirror_shape is None else {str(mirror_path): root / 'preview.packed'}
    plans = {}
    outputs.write_sink_layer_files(
        ref, SHAPE, root / 'native.nrrd', mirrors,
        segment_name='Detector', segment_color=(1., 0., 0.), z_shards=1, layout='full',
        raster_plan=outputs._nrrd_raster_plan(ref, SHAPE), mirror_raster_plans={}, plan_receipt=plans,
        write_native=False, native_review_path=root / 'native.packed',
        mirror_review_paths=mirror_review_paths, mirror_nrrd_paths=(),
    )
    return plans


@pytest.mark.parametrize('mirror_shape', [None, (1, 3, 5)])
def test_immutable_proven_empty_layer_stages_exact_grids_without_source_work(tmp_path, monkeypatch, mirror_shape):
    submitted = []
    sink = SimpleNamespace(submit_layer=lambda ref, suffix: submitted.append(ref))
    monkeypatch.setattr(assembly, 'nrrd_layer_sink', lambda: sink)

    def unexpected_source_work(*args, **kwargs):
        pytest.fail('A proven-empty layer should not open or scan the source or negotiate a GPU mirror')

    for function in ('_open_nrrd_layer_ref', 'compute_segment_extent_zyx', '_try_create_gpu_mirror_tee'):
        monkeypatch.setattr(outputs, function, unexpected_source_work)
    foreground = np.zeros(SHAPE, np.uint8)
    foreground.flags.writeable = False
    ref = assembly.materialize_nrrd_global_layer(
        foreground, model_name='detector', source='global', mask_kind='union', temp_dir=tmp_path,
        include_empty=True, known_has_foreground=False, volume_is_immutable=True,
    )
    assert submitted == [ref]
    plans = _write_review_layer(ref, tmp_path, mirror_shape)
    expected = [('native.packed', SHAPE)]
    if mirror_shape is not None:
        assert str(tmp_path / 'preview.nrrd') in plans
        expected.append(('preview.packed', mirror_shape))

    for name, shape in expected:
        with closing(RawBBoxMaskStore.open(tmp_path / name)) as store:
            assert store.shape == shape
            assert tuple(store.meta['segment_extent_ijk']) == EMPTY_EXTENT
            assert all(store.decode_slice_crop(z) is None for z in range(shape[0]))
    assert not list(tmp_path.glob('*.nrrd'))


def test_empty_extent_cannot_seal_a_review_from_a_missing_backing_store(tmp_path):
    ref = NrrdLayerRef(
        key='detector', name='Detector', path=tmp_path / 'missing', shape=SHAPE,
        dtype='uint8', storage_format=INTERNAL_PACKED_CVOL_FORMAT, model_name='detector',
        view_name='transverse', view_family='orthogonal', source='view', mask_kind='union',
        pass_index=0, stage='review', description='', segment_extent_ijk=EMPTY_EXTENT,
        segment_extent_shape_tyx=SHAPE, segment_extent_source='raw_bbox_cvol_index',
    )
    with pytest.raises(FileNotFoundError):
        _write_review_layer(ref, tmp_path, None)
    assert not (tmp_path / 'native.packed').exists()
