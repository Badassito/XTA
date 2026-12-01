from pathlib import Path

import numpy as np
import pytest

from XTA import media, outputs


@pytest.mark.parametrize('dtype', [np.uint8, np.bool_])
@pytest.mark.parametrize('out_t', [1, 3, 8, 15])
def test_t_only_restore_matches_normalized_output_reader_without_xy_planes(monkeypatch, dtype, out_t):
    initial = np.random.default_rng(55).choice([0, 0, 1, 97, 128, 255], (7, 5, 36))
    source = initial.astype(dtype)[::-1, ::2, 1::2]
    output_shape = (out_t, *source.shape[1:])
    expected = np.stack([outputs._read_layer_slice_in_output_shape(source, output_shape, z) != 0
                         for z in range(out_t)]).astype(np.uint8)

    def allocate(**kwargs):
        return np.full(kwargs['shape'], 173, dtype=kwargs['dtype'])

    monkeypatch.setattr(media, 'allocate_workspace_array', allocate)

    def unexpected_xy_resize(*args):
        raise AssertionError('A pure T transform does not need an XY temporary')

    monkeypatch.setattr(media, 'resize_binary_plane_to_output_xy', unexpected_xy_resize)
    actual = media.restore_mask_volume_to_original_shape(source, output_shape, Path('unused'), workers=2)
    np.testing.assert_array_equal(actual, expected)
