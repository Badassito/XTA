import numpy as np
import pytest

from XTA.interpolation import CTILE_INDEX_DTYPE
from XTA.packed_tilted_projection import _pull_tilted_encoded
from XTA.sparse_projection import _encoded_input_totals


def test_native_projection_rejects_invalid_cvol_kind_only_when_read():
    source_shape = np.array((1, 3, 1), np.int64)
    dims = np.array((0, 1, 1, 3, 1, 1, 3, 1, 3, 1, 0), np.int64)
    coeff = np.array((0., 0., 1., 1., 0., 0., 0., 1., 0., 1., 1., 1.), np.float64)
    bounds = np.array((0, 0, 0, 1, 3, 1), np.int64)
    output = np.zeros(1, np.uint8)
    payload = np.ones(1, np.uint8)
    index = np.zeros(1, CTILE_INDEX_DTYPE)
    index['kind'] = 2
    index['x1'] = index['y1'] = index['payload_size'] = index['payload_nbytes'] = 1
    with pytest.raises(ValueError, match='Invalid CVOL record kind'):
        _pull_tilted_encoded(payload, index, False, source_shape, output, 0, dims, coeff, bounds)
    output = np.zeros(0, np.uint8)
    assert _pull_tilted_encoded(payload, index, False, source_shape, output, 0, dims, coeff, bounds) == (0, 0)


@pytest.mark.parametrize('packed', [False, True])
def test_native_encoded_input_totals_rejects_invalid_cvol_kind(packed):
    index = np.zeros(1, CTILE_INDEX_DTYPE)
    index['kind'] = 255
    index['x1'] = index['y1'] = index['payload_size'] = index['payload_nbytes'] = 1
    with pytest.raises(ValueError, match='Invalid CVOL record kind'):
        _encoded_input_totals(np.ones(1, np.uint8), index, packed)
