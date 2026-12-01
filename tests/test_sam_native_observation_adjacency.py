import numpy as np
from scipy import ndimage

from XTA.sam_bridge_planning import SamObservation, _adjacent_masks
from XTA.sam_observation_masks import _PackedObservationMask


def test_packed_and_strided_native_overlap_match_global_dilation():
    rng = np.random.default_rng(809)
    for offset_y in (-9, -6, -5, -1, 0, 6, 7, 10):
        for offset_x in (-9, -5, -4, -1, 0, 10, 11, 12):
            first = rng.random((7, 11)) < .18
            second = (rng.random((6, 5)) < .12)[:, ::-1]
            first[3, 5] = second[2, 2] = True
            first_frame, second_frame = np.zeros((40, 40), bool), np.zeros((40, 40), bool)
            x, y = 13 + offset_x, 13 + offset_y
            first_frame[13:20, 13:24] = first
            second_frame[y:y+6, x:x+5] = second
            expected = bool(np.any(ndimage.binary_dilation(first_frame, structure=np.ones((3, 3), bool)) & second_frame))
            a = SamObservation("a", 0, 1, 1, (13, 13, 20, 24), _PackedObservationMask.from_mask(first))
            b = SamObservation("b", 1, 1, 1, (y, x, y+6, x+5), second)
            assert _adjacent_masks(a, b) == expected
            assert _adjacent_masks(b, a) == expected
