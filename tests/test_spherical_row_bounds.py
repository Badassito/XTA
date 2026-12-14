"""Conservative X spans must preserve the literal native spherical pull."""

import struct

import numpy as np
import pytest

from XTA.native_cpu import kernels
from XTA.spherical_geometry import cube_rotation


def _check_spans(source, radii, rotation, face, shape, work, z, limits, *,
                 boxes=None, rectangle=None, trim=(0, 0), ranks=True):
    height, width = shape[1:]
    rw, x0, y0 = (0, 0, 0) if rectangle is None else rectangle
    first, stop = trim[0], (height - y0) * (rw or width) - trim[1]

    def pull(start, end):
        return kernels.spherical_pull(
            source, radii, rotation, boxes if boxes is not None else np.empty((0, 4), np.int64),
            boxes is not None, *shape, *work, face, 32, -1, -2, 37, 35, *limits,
            z, start, end, rw, x0, y0, ranks,
        )

    # Short calls take the literal pixel path (no X clipping or shell hint).
    expected = np.concatenate([pull(i, min(i + 53, stop)) for i in range(first, stop, 53)])
    actual = pull(first, stop)
    np.testing.assert_array_equal(actual, expected)
    return actual


@pytest.mark.parametrize("face", range(6))
@pytest.mark.parametrize("direction,angle", [
    ("", 0), ("vertical", 30), ("horizontal", -30), ("horizontal", 45),
    ("horizontal", np.nextafter(45., 90.)),
])
def test_clipped_spherical_strips_preserve_all_faces_and_rank_addresses(face, direction, angle):
    rotation = np.array(cube_rotation(direction, angle)).reshape(3, 3)
    rng = np.random.default_rng(129 + face)
    source = rng.integers(1, 256, size=(41, 11, 30), dtype=np.uint8)[:, ::-1, ::2]
    source.flags.writeable = False
    radii = np.linspace(8., 48., len(source))
    boxes = np.tile(np.array([1, 10, 2, 14], np.int64), (len(source), 1))
    boxes[3::7] = 0
    # A cropped rectangle cut mid-row at both ends, odd/even axes and
    # restoration scale factors that differ in all three directions.
    occupied = 0
    for z in (6, 17, 29):
        result = _check_spans(source, radii, rotation, face, (35, 82, 193), (91, 97, 134),
                              z, (8., 48.), boxes=boxes, rectangle=(159, 17, 3), trim=(11, 26))
        occupied += np.count_nonzero(result)
    assert occupied
    nonmonotone = radii.copy()
    nonmonotone[7:10] = (17., 15., 15.)
    _check_spans(source != 0, nonmonotone, rotation, face, (35, 83, 192), (98, 85, 97),
                 18, (21., 33.), ranks=False)


@pytest.mark.parametrize("radius", [np.nextafter(32., 0.), 32., np.nextafter(32., np.inf)])
def test_spherical_radial_tangencies_survive_the_existing_ulp_tolerance(radius):
    source = np.full((2, 3, 5), 203, np.uint8)
    source[1] = 12
    shape = (1, 65, 193)
    # At y=32 only the center column is on this shell. Both radial
    # endpoints and the inward nearest-shell midpoint apply at once.
    got = _check_spans(source, np.array([31., 33.]), np.eye(3), 1, shape, shape, 0,
                       (radius, radius), rectangle=(193, 0, 64))
    expected = np.zeros(193, np.uint8)
    expected[96] = 203
    np.testing.assert_array_equal(got, expected)


def test_spherical_both_sides_of_annulus_and_shared_face_edges():
    shape = (1, 129, 257)
    radii = np.array([65., 80.])
    source = np.full((2, 3, 5), 117, np.uint8)
    # On the top Y face at y=64, columns -64 and +64 are the shared
    # edges. The hole in the middle excludes exactly -11 through +11.
    got = _check_spans(source, radii, np.eye(3), 1, shape, shape, 0,
                       (65., 100.), rectangle=(257, 0, 128))
    dx = np.abs(np.arange(-128, 129))
    np.testing.assert_array_equal(got, np.where((12 <= dx) & (dx <= 64), 117, 0))


def test_spherical_encoded_odd_width_matches_dense_across_clipped_rows():
    rng = np.random.default_rng(622)
    mask = rng.integers(0, 2, size=(1, 13, 19), dtype=np.uint8)
    data = np.packbits(mask, bitorder="little", axis=-1).tobytes()
    record = struct.pack("<B7xQQIIII8x", 1, 0, len(data), 0, 0, 13, 19)
    encoded = (mask.shape, np.frombuffer(data, np.uint8), np.frombuffer(record, np.uint8).reshape(1, 48), True)
    args = (np.array([41.]), np.eye(3), 2, (9, 121, 256), (9, 121, 256), 2, (32., 87.))
    dense = _check_spans(mask, *args, ranks=False)
    assert dense.any()
    np.testing.assert_array_equal(_check_spans(encoded, *args, ranks=False), dense)


@pytest.mark.parametrize("width,scale", [(1 << 54, 1.), (321, 3.), (321, 1e-200)])
def test_spherical_unusual_direct_kernel_geometry(width, scale):
    source = np.full((1, 1, 1), 33, np.uint8)
    shape = (1, 1, width)
    got = _check_spans(source, np.array([32.]), np.eye(3) * scale, 0, shape, shape,
                       0, (-1., 70.), rectangle=(173, width // 2 - 86, 0))
    assert got.any()
