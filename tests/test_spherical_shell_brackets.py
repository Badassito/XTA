"""Long native Spherical pulls must select the same stored shells as short strips."""
import numpy as np
import pytest

from XTA.native_cpu import kernels


@pytest.mark.parametrize("grid", ["regular", "jittered", "nonuniform", "duplicate"])
def test_native_spherical_shell_selection_matches_literal_short_strips(grid):
    # The guarded long-strip path requires >=32 stored shells and >=2048 samples.
    # Splitting the same native call into short strips uses the old binary search.
    radii = 0.5 + np.arange(65, dtype=np.float64) * (4.0 / 3.0)
    if grid == "jittered":
        radii += 0.11 * np.sin(np.arange(len(radii)) * 0.7)
    elif grid == "nonuniform":
        radii = np.geomspace(0.5, 600, len(radii))
    elif grid == "duplicate":
        radii = np.ceil(radii / 2.0)
    # Each shell carries its distinct rank, so even a one-shell address error
    # survives the projection wherever either shell lies in the requested face.
    source = np.broadcast_to(np.arange(1, 66, dtype=np.uint8)[:, None, None], (65, 33, 33)).copy()
    depth, height, width = 65, 65, 71
    rotation = np.eye(3)
    bounds = np.empty((0, 4), np.int64)

    def project(start, stop):
        return kernels.spherical_pull(
            source, radii, rotation, bounds, False,
            depth, height, width, depth, height, width, 0, 32, 0, 0, 33, 33,
            0., float(radii.max()) + 1., depth // 2, start, stop, 0, 0, 0, True,
        )

    total = height * width
    actual = project(0, total)
    expected = np.concatenate([
        project(start, min(start + 509, total)) for start in range(0, total, 509)
    ])
    assert np.count_nonzero(expected) > 0
    assert np.unique(expected).size > 3
    np.testing.assert_array_equal(actual, expected)
