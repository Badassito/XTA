"""Byte-exact Cartesian interpolation through each supported native SIMD tier."""

import numpy as np
import pytest

from XTA.native_cpu import kernels


@pytest.fixture(params=("baseline", "avx2", "avx512"))
def simd_tier(request):
    tier = request.param
    if tier not in kernels.simd_info()["available"]:
        pytest.skip(f"{tier} is unavailable on this CPU and OS")
    previous = kernels._set_simd_test_tier(tier)
    try:
        assert kernels.simd_info()["selected"] == tier
        yield tier
    finally:
        kernels._set_simd_test_tier(previous)


def _expected_cube(source, lo, hi, weights):
    first = source[lo].astype(np.float32)
    second = source[hi].astype(np.float32)
    scaled = np.multiply(weights[:, None, None], np.subtract(second, first))
    return np.rint(np.add(first, scaled)).astype(np.uint8)


def test_cartesian_all_byte_pairs_preserve_unfused_ties(simd_tier):
    first = np.broadcast_to(np.arange(256, dtype=np.uint8), (256, 256))
    source = np.stack((first, first.T))
    interior = np.array([.17, .25, .5, .7, .75], np.float32)
    weights = np.concatenate((interior, np.nextafter(interior, np.float32(0)),
                              np.nextafter(interior, np.float32(1))))
    lo, hi = np.array([0], np.int64), np.array([1], np.int64)
    output = np.empty(source.shape[1:], np.uint8)
    for weight in weights:
        alpha = np.array([weight], np.float32)
        kernels.render_cartesian_t_lerp_gray8(source, lo, hi, alpha, 0, 0, output)
        np.testing.assert_array_equal(output, _expected_cube(source, lo, hi, alpha)[0],
                                      err_msg=f"{simd_tier}, weight={weight!r}")


@pytest.mark.parametrize("width", [1, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 63, 64, 65])
def test_cartesian_row_boundaries_and_strides_on_all_axes(simd_tier, width):
    storage = np.random.default_rng(width).integers(0, 256, (3, width + 2, 2 * width + 3),
                                                    dtype=np.uint8)
    pitched = storage[:, 1:width + 1, 1:width + 1]
    layouts = (pitched, pitched[::-1, ::-1, ::-1], pitched.transpose(0, 2, 1),
               storage[:, 1:width + 1, 1:2 * width + 1:2])
    lo = np.array([0, -1, 0, -1, 2, -1, 1, -1, 2], np.int64)[::2]
    hi = np.array([1, -1, 2, -1, 0, -1, 1, -1, 1], np.int64)[::2]
    alpha = np.array([.5, np.nan, 0., np.nan, 1., np.nan, .73, np.nan, .75], np.float32)[::2]
    for source in layouts:
        expected_cube = _expected_cube(source, lo, hi, alpha)
        for axis in range(3):
            indices = range(len(lo)) if axis == 0 else (width - 1,)
            for index in indices:
                expected = np.take(expected_cube, index, axis=axis)
                output_bytes = np.full(expected.size + 2, 251, np.uint8)
                output = output_bytes[1:-1].reshape(expected.shape)
                kernels.render_cartesian_t_lerp_gray8(source, lo, hi, alpha, axis, index, output)
                np.testing.assert_array_equal(
                    output, expected, err_msg=f"{simd_tier}, strides={source.strides}, axis={axis}, index={index}",
                )
                assert output_bytes[0] == output_bytes[-1] == 251


def test_cartesian_single_tap_and_invalid_later_controls(simd_tier):
    source = np.arange(3 * 33, dtype=np.uint8).reshape(1, 3, 33)[:, ::-1]
    lo = np.zeros(4, np.int64)
    hi = lo.copy()
    alpha = np.array([0., .5, 1., .75], np.float32)
    output = np.empty((len(lo), source.shape[2]), dtype=np.uint8)
    kernels.render_cartesian_t_lerp_gray8(source, lo, hi, alpha, 1, 1, output)
    np.testing.assert_array_equal(output, np.broadcast_to(source[0, 1], output.shape))

    output.fill(255)
    for value in (np.nan, np.inf, -.5, np.nextafter(np.float32(1), np.float32(2))):
        alpha[-1] = value
        with pytest.raises(ValueError, match="valid slices and weights"):
            kernels.render_cartesian_t_lerp_gray8(source, lo, hi, alpha, 1, 1, output)
        assert np.all(output == 255)

    alpha[-1] = .5
    hi[-1] = 1
    with pytest.raises(ValueError, match="valid slices and weights"):
        kernels.render_cartesian_t_lerp_gray8(source, lo, hi, alpha, 1, 1, output)
    assert np.all(output == 255)


def test_t_only_materialization_and_lazy_sam_crops_agree(simd_tier, tmp_path):
    from XTA.media import _center_aligned_t_map, resize_volume_to_processing_cube_gray8
    from XTA.sam_transverse_cache_rendering import iter_transverse_crop_batches

    source = np.random.default_rng(123).integers(0, 256, (4, 9, 39), dtype=np.uint8)[:, ::-1, 1:-1]
    out_shape = (9, *source.shape[1:])
    cube = resize_volume_to_processing_cube_gray8(source, out_shape, tmp_path / "cube.dat",
                                                 workers=2, destination=np.empty(out_shape, np.uint8))
    np.testing.assert_array_equal(cube, _expected_cube(source, *_center_aligned_t_map(4, 9)))

    identity = np.eye(2, 3, dtype=np.float32)
    bounds = (1, 2, 8, 35)
    requests = [(index, bounds) for index in range(out_shape[0]) for _ in range(2)]
    actual = []
    for batch, _ in iter_transverse_crop_batches(
        source, out_shape, requests, affine=identity, inverse=identity,
        canvas_width=out_shape[2], max_workspace_bytes=64 * 1024,
    ):
        for index, bbox, image in batch:
            y0, x0, y1, x1 = bbox
            np.testing.assert_array_equal(image, cube[index, y0:y1, x0:x1])
            actual.append((index, bbox))
    assert actual == requests
