"""Compare public Retina results across the tiers in the loaded extension."""

from contextlib import contextmanager
import ctypes
import platform
import sys

import numpy as np
import pytest

from XTA.native_cpu import load_native_cpu


@pytest.fixture
def native_tiers():
    native = load_native_cpu()
    tiers = native.simd_info()["available"]
    previous = native._set_simd_test_tier("baseline")
    try:
        yield native, tiers
    finally:
        native._set_simd_test_tier(previous)


def _retina_inputs(width, layout, resized=False, confidence=True):
    height = 8
    pixel_step = 2 if layout == "reverse" else 1
    pitch = (width + 2) * pixel_step
    offset = int(layout != "aligned")
    shape = (3, height + 2, pitch)
    prototype = np.ndarray(
        shape, np.float32, buffer=bytearray(int(np.prod(shape)) * 4 + offset),
        offset=offset,
    )
    if layout == "reverse":
        prototype = prototype[::-1, ::-1, ::-pixel_step]
    midpoint = np.float32(1 + 2 ** -12)
    rng = np.random.default_rng(1406)
    values = rng.standard_normal((3, height, width), dtype=np.float32)
    values[:, 0] = np.array([1, midpoint, 1], dtype=np.float32)[:, None]
    special = np.array([
        0x7F800000, 0xFF800000, 0x7F800001, 0xFFC00042, 0x00000001,
        0x80000001, 0x00000000, 0x80000000, 0x7F7FFFFF,
    ], dtype=np.uint32)
    values[0, 1:3].view(np.uint32)[...] = np.resize(special, (2, width))
    values[1:, 1] = 0
    prototype.view(np.uint32).fill(0x7FC00000)
    prototype[:, 1:-1, 1:-1].view(np.uint32)[...] = values.view(np.uint32)
    prototype.flags.writeable = False
    coefficients = np.array([
        [2 ** -60, midpoint, -(1 + 2 ** -11)],
        [1, 0, 0], [0, -1, 1], [np.inf, 0, 0], [-np.inf, 0, 0],
        [np.nan, 0, 0], [1, 1, 1], [1, -1, 0], [0, 1, 1],
    ], dtype=np.float32)
    out_h, out_w = (2 * height + 1, 2 * width + 1) if resized else (height, width)
    edges = np.linspace(0, out_h, height + 1, dtype=np.float32)
    boxes = np.array(
        [[-0.7, edges[y], out_w + 0.4, edges[y + 1], 0] for y in range(height)]
        + [[0, -5, out_w, out_h + 1, np.nan]], dtype=np.float32,
    )
    confs = np.array([0.25, np.inf, np.nan, 0.9, -0.5, 0.5, 1], dtype=np.float32)
    return prototype, coefficients, boxes, confs, 1, 1, height, width, out_h, out_w, confidence


def _retina_result(native, args):
    mask, scores, kept = native.accumulate_retina_rois(*args)
    assert mask.dtype == np.uint8 and mask.shape == args[8:10]
    if args[-1]:
        assert scores.dtype == np.uint8 and scores.shape == mask.shape
    else:
        assert scores is None
    return mask.tobytes(), scores.tobytes() if scores is not None else None, kept


@pytest.mark.parametrize("width", [7, 8, 9, 15, 16, 17, 63, 64, 65])
@pytest.mark.parametrize("layout", ["aligned", "unaligned", "reverse"])
@pytest.mark.parametrize("resized", [False, True])
def test_retina_fma_matches_baseline(native_tiers, width, layout, resized):
    native, tiers = native_tiers
    args = _retina_inputs(width, layout, resized, confidence=layout != "reverse")
    expected = _retina_result(native, args)
    if not resized:
        # Rounding the second multiply and add separately loses this midpoint.
        assert expected[0][:width] == b"\x01" * width
    for tier in tiers[1:]:
        native._set_simd_test_tier(tier)
        assert _retina_result(native, args) == expected, tier


@pytest.mark.parametrize("crop_y,crop_x", [(-1, 1), (1, -1), (3, 1), (1, 3)])
def test_retina_invalid_crop_fails_every_tier(native_tiers, crop_y, crop_x):
    native, tiers = native_tiers
    args = list(_retina_inputs(17, "unaligned"))
    args[4:6] = crop_y, crop_x
    for tier in tiers:
        native._set_simd_test_tier(tier)
        with pytest.raises(ValueError, match="Retina crop"):
            native.accumulate_retina_rois(*args)


@contextmanager
def _rounding(direction):
    if platform.machine().lower() not in {"amd64", "x86_64"}:
        pytest.skip("x86-64 floating-point environment test")
    if sys.platform == "win32":
        lib = ctypes.CDLL("ucrtbase.dll")
        modes = {"downward": 0x100, "upward": 0x200, "toward-zero": 0x300}
    elif sys.platform == "linux":
        lib = ctypes.CDLL(None)
        modes = {"downward": 0x400, "upward": 0x800, "toward-zero": 0xC00}
    else:
        pytest.skip("unavailable floating-point environment test")
    get_round = getattr(lib, "fegetround", None)
    set_round = getattr(lib, "fesetround", None)
    if get_round is None or set_round is None:
        pytest.skip("C runtime does not expose the rounding control")
    previous = get_round()
    assert set_round(modes[direction]) == 0
    try:
        yield
        assert get_round() == modes[direction]
    finally:
        assert set_round(previous) == 0


@pytest.mark.parametrize("direction", ["downward", "upward", "toward-zero"])
def test_retina_respects_caller_rounding(native_tiers, direction):
    native, tiers = native_tiers
    args = _retina_inputs(17, "unaligned")
    with _rounding(direction):
        expected = _retina_result(native, args)
        for tier in tiers[1:]:
            native._set_simd_test_tier(tier)
            assert _retina_result(native, args) == expected, tier


@pytest.mark.parametrize("width", [15, 16, 17, 31, 32, 33, 63, 64, 65, 80, 97, 129])
@pytest.mark.parametrize("layout", ["pitched", "reverse", "alias"])
def test_confidence_slice_matches_sequential_oracle(native_tiers, width, layout):
    native, tiers = native_tiers
    rng = np.random.default_rng(1407)
    height = 3
    initial = rng.integers(0, 256, (4, height, 2 * width + 5), dtype=np.uint8)

    def run(merge):
        storage = initial.copy()
        step = -2 if layout == "reverse" else 1
        region = slice(2 * width, 0, step) if step < 0 else slice(1, 1 + width)
        dm, dc, sm, sc = storage[:, :, region]
        if layout == "alias":
            sm = storage[0, :, :width]
        dm[dm < 128] = 0
        sm[sm < 128] = 0
        if layout != "alias":
            # An all-background row may be skipped, even with nonzero scores.
            sm[0] = 0
        sc[2, ::2] = dc[2, ::2]
        sm.flags.writeable = False
        sc.flags.writeable = False
        merge(dm, dc, sm, sc)
        # Check the pitch padding and source bytes as well as both outputs.
        return storage.tobytes()

    def reference(dm, dc, sm, sc):
        for y, x in np.ndindex(dm.shape):
            mask, confidence = sm[y, x], sc[y, x]
            if mask != 0 and (dm[y, x] == 0 or confidence > dc[y, x]):
                dm[y, x], dc[y, x] = mask, confidence

    expected = run(reference)
    for tier in tiers:
        native._set_simd_test_tier(tier)
        assert run(native.union_conf_slice_inplace) == expected, tier
