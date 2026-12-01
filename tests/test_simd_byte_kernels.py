"""Exercise the confidence, journal and reconciliation kernels in each SIMD tier."""
import ctypes
import struct
import zlib

import numpy as np
import pytest

from XTA.native_cpu import kernels
from tests.test_simd_retina import _rounding


@pytest.fixture(params=["baseline", "avx2", "avx512"])
def forced_tier(request):
    tier = request.param
    if tier not in kernels.simd_info()["available"]:
        pytest.skip(f"{tier} is unavailable on this host")
    previous = kernels._set_simd_test_tier(tier)
    try:
        yield tier
    finally:
        kernels._set_simd_test_tier(previous)


def test_score_masking_with_padding_and_nonbinary_masks(forced_tier):
    rng = np.random.default_rng(52)
    mask = rng.choice(np.array([0, 0, 1, 2, 128, 255], np.uint8), (3, 4, 142))[::-1, :, 2:136]
    values = rng.integers(0, 256, (3, 4, 143), np.uint8)
    scores = values[:, ::-1, 1:135]
    backing_expected = values.copy()
    expected = backing_expected[:, ::-1, 1:135]
    active = np.array([2, 0, 255], np.uint8)
    boxes = np.array([[1, 4, 2, 133], [0, 4, 0, 0], [0, 3, 1, 66]], np.int64)
    for z in (0, 2):
        y0, y1, x0, x1 = boxes[z]
        crop = np.s_[z, y0:y1, x0:x1]
        expected[crop] = np.where(mask[crop] != 0, expected[crop], 0)
    kernels.zero_unmasked_scores_boxes(mask.view(bool), scores, active, boxes, 0, 3)
    np.testing.assert_array_equal(values, backing_expected)

    expected[mask == 0] = 0
    mask[1] = 0
    expected[1] = 0
    bounds = np.zeros((3, 4), np.int64)
    for z, frame in enumerate(expected):
        y, x = frame.nonzero()
        if y.size:
            bounds[z] = y.min(), y.max() + 1, x.min(), x.max() + 1
    np.testing.assert_array_equal(kernels.mask_eager_scores_and_bound(mask, scores), bounds)
    np.testing.assert_array_equal(values, backing_expected)

    support = mask[0, 0]
    flat = rng.integers(0, 256, 134, np.uint8)
    expected = flat.copy()
    expected[1:132] = np.where(support[1:132] != 0, expected[1:132], 0)
    kernels.zero_unmasked_scores_flat(support, flat, 1, 132)
    np.testing.assert_array_equal(flat, expected)


@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_shifted_aliases_retain_forward_order(forced_tier, shift):
    first = max(0, -shift)
    width = 129
    support_slice = slice(first, first + width)
    target_slice = slice(first + shift, first + shift + width)
    actual = np.resize(np.array([0, 2, 0, 128, 1, 1, 1], np.uint8), width + abs(shift))
    expected = actual.copy()
    support, target = expected[support_slice], expected[target_slice]
    for x in range(width):
        if not support[x]:
            target[x] = 0
    kernels.zero_unmasked_scores_flat(actual[support_slice], actual[target_slice], 0, width)
    np.testing.assert_array_equal(actual, expected)

    actual = np.resize(np.array([0, 2, 0, 128, 1, 1, 1], np.uint8), width + abs(shift))
    expected = actual.copy()
    support, target = expected[support_slice], expected[target_slice]
    occupied = []
    for x in range(width):
        if not support[x]:
            target[x] = 0
        if target[x]:
            occupied.append(x)
    bounds = [[0, 1, occupied[0], occupied[-1] + 1]] if occupied else [[0, 0, 0, 0]]
    output = kernels.mask_eager_scores_and_bound(
        actual[support_slice].reshape(1, 1, -1), actual[target_slice].reshape(1, 1, -1))
    np.testing.assert_array_equal(output, bounds)
    np.testing.assert_array_equal(actual, expected)

    actual = np.resize(np.array([0, 2, 0, 128, 1, 1, 1], np.uint8), width + abs(shift))
    expected = actual.copy()
    support, target = expected[support_slice], expected[target_slice]
    source = np.linspace(255, 0, width, dtype=np.uint8).reshape(1, -1)
    for x in range(width):
        target[x] = max(source[0, x] if support[x] else 0, target[x])
    touched = np.zeros((1, 1), np.uint8)
    kernels.merge_masked_crop(actual[target_slice].reshape(1, -1), touched,
                              actual[support_slice].reshape(1, -1), source, 0, 0, width)
    np.testing.assert_array_equal(touched, [[1]])
    np.testing.assert_array_equal(actual, expected)


def test_threshold_pack_and_masked_score_merge(forced_tier):
    values = np.tile(np.array([0, 1, 127, 128, 129, 254, 255], np.uint8), (4, 21))[::-1, 1:]
    for width in (31, 32, 33, 63, 64, 65, 129):
        for level in (-1, 0, 1, 127, 128, 129, 255, 256):
            result = kernels.pack_rank_level(values, 0, 4, 1, width + 1, level)
            expected = np.packbits(values[:, 1:width + 1].astype(np.int16) >= level,
                                   axis=1, bitorder="little")
            np.testing.assert_array_equal(result, expected)

    rng = np.random.default_rng(54)
    mask = rng.choice(np.array([0, 0, 2, 255], np.uint8), (4, 132))[::-1, 1:]
    target = rng.integers(0, 256, (6, 142), np.uint8)[:, 1:]
    scores = values[:4, :131]
    touched = np.zeros((2, 5), np.uint8)
    expected = target.copy()
    expected[1:5, 3:134] = np.maximum(expected[1:5, 3:134], np.where(mask != 0, scores, 0))
    kernels.merge_masked_crop(target, touched, mask.view(bool), scores, 1, 3, 32)
    np.testing.assert_array_equal(target, expected)
    np.testing.assert_array_equal(touched, [[1, 1, 1, 1, 1], [0, 0, 0, 0, 0]])


def test_journal_mask_pack_with_unaligned_rows_and_tail(forced_tier):
    rng = np.random.default_rng(85)
    mask = rng.integers(0, 2, (5, 142), np.uint8)[::-1, 1:140]
    scores = rng.integers(0, 256, (5, 143), np.uint8)[:, 2:141]
    packed = np.packbits(mask, axis=None, bitorder="little").tobytes()
    assert kernels.journal_encode_crop(mask, None) == (packed, b"")
    assert kernels.journal_encode_crop(mask, scores) == (packed, np.where(mask, scores, 0).tobytes())
    assert kernels.journal_encode_crop(np.zeros_like(mask), scores) is None
    mask[2, 49] = 2
    with pytest.raises(ValueError, match="must contain only 0/1"):
        kernels.journal_encode_crop(mask, scores)


def test_journal_rank_assignment_masks_pitched_rows_and_gaps(forced_tier):
    # Exercise the native merge regardless of which host zlib libraries are
    # installed. The existing decoder suite also covers provider qualification.
    length = ctypes.POINTER(ctypes.c_ulong)
    uncompress = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, length, ctypes.c_void_p, length)

    @uncompress
    def inflate(output, output_size, source, source_size):
        stream = zlib.decompressobj()
        raw = stream.decompress(ctypes.string_at(source, source_size[0]), output_size[0])
        if not stream.eof:
            return -3
        ctypes.memmove(output, raw, len(raw))
        output_size[0] = len(raw)
        source_size[0] -= len(stream.unused_data)
        return 0

    address = ctypes.cast(inflate, ctypes.c_void_p).value
    mask = np.zeros((3, 139), np.uint8)
    mask[0, :64] = 1
    mask[:, 65::3] = 1
    mask[1, 32:64] = 1
    mask[:, -1] = 1
    raw = np.packbits(mask, axis=None, bitorder="little").tobytes()
    compressed = zlib.compress(raw)
    payload = struct.pack("<10I", 1, 4, 3, 142, len(compressed), 0, 0, 0, len(raw), 0) + compressed
    support = mask.astype(bool)
    for level, check, gap in ((5, True, True), (4, True, False), (257, True, True),
                              (np.iinfo(np.int64).min, True, True), (257, False, False)):
        plane = np.full((5, 149), 255, np.uint8)[::-1, 1:146]
        crop = np.s_[1:4, 3:142]
        plane[crop][support] = 3
        plane[crop][~support] = 0
        expected = plane.copy()
        expected[crop][support] = int(level) % 256
        table = np.array([[0, len(payload), 1, 1, 4, 3, 142, 5, 145, 0,
                           mask.size, level, check]], np.int64)
        status, outcome, *box = kernels.journal_merge_rank_rows(
            address, np.frombuffer(payload, np.uint8), table, plane)
        assert status == 0 and box == [1, 4, 3, 142]
        np.testing.assert_array_equal(outcome, [[1, int(gap), len(payload)]])
        np.testing.assert_array_equal(plane, expected)


@pytest.mark.parametrize("extra", [False, True])
def test_reconciliation_counts_and_ordered_sum_with_nan_payloads(forced_tier, extra):
    rng = np.random.default_rng(86)
    shape = (5, 2, 4, 137)
    backing = bytearray(1 + (4 * np.prod(shape)))
    scores = np.ndarray(shape, np.float32, buffer=backing, offset=1)[::-1, :, ::-1, :]
    scores[:] = rng.normal(size=shape)
    scores[:, 0, 0, :5] = [[2**24], [1], [-2**24], [1], [0]]
    scores.view(np.uint32)[0, 0, 0, 67] = 0x7FC00501
    scores.view(np.uint32)[1, 0, 0, 67] = 0x7FC00503
    pos = scores.view(np.uint32)[2, 0, 0]
    pos[35], pos[114] = 0x7F800000, 0xFF800000
    direct = rng.choice(np.array([0, 0, 2, 255], np.uint8), shape).view(bool)
    extrapolated = (rng.choice(np.array([0, 1, 128], np.uint8), shape).view(bool)
                    if extra else None)
    tile = 41
    occupied = np.ones((5, 2, 1, 4), dtype=bool)
    occupied[3:, 1, :, 1] = False
    arguments = (scores, direct, extrapolated, occupied, tile)
    current = kernels.reconciliation_reduce_vote_groups(*arguments)
    prior = kernels._set_simd_test_tier("baseline")
    try:
        baseline = kernels.reconciliation_reduce_vote_groups(*arguments)
    finally:
        kernels._set_simd_test_tier(prior)
    for actual, expected in zip(current, baseline):
        if expected is None:
            assert actual is None
        else:
            assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
    assert current[2][0, 0, 0] == 1
    assert current[0][0, 0, 0] == 3
    expanded = np.repeat(occupied[:, :, 0, :], tile, axis=-1)[..., :shape[-1]]
    nonzero_direct = direct.view(np.uint8) != 0
    np.testing.assert_array_equal(current[1], np.count_nonzero(nonzero_direct & expanded[:, :, None, :], axis=0))


@pytest.mark.parametrize("direction", ["downward", "upward", "toward-zero"])
def test_reconciliation_preserves_rounding_and_special_value_bits(forced_tier, direction):
    bits = np.zeros((4, 1, 1, 137), np.uint32)
    lanes = bits[:, 0, 0]
    for x in (1, 65, 136):
        lanes[:2, x] = [0x3F800000, 0x33800000]  # 1 + 2**-24
    lanes[:, 7] = 0x80000000  # negative zero added to the initial positive zero
    lanes[:2, 9] = [0x00000001, 0x00000001]
    lanes[:3, 107] = [0x7F800000, 0xFF800000, 0x7FC01234]
    lanes[:2, 111] = [0xFF800000, 0x7F800000]
    direct = np.ones(bits.shape, dtype=bool)
    extra = np.zeros_like(direct)
    tiles = np.ones((4, 1, 1, 1), dtype=bool)
    arguments = (bits.view(np.float32), direct, extra, tiles, 137)

    with _rounding(direction):
        actual = kernels.reconciliation_reduce_vote_groups(*arguments)
        previous = kernels._set_simd_test_tier("baseline")
        try:
            expected = kernels.reconciliation_reduce_vote_groups(*arguments)
        finally:
            kernels._set_simd_test_tier(previous)

    assert tuple(array.tobytes() for array in actual) == tuple(array.tobytes() for array in expected)
    result = actual[2][0, 0].view(np.uint32)
    assert result[1] == result[65] == result[136] == (0x3F800001 if direction == "upward" else 0x3F800000)
    assert result[7] == (0x80000000 if direction == "downward" else 0)
    assert result[9] == 2
    assert np.isnan(actual[2][0, 0, 107]) and np.isnan(actual[2][0, 0, 111])
