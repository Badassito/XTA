"""Byte-level witnesses for the compiled retina arithmetic contract."""
import inspect

import numpy as np
import pytest

from XTA.native_cpu import kernels
from XTA.retina_numeric import max_float32_magnitude_bits, threshold_retina_roi
from XTA.sam_filtering import _component_maxima


def test_channel_replay_fuses_multiply_and_accumulate_at_a_float32_midpoint():
    midpoint = np.float32(1 + 2 ** -12)
    prototype = np.broadcast_to(np.array([1, midpoint, 1], np.float32)[:, None], (3, 4))
    coeff = np.array([2 ** -60, midpoint, -(1 + 2 ** -11)], np.float32)
    low_logits = np.zeros((2, 2), np.float32)
    result = threshold_retina_roi(low_logits, np.inf, prototype, coeff, 2, 0, 0, 8, 8, 0, 8, 0, 8)
    assert inspect.isbuiltin(kernels.threshold_retina_roi)
    assert result.dtype == np.bool_
    assert result.tobytes() == b"\x01" * 64

    # Accumulating in float64 and casting also loses the tiny first addend.
    assert np.float32(float(midpoint) * float(midpoint) + float(coeff[0])) == -coeff[2]


def test_resize_keeps_separate_float32_product_and_sum_rounding():
    low_logits = np.array([[0x3DCD013B, 0xBEBBEBCA]], np.uint32).view(np.float32)
    result = threshold_retina_roi(
        low_logits, np.inf, low_logits, np.ones(1, np.float32),
        2, 0, 0, 1, 7, 0, 1, 2, 3,
    )
    # An FMA in the bilinear interpolation would make this one pixel foreground.
    assert result.tobytes() == b"\x00"


def test_magnitude_words_keep_subnormal_and_exceptional_bits_in_unaligned_views():
    storage = bytearray(21)
    words = np.ndarray(5, np.uint32, buffer=storage, offset=1)
    words[:] = [0x80000000, 0x80000001, 0xFF800000, 0x7F800001, 0xFFC00042]
    words.setflags(write=False)
    assert max_float32_magnitude_bits(words[:2]) == 1
    assert max_float32_magnitude_bits(words[:3]) == 0x7F800000
    assert max_float32_magnitude_bits(words[::-2]) == 0x7FC00042
    assert max_float32_magnitude_bits(words[:0]) == 0
    with pytest.raises(TypeError):
        max_float32_magnitude_bits(words.view(np.int32))


def test_component_maxima_preserves_order_and_missing_labels_on_strided_views():
    labels = np.array([[0, 1, 1], [2, 2, 4], [3, 1, 0]], np.int64)[:, ::-1]
    distances = np.array([[10., np.nan, 3.], [-0., 5., np.inf], [np.inf, 7., 11.]])[:, ::-1]
    labels.setflags(write=False)
    distances.setflags(write=False)
    actual = _component_maxima(labels, distances, 3)
    np.testing.assert_array_equal(actual, [7., 5., np.inf])


@pytest.mark.parametrize("target", [(10, 18), (17, 19), (5, 6)])
@pytest.mark.parametrize("strided", [False, True])
def test_roi_accumulator_matches_existing_canonical_roi_iterator(target, strided):
    from XTA import inference

    rng = np.random.default_rng(1403)
    proto = rng.standard_normal((5, 10, 18), dtype=np.float32)
    coefficients = rng.standard_normal((8, 5), dtype=np.float32)
    limit = np.finfo(np.float32).max
    h, w = target
    boxes = np.asarray([
        [0, 0, w, h], [2.1, 1.7, w - .3, h - .8], [-limit, -limit, limit, limit],
        [np.nan, 0, w, h], [limit, 0, w, h], [0, 0, -limit, h], [0, 0, 3, 3],
    ], dtype=np.float32)
    confs = np.asarray([.5, np.inf, np.nan, -.5], dtype=np.float32)
    if strided:
        proto = proto[::-1, ::-1, ::-1]
        coefficients = coefficients[:, ::-1]
        # Keep the legacy full-record finite check on extra box fields.
        boxes = np.column_stack((boxes, np.array([0, np.nan, 0, 0, 0, 0, 0], np.float32)))
        boxes = np.broadcast_to(boxes[:, None, :], (7, 2, 5))[:, 0, :]
        confs = confs[::-1]
    payload = inference.CpuRetinaMaskPayload(proto[None], coefficients, boxes, confs, target, target)
    expected_mask = np.zeros(target, np.uint8)
    expected_scores = np.zeros_like(expected_mask)
    kept = 0
    for _, score, y0, y1, x0, x1, mask in inference._iter_cpu_retina_payload_rois(payload, target):
        expected_mask[y0:y1, x0:x1] |= mask
        patch = expected_scores[y0:y1, x0:x1]
        patch[mask] = np.maximum(patch[mask], inference.quantize_conf_to_u8(score))
        kept += 1

    assert kept > 0
    for scores_requested in (True, False):
        mask, scores, count = inference._accumulate_cpu_retina_rois(payload, target, scores_requested)
        np.testing.assert_array_equal(mask, expected_mask)
        if scores_requested:
            np.testing.assert_array_equal(scores, expected_scores)
        else:
            assert scores is None
        assert count == kept


@pytest.mark.parametrize("width", [7, 8, 9, 17])
@pytest.mark.parametrize("offset", [0, 1])
def test_roi_accumulator_matches_strided_fma_with_exceptional_values(width, offset):
    shape = (3, 3, width)
    prototype = np.ndarray(
        shape, np.float32, buffer=bytearray(3 * 3 * width * 4 + offset), offset=offset,
    )
    midpoint = np.float32(1 + 2 ** -12)
    prototype[...] = np.array([1, midpoint, 1], np.float32)[:, None, None]
    special = np.array([
        0x7F800000, 0xFF800000, 0x7F800001, 0xFFC00042, 0x00000001,
        0x80000001, 0x00000000, 0x80000000, 0x7F7FFFFF,
    ], dtype=np.uint32)
    prototype[0, 1:].view(np.uint32)[...] = np.resize(special, (2, width))
    prototype[1, 2].view(np.uint32)[...] = np.resize(special[::-1], width)
    coefficients = np.array([
        [2 ** -60, midpoint, -(1 + 2 ** -11)],
        [0, -1, 1],
    ], np.float32)
    boxes = np.array([[0, 0, width, 3], [0, 1, width, 3]], np.float32)
    confidences = np.array([0.25, 0.75], np.float32)
    args = (coefficients, boxes, confidences, 0, 0, 3, width, 3, width, True)

    # Same elements but a negative, non-unit pixel stride forces the scalar row.
    strided = np.empty((3, 3, 2 * width), np.float32)[:, :, ::-2]
    strided.view(np.uint32)[...] = prototype.view(np.uint32)
    expected_mask, expected_scores, expected_count = kernels.accumulate_retina_rois(strided, *args)
    actual_mask, actual_scores, actual_count = kernels.accumulate_retina_rois(prototype, *args)
    np.testing.assert_array_equal(actual_mask, expected_mask)
    np.testing.assert_array_equal(actual_scores, expected_scores)
    assert actual_count == expected_count
    # The tiny first channel moves the fused second channel over a midpoint.
    assert np.all(actual_mask[0])
    assert np.all(actual_scores[0] == 64)


def test_cpu_retina_identity_uses_canonical_pixel_center_on_wide_grids():
    x = 1 << 23
    width = x + 8
    proto = np.zeros((1, 1, width), np.float32)
    proto[0, 0, x - 1:x + 1] = [-1., 1.]
    boxes = np.array([[x, 0, x + 1, 1]], np.float32)

    mask, scores, kept = kernels.accumulate_retina_rois(
        proto, np.ones((1, 1), np.float32), boxes, np.ones(1, np.float32),
        0, 0, 1, width, 1, width, False,
    )
    # FP32 (x + .5) - .5 rounds onto the negative sample at x - 1.
    assert mask[0, x] == 0 and kept == 0
    assert scores is None



@pytest.mark.parametrize("track_confidence", [False, True])
def test_cpu_retina_native_result_bypasses_exact_identity_warp(track_confidence, monkeypatch):
    from XTA import inference

    size = 12
    shape = (size, size)
    rng = np.random.default_rng(251)
    payload = inference.CpuRetinaMaskPayload(
        proto=rng.standard_normal((2, 3, 3), dtype=np.float32),
        coeffs=np.eye(2, dtype=np.float32),
        boxes_xyxy=np.array([[0, 0, 9, 9], [4, 3, 12, 12]], dtype=np.float32),
        confs=np.array([.4, .8], dtype=np.float32),
        orig_shape=shape,
        img_shape=shape,
    )
    affine = np.eye(2, 3, dtype=np.float32)
    mask, scores, kept = inference._accumulate_cpu_retina_payload_to_prediction_frame(
        payload, size, track_confidence=track_confidence,
    )
    assert kept == 2 and mask.any()
    union = np.full((2, *shape), 0x80, np.uint8)
    confidence = np.full_like(union, 120) if track_confidence else None
    expected_union = union.copy()
    expected_union[1] |= inference.cv2.warpAffine(
        mask, affine, (size, size), flags=inference.cv2.INTER_NEAREST,
    ) > 0
    if confidence is not None:
        expected_confidence = confidence.copy()
        expected_confidence[1] = np.maximum(
            confidence[1], inference.cv2.warpAffine(
                scores, affine, (size, size), flags=inference.cv2.INTER_NEAREST,
            ),
        )

    def unexpected_warp(*args, **kwargs):
        pytest.fail("an identity-grid uint8 result must bypass warpAffine")

    monkeypatch.setattr(inference.cv2, "warpAffine", unexpected_warp)
    assert inference._process_prediction_frame(
        1, payload, None, size, union, confidence, affine, *shape,
    ) == (kept, 1)
    np.testing.assert_array_equal(union, expected_union)
    if confidence is not None:
        np.testing.assert_array_equal(confidence, expected_confidence)


def test_cpu_retina_restored_identity_normalizes_nonbinary_planes_under_lock(monkeypatch):
    from XTA import inference

    source_mask = np.ones((3, 3), dtype=np.uint8)
    source_scores = np.full_like(source_mask, 30)
    restored_mask = np.array([[0, 0, 2], [0, 255, 1]], dtype=np.uint8)[:, ::-1]
    restored_scores = np.array([[0, 2, 250], [100, 9, 32]], dtype=np.uint8)[:, ::-1]
    union = np.array([[[2, 0, 3], [0, 0, 5]]], dtype=np.uint8)
    confidence = np.full_like(union, 19)
    before_union = union.copy()
    before_confidence = confidence.copy()
    expected_union = before_union | (restored_mask > 0)
    expected_confidence = np.maximum(before_confidence, restored_scores)
    events = []

    def accumulate(payload, out_size, *, track_confidence):
        assert track_confidence
        return source_mask, source_scores, 2

    def restore(planes):
        assert planes[0] is source_mask and planes[1] is source_scores
        events.append("restore")
        return restored_mask, restored_scores

    class SliceLock:
        def __enter__(self):
            np.testing.assert_array_equal(union, before_union)
            np.testing.assert_array_equal(confidence, before_confidence)
            events.append("lock")

        def __exit__(self, *exc):
            np.testing.assert_array_equal(union, expected_union)
            np.testing.assert_array_equal(confidence, expected_confidence)
            events.append("unlock")

    def unexpected_warp(*args, **kwargs):
        pytest.fail("the restored uint8 planes already match the identity grid")

    monkeypatch.setattr(inference, "_accumulate_cpu_retina_payload_to_prediction_frame", accumulate)
    monkeypatch.setattr(inference.cv2, "warpAffine", unexpected_warp)
    assert inference._process_cpu_retina_prediction_frame(
        0, None, 3, union, confidence, np.eye(2, 3), 2, 3,
        slice_lock=SliceLock(), restore_planes=restore,
    ) == (2, 1)
    assert events == ["restore", "lock", "unlock"]


@pytest.mark.parametrize(
    "translation,target_shape",
    [(1e-6, (4, 4)), (1, (4, 4)), (0, (3, 2))],
    ids=["near-identity", "translated", "identity-crop"],
)
def test_cpu_retina_preserves_warps_for_other_grids(translation, target_shape, monkeypatch):
    from XTA import inference

    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1, 1] = 255
    score = np.zeros_like(mask)
    score[1, 1] = 190
    h, w = target_shape
    affine = np.eye(2, 3, dtype=np.float32)
    affine[0, 2] = translation
    union = np.zeros((1, h, w), dtype=np.uint8)
    confidence = np.zeros_like(union)
    warp = inference.cv2.warpAffine
    expected_union = warp(mask, affine, (w, h), flags=inference.cv2.INTER_NEAREST) > 0
    expected_confidence = warp(score, affine, (w, h), flags=inference.cv2.INTER_NEAREST)
    calls = []

    def tracked_warp(source, *args, **kwargs):
        calls.append(source)
        return warp(source, *args, **kwargs)

    monkeypatch.setattr(
        inference, "_accumulate_cpu_retina_payload_to_prediction_frame",
        lambda *args, **kwargs: (mask, score, 1),
    )
    monkeypatch.setattr(inference.cv2, "warpAffine", tracked_warp)
    assert inference._process_cpu_retina_prediction_frame(
        0, None, 4, union, confidence, affine, h, w,
    ) == (1, 1)
    assert len(calls) == 2 and calls[0] is mask and calls[1] is score
    np.testing.assert_array_equal(union[0], expected_union)
    np.testing.assert_array_equal(confidence[0], expected_confidence)


def test_cpu_retina_large_identity_grid_preserves_opencv_coordinate_policy(monkeypatch):
    from XTA import inference

    mask = np.ones((1, 32767), dtype=np.uint8)
    union = np.zeros((1, *mask.shape), dtype=np.uint8)

    class WarpCalled(Exception):
        pass

    def existing_opencv_path(*args, **kwargs):
        raise WarpCalled

    monkeypatch.setattr(
        inference, "_accumulate_cpu_retina_payload_to_prediction_frame",
        lambda *args, **kwargs: (mask, None, 1),
    )
    monkeypatch.setattr(inference.cv2, "warpAffine", existing_opencv_path)
    with pytest.raises(WarpCalled):
        inference._process_cpu_retina_prediction_frame(
            0, None, 1, union, None, np.eye(2, 3), *mask.shape,
        )
