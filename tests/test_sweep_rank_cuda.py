"""Differential qualification of exact CUDA cutoff ranks on a reserved GPU."""
import os

import numpy as np
import pytest

from XTA import inference, sweep_proto
from XTA.native_fanout import WorkerCutoffPlanes


_CUTOFFS = (40, 50, 51, 60, 65, 75, 90, 91, 100)
_WIDE_CUTOFFS = (0, 1, 2, 3, 4, 5, 50, 51, 60, 65, 75, 90, 91, 100)
_FRAME_OFFSET = 7
pytestmark = pytest.mark.skipif(
    os.environ.get('XTA_TEST_NATIVE_FANOUT_CUDA') != '1',
    reason='requires an explicitly reserved CUDA device',
)


class _DeferredCropWriter:
    """Keep caller-owned array references until every frame has retired."""

    def __init__(self, cutoffs):
        self.cutoffs = cutoffs
        self.scalar_owned_cutoff = cutoffs[0]
        self.records = {}
        self.floor = None
        self.aliases = 0

    def put(self, cutoff, index, mask, score, *, bbox, prediction_count, frames_with_predictions):
        assert (cutoff, index) not in self.records
        self.records[cutoff, index] = (bbox, prediction_count, frames_with_predictions, mask, score)

    def put_alias(self, cutoff, index, *, source_cutoff, prediction_count=None, frames_with_predictions=None):
        bbox, count, frames, mask, score = self.records[source_cutoff, index]
        self.put(cutoff, index, mask, score, bbox=bbox,
                 prediction_count=count if prediction_count is None else prediction_count,
                 frames_with_predictions=frames if frames_with_predictions is None else frames_with_predictions)
        self.aliases += 1

    def put_scalar_owned_range(self, cutoff, first, stop, *, prediction_counts, frames_with_predictions):
        assert self.floor is None
        self.floor = (cutoff, first, stop, tuple(prediction_counts), tuple(frames_with_predictions))

    def finish(self):
        return {'status': 'complete'}

    def abort(self, reason):
        return {'status': 'unsupported', 'reason': str(reason)}


def _source(torch, head_dtype, proto_dtype):
    # The two values near 0.91 quantize to the same score byte in FP32.
    boundary = np.float32(0.91)
    low = np.nextafter(boundary, np.float32(-np.inf))
    high = np.nextafter(boundary, np.float32(np.inf))
    assert round(float(low) * 255) == round(float(high) * 255) == 232
    head = torch.tensor([
        [15, 24, 33, 37, 19, 20, 24, 11, 31, 26],
        [15, 24, 15, 15, 19, 20, 24, 34, 32, 26],
        [22, 48, 18, 18, 20, 20, 48, 12, 12, 13],
        [22, 48, 18, 18, 20, 20, 48, 12, 12, 13],
        [0.50, 0.4995, low, high, 0.75, 0.75, float('nan'), float('inf'), 0.60, 0.90],
        [1, 1, 1, 1, -1, 0, 1, 1, 0, -1],
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    ], dtype=getattr(torch, head_dtype), device='cuda:0')
    proto = torch.ones((2, 12, 12), dtype=getattr(torch, proto_dtype), device='cuda:0')
    proto[1] = (torch.arange(144, device='cuda:0').reshape(12, 12) % 5 - 2) * 0.125
    image = torch.empty((1, 1, 48, 48), device='cuda:0')
    return head, proto, image


def _fanout_sink(with_scores, transformed, cutoffs):
    shape = (39, 44) if transformed else (48, 48)
    matrix = [[-1.0, 0.0, 44.0], [0.0, 1.0, 2.0]] if transformed else [[1, 0, 0], [0, 1, 0]]
    writer = _DeferredCropWriter(cutoffs)
    sink = WorkerCutoffPlanes(writer, floor_cent=cutoffs[0], offset=_FRAME_OFFSET, shape=shape,
                             has_scores=with_scores, expected_frames=3)
    sink.configure_warp(48, np.array(matrix, dtype=np.float32), shape)
    return sink


@pytest.mark.parametrize(('head_dtype', 'proto_dtype', 'with_scores', 'transformed', 'wide'), [
    ('float32', 'float32', True, False, False),
    ('float16', 'float16', False, False, False),
    ('float16', 'float32', True, True, False),
    ('float32', 'float16', False, True, False),
    ('float32', 'float32', True, True, True),
])
def test_rank_publication_matches_each_cutoff_and_owns_crops(
    monkeypatch, head_dtype, proto_dtype, with_scores, transformed, wide,
):
    torch = pytest.importorskip('torch')
    pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    monkeypatch.setattr(inference, 'gpu_flatten_conf_tracking_enabled', lambda: with_scores)
    monkeypatch.setattr(inference, 'angle_variant_gpu_fastpath', lambda: None)
    head, proto, image = _source(torch, head_dtype, proto_dtype)
    original = head.clone()
    cutoffs = _WIDE_CUTOFFS if wide else _CUTOFFS
    floor = cutoffs[0]
    actual = _fanout_sink(with_scores, transformed, cutoffs)
    expected = _fanout_sink(with_scores, transformed, cutoffs)
    if transformed and not with_scores:
        # Some sinks count an observation only if a warped pixel survives.
        actual.device_counts = expected.device_counts = False
    binding_stream = torch.cuda.current_stream(head.device)
    retire_stream = torch.cuda.Stream(device=head.device)

    for index in range(3):
        # Simulate a private forward slot being filled with a new observation.
        head.copy_(original)
        if index == 1:
            head[5:].zero_()  # Accepted detections with no foreground pixels.
        elif index == 2:
            head[4].zero_()  # Entirely below the lowest sibling cutoff.
        proto[0].fill_(1)
        for cutoff in expected.cutoffs:
            payload = inference._build_direct_device_compacted_payload(head, proto, image, cutoff / 100)
            assert payload is not None
            expected.consume_result(index, cutoff, payload)

        retire_stream.wait_stream(binding_stream)
        with torch.cuda.stream(retire_stream):
            assert sweep_proto.consume_sibling_ranks(actual, index, head, proto, image)
            read_done = retire_stream.record_event()
        binding_stream.wait_event(read_done)
        head.zero_()
        proto[0].zero_()
        for sink in (actual, expected):
            assert sink.reason is None
            sink.consume_empty(index, floor, count=index)

    for sink in (actual, expected):
        receipt = sink.finish()
        assert receipt['supported'], receipt
        assert receipt['produced_cutoff_frames'] == 3 * len(cutoffs)
        assert sink.writer.floor == (floor, _FRAME_OFFSET, _FRAME_OFFSET + 3, (0, 1, 2), (0, 1, 1))

    counter = 'rank_u16_frames' if wide else 'rank_u8_frames'
    assert actual.counters[counter] > 0

    records = actual.writer.records
    assert records.keys() == expected.writer.records.keys()
    for index in range(_FRAME_OFFSET, _FRAME_OFFSET + 3):
        assert [cutoff for cutoff, row in records if row == index] == list(reversed(cutoffs[1:]))
    for key, reference in expected.writer.records.items():
        result = records[key]
        assert result[:3] == reference[:3], key
        np.testing.assert_array_equal(result[3], reference[3], err_msg=f'mask for {key}')
        assert result[3].dtype == reference[3].dtype == np.uint8
        if with_scores:
            np.testing.assert_array_equal(result[4], reference[4], err_msg=f'scores for {key}')
            assert result[4].dtype == reference[4].dtype == np.uint8
        else:
            assert result[4] is reference[4] is None

    assert records[50, _FRAME_OFFSET][3].any()
    assert records[100, _FRAME_OFFSET][1] == 1  # Infinity qualifies, NaN does not.
    assert records[100, _FRAME_OFFSET][3].any()
    assert records[50, _FRAME_OFFSET + 1][1] > 0
    assert records[50, _FRAME_OFFSET + 1][2] == int(actual.device_counts)
    assert records[50, _FRAME_OFFSET + 1][3].size == 0
    assert records[50, _FRAME_OFFSET + 2][1] == 0
    assert records[50, _FRAME_OFFSET + 2][3].size == 0
    assert actual.writer.aliases > 0
    if head_dtype == 'float32':
        assert records[90, _FRAME_OFFSET][1] == 4
        assert records[91, _FRAME_OFFSET][1] == 2
    if head_dtype == 'float32' and with_scores and not transformed:
        # The lower-scored box covers this pixel alone. Its score byte would
        # not distinguish it from a detection that survives the higher cutoff.
        (y0, _, x0, _), _, _, mask, score = records[90, _FRAME_OFFSET]
        assert (mask[10 - y0, 25 - x0], score[10 - y0, 25 - x0]) == (1, 232)
        (y0, _, x0, _), _, _, mask, score = records[91, _FRAME_OFFSET]
        assert (mask[10 - y0, 25 - x0], score[10 - y0, 25 - x0]) == (0, 0)


def test_dense_head_declines_before_publication(monkeypatch):
    from XTA.sweep_rank_cuda import _MAX_MERGED_ANCHORS

    torch = pytest.importorskip('torch')
    pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    monkeypatch.setattr(inference, 'gpu_flatten_conf_tracking_enabled', lambda: False)
    monkeypatch.setattr(inference, 'angle_variant_gpu_fastpath', lambda: None)
    head, proto, image = _source(torch, 'float32', 'float32')
    count = _MAX_MERGED_ANCHORS + 1
    dense = head[:, :1].expand(-1, count).contiguous()
    sink = _fanout_sink(False, False, _CUTOFFS)
    assert not sweep_proto.consume_sibling_ranks(sink, 0, dense, proto, image)
    assert sink.reason is None and sink.frames_written == 0
    assert not sink.writer.records
    assert sink.counters['rank_dense_declines'] == 1
    assert sweep_proto.consume_sibling_bins(sink, 0, dense, proto, image)
    assert sink.reason is None
    assert sink.frames_written == len(_CUTOFFS) - 1
    assert sink.writer.records[50, _FRAME_OFFSET][1] == count
