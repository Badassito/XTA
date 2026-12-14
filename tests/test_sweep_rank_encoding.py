"""Independent host checks of the CUDA sibling packet representation."""
import numpy as np
import pytest

from XTA.native_fanout import WorkerCutoffPlanes
from XTA.sweep_rank_encoding import rank_encoding, rank_bounds, expand_rank_crop


@pytest.mark.parametrize(('cuts', 'q0', 'width'), [
    (tuple(range(90, 101)), 229, 1),
    (tuple(range(91, 101)), 232, 1),
    (tuple(range(101)), 0, 2),
    ((1, 2, 3), 3, 1),  # Last reachable code is exactly 255.
    ((1, 2, 3, 4), 3, 2),
    ((0, 8, 55, 99, 100), 0, 2),
])
def test_all_half_scores_and_binary32_transition_neighbors(cuts, q0, width):
    """Cover every rounding boundary, including simultaneous rank and score changes."""
    encoding = rank_encoding(cuts, True)
    assert encoding.width == width and encoding.q0 == q0
    gates = np.asarray([x / 100 for x in cuts], np.float32)
    edges = np.concatenate((gates, ((np.arange(255) + .5) / 255).astype(np.float32)))
    with np.errstate(invalid='ignore'):
        values = np.concatenate((np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32),
                                 np.nextafter(edges, np.float32(-np.inf)),
                                 edges, np.nextafter(edges, np.float32(np.inf))))
        values = values[values >= gates[0]]
    q = np.rint(values.astype(np.float64).clip(0, 1) * 255).astype(np.int32)
    k = np.searchsorted(gates, values, side='right')
    code = (k + q - q0).astype(np.uint8 if width == 1 else np.uint16)
    assert code.min() > 0 and code.max() == len(cuts) + 255 - q0
    np.testing.assert_array_equal(encoding.scores[code], q)
    assert not encoding.scores.flags.writeable
    for threshold, gate in zip(encoding.thresholds, gates):
        np.testing.assert_array_equal(code >= threshold, values >= gate)


def test_no_score_lane_always_fits_in_a_byte_and_zero_is_background():
    e = rank_encoding(tuple(range(101)), False)
    assert e.scores is None and e.q0 == -1 and e.width == 1
    assert e.thresholds == tuple(range(1, 102))
    encoded = np.array([[0, 1, 101]], np.uint8)
    mask, score = expand_rank_crop(encoded, (0, 1, 0, 3), (0, 0), e, 0)
    assert score is None
    np.testing.assert_array_equal(mask, [[0, 1, 1]])


@pytest.mark.parametrize('cuts', [(), (101,), (4, 3), (10, 10), (False,), (2.5,)])
def test_invalid_schedule_rejected(cuts):
    with pytest.raises(ValueError, match='cutoff'):
        rank_encoding(cuts, True)


class _Writer:
    cutoffs = (0, 1, 2, 90, 91, 96, 100)
    scalar_owned_cutoff = 0

    def __init__(self):
        self.rows = {}

    def put(self, cutoff, index, mask, scores, *, bbox, prediction_count, frames_with_predictions):
        assert index == 12 and cutoff not in self.rows
        self.rows[cutoff] = (bbox, prediction_count, frames_with_predictions, mask, scores)


@pytest.mark.parametrize('has_scores', [True, False])
@pytest.mark.parametrize('count_by_detection', [True, False])
def test_native_emission_crops_reuse_and_observation_counts(has_scores, count_by_detection):
    # Two 0.91 neighbours quantize to the same score, only one reaches gate 91.
    # A separate high-scoring anchor has a clipped-away box, so still counts.
    writer = _Writer()
    sink = WorkerCutoffPlanes(writer, floor_cent=0, offset=12, shape=(7, 9),
                              has_scores=has_scores, expected_frames=1)
    sink.configure_warp(9, np.eye(2, 3), sink.shape)
    sink.device_counts = count_by_detection
    e = rank_encoding(sink.cutoffs, has_scores)
    plane = np.zeros(sink.shape, np.uint16 if has_scores else np.uint8)
    for y, x, rank, score in ((1, 5, 3, 232), (5, 3, 4, 232), (4, 2, 1, 3)):
        plane[y, x] = rank + score - e.q0 if has_scores else rank
    rows, cols = plane.max(1), plane.max(0)
    assert rank_bounds(rows, cols, 1) == (1, 6, 2, 6)
    sink.consume_ranked(0, e, [1, 0, 1, 1, 0, 1], plane[1:6, 2:6], rows, cols, (1, 2))
    plane.fill(0)  # The asynchronous writer must retain independent storage.
    assert list(writer.rows) == [100, 96, 91, 90, 2, 1]
    assert writer.rows[100][:3] == ((0, 0, 0, 0), 1, int(count_by_detection))
    assert writer.rows[96][:3] == writer.rows[100][:3]
    assert writer.rows[91][:3] == ((5, 6, 3, 4), 2, 1)
    assert writer.rows[90][:3] == ((1, 6, 3, 6), 3, 1)
    assert writer.rows[2][:3] == writer.rows[90][:3]
    assert writer.rows[1][:3] == ((1, 6, 2, 6), 4, 1)
    for key, positives in ((100, 0), (96, 0), (91, 1), (90, 2), (2, 2), (1, 3)):
        mask, scores = writer.rows[key][3:]
        assert mask.sum() == positives and mask.dtype == np.uint8 and mask.flags.c_contiguous
        if has_scores:
            assert scores.dtype == np.uint8 and scores.flags.c_contiguous
            assert not scores[mask == 0].any()
            assert sorted(scores[mask > 0]) == ([3, 232, 232] if key == 1 else [232] * positives)
        else:
            assert scores is None
    assert sink.counters['mask_decodes'] == 1
    assert sink.counters['anchors_once'] == 4
    assert sink.counters['scalar_anchor_entries'] == 14
    assert sink.counters['active_bins'] == 4
    assert sink.counters['rank_crop_d2h_bytes'] == 20 * e.width
    assert sink.counters['identical_native_crops_reused'] == 2


def test_rank_packet_failure_stops_emission_without_retry():
    class Broken(_Writer):
        def put(self, *args, **kwargs):
            super().put(*args, **kwargs)
            if len(self.rows) == 2:
                raise OSError('insufficient space')

        def abort(self, reason):
            self.aborted = reason

    writer = Broken()
    sink = WorkerCutoffPlanes(writer, floor_cent=0, offset=12, shape=(1, 1),
                              has_scores=False, expected_frames=1)
    e = rank_encoding(sink.cutoffs, False)
    plane = np.array([[6]], np.uint8)
    sink.consume_ranked(0, e, [1] * 6, plane, plane[0], plane[0], (0, 0))
    assert list(writer.rows) == [100, 96]
    assert writer.aborted == sink.reason == 'insufficient space'


@pytest.mark.parametrize('failure', ['compile', 'missing_symbol', 'device_fault'])
def test_rank_preflight_is_cached_only_for_recoverable_failures(monkeypatch, failure):
    """Exercise NVRTC and driver error handling without loading a device."""
    import contextlib
    import sys
    from types import SimpleNamespace
    from XTA import sweep_rank_cuda

    class CompileError(Exception):
        pass

    class DriverError(Exception):
        def __init__(self, status):
            self.status = status

    attempts = []

    def compile_module(**kwargs):
        attempts.append(kwargs['name_expressions'])
        if failure == 'compile':
            raise CompileError('cannot compile')
        status = 500 if failure == 'missing_symbol' else 700
        return SimpleNamespace(get_function=lambda name: missing(name, status))

    def missing(name, status):
        raise DriverError(status)

    cuda = SimpleNamespace(Device=lambda device: contextlib.nullcontext(),
                           compiler=SimpleNamespace(CompileException=CompileError),
                           nvrtc=SimpleNamespace(NVRTCError=CompileError),
                           driver=SimpleNamespace(CUDADriverError=DriverError))
    monkeypatch.setitem(sys.modules, 'cupy', SimpleNamespace(RawModule=compile_module, cuda=cuda))
    sweep_rank_cuda.rank_kernels.cache_clear()
    try:
        for _ in range(2):
            if failure == 'device_fault':
                with pytest.raises(DriverError):
                    sweep_rank_cuda.rank_kernels(0)
            else:
                assert sweep_rank_cuda.rank_kernels(0) is None
        assert len(attempts) == (2 if failure == 'device_fault' else 1)
    finally:
        sweep_rank_cuda.rank_kernels.cache_clear()


def test_missing_rank_capability_uses_disjoint_bins_before_writing(monkeypatch):
    from types import SimpleNamespace
    from XTA import sweep_proto, sweep_rank_cuda

    torch = pytest.importorskip('torch')
    device = SimpleNamespace(index=0)
    head = SimpleNamespace(shape=(7, 12), ndim=2, is_cuda=True, device=device, dtype=torch.float32)
    proto = SimpleNamespace(shape=(2, 3, 3), ndim=3, device=device, dtype=torch.float32)
    sink = WorkerCutoffPlanes(_Writer(), floor_cent=0, offset=12, shape=(12, 12),
                              has_scores=False, expected_frames=1)
    sink.configure_warp(12, np.eye(2, 3), sink.shape)
    monkeypatch.setattr(sweep_rank_cuda, 'rank_kernels', lambda device: None)

    class BinsSelected(Exception):
        pass

    def bins(head, cutoffs):
        raise BinsSelected

    monkeypatch.setattr(sweep_proto, '_candidate_bins', bins)
    with pytest.raises(BinsSelected):
        sweep_proto.consume_sibling_bins(sink, 0, head, proto, SimpleNamespace(shape=(1, 1, 12, 12)))
    assert sink.frames_written == 0 and not sink.writer.rows and sink.reason is None


def test_wide_code_probe_declines_missing_conversion_only(monkeypatch):
    from XTA import sweep_rank_cuda

    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch, 'uint16', object(), raising=False)

    def missing_conversion(*args, **kwargs):
        raise RuntimeError('convert not implemented for UInt16')

    def device_error(*args, **kwargs):
        raise RuntimeError('CUDA illegal access')

    sweep_rank_cuda.supports_wide_codes.cache_clear()
    try:
        monkeypatch.setattr(torch, 'zeros', missing_conversion)
        assert not sweep_rank_cuda.supports_wide_codes('cuda:0')
        monkeypatch.setattr(torch, 'zeros', device_error)
        assert not sweep_rank_cuda.supports_wide_codes('cuda:0')
        with pytest.raises(RuntimeError, match='illegal access'):
            sweep_rank_cuda.supports_wide_codes('cuda:1')
    finally:
        sweep_rank_cuda.supports_wide_codes.cache_clear()
