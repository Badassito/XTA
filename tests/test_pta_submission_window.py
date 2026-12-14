from concurrent.futures import ThreadPoolExecutor
import pickle
import random
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from XTA import pta_inputs, pta_phase_transport, pta_workers


def test_index_window_cancels_pending_and_joins_active_reader(monkeypatch):
    calls = []
    other_active, release, full, settled, stopping = (threading.Event() for _ in range(5))

    class ObservedPool(ThreadPoolExecutor):
        def submit(self, function, index):
            calls.append(index)
            future = super().submit(function, index)
            if len(calls) == 4:
                full.set()
            return future

        def shutdown(self, *args, **kwargs):
            stopping.set()
            return super().shutdown(*args, **kwargs)

    def read(index):
        if index == 0:
            assert other_active.wait(5) and full.wait(5)
            raise ValueError('bad frame')
        other_active.set()
        assert release.wait(5)
        settled.set()

    monkeypatch.setattr(pta_inputs, 'ThreadPoolExecutor', ObservedPool)
    with ThreadPoolExecutor(1) as caller:
        result = caller.submit(pta_inputs.parallel_for_indices, 10000, read, workers=2,
                               desc='read', show_progress=False)
        try:
            assert stopping.wait(5) and calls == list(range(4))
            assert not result.done()
        finally:
            release.set()
        with pytest.raises(ValueError, match='bad frame'):
            result.result(5)
    assert settled.is_set() and calls == list(range(4))


def test_late_nvjpeg_fallback_restores_every_opencv_plane(monkeypatch, tmp_path):
    paths = []
    for i in range(4):
        path = tmp_path / f'{i}.jpg'
        assert cv2.imwrite(str(path), np.arange(48, dtype=np.uint8).reshape(6, 8) + i * 22)
        paths.append(path)
    expected = np.stack([pta_inputs._read_gray_image_opencv(path) for path in paths])

    def late_failure(images, volume, **kwargs):
        volume[:2] = 199
        raise RuntimeError('late decoder failure')

    monkeypatch.setattr(pta_inputs, '_decode_jpeg_sequence_nvimgcodec', late_failure)
    warnings = pta_workers.WarningLog()
    result, _ = pta_inputs.load_image_sequence_to_memory(
        paths, workers=2, warnings=warnings, jpeg_decode_backend='auto', jpeg_device_ids=(0,))
    np.testing.assert_array_equal(result, expected)
    assert warnings.counts['nvjpeg_fallback_to_opencv'] == 1
    assert warnings.counts['image_sequence_decoded_direct_grayscale'] == 1
    with pytest.raises(RuntimeError, match='late decoder'):
        pta_inputs.load_image_sequence_to_memory(
            paths, workers=2, warnings=warnings, jpeg_decode_backend='nvjpeg', jpeg_device_ids=(0,))


@pytest.mark.parametrize('batch_size', [0, 1, 4, 16])
def test_spilled_index_preserves_item_seed_order_and_frame_envelopes(monkeypatch, batch_size):
    plans = [SimpleNamespace(tag=tag, view=SimpleNamespace(
        family=family, shared_view=None if family == 'cpr' else object()))
        for tag, family in [('axial', 'regular'), ('curved', 'cpr')]]
    candidates = [SimpleNamespace(parent_view_tag=p.tag, frame_idx=frame, item_key=item,
                  augmentation_index=version, order=frame * 10 + version,
                  augmentation_seed=frame + 1729 * version)
                  for p in plans for frame in range(7) for item in ('z', 'a')
                  for version in range(1 + frame % 4)]
    random.Random(123).shuffle(candidates)
    small = pta_workers.build_phase_render_tasks(plans, candidates, gpu_batch_size=batch_size)
    monkeypatch.setattr(pta_phase_transport, 'IN_MEMORY_CANDIDATES', 0)
    disk = pta_workers.build_phase_render_tasks(plans, candidates, gpu_batch_size=batch_size)
    assert isinstance(disk, pta_phase_transport.DiskIndexedRenderTasks)
    with ThreadPoolExecutor(4) as readers:
        assert list(readers.map(disk.__getitem__, range(len(disk)))) == list(small)


def test_queue_credits_include_completed_results_and_admit_oversized_task_exclusively():
    window = pta_phase_transport.RenderWindow(2, byte_limit=100)
    calls = []
    sizes = [8, 11, 130, 7, 7, 7, 7, 7]
    handle = SimpleNamespace(tasks=[bytes([i]) * size for i, size in enumerate(sizes)])
    window.add(handle, (1, 'A'), None)

    def dispatched(h, meta, packed, size):
        assert h is handle and meta == (1, 'A')
        task = pickle.loads(pickle.dumps(packed))
        if size > window.byte_limit:
            assert window.count == 0
        calls.append((task, size))

    window.fill(dispatched, pack=True)
    assert len(calls) == 2
    window.fill(dispatched, pack=True)
    assert len(calls) == 2
    for i in range(len(sizes)):
        task, size = calls[i]
        assert task == handle.tasks[i]
        window.consumed(pta_phase_transport.RenderCompletion((1, 'A'), 1, None, size))
        window.fill(dispatched, pack=True)
    assert not window.phases and window.count == window.bytes == 0


def test_large_filtered_index_uses_original_offsets_and_never_builds_all_tasks():
    plans = [SimpleNamespace(tag='x')]
    size = pta_phase_transport.IN_MEMORY_CANDIDATES + 32
    source = [SimpleNamespace(parent_view_tag='x', frame_idx=i, item_key='full', order=i,
                              augmentation_index=0, keep=i >= 5) for i in range(size)]
    retained = pta_phase_transport.RetainedRenderCandidates(source)
    tasks = pta_workers.build_phase_render_tasks(plans, retained)
    assert isinstance(tasks, pta_phase_transport.DiskIndexedRenderTasks)
    assert tasks.candidates is source and len(tasks) == len(retained) == size - 5
    assert tasks[0].items[0][1][0] is source[5]
    assert tasks[-1].items[0][1][0] is source[-1]


@pytest.mark.parametrize('raw_reads', [0, 6])
def test_graceful_close_executes_registered_remainder(monkeypatch, raw_reads):
    calls = []
    def render(payload, index):
        calls.append(index)
        return 1, {}, {}, {}, pta_workers.DeferredForegroundCounts()
    monkeypatch.setattr(pta_workers, '_render_task_entry_thread', render)
    pool = pta_workers.PersistentRenderPool(backend='thread', workers=1)
    handle = pta_workers.RenderPhaseHandle('', 0, None, range(20), {})
    assert pool.submit_phase(handle, meta=(0, 'A')) == 20
    assert pool._render_window.count == 4
    for _ in range(raw_reads):
        meta, result, error = pool.results.get(timeout=5)
        assert meta == (0, 'A') and result[0] == 1 and error is None
    pool.close()
    assert calls == list(range(20))
