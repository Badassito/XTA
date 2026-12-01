
"""Range-decoder output admission and streaming readiness contracts."""
from contextlib import contextmanager
import os
import shutil
import subprocess
import threading

import numpy as np
import pytest

from XTA import ffv1_range_decode as ranges, media


@pytest.fixture(scope='module')
def ffv1_fixture(tmp_path_factory):
    if shutil.which('ffmpeg') is None:
        pytest.skip('ffmpeg is required for the FFV1 range fixture')
    path = tmp_path_factory.mktemp('range_source') / 'fixture.mkv'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=64x48:rate=20:duration=1.7',
        '-c:v', 'ffv1', '-level', '3', '-slicecrc', '1', '-pix_fmt', 'gray', '-g', '3', str(path),
    ], check=True)
    try:
        ranges.index_file(path)
    except ranges.UnsupportedMatroska as exc:
        pytest.skip(f'Installed FFmpeg cannot encode the restricted range fixture: {exc}')
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-f', 'rawvideo', '-pix_fmt', 'gray',
        '-vsync', '0', '-',
    ])
    return path, np.frombuffer(raw, dtype=np.uint8).reshape(34, 48, 64)


@pytest.mark.parametrize('windows', [
    ((1, 34),),
    ((0, 33),),
    ((0, 18), (21, 34)),
    ((0, 18), (15, 34)),
    ((0, 18), (18, 18), (18, 34)),
    ((0, 1), (1, 34)),
])
def test_incomplete_or_unaligned_plan_never_writes(ffv1_fixture, tmp_path, monkeypatch, windows):
    video, reference = ffv1_fixture
    untouched = bytes([81]) * reference.nbytes
    destination = bytearray(untouched)
    monkeypatch.setattr(ranges, '_plan_decode_windows', lambda *args: windows)

    def unexpected(*args):
        pytest.fail('invalid ranges reached decoder launch or publication')

    monkeypatch.setattr(media, '_spawn_decode_process', unexpected)
    with memoryview(destination) as raw_view:
        assert not ranges.try_decode_ffv1_ranges(
            video, tmp_path, reference.shape, raw_view, requested_decoders=2, thread_budget=4,
            mark_ready=unexpected,
        )
    assert destination == untouched


@pytest.mark.parametrize('view_kind', ['readonly', 'multidimensional', 'nonbyte', 'wrongsize', 'strided'])
def test_destination_must_be_complete_writable_one_dimensional_gray8(tmp_path, monkeypatch, view_kind):
    shape = (4, 3, 2)
    if view_kind == 'readonly':
        destination = memoryview(bytes(24))
    elif view_kind == 'multidimensional':
        destination = memoryview(np.zeros(shape, dtype=np.uint8))
    elif view_kind == 'nonbyte':
        destination = memoryview(np.zeros(12, dtype=np.uint16))
    elif view_kind == 'wrongsize':
        destination = memoryview(bytearray(23))
    else:
        destination = memoryview(bytearray(48))[::2]
    input_path = tmp_path / 'unused.mkv'

    def unexpected(*args):
        pytest.fail('invalid destination reached source I/O or publication')

    monkeypatch.setattr(ranges, 'index_file', unexpected)
    with destination, pytest.raises(ValueError, match='writable contiguous gray8 byte view'):
        ranges.try_decode_ffv1_ranges(
            input_path, tmp_path, shape, destination, requested_decoders=2, thread_budget=4,
            mark_ready=unexpected,
        )


def test_later_range_finishes_first_without_releasing_waiters(ffv1_fixture, tmp_path, monkeypatch):
    video, reference = ffv1_fixture
    later_first = ranges._plan_decode_windows(ranges.index_file(video), 2)[1][0]
    release_first = threading.Event()
    first_started = threading.Event()
    later_finished = threading.Event()
    verified_entered = threading.Event()
    finish_verification = threading.Event()
    low_ready, middle_ready, full_ready = (threading.Event() for _ in range(3))
    original_command = ranges._range_command
    original_stdout = media._synchronous_decode_stdout

    def ordered_command(index, first, stop, header, threads):
        if first == 0:
            first_started.set()
            assert release_first.wait(15), 'timed out waiting to let the first range run'
        return original_command(index, first, stop, header, threads)

    @contextmanager
    def track_stdout(process):
        with original_stdout(process) as stdout:
            yield stdout
        if not release_first.is_set():
            later_finished.set()

    def verify():
        verified_entered.set()
        assert finish_verification.wait(15), 'test did not release final verification'

    monkeypatch.setenv('YOLO_TTA_FFV1_RANGE_DECODERS', '2')
    monkeypatch.setenv('YOLO_TTA_FFMPEG_DECODE_THREADS', '4')
    monkeypatch.setattr(ranges, '_range_command', ordered_command)
    monkeypatch.setattr(media, '_synchronous_decode_stdout', track_stdout)
    array = media.decode_video_to_memmap_gray8_streaming(
        video, tmp_path / 'gray8.raw', num_frames=len(reference), height=48, width=64,
        overwrite=True, prefer_memory=False, prefer_memfd=False, on_verified=verify,
    )
    readiness = media.volume_readiness(array)

    def wait(event, frame):
        if frame is None:
            readiness.wait_all()
        else:
            readiness.wait_for_slice(frame)
        event.set()

    waiters = [
        threading.Thread(target=wait, args=(low_ready, 0), daemon=True),
        threading.Thread(target=wait, args=(middle_ready, later_first), daemon=True),
        threading.Thread(target=wait, args=(full_ready, None), daemon=True),
    ]
    try:
        for waiter in waiters:
            waiter.start()
        assert first_started.wait(10) and later_finished.wait(10)
        assert not (low_ready.is_set() or middle_ready.is_set() or full_ready.is_set())
        release_first.set()
        assert verified_entered.wait(10)
        assert low_ready.wait(10) and middle_ready.wait(10)
        assert not full_ready.is_set()
        finish_verification.set()
        assert full_ready.wait(10)
        np.testing.assert_array_equal(array, reference)
    finally:
        release_first.set()
        finish_verification.set()
        for waiter in waiters:
            waiter.join(10)
        assert media.wait_for_streaming_producers(timeout=10)
        media.close_memmap_array(array)


def test_source_change_after_range_admission_fails_without_silent_fallback(ffv1_fixture, tmp_path, monkeypatch):
    video, reference = ffv1_fixture
    copy = tmp_path / 'source.mkv'
    shutil.copyfile(video, copy)
    original = ranges._range_command
    mutated = threading.Event()

    def change_source(index, first, stop, header, threads):
        if not mutated.is_set():
            stat = copy.stat()
            os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
            mutated.set()
        return original(index, first, stop, header, threads)

    monkeypatch.setattr(ranges, '_range_command', change_source)
    with memoryview(bytearray(reference.nbytes)) as destination:
        with pytest.raises(RuntimeError, match='source changed'):
            ranges.try_decode_ffv1_ranges(
                copy, tmp_path, reference.shape, destination, requested_decoders=2, thread_budget=4,
                mark_ready=lambda first, stop: None,
            )
    assert mutated.is_set()
