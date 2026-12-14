"""Video decoding, processing-volume resize, and source lifecycle."""

from __future__ import annotations

from contextlib import contextmanager
import io
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import weakref
from functools import lru_cache
from pathlib import Path
from typing import (
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    TYPE_CHECKING,
    Tuple,
)
import numpy as np
from ._deps import cv2, tqdm

from .config import (
    GIB,
    AzimuthalViewRequest,
)

# Explicit lower-layer dependencies keep imports one-way.
from .workspace import (
    _cpu_count,
    _env_flag,
    _env_float,
    _env_int,
)
from .runtime import (
    allocate_workspace_array,
    array_nbytes,
    choose_parallel_chunk_size,
    choose_slice_parallel_workers,
    close_memmap_array,
    parallel_for_indices_chunked,
    runtime_telemetry,
    runtime_telemetry_phase,
    runtime_trace_event,
)


if TYPE_CHECKING:
    from .backprojection import azimuthal_full_coverage_angle_deg

def _require_bin(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required executable not found on PATH: {name}")

def _spawn_subprocess_with_retry(spawn: Callable[[], object], desc: str) -> object:
    """Launch one subprocess, retrying transient OS-level spawn failures.

 Under SLURM memory pressure, fork/exec of this large process intermittently fails with
 OSError even though the binary is on PATH (observed as [Errno 14] Bad address: 'ffmpeg').
 Retry the launch up to two more times with a short wait; if it still fails, raise so the
 caller (and any VolumeReadiness consumers) fail loudly instead of continuing without
 their producer."""
    attempts = max(1, _env_int('YOLO_TTA_SUBPROCESS_SPAWN_ATTEMPTS', 3))
    wait_seconds = max(0.0, _env_float('YOLO_TTA_SUBPROCESS_SPAWN_RETRY_SECONDS', 1.0))
    last_exc: Optional[OSError] = None
    for attempt in range(1, attempts + 1):
        try:
            return spawn()
        except OSError as exc:
            # OSError covers the transient EFAULT/ENOMEM class and FileNotFoundError; a
            # process that launched but exited nonzero raises CalledProcessError instead
            # and is never retried here.
            last_exc = exc
            if attempt >= attempts:
                break
            print(
                f'Warning: {desc} failed to launch (attempt {attempt}/{attempts}: {exc}); '
                f'retrying in {wait_seconds:g}s.'
            )
            time.sleep(wait_seconds)
    raise RuntimeError(
        f'{desc} could not be launched after {attempts} attempts; aborting instead of '
        f'continuing without it: {last_exc}'
    ) from last_exc

def _enlarge_decode_pipe(stream) -> int:
    """Raise a Linux decode pipe from the 64 KiB default to the system maximum.

    Raw gray frames are ~9 MB each; a 64 KiB pipe forces many small handoffs
    between ffmpeg and the reader. The Windows path already uses a 1 MiB pipe for
    the same reason. YOLO_TTA_DECODE_PIPE_RESIZE=0 keeps the default. Returns the
    resulting pipe size in bytes, or 0 when unknown.
    """
    try:
        import fcntl
        fd = stream.fileno()
        get_size = getattr(fcntl, 'F_GETPIPE_SZ', 1032)
        if _env_flag('YOLO_TTA_DECODE_PIPE_RESIZE', True):
            try:
                limit = int(Path('/proc/sys/fs/pipe-max-size').read_text().strip())
            except Exception:
                limit = 1024 * 1024
            target = max(64 * 1024, min(int(limit), 16 * 1024 * 1024))
            try:
                fcntl.fcntl(fd, getattr(fcntl, 'F_SETPIPE_SZ', 1031), target)
            except OSError:
                pass  # Busy or limited pipes keep their current size.
        return int(fcntl.fcntl(fd, get_size))
    except Exception:
        return 0


def _process_cpu_seconds(pid: int) -> float:
    """CPU seconds (all threads) of a live Linux child; -1 when unavailable."""
    try:
        text = Path(f'/proc/{int(pid)}/stat').read_text()
        fields = text[text.rindex(')') + 2:].split()
        ticks = float(os.sysconf('SC_CLK_TCK'))
        return (int(fields[11]) + int(fields[12])) / ticks
    except Exception:
        return -1.0


def _spawn_decode_process(cmd: Sequence[str]) -> subprocess.Popen:
    if os.name != 'nt':
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.stdout is not None:
            proc._xta_pipe_bytes = _enlarge_decode_pipe(proc.stdout)
        return proc
    import _winapi
    import msvcrt
    from contextlib import ExitStack

    # Windows' small default pipe throttles raw frames even with parallel decode.
    read_handle, write_handle = _winapi.CreatePipe(None, 1024 * 1024)
    read_fd = write_fd = reader = writer = proc = None
    try:
        read_fd = msvcrt.open_osfhandle(read_handle, os.O_RDONLY | os.O_BINARY)
        read_handle = None
        reader = os.fdopen(read_fd, 'rb')
        read_fd = None
        write_fd = msvcrt.open_osfhandle(write_handle, os.O_WRONLY | os.O_BINARY)
        write_handle = None
        writer = os.fdopen(write_fd, 'wb', buffering=0)
        write_fd = None
        proc = subprocess.Popen(cmd, stdout=writer, stderr=subprocess.PIPE)
        writer.close()
        writer = None
        proc.stdout = reader
        reader = None
        proc._xta_pipe_bytes = 1024 * 1024
        return proc
    except BaseException:
        if proc is not None:
            try:
                proc.kill()
                proc.wait()
            finally:
                if proc.stderr is not None:
                    proc.stderr.close()
        raise
    finally:
        with ExitStack() as cleanup:
            for handle in (read_handle, write_handle):
                if handle is not None:
                    cleanup.callback(_winapi.CloseHandle, handle)
            for fd in (read_fd, write_fd):
                if fd is not None:
                    cleanup.callback(os.close, fd)
            for stream in (reader, writer):
                if stream is not None:
                    cleanup.callback(stream.close)


def ffmpeg_decode_threads() -> int:
    """Return the decoder thread count for input-volume materialization.

 The earlier decode path left FFmpeg to choose its own threading. On large
 FFV1/Matroska inputs this can silently become a single-decoder bottleneck
 before the first prediction volume is even scheduled. Default to the full
 visible CPU allocation; set ``YOLO_TTA_FFMPEG_DECODE_THREADS`` to pin a
 smaller value for codecs or filesystems that prefer less parallel decode."""
    return max(1, _env_int('YOLO_TTA_FFMPEG_DECODE_THREADS', max(1, _cpu_count())))

class VolumeReadiness:
    """Slice-level readiness gate for streaming decode/cube preprocessing."""

    def __init__(self, total_slices: int, desc: str = 'volume') -> None:
        self.total_slices = max(0, int(total_slices))
        self.desc = str(desc)
        self._slice_events = [threading.Event() for _ in range(self.total_slices)]
        self._all_event = threading.Event()
        self._lock = threading.Lock()
        self._ready_count = 0
        self._exception: Optional[BaseException] = None
        if self.total_slices <= 0:
            self._all_event.set()

    def mark_slice_ready(self, idx: int) -> None:
        idx_i = int(idx)
        if idx_i < 0 or idx_i >= int(self.total_slices):
            return
        ev = self._slice_events[idx_i]
        if ev.is_set():
            return
        with self._lock:
            if not ev.is_set():
                ev.set()
                self._ready_count += 1
                if self._ready_count >= self.total_slices:
                    self._all_event.set()

    def mark_all_ready(self) -> None:
        with self._lock:
            for ev in self._slice_events:
                ev.set()
            self._ready_count = self.total_slices
            self._all_event.set()

    def mark_failed(self, exc: BaseException) -> None:
        with self._lock:
            self._mark_failed_locked(exc)

    def _mark_failed_locked(self, exc: BaseException) -> None:
        # First failure wins: never replace a recorded root cause with a later, more
        # generic one (e.g. the decode finally's returncode error after the real EOF
        # error, or the shutdown abort after a real producer failure).
        if self._exception is None:
            self._exception = exc
        for ev in self._slice_events:
            ev.set()
        self._all_event.set()

    def _raise_if_failed(self) -> None:
        exc = self._exception
        if exc is not None:
            raise RuntimeError(f'{self.desc} producer failed before required slice data was ready') from exc

    def wait_for_slice(self, idx: int) -> None:
        idx_i = int(idx)
        if idx_i < 0 or idx_i >= int(self.total_slices):
            raise IndexError(idx_i)
        self._slice_events[idx_i].wait()
        self._raise_if_failed()

    def wait_all(self) -> None:
        self._all_event.wait()
        self._raise_if_failed()

    def fail_if_incomplete(self, exc: BaseException) -> bool:
        """Mark_failed unless the volume already completed or failed; True if failed here.

 Check and mark happen under one lock hold, so a producer completing concurrently
 cannot be marked failed after the fact, and an already-recorded root-cause
 exception is never replaced by the generic abort error."""
        with self._lock:
            if self._all_event.is_set():
                return False
            self._mark_failed_locked(exc)
            return True

_VOLUME_READINESS_BY_ARRAY_ID: Dict[int, VolumeReadiness] = {}

_STREAMING_PRODUCER_ABORT = threading.Event()

_STREAMING_PRODUCER_LOCK = threading.Lock()

_ACTIVE_STREAMING_PRODUCER_THREADS: set[threading.Thread] = set()

_ACTIVE_STREAMING_PRODUCER_PROCESSES: set[subprocess.Popen] = set()

def _start_streaming_producer(target: Callable[[], None], *, name: str) -> None:
    """Start and lifecycle-track one daemon producer."""
    thread: Optional[threading.Thread] = None

    def _tracked() -> None:
        try:
            target()
        finally:
            assert thread is not None
            with _STREAMING_PRODUCER_LOCK:
                _ACTIVE_STREAMING_PRODUCER_THREADS.discard(thread)

    thread = threading.Thread(target=_tracked, name=str(name), daemon=True)
    with _STREAMING_PRODUCER_LOCK:
        _ACTIVE_STREAMING_PRODUCER_THREADS.add(thread)
    try:
        thread.start()
    except BaseException:
        with _STREAMING_PRODUCER_LOCK:
            _ACTIVE_STREAMING_PRODUCER_THREADS.discard(thread)
        raise

def _register_streaming_subprocess(proc: subprocess.Popen) -> None:
    with _STREAMING_PRODUCER_LOCK:
        _ACTIVE_STREAMING_PRODUCER_PROCESSES.add(proc)

def _unregister_streaming_subprocess(proc: subprocess.Popen) -> None:
    with _STREAMING_PRODUCER_LOCK:
        _ACTIVE_STREAMING_PRODUCER_PROCESSES.discard(proc)

def streaming_producers_aborted() -> bool:
    return _STREAMING_PRODUCER_ABORT.is_set()

def abort_streaming_producers(reason: str = 'pipeline aborted') -> None:
    _STREAMING_PRODUCER_ABORT.set()
    exc = RuntimeError(f'streaming producer aborted: {reason}')
    for readiness in list(_VOLUME_READINESS_BY_ARRAY_ID.values()):
        try:
            readiness.fail_if_incomplete(exc)
        except Exception:
            pass
    with _STREAMING_PRODUCER_LOCK:
        processes = list(_ACTIVE_STREAMING_PRODUCER_PROCESSES)
    for proc in processes:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass

def wait_for_streaming_producers(timeout: Optional[float] = None) -> bool:
    """Join tracked producer threads; return False if any exceed the deadline."""
    deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
    while True:
        with _STREAMING_PRODUCER_LOCK:
            threads = [thread for thread in _ACTIVE_STREAMING_PRODUCER_THREADS if thread.is_alive()]
        if not threads:
            return True
        for thread in threads:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
            if deadline is not None and time.monotonic() >= deadline:
                with _STREAMING_PRODUCER_LOCK:
                    return not any(
                        candidate.is_alive() for candidate in _ACTIVE_STREAMING_PRODUCER_THREADS
                    )

def reset_streaming_state_for_new_run() -> None:
    """Clear sticky abort/readiness state after all previous producers settled."""
    with _STREAMING_PRODUCER_LOCK:
        live_threads = [
            thread for thread in _ACTIVE_STREAMING_PRODUCER_THREADS if thread.is_alive()
        ]
        live_processes = [
            proc for proc in _ACTIVE_STREAMING_PRODUCER_PROCESSES if proc.poll() is None
        ]
        if live_threads or live_processes:
            raise RuntimeError(
                'cannot reset streaming state while prior producers remain active: '
                f'threads={[thread.name for thread in live_threads]}, '
                f'processes={[getattr(proc, "pid", None) for proc in live_processes]}'
            )
        _ACTIVE_STREAMING_PRODUCER_THREADS.clear()
        _ACTIVE_STREAMING_PRODUCER_PROCESSES.clear()
        _VOLUME_READINESS_BY_ARRAY_ID.clear()
        _STREAMING_PRODUCER_ABORT.clear()

def streaming_preprocess_enabled() -> bool:
    """Return True when decode/cube preprocessing may run ahead of consumers."""
    return _env_flag('YOLO_TTA_STREAMING_PREPROCESS', True)

def register_volume_readiness(arr: object, readiness: VolumeReadiness) -> None:
    key = id(arr)
    _VOLUME_READINESS_BY_ARRAY_ID[key] = readiness
    # id() is unique only while arr lives: drop the entry with it so a later
    # array at the same address never inherits this readiness.
    weakref.finalize(arr, _VOLUME_READINESS_BY_ARRAY_ID.pop, key, None).atexit = False

def volume_readiness(arr: object) -> Optional[VolumeReadiness]:
    return _VOLUME_READINESS_BY_ARRAY_ID.get(id(arr))

def wait_for_volume_slice_ready(arr: object, idx: int) -> None:
    readiness = volume_readiness(arr)
    if readiness is not None:
        readiness.wait_for_slice(int(idx))

def wait_for_volume_ready(arr: object) -> None:
    # normal consumers that explicitly wait on a lazy processing cube
    # necessarily need its bytes. The inference-tail completion check special-cases an
    # unused proxy and waits only for its decoded source, preserving true laziness.
    lazy_wait = getattr(arr, '_materialize_for_wait', None)
    if callable(lazy_wait):
        lazy_wait()
        return
    readiness = volume_readiness(arr)
    if readiness is not None:
        readiness.wait_all()

def _tail_frame_count_enabled() -> bool:
    """YOLO_TTA_FRAME_COUNT_FULL_SCAN=1 always counts every packet."""
    return not _env_flag('YOLO_TTA_FRAME_COUNT_FULL_SCAN', False)


def _tail_timestamp_frame_count(video_path: Path, stream: Mapping[str, object],
                                container: Mapping[str, object], fps: float) -> Optional[int]:
    """Exact frame count of a constant-rate stream from its last packet timestamp.

    Matroska stores no frame count, and counting packets reads the whole file
    (9-17 s for a 3.5 GB FFV1 input on the cluster's NFS) before decoding can
    start. For a constant-rate stream that starts at zero, the last packet's
    timestamp gives the count after a seek to the end of the file, and the
    container duration must agree with it. Anything else returns None so the
    caller counts every packet. Decoding still fails loudly if the actual frame
    count differs (short read or an ffmpeg write error), so a wrong count cannot
    silently truncate or pad the volume.
    """
    try:
        rate = str(stream.get("r_frame_rate") or "")
        if not rate or rate == "0/0" or rate != str(stream.get("avg_frame_rate") or "") or fps <= 0:
            return None
        start = float(stream.get("start_time"))
        duration = float(container.get("duration"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(start) and abs(start) < 1e-6 and math.isfinite(duration) and duration > 0):
        return None
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-read_intervals", f"{max(0.0, duration - 2.0):.3f}%",
        "-show_entries", "packet=pts_time", "-of", "csv=p=0",
        str(video_path),
    ]
    runtime_trace_event('startup_source_probe_start', phase='tail_timestamp')
    failed = True
    frames = None
    reason = 'probe_error'
    try:
        with runtime_telemetry().span('startup.source_probe.tail_timestamp'):
            probe = _spawn_subprocess_with_retry(
                lambda: subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", check=True,
                ),
                'ffprobe tail timestamp probe',
            )
        times = []
        for line in str(probe.stdout).split():
            value = line.strip().strip(',')
            if value and value != 'N/A':
                times.append(float(value))
        if times:
            last = max(times) * float(fps)
            candidate = int(round(last)) + 1
            matches_frame_grid = abs(last - round(last)) <= 0.25
            if matches_frame_grid and abs(duration * float(fps) - candidate) <= 0.5:
                frames = candidate
                reason = 'accepted'
            elif matches_frame_grid:
                reason = 'container_duration_disagrees'
            else:
                reason = 'timestamp_off_frame_grid'
        else:
            reason = 'no_packet_timestamps'
        failed = False
    except Exception:
        frames = None  # Any probe problem falls back to the exact packet count.
    finally:
        runtime_trace_event('startup_source_probe_done', phase='tail_timestamp', failed=failed,
                            frames=-1 if frames is None else int(frames), reason=reason)
    return frames


@runtime_telemetry_phase('startup.source_probe')
def ffprobe_info(video_path: Path) -> Dict[str, object]:
    """Return dict with width, height, fps, num_frames."""
    _require_bin("ffprobe")
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,start_time:format=duration",
        "-of", "json",
        str(video_path),
    ]
    runtime_trace_event('startup_source_probe_start', phase='metadata')
    failed = True
    try:
        with runtime_telemetry().span('startup.source_probe.metadata'):
            p = _spawn_subprocess_with_retry(
                lambda: subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", check=True,
                ),
                'ffprobe stream metadata probe',
            )
        failed = False
    finally:
        runtime_trace_event('startup_source_probe_done', phase='metadata', failed=failed)
    info = json.loads(p.stdout)
    if "streams" not in info or not info["streams"]:
        raise RuntimeError(f"ffprobe: no video stream found in {video_path}")
    st = info["streams"][0]

    width = int(st.get("width"))
    height = int(st.get("height"))

    def _parse_ratio(r: str) -> float:
        if not r or r == "0/0":
            return 0.0
        num, den = r.split("/")
        den_i = int(den)
        return float(num) / float(den_i) if den_i != 0 else 0.0

    fps = _parse_ratio(str(st.get("avg_frame_rate", "0/0")))
    if fps <= 0:
        fps = _parse_ratio(str(st.get("r_frame_rate", "0/0")))
    if fps <= 0:
        fps = 30.0

    nf = st.get("nb_frames", None)
    if (nf is None or str(nf).strip() == "" or str(nf) == "N/A") and _tail_frame_count_enabled():
        nf = _tail_timestamp_frame_count(video_path, st, info.get("format") or {}, fps)
    if nf is None or str(nf).strip() == "" or str(nf) == "N/A":
        # Fast fallback: count packets without decoding
        fallback_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-count_packets",
            "-show_entries", "stream=nb_read_packets",
            "-of", "json",
            str(video_path),
        ]
        runtime_trace_event('startup_source_probe_start', phase='packet_count')
        failed = True
        try:
            with runtime_telemetry().span('startup.source_probe.packet_count'):
                p2 = _spawn_subprocess_with_retry(
                    lambda: subprocess.run(
                        fallback_cmd, capture_output=True, text=True, encoding="utf-8",
                        errors="replace", check=True,
                    ),
                    'ffprobe packet-count probe',
                )
            failed = False
        finally:
            runtime_trace_event('startup_source_probe_done', phase='packet_count', failed=failed)
        info2 = json.loads(p2.stdout)
        nf = info2["streams"][0].get("nb_read_packets", None)
    if nf is None or str(nf).strip() == "" or str(nf) == "N/A":
        raise RuntimeError(
            "ffprobe could not determine frame count (nb_frames/nb_read_packets missing)."
        )
    num_frames = int(nf)
    return {"width": width, "height": height, "fps": fps, "num_frames": num_frames}

def _start_decode_stderr_reader(
    proc: subprocess.Popen, stderr_tail: bytearray, stderr_errors: list[BaseException],
) -> threading.Thread:
    # Drain diagnostics while stdout is read so both pipes can reach EOF.
    stderr_pipe = proc.stderr
    assert stderr_pipe is not None

    def drain() -> None:
        try:
            with stderr_pipe:
                while chunk := stderr_pipe.read(65536):
                    stderr_tail.extend(chunk)
                    del stderr_tail[:-256 * 1024]
        except BaseException as exc:
            stderr_errors.append(exc)

    reader = threading.Thread(target=drain, name='gray8-decode-stderr', daemon=True)
    reader.start()
    proc.stderr = None  # communicate must not race the dedicated reader.
    return reader


@contextmanager
def _synchronous_decode_stdout(proc: subprocess.Popen):
    stderr_tail, stderr_errors = bytearray(), []
    stderr_reader = None
    try:
        assert proc.stdout is not None
        stderr_reader = _start_decode_stderr_reader(proc, stderr_tail, stderr_errors)
        yield proc.stdout
    except BaseException:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        raise
    finally:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
                proc.stdout = None
            if proc.stderr is not None:
                proc.stderr.close()
        finally:
            proc.wait()
            if stderr_reader is not None:
                stderr_reader.join()
    if proc.returncode != 0:
        msg = stderr_tail.decode('utf-8', errors='replace')
        raise RuntimeError(f'ffmpeg decode failed: {msg}')
    if stderr_errors:
        raise RuntimeError('Could not read ffmpeg decode diagnostics') from stderr_errors[0]


@runtime_telemetry_phase('startup.decode')
def decode_video_to_memmap_gray8(
    input_video: Path,
    out_dat: Path,
    num_frames: int,
    width: int,
    height: int,
    overwrite: bool = False,
    *,
    prefer_memory: bool = True,
    prefer_memfd: bool = False,
    reserve_bytes: int = 32 * GIB,
    strict_frame_count: bool = False,
) -> np.ndarray:
    """Decode gray8 frames, optionally verifying the declared count against EOF."""
    _require_bin("ffmpeg")

    shape = (int(num_frames), int(height), int(width))
    reuse_existing = bool(not strict_frame_count and not overwrite and out_dat.exists() and not prefer_memory and not prefer_memfd)
    arr = allocate_workspace_array(
        shape=shape,
        dtype=np.uint8,
        path=out_dat,
        desc='Decoded gray8 input volume',
        prefer_memory=bool(prefer_memory),
        prefer_memfd=bool(prefer_memfd),
        reserve_bytes=int(reserve_bytes),
        reuse_existing=bool(reuse_existing),
        initialize_zero=False,
    )
    if reuse_existing and isinstance(arr, np.memmap):
        return arr

    raw_bytes = memoryview(np.ascontiguousarray(arr) if not arr.flags['C_CONTIGUOUS'] else arr).cast('B')
    if raw_bytes.obj is not arr:
        arr = np.asarray(raw_bytes.obj).reshape(shape)
        raw_bytes = memoryview(arr).cast('B')

    frame_bytes = int(width) * int(height)
    chunk_frames = max(1, min(128, max(1, (256 * 1024 * 1024) // max(1, frame_bytes))))

    cmd = [
        "ffmpeg",
        "-v", "error",
        "-threads", str(ffmpeg_decode_threads()),
        "-i", str(input_video),
        *(["-map", "0:v:0"] if strict_frame_count else []),
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-vsync", "0",
        "-",
    ]
    print(f'FFmpeg gray8 decode threads: {ffmpeg_decode_threads()}')
    runtime_trace_event('startup_decode_start', streaming=False, frames=int(num_frames))
    process_verified = False
    try:
        proc = _spawn_subprocess_with_retry(
            lambda: _spawn_decode_process(cmd),
            'ffmpeg gray8 decode',
        )
        with _synchronous_decode_stdout(proc) as stdout:
            with tqdm(total=num_frames, desc='Decoding input volume (gray8)') as pbar:
                for start in range(0, num_frames, chunk_frames):
                    nframes = min(chunk_frames, num_frames - start)
                    need = nframes * frame_bytes
                    offset = start * frame_bytes
                    with raw_bytes[offset:offset + need] as view:
                        filled = 0
                        while filled < need:
                            with view[filled:] as pending:
                                nread = stdout.readinto(pending)
                            if nread is None or nread <= 0:
                                raise RuntimeError(f'Unexpected EOF while decoding frames starting at {start}/{num_frames}; the input '
                                                   'has fewer frames than probed (YOLO_TTA_FRAME_COUNT_FULL_SCAN=1 counts every packet)')
                            filled += nread
                    pbar.update(nframes)
            if strict_frame_count and stdout.read(1):
                raise RuntimeError(
                    f'Frame count mismatch: decoded more than the declared {num_frames} frames from {input_video}'
                )
        process_verified = True
    finally:
        raw_bytes.release()
        if not process_verified:
            close_memmap_array(arr)
            arr = None  # The traceback can outlive the failed scratch mapping.
        runtime_trace_event('startup_decode_done', streaming=False, failed=not process_verified,
                            frames=int(num_frames))
    return arr

def decode_video_to_memmap_gray8_streaming(
    input_video: Path,
    out_dat: Path,
    num_frames: int,
    width: int,
    height: int,
    overwrite: bool = False,
    *,
    prefer_memory: bool = True,
    prefer_memfd: bool = False,
    reserve_bytes: int = 32 * GIB,
    on_verified: Optional[Callable[[], None]] = None,
) -> np.ndarray:
    """Start ffmpeg gray8 decode in the background and return its destination array immediately."""
    _require_bin("ffmpeg")
    shape = (int(num_frames), int(height), int(width))
    reuse_existing = bool(not overwrite and out_dat.exists() and not prefer_memory and not prefer_memfd)
    arr = allocate_workspace_array(
        shape=shape,
        dtype=np.uint8,
        path=out_dat,
        desc='Decoded gray8 input volume [streaming producer]',
        prefer_memory=bool(prefer_memory),
        prefer_memfd=bool(prefer_memfd),
        reserve_bytes=int(reserve_bytes),
        reuse_existing=bool(reuse_existing),
        initialize_zero=False,
    )
    readiness = VolumeReadiness(int(num_frames), desc='streaming ffmpeg gray8 decode')
    register_volume_readiness(arr, readiness)
    if reuse_existing and isinstance(arr, np.memmap):
        readiness.mark_all_ready()
        if on_verified is not None:
            on_verified()
        return arr

    raw_bytes = memoryview(np.ascontiguousarray(arr) if not arr.flags['C_CONTIGUOUS'] else arr).cast('B')
    if raw_bytes.obj is not arr:
        arr = np.asarray(raw_bytes.obj).reshape(shape)
        raw_bytes = memoryview(arr).cast('B')
        register_volume_readiness(arr, readiness)

    frame_bytes = int(width) * int(height)
    chunk_frames = max(1, min(128, max(1, (256 * 1024 * 1024) // max(1, frame_bytes))))

    @runtime_telemetry_phase('startup.decode')
    def _decode_worker() -> None:
        cmd = [
            "ffmpeg", "-v", "error", "-threads", str(ffmpeg_decode_threads()),
            "-i", str(input_video), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray", "-vsync", "0", "-",
        ]
        print(f'FFmpeg gray8 streaming decode threads: {ffmpeg_decode_threads()}')
        runtime_trace_event('startup_decode_start', streaming=True, frames=int(num_frames))
        # The launch itself must sit inside the failure path: a spawn OSError that escaped
        # this thread used to leave the VolumeReadiness unmarked, so every consumer of the
        # decoded volume blocked forever on wait_for_slice while the pipeline "continued".
        proc: Optional[subprocess.Popen] = None
        stderr_tail, stderr_errors = bytearray(), []
        stderr_reader = None
        process_verified = False
        view = None
        try:
            requested_decoders = _env_int('YOLO_TTA_FFV1_RANGE_DECODERS', 0)
            if requested_decoders > 1:
                from .ffv1_range_decode import try_decode_ffv1_ranges

                def mark_range_ready(first, stop):
                    for frame_idx in range(first, min(stop, int(num_frames) - 1)):
                        readiness.mark_slice_ready(frame_idx)

                if try_decode_ffv1_ranges(
                    input_video, Path(out_dat).parent, shape, raw_bytes,
                    requested_decoders=requested_decoders, thread_budget=ffmpeg_decode_threads(),
                    mark_ready=mark_range_ready,
                ):
                    if streaming_producers_aborted():
                        raise RuntimeError('streaming gray8 decode aborted by pipeline shutdown')
                    if on_verified is not None:
                        on_verified()
                    readiness.mark_all_ready()
                    process_verified = True
                    return
            proc = _spawn_subprocess_with_retry(
                lambda: _spawn_decode_process(cmd),
                'ffmpeg streaming gray8 decode',
            )
            _register_streaming_subprocess(proc)
            assert proc.stdout is not None
            stderr_reader = _start_decode_stderr_reader(proc, stderr_tail, stderr_errors)
            decode_started = time.monotonic()
            read_seconds = 0.0
            with tqdm(total=num_frames, desc='Streaming decode input volume (gray8)') as pbar:
                for start in range(0, int(num_frames), int(chunk_frames)):
                    if streaming_producers_aborted():
                        raise RuntimeError('streaming gray8 decode aborted by pipeline shutdown')
                    nframes = min(int(chunk_frames), int(num_frames) - int(start))
                    need = int(nframes) * int(frame_bytes)
                    offset = int(start) * int(frame_bytes)
                    view = raw_bytes[offset:offset + need]
                    filled = 0
                    while filled < need:
                        read_started = time.monotonic()
                        nread = proc.stdout.readinto(view[filled:])
                        read_seconds += time.monotonic() - read_started
                        if nread is None or nread <= 0:
                            raise RuntimeError(f'Unexpected EOF while decoding frames starting at {start}/{num_frames}; the input '
                                               'has fewer frames than probed (YOLO_TTA_FRAME_COUNT_FULL_SCAN=1 counts every packet)')
                        filled += int(nread)
                    # The final slice also completes the volume readiness gate.
                    for frame_idx in range(start, min(start + nframes, num_frames - 1)):
                        readiness.mark_slice_ready(int(frame_idx))
                    pbar.update(int(nframes))
            # ffmpeg CPU is a child process, so the process CPU gauge never sees it.
            # cores = ffmpeg_cpu / wall shows whether decode was CPU-bound; read
            # time close to wall with few cores means the pipe or input was the limit.
            decode_wall = time.monotonic() - decode_started
            ffmpeg_cpu = _process_cpu_seconds(proc.pid)
            runtime_trace_event('startup_decode_frames_read', streaming=True, frames=int(num_frames),
                                wall_seconds=round(decode_wall, 3), read_seconds=round(read_seconds, 3),
                                ffmpeg_cpu_seconds=round(ffmpeg_cpu, 3),
                                ffmpeg_cores=(round(ffmpeg_cpu / decode_wall, 2)
                                              if ffmpeg_cpu >= 0 and decode_wall > 0 else -1.0),
                                pipe_bytes=int(getattr(proc, '_xta_pipe_bytes', 0)),
                                decode_threads=int(ffmpeg_decode_threads()))
            print(f'Streaming decode read {int(num_frames)} frames in {decode_wall:.1f}s '
                  f'(reader blocked {read_seconds:.1f}s; ffmpeg CPU '
                  f'{(ffmpeg_cpu / decode_wall) if ffmpeg_cpu >= 0 and decode_wall > 0 else float("nan"):.1f} cores; '
                  f'pipe {int(getattr(proc, "_xta_pipe_bytes", 0)) // 1024} KiB).', flush=True)
            if proc.stdout.read(1):
                raise RuntimeError(
                    f'Frame count mismatch: decoded more than the declared {num_frames} frames from {input_video}'
                )
            proc.wait()
            stderr_reader.join()
            if proc.returncode != 0:
                msg = stderr_tail.decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg decode failed: {msg}")
            if stderr_errors:
                raise RuntimeError('Could not read ffmpeg decode diagnostics') from stderr_errors[0]
            if streaming_producers_aborted():
                raise RuntimeError('streaming gray8 decode aborted by pipeline shutdown')
            if on_verified is not None:
                on_verified()
            readiness.mark_all_ready()
            process_verified = True
        except BaseException as exc:
            # Loud failure: waking every waiter with the root cause is what turns a silent
            # consumer hang into an immediate pipeline abort.
            readiness.mark_failed(exc)
            print(f'ERROR: streaming gray8 decode failed; failing all volume consumers: {exc}')
            # Stop the decoder before waiting for it to settle.
            try:
                if proc is not None and proc.poll() is None:
                    proc.kill()
            except Exception:
                pass
            raise
        finally:
            try:
                if proc is not None:
                    try:
                        if proc.stdout is not None:
                            proc.stdout.close()
                            proc.stdout = None
                        if proc.stderr is not None:
                            proc.stderr.close()
                        if proc.returncode is None:
                            proc.wait()
                        if stderr_reader is not None and stderr_reader.is_alive():
                            stderr_reader.join()
                    finally:
                        _unregister_streaming_subprocess(proc)
            finally:
                if view is not None:
                    view.release()
                raw_bytes.release()
                runtime_trace_event('startup_decode_done', streaming=True,
                                    failed=not process_verified, frames=int(num_frames))

    # daemon=True: if main dies without reaching abort_streaming_producers,
    # interpreter shutdown must not join a producer that may have hours of decode left.
    _start_streaming_producer(_decode_worker, name='streaming-gray8-decode')
    return arr

def compute_cube_resize_shape(
    t_dim: int,
    h_dim: int,
    w_dim: int,
    tolerance: float = 0.05,
) -> Tuple[int, int, int]:
    """Return the smallest processing shape within tolerance of the longest source axis.

    Axes already inside the tolerated band are preserved; only shorter axes are upsampled.
    """
    t_i = max(1, int(t_dim))
    h_i = max(1, int(h_dim))
    w_i = max(1, int(w_dim))
    longest = max(t_i, h_i, w_i)
    lower_bound = int(math.ceil(float(longest) * (1.0 - float(tolerance))))
    return (
        max(t_i, lower_bound),
        max(h_i, lower_bound),
        max(w_i, lower_bound),
    )

def should_resize_to_processing_cube(input_shape: Tuple[int, int, int], cube_shape: Tuple[int, int, int]) -> bool:
    return tuple(int(x) for x in input_shape) != tuple(int(x) for x in cube_shape)

def _center_aligned_source_position(out_idx: int, out_count: int, in_count: int) -> float:
    """Clamped center-aligned (OpenCV half-pixel) source coordinate of one output index."""
    if int(in_count) <= 1:
        return 0.0
    position = (float(out_idx) + 0.5) * float(in_count) / float(out_count) - 0.5
    return min(max(position, 0.0), float(int(in_count) - 1))

def _center_aligned_nearest_source_index(out_idx: int, out_count: int, in_count: int) -> int:
    """Input pixel whose cell contains the output pixel center (exact integer ties)."""
    return ((2 * int(out_idx) + 1) * int(in_count)) // (2 * int(out_count))

@lru_cache(maxsize=64)
def _center_aligned_nearest_source_indices(in_count: int, out_count: int) -> np.ndarray:
    """Read-only center-aligned nearest table shared by every categorical resample."""
    in_count_i = int(in_count)
    out_count_i = int(out_count)
    if in_count_i <= 0 or out_count_i <= 0:
        raise ValueError(
            "Center-aligned nearest resampling requires positive input and output axes; "
            f"got input={in_count_i}, output={out_count_i}"
        )
    coords = np.arange(out_count_i, dtype=np.int64)
    table = ((2 * coords + 1) * np.int64(in_count_i) // np.int64(2 * out_count_i)).astype(np.intp)
    table.setflags(write=False)
    return table

_REMAP_TABLE_CAPACITY = 4
_REMAP_TABLES: Dict[Tuple[int, int, int, int], np.ndarray] = {}
_REMAP_TABLE_LOCK = threading.Lock()

def _center_aligned_remap_table(in_h: int, in_w: int, out_h: int, out_w: int) -> np.ndarray:
    """``CV_16SC2`` integer map for :func:`cv2.remap` built from the center tables.

    Final fusion restores three reduced Cartesian plane shapes per output slice; a
    smaller cache would rebuild a full-plane map (about 38 MB at 3072^2) per plane.
    Slice-parallel restores call this from every worker at once, so each map is
    built once under a lock instead of once per thread that misses the cache."""
    key = (int(in_h), int(in_w), int(out_h), int(out_w))
    table = _REMAP_TABLES.get(key)
    if table is not None:
        return table
    with _REMAP_TABLE_LOCK:
        table = _REMAP_TABLES.get(key)
        if table is None:
            table = np.empty((key[2], key[3], 2), dtype=np.int16)
            table[:, :, 0] = _center_aligned_nearest_source_indices(key[1], key[3])[np.newaxis, :]
            table[:, :, 1] = _center_aligned_nearest_source_indices(key[0], key[2])[:, np.newaxis]
            table.setflags(write=False)
            while len(_REMAP_TABLES) >= _REMAP_TABLE_CAPACITY:
                del _REMAP_TABLES[next(iter(_REMAP_TABLES))]
            _REMAP_TABLES[key] = table
    return table

def resize_binary_plane_to_output_xy(plane: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Restore one binary plane to ``(out_h, out_w)`` as a fresh uint8 0/1 array.

    When neither axis grows the plane keeps the ``>0``-thresholded INTER_AREA footprint.
    Otherwise every axis takes one center-aligned nearest sample from
    :func:`_center_aligned_nearest_source_indices`, the same table the sparse, GPU,
    D1 and confidence restores use."""
    source = np.asarray(plane, dtype=np.uint8)
    in_h, in_w = (int(source.shape[0]), int(source.shape[1]))
    out_h_i, out_w_i = (int(out_h), int(out_w))
    if (in_h, in_w) != (out_h_i, out_w_i) and in_h >= out_h_i and in_w >= out_w_i:
        # Use one 0/255 normalization pass before the existing weighted area resize.
        _, foreground_u8 = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY)
        scaled = cv2.resize(foreground_u8, (out_w_i, out_h_i), interpolation=cv2.INTER_AREA)
        return (scaled > 0).astype(np.uint8, copy=False)
    plane_u8 = (source > 0).astype(np.uint8, copy=False)
    if (in_h, in_w) == (out_h_i, out_w_i):
        return np.ascontiguousarray(plane_u8)
    if max(in_h, in_w, out_h_i, out_w_i) < 32767:
        # Integer maps make INTER_NEAREST an exact, GIL-free gather of the table.
        return cv2.remap(
            np.ascontiguousarray(plane_u8),
            _center_aligned_remap_table(in_h, in_w, out_h_i, out_w_i),
            None,
            interpolation=cv2.INTER_NEAREST,
        )
    rows = _center_aligned_nearest_source_indices(in_h, out_h_i)
    columns = _center_aligned_nearest_source_indices(in_w, out_w_i)
    return np.ascontiguousarray(plane_u8.take(rows, axis=0).take(columns, axis=1))

def _resize_gray_slice_nearest_or_linear(
    frame: np.ndarray,
    out_w: int,
    out_h: int,
    interpolation: int,
) -> np.ndarray:
    frame_arr = np.asarray(frame, dtype=np.uint8)
    if int(frame_arr.shape[0]) == int(out_h) and int(frame_arr.shape[1]) == int(out_w):
        return np.ascontiguousarray(frame_arr)
    return cv2.resize(
        np.ascontiguousarray(frame_arr),
        (int(out_w), int(out_h)),
        interpolation=int(interpolation),
    )

GRAY8_T_RESIZE_SEMANTICS = 'center_aligned_float32_t_lerp_gray8'
GRAY8_T_CROP_CONTROL_BYTES = 2 * np.dtype(np.int64).itemsize + np.dtype(np.float32).itemsize


def _center_aligned_t_map(
    native_t: int, logical_t: int, *, index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the Cartesian renderer's center-aligned grid and float32 weights."""
    if native_t <= 0 or logical_t <= 0:
        raise ValueError('Center-aligned gray8 resize requires positive T axes')
    scale = native_t / logical_t
    if index is not None:
        if not 0 <= index < logical_t:
            raise IndexError(index)
        position = (index + .5) * scale - .5
        first = min(max(0, math.floor(position)), native_t - 1)
        second = min(first + 1, native_t - 1)
        weight = np.float32(min(max(0., position - first), 1.))
        if weight == 0:
            second = first
        elif weight == 1:
            first = second
        return np.array([first], np.int64), np.array([second], np.int64), np.array([weight], np.float32)
    positions = (np.arange(logical_t, dtype=np.float64) + .5) * scale - .5
    lo = np.clip(np.floor(positions).astype(np.int64), 0, native_t - 1)
    hi = np.minimum(lo + 1, native_t - 1)
    alpha = np.clip(positions - lo, 0., 1.).astype(np.float32)
    # Collapse unused taps so even strided scalar native reads touch only
    # source planes whose readiness was required.
    hi[alpha == 0] = lo[alpha == 0]
    lo[alpha == 1] = hi[alpha == 1]
    for table in (lo, hi, alpha):
        table.setflags(write=False)
    return lo, hi, alpha


def _wait_for_gray8_t_taps(volume, first: int, second: int) -> None:
    wait_for_volume_slice_ready(volume, first)
    if second != first:
        wait_for_volume_slice_ready(volume, second)


def _render_gray8_t_slice(volume, time_map, index, destination) -> None:
    """Write a full plane of a TYX uint8 volume directly."""
    from .native_cpu import kernels

    lo, hi, alpha = time_map
    first, second = int(lo[index]), int(hi[index])
    _wait_for_gray8_t_taps(volume, first, second)
    kernels.render_cartesian_t_lerp_gray8(volume, lo, hi, alpha, 0, index, destination)


def _render_gray8_t_crop(volume, logical_t, index, destination, *, bounds_yx) -> int:
    """Sample one gray8 frame, lending the native renderer only its one or two taps."""
    from .native_cpu import kernels

    lo, hi, alpha = _center_aligned_t_map(int(volume.shape[0]), logical_t, index=index)
    first, second = int(lo[0]), int(hi[0])
    _wait_for_gray8_t_taps(volume, first, second)
    y0, x0, y1, x1 = bounds_yx
    window = volume[first:second + 1, y0:y1, x0:x1]
    lo[0], hi[0] = 0, second - first
    kernels.render_cartesian_t_lerp_gray8(window, lo, hi, alpha, 0, 0, destination)
    return 1 + int(second != first)

def _validate_processing_cube_destination(destination: Optional[np.ndarray], source: np.ndarray,
                                          shape: Tuple[int, int, int]) -> None:
    if destination is None:
        return
    if (not isinstance(destination, np.ndarray) or destination.dtype != np.uint8
            or destination.shape != shape or not destination.flags.c_contiguous
            or not destination.flags.writeable):
        raise ValueError(f'Processing-cube destination must be writable C-contiguous uint8 with shape {shape}')
    if np.shares_memory(destination, source) and destination is not source:
        raise ValueError('Processing-cube destination must not overlap its source')


def resize_volume_t_axis_only_gray8_slab(
    volume_gray: np.ndarray,
    out_t: int,
    out_path: Path,
    *,
    workers: int = 1,
    prefer_memory: bool = True,
    reserve_bytes: int = 32 * GIB,
    destination: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Resize a TYX uint8 volume on the Cartesian renderer's float32 T grid."""
    in_t, in_h, in_w = (int(volume_gray.shape[0]), int(volume_gray.shape[1]), int(volume_gray.shape[2]))
    out_t_i = int(out_t)
    _validate_processing_cube_destination(destination, volume_gray, (out_t_i, in_h, in_w))
    if int(in_t) == out_t_i:
        if destination is not None:
            np.copyto(destination, volume_gray)
            return destination
        return volume_gray

    time_map = _center_aligned_t_map(in_t, out_t_i)
    out_mm = destination if destination is not None else allocate_workspace_array(
        shape=(out_t_i, in_h, in_w),
        dtype=np.uint8,
        path=out_path,
        desc='cubic processing volume (native float32 T-axis resize)',
        prefer_memory=bool(prefer_memory),
        reserve_bytes=int(reserve_bytes),
        initialize_zero=False,
    )

    worker_count = choose_slice_parallel_workers(int(workers), out_t_i)

    def _resize_plane(z: int) -> None:
        _render_gray8_t_slice(volume_gray, time_map, z, out_mm[z])

    parallel_for_indices_chunked(
        out_t_i, _resize_plane, max_workers=worker_count,
        desc='Resizing processing volume (native float32 T axis)',
    )

    return out_mm

def _processing_cube_xy_resizer(volume: np.ndarray, out_shape: Tuple[int, int, int]):
    out_t, out_h, out_w = out_shape

    def resize(z: int) -> np.ndarray:
        return _resize_gray_slice_nearest_or_linear(volume[z], out_w, out_h, cv2.INTER_LINEAR)

    if volume.shape[0] == out_t or volume.shape[0] >= 2 * out_t or volume.shape[1:] == (out_h, out_w):
        return resize

    # Consecutive outputs share T taps; keep at most two resized planes per worker.
    worker = threading.local()

    def resize_on_worker(z: int) -> np.ndarray:
        cached = getattr(worker, 'resize', None)
        if cached is None:
            cached = worker.resize = lru_cache(maxsize=2)(resize)
        return cached(z)

    return resize_on_worker


def resize_volume_to_processing_cube_gray8(
    volume_gray: np.ndarray,
    out_shape: Tuple[int, int, int],
    out_path: Path,
    *,
    workers: int = 1,
    prefer_memory: bool = True,
    reserve_bytes: int = 32 * GIB,
    destination: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Resample a gray8 (t,Y,X) volume to the approximately-cubic processing shape."""
    in_t, in_h, in_w = (int(volume_gray.shape[0]), int(volume_gray.shape[1]), int(volume_gray.shape[2]))
    out_t, out_h, out_w = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))
    _validate_processing_cube_destination(destination, volume_gray, (out_t, out_h, out_w))
    if (in_t, in_h, in_w) == (out_t, out_h, out_w):
        if destination is not None:
            np.copyto(destination, volume_gray)
            return destination
        return volume_gray

    if in_h == out_h and in_w == out_w:
        return resize_volume_t_axis_only_gray8_slab(
            volume_gray,
            out_t,
            out_path,
            workers=int(workers),
            prefer_memory=bool(prefer_memory),
            reserve_bytes=int(reserve_bytes),
            destination=destination,
        )

    out_mm = destination if destination is not None else allocate_workspace_array(
        shape=(out_t, out_h, out_w),
        dtype=np.uint8,
        path=out_path,
        desc='cubic processing volume',
        prefer_memory=bool(prefer_memory),
        reserve_bytes=int(reserve_bytes),
        initialize_zero=False,
    )

    worker_count = choose_slice_parallel_workers(int(workers), int(out_t))
    chunk_size = choose_parallel_chunk_size(out_t, worker_count, target_chunks_per_worker=2, min_chunk_size=1)

    resize_xy = _processing_cube_xy_resizer(volume_gray, (out_t, out_h, out_w))

    def _render_target_slice(out_z: int) -> None:
        src_z = _center_aligned_source_position(int(out_z), int(out_t), int(in_t))
        z0 = int(math.floor(src_z))
        z1 = min(in_t - 1, z0 + 1)
        alpha = float(src_z - float(z0))

        f0 = resize_xy(z0)
        if z1 == z0 or alpha <= 1e-7:
            out_mm[int(out_z), :, :] = f0
            return
        f1 = resize_xy(z1)
        blended = cv2.addWeighted(
            np.ascontiguousarray(f0),
            float(1.0 - alpha),
            np.ascontiguousarray(f1),
            float(alpha),
            0.0,
        )
        out_mm[int(out_z), :, :] = blended

    parallel_for_indices_chunked(
        int(out_t),
        _render_target_slice,
        max_workers=worker_count,
        desc='Resizing orthogonal volume to cubic shape',
        chunk_size=chunk_size,
    )
    return out_mm

def resize_categorical_volume_to_processing_cube_uint8(
    mask_u8: np.ndarray,
    out_shape: Tuple[int, int, int],
    out_path: Path,
    *,
    workers: int = 1,
    prefer_memory: bool = True,
    reserve_bytes: int = 32 * GIB,
    destination: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Resize a binary ``(t,Y,X)`` mask with center-aligned nearest sampling.

    This is the categorical counterpart to
    :func:`resize_volume_to_processing_cube_gray8`.  Every axis uses the
    center-aligned (``align_corners=False``) nearest table
    ``((2*i+1)*in)//(2*out)``, the grid of the intensity cube's half-pixel
    linear taps, so labels and image features stay registered.  It deliberately
    samples one source voxel on every axis and binarizes the selected value, so
    categorical ground truth never passes through an intensity interpolation
    kernel.  The function is module-level and uses only spawn-safe, CPU-owned
    state.

    Callers provide a canonical uint8 0/1 mask.  When the requested shape already
    matches, the input object is returned unchanged.  With ``destination``, the
    input is copied unmodified into ``destination`` and ``destination`` is
    returned.  Neither equal-shape case allocates or normalizes values.
    """
    mask_arr = np.asarray(mask_u8)
    if int(mask_arr.ndim) != 3:
        raise ValueError(
            "Categorical processing-cube resize requires a three-dimensional "
            f"(t,Y,X) mask; got shape {tuple(int(value) for value in mask_arr.shape)}"
        )

    in_t, in_h, in_w = (
        int(mask_arr.shape[0]),
        int(mask_arr.shape[1]),
        int(mask_arr.shape[2]),
    )
    try:
        out_t, out_h, out_w = (
            int(out_shape[0]),
            int(out_shape[1]),
            int(out_shape[2]),
        )
    except (IndexError, TypeError) as exc:
        raise ValueError(
            f"Categorical processing-cube output shape must contain three axes; got {out_shape!r}"
        ) from exc

    if any(value <= 0 for value in (in_t, in_h, in_w, out_t, out_h, out_w)):
        raise ValueError(
            "Categorical processing-cube resize requires positive axis lengths; "
            f"got input={(in_t, in_h, in_w)}, output={(out_t, out_h, out_w)}"
        )
    _validate_processing_cube_destination(destination, mask_arr, (out_t, out_h, out_w))
    if (in_t, in_h, in_w) == (out_t, out_h, out_w):
        if destination is not None:
            np.copyto(destination, mask_u8)
            return destination
        return mask_u8

    out_mm = destination if destination is not None else allocate_workspace_array(
        shape=(out_t, out_h, out_w),
        dtype=np.uint8,
        path=out_path,
        desc='Categorical processing-cube volume (center-aligned nearest)',
        prefer_memory=bool(prefer_memory),
        reserve_bytes=int(reserve_bytes),
        initialize_zero=False,
    )

    source_t = _center_aligned_nearest_source_indices(in_t, out_t)
    source_y = _center_aligned_nearest_source_indices(in_h, out_h)
    source_x = _center_aligned_nearest_source_indices(in_w, out_w)
    source_y_grid = source_y[:, np.newaxis]
    source_x_grid = source_x[np.newaxis, :]

    worker_count = choose_slice_parallel_workers(int(workers), int(out_t))
    chunk_size = choose_parallel_chunk_size(
        out_t,
        worker_count,
        target_chunks_per_worker=2,
        min_chunk_size=1,
    )

    def _render_target_slice(out_z: int) -> None:
        source_frame = mask_arr[int(source_t[int(out_z)])]
        if in_h == out_h and in_w == out_w:
            # T-only cube resizing retains the exact XY grid. Normalize into
            # the destination directly instead of gathering an identical plane.
            np.not_equal(source_frame, 0, out=out_mm[int(out_z)])
            return
        sampled = source_frame[source_y_grid, source_x_grid]
        out_mm[int(out_z), :, :] = sampled != 0

    parallel_for_indices_chunked(
        int(out_t),
        _render_target_slice,
        max_workers=worker_count,
        desc='Resizing categorical volume to processing cube',
        chunk_size=chunk_size,
    )
    return out_mm

def resize_volume_to_processing_cube_gray8_streaming(
    volume_gray: np.ndarray,
    out_shape: Tuple[int, int, int],
    out_path: Path,
    *,
    workers: int = 1,
    prefer_memory: bool = True,
    reserve_bytes: int = 32 * GIB,
    on_verified: Optional[Callable[[], None]] = None,
) -> np.ndarray:
    """Start cubic gray8 preprocessing in the background and return its output array immediately."""
    in_t, in_h, in_w = (int(volume_gray.shape[0]), int(volume_gray.shape[1]), int(volume_gray.shape[2]))
    out_t, out_h, out_w = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))
    if (in_t, in_h, in_w) == (out_t, out_h, out_w):
        input_ready = volume_readiness(volume_gray)
        if input_ready is not None:
            register_volume_readiness(volume_gray, input_ready)
        return volume_gray

    out_mm = allocate_workspace_array(
        shape=(out_t, out_h, out_w), dtype=np.uint8, path=out_path,
        desc='cubic processing volume [streaming producer]',
        prefer_memory=bool(prefer_memory), reserve_bytes=int(reserve_bytes), initialize_zero=False,
    )
    readiness = VolumeReadiness(int(out_t), desc='streaming cubic processing volume')
    register_volume_readiness(out_mm, readiness)
    worker_count = choose_slice_parallel_workers(int(workers), int(out_t))
    chunk_size = choose_parallel_chunk_size(out_t, worker_count, target_chunks_per_worker=2, min_chunk_size=1)

    t_only = (in_h, in_w) == (out_h, out_w)
    time_map = _center_aligned_t_map(in_t, out_t) if t_only else None
    resize_xy = None if t_only else _processing_cube_xy_resizer(volume_gray, (out_t, out_h, out_w))

    def _render_target_slice(out_z: int) -> None:
        if streaming_producers_aborted():
            raise RuntimeError('streaming cubic resize aborted by pipeline shutdown')
        if time_map is not None:
            _render_gray8_t_slice(volume_gray, time_map, out_z, out_mm[out_z])
            readiness.mark_slice_ready(out_z)
            return
        src_z = _center_aligned_source_position(int(out_z), int(out_t), int(in_t))
        z0 = int(math.floor(src_z))
        z1 = min(in_t - 1, z0 + 1)
        alpha = float(src_z - float(z0))
        wait_for_volume_slice_ready(volume_gray, int(z0))
        f0 = resize_xy(z0)
        if z1 == z0 or alpha <= 1e-7:
            out_mm[int(out_z), :, :] = f0
            readiness.mark_slice_ready(int(out_z))
            return
        wait_for_volume_slice_ready(volume_gray, int(z1))
        f1 = resize_xy(z1)
        out_mm[int(out_z), :, :] = cv2.addWeighted(np.ascontiguousarray(f0), float(1.0 - alpha), np.ascontiguousarray(f1), float(alpha), 0.0)
        readiness.mark_slice_ready(int(out_z))

    def _resize_worker() -> None:
        try:
            print(
                'Streaming cubic resize producer: '
                f'in=(t,Y,X)=({in_t},{in_h},{in_w}) -> out=(t,Y,X)=({out_t},{out_h},{out_w}), '
                f'workers={int(worker_count)}, chunk_size={int(chunk_size)}'
            )
            parallel_for_indices_chunked(
                int(out_t), _render_target_slice, max_workers=worker_count,
                desc='Streaming resize orthogonal volume to cubic shape', chunk_size=chunk_size,
            )
            if on_verified is not None:
                on_verified()
            readiness.mark_all_ready()
        except BaseException as exc:
            readiness.mark_failed(exc)
            raise

    # daemon=True: see the streaming decode producer.
    _start_streaming_producer(_resize_worker, name='streaming-cubic-resize')
    return out_mm

class LazyProcessingCube:
    """Publish processing-cube geometry while deferring host materialization.

    CUDA renderers can consume the decoded source and map the logical cube on device for
    either one or multiple GPUs. CPU and fallback consumers request one shared resize through
    filesystem markers; local array access materializes synchronously.
    """

    _is_lazy_processing_cube = True

    def __init__(
        self,
        source: np.ndarray,
        out_shape: Tuple[int, int, int],
        out_path: Path,
        *,
        workers: int,
        request_path: Path,
        ready_path: Path,
        failed_path: Path,
        streaming_backend: bool = False,
    ) -> None:
        self.source = source
        self.shape = tuple(int(v) for v in out_shape)
        self.dtype = np.dtype(np.uint8)
        self.ndim = 3
        self.nbytes = int(array_nbytes(self.shape, self.dtype))
        self.backing_path = Path(out_path)
        self.request_path = Path(request_path)
        self.ready_path = Path(ready_path)
        self.failed_path = Path(failed_path)
        self.workers = max(1, int(workers))
        self.streaming_backend = bool(streaming_backend)
        self._lock = threading.RLock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._started = False
        self._array: Optional[np.ndarray] = None
        self._error: Optional[BaseException] = None
        self._watcher: Optional[threading.Thread] = None
        self.backing_path.parent.mkdir(parents=True, exist_ok=True)
        for marker in (self.request_path, self.ready_path, self.failed_path):
            try:
                marker.unlink(missing_ok=True)
            except Exception as exc:
                raise RuntimeError(
                    f'cannot clear stale lazy-cube marker {marker}: {exc}'
                ) from exc
            if marker.exists():
                raise RuntimeError(f'stale lazy-cube marker survived cleanup: {marker}')

    @property
    def materialized(self) -> bool:
        with self._lock:
            return self._array is not None

    @property
    def filename(self) -> str:
        # Metadata-only: exposing the planned path must not trigger construction.
        return str(self.backing_path)

    def start_request_watcher(self) -> None:
        with self._lock:
            if self._watcher is not None:
                return

            def _watch() -> None:
                while not self._stop.is_set() and not self._ready.is_set():
                    if self.request_path.exists():
                        try:
                            self.materialize(reason='GPU-worker fallback request')
                        except Exception as exc:
                            try:
                                print(f'Warning: lazy processing cube request failed ({exc}).')
                            except Exception:
                                pass
                        return
                    self._stop.wait(0.10)

            self._watcher = threading.Thread(
                target=_watch,
                name='lazy-processing-cube-request',
                daemon=True,
            )
            self._watcher.start()

    def materialize(self, *, reason: str = 'local fallback consumer') -> np.ndarray:
        owner = False
        with self._lock:
            if self._error is not None:
                raise RuntimeError('lazy processing cube construction previously failed') from self._error
            if self._array is not None:
                return self._array
            if not self._started:
                self._started = True
                owner = True
        if owner:
            built: Optional[np.ndarray] = None
            try:
                print(
                    'Materializing deferred processing cube for '
                    f'{reason}; shape={self.shape}, bytes={self.nbytes / GIB:.2f} GiB.'
                )
                # Deferring the cube also defers its dependency on decode completion. The
                # fallback is cold and correctness-sensitive, so complete decode first and
                # use the selected resize backend once.
                wait_for_volume_ready(self.source)
                if bool(self.streaming_backend):
                    # The owner waits for the streaming resize before publishing.
                    built = resize_volume_to_processing_cube_gray8_streaming(
                        self.source,
                        self.shape,
                        self.backing_path,
                        workers=int(self.workers),
                        prefer_memory=False,
                    )
                    wait_for_volume_ready(built)
                else:
                    built = resize_volume_to_processing_cube_gray8(
                        self.source,
                        self.shape,
                        self.backing_path,
                        workers=int(self.workers),
                        prefer_memory=False,
                    )
                # The worker-visible sentinel is the transaction commit record. Publish it
                # before exposing the local array so local and subprocess consumers cannot
                # disagree about whether the shared cube is usable.
                self.ready_path.touch()
                with self._lock:
                    self._array = built
            except BaseException as exc:
                with self._lock:
                    self._error = exc
                try:
                    self.ready_path.unlink(missing_ok=True)
                except Exception:
                    pass
                if built is not None:
                    try:
                        close_memmap_array(built)
                    except Exception:
                        pass
                try:
                    fail_tmp = self.failed_path.with_name(
                        f'.{self.failed_path.name}.{os.getpid()}.{threading.get_ident()}.tmp'
                    )
                    fail_tmp.write_text(f'{type(exc).__name__}: {exc}\n')
                    os.replace(fail_tmp, self.failed_path)
                except Exception:
                    pass
            finally:
                self._ready.set()
            if self._error is None:
                # Logging is deliberately outside the construction/publication transaction:
                # a closed stdout must not turn an already-published cube into failed state.
                try:
                    print('Deferred processing cube complete; fallback sentinel published.')
                except Exception:
                    pass
        else:
            self._ready.wait()
        with self._lock:
            if self._error is not None:
                raise RuntimeError('lazy processing cube construction failed') from self._error
            if self._array is None:  # pragma: no cover - defensive state guard
                raise RuntimeError('lazy processing cube completed without an array')
            return self._array

    def _materialize_for_wait(self) -> None:
        self.materialize(reason='wait_for_volume_ready consumer')

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = np.asarray(self.materialize())
        if dtype is not None:
            arr = np.asarray(arr, dtype=dtype)
        if copy is True:
            return np.array(arr, copy=True)
        return arr

    def __getitem__(self, key):
        return self.materialize()[key]


    def close(self) -> None:
        self._stop.set()
        with self._lock:
            arr = self._array
            self._array = None
            # Completed rendering owners can retain the closed proxy in their
            # scheduler/configuration records. It must not keep the decoded
            # source mapped while Windows selected-run cleanup deletes it.
            if not self._started or self._ready.is_set():
                self.source = None
        if arr is not None:
            close_memmap_array(arr)

def restore_mask_volume_to_original_shape(
    mask_u8: np.ndarray,
    out_shape: Tuple[int, int, int],
    out_path: Path,
    *,
    workers: int = 1,
    prefer_memory: bool = True,
    reserve_bytes: int = 16 * GIB,
) -> np.ndarray:
    """Map a processing-space binary mask back to the input video's original (t,Y,X) shape."""
    in_t, in_h, in_w = (int(mask_u8.shape[0]), int(mask_u8.shape[1]), int(mask_u8.shape[2]))
    out_t, out_h, out_w = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))
    if (in_t, in_h, in_w) == (out_t, out_h, out_w):
        return mask_u8

    out_mm = allocate_workspace_array(
        shape=(out_t, out_h, out_w),
        dtype=np.uint8,
        path=out_path,
        desc='Restored final mask in original input geometry',
        prefer_memory=bool(prefer_memory),
        reserve_bytes=int(reserve_bytes),
        initialize_zero=False,
    )
    worker_count = choose_slice_parallel_workers(int(workers), int(out_t))
    chunk_size = choose_parallel_chunk_size(out_t, worker_count, target_chunks_per_worker=2, min_chunk_size=1)

    def _resize_mask_to_output_xy(frame: np.ndarray) -> np.ndarray:
        return resize_binary_plane_to_output_xy(frame, int(out_h), int(out_w))

    direct_plane = (in_h, in_w) == (out_h, out_w) and mask_u8.dtype in (np.uint8, np.bool_)

    def _restore_slice(out_z: int) -> None:
        if int(in_t) >= int(out_t):
            src_start = int(math.floor(float(out_z) * float(in_t) / float(out_t)))
            src_stop = int(math.ceil(float(out_z + 1) * float(in_t) / float(out_t)))
            src_start = int(np.clip(src_start, 0, in_t - 1))
            src_stop = int(np.clip(max(src_start + 1, src_stop), 1, in_t))
            if direct_plane:
                dst = out_mm[int(out_z)]
                if src_stop == src_start + 1:
                    np.not_equal(mask_u8[src_start], 0, out=dst)
                else:
                    # Nonzero of a byte OR equals OR of the normalized input masks.
                    np.bitwise_or.reduce(mask_u8[src_start:src_stop], axis=0, out=dst)
                    np.not_equal(dst, 0, out=dst)
                return
            restored = np.zeros((int(out_h), int(out_w)), dtype=np.uint8)
            for src_idx in range(src_start, src_stop):
                restored |= _resize_mask_to_output_xy(mask_u8[int(src_idx)])
            out_mm[int(out_z), :, :] = restored
            return

        src_idx = _center_aligned_nearest_source_index(int(out_z), int(out_t), int(in_t))
        if direct_plane:
            np.not_equal(mask_u8[src_idx], 0, out=out_mm[int(out_z)])
        else:
            out_mm[int(out_z), :, :] = _resize_mask_to_output_xy(mask_u8[src_idx])

    parallel_for_indices_chunked(
        int(out_t),
        _restore_slice,
        max_workers=worker_count,
        desc='Restoring final mask to original input geometry',
        chunk_size=chunk_size,
    )
    return out_mm

def resolve_azimuthal_azimuth_angles(
    requests: Sequence[AzimuthalViewRequest],
    *,
    diameters: Sequence[int],
) -> List[float]:
    """Resolve each Azimuthal request's paired spacing after its diameter is known."""
    # Local import keeps the package dependency graph acyclic.
    from .backprojection import azimuthal_full_coverage_angle_deg

    request_list = list(requests)
    if len(diameters) != len(request_list):
        raise ValueError(
            f'internal azimuthal diameter count mismatch: {len(diameters)} diameter(s) for '
            f'{len(request_list)} request(s)'
        )
    resolved: List[float] = []
    for request, diameter in zip(request_list, diameters):
        if request.azimuth_angle is None:
            resolved.append(azimuthal_full_coverage_angle_deg(int(diameter)))
        else:
            resolved.append(float(request.azimuth_angle))
    return resolved

def _open_memory_backed_encoded_chunk(name: str, *, require_fileno: bool = False) -> object:
    """Return a seekable binary object whose encoded payload is retained in memory.

 Linux memfd is preferred because it is anonymous, seekable, usable by copy_file_range,
 and can be inherited by ffmpeg without creating a shard path on disk. BytesIO is a
 portable in-process fallback for writers such as NRRD that do not need a child process."""
    safe_name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(name)).strip('._') or 'encoded_chunk'
    memfd_create = getattr(os, 'memfd_create', None)
    if callable(memfd_create):
        fd: Optional[int] = None
        try:
            flags = int(getattr(os, 'MFD_CLOEXEC', 0))
            fd = int(memfd_create(safe_name[:240], flags=flags))
            return os.fdopen(fd, mode='w+b', buffering=0)
        except Exception:
            if fd is not None:
                try:
                    os.close(int(fd))
                except OSError:
                    pass
            if bool(require_fileno):
                raise
    if bool(require_fileno):
        raise RuntimeError(
            'Memory-backed FFV1 chunking requires Linux os.memfd_create; '
            'no encoded shard will be written to disk as a fallback.'
        )
    return io.BytesIO()

def _memory_backed_encoded_chunk_path(chunk: object) -> Path:
    """Expose an inherited memfd to a child process without a persistent filesystem file."""
    try:
        fd = int(chunk.fileno())
    except Exception as exc:
        raise RuntimeError('Encoded child-process chunk does not expose a file descriptor') from exc
    return Path(f'/proc/self/fd/{fd}')

def _memory_backed_encoded_chunk_size(chunk: object) -> int:
    """Return encoded size without changing the caller-visible stream position."""
    position = int(chunk.tell())
    chunk.seek(0, os.SEEK_END)
    size = int(chunk.tell())
    chunk.seek(position, os.SEEK_SET)
    return int(size)

def ffv1_encoder_thread_limit() -> int:
    return max(1, _env_int('YOLO_TTA_FFV1_THREADS', 30))


def ffmpeg_rawvideo_writer(
    out_path: Path,
    width: int,
    height: int,
    fps: float,
    pix_fmt_in: str = "gray",
    codec: str = "ffv1",
    pix_fmt_out: Optional[str] = "gray",
    codec_args: Optional[Sequence[str]] = None,
    *,
    encoder_threads: Optional[int] = None,
) -> subprocess.Popen:
    """Return a Popen with stdin open for writing raw frames."""
    _require_bin("ffmpeg")
    out_path = Path(out_path)
    memfd_match = re.fullmatch(r'/proc/self/fd/(\d+)', str(out_path))
    inherited_fds: Tuple[int, ...] = ()
    if memfd_match is None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        inherited_fds = (int(memfd_match.group(1)),)
    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", pix_fmt_in,
        "-s", f"{width}x{height}",
        "-r", f"{fps}",
        "-i", "-",
        "-an",
    ]

    if str(codec) == 'ffv1':
        # Match the 30 FFV1 slices with 30 encoder threads by default; the environment
        # override remains authoritative.
        ffv1_threads = ffv1_encoder_thread_limit()
        if encoder_threads is not None:
            ffv1_threads = min(ffv1_threads, max(1, int(encoder_threads)))
        cmd.extend(["-c:v", "ffv1", "-level", "3", "-slices", "30", "-threads", str(int(ffv1_threads))])
    else:
        cmd.extend(["-c:v", str(codec)])

    if codec_args:
        cmd.extend([str(x) for x in codec_args])

    if pix_fmt_out:
        cmd.extend(["-pix_fmt", str(pix_fmt_out)])

    if inherited_fds:
        # proc/self/fd/<N> has no filename suffix, so select the intended container explicitly.
        cmd.extend(["-f", "matroska"])
    cmd.append(str(out_path))
    proc = _spawn_subprocess_with_retry(
        lambda: subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=inherited_fds,
        ),
        f'ffmpeg {codec} writer ({Path(out_path).name})',
    )
    assert proc.stdin is not None
    return proc

def ffmpeg_ffv1_gray_writer(
    out_path: Path,
    width: int,
    height: int,
    fps: float,
    *,
    encoder_threads: Optional[int] = None,
) -> subprocess.Popen:
    """FFV1 MKV writer for single-channel temporary, prediction, and binary videos."""
    return ffmpeg_rawvideo_writer(
        out_path=out_path,
        width=int(width),
        height=int(height),
        fps=float(fps),
        pix_fmt_in='gray',
        codec='ffv1',
        pix_fmt_out='gray',
        encoder_threads=encoder_threads,
    )

def ffmpeg_ffv1_rgb_writer(
    out_path: Path,
    width: int,
    height: int,
    fps: float,
) -> subprocess.Popen:
    """FFV1 MKV writer for color presentation overlays."""
    return ffmpeg_rawvideo_writer(
        out_path=out_path,
        width=int(width),
        height=int(height),
        fps=float(fps),
        pix_fmt_in='rgb24',
        codec='ffv1',
        pix_fmt_out='yuv444p',
    )

def close_ffmpeg_writer(proc: subprocess.Popen) -> None:
    """Close an ffmpeg writer Popen safely (Python 3.12+ compatible).

 IMPORTANT:
 Calling proc.stdin.close and then proc.communicate triggers
 'ValueError: flush of closed file' on Python 3.12, because communicate
 tries to flush stdin even if it is already closed. We therefore:
 1) close stdin (if open)
 2) set proc.stdin = None
 3) call communicate to drain stdout/stderr"""
    if proc.stdin is not None and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except Exception:
            pass

    # Prevent subprocess.communicate from flushing a closed stdin (Py3.12 behavior)
    proc.stdin = None  # type: ignore[attr-defined]

    _, err = proc.communicate()
    if proc.returncode not in (0, None):
        msg = err.decode("utf-8", errors="replace") if isinstance(err, (bytes, bytearray)) else str(err)
        raise RuntimeError(f"ffmpeg write failed: {msg}")

def _path_is_relative_to(path: Path, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except Exception:
        return False

def purge_temporary_mkv(
    video_path: Optional[Path],
    *,
    temp_dir: Path,
    reason: str = '',
) -> bool:
    """Delete one temporary MKV once its last pipeline consumer has finished.

 The guard is intentionally narrow: only ``*.mkv`` files below the active scratch/temp
 directory are eligible. Final output MKVs live in the output directory and are never
 removed through this helper."""
    if video_path is None:
        return False

    path = Path(video_path)
    if path.suffix.lower() != '.mkv':
        return False
    if not _path_is_relative_to(path, Path(temp_dir)):
        return False
    if not path.exists():
        return False

    try:
        path.unlink(missing_ok=True)
        if reason:
            print(f'Purged temporary MKV after last use ({reason}): {path.name}')
        return True
    except Exception as exc:
        print(f'Warning: failed to purge temporary MKV {path} ({exc})')
        return False

def purge_remaining_temporary_mkvs(temp_dir: Path) -> int:
    """Best-effort final sweep for temporary MKVs that survived targeted lifecycle deletion."""
    root = Path(temp_dir)
    if not root.exists():
        return 0

    purged = 0
    for path in list(root.rglob('*.mkv')):
        if purge_temporary_mkv(path, temp_dir=root, reason='final scratch sweep'):
            purged += 1
    return int(purged)
