
"""Bounded structural scan for a single-track FFV1 Matroska range prototype."""
from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tempfile import TemporaryDirectory


EBML = 0x1A45DFA3
SEGMENT = 0x18538067
INFO = 0x1549A966
TRACKS = 0x1654AE6B
CLUSTER = 0x1F43B675
SIMPLE_BLOCK = 0xA3
TIMESTAMP = 0xE7
CRC = 0xBF
VOID = 0xEC


class UnsupportedMatroska(ValueError):
    """The exact range-decoding profile cannot be established."""


@dataclass(frozen=True)
class Element:
    number: int
    offset: int
    payload: int
    end: int


@dataclass(frozen=True)
class Packet:
    offset: int
    payload: int
    end: int
    cluster_offset: int
    cluster_end: int
    cluster_timestamp: int
    timestamp: int
    reset: bool


@dataclass(frozen=True)
class Index:
    path: str
    stat_key: tuple
    header_ranges: tuple
    width: int
    height: int
    default_duration_ns: int | None
    timestamp_scale_ns: int
    packets: tuple[Packet, ...]
    group_starts: tuple[int, ...]
    bytes_requested: int
    io_calls: int

    @property
    def groups(self):
        return tuple(zip(self.group_starts, (*self.group_starts[1:], len(self.packets))))


def file_key(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class RangeReader:
    def __init__(self, file):
        self.file = file
        self.bytes = 0
        self.calls = 0

    def read(self, first, size):
        self.file.seek(first)
        payload = self.file.read(size)
        self.bytes += len(payload)
        self.calls += 1
        if len(payload) != size:
            raise UnsupportedMatroska('Matroska source ended within an indexed range')
        return payload


def vint(data, offset=0, *, element_id=False):
    if offset >= len(data) or data[offset] == 0:
        raise UnsupportedMatroska('Invalid EBML variable-width integer')
    marker = 1 << 7
    length = 1
    while not data[offset] & marker:
        marker >>= 1
        length += 1
    if offset + length > len(data) or (element_id and length > 4):
        raise UnsupportedMatroska('Unsupported or truncated EBML integer width')
    value = int.from_bytes(data[offset:offset+length], 'big')
    return (value if element_id else value & ((1 << (7 * length)) - 1)), length


def read_element(reader, cursor, end, *, segment=False):
    data = reader.read(cursor, min(12, end-cursor))
    number, id_length = vint(data, element_id=True)
    size, width = vint(data, id_length)
    payload = cursor + id_length + width
    if size == (1 << (7 * width)) - 1:
        if segment and number == SEGMENT:
            return Element(number, cursor, payload, end)
        raise UnsupportedMatroska('Unsupported unknown-sized Matroska element')
    stop = payload + size
    if stop > end:
        raise UnsupportedMatroska('Matroska element outside its parent')
    return Element(number, cursor, payload, stop)


def elements(reader, first, end):
    while first < end:
        elt = read_element(reader, first, end)
        first = elt.end
        yield elt


def only_fields(reader, element):
    fields = {}
    for item in elements(reader, element.payload, element.end):
        if item.number in (VOID, CRC):
            continue
        if item.number in fields:
            raise UnsupportedMatroska(f'Repeated element {item.number:#x} in restricted profile')
        fields[item.number] = item
    return fields


def uint(reader, field):
    if not 1 <= field.end - field.payload <= 8:
        raise UnsupportedMatroska('Unsupported unsigned integer width')
    return int.from_bytes(reader.read(field.payload, field.end-field.payload), 'big')


def string(reader, field):
    if not 1 <= field.end - field.payload <= 128:
        raise UnsupportedMatroska('Unsupported string width')
    return reader.read(field.payload, field.end-field.payload)


def track_profile(reader, tracks):
    entries = only_fields(reader, tracks)
    if set(entries) != {0xAE}:
        raise UnsupportedMatroska('Range decode requires one FFV1 video track')
    track = only_fields(reader, entries[0xAE])
    try:
        if (uint(reader, track[0x83]) != 1 or string(reader, track[0x86]) != b'V_FFV1'
                or not 1 <= track[0x63A2].end - track[0x63A2].payload <= 65536):
            raise UnsupportedMatroska('Expected FFV1 track with a configuration record')
        if any(field in track for field in (0x6D80,0xE2,0x23314F,0x56AA,0x56BB,0x537F)):
            raise UnsupportedMatroska('Encoded or offset video tracks use the normal decoder')
        video = only_fields(reader, track[0xE0])
        number = uint(reader, track[0xD7])
        width, height = uint(reader, video[0xB0]), uint(reader, video[0xBA])
        if min(number, width, height) < 1:
            raise UnsupportedMatroska('Invalid video dimensions or track number')
        default = uint(reader, track[0x23E383]) if 0x23E383 in track else None
    except KeyError as exc:
        raise UnsupportedMatroska('Missing required FFV1 track metadata') from exc
    return number, width, height, default


def cluster_packets(reader, cluster, track_number):
    timestamp = None
    for element in elements(reader, cluster.payload, cluster.end):
        if element.number == TIMESTAMP:
            if timestamp is not None:
                raise UnsupportedMatroska('Cluster contains duplicate timestamps')
            timestamp = uint(reader, element)
        elif element.number == SIMPLE_BLOCK:
            if timestamp is None:
                raise UnsupportedMatroska('Cluster timestamp does not precede the selected block')
            data = reader.read(element.payload, min(13, element.end-element.payload))
            track, width = vint(data)
            if track != track_number or len(data) < width+5 or data[width+2] & ~0x80:
                raise UnsupportedMatroska('Unsupported track, lacing or SimpleBlock flag')
            offset = int.from_bytes(data[width:width+2], 'big', signed=True)
            payload = element.payload + width + 3
            # FFV1 frame header begins with a range-coded keyframe flag: range
            # 0xff00, initial state 128, and the first two bytes as low.
            low = int.from_bytes(data[width+3:width+5], 'big')
            reset = low >= 0x7f80
            if low >= 0xff00 or reset != bool(data[width+2] & 0x80):
                raise UnsupportedMatroska('Container and FFV1 reset markers disagree')
            yield Packet(element.offset, payload, element.end, cluster.offset, cluster.end, timestamp, timestamp+offset, reset)
        elif element.number not in (VOID, CRC, 0xA7, 0xAB):
            raise UnsupportedMatroska(f'Unsupported Cluster child {element.number:#x}')
    if timestamp is None:
        raise UnsupportedMatroska('Cluster has no timestamp')


def index_file(path):
    path = Path(path).resolve(strict=True)
    with path.open('rb', buffering=0) as file:
        before = file_key(os.fstat(file.fileno()))
        path_before = file_key(path.stat())
        if before[:4] != path_before[:4]:
            raise UnsupportedMatroska('Opened source differs from the indexed path')
        reader = RangeReader(file)
        header = read_element(reader,0,before[2])
        if header.number != EBML:
            raise UnsupportedMatroska('Missing EBML header')
        types = only_fields(reader, header)
        if 0x4282 not in types or string(reader,types[0x4282]) != b'matroska':
            raise UnsupportedMatroska('Expected Matroska document type')
        segment = read_element(reader,header.end,before[2],segment=True)
        if segment.number != SEGMENT or segment.end != before[2]:
            raise UnsupportedMatroska('Expected one whole-file Matroska Segment')
        header_ranges = [(header.offset,header.end)]
        timestamp_scale = None
        track = None
        packets = []
        for item in elements(reader,segment.payload,segment.end):
            if item.number == CLUSTER:
                if track is None or timestamp_scale is None:
                    raise UnsupportedMatroska('Info and Tracks must precede the Clusters')
                packets.extend(cluster_packets(reader, item, track[0]))
            elif item.number == INFO and timestamp_scale is None:
                fields = only_fields(reader,item)
                if any(key in fields for key in (0x3CB923,0x3EB923,0x4444,0x6924)):
                    raise UnsupportedMatroska('No linked Matroska Segments')
                timestamp_scale = uint(reader,fields[0x2AD7B1]) if 0x2AD7B1 in fields else 1_000_000
                header_ranges.append((item.offset,item.end))
            elif item.number == TRACKS and track is None:
                track = track_profile(reader,item)
                header_ranges.append((item.offset,item.end))
            elif item.number not in (VOID,CRC,0x114D9B74,0x1C53BB6B,0x1254C367):
                raise UnsupportedMatroska(f'Unsupported Segment child {item.number:#x}')
        if not packets or not packets[0].reset:
            raise UnsupportedMatroska('First selected packet is not an FFV1 reset')
        if any(a.timestamp >= b.timestamp for a,b in zip(packets,packets[1:])) or packets[0].timestamp < 0:
            raise UnsupportedMatroska('Frame timestamps must be increasing')
        if before != file_key(os.fstat(file.fileno())) or path_before != file_key(path.stat()):
            raise UnsupportedMatroska('Input changed during range indexing')
        return Index(str(path), path_before, tuple(header_ranges), *track[1:], timestamp_scale,
                     tuple(packets), tuple(i for i,p in enumerate(packets) if p.reset), reader.bytes, reader.calls)


_START_SEGMENT = b'\x18\x53\x80\x67\x01\xff\xff\xff\xff\xff\xff\xff'
_UNSUPPORTED_FILENAME_CHARACTERS = frozenset('|,?#%\r\n')


def _check_local_path(path):
    if not path.is_file() or _UNSUPPORTED_FILENAME_CHARACTERS.intersection(path.as_posix()):
        raise UnsupportedMatroska('FFmpeg range input requires a regular, unambiguous local path')


def _open_current(index):
    path = Path(index.path)
    file = path.open('rb', buffering=0)
    try:
        if file_key(os.fstat(file.fileno()))[:4] != index.stat_key[:4] or file_key(path.stat()) != index.stat_key:
            raise UnsupportedMatroska('FFV1 source changed after range indexing')
        return file
    except BaseException:
        file.close()
        raise


def _write_fragment_header(index, path):
    if sum(end - offset for offset, end in index.header_ranges) > 1024 * 1024:
        raise UnsupportedMatroska('FFV1 range header is too large')
    with _open_current(index) as source, path.open('xb') as output:
        for offset, (begin, end) in enumerate(index.header_ranges):
            source.seek(begin)
            header = source.read(end - begin)
            if len(header) != end - begin:
                raise UnsupportedMatroska('FFV1 source changed during range header preparation')
            output.write(header)
            if offset == 0:
                output.write(_START_SEGMENT)


def _plan_decode_windows(index, maximum_decoders):
    aligned = [
        start for start in index.group_starts
        if start == 0 or index.packets[start - 1].cluster_offset != index.packets[start].cluster_offset
    ]
    count = min(len(aligned), int(maximum_decoders))
    if count < 2:
        raise UnsupportedMatroska('At least two independent FFV1 reset Clusters are required')
    cuts = [aligned[position * len(aligned) // count] for position in range(count)]
    for prior, packet in zip(index.packets, index.packets[1:]):
        if packet.cluster_offset not in (prior.cluster_offset, prior.cluster_end):
            raise UnsupportedMatroska('Compressed ranges contain gaps between Matroska Clusters')
    return tuple(zip(cuts, (*cuts[1:], len(index.packets))))


def _validate_complete_windows(index, windows):
    if (not windows or windows[0][0] != 0 or windows[-1][1] != len(index.packets)
            or any(first < 0 or stop <= first or stop > len(index.packets) for first, stop in windows)
            or any(before[1] != after[0] for before, after in zip(windows, windows[1:]))):
        raise UnsupportedMatroska('FFV1 range windows do not exactly cover the complete volume')
    for first, _ in windows:
        if (not index.packets[first].reset or
                (first and index.packets[first - 1].cluster_offset == index.packets[first].cluster_offset)):
            raise UnsupportedMatroska('FFV1 range window does not start on an aligned decoder reset')

def _require_local_range_protocols():
    result = subprocess.run(['ffmpeg', '-v', 'error', '-protocols'], check=True, capture_output=True,
                            text=True, timeout=10)
    lines = result.stdout.split('Output:', 1)[0].split()
    if not set(('file', 'subfile', 'concat')).issubset(lines):
        raise UnsupportedMatroska('The FFmpeg build lacks local file, subfile, or concat protocols')


def _range_command(index, first, stop, header, decoder_threads):
    begin = index.packets[first].cluster_offset
    end = index.packets[stop - 1].cluster_end
    source = Path(index.path).as_posix()
    prefix = header.as_posix()
    url = f'concat:file:{prefix}|subfile,,start,{begin},end,{end},,:file:{source}'
    return [
        'ffmpeg', '-v', 'error', '-xerror', '-err_detect', 'explode',
        '-threads', str(decoder_threads), '-protocol_whitelist', 'file,subfile,concat',
        '-f', 'matroska', '-i', url, '-map', '0:v:0', '-f', 'rawvideo', '-pix_fmt', 'gray',
        '-vsync', '0', '-',
    ]


def try_decode_ffv1_ranges(input_path, workspace, shape, destination, *, requested_decoders, thread_budget,
                           mark_ready):
    """Decode into disjoint gray8 spans. A false result has not written any bytes."""
    from . import media

    if (not isinstance(destination, memoryview) or destination.readonly or destination.ndim != 1
            or not destination.c_contiguous or destination.format != 'B' or destination.itemsize != 1
            or destination.nbytes != shape[0] * shape[1] * shape[2]):
        raise ValueError('FFV1 destination must be a complete writable contiguous gray8 byte view')
    if min(int(requested_decoders), int(thread_budget)) < 2:
        return False
    try:
        path = Path(input_path).resolve(strict=True)
        _check_local_path(path)
        index = index_file(path)
        indexed_shape = (len(index.packets), index.height, index.width)
        if tuple(shape) != indexed_shape:
            raise UnsupportedMatroska(f'Probe geometry {shape} differs from exact FFV1 index {indexed_shape}')
        # Parallel contexts and their private buffers consume resources in
        # addition to decoder threads. Limit the opt-in to the measured range.
        windows = _plan_decode_windows(index, min(4, int(requested_decoders), int(thread_budget)))
        _validate_complete_windows(index, windows)
        _require_local_range_protocols()
    except (OSError, UnsupportedMatroska, subprocess.SubprocessError) as exc:
        print(f'FFV1 byte ranges unavailable; using the normal decoder ({exc}).', flush=True)
        return False

    try:
        private_header = TemporaryDirectory(prefix='tta_ffv1_ranges_', dir=workspace)
    except OSError as exc:
        print(f'FFV1 byte ranges unavailable; using the normal decoder ({exc}).', flush=True)
        return False
    with private_header as directory:
        header = Path(directory).resolve() / 'header.mkv'
        try:
            _write_fragment_header(index, header)
            _check_local_path(header)
        except (OSError, UnsupportedMatroska) as exc:
            print(f'FFV1 byte ranges unavailable; using the normal decoder ({exc}).', flush=True)
            return False
        threads = max(1, int(thread_budget) // len(windows))
        frame_bytes = shape[1] * shape[2]
        stopped = threading.Event()
        first_errors = []
        active_processes = set()
        failure_lock = threading.Lock()
        print(f'FFV1 byte range decode: {len(windows)} readers, {threads} threads each, '
              f'{len(index.group_starts)} verified reset groups.', flush=True)

        ready_lock = threading.Lock()
        arrived = [first for first, _ in windows]
        verified = [False for _ in windows]
        ready_window = 0
        ready_stop = 0

        def publish_progress(window_id, stop, *, finished=False):
            nonlocal ready_window, ready_stop
            with ready_lock:
                arrived[window_id] = stop
                verified[window_id] = finished
                while ready_window < len(windows):
                    _, window_stop = windows[ready_window]
                    # Keep a decoder at the frontier until exact EOF, exit
                    # status and source identity have verified its whole span.
                    available = arrived[ready_window]
                    if not verified[ready_window]:
                        available = min(available, window_stop - 1)
                    if available > ready_stop:
                        mark_ready(ready_stop, available)
                        ready_stop = available
                    if not verified[ready_window]:
                        break
                    ready_window += 1

        def decode(window_id, window):
            first, stop = window
            try:
                try:
                    source = _open_current(index)
                except (OSError, UnsupportedMatroska) as exc:
                    raise RuntimeError('Input Matroska source changed or became unreadable after range admission') from exc
                with source:
                    command = _range_command(index, first, stop, header, threads)
                    proc = media._spawn_subprocess_with_retry(
                        lambda: media._spawn_decode_process(command), 'ffmpeg FFV1 byte-range decode')
                    media._register_streaming_subprocess(proc)
                    try:
                        with failure_lock:
                            active_processes.add(proc)
                            if stopped.is_set() and proc.poll() is None:
                                proc.kill()
                        with media._synchronous_decode_stdout(proc) as stdout:
                            with destination[first * frame_bytes:stop * frame_bytes] as target:
                                written = 0
                                while written < len(target):
                                    if stopped.is_set() or media.streaming_producers_aborted():
                                        raise RuntimeError('FFV1 byte range decode aborted')
                                    limit = min(written + 4 * 1024 * 1024, len(target))
                                    with target[written:limit] as pending:
                                        got = stdout.readinto(pending)
                                    if got is None or got <= 0:
                                        raise EOFError(f'FFV1 range [{first}, {stop}) ended before its exact frame count')
                                    complete_frames = (written + got) // frame_bytes
                                    if complete_frames > written // frame_bytes:
                                        publish_progress(window_id, first + complete_frames)
                                    written += got
                                if stdout.read(1):
                                    raise RuntimeError(f'FFV1 range [{first}, {stop}) produced excess raw data')
                    finally:
                        with failure_lock:
                            active_processes.discard(proc)
                        media._unregister_streaming_subprocess(proc)
                    if file_key(path.stat()) != index.stat_key:
                        raise RuntimeError('Input Matroska source changed during FFV1 range decode')
                    publish_progress(window_id, stop, finished=True)
            except BaseException as exc:
                with failure_lock:
                    peers = ()
                    if not first_errors:
                        first_errors.append(exc)
                        stopped.set()
                        peers = tuple(active_processes)
                for peer in peers:
                    try:
                        if peer.poll() is None:
                            peer.kill()
                    except OSError:
                        pass
                raise

        # Once workers get any destination span, never retry that shared array
        # with another producer. The caller fails every readiness waiter on error.
        with ThreadPoolExecutor(max_workers=len(windows), thread_name_prefix='tta-ffv1-range') as pool:
            futures = [pool.submit(decode, index, window) for index, window in enumerate(windows)]
            for future in as_completed(futures):
                try:
                    future.result()
                except BaseException:
                    if first_errors:
                        raise first_errors[0]
                    raise
        if file_key(path.stat()) != index.stat_key:
            raise RuntimeError('Input Matroska source changed before FFV1 range verification')
        media.runtime_trace_event('startup_decode_frames_read', streaming=True, frames=len(index.packets),
                                  ffmpeg_range_decoders=len(windows), ffmpeg_decode_threads=threads,
                                  ffv1_reset_groups=len(index.group_starts), index_bytes=index.bytes_requested)
        return True
