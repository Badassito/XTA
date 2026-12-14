"""Bounded, lossless per-view gray8 cache with immutable packet files."""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import errno
import hashlib
import json
import operator
import os
from pathlib import Path
import re
import shutil
import struct
import threading
import time
from uuid import uuid4
import zlib

import numpy as np

SCHEMA = 'xta.gray_view_cache/2'
TILE = 256
DEPTH = 8
MAX_CHUNK_BYTES = DEPTH*TILE*TILE
MAX_PACKET_BYTES = 128*1024**2
MAX_METADATA_BYTES = 1024**2
DEFAULT_DISK_FLOOR_BYTES = 16*1024**3
_GRAY_ENCODER_RESOLUTION_LOCK = threading.Lock()


class GrayCacheError(RuntimeError):
    """Invalid, mismatched or corrupt cached data; never an ordinary cache miss."""


class GrayCacheUnavailable(RuntimeError):
    """Optional cache could not be admitted within its scratch filesystem or resource limits."""


def _metrics(**amounts):
    try:
        from .runtime import runtime_telemetry
        telemetry = runtime_telemetry()
        for name,value in amounts.items():
            telemetry.add('sam.gray_cache.'+name,value)
    except Exception:
        pass  # Diagnostics cannot change committed cache ownership.


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise GrayCacheError('Gray cache integer fields cannot be Boolean')
    try:
        return operator.index(value)
    except TypeError as error:
        raise GrayCacheError('Gray cache integer field is not integral') from error


def _spec(spec):
    try:
        encoded = json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        if len(encoded) > MAX_METADATA_BYTES:
            raise GrayCacheError('Gray cache metadata exceeds its bound')
        record = json.loads(encoded)
        shape = tuple(_integer(x) for x in record['canvas_shape'])
        centers = tuple(_integer(x) for x in record['native_centers'])
        if (len(shape) != 3 or min(shape) <= 0 or not centers or len(set(centers)) != len(centers)
                or min(centers) < 0 or max(centers) >= shape[0]
                or not isinstance(record['source_identity'], str) or not record['source_identity']
                or not isinstance(record['physical_view_record'], dict)
                or not isinstance(record['capture_contract'], dict)):
            raise GrayCacheError('Gray cache spec has invalid shape, coverage or identity')
    except (KeyError, TypeError, ValueError, RecursionError) as error:
        raise GrayCacheError('Gray cache spec is not a bounded JSON identity') from error
    return record, encoded, shape, centers


def gray_cache_path(store_root, spec):
    _record, encoded, _shape, _centers = _spec(spec)
    return Path(store_root)/('gray-'+hashlib.sha256(encoded).hexdigest()[:32])


def _log_gray_encoder(codec, info):
    try:
        from .runtime import runtime_telemetry
        runtime_telemetry().gauge('sam.gray_cache.encoder.'+codec, info)
    except Exception:
        pass  # Diagnostics cannot change the selected codec.


def _checked_gray_encoder(codec, provider, version, compress, fallbacks, requested):
    raw = b'\0'*8192+bytes(range(256))*32+b'\xff'*4096
    try:
        encoded = bytes(compress(memoryview(raw)))
        _decode(encoded, codec, len(raw), hashlib.sha256(raw).hexdigest())
    except (ImportError, AttributeError, NotImplementedError):
        raise
    except Exception as error:
        raise GrayCacheError('Gray '+provider+' encoder failed its bounded known-answer check') from error
    info = dict(requested=requested, backend=provider, codec=codec, version=version,
                level=None if codec == 'raw' else 1, fallback_reasons=list(fallbacks))
    _log_gray_encoder(requested, info)
    return codec, compress, info


@lru_cache(maxsize=4)
def _resolve_gray_encoder(codec):
    if codec not in ('auto','raw','zlib','zstd'):
        raise GrayCacheError('Unknown requested gray codec')
    if codec == 'raw':
        return _checked_gray_encoder('raw','raw',None,lambda raw:raw,(),codec)
    fallbacks = []
    if codec in ('auto','zstd'):
        try:
            import imagecodecs
            encode = imagecodecs.zstd_encode
            return _checked_gray_encoder('zstd','imagecodecs.zstd',getattr(imagecodecs,'__version__',None),
                lambda raw:bytes(encode(raw,level=1)),fallbacks,codec)
        except (ImportError, AttributeError, NotImplementedError) as error:
            if codec == 'zstd':
                raise GrayCacheError('Requested Zstd gray encoder is unavailable') from error
            fallbacks.append('imagecodecs.zstd unavailable: '+type(error).__name__)
    if codec == 'auto':
        try:
            import deflate
            from .nrrd_compression import _known_nrrd_libdeflate_version
            version = _known_nrrd_libdeflate_version(deflate)
            match = re.fullmatch(r'(\d+)\.(\d+)(?:\.\d+)?(?:\+[A-Za-z0-9_.+-]+)?',version or '')
            if match is None or (int(match.group(1)),int(match.group(2))) < (0,9):
                fallbacks.append('libdeflate binding lacks a proven deflate>=0.9.0 version')
            else:
                encode = deflate.zlib_compress
                return _checked_gray_encoder('zlib','libdeflate',version,
                    lambda raw:bytes(encode(raw,1)),fallbacks,codec)
        except (ImportError, AttributeError, NotImplementedError) as error:
            fallbacks.append('libdeflate unavailable: '+type(error).__name__)
        try:
            import isal
            from isal import isal_zlib
            def encode_isal(raw):
                compressor = isal_zlib.compressobj(1,isal_zlib.DEFLATED,15)
                return bytes(compressor.compress(raw)+compressor.flush())
            return _checked_gray_encoder('zlib','isal',getattr(isal,'__version__',None),
                encode_isal,fallbacks,codec)
        except (ImportError, AttributeError, NotImplementedError) as error:
            fallbacks.append('ISA-L unavailable: '+type(error).__name__)
    return _checked_gray_encoder('zlib','stdlib.zlib',zlib.ZLIB_RUNTIME_VERSION,
        lambda raw:zlib.compress(raw,1),fallbacks,codec)


def gray_encoder_info(codec='auto'):
    """Resolve and prove a process-local encoder; return JSON-safe provenance."""
    if codec not in ('auto','raw','zlib','zstd'):
        raise GrayCacheError('Unknown requested gray codec')
    with _GRAY_ENCODER_RESOLUTION_LOCK:
        _actual, _compress, info = _resolve_gray_encoder(codec)
    return dict(info,fallback_reasons=list(info['fallback_reasons']))


def _encode(raw, codec):
    if codec not in ('auto','raw','zlib','zstd'):
        raise GrayCacheError('Unknown requested gray codec')
    with _GRAY_ENCODER_RESOLUTION_LOCK:
        actual, compress, _info = _resolve_gray_encoder(codec)
    return _encode_chunk(raw, actual, compress)


def _encode_chunk(raw, actual, compress):
    if actual == 'raw':
        return 'raw', raw
    encoded = compress(raw)
    return (actual, encoded) if len(encoded) < len(raw) else ('raw', raw)


def _decode(payload, codec, raw_size, sha):
    if not 0 < raw_size <= MAX_CHUNK_BYTES or not 0 < len(payload) <= raw_size:
        raise GrayCacheError('Gray chunk exceeds its encoded/decoded byte bound')
    try:
        if codec == 'raw':
            raw = payload
        elif codec == 'zlib':
            decoder = zlib.decompressobj()
            raw = decoder.decompress(payload, raw_size+1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise GrayCacheError('Gray deflate chunk is incomplete or has trailing data')
        elif codec == 'zstd':
            import imagecodecs
            raw = bytes(imagecodecs.zstd_decode(payload, out=raw_size))
        else:
            raise GrayCacheError('Unknown persisted gray codec')
    except (ImportError, AttributeError, ValueError, RuntimeError, zlib.error) as error:
        raise GrayCacheError('Gray chunk decoder failed') from error
    if len(raw) != raw_size or hashlib.sha256(raw).hexdigest() != sha:
        raise GrayCacheError('Gray chunk content differs from its committed hash')
    return raw


_HEADER = 'header'
_SEAL = 'sealed.index'
_METADATA = 'metadata.json'
_FRAME_CLAIMS = 'frames'
_PACKET_NAME = re.compile(r'packet-[0-9]+-[1-8]-[0-9a-f]{32}\.bin')
_PACKET_MAGIC = b'XTAGRY02'
_PACKET_PREFIX = struct.Struct('<8s32sH')
_CHUNK_INDEX = struct.Struct('<BI32s')
_CODECS = ('raw', 'zlib', 'zstd')
_FILE_SPACE_ERRORS = {errno.ENOSPC, getattr(errno, 'EDQUOT', -1)}
_PUBLISH_UNAVAILABLE = {errno.EPERM, errno.EACCES, errno.EXDEV, errno.ENOSYS,
                        getattr(errno, 'ENOTSUP', -1), getattr(errno, 'EOPNOTSUPP', -1)}


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _hash_text(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _state(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _read_exact(stream, size):
    payload = stream.read(size)
    if len(payload) != size:
        raise GrayCacheError('Truncated gray cache packet')
    return payload


def _read_json(path):
    try:
        with path.open('rb') as stream:
            info = os.fstat(stream.fileno())
            if not 0 < info.st_size <= MAX_METADATA_BYTES:
                raise GrayCacheError('Gray cache metadata exceeds its byte bound')
            payload = _read_exact(stream, info.st_size)
            if stream.read(1) or _state(os.fstat(stream.fileno())) != _state(info):
                raise GrayCacheError('Gray cache metadata changed while being read')
        return json.loads(payload), _state(info)
    except (ValueError, TypeError, RecursionError) as error:
        raise GrayCacheError('Invalid gray cache metadata') from error


def _publish_metadata(path, record):
    data = _json_bytes(record)
    if len(data) > MAX_METADATA_BYTES:
        raise GrayCacheUnavailable('Gray cache metadata exceeds its publication bound')
    staged = path.with_name(f'.{uuid4().hex}.partial')
    staged.mkdir()
    try:
        with (staged/_METADATA).open('xb') as stream:
            stream.write(data)
        # Renaming a nonempty directory publishes its complete record. A
        # concurrent writer cannot replace a nonempty header or seal.
        try:
            os.rename(staged, path)
        except OSError as error:
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY) and (path/_METADATA).is_file():
                return False
            if error.errno in _PUBLISH_UNAVAILABLE:
                raise GrayCacheUnavailable('Gray cache cannot publish an immutable file on this filesystem') from error
            raise
        return True
    finally:
        if staged.exists():
            (staged/_METADATA).unlink(missing_ok=True)
            staged.rmdir()


def _header(path):
    try:
        record, state = _read_json(path/_HEADER/_METADATA)
    except FileNotFoundError as error:
        raise GrayCacheUnavailable('Gray cache initialization has not committed a header') from error
    except OSError as error:
        raise GrayCacheError('Cannot read the gray cache header') from error
    if not isinstance(record, dict) or record.get('schema') != SCHEMA or 'spec' not in record:
        raise GrayCacheError('Unknown or incomplete gray cache header')
    spec, encoded, shape, centers = _spec(record['spec'])
    if hashlib.sha256(encoded).hexdigest() != record.get('spec_digest'):
        raise GrayCacheError('Gray cache header identity differs from its digest')
    return dict(schema=SCHEMA, spec=spec, spec_digest=record['spec_digest'], sealed=False,
                content_digest=None, chunk_shape=[DEPTH, TILE, TILE], codecs=[]), shape, centers, state


def _tile_boxes(shape):
    return ((y, x, min(TILE, shape[1]-y), min(TILE, shape[2]-x))
            for y in range(0, shape[1], TILE) for x in range(0, shape[2], TILE))


def _tile_count(shape):
    return ((shape[1]+TILE-1)//TILE)*((shape[2]+TILE-1)//TILE)


def _packet_index(stream, spec_digest, shape, file_size):
    prefix = _read_exact(stream, _PACKET_PREFIX.size)
    magic, identity, frame_length = _PACKET_PREFIX.unpack(prefix)
    index_size = _tile_count(shape)*_CHUNK_INDEX.size
    if (magic != _PACKET_MAGIC or identity.hex() != spec_digest or not 0 < frame_length <= 512
            or _PACKET_PREFIX.size+frame_length+index_size > MAX_METADATA_BYTES):
        raise GrayCacheError('Gray packet index differs from its identity or byte bound')
    frame_bytes = _read_exact(stream, frame_length)
    index = _read_exact(stream, index_size)
    try:
        ids = tuple(_integer(frame) for frame in json.loads(frame_bytes))
    except (ValueError, TypeError, RecursionError) as error:
        raise GrayCacheError('Invalid gray packet frames') from error
    if (not 1 <= len(ids) <= DEPTH or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= shape[0]
            or len(ids)*shape[1]*shape[2] > MAX_PACKET_BYTES):
        raise GrayCacheError('Gray packet frame coverage exceeds its bounds')
    offset = stream.tell()
    chunks = {}
    digest = hashlib.sha256(prefix)
    digest.update(frame_bytes)
    digest.update(index)
    content = hashlib.sha256(frame_bytes)
    for (code, length, checksum), (y, x, h, w) in zip(_CHUNK_INDEX.iter_unpack(index), _tile_boxes(shape), strict=True):
        raw_size = len(ids)*h*w
        if code >= len(_CODECS) or not 0 < length <= raw_size or code == 0 and length != raw_size:
            raise GrayCacheError('Gray chunk metadata exceeds its codec or byte bound')
        chunks[y, x] = offset, length, code, checksum, h, w
        content.update(checksum)
        offset += length
    if offset != file_size:
        raise GrayCacheError('Gray packet file size differs from its index')
    return ids, digest.hexdigest(), content.hexdigest(), chunks


def _file_state(path):
    try:
        return _state(path.stat())
    except OSError as error:
        raise GrayCacheError('Gray cache file disappeared while being read') from error


def _content_digest(packets, spec_digest):
    digest = hashlib.sha256(spec_digest.encode())
    for packet in sorted(packets, key=lambda row: min(row[1])):
        digest.update(bytes.fromhex(packet[4]))
    return digest.hexdigest()


def _sealed_index(record, spec_digest, centers):
    if (not isinstance(record, dict) or record.get('schema') != SCHEMA
            or record.get('spec_digest') != spec_digest or not isinstance(record.get('packets'), list)):
        raise GrayCacheError('Gray seal index differs from its source identity')
    packets = record['packets']
    frames, names, codecs = {}, set(), set()
    declared = set(centers)
    for packet in packets:
        if not isinstance(packet, list) or len(packet) != 6:
            raise GrayCacheError('Invalid gray seal packet entry')
        name, ids, index_digest, file_size, pixel_digest, used_codecs = packet
        if (not isinstance(name, str) or not _PACKET_NAME.fullmatch(name) or name in names
                or not isinstance(ids, list) or not 1 <= len(ids) <= DEPTH or not _hash_text(index_digest)
                or not _hash_text(pixel_digest)
                or not _PACKET_PREFIX.size < _integer(file_size) <= MAX_PACKET_BYTES+MAX_METADATA_BYTES
                or not isinstance(used_codecs, list) or not used_codecs or len(used_codecs) > len(_CODECS)
                or any(not isinstance(codec, str) or codec not in _CODECS for codec in used_codecs)):
            raise GrayCacheError('Invalid gray seal packet metadata')
        names.add(name)
        codecs.update(used_codecs)
        for plane, frame in enumerate(ids):
            frame = _integer(frame)
            if frame not in declared or frame in frames:
                raise GrayCacheError('Gray seal contains undeclared or overlapping frames')
            frames[frame] = packet, plane
    if len(frames) != len(centers):
        raise GrayCacheError('Gray seal lacks complete declared frame coverage')
    if (_content_digest(packets, spec_digest) != record.get('content_digest')
            or hashlib.sha256(_json_bytes(packets)).hexdigest() != record.get('packet_index_digest')):
        raise GrayCacheError('Sealed gray cache index differs from its content proof')
    return frames, sorted(codecs)


class GrayCacheWriter:
    def __init__(self, path, spec, codec='auto', *, min_free_bytes=DEFAULT_DISK_FLOOR_BYTES):
        self.path = Path(path)
        self.spec, encoded, self.shape, centers = _spec(spec)
        self.centers = frozenset(centers)
        self.spec_digest = hashlib.sha256(encoded).hexdigest()
        self.codec, self.min_free_bytes = codec, _integer(min_free_bytes)
        if self.min_free_bytes < 0 or codec not in _CODECS+('auto',):
            raise GrayCacheError('Invalid gray cache writer limits')
        self.disabled_reason = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists() and shutil.disk_usage(self.path.parent).free < self.min_free_bytes+MAX_METADATA_BYTES:
                raise GrayCacheUnavailable('Gray cache initialization declined at disk-space floor')
            self.path.mkdir(exist_ok=True)
            (self.path/_FRAME_CLAIMS).mkdir(exist_ok=True)
            if not (self.path/_HEADER/_METADATA).is_file():
                _publish_metadata(self.path/_HEADER, dict(schema=SCHEMA, spec=self.spec, spec_digest=self.spec_digest))
            metadata, _, _, self._header_state = _header(self.path)
            if metadata['spec_digest'] != self.spec_digest:
                raise GrayCacheError('Existing gray cache has a different identity')
        except OSError as error:
            if error.errno not in _FILE_SPACE_ERRORS:
                raise GrayCacheError('Cannot initialize gray cache directory') from error
            raise GrayCacheUnavailable('Gray cache initialization ran out of disk space') from error
        except GrayCacheUnavailable:
            _metrics(initialization_disk_declines=1)
            raise

    def write_frames(self, frame_ids, gray_u8_NHW):
        ids = tuple(_integer(frame) for frame in frame_ids)
        values = gray_u8_NHW
        if (not isinstance(values, np.ndarray) or values.dtype != np.uint8 or values.ndim != 3
                or not 1 <= len(ids) <= DEPTH or values.shape != (len(ids), *self.shape[1:])
                or len(set(ids)) != len(ids) or not self.centers.issuperset(ids)
                or values.nbytes > MAX_PACKET_BYTES):
            raise GrayCacheError('Gray packet has invalid dtype, shape, coverage or size')
        if (self.path/_SEAL).exists():
            raise GrayCacheError('Cannot mutate a sealed gray cache')
        if self.disabled_reason is not None:
            return False
        frame_bytes = _json_bytes(ids)
        capacity = _PACKET_PREFIX.size+len(frame_bytes)+_tile_count(self.shape)*_CHUNK_INDEX.size
        if len(frame_bytes) > 512 or capacity > MAX_METADATA_BYTES:
            self.disabled_reason = 'packet_index_bound'
            return False
        if shutil.disk_usage(self.path).free < self.min_free_bytes+values.nbytes+MAX_METADATA_BYTES:
            self.disabled_reason = 'disk_space_floor'
            _metrics(disk_declines=1)
            return False
        with _GRAY_ENCODER_RESOLUTION_LOCK:
            actual, compress, _ = _resolve_gray_encoder(self.codec)
        prefix = _PACKET_PREFIX.pack(_PACKET_MAGIC, bytes.fromhex(self.spec_digest), len(frame_bytes))
        token = uuid4().hex
        staged = self.path/f'.{token}.partial'
        target = self.path/f'packet-{min(ids)}-{len(ids)}-{token}.bin'
        claims = []
        published = False
        counters = {codec+suffix: 0 for codec in _CODECS for suffix in ('_chunks','_raw_bytes','_encoded_bytes')}
        index = bytearray()
        wall_start, cpu_start = time.perf_counter(), time.thread_time()
        write_seconds = 0.
        try:
            with staged.open('xb') as stream:
                stream.seek(capacity)
                for y, x, h, w in _tile_boxes(self.shape):
                    crop = values[:, y:y+h, x:x+w].copy(order='C')
                    raw = memoryview(crop).cast('B')
                    codec, encoded = _encode_chunk(raw, actual, compress)
                    index += _CHUNK_INDEX.pack(_CODECS.index(codec), len(encoded), hashlib.sha256(raw).digest())
                    started = time.perf_counter()
                    stream.write(encoded)
                    write_seconds += time.perf_counter()-started
                    counters[codec+'_chunks'] += 1
                    counters[codec+'_raw_bytes'] += len(raw)
                    counters[codec+'_encoded_bytes'] += len(encoded)
                started = time.perf_counter()
                stream.seek(0)
                stream.write(prefix)
                stream.write(frame_bytes)
                stream.write(index)
            write_seconds += time.perf_counter()-started
            commit_started = time.perf_counter()
            if self.disabled_reason is not None:
                return False
            if shutil.disk_usage(self.path).free < self.min_free_bytes+MAX_METADATA_BYTES:
                self.disabled_reason = 'disk_space_floor'
                _metrics(disk_declines=1)
                return False
            # Exclusive per-frame names reject duplicates before publication.
            # Disjoint packets never wait on each other's claims. Unpublished
            # claims and private partial files cannot contribute to a seal.
            for frame in sorted(ids):
                claim = self.path/_FRAME_CLAIMS/str(frame)
                try:
                    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError as error:
                    raise GrayCacheError('Gray packet overlaps a claimed frame') from error
                claims.append(claim)
                os.close(fd)
            if (self.path/_SEAL).exists():
                raise GrayCacheError('Cannot mutate a sealed gray cache')
            os.replace(staged, target)
            published = True
            write_seconds += time.perf_counter()-commit_started
        except OSError as error:
            if error.errno not in _FILE_SPACE_ERRORS:
                raise GrayCacheError('Gray packet publication failed') from error
            self.disabled_reason = 'disk_full'
            _metrics(disk_declines=1)
            return False
        finally:
            staged.unlink(missing_ok=True)
            if not published:
                for claim in claims:
                    claim.unlink(missing_ok=True)
        encoded_bytes = sum(counters[codec+'_encoded_bytes'] for codec in _CODECS)
        _metrics(raw_bytes=values.nbytes, encoded_bytes=encoded_bytes, committed_packets=1,
                 committed_frames=len(ids), chunks=_tile_count(self.shape),
                 encode_host_seconds=max(0., time.perf_counter()-wall_start-write_seconds),
                 encode_thread_cpu_seconds=time.thread_time()-cpu_start,
                 write_host_seconds=write_seconds, **counters)
        return True

    def _check_header_identity(self):
        # The header is immutable. A single stat keeps incomplete attempts
        # cheap even when the view specification is large.
        if _file_state(self.path/_HEADER/_METADATA) != self._header_state:
            raise GrayCacheError('Gray cache header identity changed during capture')

    def _validate_published_seal(self):
        # Only the winner knows which packet index it published. A racing
        # writer must authenticate the actual index before reporting success.
        record, _ = _read_json(self.path/_SEAL/_METADATA)
        _sealed_index(record, self.spec_digest, self.centers)
        self._check_header_identity()
        return True

    def seal(self):
        try:
            self._check_header_identity()
            seal_path = self.path/_SEAL
            if seal_path.exists():
                return self._validate_published_seal()
            candidates = sorted(item for item in self.path.iterdir() if _PACKET_NAME.fullmatch(item.name))
            # Most task tails are incomplete. Use committed filenames for the
            # cheap count test and inspect metadata only at full coverage.
            if sum(int(path.name.split('-')[2]) for path in candidates) != len(self.centers):
                return False
            rows, seen = [], set()
            for path in candidates:
                with path.open('rb') as stream:
                    info = os.fstat(stream.fileno())
                    ids, index_digest, pixel_digest, chunks = _packet_index(stream, self.spec_digest,
                                                                            self.shape, info.st_size)
                    if (_state(info) != _state(os.fstat(stream.fileno()))
                            or seen.intersection(ids) or not self.centers.issuperset(ids)):
                        raise GrayCacheError('Gray packet changed or has invalid/overlapping coverage')
                seen.update(ids)
                codecs = sorted({_CODECS[row[2]] for row in chunks.values()})
                rows.append([path.name, ids, index_digest, info.st_size, pixel_digest, codecs])
            if seen != self.centers:
                return False
            record = dict(schema=SCHEMA, spec_digest=self.spec_digest,
                packets=rows, content_digest=_content_digest(rows, self.spec_digest),
                packet_index_digest=hashlib.sha256(_json_bytes(rows)).hexdigest())
            self._check_header_identity()
            if not _publish_metadata(seal_path, record):
                return self._validate_published_seal()
            return True
        except GrayCacheUnavailable as error:
            self.disabled_reason = str(error)
            return False
        except OSError as error:
            if error.errno not in _FILE_SPACE_ERRORS:
                raise GrayCacheError('Cannot seal gray cache') from error
            self.disabled_reason = 'disk_full'
            _metrics(seal_disk_declines=1)
            return False

    def close(self):
        pass  # Writers own no open handles after packet publication.

    def __enter__(self): return self
    def __exit__(self, *_args): self.close()


class GrayCacheReader:
    def __init__(self, path, expected_spec=None, max_cache_bytes=0, max_crop_bytes=64*1024**2):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if not self.path.is_dir():
            raise GrayCacheError('Gray cache path is not its packet directory')
        self._lock = threading.RLock()
        self.max_cache_bytes, self.max_crop_bytes = _integer(max_cache_bytes), _integer(max_crop_bytes)
        if self.max_cache_bytes < 0 or self.max_crop_bytes <= 0:
            raise GrayCacheError('Invalid gray cache reader limits')
        self._cache, self._cached_bytes = OrderedDict(), 0
        self._frames, self._seal_state = None, None
        self._packet_states = {}
        self._last_packet = None
        self._metadata, self.shape, self.centers, _ = _header(self.path)
        if expected_spec is not None and _spec(expected_spec)[0] != self._metadata['spec']:
            raise GrayCacheError('Gray cache identity does not match the requested view')
        self._check()

    def _check(self):
        path = self.path/_SEAL/_METADATA
        if self._seal_state is not None:
            if _file_state(path) != self._seal_state:
                raise GrayCacheError('Gray cache seal changed while being read')
            return
        try:
            record, state = _read_json(path)
        except FileNotFoundError:
            return
        except OSError as error:
            raise GrayCacheError('Cannot read gray cache seal') from error
        self._frames, codecs = _sealed_index(record, self._metadata['spec_digest'], self.centers)
        self._metadata.update(sealed=True, content_digest=record['content_digest'], codecs=codecs)
        self._seal_state = state

    @property
    def metadata(self):
        with self._lock:
            self._check()
            return json.loads(json.dumps(self._metadata))

    @property
    def sealed(self):
        with self._lock:
            self._check()
            return self._metadata['sealed']

    def _bbox(self, bbox):
        box = tuple(_integer(x) for x in bbox)
        if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
            raise GrayCacheError('Gray crop needs increasing y/x bounds')
        if (box[2]-box[0])*(box[3]-box[1]) > self.max_crop_bytes:
            raise GrayCacheError('Gray crop exceeds its output scratch bound')
        return box

    def crop_workspace_bytes(self, bbox):
        y0, x0, y1, x1 = self._bbox(bbox)
        tiles = ((y1-y0+2*TILE-2)//TILE)*((x1-x0+2*TILE-2)//TILE)
        return ((y1-y0)*(x1-x0)+3*MAX_CHUNK_BYTES+tiles*512+16*MAX_METADATA_BYTES
                +192*len(self.centers)+512*_tile_count(self.shape)+self.max_cache_bytes)

    def _read_tiles(self, path, packet, plane, box, output, state):
        y0, x0, y1, x1 = box
        name, ids, expected_digest, _, expected_pixels, _ = packet
        stream = None
        decoded_bytes = decode_chunks = cache_hits = 0
        decode_seconds = 0.
        try:
            for y in range(y0//TILE*TILE, y1, TILE):
                for x in range(x0//TILE*TILE, x1, TILE):
                    key = name, y, x
                    values = self._cache.pop(key, None)
                    if values is None:
                        if stream is None:
                            stream = path.open('rb')
                            if _state(os.fstat(stream.fileno())) != state:
                                raise GrayCacheError('Gray packet was replaced while being opened')
                            if self._last_packet is not None and self._last_packet[0] == name:
                                chunks = self._last_packet[1]
                            else:
                                self._last_packet = None
                                actual_ids, digest, pixels, chunks = _packet_index(
                                    stream, self._metadata['spec_digest'], self.shape, state[2])
                                if actual_ids != tuple(ids) or digest != expected_digest or pixels != expected_pixels:
                                    raise GrayCacheError('Gray packet index differs from its seal')
                                self._last_packet = name, chunks
                        offset, length, code, checksum, h, w = chunks[y, x]
                        stream.seek(offset)
                        payload = _read_exact(stream, length)
                        started = time.perf_counter()
                        raw = _decode(payload, _CODECS[code], len(ids)*h*w, checksum.hex())
                        decode_seconds += time.perf_counter()-started
                        decoded_bytes += len(raw)
                        decode_chunks += 1
                        values = np.frombuffer(raw, np.uint8).reshape(len(ids), h, w)
                        if values.nbytes <= self.max_cache_bytes:
                            while self._cached_bytes+values.nbytes > self.max_cache_bytes:
                                _, removed = self._cache.popitem(last=False)
                                self._cached_bytes -= removed.nbytes
                            self._cache[key] = values
                            self._cached_bytes += values.nbytes
                    else:
                        cache_hits += 1
                        self._cache[key] = values
                    top, left = max(y, y0), max(x, x0)
                    bottom, right = min(y+values.shape[1], y1), min(x+values.shape[2], x1)
                    output[top-y0:bottom-y0, left-x0:right-x0] = values[plane, top-y:bottom-y, left-x:right-x]
                    values = raw = payload = None
        except OSError as error:
            raise GrayCacheError('Cannot read gray cache packet') from error
        finally:
            if stream is not None:
                stream.close()
        return dict(decoded_bytes=decoded_bytes, decode_chunks=decode_chunks,
                    decode_host_seconds=decode_seconds, cache_hits=cache_hits)

    def read_crop(self, native_frame, bbox):
        started = time.perf_counter()
        frame = _integer(native_frame)
        y0, x0, y1, x1 = box = self._bbox(bbox)
        with self._lock:
            self._check()
            if (self._frames is None or frame not in self._frames
                    or y0 < 0 or x0 < 0 or y1 > self.shape[1] or x1 > self.shape[2]):
                return None
            packet, plane = self._frames[frame]
            name, _, _, size, _, _ = packet
            path = self.path/name
            state = _file_state(path)
            if state[2] != size or self._packet_states.setdefault(name, state) != state:
                raise GrayCacheError('Sealed gray packet changed while being read')
            output = np.empty((y1-y0, x1-x0), np.uint8)
            counters = self._read_tiles(path, packet, plane, box, output, state)
            if _file_state(path) != state or _file_state(self.path/_SEAL/_METADATA) != self._seal_state:
                raise GrayCacheError('Sealed gray packet or index changed while being read')
        _metrics(read_host_seconds=time.perf_counter()-started, **counters)
        return output

    def clear_cache(self):
        with self._lock:
            self._cache.clear()
            self._cached_bytes = 0
            self._last_packet = None

    def close(self):
        with self._lock:
            self.clear_cache()
            self._frames = None
            self._packet_states.clear()

    def __enter__(self): return self
    def __exit__(self, *_args): self.close()
