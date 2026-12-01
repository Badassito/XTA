from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
import sys
import threading
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from XTA.gray_cache import (GrayCacheError, GrayCacheUnavailable, GrayCacheReader,
    GrayCacheWriter, MAX_METADATA_BYTES, gray_cache_path)
from XTA import gray_cache


@pytest.fixture(autouse=True)
def _clear_gray_encoder_resolution():
    gray_cache._resolve_gray_encoder.cache_clear()
    yield
    gray_cache._resolve_gray_encoder.cache_clear()


def spec(shape=(10,257,259)):
    return dict(source_identity='fixture:bytes:mtime',physical_view_record={'name':'spherical_fixture'},
        source_resize_semantics='center_aligned',native_centers=list(range(shape[0])),
        processing_shape=[12,32,32],canvas_shape=list(shape),
        output_to_processing_affine=[[1,0,0],[0,1,0]],
        capture_contract={'kind':'normalized_cuda_center_gray8_clamp_round_v1','channel':0})


def values(record):
    shape=record['canvas_shape']
    return (np.arange(np.prod(shape),dtype=np.uint32).reshape(shape)*17%256).astype(np.uint8)


def create(path,record,codec='zlib'):
    data=values(record)
    with GrayCacheWriter(path,record,codec,min_free_bytes=0) as writer:
        for start in range(0,len(data),8):
            assert writer.write_frames(range(start,min(start+8,len(data))),data[start:start+8])
        assert writer.seal()
    return data


def test_live_view_missing_until_complete_and_exact_crops(tmp_path):
    record=spec();path=gray_cache_path(tmp_path,record);data=values(record)
    with GrayCacheWriter(path,record,'zlib',min_free_bytes=0) as writer:
        assert writer.write_frames([8,9],data[8:])
        with GrayCacheReader(path,record) as reader:
            assert not writer.seal()
            assert reader.read_crop(8,(0,0,5,5)) is None
            assert writer.write_frames(range(8),data[:8])
            assert writer.seal()
            assert reader.sealed
            for frame in (0,7,8,9):
                actual=reader.read_crop(frame,(250,249,257,259))
                np.testing.assert_array_equal(actual,data[frame,250:257,249:259])
            assert reader.read_crop(10,(0,0,2,2)) is None
            assert reader.read_crop(0,(-1,0,2,2)) is None
            assert len(reader.metadata['content_digest'])==64
            assert 'zlib' in reader.metadata['codecs']
            assert set(reader.metadata['codecs']) <= {'raw','zlib'}
        with pytest.raises(GrayCacheError,match='sealed'):
            writer.write_frames([0],data[:1])
    assert {item.name for item in path.iterdir()} >= {'header','sealed.index','frames'}
    assert len(list(path.glob('packet-*.bin'))) == 2


def test_duplicate_packet_rolls_back_without_partial_frames(tmp_path):
    record=spec((3,5,6));data=values(record);path=gray_cache_path(tmp_path,record)
    with GrayCacheWriter(path,record,'raw',min_free_bytes=0) as writer:
        assert writer.write_frames([0],data[:1])
        with pytest.raises(GrayCacheError,match='overlaps'):
            writer.write_frames([1,0],data[[1,0]])
        assert not writer.seal()
        assert writer.write_frames([1,2],data[1:])
        assert writer.seal()
    with GrayCacheReader(path,record) as reader:
        np.testing.assert_array_equal(reader.read_crop(2,(0,0,5,6)),data[2])


def test_concurrent_constructor_and_packet_connections(tmp_path):
    record=spec((2,8,9));data=values(record);path=gray_cache_path(tmp_path,record)
    barrier=threading.Barrier(2)
    def publish(index):
        barrier.wait()
        with GrayCacheWriter(path,record,'zlib',min_free_bytes=0) as writer:
            assert writer.write_frames([index],data[index:index+1])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(publish,index) for index in range(2)]
        for future in futures:future.result(timeout=10)
    with GrayCacheWriter(path,record,'zlib',min_free_bytes=0) as writer:
        assert writer.seal()
    with GrayCacheReader(path,record) as reader:
        np.testing.assert_array_equal(reader.read_crop(1,(0,0,8,9)),data[1])


def test_concurrent_packet_collision_commits_exactly_once(tmp_path):
    record=spec((1,8,9));path=gray_cache_path(tmp_path,record);data=values(record)
    with GrayCacheWriter(path,record,'raw',min_free_bytes=0):pass
    barrier=threading.Barrier(2)
    def publish():
        with GrayCacheWriter(path,record,'raw',min_free_bytes=0) as writer:
            barrier.wait(timeout=5)
            try:
                return writer.write_frames([0],data)
            except GrayCacheError as error:
                assert 'overlaps' in str(error)
                return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(publish) for _ in range(2)]
        assert sorted(future.result(timeout=10) for future in futures)==[False,True]
    with GrayCacheWriter(path,record,'raw',min_free_bytes=0) as writer:
        assert writer.seal()
    assert len(list(path.glob('packet-*.bin'))) == 1
    assert len(list((path/'frames').iterdir())) == 1
    with GrayCacheReader(path,record) as reader:
        np.testing.assert_array_equal(reader.read_crop(0,(0,0,8,9)),data[0])


def test_reader_output_and_metadata_cannot_mutate_cache(tmp_path):
    record=spec((1,3,4));path=gray_cache_path(tmp_path,record);data=create(path,record)
    with GrayCacheReader(path,record) as reader:
        output=reader.read_crop(0,(0,0,3,4));output[:]=0
        meta=reader.metadata;meta['spec']['source_identity']='wrong'
        np.testing.assert_array_equal(reader.read_crop(0,(0,0,3,4)),data[0])


def test_identity_output_budget_and_lru_are_charged(tmp_path):
    record=spec((2,257,259));path=gray_cache_path(tmp_path,record);data=create(path,record)
    changed=dict(record,source_identity='other')
    with pytest.raises(GrayCacheError,match='identity'):
        GrayCacheReader(path,changed)
    with GrayCacheReader(path,record,max_crop_bytes=8) as reader:
        with pytest.raises(GrayCacheError,match='scratch'):
            reader.read_crop(0,(0,0,3,3))
    with GrayCacheReader(path,record,max_cache_bytes=131072) as reader:
        np.testing.assert_array_equal(reader.read_crop(0,(0,0,257,259)),data[0])
        assert reader._cached_bytes<=131072
        charged=reader.crop_workspace_bytes((0,0,2,2))
    with GrayCacheReader(path,record,max_cache_bytes=0) as reader:
        assert charged-reader.crop_workspace_bytes((0,0,2,2))==131072


def test_auto_codec_fallback_and_disk_decline(tmp_path,monkeypatch):
    record=spec((1,64,64));data=np.zeros((1,64,64),np.uint8);path=gray_cache_path(tmp_path,record)
    monkeypatch.setitem(sys.modules,'imagecodecs',None)
    with GrayCacheWriter(path,record,min_free_bytes=0) as writer:
        assert writer.write_frames([0],data)
        assert writer.seal()
    with GrayCacheReader(path,record) as reader:
        assert reader.metadata['codecs']==['zlib']
        np.testing.assert_array_equal(reader.read_crop(0,(0,0,64,64)),data[0])
    monkeypatch.setattr('XTA.gray_cache.shutil.disk_usage',lambda _path:SimpleNamespace(free=0))
    other=tmp_path/'missing'
    with pytest.raises(GrayCacheUnavailable,match='floor'):
        GrayCacheWriter(other,record)
    assert not other.exists()
    with GrayCacheWriter(path,record,min_free_bytes=0) as writer:
        assert writer.seal()


@pytest.mark.parametrize('compressible',[False,True])
def test_encode_metrics_expose_actual_codec_and_thread_cpu(tmp_path,monkeypatch,compressible):
    record=spec((1,64,64));path=gray_cache_path(tmp_path,record);metrics=[]
    data=(np.zeros((1,64,64),np.uint8) if compressible else
          np.random.default_rng(123).integers(0,256,(1,64,64),dtype=np.uint8))
    monkeypatch.setitem(sys.modules,'imagecodecs',None)
    monkeypatch.setattr(gray_cache,'_metrics',lambda **kwargs:metrics.append(kwargs))
    cpu_times=iter((10.,10.25))
    monkeypatch.setattr(gray_cache.time,'thread_time',lambda:next(cpu_times))
    with GrayCacheWriter(path,record,min_free_bytes=0) as writer:
        assert writer.write_frames([0],data)
    success=[row for row in metrics if 'committed_packets' in row]
    assert len(success)==1
    actual='zlib' if compressible else 'raw';row=success[0]
    assert row['encode_thread_cpu_seconds']==.25 and row['encode_host_seconds']>=0
    for codec in ('raw','zlib','zstd'):
        assert row[codec+'_chunks']==int(codec==actual)
        assert row[codec+'_raw_bytes']==(data.nbytes if codec==actual else 0)
        assert row[codec+'_encoded_bytes']==(row['encoded_bytes'] if codec==actual else 0)
    assert row['encoded_bytes']<(data.nbytes) if compressible else row['encoded_bytes']==data.nbytes


def test_partial_packet_has_no_success_metrics(tmp_path,monkeypatch):
    record=spec((2,5,6));path=gray_cache_path(tmp_path,record);data=values(record);metrics=[]
    monkeypatch.setattr('XTA.gray_cache._metrics',lambda **kwargs:metrics.append(kwargs))
    with GrayCacheWriter(path,record,'raw',min_free_bytes=0) as writer:
        assert writer.write_frames([0],data[:1])
        with pytest.raises(GrayCacheError):writer.write_frames([0],data[:1])
    success=[row for row in metrics if 'committed_packets' in row]
    assert len(success)==1 and success[0]['raw_bytes']==30 and success[0]['committed_frames']==1


def test_disk_floor_during_packet_leaves_unsealed_cache(tmp_path,monkeypatch):
    record=spec((1,5,6));path=gray_cache_path(tmp_path,record)
    with GrayCacheWriter(path,record,min_free_bytes=0) as writer:
        monkeypatch.setattr(gray_cache.shutil,'disk_usage',lambda _path:SimpleNamespace(free=0))
        assert not writer.write_frames([0],values(record))
        assert writer.disabled_reason=='disk_space_floor'
        assert not writer.seal()
    with GrayCacheReader(path,record) as reader:
        assert reader.read_crop(0,(0,0,5,6)) is None


def test_decoding_is_bounded_even_for_small_compressed_bomb():
    encoded=zlib.compress(b'x'*100000,1)
    with pytest.raises(GrayCacheError,match='decoder'):
        gray_cache._decode(encoded,'zlib',1024,'0'*64)


def test_read_metrics_count_decoded_chunks_and_lru_hits(tmp_path,monkeypatch):
    record=spec((2,10,11));path=gray_cache_path(tmp_path,record);create(path,record)
    metrics=[]
    monkeypatch.setattr(gray_cache,'_metrics',lambda **kwargs:metrics.append(kwargs))
    with GrayCacheReader(path,record,max_cache_bytes=4096) as reader:
        reader.read_crop(0,(0,0,10,11));reader.read_crop(1,(0,0,10,11))
    assert metrics[0]['decoded_bytes']==220 and metrics[0]['decode_chunks']==1
    assert metrics[1]['decoded_bytes']==0 and metrics[1]['cache_hits']==1


def test_cached_edge_tiles_use_their_own_geometry_and_return_independent_outputs(tmp_path, monkeypatch):
    # Four spatial shapes (256x256, 256x3, 1x256, 1x3), and packet depths 8/2.
    record = spec((10, 257, 259))
    path = gray_cache_path(tmp_path, record)
    data = create(path, record, 'raw')
    metrics = []
    monkeypatch.setattr(gray_cache, '_metrics', lambda **row: metrics.append(row))
    with GrayCacheReader(path, record, max_cache_bytes=data.nbytes) as reader:
        for frame in (0, 8):
            np.testing.assert_array_equal(reader.read_crop(frame, (0, 0, 257, 259)), data[frame])
        for frame in (7, 9, 0, 8):
            metrics.clear()
            output = reader.read_crop(frame, (254, 253, 257, 259))
            np.testing.assert_array_equal(output, data[frame, 254:257, 253:259])
            assert metrics[-1]['cache_hits'] == 4
            assert metrics[-1]['decode_chunks'] == 0
            assert metrics[-1]['decoded_bytes'] == 0
            assert output.flags.writeable
            output[:] = 0
            np.testing.assert_array_equal(
                reader.read_crop(frame, (254, 253, 257, 259)), data[frame, 254:257, 253:259])
        assert reader._cached_bytes <= data.nbytes


def test_cached_hit_refreshes_lru_without_exceeding_byte_limit(tmp_path, monkeypatch):
    record = spec((1, 256, 768))
    path = gray_cache_path(tmp_path, record)
    data = create(path, record, 'raw')
    tile_bytes = 256 * 256
    metrics = []
    monkeypatch.setattr(gray_cache, '_metrics', lambda **row: metrics.append(row))
    with GrayCacheReader(path, record, max_cache_bytes=2 * tile_bytes) as reader:
        def read(tile):
            start = tile * 256
            output = reader.read_crop(0, (0, start, 256, start + 256))
            np.testing.assert_array_equal(output, data[0, :, start:start + 256])
            assert reader._cached_bytes <= 2 * tile_bytes
            return metrics[-1]
        read(0)
        read(1)
        assert read(0)['cache_hits'] == 1  # Tile 1 is now least recently used.
        assert read(2)['decode_chunks'] == 1
        assert read(0)['cache_hits'] == 1
        assert read(1)['decode_chunks'] == 1


def test_disjoint_writer_does_not_wait_for_staged_packet_or_seal_partially(tmp_path, monkeypatch):
    record = spec((4, 7, 9))
    path = gray_cache_path(tmp_path, record)
    data = values(record)
    replaced = os.replace
    entered = threading.Event()
    released = threading.Event()

    def park_first_packet(source, target):
        if target.name.startswith('packet-0-'):
            entered.set()
            assert released.wait(5)
        return replaced(source, target)

    monkeypatch.setattr(gray_cache.os, 'replace', park_first_packet)
    with GrayCacheWriter(path, record, 'raw', min_free_bytes=0) as first, \
            GrayCacheWriter(path, record, 'raw', min_free_bytes=0) as second, \
            GrayCacheReader(path, record) as reader, ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(first.write_frames, (0, 2), data[[0, 2]])
        try:
            assert entered.wait(5)
            assert pool.submit(second.write_frames, (1, 3), data[[1, 3]]).result(timeout=5)
            assert not second.seal()
            assert reader.read_crop(1, (0, 0, 7, 9)) is None
        finally:
            released.set()
        assert pending.result(timeout=5)
        seals = [pool.submit(writer.seal) for writer in (first, second)]
        assert all(future.result(timeout=5) for future in seals)
        for frame in (3, 0, 2, 1):
            np.testing.assert_array_equal(reader.read_crop(frame, (1, 2, 6, 8)), data[frame, 1:6, 2:8])
    assert not list(path.glob('*.partial'))


def test_header_is_unavailable_until_atomic_publication(tmp_path, monkeypatch):
    record = spec((1, 4, 5))
    path = gray_cache_path(tmp_path, record)
    rename = os.rename
    staged = threading.Event()
    release = threading.Event()

    def pause(source, target):
        if target.name == 'header':
            staged.set()
            assert release.wait(5)
        return rename(source, target)

    monkeypatch.setattr(gray_cache.os, 'rename', pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        initialized = pool.submit(GrayCacheWriter, path, record, min_free_bytes=0)
        try:
            assert staged.wait(5)
            assert list(path.glob('*.partial'))
            with pytest.raises(GrayCacheUnavailable, match='not committed'):
                GrayCacheReader(path, record)
        finally:
            release.set()
        initialized.result(timeout=5).close()
    with GrayCacheReader(path, record) as reader:
        assert not reader.sealed
    with pytest.raises(GrayCacheError, match='different identity'):
        GrayCacheWriter(path, dict(record, source_identity='changed'), min_free_bytes=0)


@pytest.mark.parametrize('operation', ['initialize', 'packet', 'seal'])
def test_space_failure_keeps_partial_unreadable_and_retryable(tmp_path, monkeypatch, operation):
    record = spec((2, 5, 6))
    path = gray_cache_path(tmp_path, record)
    data = values(record)

    def full(*_):
        raise OSError(errno.ENOSPC, 'fixture disk full')

    if operation == 'initialize':
        with monkeypatch.context() as scoped:
            scoped.setattr(gray_cache.os, 'rename', full)
            with pytest.raises(GrayCacheUnavailable, match='disk space'):
                GrayCacheWriter(path, record, min_free_bytes=0)
        assert not list(path.glob('*.partial'))
        assert not (path/'header').exists()
        create(path, record)
        return
    with GrayCacheWriter(path, record, 'raw', min_free_bytes=0) as writer:
        if operation == 'packet':
            with monkeypatch.context() as scoped:
                scoped.setattr(gray_cache.os, 'replace', full)
                assert not writer.write_frames((0, 1), data)
            assert not list((path/'frames').iterdir())
        else:
            assert writer.write_frames((0, 1), data)
            with monkeypatch.context() as scoped:
                scoped.setattr(gray_cache.os, 'rename', full)
                assert not writer.seal()
        assert writer.disabled_reason == 'disk_full'
        assert not list(path.glob('*.partial'))
        with GrayCacheReader(path, record) as reader:
            assert reader.read_crop(1, (0, 0, 5, 6)) is None
    with GrayCacheWriter(path, record, 'raw', min_free_bytes=0) as retry:
        if operation == 'packet':
            assert retry.write_frames((0, 1), data)
        assert retry.seal()


def test_optional_fallback_when_filesystem_lacks_atomic_metadata_rename(tmp_path, monkeypatch):
    record = spec((1, 3, 4))
    path = gray_cache_path(tmp_path, record)

    def unavailable(*_):
        raise OSError(errno.EPERM, 'directory rename unavailable')

    monkeypatch.setattr(gray_cache.os, 'rename', unavailable)
    with pytest.raises(GrayCacheUnavailable, match='filesystem'):
        GrayCacheWriter(path, record, min_free_bytes=0)
    assert not list(path.glob('*.partial'))
    assert not (path/'header').exists()


@pytest.mark.parametrize('part', ['header', 'sealed.index'])
def test_read_rejects_oversized_metadata_before_parse(tmp_path, part):
    record = spec((1, 4, 5))
    path = gray_cache_path(tmp_path, record)
    create(path, record, 'raw')
    (path/part/'metadata.json').write_bytes(b'x'*(MAX_METADATA_BYTES+1))
    with pytest.raises(GrayCacheError, match='bound'):
        GrayCacheReader(path, record)


def test_read_cannot_accept_seal_with_missing_frames_or_changed_digest(tmp_path):
    record = spec((9, 4, 5))
    path = gray_cache_path(tmp_path, record)
    create(path, record, 'raw')
    seal = path/'sealed.index'/'metadata.json'
    complete = json.loads(seal.read_text(encoding='utf-8'))
    partial = dict(complete, packets=complete['packets'][:1])
    seal.write_text(json.dumps(partial), encoding='utf-8')
    with pytest.raises(GrayCacheError, match='coverage'):
        GrayCacheReader(path, record)
    complete['content_digest'] = '0'*64
    seal.write_text(json.dumps(complete), encoding='utf-8')
    with pytest.raises(GrayCacheError, match='proof'):
        GrayCacheReader(path, record)


@pytest.mark.parametrize('mutation', ['truncated', 'changed_data', 'changed_index'])
def test_packet_corruption_declines_crop_without_growing_allocation(tmp_path, mutation):
    record = spec((2, 5, 6))
    path = gray_cache_path(tmp_path, record)
    create(path, record, 'raw')
    packet, = path.glob('packet-*.bin')
    raw = bytearray(packet.read_bytes())
    if mutation == 'truncated':
        raw.pop()
        message = 'changed'
    elif mutation == 'changed_data':
        raw[-1] ^= 255
        message = 'content'
    else:
        raw[-1-2*5*6] ^= 255
        message = 'index'
    packet.write_bytes(raw)
    with GrayCacheReader(path, record) as reader:
        with pytest.raises(GrayCacheError, match=message):
            reader.read_crop(1, (0, 0, 5, 6))


@pytest.mark.parametrize('mutation_timing', ['before','during'])
def test_cached_hit_rejects_packet_mutation_before_return(tmp_path, monkeypatch, mutation_timing):
    record = spec((2, 10, 11))
    path = gray_cache_path(tmp_path, record)
    data = create(path, record, 'raw')
    packet, = path.glob('packet-*.bin')
    mutated = False

    def mutate():
        nonlocal mutated
        with packet.open('r+b') as stream:
            stream.seek(-1, os.SEEK_END)
            stream.write(b'\xff')
        info = packet.stat()
        os.utime(packet, ns=(info.st_atime_ns, info.st_mtime_ns+1_000_000_000))
        mutated = True

    with GrayCacheReader(path, record, max_cache_bytes=data.nbytes) as reader:
        np.testing.assert_array_equal(reader.read_crop(0, (0, 0, 10, 11)), data[0])
        assert reader._cached_bytes == data.nbytes
        if mutation_timing == 'before':
            mutate()
        else:
            class MutateOnHit(OrderedDict):
                def pop(self, key, default=None):
                    chunk = super().pop(key, default)
                    if chunk is not None and not mutated:
                        mutate()
                    return chunk

            reader._cache = MutateOnHit(reader._cache)
        with pytest.raises(GrayCacheError, match='changed'):
            reader.read_crop(1, (0, 0, 10, 11))
        assert mutated


@pytest.mark.parametrize('codec', ['raw', 'zlib'])
def test_strided_input_is_detached_before_packet_publication(tmp_path, monkeypatch, codec):
    record = spec((3, 258, 259))
    path = gray_cache_path(tmp_path, record)
    rng = np.random.default_rng(7)
    data = rng.integers(0, 16, size=(6, 258, 518), dtype=np.uint8)[::2, :, ::2]
    expected = data.copy()
    real_replace = os.replace

    def replace(source, target):
        data[:] = 0
        real_replace(source, target)

    monkeypatch.setattr(gray_cache.os, 'replace', replace)
    with GrayCacheWriter(path, record, codec, min_free_bytes=0) as writer:
        assert writer.write_frames(range(3), data)
        assert writer.seal()
    assert not data.any()
    with GrayCacheReader(path, record) as reader:
        for frame in range(3):
            np.testing.assert_array_equal(reader.read_crop(frame, (0, 0, 258, 259)), expected[frame])
