"""Seal contracts for the immutable gray packet cache."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading

import numpy as np
import pytest

from XTA import gray_cache
from XTA.gray_cache import GrayCacheError, GrayCacheReader, GrayCacheWriter, gray_cache_path


def spec(source_identity="seal-fixture"):
    return {
        "source_identity": source_identity,
        "physical_view_record": {"name": "spherical_fixture"},
        "native_centers": [0, 1, 2],
        "canvas_shape": [3, 8, 9],
        "capture_contract": {"channel": 0},
    }


def pixels():
    return np.arange(3 * 8 * 9, dtype=np.uint8).reshape(3, 8, 9)


def replace_header(path, *, valid_digest):
    header_path = path / "header" / "metadata.json"
    header = json.loads(header_path.read_bytes())
    header["spec"] = spec("different source")
    if valid_digest:
        encoded = json.dumps(header["spec"], sort_keys=True, separators=(",", ":")).encode()
        header["spec_digest"] = hashlib.sha256(encoded).hexdigest()
    staged = header_path.with_name("altered.json")
    staged.write_text(json.dumps(header), encoding="utf-8")
    staged.replace(header_path)


@pytest.mark.parametrize("committed_frames", [0, 1])
def test_incomplete_seal_does_not_read_committed_packet_indexes(tmp_path, monkeypatch, committed_frames):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as writer:
        if committed_frames:
            assert writer.write_frames([0], pixels()[:1])

        def unexpected_index_read(*_args):
            pytest.fail("The incomplete seal opened a packet index")

        monkeypatch.setattr(gray_cache, "_packet_index", unexpected_index_read)
        assert writer.seal() is False
        assert writer.disabled_reason is None
        assert not (path / "sealed.index").exists()


def test_unpublished_last_packet_cannot_seal_and_commit_preserves_pixels_and_digest(tmp_path, monkeypatch):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    data = pixels()
    staged = threading.Event()
    publish = threading.Event()
    real_replace = gray_cache.os.replace

    def pause_last_packet(source, target):
        if target.parent == path and target.name.startswith("packet-1-"):
            staged.set()
            assert publish.wait(10)
        return real_replace(source, target)

    monkeypatch.setattr(gray_cache.os, "replace", pause_last_packet)
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as first, \
            GrayCacheWriter(path, record, "raw", min_free_bytes=0) as last, \
            GrayCacheReader(path, record) as reader, ThreadPoolExecutor(max_workers=2) as pool:
        assert first.write_frames([0], data[:1])
        pending = pool.submit(last.write_frames, [1, 2], data[1:])
        try:
            assert staged.wait(5)
            assert {part.name for part in (path / "frames").iterdir()} == {"0", "1", "2"}
            assert pool.submit(first.seal).result(timeout=5) is False
            assert first.disabled_reason is None
            assert reader.read_crop(0, (0, 0, 8, 9)) is None
        finally:
            publish.set()
        assert pending.result(timeout=5)
        assert first.seal()
        assert last.seal()
        digest = reader.metadata["content_digest"]
        for index, frame in enumerate(data):
            np.testing.assert_array_equal(reader.read_crop(index, (0, 0, 8, 9)), frame)

    reference = gray_cache_path(tmp_path / "reference", record)
    with GrayCacheWriter(reference, record, "raw", min_free_bytes=0) as writer:
        # A different arrival order for the same packet partition is equivalent.
        assert writer.write_frames([1, 2], data[1:])
        assert writer.write_frames([0], data[:1])
        assert writer.seal()
    with GrayCacheReader(reference, record) as reader:
        assert reader.metadata["content_digest"] == digest


def test_concurrent_complete_seals_publish_one_immutable_index(tmp_path, monkeypatch):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    barrier = threading.Barrier(2)
    real_rename = gray_cache.os.rename
    seal = path / "sealed.index"

    def overlap_commits(source, target):
        if target == seal:
            barrier.wait(timeout=5)
        return real_rename(source, target)

    monkeypatch.setattr(gray_cache.os, "rename", overlap_commits)
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as first, \
            GrayCacheWriter(path, record, "raw", min_free_bytes=0) as second, \
            ThreadPoolExecutor(max_workers=2) as pool:
        assert first.write_frames([0, 1, 2], pixels())
        future_seals = [pool.submit(writer.seal) for writer in (first, second)]
        assert all(result.result(timeout=10) for result in future_seals)
        published = (seal / "metadata.json").read_bytes()
        assert first.seal() and second.seal()
        assert (seal / "metadata.json").read_bytes() == published
        assert not list(path.glob("*.partial"))
    with GrayCacheReader(path, record) as reader:
        assert reader.sealed
        for index, frame in enumerate(pixels()):
            np.testing.assert_array_equal(reader.read_crop(index, (0, 0, 8, 9)), frame)


@pytest.mark.parametrize("valid_digest", [False, True])
def test_header_proof_and_foreign_identity_are_checked_by_reader_and_writer(tmp_path, valid_digest):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0):
        pass

    replace_header(path, valid_digest=valid_digest)

    with pytest.raises(GrayCacheError, match="identity"):
        GrayCacheWriter(path, record, "raw", min_free_bytes=0)
    with pytest.raises(GrayCacheError, match="identity"):
        GrayCacheReader(path, record)
    assert not (path / "sealed.index").exists()


@pytest.mark.parametrize("valid_digest", [False, True])
def test_incomplete_seal_refuses_a_replaced_header(tmp_path, valid_digest):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as writer:
        assert writer.write_frames([0], pixels()[:1])
        replace_header(path, valid_digest=valid_digest)
        with pytest.raises(GrayCacheError, match="identity"):
            writer.seal()
        assert not (path / "sealed.index").exists()


def test_complete_seal_rechecks_identity_after_packet_scan(tmp_path, monkeypatch):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    real_packet_index = gray_cache._packet_index
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as writer:
        assert writer.write_frames([0, 1, 2], pixels())

        def replace_after_read(*args):
            result = real_packet_index(*args)
            replace_header(path, valid_digest=True)
            return result

        monkeypatch.setattr(gray_cache, "_packet_index", replace_after_read)
        with pytest.raises(GrayCacheError, match="identity"):
            writer.seal()
        assert not (path / "sealed.index").exists()


@pytest.mark.parametrize("mutation", ["foreign_header", "bad_proof", "missing_metadata"])
def test_existing_seal_is_only_acknowledged_after_validation(tmp_path, mutation):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as writer:
        assert writer.write_frames([0, 1, 2], pixels())
        assert writer.seal()
        if mutation == "foreign_header":
            replace_header(path, valid_digest=True)
        else:
            metadata = path / "sealed.index" / "metadata.json"
            if mutation == "missing_metadata":
                metadata.unlink()
            else:
                seal = json.loads(metadata.read_bytes())
                seal["content_digest"] = "0" * 64
                staged = metadata.with_name("bad-proof.json")
                staged.write_text(json.dumps(seal), encoding="utf-8")
                staged.replace(metadata)
        with pytest.raises(GrayCacheError):
            writer.seal()


def test_losing_seal_race_validates_the_winners_index(tmp_path, monkeypatch):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    real_publish = gray_cache._publish_metadata
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as writer:
        assert writer.write_frames([0, 1, 2], pixels())

        def publish_foreign_winner(destination, proposed):
            assert destination == path / "sealed.index"
            assert real_publish(destination, dict(proposed, spec_digest="0" * 64))
            # The other writer installed its own index before ours could.
            return False

        monkeypatch.setattr(gray_cache, "_publish_metadata", publish_foreign_winner)
        with pytest.raises(GrayCacheError):
            writer.seal()


def test_overlapping_packet_rolls_back_earlier_claim_and_can_retry(tmp_path):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    data = pixels()
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as writer:
        assert writer.write_frames([1], data[1:2])
        with pytest.raises(GrayCacheError, match="overlaps"):
            writer.write_frames([0, 1], data[:2])
        assert {part.name for part in (path / "frames").iterdir()} == {"1"}
        assert not list(path.glob("*.partial"))
        assert writer.seal() is False
        assert writer.write_frames([0, 2], data[[0, 2]])
        assert writer.seal()
    with GrayCacheReader(path, record) as reader:
        for index, frame in enumerate(data):
            np.testing.assert_array_equal(reader.read_crop(index, (0, 0, 8, 9)), frame)


@pytest.mark.parametrize(("mutation", "message"), [
    ("truncated", "size differs"),
    ("foreign", "index differs from its identity"),
    ("duplicate", "invalid/overlapping coverage"),
])
def test_complete_count_cannot_seal_invalid_or_foreign_packets(tmp_path, mutation, message):
    record = spec()
    path = gray_cache_path(tmp_path, record)
    data = pixels()
    with GrayCacheWriter(path, record, "raw", min_free_bytes=0) as writer:
        if mutation == "duplicate":
            assert writer.write_frames([0], data[:1])
            assert writer.write_frames([1, 2], data[1:])
            first, = path.glob("packet-0-*.bin")
            second, = path.glob("packet-1-*.bin")
            second.write_bytes(first.read_bytes())
        else:
            assert writer.write_frames([0, 1, 2], data)
            packet, = path.glob("packet-*.bin")
            if mutation == "truncated":
                packet.write_bytes(packet.read_bytes()[:-1])
            else:
                foreign = spec("another source")
                other = gray_cache_path(tmp_path, foreign)
                with GrayCacheWriter(other, foreign, "raw", min_free_bytes=0) as foreign_writer:
                    assert foreign_writer.write_frames([0, 1, 2], data)
                foreign_packet, = other.glob("packet-*.bin")
                packet.write_bytes(foreign_packet.read_bytes())
        with pytest.raises(GrayCacheError, match=message):
            writer.seal()
        assert not (path / "sealed.index").exists()
        with GrayCacheReader(path, record) as reader:
            assert reader.read_crop(0, (0, 0, 8, 9)) is None
