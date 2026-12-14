"""Failure and serialization contracts for JSON publication."""

from __future__ import annotations

import errno
import json
import multiprocessing
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from XTA import json_publication
from XTA.confidence_evidence import _write_json_atomic as write_confidence
from XTA.lta_outputs import write_json_atomically as write_lta
from XTA.outputs import _write_json_atomically as write_sidecar
from XTA.unification.manifest import write_json_manifest


def _publish_in_forked_child(destination: str) -> None:
    json_publication.write_json_atomic(destination, {"child": True})


class JsonPublicationTests(unittest.TestCase):
    @staticmethod
    def _writers():
        return (
            ("run", write_json_manifest, True, True),
            ("lta", write_lta, True, True),
            ("sidecar", write_sidecar, False, False),
            ("confidence", write_confidence, True, True),
        )

    @unittest.skipUnless(os.name == "posix", "exercise POSIX directory replacement")
    def test_sweep_directory_falls_back_when_exclusive_rename_is_unavailable(self):
        from XTA import run_transport

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage, destination = root / "stage", root / "review"
            stage.mkdir()
            (stage / "payload").write_bytes(b"complete")
            with mock.patch.object(run_transport, "_publish_fresh",
                                   side_effect=run_transport._ExclusiveDirectoryRenameUnavailable("unsupported")):
                destination.mkdir()
                existing = destination.stat()
                with self.assertRaises(FileExistsError):
                    json_publication._publish_sweep_directory(stage, destination)
                self.assertTrue(os.path.samestat(existing, destination.stat()))
                destination.rmdir()
                json_publication._publish_sweep_directory(stage, destination)
            self.assertEqual((destination / "payload").read_bytes(), b"complete")
            self.assertFalse(stage.exists())

    def test_writers_keep_their_json_bytes_and_reject_nan(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            for name, writer, sorted_keys, newline in self._writers():
                with self.subTest(writer=name):
                    destination = Path(temp_dir) / f"{name}.json"
                    writer(destination, {"z": 1, "a": 2})
                    expected = json.dumps(
                        {"z": 1, "a": 2}, indent=2, sort_keys=sorted_keys
                    ) + ("\n" if newline else "")
                    self.assertEqual(destination.read_bytes(), expected.encode("utf-8"))
                    with self.assertRaises(ValueError):
                        writer(destination, {"bad": float("nan")})
                    self.assertEqual(destination.read_bytes(), expected.encode("utf-8"))
            self.assertEqual(list(Path(temp_dir).glob(".*")), [])

    def test_byte_count_matches_published_utf8_for_files_and_members(self) -> None:
        from XTA.artifact_archive import read_artifact, reference

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in (root / "receipt.json", reference(root / "receipts.tar", "receipt.json")):
                record = {"name": "\u00b5", "items": [1, 2]}
                size = json_publication.write_json_atomic(path, record, trailing_newline=True, return_byte_count=True)
                encoded = read_artifact(path)
                self.assertEqual(size, len(encoded))
                self.assertTrue(encoded.endswith(b"\n"))
                self.assertEqual(json.loads(encoded), record)

    def test_file_sync_failure_preserves_previous_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "manifest.json"
            destination.write_bytes(b"previous")
            with mock.patch.object(
                json_publication.os, "fsync", side_effect=OSError(errno.EIO, "sync failed")
            ):
                with self.assertRaises(OSError):
                    write_json_manifest(destination, {"new": True})
            self.assertEqual(destination.read_bytes(), b"previous")
            self.assertEqual(list(Path(temp_dir).glob(".*")), [])

    def test_directory_sync_failure_does_not_acknowledge_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "manifest.json"
            with mock.patch.object(
                json_publication,
                "_fsync_parent_directory",
                side_effect=OSError(errno.EIO, "directory sync failed"),
            ):
                with self.assertRaises(OSError):
                    write_lta(destination, {"new": True})
            self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), {"new": True})
            self.assertEqual(list(Path(temp_dir).glob(".*")), [])

    def test_directory_sync_ignores_only_unsupported_errors(self) -> None:
        fake_os = SimpleNamespace(name='posix', O_RDONLY=0, open=mock.Mock(return_value=4),
                                  fsync=mock.Mock(), close=mock.Mock())
        with mock.patch.object(json_publication, 'os', fake_os):
            for number in (errno.EBADF, errno.EROFS, errno.EIO, errno.ENOSPC):
                with self.subTest(errno=number):
                    fake_os.close.reset_mock()
                    failure = OSError(number, 'directory sync failed')
                    fake_os.fsync.side_effect = failure
                    if number in (errno.EIO, errno.ENOSPC):
                        with self.assertRaises(OSError) as caught:
                            json_publication._fsync_parent_directory(Path('.'))
                        self.assertIs(caught.exception, failure)
                    else:
                        json_publication._fsync_parent_directory(Path('.'))
                    fake_os.close.assert_called_once_with(4)

    def test_replace_failure_preserves_previous_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "sidecar.json"
            destination.write_bytes(b"previous")
            with mock.patch.object(
                json_publication.os, "replace", side_effect=OSError(errno.EIO, "replace failed")
            ):
                with self.assertRaises(OSError):
                    write_sidecar(destination, {"new": True})
            self.assertEqual(destination.read_bytes(), b"previous")
            self.assertEqual(list(Path(temp_dir).glob(".*")), [])

    def test_transient_replace_failure_preserves_previous_record_and_cleans_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "handoff.json"
            destination.write_bytes(b'{"previous": true}')
            with mock.patch.object(
                json_publication.os, "replace", side_effect=OSError(errno.EIO, "replace failed")
            ):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    json_publication.write_json_atomic(destination, {"next": True}, durable=False)
            self.assertEqual(json.loads(destination.read_bytes()), {"previous": True})
            self.assertEqual(list(destination.parent.iterdir()), [destination])

    def test_concurrent_writers_use_independent_stages(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "manifest.json"
            seen_stages: list[Path] = []
            real_replace = json_publication.os.replace

            def record_replace(source: Path, target: Path) -> None:
                seen_stages.append(Path(source))
                real_replace(source, target)

            with mock.patch.object(json_publication.os, "replace", side_effect=record_replace):
                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(
                        lambda number: json_publication.write_json_atomic(
                            destination, {"number": number, "data": "x" * 100_000}
                        ),
                        range(16),
                    ))

            self.assertEqual(len(set(seen_stages)), 16)
            self.assertIn(json.loads(destination.read_text(encoding="utf-8"))["number"], range(16))
            self.assertEqual(list(Path(temp_dir).glob(".*")), [])
            self.assertEqual(json_publication._REPLACE_LOCKS, {})

    @unittest.skipUnless(os.name == "nt", "requires Windows delete-sharing semantics")
    def test_short_lived_reader_can_observe_previous_manifest_during_replace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "manifest.json"
            destination.write_bytes(b"previous")
            with destination.open("rb") as reader:
                def release_reader(_delay):
                    self.assertEqual(reader.read(), b"previous")
                    reader.close()

                with mock.patch.object(json_publication.time, "sleep", side_effect=release_reader) as delay:
                    json_publication.write_json_atomic(destination, {"new": True})
                delay.assert_called_once()
            self.assertEqual(json.loads(destination.read_bytes()), {"new": True})

    def test_persistent_windows_sharing_failure_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "manifest.json"
            destination.write_bytes(b"previous")
            error = PermissionError(errno.EACCES, "still in use")
            error.winerror = 32
            with mock.patch.object(json_publication.os, "replace", side_effect=error) as replace:
                with mock.patch.object(json_publication.time, "sleep"):
                    with self.assertRaises(PermissionError):
                        json_publication.write_json_atomic(destination, {"new": True})
            self.assertEqual(replace.call_count, 5)
            self.assertEqual(destination.read_bytes(), b"previous")
            self.assertEqual(list(Path(temp_dir).glob(".*")), [])

    def test_different_destinations_can_sync_in_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            barrier = threading.Barrier(2, timeout=5)
            destinations = [Path(temp_dir) / f"manifest-{number}.json" for number in range(2)]

            def sync_together(_parent: Path) -> None:
                barrier.wait()

            with mock.patch.object(
                json_publication, "_fsync_parent_directory", side_effect=sync_together
            ):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(
                        lambda destination: json_publication.write_json_atomic(
                            destination, {"name": destination.name}
                        ),
                        destinations,
                    ))

            for destination in destinations:
                self.assertEqual(
                    json.loads(destination.read_text(encoding="utf-8")),
                    {"name": destination.name},
                )
            self.assertEqual(json_publication._REPLACE_LOCKS, {})

    @unittest.skipUnless(
        os.name == "posix" and hasattr(os, "register_at_fork"),
        "requires POSIX fork support",
    )
    def test_fork_discards_locks_held_by_parent_threads(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "manifest.json"
            held = threading.Event()
            release = threading.Event()

            def hold_parent_locks() -> None:
                with json_publication._destination_lock(destination):
                    with json_publication._LOCK_REGISTRY_GUARD:
                        held.set()
                        release.wait(timeout=10)

            holder = threading.Thread(target=hold_parent_locks)
            holder.start()
            child = None
            try:
                self.assertTrue(held.wait(timeout=5))
                child = multiprocessing.get_context("fork").Process(
                    target=_publish_in_forked_child, args=(str(destination),)
                )
                child.start()
                child.join(timeout=5)
                if child.is_alive():
                    child.terminate()
                    child.join(timeout=5)
                self.assertEqual(child.exitcode, 0)
                self.assertEqual(
                    json.loads(destination.read_text(encoding="utf-8")),
                    {"child": True},
                )
            finally:
                release.set()
                holder.join(timeout=5)
                if child is not None and child.is_alive():
                    child.terminate()
                    child.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
