"""Exact retained PTA masks and lossless videos derived from those publications."""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Sequence

import numpy as np

from .pta_dataset import OutputCandidate


def candidate_binary_output_path(
    out_dir: Path, cand: OutputCandidate, *, split_active: bool,
) -> Path:
    """Give each binary mask the same identity and split as its dataset image."""
    from .pta_publication import candidate_output_paths

    image_path, _ = candidate_output_paths(
        out_dir, cand, split_active=split_active, image_format="png",
    )
    return (Path(out_dir) / "binary_masks" / image_path.relative_to(
        Path(out_dir) / "images"
    )).with_suffix(".tiff")


def write_binary_mask(path: Path, mask: np.ndarray) -> None:
    """Atomically publish a true one-bit TIFF, including holes and thin objects."""
    import tifffile

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or binary.size == 0:
        raise ValueError(f"PTA binary mask must be nonempty HxW, got {binary.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tiff")
    try:
        tifffile.imwrite(stage, binary, photometric="minisblack", compression="deflate")
        if not stage.is_file() or stage.stat().st_size <= 0:
            raise RuntimeError(f"PTA binary TIFF publication failed: {path}")
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)


def publish_binary_mask_payloads(payloads: Sequence[tuple[Path, np.ndarray]]) -> None:
    for path, mask in payloads:
        write_binary_mask(path, mask)


def write_candidate_binary_videos(
    out_dir: Path, candidates: Sequence[OutputCandidate], *, split_active: bool,
    fps: float, expected_count: int, encoder_thread_budget: int | None = None,
) -> list[dict[str, object]]:
    """Encode retained mask sequences and record every displayed source frame.

    Each view/tile/copy has its own video. Filtering and split gaps are represented
    by ordered entries in a companion JSON file; missing augmented foreground
    files are the render-time flips already excluded from ``expected_count``.
    """
    from .media import ffv1_encoder_thread_limit
    from .publication_memory import publication_ram_headroom
    from .workspace import _cpu_count

    groups: dict[tuple[str, str, str, int], list[tuple[OutputCandidate, Path]]] = defaultdict(list)
    count = 0
    for cand in candidates:
        if not cand.keep or not cand.label_enabled:
            continue
        path = candidate_binary_output_path(out_dir, cand, split_active=split_active)
        if not path.is_file():
            if int(cand.augmentation_index) > 0 and bool(cand.foreground):
                continue
            raise RuntimeError(f"PTA retained binary mask is missing: {path}")
        if path.is_symlink() or path.stat().st_size <= 0:
            raise RuntimeError(f"PTA binary mask is empty or a symlink: {path}")
        subset = str(cand.split_subset or "") if split_active else ""
        groups[(subset, cand.volume_name, cand.output_tag, int(cand.augmentation_index))].append((cand, path))
        count += 1
    if count != int(expected_count):
        raise RuntimeError(
            f"PTA binary publication count mismatch: expected={int(expected_count)}, actual={count}"
        )

    if not groups:
        return []
    cpu_threads = _cpu_count() if encoder_thread_budget is None else max(1, int(encoder_thread_budget))
    thread_budget = min(cpu_threads, ffv1_encoder_thread_limit())
    encoders = min(2, len(groups), thread_budget)
    mask_budget = publication_ram_headroom() // 16 if encoders > 1 else 0
    # Only path/candidate references cross the executor boundary. Charge each
    # encoder's TIFF decode workspace, decoded mask and gray pipe frame until
    # its writer has closed. A single oversized sequence can still progress.
    ordered_groups = sorted(groups.items())
    pending = {}
    active_destinations = set()
    records = {}
    retained_bytes = 0
    with ThreadPoolExecutor(max_workers=encoders, thread_name_prefix="pta-binary-video") as executor:
        for index, (key, entries) in enumerate(ordered_groups):
            entries.sort(key=lambda item: (int(item[0].frame_idx), int(item[0].order)))
            shape = _binary_mask_shape(entries[0][1])
            charge = 4 * math.prod(shape)
            subset, volume_name, output_tag, copy_index = key
            copy_tag = f"_augmentation_{copy_index}" if copy_index else ""
            video_path = Path(out_dir) / "binary_videos" / subset / f"{volume_name}_{output_tag}{copy_tag}_Binary.mkv"
            # When only one sequence can run, keep its full encoder allocation.
            solo = encoders == 1 or charge > mask_budget
            if encoders == 1:
                records[index] = _encode_binary_sequence(
                    out_dir, key, entries, video_path=video_path, shape=shape,
                    fps=fps, encoder_threads=thread_budget,
                )
                continue
            while pending and (len(pending) >= encoders or retained_bytes + charge > mask_budget
                               or video_path in active_destinations):
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    position, released, destination = pending.pop(future)
                    active_destinations.remove(destination)
                    records[position] = future.result()
                    retained_bytes -= released
            future = executor.submit(
                _encode_binary_sequence, out_dir, key, entries, video_path=video_path, shape=shape,
                fps=fps, encoder_threads=thread_budget if solo else thread_budget // encoders,
            )
            pending[future] = index, charge, video_path
            active_destinations.add(video_path)
            retained_bytes += charge
        for future, (position, _charge, _path) in pending.items():
            records[position] = future.result()
    return [records[index] for index in range(len(ordered_groups))]


def _binary_mask_shape(path):
    import tifffile

    with tifffile.TiffFile(path) as image:
        shape = tuple(image.series[0].shape)
    if len(shape) != 2 or min(shape) <= 0:
        raise RuntimeError(f"PTA binary mask has invalid dimensions: {path}")
    return shape


def _publish_sequence_pair(stage, video_path, sequence_stage, sequence_path):
    from .json_publication import _destination_lock, _fsync_parent_directory, _replace_published_json

    for path in (stage, sequence_stage):
        with path.open("rb+") as stream:
            os.fsync(stream.fileno())
    with _destination_lock(video_path):
        previous = None
        if video_path.exists():
            previous = stage.with_suffix(".previous")
            try:
                os.link(video_path, previous)
            except OSError:
                try:
                    shutil.copyfile(video_path, previous)
                except BaseException:
                    previous.unlink(missing_ok=True)
                    raise
        try:
            os.replace(stage, video_path)
            try:
                _replace_published_json(sequence_stage, sequence_path)
            except BaseException:
                if previous is None:
                    video_path.unlink()
                else:
                    # Leave the backup recoverable if restoring it also fails.
                    backup, previous = previous, None
                    os.replace(backup, video_path)
                _fsync_parent_directory(video_path.parent)
                raise
            _fsync_parent_directory(video_path.parent)
        finally:
            if previous is not None:
                previous.unlink(missing_ok=True)


def _encode_binary_sequence(out_dir, key, entries, *, video_path, shape, fps, encoder_threads):
    import tifffile
    from .media import close_ffmpeg_writer, ffmpeg_ffv1_gray_writer

    subset, volume_name, output_tag, copy_index = key
    video_path.parent.mkdir(parents=True, exist_ok=True)
    sequence_path = video_path.with_suffix(".json")
    token = uuid.uuid4().hex
    stage = video_path.with_name(f".{video_path.stem}.{token}.mkv")
    sequence_stage = sequence_path.with_name(f".{sequence_path.stem}.{token}.json")
    try:
        writer = ffmpeg_ffv1_gray_writer(
            stage, width=shape[1], height=shape[0], fps=float(fps), encoder_threads=encoder_threads,
        )
        try:
            assert writer.stdin is not None
            for _cand, mask_path in entries:
                with tifffile.TiffFile(mask_path) as image:
                    series = image.series[0]
                    if tuple(series.shape) != shape:
                        raise RuntimeError(f"PTA binary video frame shape changed at {mask_path}")
                    frame = np.asarray(series.asarray(maxworkers=1), dtype=bool)
                pixels = np.multiply(frame, np.uint8(255), dtype=np.uint8, order="C")
                writer.stdin.write(memoryview(pixels).cast("B"))
                del frame, pixels
        finally:
            close_ffmpeg_writer(writer)
        if not stage.is_file() or stage.stat().st_size <= 0:
            raise RuntimeError(f"PTA binary video publication failed: {video_path}")
        metadata = {
            "schema": "pta.binary-sequence/1",
            "video": video_path.relative_to(out_dir).as_posix(),
            "fps": float(fps),
            "shape": list(shape),
            "augmentation_index": int(copy_index),
            "volume": str(volume_name),
            "physical_view_id": str(entries[0][0].physical_view_id),
            "output_tag": str(output_tag),
            "split_subset": subset or None,
            "frame_indices_are_zero_based": True,
            "frames": [
                {
                    "video_frame_index": index,
                    "view_frame_index": int(cand.frame_idx),
                    "mask": mask_path.relative_to(out_dir).as_posix(),
                    "augmentation_tag": cand.augmentation_tag,
                }
                for index, (cand, mask_path) in enumerate(entries)
            ],
        }
        sequence_stage.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        _publish_sequence_pair(stage, video_path, sequence_stage, sequence_path)
    finally:
        stage.unlink(missing_ok=True)
        sequence_stage.unlink(missing_ok=True)
    return {
        "video": video_path.relative_to(out_dir).as_posix(),
        "sequence": sequence_path.relative_to(out_dir).as_posix(),
        "frame_count": len(entries),
    }


__all__ = [
    "candidate_binary_output_path", "publish_binary_mask_payloads",
    "write_binary_mask", "write_candidate_binary_videos",
]
