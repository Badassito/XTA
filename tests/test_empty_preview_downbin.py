"""Retain the empty preview contracts without reading or resizing the source mask."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from XTA import outputs
from XTA.sweep_heatmaps import heatmap_input_contract, stage_heatmap_mask


class ShapeOnlyEmptyMask:
    shape = (8, 19, 23)

    def __getitem__(self, _index):
        raise AssertionError("Known-empty output must not read the source mask")


def _fail_downbin(*args, **kwargs):
    pytest.fail("Known-empty output must not launch GPU downbin or CPU workers")


@pytest.mark.parametrize("prefer_memory", (True, False))
def test_known_empty_preview_matches_reference_without_reading_source(tmp_path, monkeypatch, prefer_memory):
    source_shape = ShapeOnlyEmptyMask.shape
    out_shape = (4, 7, 9)
    source = np.zeros(source_shape, np.uint8)
    monkeypatch.setattr(outputs, "_try_gpu_downbin_volume", lambda *_: False)
    reference = outputs.resize_binary_mask_volume_to_shape(
        source, out_shape, tmp_path / "baseline.dat", prefer_memory=prefer_memory,
    )
    try:
        monkeypatch.setattr(outputs, "_try_gpu_downbin_volume", _fail_downbin)
        monkeypatch.setattr(outputs, "parallel_for_indices_chunked", _fail_downbin)
        target_file = tmp_path / "fast.dat"
        target_file.write_bytes(b"\xFF" * int(np.prod(out_shape)))
        actual = outputs.resize_binary_mask_volume_to_shape(
            ShapeOnlyEmptyMask(), out_shape, target_file, prefer_memory=prefer_memory,
            mask_known_empty=True,
        )
        try:
            np.testing.assert_array_equal(actual, reference)
            assert actual.shape == out_shape and actual.dtype == np.uint8
        finally:
            outputs.close_memmap_array(actual)
    finally:
        outputs.close_memmap_array(reference)


def test_unknown_nonempty_preview_still_runs_normal_downbin(tmp_path, monkeypatch):
    calls = []
    source = np.ones((8, 19, 23), np.uint8)

    def downbin(value, destination, mode):
        assert value is source and mode == "mask"
        calls.append(mode)
        destination.fill(1)
        return True

    monkeypatch.setattr(outputs, "_try_gpu_downbin_volume", downbin)
    result = outputs.resize_binary_mask_volume_to_shape(source, (4, 7, 9), tmp_path / "mask.dat")
    try:
        assert calls == ["mask"]
        assert np.all(result == 1)
    finally:
        outputs.close_memmap_array(result)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg required")
def test_threaded_empty_preview_publishes_exact_artifacts_and_heatmap_input(tmp_path, monkeypatch):
    stock = np.zeros(ShapeOnlyEmptyMask.shape, np.uint8)
    out_shape = (4, 7, 9)
    spec = outputs.LowQualityDownbinSpec("0.5", "half", .5, out_shape,
        formats=("video", "binary_video", "binary_images", "voxel_volume"))
    grid = "low_quality/half"
    cutoff = 98
    monkeypatch.setenv("YOLO_TTA_FFV1_THREADS", "1")

    def fail_gray_resize(*args, **kwargs):
        pytest.fail("The family heatmap should suppress the scalar overlay")

    monkeypatch.setattr(outputs, "resize_gray_volume_to_shape", fail_gray_resize)

    def write_branch(key, source, empty_proof):
        root = tmp_path / key
        out = root / "output"
        media = root / "heatmap-input"
        with ThreadPoolExecutor(1) as executor:
            paths, pending = outputs.collect_low_quality_output_futures(
                executor, volume_gray=stock, mask_u8=source, out_dir=out, stem="volume", fps=8.0,
                downbin_specs=[spec], temp_dir=root / "scratch", workers=1, show_progress=False,
                stage_mask=lambda _spec, mask: stage_heatmap_mask(media, cutoff, grid, mask),
                flat_output=True, mask_known_empty=empty_proof,
            )
            assert len(pending) == 1
            assert pending[0].result() == paths
        prefix = f"low_quality_{spec.token}_"
        assert set(paths) == {prefix + kind for kind in ("binary_video", "binary_tiff_dir", "voxel_volume")}
        assert paths[prefix + "binary_video"].name == "volume_Binary_LowQuality_half.mkv"
        video = subprocess.check_output([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-hwaccel", "none",
            "-i", str(paths[prefix + "binary_video"]), "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ])
        image_dir = paths[prefix + "binary_tiff_dir"]
        frames = [outputs.tifffile.imread(path) for path in sorted(image_dir.glob("*.tiff"))]
        assert len(frames) == out_shape[0] and all(frame.shape == out_shape[1:] for frame in frames)
        assert all(not frame.any() for frame in frames)
        count = json.loads(paths[prefix + "voxel_volume"].read_text(encoding="utf-8"))
        assert count["voxel_count"] == 0 and count["shape_t_y_x"] == list(out_shape)
        contract = {"heatmap_inputs": {"grids": {grid: list(out_shape)}, "streaming_decode": True}}
        assert heatmap_input_contract(contract, {grid: out_shape}, root=media, cutoff=cutoff)
        pack = (media / f"conf_{cutoff:03d}" / f"{grid}.packbits").read_bytes()
        return video, [frame.tobytes() for frame in frames], count, pack

    monkeypatch.setattr(outputs, "_try_gpu_downbin_volume", lambda *_: False)
    baseline = write_branch("baseline", stock, False)
    monkeypatch.setattr(outputs, "_try_gpu_downbin_volume", _fail_downbin)
    monkeypatch.setattr(outputs, "parallel_for_indices_chunked", _fail_downbin)
    assert write_branch("known-empty", ShapeOnlyEmptyMask(), True) == baseline
