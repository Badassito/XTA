"""Keep YOLO label bytes and allocator ownership stable across rasterization."""

import cv2
import numpy as np
import pytest

from XTA import pta


_SHAPE = (6, 6, 8)
_SENTINEL = 77
_POLYGONS = (
    ((0.3125, 0.25), (0.6875, 0.25), (0.6875, 0.75), (0.3125, 0.75)),
    ((0.4375, -0.25), (0.4375, 0.375), (1.125, 0.375), (1.125, -0.25)),
)


@pytest.fixture
def source(tmp_path):
    label_paths = {index: tmp_path / f"{index}.txt" for index in (0, 1, 2, 3, 5)}
    label_paths[0].write_text("already parsed\n", encoding="ascii")
    label_paths[1].write_text(
        "4 -0.2 0.25 0.3125 0.25 0.3125 1.2 -0.2 1.2\n"
        "1 0 0 0.5 0.5 1 1\n",
        encoding="ascii",
    )
    label_paths[2].write_text("\n", encoding="ascii")
    label_paths[5].write_text("already parsed\n", encoding="ascii")
    return pta.SourceVolume(
        input_dir=tmp_path,
        stem="labels",
        kind="images",
        image_paths=[],
        video_path=None,
        labels_by_frame=label_paths,
        segmentation_nrrd_path=None,
        mask_volume=None,
        volume_class="partially_labeled",
        label_source="yolo",
        input_start_index=0,
        encoded_indices=tuple(range(_SHAPE[0])),
        volume=np.zeros(_SHAPE, dtype=np.uint8),
        fps=1.0,
        yolo_polygons_by_frame={0: _POLYGONS, 2: (), 5: (((0.0, 0.0),),)},
    )


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("storage", ["ordinary", "prefilled", "strided", "shared"])
def test_yolo_rasterization_bytes(source, workers, storage):
    block = None
    backing = None
    array = None

    def allocate(shape):
        nonlocal array, backing, block
        assert shape == _SHAPE
        if storage == "shared":
            array, block = pta.make_volume_allocator(True)(shape)
        elif storage == "strided":
            backing = np.full((*shape[:-1], shape[-1] * 2), _SENTINEL, dtype=np.uint16)
            array = backing[..., ::2]
        else:
            array = np.full(shape, _SENTINEL, dtype=np.uint8)
        return array, block

    warnings = pta.WarningLog()
    allocator = None if storage == "ordinary" else allocate
    try:
        mask, owner = pta.rasterize_yolo_labels(source, warnings=warnings, workers=workers, allocator=allocator)
        assert owner is block
        if allocator is not None:
            assert mask is array
        initial = _SENTINEL if storage in {"prefilled", "strided"} else 0
        expected = np.full(_SHAPE, initial, dtype=mask.dtype)
        expected[[0, 1, 5]] = 0
        expected[0, :2, 4:] = 1
        expected[0, 2, 2:] = 1
        expected[0, 3:5, 2:7] = 1
        expected[1, 2:, :3] = 1
        assert mask.tobytes() == expected.tobytes()
        if backing is not None:
            assert np.all(backing[..., 1::2] == _SENTINEL)
        assert dict(warnings.counts) == {
            "missing_label": 1,
            "degenerate_input_polygon": 1,
            "mask_volume_loaded_in_memory": 1,
        }
    finally:
        if block is not None:
            block.release()


def test_yolo_rasterization_failed_frame_preserves_allocator_bytes(source):
    source.yolo_polygons_by_frame[0] = (*_POLYGONS, ((float("nan"), 0.0),))
    array = np.full(_SHAPE, _SENTINEL, dtype=np.uint8)

    with pytest.raises(ValueError):
        pta.rasterize_yolo_labels(
            source, warnings=pta.WarningLog(), workers=1, allocator=lambda shape: (array, None),
        )

    assert array.tobytes() == bytes([_SENTINEL]) * array.size


def test_yolo_rasterization_draws_into_owned_planes(source, monkeypatch):
    fill_poly = cv2.fillPoly
    destinations = []

    def record_destination(frame, *args):
        destinations.append(frame)
        return fill_poly(frame, *args)

    monkeypatch.setattr(cv2, "fillPoly", record_destination)
    mask, _ = pta.rasterize_yolo_labels(source, warnings=pta.WarningLog(), workers=4)

    assert len(destinations) == 3
    assert all(np.shares_memory(mask, frame) for frame in destinations)
