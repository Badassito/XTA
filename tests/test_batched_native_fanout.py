"""Exercise the real batch stream, journal writer/reader, and affine seam routing."""
from types import SimpleNamespace

import numpy as np
import pytest

from XTA import geometry, inference, native_fanout, sweep_views


def journal_environment(monkeypatch, tmp_path):
    for name, value in {
        "XTA_YOLO_SWEEP_NATIVE_ROLE": "produce",
        "XTA_YOLO_SWEEP_CUTOFFS_HUNDREDTHS": "20,50,90",
        "XTA_YOLO_SWEEP_CUTOFF_HUNDREDTHS": "20",
        "XTA_YOLO_SWEEP_WORK_DIR": str(tmp_path),
        "XTA_YOLO_SWEEP_ID": "batch-test",
        "XTA_YOLO_SWEEP_NATIVE_VERIFY": "1",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("family,count,batch", [
    ("orthogonal", 7, 3), ("orthogonal", 17, 8), ("azimuthal", 2, 5),
    ("azimuthal", 2, 11), ("azimuthal", 11, 8),
])
def test_batched_stream_writes_exact_named_lanes_with_tail_and_seam(
    monkeypatch, tmp_path, family, count, batch,
):
    torch = pytest.importorskip("torch")
    journal_environment(monkeypatch, tmp_path)
    from XTA import sweep_proto
    size = 4
    shape = (count, size, size)
    view = geometry.ViewInfo(name="test", family=family, num_slices=count,
                             src_h=size, src_w=size, pad_mode="pad")
    padding_count = geometry.azimuthal_batch_padding_count(view, count, batch)
    cfg = inference.PredictConfig(size, .2, "cuda:0", "fp32", batch=batch)
    task = dict(view=view, model_name="model", kind="fullframe", slice_start=0,
                sweep_fanout_eligible=True)
    sink = native_fanout.open_worker_fanout(
        task, cfg, backend="cuda", shape=shape, has_scores=True, padding_count=padding_count,
    )
    matrix = np.eye(2, 3, dtype=np.float32)
    sink.configure_warp(size, matrix, shape[1:])

    class Source:
        nf = count
        _xta_native_fanout = sink
        _tta_announce_prediction = False

        def result_frame_spec(self, ordinal):
            return geometry.batch_result_frame_spec_for_view(
                view, ordinal, num_frames=count, batch_size=batch,
            )

        def __iter__(self):
            for start in range(0, count, batch):
                yield (), list(range(start, start + batch)), ()

    class Backend:
        names = {0: "foreground"}
        calls = 0

        def __call__(self, frames):
            self.calls += 1
            indexes = frames[:, 0, 0, 0].to(torch.int64)
            head = torch.zeros((indexes.numel(), 7, 1))
            head[:, 4, 0] = torch.tensor([.3, .6, .95])[indexes % 3]
            head[:, 0, 0] = (indexes // 2) % size
            head[:, 1, 0] = indexes % size
            return head, torch.ones((indexes.numel(), 2, 2, 2))

    backend = Backend()
    predictor = SimpleNamespace(model=backend, preprocess=lambda indexes:
        torch.tensor(indexes, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 1, size, size))
    monkeypatch.setattr(inference, "direct_device_compaction_enabled", lambda: True)
    monkeypatch.setattr(inference, "angle_variant_gpu_fastpath", lambda: None)
    monkeypatch.setattr(sweep_proto, "consume_sibling_bins", lambda *args: False)

    def decode(head, proto, image, threshold, **kwargs):
        score = float(head[4, 0])
        if score < threshold:
            return inference.GpuFlattenedRetinaPayload(None, None, 0)
        mask = torch.zeros((size, size))
        mask[int(head[0, 0]), int(head[1, 0])] = 1
        return inference.GpuFlattenedRetinaPayload(mask, mask * score, 1)

    monkeypatch.setattr(inference, "_build_direct_device_compacted_payload", decode)
    source = Source()
    scalar = np.zeros(shape, np.uint8)
    aux = np.zeros((padding_count, size, size), np.uint8)
    total = 0
    for ordinal, result in enumerate(inference._direct_predict_stream(predictor, source, cfg, "batch")):
        total += 1
        spec = source.result_frame_spec(ordinal)
        payload = result._tta_gpu_flattened_payload
        if spec is None:
            assert payload.sweep_fanout_capture is None
            continue
        target, _score, index, affine, count_stats = inference._prediction_accumulation_target(
            spec, view_union_mm=scalar, view_confmap_mm=None,
            azimuthal_padding_union_mm=aux, azimuthal_padding_confmap_mm=None,
            M_out_to_native=matrix, native_w=size,
        )
        mask, _ = inference._warp_flattened_native_planes(
            payload, affine, size, size, size, False,
        )
        target[index] |= mask.numpy().astype(np.uint8)
        if count_stats:
            assert payload.sweep_fanout_capture == (sink, spec.task_index)
            sink.consume_empty(spec.task_index, sink.floor_cent, payload.instance_count, frames=1)
        else:
            assert spec.is_azimuthal_padding and payload.sweep_fanout_capture is None
    assert total == ((count + batch - 1) // batch) * batch
    assert backend.calls == (count + batch - 1) // batch
    receipt = sink.finish()
    assert receipt["status"] == "complete"
    assert receipt["produced_cutoff_frames"] == (count + padding_count) * 3
    manifest = sweep_views.seal_view_family(
        "model", view.name, shape, (20, 50, 90), receipts=[receipt],
    )
    assert manifest["status"] == "ready"
    assert manifest["prediction_counts"][20] == count  # Seam counts remain outside published totals.
    with sweep_views.open_sibling_views("model", view.name, (20, 50, 90), native_shape=shape) as readers:
        for cutoff, reader in readers.readers.items():
            expected = np.zeros(shape, np.uint8)
            expected_scores = np.zeros(shape, np.uint8)
            for ordinal in range(count + padding_count):
                spec = source.result_frame_spec(ordinal)
                y, x = (ordinal // 2) % size, ordinal % size
                x = size - 1 - x if spec.mirror_azimuthal_u else x
                if ordinal >= count:
                    assert aux[spec.azimuthal_padding_ordinal, y, x] == 1
                score = (.3, .6, .95)[ordinal % 3]
                if score >= cutoff / 100:
                    i = (spec.global_destination_index, y, x)
                    expected[i] = 1
                    expected_scores[i] = max(expected_scores[i], round(score * 255))
            for z in range(count):
                np.testing.assert_array_equal(reader.read_mask_plane(z), expected[z])
                np.testing.assert_array_equal(reader.read_score_plane(z), expected_scores[z])


def test_cpu_and_tile_seams_explicitly_retain_scalar_path(monkeypatch, tmp_path):
    journal_environment(monkeypatch, tmp_path)
    view = geometry.ViewInfo(name="test", family="azimuthal", num_slices=2,
                             src_h=4, src_w=4, pad_mode="pad")
    cfg = inference.PredictConfig(4, .2, "cuda:0", "fp32", batch=3)
    for backend, kind in (("openvino", "fullframe"), ("cuda", "tile")):
        task = dict(view=view, kind=kind, sweep_fanout_eligible=True)
        assert native_fanout.open_worker_fanout(
            task, cfg, backend=backend, shape=(2, 4, 4), has_scores=False, padding_count=1,
        ) is None
        assert "seam" in task["_sweep_native_decline_reason"]




def test_range_offset_cannot_turn_synthetic_filler_into_an_azimuthal_observation(monkeypatch, tmp_path):
    journal_environment(monkeypatch, tmp_path)
    view = geometry.ViewInfo(name="range", family="azimuthal", num_slices=4,
                             src_h=4, src_w=4, pad_mode="pad")
    cfg = inference.PredictConfig(4, .2, "cuda:0", "fp32", batch=3)
    frame_shape = (4, 4)
    receipts = []
    for offset, expected_padding in ((0, 0), (2, 1)):
        task = dict(view=view, model_name="model", kind="fullframe", slice_start=offset,
                    sweep_fanout_eligible=True)
        sink = native_fanout.open_worker_fanout(
            task, cfg, backend="cuda", shape=(2, *frame_shape), has_scores=False,
            padding_count=expected_padding,
        )
        for index in range(2):
            sink.consume_empty(index, 20)
            for cutoff in (50, 90):
                sink.consume_empty(index, cutoff)
        spec = geometry.batch_result_frame_spec_for_view(
            view, 2, num_frames=2, batch_size=3, slice_offset=offset,
        )
        if expected_padding:
            assert spec.global_destination_index == 0 and spec.mirror_azimuthal_u
            sink.record_padding_floor(spec)
            for cutoff in (50, 90):
                sink.consume_empty(2, cutoff, padding_spec=spec)
        else:
            assert spec is None
        receipt = sink.finish()
        assert receipt["status"] == "complete"
        receipts.append(receipt)
    decision = sweep_views.seal_view_family("model", view.name, (4, *frame_shape), (20, 50, 90),
                                            receipts=receipts)
    assert decision["status"] == "ready"
    assert decision["prediction_counts"] == {20: 0, 50: 0, 90: 0}
    with sweep_views.open_sibling_views("model", view.name, (20, 50, 90),
                                       native_shape=(4, *frame_shape)) as loaded:
        assert not loaded.readers[50].read_mask_plane(0).any()
