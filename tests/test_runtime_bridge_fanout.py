"""The composed TensorRT runtime forwards and publishes each real lane exactly once."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from XTA import backprojection, batched_resident_trt, geometry, inference, retina_cuda, sweep_proto


@pytest.mark.parametrize(
    "family,count,total,offset,batch,minimum,execution,padding",
    [
        ("orthogonal", 4, 10, 3, 3, 1, [3, 1], []),
        ("orthogonal", 4, 10, 3, 3, 3, [3, 3], []),
        ("azimuthal", 1, 2, 1, 8, 1, [8],
         [(1, 0, 0, True), (2, 1, 1, True), (3, 2, 0, False), (4, 3, 1, False),
          (5, 4, 0, True), (6, 5, 1, True), (7, 6, 0, False)]),
    ],
)
def test_combined_forward_retina_and_fanout_keep_destination_ownership(
    monkeypatch, family, count, total, offset, batch, minimum, execution, padding,
):
    torch = pytest.importorskip("torch")
    view = geometry.ViewInfo("combined", total, 4, 4, "clamp", family=family)

    def point(marker):
        return divmod(marker, 4)

    def owner(spec):
        # Expected tuples above are hand-computed from the task range. Do not
        # use the production geometry resolver to duplicate their derivation.
        return (spec.result_index, spec.azimuthal_padding_ordinal,
                spec.global_destination_index, spec.mirror_azimuthal_u)

    class Fanout:
        floor_cent = 20
        cutoffs = (50, 80)
        expected_frames = count

        def __init__(self):
            self.work = Counter()
            self.floor_padding = []
            self.siblings = []

        def record_detector_work(self, **deltas):
            self.work.update(deltas)

        def record_padding_floor(self, spec):
            self.floor_padding.append(owner(spec))

        def consume_result(self, index, cutoff, payload, *, padding_spec=None):
            marker, = payload.union_gpu.nonzero(as_tuple=False).tolist()
            self.siblings.append((index, cutoff, marker, None if padding_spec is None else owner(padding_spec)))

        def disable(self, reason):
            pytest.fail(reason)

    sink = Fanout()

    class Source:
        nf = count
        bs = batch
        slice_offset = offset
        _tta_announce_prediction = False
        _xta_native_fanout = sink

        def __init__(self):
            self.view = view
            self.azimuthal_padding_count = geometry.azimuthal_batch_padding_count(
                view, count, batch, slice_offset=offset,
            )

        def __iter__(self):
            for first in range(0, count, batch):
                # The ordinary final batch includes distinguishable dummy
                # rows. A true Azimuthal seam uses every ordinal in the batch.
                markers = torch.arange(first, first + batch, dtype=torch.float32)
                images = markers.reshape(-1, 1, 1, 1).expand(-1, 1, 4, 4)
                yield (), images, ()

        def result_frame_spec(self, index):
            return geometry.batch_result_frame_spec_for_view(
                view, index, num_frames=count, batch_size=batch, slice_offset=offset,
            )

    class FakeTensorRTExecutor:
        infer_graph_count = 0
        device = "fake"
        active = False

        def __init__(self):
            self.plan = batched_resident_trt._BindingPlan(
                "images", ("head", "proto"), (batch, 1, 4, 4), minimum, True,
            )
            self.submitted = []
            self.reads = []
            self.slots = tuple(SimpleNamespace(
                slot_index=i, infer_done=i, read_pending=False,
                read_done=SimpleNamespace(record=lambda _stream, i=i: self.reads.append(i)),
            ) for i in range(2))
            self.torch = SimpleNamespace(cuda=SimpleNamespace(
                current_stream=lambda _device: SimpleNamespace(wait_event=lambda _event: None),
            ))

        def submit(self, slot, prepare, rows):
            self.submitted.append(rows)
            data = prepare()[:rows]
            markers = data[:, 0, 0, 0]
            head = torch.zeros((rows, 6, 1))
            head[:, 0, 0] = markers
            head[:, 4, 0] = .95
            proto = markers.reshape(rows, 1, 1, 1).clone()
            slot.outputs = (head, proto)
            return data

    class Backend:
        names = {0: "foreground"}

        def __call__(self, _images):
            pytest.fail("The direct loop forwarded a second time")

    batch_decodes = []

    def mask(marker):
        result = torch.zeros((4, 4), dtype=torch.uint8)
        result[point(marker)] = 1
        return result

    def decode_batch(head, proto, _image_hw, _crop, threshold, **_):
        markers = head[:, 0, 0].to(torch.int64).tolist()
        assert markers == proto[:, 0, 0, 0].to(torch.int64).tolist()
        assert threshold == .2
        batch_decodes.append(markers)
        return torch.stack([mask(marker) for marker in markers]), None, torch.ones(len(markers), dtype=torch.int32), object()

    def decode_one(head, proto, _im, threshold, **_):
        marker = int(head[0, 0])
        assert int(proto[0, 0, 0]) == marker
        assert threshold in (.2, .5, .8)
        return inference.GpuFlattenedRetinaPayload(mask(marker), None, 1)

    executor = FakeTensorRTExecutor()
    source = Source()
    monkeypatch.setattr(batched_resident_trt, "try_batched_resident_trt", lambda *_: executor)
    monkeypatch.setattr(backprojection, "_trt_engine_from_autobackend", lambda _: object())
    # Mock only the CUDA engine and decode boundaries; the real bridge output
    # iterator, batched Retina adapter, direct prediction and fanout all run.
    monkeypatch.setattr(retina_cuda, "decode_retina_batch", decode_batch)
    monkeypatch.setattr(inference, "_build_direct_device_compacted_payload", decode_one)
    monkeypatch.setattr(inference, "direct_device_compaction_enabled", lambda: True)
    monkeypatch.setattr(inference, "angle_variant_gpu_fastpath", lambda: None)
    monkeypatch.setattr(sweep_proto, "consume_sibling_bins", lambda *_: False)
    monkeypatch.setenv("YOLO_TTA_BATCHED_RETINA", "1")

    cfg = inference.PredictConfig(4, .2, "cuda:0", None, batch=batch)
    predictor = SimpleNamespace(model=Backend(), preprocess=lambda images: images)
    yielded = list(inference._direct_predict_stream(predictor, source, cfg, "combined test"))
    assert executor.submitted == execution
    assert len(executor.reads) == len(execution)
    assert sink.work["forward_calls"] == sink.work["render_batches"] == len(execution)
    assert sink.work["rendered_frames"] == len(execution) * batch
    expected_work = {
        "forwards": len(execution), "observations": count + len(padding),
        "executed_rows": sum(execution), "wrapped_seam_rows": len(padding),
    }
    assert all(source._tta_batched_trt_forward_stats[name] == value
               for name, value in expected_work.items())
    assert batch_decodes == [list(range(8)) if padding else [0, 1, 2]]
    assert len(yielded) == count + len(padding)
    for ordinal, result in enumerate(yielded):
        payload = result._tta_gpu_flattened_payload
        assert payload.union_gpu.nonzero(as_tuple=False).tolist() == [list(point(ordinal))]
        assert payload.sweep_fanout_capture == ((sink, ordinal) if ordinal < count else None)
    assert sink.floor_padding == padding

    expected = []
    for ordinal in range(count + len(padding)):
        metadata = None if ordinal < count else padding[ordinal - count]
        for cutoff in (50, 80):
            expected.append((ordinal, cutoff, list(point(ordinal)), metadata))
    assert sink.siblings == expected
