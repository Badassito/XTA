"""Qualify tiled native journals on CUDA when run under the experiment GPU lock."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from XTA import backprojection, geometry, inference, sweep_views
from XTA.native_fanout import open_worker_fanout
from XTA.sweep_tile_fanout import hydrate_worker_tile, seal_tile_task, tile_product
from XTA.unification.sampling import raster_plan_spawn_spec


pytestmark = pytest.mark.skipif(
    os.environ.get('XTA_QUALIFY_GPU_TILED_NATIVE_FANOUT') != '1',
    reason='explicit GPU qualification under the experiment lock',
)

SCHEDULES = ((20, 30, 60, 75, 95), (20, 30, 45, 60, 65, 75, 95))
OUT_SIZE = 64
SOURCE_SHAPE = (2, 48, 56)


def _tile_descriptor(root):
    base, = geometry.get_view_infos(*SOURCE_SHAPE, cartesian_views=('transverse',))
    view, = geometry.expand_views_into_tta_variants([base], [37])
    config, = geometry.resolve_tile_configs('48:32')
    aug = geometry.build_aug_job_for_variant(view, OUT_SIZE)
    job = geometry.build_tile_jobs_for_aug(view, aug, config, OUT_SIZE)[0]
    y0, y1, x0, x1 = job.parent_crop
    channel_format = geometry.resolve_channel_format('gray')
    plan = geometry.build_tile_raster_plan(view, job, channel_format)
    return dict(kind='tile', model_name='qualified-detector', view=view, job=job,
        job_id=job.tile_id, parent_crop=job.parent_crop, slice_start=0, slice_count=view.num_slices,
        processing_shape=(view.num_slices, y1-y0, x1-x0),
        threshold_plane_shape=geometry.view_processing_volume_shape(view, OUT_SIZE)[-2:],
        M_out_to_processing=job.M_out_to_crop, out_size=OUT_SIZE,
        raster_plan_spec=raster_plan_spawn_spec(plan), sweep_fanout_eligible=True,
        sweep_fanout_identity='rotated-crop-qualification', result_mode='file',
        result_mask_path=str(root / 'floor.mask.dat'), result_conf_path=str(root / 'floor.score.dat'))


def _gpu_heads(torch, dtype, affine):
    head = torch.zeros((37, 3), dtype=dtype, device='cuda')
    boxes = ((6., 6., 6., 6.), (30., 26., 16., 16.), (36., 36., 14., 14.))
    head[:4] = torch.tensor(boxes, dtype=dtype, device=head.device).T
    head[4] = torch.tensor((.94, .36, .69), dtype=dtype, device=head.device)
    head[5] = 1.
    proto = torch.ones((32, 16, 16), dtype=dtype, device=head.device)
    image = torch.zeros((1, 1, OUT_SIZE, OUT_SIZE), dtype=dtype, device=head.device)
    blank = head.clone()
    blank[4].zero_()
    corners = np.array([[x, y, 1.] for x in (3, 9) for y in (3, 9)]).T
    assert np.max((affine @ corners)[1]) < -2.  # The highest-scoring detection misses this crop.
    assert abs(float(affine[1, 0])) > .1
    return (head, blank), proto, image


def _process_cutoff(torch, heads, proto, image, cutoff, shape, matrix, *, device_counts, sink=None):
    mask = np.zeros(shape, np.uint8)
    scores = np.zeros_like(mask)
    destination = (inference._DeviceUnionAccumulator(
        torch, heads[0].device, *shape, want_conf=True) if device_counts else None)
    predictions = frames = 0
    for z, head in enumerate(heads):
        payload = inference._build_direct_device_compacted_payload(head, proto, image, cutoff / 100.)
        assert payload is not None and payload.conf_gpu is not None
        if sink is not None:
            payload.sweep_fanout_capture = sink, z
        n, present = inference._process_gpu_flattened_prediction_frame(
            z, payload, OUT_SIZE, mask, scores, matrix, *shape[1:], device_union=destination)
        predictions += n
        frames += present
        if sink is not None:
            assert inference._direct_native_fanout_siblings(sink, z, head, proto, image)
    if destination is not None:
        n, present = destination.take_device_prediction_stats()
        predictions += n
        frames += present
        mask = destination.union_dev.cpu().numpy()
        scores = destination.conf_dev.cpu().numpy()
    return mask.tobytes(), scores.tobytes(), predictions, frames


def _configure_family(monkeypatch, root, cutoffs):
    monkeypatch.setenv('XTA_YOLO_SWEEP_ID', 'cuda-rotated-tile-qualification')
    monkeypatch.setenv('XTA_YOLO_SWEEP_WORK_DIR', str(root / 'family'))
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_GIB', '1')
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_VERIFY', '1')
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_ROLE', 'produce')
    monkeypatch.setenv('XTA_YOLO_SWEEP_CUTOFFS_HUNDREDTHS', ','.join(map(str, cutoffs)))
    monkeypatch.setenv('XTA_YOLO_SWEEP_CUTOFF_HUNDREDTHS', str(cutoffs[0]))


def _assert_journal_outputs(monkeypatch, root, task, stats, cutoffs, expected):
    name, identity = tile_product(task)
    assert stats['sweep_native_fanout']['status'] == 'complete'
    assert seal_tile_task(task, stats, cutoffs)['status'] == 'ready'
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_ROLE', 'consume')
    for cutoff in cutoffs[1:]:
        monkeypatch.setenv('XTA_YOLO_SWEEP_CUTOFF_HUNDREDTHS', str(cutoff))
        mask_path = root / f'{cutoff}.mask.dat'
        score_path = root / f'{cutoff}.score.dat'
        consumer = dict(task, sweep_tile_replay=True, result_mask_path=str(mask_path),
                        result_conf_path=str(score_path))
        replay = hydrate_worker_tile(consumer)
        assert replay['sweep_tile_fanout_hydrated']
        assert (mask_path.read_bytes(), score_path.read_bytes(), replay['prediction_count'],
                replay['frames_with_predictions']) == expected[cutoff]
    assert sweep_views.view_family_status(task['model_name'], name, cutoffs[-1],
        native_shape=task['processing_shape'], identity=identity) == 'ready'


@pytest.mark.parametrize('dtype_name', ('float16', 'float32'))
@pytest.mark.parametrize('device_counts', (False, True), ids=('host-counts', 'device-union'))
@pytest.mark.parametrize('cutoffs', SCHEDULES, ids=('four-siblings', 'six-siblings'))
def test_cuda_direct_tiled_journal_matches_independent_scalar(
        tmp_path, monkeypatch, dtype_name, device_counts, cutoffs):
    torch = pytest.importorskip('torch')
    assert torch.cuda.is_available(), 'CUDA requested for qualification'
    assert inference._resident_mask_kernels() is not None
    monkeypatch.setattr(inference, '_GPU_FLATTEN_TRACK_CONF', True)
    monkeypatch.setattr(inference, 'angle_variant_gpu_fastpath', lambda: None)
    _configure_family(monkeypatch, tmp_path, cutoffs)
    task = _tile_descriptor(tmp_path)
    shape, matrix = task['processing_shape'], task['M_out_to_processing']
    cfg = inference.PredictConfig(imgsz=OUT_SIZE, conf=cutoffs[0] / 100.,
        device='cuda:0', quantize=dtype_name, batch=1, input_channels=1)
    with torch.inference_mode():
        heads, proto, image = _gpu_heads(torch, getattr(torch, dtype_name), matrix)
        expected = {cutoff: _process_cutoff(torch, heads, proto, image, cutoff, shape, matrix,
                                          device_counts=device_counts) for cutoff in cutoffs}
        assert any(expected[30][0]) and any(expected[30][1])
        assert any(expected[60][0]) and expected[30][:2] != expected[60][:2]
        assert not any(expected[75][0]) and not any(expected[75][1])
        assert expected[75][2:] == (1, int(device_counts))
        assert expected[95][2:] == (0, 0)
        sink = open_worker_fanout(task, cfg, backend='cuda', shape=shape, has_scores=True)
        assert sink is not None
        sink.configure_warp(OUT_SIZE, matrix, shape[1:])
        sink.device_counts = device_counts
        try:
            floor = _process_cutoff(torch, heads, proto, image, cutoffs[0], shape, matrix,
                                    device_counts=device_counts, sink=sink)
            assert floor == expected[cutoffs[0]]
            stats = {'sweep_native_fanout': sink.finish()}
        except BaseException:
            sink.abort('qualification failed')
            raise
    counters = stats['sweep_native_fanout']['counters']
    assert stats['sweep_native_fanout']['status'] == 'complete'
    assert counters['scalar_owned_floor_frames'] == shape[0]
    if len(cutoffs) == 7:
        assert counters['anchors_once'] == 3 and counters['active_bins'] == 3
    else:
        assert 'active_bins' not in counters
    _assert_journal_outputs(monkeypatch, tmp_path, task, stats, cutoffs, expected)


@pytest.mark.parametrize('dtype_name', ('float16', 'float32'))
def test_cuda_ring_tiled_journal_counts_off_crop_prediction(tmp_path, monkeypatch, dtype_name):
    torch = pytest.importorskip('torch')
    assert torch.cuda.is_available(), 'CUDA requested for qualification'
    kernels = inference._resident_mask_kernels()
    assert kernels is not None
    cutoffs = SCHEDULES[1]
    _configure_family(monkeypatch, tmp_path, cutoffs)
    task = _tile_descriptor(tmp_path)
    shape, matrix = task['processing_shape'], task['M_out_to_processing']
    cfg = inference.PredictConfig(imgsz=OUT_SIZE, conf=cutoffs[0] / 100.,
        device='cuda:0', quantize=dtype_name, batch=1, input_channels=1)
    with torch.inference_mode():
        heads, proto, _ = _gpu_heads(torch, getattr(torch, dtype_name), matrix)
        ex = object.__new__(backprojection._ResidentTensorRTRingExecutor)
        ex.torch, ex.kernels, ex.post_policy = torch, kernels, 'native_mask'
        ex.native_h, ex.native_w = shape[1:]
        ex.out_size = OUT_SIZE
        ex.track_conf, ex.retain_confidence = True, False
        ex.collect_slice_bboxes = ex.dynamic_unit_descriptors = False
        ex.proto_hole_radius, ex.proto_hole_treatment_active = 1, False
        ex.default_descriptor = inference.ResidentRingUnitDescriptor(0, 0, *shape[1:], matrix)
        ex.identity_native_warp, ex.native_to_out = ex._descriptor_warp(ex.default_descriptor)
        units = []
        for z, head in enumerate(heads):
            desc = inference.ResidentRingUnitDescriptor(z, z, *shape[1:], matrix)
            slot = SimpleNamespace(head=head[None], proto=proto[None], post_stream=torch.cuda.Stream(),
                slot_id=z, post_valid=False, infer_valid=False, post_graph=None,
                infer_done=torch.cuda.Event(), post_done=torch.cuda.Event())
            ex._allocate_post_buffers(slot)
            ex._set_slot_unit_descriptor(slot, desc)
            slot.infer_done.record(torch.cuda.current_stream())
            units.append((desc, slot))

        expected = {}
        for cutoff in cutoffs:
            ex.confidence_threshold = cutoff / 100.
            masks, scores, counts = [], [], []
            for _, slot in units:
                with torch.cuda.stream(slot.post_stream):
                    slot.post_stream.wait_event(slot.infer_done)
                    ex._launch_post(slot)
                slot.post_stream.synchronize()
                masks.append(slot.native_union.cpu().numpy().tobytes())
                scores.append(slot.native_conf.cpu().numpy().tobytes())
                counts.append(int(slot.compact_count.item()))
            expected[cutoff] = b''.join(masks), b''.join(scores), sum(counts), sum(n > 0 for n in counts)
        assert any(expected[30][0]) and any(expected[60][0])
        assert expected[30][:2] != expected[60][:2]
        assert not any(expected[75][0]) and not any(expected[75][1])
        assert expected[75][2:] == (1, 1)
        assert expected[95][2:] == (0, 0)

        sink = open_worker_fanout(task, cfg, backend='cuda', shape=shape, has_scores=True)
        assert sink is not None
        sink.configure_warp(OUT_SIZE, matrix, shape[1:])
        destination = inference._DeviceUnionAccumulator(torch, heads[0].device, *shape, want_conf=True)
        ex.confidence_threshold = cfg.conf
        try:
            for desc, slot in units:
                ex.enqueue_postprocess(slot, descriptor=desc, device_union=destination,
                    frame_counts_dev=destination.prediction_counts_dev, native_fanout=sink)
            counts = destination.take_device_prediction_stats()
            floor = (destination.union_dev.cpu().numpy().tobytes(),
                     destination.conf_dev.cpu().numpy().tobytes(), *counts)
            assert floor == expected[cutoffs[0]]
            stats = {'sweep_native_fanout': sink.finish()}
        except BaseException:
            sink.abort('qualification failed')
            raise
    assert stats['sweep_native_fanout']['counters']['scalar_owned_floor_frames'] == shape[0]
    _assert_journal_outputs(monkeypatch, tmp_path, task, stats, cutoffs, expected)
