"""Exercise tiled confidence reuse through the CPU worker and scalar tile tail."""

from contextlib import closing, contextmanager
import gzip
from pathlib import Path
from threading import Lock
from traceback import clear_frames
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from XTA import _prediction_cleanup, assembly, confidence_evidence, confidence_tiles, geometry
from XTA import nrrd_compression, outputs, runtime, sweep_views, workers
from XTA.confidence_sweep import _fanout_evidence, _update_fanout_summary
from XTA.inference import PredictConfig
from XTA.interpolation import CTILE_FORMAT, RawBBoxMaskStore, TilePostprocessTask
from XTA.sweep_quota import native_journal_usage
from XTA.sweep_view_schedule import SweepViewSchedule
from XTA.tile_pipeline import IndependentTileSets, analyze_tile_config, consume_tile_files, join_tile_config
from XTA.tta_sweep_branch_layers import scalar_layer_suffix
from XTA.unification.sampling import raster_plan_spawn_spec

from tests.test_openvino_native_fanout import _runner


CUTOFFS = (15, 70, 100)
MODEL = 'fixture'
SHAPE = (4, 8, 12)


@pytest.fixture
def tile_fixture(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '-1')
    ultralytics_dir = tmp_path / 'ultralytics'
    (ultralytics_dir / 'Ultralytics').mkdir(parents=True)
    monkeypatch.setenv('YOLO_CONFIG_DIR', str(ultralytics_dir))
    monkeypatch.setenv('YOLO_TTA_NRRD_GPU_MIRROR_TEE', '0')
    monkeypatch.setenv('YOLO_TTA_LOW_QUALITY_GPU_DOWNBIN', '0')
    monkeypatch.setenv('XTA_YOLO_SWEEP_WORK_DIR', str(tmp_path / 'family'))
    progress = tmp_path / 'progress'
    progress.mkdir()
    monkeypatch.setenv('XTA_YOLO_SWEEP_OUTPUT_ROOT', str(progress))
    monkeypatch.setenv('XTA_YOLO_SWEEP_ID', 'tiny-tile-family')
    monkeypatch.setenv('XTA_YOLO_SWEEP_CUTOFFS_HUNDREDTHS', ','.join(map(str, CUTOFFS)))
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_GIB', '1')
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_VERIFY', '1')
    monkeypatch.delenv('XTA_YOLO_SWEEP_NATIVE_ROLE', raising=False)
    monkeypatch.delenv('XTA_YOLO_SWEEP_DEFER_NATIVE_RETIREMENT', raising=False)
    monkeypatch.setattr(_prediction_cleanup, 'yolo_hole_fill_enabled', lambda: False)
    monkeypatch.setattr(workers, 'yolo_hole_fill_enabled', lambda: False)
    monkeypatch.setattr(nrrd_compression, '_require_nrrd_member_codec',
                        lambda **_: ('zlib', 1, gzip.compress))

    base, = geometry.get_view_infos(*SHAPE, cartesian_views=('transverse',))
    view, = geometry.expand_views_into_tta_variants([base], [0])
    aug = geometry.build_aug_job_for_variant(view, 8)
    config, = geometry.resolve_tile_configs('8:4')
    jobs = geometry.build_tile_jobs_for_aug(view, aug, config, 8)
    assert len(jobs) >= 2
    assert jobs[0].parent_crop[3] > jobs[1].parent_crop[2]

    source = np.full(SHAPE, 255, np.uint8)
    source[1, :4] = 0
    source[2] = 0
    source[3, :, 8:] = 132
    source_path = tmp_path / 'source.dat'
    source.tofile(source_path)
    channel_format = geometry.resolve_channel_format('gray')
    parent_shape = geometry.view_processing_volume_shape(view, 8)

    def build_tasks(branch, *, score_lane=True):
        root = tmp_path / branch
        root.mkdir()
        tasks = []
        for number, job in enumerate(jobs):
            y0, y1, x0, x1 = job.parent_crop
            tasks.append(dict(
                task_id=number, kind='tile', model_name=MODEL, view=view, job=job,
                job_id=job.tile_id, out_size=8, channel_format=channel_format,
                raster_plan_spec=raster_plan_spawn_spec(geometry.build_tile_raster_plan(view, job, channel_format)),
                M_out_to_src=job.M_out_to_src, M_out_to_processing=job.M_out_to_crop,
                processing_shape=(view.num_slices, y1-y0, x1-x0),
                threshold_plane_shape=parent_shape[-2:], parent_crop=job.parent_crop,
                slice_start=0, slice_count=view.num_slices, source_volume_path=str(source_path),
                source_shape=SHAPE, source_dtype='uint8', result_mode='file',
                result_mask_path=str(root / f'{number}.mask.dat'),
                result_conf_path=str(root / f'{number}.scores.dat') if score_lane else None,
                streaming_cleanup_min_conf=0., streaming_cleanup_min_radius=0.,
                sweep_fanout_identity='planned-parent-view-identity',
            ))
        return root, tasks

    original_shape = assembly.final_source_output_shape()
    assembly.set_final_source_output_shape(SHAPE)
    try:
        yield SimpleNamespace(build_tasks=build_tasks, view=view, config=config, parent_shape=parent_shape)
    finally:
        outputs.set_nrrd_layer_sink(None)
        confidence_evidence.configure_confidence_evidence()
        assembly.set_final_source_output_shape(original_shape)


def _branch(monkeypatch, role, cent):
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_ROLE', role)
    monkeypatch.setenv('XTA_YOLO_SWEEP_CUTOFF_HUNDREDTHS', str(cent))


def _predict_config(cent):
    return PredictConfig(imgsz=8, conf=cent / 100., device='cpu', quantize=None, batch=1, input_channels=1)


def _run_scalar(task, cent):
    runner = _runner(batch=1)
    stats = workers.run_prediction_volume_in_openvino_worker(runner, _predict_config(cent), task)
    assert runner.infer_queue.calls == task['slice_count']
    return stats


def _tile_bytes(task):
    return tuple(Path(task[key]).read_bytes() if task[key] else None
                 for key in ('result_mask_path', 'result_conf_path'))


def _detector_counts(stats):
    return stats['prediction_count'], stats['frames_with_predictions']


def _native_confidence(reference):
    if reference is None:
        return None
    scores = np.zeros(reference.storage_shape, np.uint8)
    with reference.native_reader() as reader:
        for z in range(len(scores)):
            for y0, y1, x0, x1, crop in reader.iter_crops(z):
                scores[z, y0:y1, x0:x1] = crop
    return scores.tobytes()


def _nrrd_data(path):
    header, payload = path.read_bytes().split(b'\n\n', 1)
    return header, gzip.decompress(payload)


class _Admission:
    def __init__(self):
        self.active = 0

    @contextmanager
    def reserve(self, size, description):
        assert self.active == 0
        self.active = size
        try:
            yield
        finally:
            self.active = 0


def _tile_tail(root, tasks, fixture, cent, *, parent_ready=False):
    """Drive the same retirement, independent config analysis, join and sink as TTA."""
    view, config, shape = fixture.view, fixture.config, fixture.parent_shape
    key = MODEL, view.name, config.config_id
    ledger = IndependentTileSets({key: [task['job_id'] for task in tasks]})
    confidence_evidence.configure_confidence_evidence(
        root / 'out', enabled=tasks[0]['result_conf_path'] is not None,
        confidence_floor=cent / 100., defer_projection=True,
    )
    mirror = outputs.LowQualityDownbinSpec('0.5', '0p5', .5, (2, 4, 6))
    sink = outputs.NrrdLayerSink(nrrd_dir=root / 'nrrd', stem='case',
        output_shape_tyx=SHAPE, max_workers=1, low_quality_specs=[mirror],
        low_quality_root=root / 'low_quality', run_id='tile-fixture')
    observed = []

    def observe(ref):
        suffix = scalar_layer_suffix(ref, view_token=assembly.view_output_token(view))
        basename = outputs.nrrd_layer_file_basename('case', suffix)
        assert (sink.nrrd_dir / basename).is_file()
        assert (sink.low_quality_root / '0p5' / 'nrrd' / basename).is_file()
        observed.append(ref.key)

    sink.set_layer_publication_observer(observe)
    outputs.set_nrrd_layer_sink(sink)
    try:
        observations = None
        for task in reversed(tasks):
            mask_path = Path(task['result_mask_path'])
            score_path = Path(task['result_conf_path']) if task['result_conf_path'] else None
            job = task['job']

            def cleanup(mask, scores):
                return assembly.postprocess_tile_volume_after_inference(
                    TilePostprocessTask(model_name=MODEL, view_name=view.name, aug_id=view.tta_aug_id,
                        angle_deg=view.tta_angle_deg, config_id=job.config_id, tile_id=job.tile_id,
                        parent_crop=job.parent_crop, tile_mask_mm=mask, tile_confmap_mm=scores,
                        tile_mask_path=mask_path, tile_confmap_path=score_path,
                        processing_shape=task['processing_shape'],
                        threshold_plane_shape=task['threshold_plane_shape']),
                    view=view, min_conf=0., min_radius=0., slice_workers=1, sparse_retire_dir=root,
                )

            result = consume_tile_files(mask_path, score_path, task['processing_shape'], cleanup)
            assert not mask_path.exists()
            assert score_path is None or not score_path.exists()
            observations = ledger.accept(key, task['job_id'], result)
        assert not ledger.incomplete()
        admission = _Admission()
        settings = dict(model_name=MODEL, view=view, config_id=config.config_id, temp_dir=root,
            interpolate=2, interpolation_walk_back=1, interpolation_candidates=1, interpolate_passes=1,
            interpolate_min_radius=0, interpolation_search_angle=30, slice_workers=1,
            interpolation_task_workers=1, nrrd_layers_enabled=True)
        destination = np.zeros(shape, np.uint8)
        destination[2, 0, 0] = 1
        lock = Lock()
        result, handoff = analyze_tile_config(observations, shape=shape,
            staging_dir=root, settings=settings, admission=admission,
            destination=destination if parent_ready else None, destination_lock=lock)
        assert admission.active == 0
        assert not confidence_tiles._RAW
        assert all(not observation.tile_mask_path.exists() for observation in observations)
        if observations:
            assert (handoff is None) == parent_ready
        if handoff is not None:
            join_tile_config(handoff, destination=destination, lock=lock, workers=1)
            assert not handoff.exists()
        sink.wait()
        assert observed == [ref.key for ref in result.nrrd_layers]
        layers = []
        for ref in result.nrrd_layers:
            suffix = scalar_layer_suffix(ref, view_token=assembly.view_output_token(view))
            basename = outputs.nrrd_layer_file_basename('case', suffix)
            native_path = sink.nrrd_dir / basename
            mirror_path = sink.low_quality_root / '0p5' / 'nrrd' / basename
            record = sink.published_layer_record(ref, suffix)
            with closing(RawBBoxMaskStore.open(ref.path, mmap_payload=True)) as store:
                stored = np.stack([store.decode_slice(z) for z in range(store.shape[0])])
            evidence = confidence_evidence.lookup_confidence_evidence(ref)
            layers.append(dict(mask_kind=ref.mask_kind, mask=stored.tobytes(),
                nrrd=_nrrd_data(native_path), mirror=_nrrd_data(mirror_path),
                known_scores=_native_confidence(evidence), native_metadata=record['native'],
                mirror_metadata=record['low_quality']))
        return dict(destination=destination.tobytes(), layers=layers, observed_keys=observed,
                    bridge_voxels=[stats['added_voxels'] for stats in result.interpolation_stats])
    except BaseException as error:
        # The test drains scratch immediately, so release tracebacks borrowing the config mmap.
        clear_frames(error.__traceback__)
        raise
    finally:
        sink.shutdown()
        outputs.set_nrrd_layer_sink(None)
        confidence_evidence.configure_confidence_evidence()
        runtime.wait_for_retired_memmap_unlinks(under=root)


def _schedule(fixture, cent):
    args = SimpleNamespace(augmentation_ratio=1, min_conf=0, min_radius=0,
        enable_2D_hole_fill=[], gpu_batch=1, cpu_batch=1, capture_component_replay=None)
    return SweepViewSchedule(args, cutoff=cent, tiles=[fixture.config], save_options={'nrrd'},
        interpolation=SimpleNamespace(enabled=True, extrapolation_enabled=False), gpu=False, cpu=True)


def test_scalar_fixture_produces_distinct_cutoff_products_and_settles_empty_configuration(tile_fixture):
    results = []
    for cent in CUTOFFS:
        root, tasks = tile_fixture.build_tasks(f'scalar-{cent}')
        counts = [_detector_counts(_run_scalar(task, cent)) for task in tasks]
        result = _tile_tail(root, tasks, tile_fixture, cent)
        results.append((counts, result))
    assert results[0][0] != results[1][0] != results[2][0]
    assert results[0][1]['destination'] != results[1][1]['destination']
    assert results[0][1]['layers'][0]['known_scores'] != results[1][1]['layers'][0]['known_scores']
    assert results[0][1]['layers'][0]['native_metadata']['empty_segment'] is False
    assert results[0][1]['bridge_voxels'][0] > 0
    assert results[0][1]['layers'][1]['mask_kind'] == 'bridge'
    assert results[0][1]['layers'][1]['known_scores'] is None
    assert results[2][1]['observed_keys'] == []
    assert results[2][1]['layers'] == []


def _produce_tile(task, schedule):
    task['sweep_fanout_eligible'] = schedule.tile_task_enabled('produce')
    assert task['sweep_fanout_eligible']
    stats = _run_scalar(task, CUTOFFS[0])
    schedule.observe_tile_task(task, stats)
    return stats


def _consume_tile(task, schedule, cent, *, expect_hydration=True):
    task['sweep_tile_replay'] = schedule.tile_task_enabled('consume')
    assert task['sweep_tile_replay']
    runner = None if expect_hydration else _runner(batch=1)
    stats = workers.run_prediction_volume_in_openvino_worker(runner, _predict_config(cent), task)
    if expect_hydration:
        assert stats.get('sweep_tile_fanout_hydrated') is True
    else:
        assert not stats.get('sweep_tile_fanout_hydrated')
        assert runner.infer_queue.calls == task['slice_count']
    schedule.observe_tile_task(task, stats)
    return stats


def _view_status(task, cent):
    from XTA.sweep_tile_fanout import tile_product

    name, identity = tile_product(task)
    return sweep_views.view_family_status(MODEL, name, cent,
        native_shape=task['processing_shape'], identity=identity)


def _journal_snapshot(root):
    journal = root / 'family' / 'native_fanout'
    files = {path.relative_to(journal): path.read_bytes()
             for filename in ('payload.bin', 'index.bin', 'metadata.json')
             for path in journal.rglob(filename)}
    charged_bytes, _ = native_journal_usage(journal, max_age_seconds=0)
    assert charged_bytes > 0
    assert any(path.name == 'payload.bin' for path in files)
    return charged_bytes, files


def _aggregate_sweep_reports(reports):
    manifest = dict(cutoffs_hundredths=CUTOFFS, upstream_fanout={}, branches=[
        {'upstream_fanout': _fanout_evidence({'confidence_sweep': {'upstream_fanout': report}},
            role=report['role'], target_count=len(CUTOFFS))}
        for report in reports
    ])
    _update_fanout_summary(manifest)
    return manifest['upstream_fanout']


@pytest.mark.parametrize('score_lane', [True, False])
@pytest.mark.parametrize('preallocate_results', [False, True])
def test_tiled_worker_matches_scalar_products_using_one_forward_per_tile_frame(
        tmp_path, monkeypatch, tile_fixture, score_lane, preallocate_results):
    scalar = {}
    for cent in CUTOFFS:
        root, tasks = tile_fixture.build_tasks(f'scalar-{cent}', score_lane=score_lane)
        native = [(_detector_counts(_run_scalar(task, cent)), _tile_bytes(task)) for task in tasks]
        scalar[cent] = native, _tile_tail(root, tasks, tile_fixture, cent)

    _branch(monkeypatch, 'produce', CUTOFFS[0])
    floor_root, floor_tasks = tile_fixture.build_tasks('floor', score_lane=score_lane)
    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        assert not plan.producer
        assert not plan.eager_projection
        native = [(_detector_counts(_produce_tile(task, plan)), _tile_bytes(task)) for task in floor_tasks]
        summary = plan.summary(1)
    assert native == scalar[CUTOFFS[0]][0]
    assert _tile_tail(floor_root, floor_tasks, tile_fixture, CUTOFFS[0]) == scalar[CUTOFFS[0]][1]
    assert summary['work']['forward_calls'] == len(floor_tasks) * SHAPE[0]
    assert summary['produced_tile_tasks'] == len(floor_tasks)
    assert summary['native_tile_frames'] == len(floor_tasks) * SHAPE[0]
    assert summary['stored_native_tile_bytes'] > 0
    assert (summary['produced_views'], summary['consumed_views'], summary['scalar_views']) == (0, 0, 1)
    reports = [summary]

    snapshot = _journal_snapshot(tmp_path)
    assert sum(path.name == 'payload.bin' for path in snapshot[1]) == len(floor_tasks)
    for cent in CUTOFFS[1:]:
        _branch(monkeypatch, 'consume', cent)
        root, tasks = tile_fixture.build_tasks(f'replayed-{cent}', score_lane=score_lane)
        with closing(_schedule(tile_fixture, cent)) as plan:
            native = []
            for task in tasks:
                # A promised replay needs neither the producer's source volume nor an OpenVINO runner.
                task['source_volume_path'] = str(tmp_path / 'nonexistent-source')
                if preallocate_results:
                    task['result_workspace_preallocated'] = True
                    stale = bytes([231]) * int(np.prod(task['processing_shape']))
                    Path(task['result_mask_path']).write_bytes(stale)
                    if score_lane:
                        Path(task['result_conf_path']).write_bytes(stale)
                stats = _consume_tile(task, plan, cent)
                native.append((_detector_counts(stats), _tile_bytes(task)))
            summary = plan.summary(1)
        assert native == scalar[cent][0]
        assert _tile_tail(root, tasks, tile_fixture, cent, parent_ready=score_lane) == scalar[cent][1]
        assert summary['consumed_tile_tasks'] == len(tasks)
        assert summary['scalar_tile_tasks'] == 0
        assert summary['work'].get('forward_calls', 0) == 0
        assert (summary['produced_views'], summary['consumed_views'], summary['scalar_views']) == (0, 0, 1)
        reports.append(summary)
        assert all(_view_status(task, cent) == 'ready' for task in tasks)
        assert _journal_snapshot(tmp_path) == snapshot

    aggregate = _aggregate_sweep_reports(reports)
    assert aggregate['validated'] and aggregate['status'] == 'partial_fallback'
    assert aggregate['produced_tile_tasks'] == len(floor_tasks)
    assert aggregate['consumed_tile_tasks'] == (len(CUTOFFS) - 1) * len(floor_tasks)
    assert aggregate['work']['forward_calls'] == len(floor_tasks) * SHAPE[0]
    assert (aggregate['produced_views'], aggregate['consumed_views'], aggregate['scalar_views']) == (0, 0, 3)


def test_preack_capacity_decline_counts_as_one_scalar_tile_without_poisoning_other_tiles(
        tmp_path, monkeypatch, tile_fixture):
    _branch(monkeypatch, 'produce', CUTOFFS[0])
    _, tasks = tile_fixture.build_tasks('floor')
    first, second = tasks[:2]
    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        with monkeypatch.context() as low_budget:
            low_budget.setenv('XTA_YOLO_SWEEP_NATIVE_GIB', '0')
            first_stats = _produce_tile(first, plan)
        second_stats = _produce_tile(second, plan)
        summary = plan.summary(1)
    assert first_stats['sweep_native_fanout']['status'] == 'unsupported'
    assert second_stats['sweep_native_fanout']['status'] == 'complete'
    assert summary['produced_tile_tasks'] == summary['scalar_tile_tasks'] == 1
    assert sum(summary['tile_fallbacks'].values()) == 1
    assert summary['produced_views'] == 0
    assert summary['scalar_views'] == 1
    assert _view_status(first, CUTOFFS[1]) == 'fallback'
    assert _view_status(second, CUTOFFS[1]) == 'ready'

    _branch(monkeypatch, 'consume', CUTOFFS[1])
    _, sibling_tasks = tile_fixture.build_tasks('sibling')
    with closing(_schedule(tile_fixture, CUTOFFS[1])) as plan:
        _consume_tile(sibling_tasks[0], plan, CUTOFFS[1], expect_hydration=False)
        _consume_tile(sibling_tasks[1], plan, CUTOFFS[1])
        summary = plan.summary(1)
    assert summary['consumed_tile_tasks'] == summary['scalar_tile_tasks'] == 1
    assert sum(summary['tile_fallbacks'].values()) == 1
    assert len(list((tmp_path / 'family' / 'native_fanout').rglob('payload.bin'))) == 1


def test_missing_acknowledged_tile_payload_fails_before_inference_or_success_observation(
        tmp_path, monkeypatch, tile_fixture):
    _branch(monkeypatch, 'produce', CUTOFFS[0])
    _, tasks = tile_fixture.build_tasks('floor')
    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        _produce_tile(tasks[0], plan)
    journal = tmp_path / 'family' / 'native_fanout'
    payload, = journal.rglob('payload.bin')
    payload.unlink()

    _branch(monkeypatch, 'consume', CUTOFFS[1])
    _, tasks = tile_fixture.build_tasks('sibling')
    with closing(_schedule(tile_fixture, CUTOFFS[1])) as plan:
        with pytest.raises(sweep_views.SweepViewIntegrityError):
            _consume_tile(tasks[0], plan, CUTOFFS[1])
        summary = plan.summary(1)
    assert summary['consumed_tile_tasks'] == 0
    assert summary['scalar_tile_tasks'] == 0
    assert not summary['tile_fallbacks']
    assert list(journal.rglob('index.bin'))
    assert not Path(tasks[0]['result_mask_path']).exists()
    assert not Path(tasks[0]['result_conf_path']).exists()


def test_failed_final_hydration_retires_only_its_owned_files_and_keeps_journal_charges(
        tmp_path, monkeypatch, tile_fixture):
    _branch(monkeypatch, 'produce', CUTOFFS[0])
    _, tasks = tile_fixture.build_tasks('floor')
    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        for task in tasks:
            _produce_tile(task, plan)
    snapshot = _journal_snapshot(tmp_path)

    failure = OSError('synthetic result write failure while hydrating a native tile')

    def interrupt_write(model, name, cutoff, mask, scores, **kwargs):
        borrowed = scores[:, :1, :1]
        borrowed[...] = 72
        mask[:, :1, :1] = 1
        raise failure

    _branch(monkeypatch, 'consume', CUTOFFS[-1])
    _, tasks = tile_fixture.build_tasks('sibling')
    first, second = tasks[:2]
    with closing(_schedule(tile_fixture, CUTOFFS[-1])) as plan:
        _consume_tile(first, plan, CUTOFFS[-1])
        first_result = _tile_bytes(first)
        with monkeypatch.context() as patch:
            patch.setattr(sweep_views, 'hydrate', interrupt_write)
            with pytest.raises(OSError) as error:
                _consume_tile(second, plan, CUTOFFS[-1])
            assert error.value is failure
        assert plan.summary(1)['consumed_tile_tasks'] == 1
        assert _tile_bytes(first) == first_result
        assert not Path(second['result_mask_path']).exists()
        assert not Path(second['result_conf_path']).exists()
        assert _journal_snapshot(tmp_path) == snapshot
        _consume_tile(second, plan, CUTOFFS[-1])
        assert plan.summary(1)['consumed_tile_tasks'] == 2
    assert all(_view_status(task, CUTOFFS[-1]) == 'ready' for task in tasks)
    assert _journal_snapshot(tmp_path) == snapshot


def test_failed_ctile_analysis_after_last_replay_keeps_every_journal_retryable(
        tmp_path, monkeypatch, tile_fixture):
    cent = 70  # Retains a real CTILE and SDF bridge at the final cutoff.
    monkeypatch.setenv('XTA_YOLO_SWEEP_CUTOFFS_HUNDREDTHS', '15,55,70')
    root, tasks = tile_fixture.build_tasks('scalar')
    for task in tasks:
        _run_scalar(task, cent)
    expected = _tile_tail(root, tasks, tile_fixture, cent)
    assert expected['bridge_voxels'][0] > 0

    _branch(monkeypatch, 'produce', CUTOFFS[0])
    _, tasks = tile_fixture.build_tasks('floor')
    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        for task in tasks:
            _produce_tile(task, plan)
    snapshot = _journal_snapshot(tmp_path)

    _branch(monkeypatch, 'consume', cent)
    root, tasks = tile_fixture.build_tasks('failure')
    with closing(_schedule(tile_fixture, cent)) as plan:
        for task in tasks:
            _consume_tile(task, plan, cent)
        assert plan.summary(1)['consumed_tile_tasks'] == len(tasks)

    failure = OSError('injected CTILE decode failure after successful worker replay')
    decode = RawBBoxMaskStore.decode_slice_crop
    decoded = []

    def fail_ctile(store, *args, **kwargs):
        crop = decode(store, *args, **kwargs)
        if store.meta['format'] == CTILE_FORMAT and crop is not None:
            decoded.append(store.shape)
            raise failure
        return crop

    with monkeypatch.context() as patch:
        patch.setattr(RawBBoxMaskStore, 'decode_slice_crop', fail_ctile)
        with pytest.raises(OSError) as error:
            _tile_tail(root, tasks, tile_fixture, cent)
        assert error.value is failure
    assert decoded
    assert not list(root.rglob('*.ctile'))
    assert not confidence_tiles._RAW
    assert all(_view_status(task, cent) == 'ready' for task in tasks)
    assert _journal_snapshot(tmp_path) == snapshot

    root, tasks = tile_fixture.build_tasks('retry')
    with closing(_schedule(tile_fixture, cent)) as plan:
        for task in tasks:
            _consume_tile(task, plan, cent)
    assert _tile_tail(root, tasks, tile_fixture, cent) == expected
    assert _journal_snapshot(tmp_path) == snapshot


def test_payload_open_failure_releases_only_its_constructor_quota(tmp_path, monkeypatch, tile_fixture):
    from XTA.sweep_tile_fanout import tile_product

    _branch(monkeypatch, 'produce', CUTOFFS[0])
    _, tasks = tile_fixture.build_tasks('floor')
    first, second = tasks[:2]
    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        _produce_tile(first, plan)
    snapshot = _journal_snapshot(tmp_path)
    journal = tmp_path / 'family' / 'native_fanout'
    ranges = journal / 'ranges'
    prior_stages = set(ranges.iterdir())
    failure = OSError('injected failure opening a new funded tile payload')
    original_open = Path.open
    charged_at_failure = []

    def fail_open(path, mode='r', *args, **kwargs):
        if mode == 'wb' and path.name == 'payload.bin' and path.parent.parent == ranges:
            assert path.parent not in prior_stages
            charged_at_failure.append(native_journal_usage(journal, max_age_seconds=0)[0])
            raise failure
        return original_open(path, mode, *args, **kwargs)

    def start_writer(task):
        name, identity = tile_product(task)
        return sweep_views.begin_task_fanout(task, _predict_config(CUTOFFS[0]),
            backend='openvino_cpu', expected_frames=task['slice_count'],
            native_shape=task['processing_shape'], identity=identity,
            product_name=name, scalar_owned_cutoff=CUTOFFS[0])

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', fail_open)
        with pytest.raises(OSError) as caught:
            start_writer(second)
        assert caught.value is failure
    charged, = charged_at_failure
    assert charged > snapshot[0]
    assert set(ranges.iterdir()) == prior_stages
    assert _journal_snapshot(tmp_path) == snapshot
    assert _view_status(first, CUTOFFS[1]) == 'ready'

    # The replacement fits only if the abandoned constructor returned its full reservation.
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_GIB', str(charged / 1024**3))
    writer = start_writer(second)
    try:
        assert (writer.path / 'payload.bin').is_file()
        assert native_journal_usage(journal, max_age_seconds=0) == (charged, charged)
    finally:
        writer.abort('test released replacement')


def test_partial_native_crop_write_falls_back_only_for_that_tile(tmp_path, monkeypatch, tile_fixture):
    controls = {}
    for cent in CUTOFFS[:2]:
        _, tasks = tile_fixture.build_tasks(f'scalar-{cent}')
        controls[cent] = [(_detector_counts(_run_scalar(task, cent)), _tile_bytes(task)) for task in tasks[:2]]

    _branch(monkeypatch, 'produce', CUTOFFS[0])
    _, tasks = tile_fixture.build_tasks('floor')
    first, second = tasks[:2]
    append_crop = sweep_views.NativeTaskFanoutWriter._append_crop
    written = []
    failure = OSError('injected failure after writing the second native tile crop')

    def fail_after_append(writer, row, values, scores, *bounds):
        append_crop(writer, row, values, scores, *bounds)
        if row['state'] == 2:
            writer._stream.flush()
            written.append((writer.path, (writer.path / 'payload.bin').stat().st_size))
            if len(written) == 2:
                raise failure

    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        with monkeypatch.context() as patch:
            patch.setattr(sweep_views.NativeTaskFanoutWriter, '_append_crop', fail_after_append)
            first_stats = _produce_tile(first, plan)
        second_stats = _produce_tile(second, plan)
        summary = plan.summary(1)
    (failed_range, first_bytes), (_, second_bytes) = written[:2]
    assert 0 < first_bytes < second_bytes
    assert all(path == failed_range for path, _ in written)
    assert not (failed_range / 'payload.bin').exists()
    assert not (failed_range / 'index.bin').exists()
    assert str(failure) in first_stats['sweep_native_fanout']['reason']
    assert second_stats['sweep_native_fanout']['status'] == 'complete'
    assert summary['produced_tile_tasks'] == summary['scalar_tile_tasks'] == 1
    assert sum(summary['tile_fallbacks'].values()) == 1
    assert [_detector_counts(first_stats), _detector_counts(second_stats)] == [
        counts for counts, _ in controls[CUTOFFS[0]]]
    assert [_tile_bytes(first), _tile_bytes(second)] == [data for _, data in controls[CUTOFFS[0]]]
    assert _view_status(first, CUTOFFS[1]) == 'fallback'
    assert _view_status(second, CUTOFFS[1]) == 'ready'

    cent = CUTOFFS[1]
    _branch(monkeypatch, 'consume', cent)
    _, tasks = tile_fixture.build_tasks('sibling')
    with closing(_schedule(tile_fixture, cent)) as plan:
        for number, task in enumerate(tasks[:2]):
            stats = _consume_tile(task, plan, cent, expect_hydration=number == 1)
            assert (_detector_counts(stats), _tile_bytes(task)) == controls[cent][number]
        assert plan.summary(1)['consumed_tile_tasks'] == plan.summary(1)['scalar_tile_tasks'] == 1


def test_real_openvino_cpu_tile_forward_is_shared_and_replay_is_exact(tmp_path, monkeypatch, tile_fixture):
    ov = pytest.importorskip('openvino')
    from openvino import opset13 as ops

    inputs = ops.parameter([1, 1, 8, 8], np.float32, name='images')
    head = np.zeros((1, 6, 10), np.float32)
    head[0, :, 0] = [2, 4, 4, 8, .4, 1]
    head[0, :, 1] = [6, 4, 4, 8, .9, 1]
    model = ov.Model([ops.constant(head), ops.subtract(inputs, ops.constant(np.float32(.5)))],
                     [inputs], 'tile_fanout_fixture')
    model_path = tmp_path / 'detector.xml'
    ov.save_model(model, model_path)
    runner = workers._OpenVinoCpuSegmenter(str(model_path), imgsz=8, batch=1, input_channels=1,
        requested_precision='fp32', inference_threads=1, physical_cores=1, streams=1, infer_requests=2)
    queue = mock.Mock(wraps=runner.infer_queue)
    runner.infer_queue = queue

    expected = {}
    for cent in CUTOFFS:
        _, tasks = tile_fixture.build_tasks(f'scalar-{cent}')
        task = tasks[0]
        stats = workers.run_prediction_volume_in_openvino_worker(runner, _predict_config(cent), task)
        expected[cent] = _detector_counts(stats), _tile_bytes(task)
    assert queue.start_async.call_count == len(CUTOFFS) * SHAPE[0]
    queue.reset_mock()

    _branch(monkeypatch, 'produce', CUTOFFS[0])
    _, tasks = tile_fixture.build_tasks('floor')
    task = tasks[0]
    with closing(_schedule(tile_fixture, CUTOFFS[0])) as plan:
        task['sweep_fanout_eligible'] = plan.tile_task_enabled('produce')
        stats = workers.run_prediction_volume_in_openvino_worker(runner, _predict_config(CUTOFFS[0]), task)
        plan.observe_tile_task(task, stats)
        assert plan.summary(1)['work']['forward_calls'] == queue.start_async.call_count == SHAPE[0]
    assert (_detector_counts(stats), _tile_bytes(task)) == expected[CUTOFFS[0]]

    for cent in CUTOFFS[1:]:
        _branch(monkeypatch, 'consume', cent)
        _, tasks = tile_fixture.build_tasks(f'replayed-{cent}')
        with closing(_schedule(tile_fixture, cent)) as plan:
            stats = _consume_tile(tasks[0], plan, cent)
        assert (_detector_counts(stats), _tile_bytes(tasks[0])) == expected[cent]
