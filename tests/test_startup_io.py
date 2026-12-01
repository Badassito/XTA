"""Startup discovery overlaps independent reads without crossing execution gates."""

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from XTA import startup_io


def _source(tmp_path):
    path = tmp_path / 'source.mkv'
    path.write_bytes(b'original video')
    return path


def _threads():
    return [thread for thread in threading.enumerate()
            if thread.name.startswith('tta-startup-identity')]


def test_probe_overlaps_identity_but_execution_waits_for_join(tmp_path):
    source = _source(tmp_path)
    capture_started = threading.Event()
    probe_completed = threading.Event()
    release_capture = threading.Event()
    events = []
    info = dict(width=3064, height=3023, fps=30., num_frames=1930)

    def capture():
        capture_started.set()
        assert release_capture.wait(5)
        events.append('identity_done')
        return dict(source=startup_io._file_identity(source), models={})

    def probe(path):
        assert path == source
        assert events == ['in_progress']
        assert capture_started.wait(5)
        events.append('probe_done')
        probe_completed.set()
        return info

    def start_processing():
        result = startup_io.capture_and_probe_tta_startup(
            input_path=source, capture_identities=capture, probe=probe,
            invalidate_manifest=lambda: events.append('in_progress'))
        events.append('processing')
        return result

    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(start_processing)
        try:
            assert probe_completed.wait(5)
            assert not future.done()
            assert events == ['in_progress', 'probe_done']
        finally:
            release_capture.set()
        identities, result = future.result(timeout=5)
    assert result is info
    assert identities['source'] == startup_io._file_identity(source)
    assert events == ['in_progress', 'probe_done', 'identity_done', 'processing']
    assert not _threads()


@pytest.mark.parametrize('identity_fails', [False, True])
def test_probe_failure_joins_pending_identity_and_preserves_probe_error(tmp_path, identity_fails):
    source = _source(tmp_path)
    capture_started = threading.Event()
    probe_failed = threading.Event()
    release_capture = threading.Event()
    capture_finished = threading.Event()
    failure = OSError('packet count failed')
    invalidated = []

    def capture():
        capture_started.set()
        try:
            assert release_capture.wait(5)
            if identity_fails:
                raise ValueError('model digest failed too')
            return dict(source=startup_io._file_identity(source), models={})
        finally:
            capture_finished.set()

    def probe(path):
        assert invalidated == [True]
        assert capture_started.wait(5)
        probe_failed.set()
        raise failure

    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(startup_io.capture_and_probe_tta_startup,
            input_path=source, capture_identities=capture, probe=probe,
            invalidate_manifest=lambda: invalidated.append(True))
        try:
            assert probe_failed.wait(5)
            assert not future.done()
            assert not capture_finished.is_set()
        finally:
            release_capture.set()
        with pytest.raises(OSError) as caught:
            future.result(timeout=5)
    assert caught.value is failure
    assert capture_finished.is_set()
    assert not _threads()


def test_identity_failure_propagates_after_probe_and_leaves_no_thread(tmp_path):
    source = _source(tmp_path)
    failure = ValueError('model unreadable')
    events = []

    def capture():
        raise failure

    with pytest.raises(ValueError) as caught:
        startup_io.capture_and_probe_tta_startup(
            input_path=source, capture_identities=capture,
            probe=lambda path: events.append('probe') or {},
            invalidate_manifest=lambda: events.append('in_progress'))
    assert caught.value is failure
    assert events == ['in_progress', 'probe']
    assert not _threads()


@pytest.mark.parametrize('change', ['probe', 'captured_source'])
def test_changed_source_rejects_mixed_probe_and_identity(tmp_path, change):
    source = _source(tmp_path)
    initial = startup_io._file_identity(source)

    def capture():
        record = dict(initial)
        if change == 'captured_source':
            record['file_id'] += 1
        return dict(source=record, models={})

    def probe(path):
        if change == 'probe':
            path.write_bytes(b'changed video with a different size')
        return dict(width=3064, height=3023, fps=30., num_frames=1930)

    with pytest.raises(RuntimeError, match='changed during startup discovery'):
        startup_io.capture_and_probe_tta_startup(input_path=source,
            capture_identities=capture, probe=probe, invalidate_manifest=lambda: None)
    assert not _threads()


def test_manifest_invalidation_failure_starts_no_reader(tmp_path):
    source = _source(tmp_path)
    capture, probe = mock.Mock(), mock.Mock()
    failure = OSError('cannot invalidate previous complete manifest')
    with pytest.raises(OSError) as caught:
        startup_io.capture_and_probe_tta_startup(input_path=source,
            capture_identities=capture, probe=probe,
            invalidate_manifest=mock.Mock(side_effect=failure))
    assert caught.value is failure
    capture.assert_not_called()
    probe.assert_not_called()
    assert not _threads()


def test_source_stat_failure_still_invalidates_previous_complete_manifest(tmp_path):
    capture, probe = mock.Mock(), mock.Mock()
    invalidated = []
    with pytest.raises(FileNotFoundError):
        startup_io.capture_and_probe_tta_startup(input_path=tmp_path / 'missing.mkv',
            capture_identities=capture, probe=probe,
            invalidate_manifest=lambda: invalidated.append(True))
    assert invalidated == [True]
    capture.assert_not_called()
    probe.assert_not_called()
    assert not _threads()


@pytest.mark.parametrize('probe_fails', [False, True])
def test_pipeline_invalidates_manifest_and_overlaps_decode_with_hashing(tmp_path, probe_fails):
    from XTA import pipeline

    tree = ast.parse(Path(pipeline.__file__).read_text(encoding='utf-8'))
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == '_main_impl')
    start = next(index for index, node in enumerate(main.body)
                 if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'unified_launch_at_start'
                         for target in node.targets))
    # Include decode startup and its model identity barrier.
    stop = next(index for index, node in enumerate(main.body[start:], start=start)
                if isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == 'startup_discovery')
    code = compile(ast.Module(body=main.body[start:stop+1], type_ignores=[]),
                   pipeline.__file__, 'exec')
    source = _source(tmp_path)
    capture_started = threading.Event()
    probe_completed = threading.Event()
    release_capture = threading.Event()
    events, manifests = [], []
    decode_started = threading.Event()
    probe_error = OSError('packet probe failed')
    info = dict(width=3064, height=3023, fps=30., num_frames=1930)

    def capture(**kwargs):
        assert len(manifests) == 1
        assert manifests[0]['status'] == 'in_progress'
        assert manifests[0]['inputs'] is None
        capture_started.set()
        assert release_capture.wait(5)
        events.append('identity_done')
        return dict(source=startup_io._file_identity(source), models={})

    def probe(path):
        assert capture_started.wait(5)
        assert len(manifests) == 1
        assert manifests[0]['status'] == 'in_progress'
        assert manifests[0]['inputs'] is None
        probe_completed.set()
        if probe_fails:
            raise probe_error
        return info

    def choose_scratch(temp, output, stem):
        assert (temp, output, stem) == (None, tmp_path, source.stem)
        assert len(manifests) == 1 and manifests[0]['inputs'] is None
        return tmp_path / 'work'

    def decode(**kwargs):
        assert len(manifests) == 1 and manifests[0]['inputs'] is None
        events.append('decode')
        decode_started.set()
        return object()

    resources = pipeline._PipelineRunResources()

    def create_executor(**kwargs):
        return resources.track_executor(ThreadPoolExecutor(**kwargs))

    def run_startup():
        try:
            exec(code, scope)
        finally:
            resources.close(failed=True)

    scope = dict(vars(pipeline))
    scope.update(
        current_unified_launch=lambda: SimpleNamespace(
            mode='tta', launcher='xta', version='development', command=('tta',)),
        input_path=source, gpu_model_path=None, cpu_model_path=None, out_dir=tmp_path,
        args=SimpleNamespace(temp=None, reconciliation_retain_confidence=False,
                             retain_observed_confidence=False, min_conf=0, task='segment', conf=.5),
        choose_scratch_dir=choose_scratch,
        sweep_branch=None, scalar_run_id='fixture-run',
        capture_tta_artifact_identities=capture, ffprobe_info=probe,
        _create_tracked_thread_pool=create_executor,
        register_unique_run_scratch_cleanup=lambda *args: None,
        configure_confidence_evidence=lambda *args, **kwargs: None,
        expose_scratch_in_output=lambda *args: None,
        scratch_dir_is_memory_backed=lambda: False,
        path_is_memory_backed=lambda path: False,
        _filesystem_free_bytes=lambda path: 0,
        resolve_save_grids=lambda *args: ((), ()),
        set_final_source_output_shape=lambda *args: None,
        set_nrrd_layer_sink=lambda *args: None,
        nrrd_sink_needed=False, save_request=object(),
        gpu_worker_process_active=False, gpu_feeder_reserved_cpus=(),
        streaming_preprocess_enabled=lambda: True,
        compute_cube_resize_shape=lambda *args, **kwargs: (1930, 3023, 3064),
        should_resize_to_processing_cube=lambda *args: False,
        decode_video_to_memmap_gray8_streaming=decode,
        sweep_heatmap_root=None, reconciliation_policy={},
        confidence_floor_by_backend={}, defer_score_projection=False,
        sweep_score_projection=None,

        runtime_trace_event=lambda *args, **kwargs: None,
        runtime_telemetry=lambda: SimpleNamespace(span=lambda *args: nullcontext()),
        write_json_manifest=lambda path, manifest: manifests.append(dict(manifest)),
    )

    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(run_startup)
        try:
            assert probe_completed.wait(5)
            if not probe_fails:
                assert decode_started.wait(5)
            assert not future.done()
            assert events == ([] if probe_fails else ['decode'])
        finally:
            release_capture.set()
        if probe_fails:
            with pytest.raises(OSError) as caught:
                future.result(timeout=5)
            assert caught.value is probe_error
        else:
            future.result(timeout=5)
    if probe_fails:
        assert events == ['identity_done']
        assert len(manifests) == 1
    else:
        assert events == ['decode', 'identity_done']
        assert len(manifests) == 2
        assert manifests[1]['inputs'] == scope['tta_artifact_identities']
        assert scope['startup_discovery'].source_info is info
    assert all(manifest['status'] == 'in_progress' for manifest in manifests)
    assert not _threads()
