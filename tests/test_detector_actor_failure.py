"""Actor receipt failures preserve the original cause and settle ownership."""
from __future__ import annotations

from concurrent.futures import Future
import io
import os
import pickle
from queue import SimpleQueue
import threading
from types import SimpleNamespace

import pytest

from XTA import native_scheduler as wire, workers
from XTA import tta_worker_transport as transport


def dispatch(payload, *, worker=0, control=False):
    return wire._HEADER.pack(
        wire._MAGIC, wire._CONTROL if control else wire._DISPATCH,
        1, 1, 1, worker, 1, os.getpid(), 1, len(payload),
    ) + payload


class ActorStream(io.BytesIO):
    recv_into = io.BytesIO.readinto

    def __init__(self, data, break_receipt=None):
        super().__init__(data)
        self.break_receipt = break_receipt
        self.writes = []
        self.stopped = False

    def sendall(self, data):
        _, kind, *_ = wire._HEADER.unpack_from(data)
        self.writes.append(wire._NAMES[kind])
        if self.writes[-1] == self.break_receipt:
            raise BrokenPipeError('injected actor receipt failure')

    def shutdown(self, _direction):
        self.stopped = True


def test_malformed_control_preserves_decode_error_and_closes_actor_stream():
    stream = ActorStream(dispatch(b'bad pickle', control=True))
    port = transport.DetectorActorPort(stream, SimpleQueue())
    with pytest.raises(pickle.UnpicklingError):
        port.get()
    assert stream.stopped and not stream.writes


def test_malformed_task_preserves_decode_error_if_terminal_receipt_is_broken():
    stream = ActorStream(dispatch(b'bad pickle'), break_receipt='failed')
    port = transport.DetectorActorPort(stream, SimpleQueue())
    with pytest.raises(pickle.UnpicklingError):
        port.get()
    assert stream.stopped and stream.writes == ['failed']


def test_broken_stream_releases_uninstalled_received_handles(monkeypatch):
    read_fd, write_fd = os.pipe()
    stream = ActorStream(b'', break_receipt='compute')
    port = transport.DetectorActorPort(stream, SimpleQueue())
    inbox = iter(((wire.Lease(1, 1, 1, 0, 1, os.getpid(), 1), {}, {'task_id': 1}),
                  (wire.Lease(1, 2, 2, 0, 1, os.getpid(), 2), {0: read_fd}, {'task_id': 2})))

    def receive(_stream, *, received_handles):
        lease, handles, task = next(inbox)
        received_handles.update(handles)
        return lease, pickle.dumps(task)

    monkeypatch.setattr(transport, 'recv_dispatch', receive)
    try:
        port.get()
        port.get()
        with pytest.raises(transport.DetectorActorTransportError, match='send failed'):
            port.compute_done(1)
        assert not port.leases
        with pytest.raises(OSError):
            os.fstat(read_fd)
    finally:
        os.close(write_fd)
        try:
            os.close(read_fd)
        except OSError:
            pass


def run_actor(monkeypatch, backend, stream, prediction):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    for name in (
        'configure_pipeline_modes', 'initialize_runtime_observability', 'set_retina_mask_processor',
        'set_gpu_worker_fused_preflight_specs', 'set_angle_variant_gpu_fastpath',
        'ensure_yolo_ready_for_predict', 'validate_yolo_model_input_channels',
        'require_channel_aware_yolo_preprocess_patch', '_arm_worker_gpu_union_retirement_manager',
        '_worker_initialized_torch', '_init_worker_gpu_render_engine', '_trace_detector_worker_ready',
    ):
        monkeypatch.setattr(workers, name, lambda *args, **kwargs: None)
    outgoing = SimpleQueue()
    init = {'imgsz': 16, 'conf': .5, 'batch': 1, 'quantize': 16, 'task': 'semantic'}
    if backend == 'gpu':
        monkeypatch.setattr(workers, 'load_ultralytics_model', lambda *args, **kwargs: object())
        monkeypatch.setattr(workers, 'd1_owner_pipeline_enabled', lambda: False)
        monkeypatch.setattr(workers, 'run_prediction_volume_in_worker', lambda *args: prediction())
        entry = workers._gpu_inference_worker_main
    else:
        runner = SimpleNamespace(
            resolved_precision='fp32', request_count=1, model_xml='fixture.xml',
            inference_threads=1, input_element_type='f32', model_int8_quantized=False,
            amx_tile_available=False, cpu_flags=(), capabilities=(), expected_class_count=None,
        )
        monkeypatch.setattr(workers, '_OpenVinoCpuSegmenter', lambda *args, **kwargs: runner)
        monkeypatch.setattr(workers, 'run_prediction_volume_in_openvino_worker', lambda *args: prediction())
        entry = workers._cpu_inference_worker_main
    entry(0, 'fixture', init, stream, outgoing)
    assert outgoing.get_nowait()['type'] == 'ready'
    assert outgoing.empty()


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
@pytest.mark.parametrize('broken,expected', [
    ('installed', ['installed']),
    ('compute', ['installed', 'compute']),
    ('final', ['installed', 'compute', 'final']),
    ('failed', ['installed', 'failed']),
])
def test_actor_returns_after_broken_receipt_without_reporting_a_second_failure(
    monkeypatch, backend, broken, expected,
):
    stream = ActorStream(
        dispatch(pickle.dumps({'task_id': 1, 'slice_count': 1}), worker=(2**32 if backend == 'cpu' else 0)),
        break_receipt=broken,
    )

    def predict():
        if broken == 'failed':
            raise ValueError('injected inference failure')
        return {}

    run_actor(monkeypatch, backend, stream, predict)
    assert stream.stopped and stream.writes == expected


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_unserializable_result_reports_failure_once(monkeypatch, backend):
    stream = ActorStream(dispatch(pickle.dumps({'task_id': 1, 'slice_count': 1}),
                                  worker=(2**32 if backend == 'cpu' else 0)))
    run_actor(monkeypatch, backend, stream, lambda: {'unpicklable': threading.Lock()})
    assert stream.writes == ['installed', 'compute', 'failed']


def test_callback_registration_failure_still_settles_deferred_result(monkeypatch):
    class FailingCallbackFuture(Future):
        def add_done_callback(self, *_):
            raise RuntimeError('injected callback registration failure')

    stream = ActorStream(dispatch(pickle.dumps({'task_id': 1, 'slice_count': 1})))
    future = FailingCallbackFuture()
    future.set_result({})
    deferred = workers._DeferredGpuWorkerTaskResult({}, future, ())
    failures = []

    def run():
        try:
            run_actor(monkeypatch, 'gpu', stream, lambda: deferred)
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(3)
    assert not thread.is_alive(), 'worker stranded its pending publication during teardown'
    assert not failures
    assert deferred.flush_future is None
    assert stream.writes == ['installed', 'compute', 'failed']
