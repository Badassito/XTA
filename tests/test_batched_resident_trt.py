"""The batched TRT bridge preserves observation and slot ownership contracts."""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from XTA import batched_resident_trt as bridge, geometry, inference


class BindingEngine:
    num_io_tensors = 3
    shapes = {'images': (-1, 3, 32, 32), 'head': (-1, 6, 8), 'proto': (-1, 1, 8, 8)}

    def get_tensor_name(self, index):
        return tuple(self.shapes)[index]

    def get_tensor_mode(self, name):
        return 'INPUT' if name == 'images' else 'OUTPUT'

    def get_tensor_shape(self, name):
        return self.shapes[name]

    def get_tensor_profile_shape(self, name, index):
        assert name == 'images' and index == 0
        return ((1, 3, 32, 32), (8, 3, 32, 32), (16, 3, 32, 32))

    def get_tensor_location(self, name):
        return 'TensorLocation.DEVICE'

    def get_tensor_format(self, name):
        return 'TensorFormat.LINEAR'


@pytest.mark.parametrize('batch', [1, 3, 8, 11, 16])
def test_dynamic_axis_and_profile_boundaries(batch):
    engine = BindingEngine()
    # Output listing order is allowed to differ from the raw head/proto ABI.
    backend = SimpleNamespace(output_names=['proto', 'head'])
    plan = bridge._binding_plan(backend, engine, (batch, 3, 32, 32), 'segment')
    assert plan.execution_rows(1) == 1
    assert plan.execution_rows(batch) == batch
    assert plan.output_names == ('head', 'proto')
    with pytest.raises(ValueError, match='profile'):
        bridge._binding_plan(backend, engine, (17, 3, 32, 32), 'segment')
    with pytest.raises(ValueError, match='fixed input CHW'):
        bridge._binding_plan(backend, engine, (batch, 3, 64, 64), 'segment')


def test_static_and_minimum_profile_execute_only_as_much_padding_as_required():
    engine = BindingEngine()
    backend = SimpleNamespace(output_names=['head', 'proto'])
    engine.get_tensor_profile_shape = lambda *args: (
        (3, 3, 32, 32), (8, 3, 32, 32), (16, 3, 32, 32))
    dynamic = bridge._binding_plan(backend, engine, (8, 3, 32, 32), 'segment')
    assert dynamic.execution_rows(1) == 3
    engine.shapes = {**engine.shapes, 'images': (8, 3, 32, 32)}
    static = bridge._binding_plan(backend, engine, (8, 3, 32, 32), 'segment')
    assert static.execution_rows(1) == 8


@pytest.mark.parametrize(('shape', 'expected'), [
    ((4, 1, 4, 4), 4), ((-1, 1, 4, 4), None), ((4, 1, -1, -1), None), ((4, 4), None)])
def test_mapped_prefix_requires_a_fixed_engine_raster(shape, expected):
    engine = BindingEngine()
    engine.shapes = {**engine.shapes, 'images': shape}
    backend = SimpleNamespace(output_names=['head', 'proto'])
    assert inference._fixed_trt_batch_size(backend, engine) == expected


class Source:
    def __init__(self, count, batch, azimuthal):
        self.nf = count
        family = 'azimuthal' if azimuthal else 'orthogonal'
        self.view = geometry.ViewInfo('test', count, 4, 4, 'clamp', family=family)
        self.bs = batch
        self.azimuthal_padding_count = geometry.azimuthal_batch_padding_count(self.view, count, batch)
        self.synthetic_count = (-count) % batch

    def result_frame_spec(self, index):
        return geometry.batch_result_frame_spec_for_view(
            self.view, index, num_frames=self.nf, batch_size=self.bs)

    def __iter__(self):
        for start in range(0, self.nf, self.bs):
            yield (), list(range(start, start + self.bs)), ()


class MockExecutor:
    def __init__(self, batch, *, graphs=0, minimum=1):
        self.plan = bridge._BindingPlan('images', ('head',), (batch, 3, 32, 32), minimum, True)
        self.device = 'mock'
        self.active = False
        self.infer_graph_count = graphs
        self.tail_stream = None
        self.log = []
        self.torch = SimpleNamespace(cuda=SimpleNamespace(
            current_stream=lambda _device: SimpleNamespace(
                wait_event=lambda event: self.log.append(('waiting', event)),
                synchronize=lambda: self.log.append(('tail_reader_drained',)))))
        self.slots = tuple(SimpleNamespace(
            slot_index=index, infer_done=index,
            read_done=SimpleNamespace(record=lambda stream, i=index: self.log.append(('read', i))),
            read_pending=False,
        ) for index in range(2))

    def submit(self, slot, model_input, execution_rows):
        if slot.read_pending:
            assert self.log.index(('read', slot.slot_index)) < len(self.log)
        self.log.append(('submit', slot.slot_index, execution_rows))
        tensor = model_input()[:execution_rows]
        slot.outputs = (tensor,)
        return tensor

    def drain(self):
        self.log.append(('private_drained',))

    def submit_tail(self, model_input, execution_rows):
        assert ('private_drained',) == self.log[-1]
        self.log.append(('ordinary_tail', execution_rows))
        self.tail_stream = self.torch.cuda.current_stream(self.device)
        tensor = model_input()[:execution_rows]
        return tensor, (tensor,)

    def drain_tail(self):
        self.tail_stream.synchronize()
        self.tail_stream = None


@pytest.mark.parametrize(('count', 'batch', 'azimuthal', 'executed'), [
    (19, 3, False, [3, 3, 3, 3, 3, 3, 1]),
    (19, 8, False, [8, 8, 3]),
    (19, 11, False, [11, 8]),
    (19, 16, False, [16, 3]),
    (3, 11, False, [3]),
    (3, 11, True, [11]),
    (19, 8, True, [8, 8, 8]),
])
def test_real_rows_and_wrapped_azimuthal_tail_keep_their_result_ordinals(count, batch, azimuthal, executed):
    source = Source(count, batch, azimuthal)
    executor = MockExecutor(batch)
    predictor = SimpleNamespace(preprocess=lambda rows: np.asarray(rows, np.int64))
    results = []
    with contextlib.closing(bridge.batched_resident_trt_outputs(executor, predictor, source)) as batches:
        for input_rows, (output_rows,), rendered_rows in batches:
            assert executor.active
            assert tuple(input_rows) == tuple(output_rows)
            assert rendered_rows == batch
            results.extend(output_rows)
    assert not executor.active
    assert [event[2] for event in executor.log if event[0] == 'submit'] == executed
    assert results == list(range(count + source.azimuthal_padding_count))
    specs = [source.result_frame_spec(index) for index in results]
    assert all(spec is not None for spec in specs)
    assert sum(spec.is_azimuthal_padding for spec in specs) == source.azimuthal_padding_count
    if azimuthal:
        assert specs[count].global_destination_index == 0
        assert specs[count].mirror_azimuthal_u
    assert source._native_trt_data_consumed
    assert source._tta_batched_trt_forward_stats['executed_rows'] == sum(executed)


@pytest.mark.parametrize(('count', 'azimuthal', 'minimum', 'private_rows', 'tail_rows'), [
    (19, False, 1, [8, 8], [3]),
    (17, False, 3, [8, 8], [3]),
    (3, True, 1, [8], []),
])
def test_hybrid_fixed_slots_drain_readers_before_ordinary_tail(count, azimuthal, minimum, private_rows, tail_rows):
    source = Source(count, 8, azimuthal)
    executor = MockExecutor(8, graphs=2, minimum=minimum)
    predictor = SimpleNamespace(preprocess=lambda rows: np.asarray(rows, np.int64))
    results = []
    for input_rows, outputs, rendered_rows in bridge.batched_resident_trt_outputs(
        executor, predictor, source
    ):
        assert isinstance(outputs, bridge.PrivateSlotOutputs) == (executor.tail_stream is None)
        output_rows, = outputs
        assert tuple(input_rows) == tuple(output_rows)
        assert rendered_rows == 8
        results.extend(output_rows)
    assert results == list(range(count + source.azimuthal_padding_count))
    assert [entry[2] for entry in executor.log if entry[0] == 'submit'] == private_rows
    assert [entry[1] for entry in executor.log if entry[0] == 'ordinary_tail'] == tail_rows
    if tail_rows:
        drain = executor.log.index(('private_drained',))
        assert sorted(entry[1] for entry in executor.log[:drain] if entry[0] == 'read') == [0, 1]
        assert executor.log[-1] == ('tail_reader_drained',)
    stats = source._tta_batched_trt_forward_stats
    assert stats['graph_forwards'] == len(private_rows)
    assert stats['generic_tail_forwards'] == len(tail_rows)
    assert stats['executed_rows'] == sum(private_rows + tail_rows)


def test_hybrid_early_tail_close_fences_ordinary_bindings(monkeypatch):
    source = Source(9, 8, False)
    executor = MockExecutor(8, graphs=2)
    predictor = SimpleNamespace(preprocess=lambda rows: np.asarray(rows))
    monkeypatch.setattr(bridge, '_discard',
                        lambda item: item.log.append(('discarded',)))
    batches = bridge.batched_resident_trt_outputs(executor, predictor, source)
    next(batches)
    next(batches)
    batches.close()
    assert executor.log[-2:] == [('tail_reader_drained',), ('discarded',)]
    assert not executor.active


def test_full_batch_capture_replays_two_stable_bindings_and_capture_failure_recovers(monkeypatch):
    class Graph:
        def __init__(self):
            self.replays = 0

        def replay(self):
            self.replays += 1

    for fail in (False, True):
        log = []
        executor = object.__new__(bridge._BatchedForwardExecutor)
        executor.plan = bridge._BindingPlan('images', ('head',), (8, 1, 32, 32), 1, True)
        executor.capture_graphs = True
        executor.graph_attempted = False
        executor.infer_graph_count = 0
        executor.validated_rows = set()
        executor.device = 'cuda:0'
        executor.tail_stream = None
        executor.input_dtype = 'float32'
        executor.torch = SimpleNamespace(
            zeros=lambda shape, **kwargs: (shape, object()),
            cuda=SimpleNamespace(stream=lambda _: contextlib.nullcontext(), CUDAGraph=Graph),
        )
        executor.slots = [SimpleNamespace(slot_index=index, read_pending=False, unfenced_reader=None, graph_input=None,
                                         infer_graph=None, stream=SimpleNamespace(
                                             synchronize=lambda index=index: log.append(('sync', index))))
                          for index in range(2)]
        executor._set_shape = lambda slot, rows: log.append(('shape', slot.slot_index, rows))
        executor._bind_input = lambda slot, tensor: log.append(('bind', slot.slot_index, tensor))
        executor._execute = lambda slot: log.append(('execute', slot.slot_index))
        executor.submit = lambda slot, allocate, rows: log.append(('eager', slot.slot_index, rows))
        capture_index = []

        @contextlib.contextmanager
        def capture(_torch, _graph, _stream):
            capture_index.append(len(capture_index))
            if fail and len(capture_index) == 2:
                raise ValueError('mock second graph unavailable')
            yield

        monkeypatch.setattr(inference, '_cuda_graph_capture_context', capture)
        executor.validate([8, 1])
        assert len(capture_index) == 2
        assert executor.graph_attempted
        if fail:
            assert executor.infer_graph_count == 0
            assert all(slot.infer_graph is None and slot.graph_input is None for slot in executor.slots)
            assert [entry for entry in log if entry[0] == 'eager'] == [
                ('eager', 0, 8), ('eager', 1, 8), ('eager', 0, 1), ('eager', 1, 1)]
        else:
            assert executor.infer_graph_count == 2
            assert executor.slots[0].graph_input is not executor.slots[1].graph_input
            assert all(slot.infer_graph.replays == 1 for slot in executor.slots)
            assert not any(entry[0] == 'eager' for entry in log)
            assert all(entry[2] == 8 for entry in log if entry[0] == 'shape')
            executor.validate([3])
            assert len(capture_index) == 2  # New remainder never mutates the captured slots.


def test_early_decode_close_signals_reader_before_discard(monkeypatch):
    source = Source(20, 8, False)
    executor = MockExecutor(8)
    predictor = SimpleNamespace(preprocess=lambda rows: np.asarray(rows))
    discarded = []
    monkeypatch.setattr(bridge, '_discard', lambda item: discarded.append((item, list(item.log))))
    batches = bridge.batched_resident_trt_outputs(executor, predictor, source)
    next(batches)
    batches.close()
    assert discarded == [(executor, executor.log)]
    assert executor.log[-1] == ('read', 0)
    assert not executor.active


def test_failed_reader_event_retains_the_actual_stream_until_drained(monkeypatch):
    executor = MockExecutor(2)
    source = Source(5, 2, False)
    slot = executor.slots[0]
    def fail_record(stream):
        raise RuntimeError('reader event failed')

    slot.read_done.record = fail_record
    monkeypatch.setattr(bridge, '_discard', lambda item: None)
    batches = bridge.batched_resident_trt_outputs(executor, SimpleNamespace(preprocess=np.asarray), source)
    _, outputs, _ = next(batches)
    with pytest.raises(RuntimeError, match='reader event failed|batch failed'):
        batches.close()
    assert slot.unfenced_reader is outputs.reader_stream
    slot.stream = SimpleNamespace(synchronize=lambda: None)
    # Exercise the production teardown after recording a CUDA event failed.
    executor.slots = [slot]
    executor.drain_tail = lambda: None
    bridge._BatchedForwardExecutor.drain(executor)
    assert executor.log[-1] == ('tail_reader_drained',)
    assert slot.unfenced_reader is None


@pytest.mark.parametrize(('count', 'azimuthal', 'fanout', 'hole', 'fail_prefix', 'batches', 'scalars'), [
    (6, False, True, False, False, [[0, 1, 2, 3], [4, 5]], []),
    (6, False, False, False, False, [[0, 1, 2, 3], [4, 5]], []),
    (6, True, True, False, False, [[0, 1, 2, 3], [4, 5, 6, 7]], []),
    (5, False, True, False, False, [[0, 1, 2, 3]], [4]),
    (7, False, True, True, False, [[0, 1, 2, 3]], [4, 6]),
    (6, False, True, False, True, [[0, 1, 2, 3], [4, 5]], [4, 5]),
])
def test_fixed_generic_decodes_only_a_contiguous_mapped_prefix(
    monkeypatch, count, azimuthal, fanout, hole, fail_prefix, batches, scalars,
):
    source = Source(count, 4, azimuthal)
    resolve = source.result_frame_spec
    if hole:
        source.result_frame_spec = lambda index: None if index == 5 else resolve(index)
    if fanout:
        source._xta_native_fanout = SimpleNamespace(
            cutoffs=(), record_padding_floor=lambda spec: None, record_detector_work=lambda **counts: None)
    engine = BindingEngine()
    engine.shapes = {**engine.shapes, 'images': (4, 1, 4, 4)}
    forwards, batch_decodes, scalar_decodes = [], [], []

    class Backend:
        names = ['foreground']

        def __call__(self, image):
            forwards.append(len(image))
            row = image[:, 0, 0, 0]
            return row.reshape(4, 1, 1).expand(4, 6, 1), row.reshape(4, 1, 1, 1)

    def payload(row):
        return inference.GpuFlattenedRetinaPayload(None, None, int(row) + 1)

    def batch_decode(head, proto, image, threshold, *, own_inputs, min_conf_applied):
        assert own_inputs and threshold == .5 and not min_conf_applied
        assert len(image) == 4
        rows = head[:, 0, 0].tolist()
        assert rows == proto.flatten().tolist()
        batch_decodes.append(rows)
        if fail_prefix and len(rows) < 4:
            raise ValueError('prefix decoder unavailable')
        return [payload(row) for row in rows]

    def scalar_decode(head, proto, image, threshold, *, own_inputs, min_conf_applied):
        assert own_inputs and threshold == .5
        scalar_decodes.append(int(head[0, 0]))
        return payload(head[0, 0])

    from XTA import backprojection
    monkeypatch.setattr(backprojection, '_trt_engine_from_autobackend', lambda _: engine)
    monkeypatch.setattr(inference, 'angle_variant_gpu_fastpath', lambda: None)
    monkeypatch.setattr(inference, '_build_batched_retina_payloads', batch_decode)
    monkeypatch.setattr(inference, '_build_direct_device_compacted_payload', scalar_decode)
    predictor = SimpleNamespace(model=Backend(), preprocess=lambda rows: torch.tensor(rows).reshape(4, 1, 1, 1))
    config = SimpleNamespace(batch=4, task='segment', conf=.5)
    results = list(inference._direct_predict_stream(predictor, source, config, 'fixed generic'))
    assert forwards == [4, 4] and batch_decodes == batches and scalar_decodes == scalars
    assert [r._tta_gpu_flattened_payload.instance_count for r in results] == [
        i + 1 if source.result_frame_spec(i) is not None else 0 for i in range(8)]


@pytest.mark.parametrize(('azimuthal', 'observations'), [(False, 3), (True, 8)])
def test_direct_fanout_only_visits_real_rows_in_a_static_padded_batch(monkeypatch, azimuthal, observations):
    source = Source(3, 8, azimuthal)
    calls = []

    class Backend:
        names = ['foreground']

        def __call__(self, images):
            calls.append(('backend', len(images)))
            return torch.zeros((8, 6, 2)), torch.zeros((8, 1, 2, 2))

    class Sink:
        cutoffs = ()

        def record_padding_floor(self, spec):
            calls.append(('seam', spec.azimuthal_padding_ordinal))

        def record_detector_work(self, **counts):
            calls.append(('work', counts))

    source._xta_native_fanout = Sink()
    predictor = SimpleNamespace(model=Backend(), preprocess=lambda rows: torch.zeros((len(rows), 3, 4, 4)))
    config = SimpleNamespace(batch=8, task='segment', conf=.5)
    monkeypatch.setattr(inference, 'direct_device_compaction_enabled', lambda: True)
    monkeypatch.setattr(inference, 'angle_variant_gpu_fastpath', lambda: None)
    monkeypatch.setattr(inference, '_build_direct_device_compacted_payload',
                        lambda *args, **kwargs: inference.GpuFlattenedRetinaPayload(
                            union_gpu=None, conf_gpu=None, instance_count=0))
    results = list(inference._direct_predict_stream(predictor, source, config, 'test'))
    assert len(results) == 8
    assert [result._tta_gpu_flattened_payload.sweep_fanout_capture for result in results[:3]] == [
        (source._xta_native_fanout, i) for i in range(3)]
    assert all(result._tta_gpu_flattened_payload.sweep_fanout_capture is None for result in results[3:])
    assert [item[1] for item in calls if item[0] == 'seam'] == list(range(observations - 3))
    assert [entry for entry in calls if entry[0] == 'backend'] == [('backend', 8)]


def test_worker_retirement_is_read_only_until_every_bridge_is_drained(monkeypatch):
    from XTA import workers

    active = SimpleNamespace(active=True)
    monkeypatch.setattr(bridge, '_CACHE', {id(active): active})
    monkeypatch.setattr(workers, 'active_radial_owners', lambda: ())
    monkeypatch.setattr(workers, '_resident_trt_pipeline_retirement_ready', lambda: 0)
    from XTA import sam_yolo_capture
    monkeypatch.setattr(sam_yolo_capture, 'close_worker_capture_pools', lambda: None)
    assets = workers._GpuWorkerInferenceAssets(model=None)
    with pytest.raises(RuntimeError, match='active or unsettled'):
        workers._release_gpu_worker_inference_assets(
            assets, inference_drained=True, wait_for_publications=lambda: None)
    assert not assets.release_started
    assert bridge._CACHE == {id(active): active}
    active.active = False
    assert bridge.batched_resident_trt_retirement_ready() == 1
    monkeypatch.setattr(bridge, '_UNSETTLED', [object()])
    with pytest.raises(RuntimeError, match='active or unsettled'):
        bridge.batched_resident_trt_retirement_ready()



class TailTensor:
    def __init__(self, shape, pointer, capacity, dtype='float32'):
        self.shape = tuple(shape)
        self.pointer = pointer
        self.capacity = capacity
        self.dtype = dtype
        self.is_cuda = True
        self.device = 'cuda:0'

    def __getitem__(self, index):
        return TailTensor((index.stop, *self.shape[1:]), self.pointer, self.capacity, self.dtype)

    def as_strided(self, shape, strides):
        view = TailTensor(shape, self.pointer, self.capacity, self.dtype)
        assert view.stride() == strides
        return view

    def is_contiguous(self):
        return True

    def stride(self):
        return bridge._dense_strides(self.shape)

    def data_ptr(self):
        return self.pointer

    def element_size(self):
        return 4

    def storage_offset(self):
        return 0

    def untyped_storage(self):
        return SimpleNamespace(nbytes=lambda: self.capacity)


class TailContext:
    active_optimization_profile = 0
    output_shapes = {'head': (6, 5), 'proto': (1, 2, 2)}

    def __init__(self, events):
        self.events = events
        self.shape = (8, 1, 4, 4)
        self.addresses = {'images': 0, 'head': 0, 'proto': 0}
        self.reject_shape = False
        self.reject_head = False
        self.reject_enqueue = False
        self.reject_zero = False
        self.wrong_layout = False

    def get_tensor_shape(self, name):
        if name == 'images':
            return self.shape
        trailing = self.output_shapes[name]
        if self.wrong_layout and self.shape[0] == 2 and name == 'head':
            trailing = (6, 6)
        return (self.shape[0], *trailing)

    def get_tensor_strides(self, name):
        return bridge._dense_strides(self.get_tensor_shape(name))

    def get_tensor_address(self, name):
        return self.addresses[name]

    def set_input_shape(self, name, shape):
        assert name == 'images'
        self.events.append(('shape', shape[0]))
        self.shape = shape
        return not (self.reject_shape and shape[0] == 2)

    def set_tensor_address(self, name, address):
        self.events.append(('bind', name, address))
        if (self.reject_head and name == 'head' and address) or (self.reject_zero and address == 0):
            return False
        self.addresses[name] = address
        return True

    def execute_async_v3(self, *, stream_handle):
        self.events.append(('enqueue', stream_handle))
        return not self.reject_enqueue


class TailStream:
    def __init__(self, events, name, handle):
        self.events = events
        self.name = name
        self.cuda_stream = handle
        self.fail_fence = False

    def synchronize(self):
        self.events.append(('fence', self.name))
        if self.fail_fence:
            raise RuntimeError('mock stream failure')

    def wait_event(self, event):
        self.events.append(('wait', self.name, event.source))


class TailEvent:
    def __init__(self, events):
        self.events = events

    def record(self, stream):
        self.source = stream.name
        self.events.append(('record', self.source))


@pytest.fixture
def ordinary_tail(monkeypatch):
    from XTA import backprojection

    events = []
    context = TailContext(events)
    producer = TailStream(events, 'producer', 42)
    reader = TailStream(events, 'reader', 73)
    torch_mod = SimpleNamespace(float32='float32', float16='float16', cuda=SimpleNamespace(
        default_stream=lambda _: producer, current_stream=lambda _: reader,
        stream=lambda _: contextlib.nullcontext(), Event=lambda **_: TailEvent(events),
    ))
    engine = SimpleNamespace(get_tensor_shape=lambda name: (-1, *context.output_shapes[name]))
    monkeypatch.setattr(backprojection, '_engine_float_binding_dtype',
                        lambda _engine, _name, torch: torch.float32, raising=False)

    class Backend(SimpleNamespace):
        def __call__(self, _):
            raise AssertionError('checked ordinary tail must not enter unchecked AutoBackend.forward')

    owners = {
        name: TailTensor(context.get_tensor_shape(name), pointer, 8192)
        for name, pointer in (('images', 300), ('head', 100), ('proto', 200))
    }
    backend = Backend(context=context, bindings={name: SimpleNamespace(data=data)
                      for name, data in owners.items()},
                      binding_addrs={'images': 333, 'head': 100, 'proto': 200})
    executor = object.__new__(bridge._BatchedForwardExecutor)
    executor.torch, executor.backend, executor.engine = torch_mod, backend, engine
    executor.plan = bridge._BindingPlan('images', ('head', 'proto'), (8, 1, 4, 4), 1, True)
    executor.device, executor.input_dtype = 'cuda:0', torch_mod.float32
    executor.tail_stream, executor.tail_bindings, executor.tail_owners = None, None, ()
    image = TailTensor((8, 1, 4, 4), 400, 8192)
    return SimpleNamespace(executor=executor, context=context, producer=producer, reader=reader,
                           events=events, owners=owners, image=image, torch=torch_mod)


def prove_ordinary_tail(fixture):
    item = fixture.executor
    return bridge._require_ordinary_tail_storage(
        item.backend, item.engine, item.plan, 2, item.device, torch_mod=fixture.torch)


@pytest.mark.parametrize('name', ['images', 'head', 'proto'])
def test_ordinary_tail_requires_independent_engine_dtype_for_every_borrow(ordinary_tail, name):
    ordinary_tail.owners[name].dtype = 'float16'
    with pytest.raises(ValueError, match='dtype mismatch'):
        prove_ordinary_tail(ordinary_tail)
    assert ordinary_tail.events == []


def test_ordinary_tail_requires_live_capacity_and_pointer_before_mutation(ordinary_tail):
    fixture = ordinary_tail
    fixture.owners['proto'].capacity = 31
    with pytest.raises(ValueError, match='needs 32 bytes, has 31'):
        prove_ordinary_tail(fixture)
    fixture.owners['proto'].capacity = 32
    fixture.executor.backend.binding_addrs['head'] += 1
    with pytest.raises(ValueError, match='stale or non-dense'):
        prove_ordinary_tail(fixture)
    assert fixture.events == []


def test_ordinary_tail_probe_restores_even_when_context_rejects_requested_shape(ordinary_tail):
    fixture = ordinary_tail
    saved = prove_ordinary_tail(fixture)
    fixture.context.reject_shape = True
    with pytest.raises(RuntimeError, match='rejected shape'):
        bridge._probe_ordinary_tail_shape(saved, (2, 1, 4, 4))
    assert fixture.context.shape == (8, 1, 4, 4)
    assert fixture.events == [('shape', 2), ('shape', 8)]
    fixture.context.reject_zero = True
    with pytest.raises(ValueError, match='Cannot restore.*zero address'):
        bridge._witness_ordinary_address_restore(saved)
    assert fixture.context.addresses == dict(images=0, head=0, proto=0)


def test_ordinary_tail_uses_existing_storage_and_fences_before_restoring_true_addresses(ordinary_tail):
    fixture = ordinary_tail
    executor = fixture.executor
    baseline_table = dict(executor.backend.binding_addrs)
    image, outputs = executor.submit_tail(lambda: fixture.image, 2)
    assert image.shape == (2, 1, 4, 4)
    assert [data.shape for data in outputs] == [(2, 6, 5), (2, 1, 2, 2)]
    assert [data.data_ptr() for data in outputs] == [100, 200]
    assert [fixture.owners[key].shape[0] for key in ('images', 'head', 'proto')] == [8, 8, 8]
    assert executor.backend.binding_addrs == baseline_table
    assert fixture.events[-3:] == [('enqueue', 42), ('record', 'producer'), ('wait', 'reader', 'producer')]
    assert executor.tail_stream is fixture.reader
    executor.drain_tail()
    assert fixture.events[-5:] == [('fence', 'reader'), ('shape', 8),
                                   ('bind', 'images', 0), ('bind', 'head', 0), ('bind', 'proto', 0)]
    assert fixture.context.addresses == dict(images=0, head=0, proto=0)
    assert executor.tail_bindings is None and not executor.tail_owners


@pytest.mark.parametrize(('fault', 'message', 'issued'), [
    ('reject_shape', 'rejected shape', False),
    ('wrong_layout', 'output layout changed', False),
    ('reject_head', 'rejected address', False),
    ('reject_enqueue', 'enqueue failed', True),
])
def test_ordinary_tail_failure_fences_producer_before_restoring(ordinary_tail, fault, message, issued):
    fixture = ordinary_tail
    executor = fixture.executor
    setattr(fixture.context, fault, True)
    with pytest.raises(RuntimeError, match=message):
        executor.submit_tail(lambda: fixture.image, 2)
    assert executor.tail_stream is fixture.producer
    assert executor.tail_bindings is not None and executor.tail_owners
    assert (('enqueue', 42) in fixture.events) is issued
    assert not any(entry[0] in ('wait', 'fence') for entry in fixture.events)
    old_length = len(fixture.events)
    executor.drain_tail()
    assert fixture.events[old_length] == ('fence', 'producer')
    assert fixture.context.shape == (8, 1, 4, 4)
    assert fixture.context.addresses == dict(images=0, head=0, proto=0)


@pytest.mark.parametrize('fault', ['fence', 'restore'])
def test_ordinary_tail_keeps_owners_when_completion_or_restore_is_uncertain(ordinary_tail, fault):
    fixture = ordinary_tail
    executor = fixture.executor
    executor.submit_tail(lambda: fixture.image, 2)
    if fault == 'fence':
        fixture.reader.fail_fence = True
    else:
        fixture.context.reject_zero = True
    with pytest.raises(RuntimeError, match='mock stream failure|rejected address'):
        executor.drain_tail()
    assert executor.tail_stream is fixture.reader
    assert executor.tail_bindings is not None and executor.tail_owners
    if fault == 'fence':
        assert fixture.context.shape == (2, 1, 4, 4)
    fixture.reader.fail_fence = False
    fixture.context.reject_zero = False
    executor.drain_tail()
    assert executor.tail_stream is None and executor.tail_bindings is None and not executor.tail_owners


def test_engine_precision_is_independent_of_wrapper_output_buffers(monkeypatch):
    import sys
    from XTA import backprojection

    # FP16 and FP32 values represent the independent runtime enum, not
    # the precision the wrapper claims its cached tensor already has.
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(nptype=lambda dtype: dtype))
    engine = SimpleNamespace(get_tensor_dtype=lambda name: {
        "images": np.float32, "head": np.float16, "proto": np.float32, "unsupported": np.int8,
    }[name])
    supplied = SimpleNamespace(bindings={"head": SimpleNamespace(data=SimpleNamespace(dtype=torch.float32))})
    assert backprojection._torch_dtype_for_trt_binding(supplied, engine, "head", torch) == torch.float32
    assert backprojection._engine_float_binding_dtype(engine, "images", torch) == torch.float32
    assert backprojection._engine_float_binding_dtype(engine, "head", torch) == torch.float16
    assert backprojection._engine_float_binding_dtype(engine, "proto", torch) == torch.float32
    with pytest.raises(ValueError, match="FP16/FP32"):
        backprojection._engine_float_binding_dtype(engine, "unsupported", torch)
