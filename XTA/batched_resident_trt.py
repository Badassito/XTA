"""Asynchronous TensorRT forwards for resident image batches.

The raw head/proto or logits still use the ordinary decoder and frame-result
protocol. TensorRT bindings never see synthetic tail rows when the engine's
profile can execute the actual number of observations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import prod
import threading

from .env_flags import env_flag


@dataclass(frozen=True)
class _BindingPlan:
    input_name: str
    output_names: tuple[str, ...]
    input_shape: tuple[int, int, int, int]
    min_batch: int
    dynamic: bool

    def execution_rows(self, observed_rows: int) -> int:
        if not 0 < observed_rows <= self.input_shape[0]:
            raise ValueError('TensorRT batch has no observations or exceeds the configured batch')
        return max(observed_rows, self.min_batch)


def _binding_plan(backend, engine, shape, task):
    from .backprojection import _trt_binding_layout_for_backend

    names, input_name, outputs, _ = _trt_binding_layout_for_backend(backend, engine)
    fields = tuple(int(value) for value in engine.get_tensor_shape(input_name))
    dynamic = bool(fields and fields[0] == -1)
    if len(fields) != 4 or fields[1:] != shape[1:]:
        raise ValueError(f'TensorRT batch bridge requires fixed input CHW {shape[1:]}; got {fields}')
    if dynamic:
        minimum, optimum, maximum = tuple(
            tuple(int(value) for value in extent)
            for extent in engine.get_tensor_profile_shape(input_name, 0)
        )
        if (any(extent[1:] != fields[1:] for extent in (minimum, optimum, maximum))
                or not 1 <= minimum[0] <= shape[0] <= maximum[0]
                or not minimum[0] <= optimum[0] <= maximum[0]):
            raise ValueError(f'TensorRT profile 0 does not admit configured input {shape}')
        min_batch = minimum[0]
    elif fields == shape:
        min_batch = fields[0]
    else:
        raise ValueError(f'TensorRT engine fixes batch {fields[0]}, got request {shape[0]}')
    layout = {name: tuple(engine.get_tensor_shape(name)) for name in outputs}
    if task == 'semantic':
        if len(layout) != 1 or len(next(iter(layout.values()))) != 4:
            raise ValueError('Semantic TensorRT batch bridge requires one raw logits output')
        ordered_outputs = tuple(outputs)
    else:
        heads = [name for name, dims in layout.items() if len(dims) == 3]
        protos = [name for name, dims in layout.items() if len(dims) == 4]
        if len(layout) != 2 or len(heads) != 1 or len(protos) != 1:
            raise ValueError('Instance TensorRT batch bridge requires one head and one prototype output')
        ordered_outputs = (heads[0], protos[0])
    for name in names:
        if ('DEVICE' not in str(engine.get_tensor_location(name)).upper()
                or str(engine.get_tensor_format(name)).split('.')[-1] != 'LINEAR'):
            raise ValueError(f'TensorRT batch bridge requires linear device I/O for {name!r}')
    return _BindingPlan(input_name, ordered_outputs, shape, min_batch, dynamic)


@dataclass(frozen=True)
class _OrdinaryTailBindings:
    context: object
    input_name: str
    input_shape: tuple[int, ...]
    prior_addresses: tuple[tuple[str, int], ...]
    prior_layouts: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]
    outputs: tuple[tuple[str, object, tuple[int, ...]], ...]


def _dense_strides(shape):
    return tuple(prod(shape[axis + 1:]) for axis in range(len(shape)))


def _require_ordinary_tail_storage(backend, engine, plan, rows, device, *, torch_mod=None):
    """Prepare a read-only borrow of ordinary tail buffers with independent ABI checks."""
    if torch_mod is None:
        import torch as torch_mod
    from .backprojection import _engine_float_binding_dtype

    context = backend.context
    input_name = plan.input_name
    methods = ('set_input_shape', 'get_tensor_shape', 'get_tensor_strides',
               'get_tensor_address', 'set_tensor_address', 'execute_async_v3')
    if (input_name != 'images' or not callable(backend)
            or any(not callable(getattr(context, name, None)) for name in methods)
            or int(getattr(context, 'active_optimization_profile', 0)) != 0
            or input_name not in backend.bindings or input_name not in backend.binding_addrs):
        raise ValueError('Ordinary TensorRT tail cannot prove the AutoBackend images binding')
    input_shape = tuple(map(int, context.get_tensor_shape(input_name)))
    if len(input_shape) != 4 or min(input_shape) <= 0 or input_shape[1:] != plan.input_shape[1:]:
        raise ValueError(f'Cannot restore ordinary TensorRT input shape {input_shape}')
    if not plan.min_batch <= rows < plan.input_shape[0]:
        raise ValueError(f'Ordinary TensorRT tail has invalid execution batch {rows}')

    addresses = []
    layouts = []
    outputs = []
    for name in (input_name, *plan.output_names):
        tensor = backend.bindings[name].data
        dtype = _engine_float_binding_dtype(engine, name, torch_mod)
        if dtype not in (torch_mod.float16, torch_mod.float32) or tensor.dtype != dtype:
            raise ValueError(f'Ordinary TensorRT binding {name!r} has a dtype mismatch with the engine')
        address = int(context.get_tensor_address(name))
        if address < 0:
            raise ValueError(f'Ordinary TensorRT binding {name!r} has an invalid prior address')
        addresses.append((name, address))
        shape = tuple(map(int, context.get_tensor_shape(name)))
        strides = tuple(map(int, context.get_tensor_strides(name)))
        if (not shape or min(shape) <= 0 or strides != _dense_strides(shape)
                or not tensor.is_cuda or tensor.device != device or not tensor.is_contiguous()):
            raise ValueError(f'Ordinary TensorRT tail requires dense device binding {name!r}')
        layouts.append((name, shape, strides))
        if name == input_name:
            # AutoBackend can replace the input address per forward and keep
            # the original max-profile tensor as a metadata/storage owner.
            continue

        declared = tuple(map(int, engine.get_tensor_shape(name)))
        if len(declared) < 2 or declared[0] != -1 or min(declared[1:]) <= 0:
            raise ValueError(f'Cannot prove ordinary TensorRT tail extent for {name!r}: {declared}')
        pointer = int(tensor.data_ptr())
        if (tuple(tensor.shape) != shape or tuple(tensor.stride()) != strides
                or pointer <= 0 or pointer != int(backend.binding_addrs[name])
                or address not in (0, pointer)):
            raise ValueError(f'Ordinary TensorRT tail has stale or non-dense output binding {name!r}')
        item_bytes = int(tensor.element_size())
        available = int(tensor.untyped_storage().nbytes()) - int(tensor.storage_offset()) * item_bytes
        tail_shape = (rows, *declared[1:])
        needed = prod(tail_shape) * item_bytes
        if item_bytes <= 0 or needed > available:
            raise ValueError(f'Ordinary TensorRT tail output {name!r} needs {needed} bytes, has {available}')
        outputs.append((name, tensor, tail_shape))
    return _OrdinaryTailBindings(context, input_name, input_shape,
                                 tuple(addresses), tuple(layouts), tuple(outputs))


def _witness_ordinary_address_restore(bindings):
    """Validate an idempotent named-address restore before consuming a source."""
    from .backprojection import _ResidentTensorRTRingFatalError

    for name, address in bindings.prior_addresses:
        if address != 0:
            continue
        context = bindings.context
        try:
            accepted = context.set_tensor_address(name, address)
        except Exception:
            if int(context.get_tensor_address(name)) != address:
                raise _ResidentTensorRTRingFatalError(
                    f'Ordinary TensorRT zero-address probe changed {name!r}')
            raise
        if int(context.get_tensor_address(name)) != address:
            raise _ResidentTensorRTRingFatalError(
                f'Ordinary TensorRT zero-address probe changed {name!r}')
        if not accepted:
            raise ValueError(f'Cannot restore ordinary TensorRT zero address for {name!r}')


def _set_ordinary_tail_shape(context, name, shape):
    if (not context.set_input_shape(name, shape)
            or tuple(map(int, context.get_tensor_shape(name))) != shape):
        raise RuntimeError(f'Ordinary TensorRT rejected shape {shape} for {name!r}')


def _set_ordinary_tail_address(context, name, address):
    if (not context.set_tensor_address(name, address)
            or int(context.get_tensor_address(name)) != address):
        raise RuntimeError(f'Ordinary TensorRT rejected address for {name!r}')


def _check_ordinary_tail_layout(bindings, input_shape):
    context = bindings.context
    if tuple(map(int, context.get_tensor_strides(bindings.input_name))) != _dense_strides(input_shape):
        raise RuntimeError('Ordinary TensorRT tail input strides differ from the engine')
    for name, _, shape in bindings.outputs:
        if (tuple(map(int, context.get_tensor_shape(name))) != shape
                or tuple(map(int, context.get_tensor_strides(name))) != _dense_strides(shape)):
            raise RuntimeError(f'Ordinary TensorRT tail output layout changed for {name!r}')


def _restore_ordinary_tail_bindings(bindings):
    """Restore the actual context state after its producer/reader fence."""
    context = bindings.context
    if tuple(map(int, context.get_tensor_shape(bindings.input_name))) != bindings.input_shape:
        _set_ordinary_tail_shape(context, bindings.input_name, bindings.input_shape)
    for name, address in bindings.prior_addresses:
        if int(context.get_tensor_address(name)) != address:
            _set_ordinary_tail_address(context, name, address)
    for name, shape, strides in bindings.prior_layouts:
        if (tuple(map(int, context.get_tensor_shape(name))) != shape
                or tuple(map(int, context.get_tensor_strides(name))) != strides):
            raise RuntimeError(f'Ordinary TensorRT did not restore the prior layout for {name!r}')


def _probe_ordinary_tail_shape(bindings, input_shape):
    """Prove the actual requested tail layout without enqueueing any work."""
    from .backprojection import _ResidentTensorRTRingFatalError

    try:
        _set_ordinary_tail_shape(bindings.context, bindings.input_name, input_shape)
        _check_ordinary_tail_layout(bindings, input_shape)
    finally:
        try:
            _restore_ordinary_tail_bindings(bindings)
        except Exception as error:
            raise _ResidentTensorRTRingFatalError(
                'Ordinary TensorRT tail preflight could not restore the original context') from error


class _ForwardSlot:
    def __init__(self, torch, engine, device):
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT did not allocate an execution context')
        self.stream = torch.cuda.Stream(device=device)
        self.infer_done = torch.cuda.Event(blocking=False)
        self.read_done = torch.cuda.Event(blocking=False)
        self.read_pending = False
        self.unfenced_reader = None
        self.rows = 0
        self.outputs = ()
        self.inputs = ()
        self.graph_input = None
        self.infer_graph = None
        if not callable(getattr(self.context, 'execute_async_v3', None)):
            raise ValueError('TensorRT batch bridge requires named async bindings')


class _BatchedForwardExecutor:
    def __init__(self, backend, engine, plan, device, task, *, capture_graphs=False):
        import torch
        from .backprojection import _engine_float_binding_dtype

        self.torch = torch
        self.backend = backend
        self.engine = engine
        self.plan = plan
        self.device = device
        self.task = task
        self.input_dtype = _engine_float_binding_dtype(engine, plan.input_name, torch)
        self.output_dtypes = tuple(_engine_float_binding_dtype(engine, name, torch)
                                   for name in plan.output_names)
        self.slots = []
        self.validated_rows = set()
        self.capture_graphs = bool(capture_graphs)
        self.graph_attempted = False
        self.infer_graph_count = 0
        self.tail_stream = None
        self.tail_owners = ()
        self.tail_bindings = None
        self.active = False
        try:
            with torch.cuda.device(device):
                self.slots.append(_ForwardSlot(torch, engine, device))
                self.slots.append(_ForwardSlot(torch, engine, device))
            contexts = tuple(slot.context for slot in self.slots)
            if contexts[0] is contexts[1] or any(
                context is getattr(backend, 'context', None) for context in contexts
            ):
                raise ValueError('TensorRT batch bridge requires two independent contexts')
            for slot in self.slots:
                if (int(slot.context.active_optimization_profile) != 0
                        and slot.context.set_optimization_profile_async(
                            0, slot.stream.cuda_stream) is False):
                    raise RuntimeError('TensorRT could not select profile 0 on a private context')
        except BaseException:
            _discard(self)
            raise

    def _set_shape(self, slot, rows):
        if slot.rows == rows:
            return
        # Shape mutation must follow completion of both inference and the
        # decoder's use of the old slots. This happens only at a shape change.
        slot.stream.synchronize()
        shape = (rows, *self.plan.input_shape[1:])
        if self.plan.dynamic and slot.context.set_input_shape(self.plan.input_name, shape) is False:
            raise RuntimeError(f'TensorRT rejected input shape {shape}')
        outputs = []
        shapes = [tuple(int(value) for value in slot.context.get_tensor_shape(name))
                  for name in self.plan.output_names]
        if any(not dims or dims[0] != rows or min(dims) < 1 for dims in shapes):
            raise ValueError(f'TensorRT returned unresolved or non-batched outputs {shapes}')
        if self.task == 'semantic':
            if len(shapes[0]) != 4 or shapes[0][1] not in (1, 2):
                raise ValueError(f'TensorRT semantic output is not raw binary logits: {shapes}')
        elif len(shapes[0]) != 3 or len(shapes[1]) != 4 or (
            shapes[0][1] != 4 + max(1, len(getattr(self.backend, 'names', None) or ())) + shapes[1][1]
        ):
            raise ValueError(f'TensorRT output does not match the detector head/proto layout: {shapes}')
        for index, (name, shape, dtype) in enumerate(zip(self.plan.output_names, shapes, self.output_dtypes)):
            previous = slot.outputs[index] if slot.outputs else None
            if previous is not None and previous.shape[1:] == shape[1:] and previous.shape[0] >= rows:
                owner = previous
            else:
                owner = self.torch.empty(shape, dtype=dtype, device=self.device)
            if tuple(slot.context.get_tensor_strides(name)) != tuple(owner[:rows].stride()):
                raise ValueError(f'TensorRT output strides are incompatible with torch for {name!r}')
            if slot.context.set_tensor_address(name, owner.data_ptr()) is False:
                raise RuntimeError(f'TensorRT rejected output address for {name!r}')
            outputs.append(owner)
        slot.outputs = tuple(outputs)
        slot.rows = rows

    def _check_input(self, tensor, rows):
        if (not tensor.is_cuda or tensor.device != self.device or tensor.dtype != self.input_dtype
                or not tensor.is_contiguous()
                or tuple(tensor.shape) != (rows, *self.plan.input_shape[1:])):
            raise RuntimeError(f'TensorRT resident batch input has unexpected shape or dtype: {tensor.shape}')

    def _bind_input(self, slot, tensor):
        if tuple(slot.context.get_tensor_strides(self.plan.input_name)) != tuple(tensor.stride()):
            raise ValueError('TensorRT input strides are incompatible with torch')
        if slot.context.set_tensor_address(self.plan.input_name, tensor.data_ptr()) is False:
            raise RuntimeError('TensorRT rejected resident batch input address')

    @staticmethod
    def _execute(slot):
        if slot.context.execute_async_v3(stream_handle=slot.stream.cuda_stream) is False:
            raise RuntimeError('TensorRT resident batch enqueue failed')

    def submit(self, slot, model_input, execution_rows):
        with self.torch.cuda.stream(slot.stream):
            if slot.read_pending:
                slot.stream.wait_event(slot.read_done)
            if slot.infer_graph is None:
                self._set_shape(slot, execution_rows)
            elif execution_rows != slot.rows:
                raise RuntimeError('Cannot change shape or bindings on a captured TensorRT slot')
            tensor = model_input()[:execution_rows]
            self._check_input(tensor, execution_rows)
            slot.inputs = (tensor,)
            tensor.record_stream(slot.stream)
            if slot.infer_graph is None:
                self._bind_input(slot, tensor)
                self._execute(slot)
            else:
                slot.graph_input.copy_(tensor, non_blocking=True)
                slot.infer_graph.replay()
            slot.infer_done.record(slot.stream)
        return tensor

    def _capture_full_batch_graphs(self):
        """Warm up, capture and validate two private fixed-address full batches."""
        from .inference import _cuda_graph_capture_context
        from .runtime import runtime_telemetry

        self.graph_attempted = True
        self.drain()
        try:
            # Enqueue once after setting shape so deferred TensorRT initialization
            # and engine tactic selection cannot land inside the graph.
            for slot in self.slots:
                with self.torch.cuda.stream(slot.stream):
                    self._set_shape(slot, self.plan.input_shape[0])
                    slot.graph_input = self.torch.zeros(
                        self.plan.input_shape, dtype=self.input_dtype, device=self.device)
                    self._bind_input(slot, slot.graph_input)
                    self._execute(slot)
                slot.stream.synchronize()
            for slot in self.slots:
                slot.infer_graph = self.torch.cuda.CUDAGraph()
                with _cuda_graph_capture_context(self.torch, slot.infer_graph, slot.stream):
                    self._execute(slot)
                slot.stream.synchronize()
            # Prove independent concurrent replays before sources can advance.
            for slot in self.slots:
                with self.torch.cuda.stream(slot.stream):
                    slot.infer_graph.replay()
            self.drain()
        except Exception as error:
            # If the streams cannot be fenced, admission raises and the worker
            # retains their unsettled owners. Never use eager on an unsafe stream.
            self.drain()
            for slot in self.slots:
                slot.infer_graph = None
                slot.graph_input = None
            runtime_telemetry().fallback('trt_batch.graph_capture', error)
        else:
            self.infer_graph_count = len(self.slots)
            self.validated_rows.add(self.plan.input_shape[0])

    def validate(self, execution_sizes):
        full_batch = self.plan.input_shape[0]
        if self.capture_graphs and not self.graph_attempted and full_batch in execution_sizes:
            self._capture_full_batch_graphs()
        if self.infer_graph_count:
            # The ordinary named-I/O backend owns the dynamic tail. Never
            # reconfigure a captured private context or make a shape bank.
            return
        # The established eager bridge still admits short dynamic private
        # batches, including when graph capture is disabled or unavailable.
        for rows in sorted(set(execution_sizes) - self.validated_rows, reverse=True):
            for slot in self.slots:
                self.submit(slot, lambda: self.torch.zeros(
                    (rows, *self.plan.input_shape[1:]), dtype=self.input_dtype, device=self.device), rows)
            for slot in self.slots:
                slot.stream.synchronize()
                slot.inputs = ()
            self.validated_rows.add(rows)

    def submit_tail(self, model_input, execution_rows):
        # Retain the producer until the consumer inherits its event. Context
        # updates and storage owners survive through errors as well as success.
        self.tail_stream = self.torch.cuda.default_stream(self.device)
        with self.torch.cuda.stream(self.tail_stream):
            tensor = model_input()[:execution_rows]
            self.tail_owners = (tensor,)
            self._check_input(tensor, execution_rows)
            bindings = _require_ordinary_tail_storage(
                self.backend, self.engine, self.plan, execution_rows, self.device, torch_mod=self.torch)
            self.tail_bindings = bindings
            context = bindings.context
            input_shape = tuple(map(int, tensor.shape))
            _set_ordinary_tail_shape(context, bindings.input_name, input_shape)
            _check_ordinary_tail_layout(bindings, input_shape)
            if tuple(tensor.stride()) != _dense_strides(input_shape):
                raise RuntimeError('Ordinary TensorRT tail input strides differ from the engine')
            outputs = tuple(owner.as_strided(shape, _dense_strides(shape))
                            for _, owner, shape in bindings.outputs)
            # as_strided preserves each output's storage and offset without
            # resizing the owner's Tensor or editing AutoBackend.binding_addrs.
            self.tail_owners = (tensor, outputs)
            _set_ordinary_tail_address(context, bindings.input_name, int(tensor.data_ptr()))
            for (name, _, _), data in zip(bindings.outputs, outputs):
                _set_ordinary_tail_address(context, name, int(data.data_ptr()))
            if not context.execute_async_v3(stream_handle=int(self.tail_stream.cuda_stream)):
                raise RuntimeError('Ordinary TensorRT tail enqueue failed')
        ready = self.torch.cuda.Event(blocking=False)
        self.tail_owners = (tensor, outputs, ready)
        ready.record(self.tail_stream)
        reader = self.torch.cuda.current_stream(self.device)
        reader.wait_event(ready)
        self.tail_stream = reader
        return tensor, outputs

    def drain_tail(self):
        if self.tail_stream is not None:
            self.tail_stream.synchronize()
            if self.tail_bindings is not None:
                _restore_ordinary_tail_bindings(self.tail_bindings)
            self.tail_stream = None
            self.tail_owners = ()
            self.tail_bindings = None

    def drain(self):
        self.drain_tail()
        for slot in self.slots:
            slot.stream.synchronize()
            if slot.unfenced_reader is not None:
                # Event recording itself can fail after kernels were submitted.
                # Keep the reader and bindings until that stream is known idle.
                slot.unfenced_reader.synchronize()
                slot.unfenced_reader = None
            if slot.read_pending:
                slot.read_done.synchronize()
                slot.read_pending = False

    def close(self):
        self.drain()
        self.slots.clear()


_CACHE_LOCK = threading.Lock()
_CACHE = {}
_UNSETTLED = []


def _discard(executor):
    from .backprojection import _ResidentTensorRTRingFatalError

    key = id(executor.backend)
    with _CACHE_LOCK:
        if _CACHE.get(key) is executor:
            del _CACHE[key]
    try:
        executor.close()
    except BaseException as error:
        with _CACHE_LOCK:
            _UNSETTLED.append(executor)
        raise _ResidentTensorRTRingFatalError('Unable to settle batched TensorRT bindings') from error


def batched_resident_trt_retirement_ready():
    """Check ownership without clearing cache entries or touching CUDA."""
    with _CACHE_LOCK:
        if _UNSETTLED or any(item.active for item in _CACHE.values()):
            raise RuntimeError('TensorRT batch bridge is active or unsettled at retirement')
        return len(_CACHE)


def release_batched_resident_trt_cache():
    """Release drained TensorRT owners before the worker retires its detector."""
    batched_resident_trt_retirement_ready()
    with _CACHE_LOCK:
        entries = tuple(_CACHE.values())
    for entry in entries:
        _discard(entry)
    return len(entries)


def shutdown_batched_resident_trt_cache():
    """Best-effort worker-exit fence while retaining unsettled objects."""
    with _CACHE_LOCK:
        entries = tuple(_CACHE.values())
    for entry in entries:
        try:
            _discard(entry)
        except RuntimeError as error:
            print(f'Warning: batched TensorRT shutdown could not settle bindings ({error}).')


def try_batched_resident_trt(predictor, source, cfg):
    """Get an admitted runtime or leave the unchanged direct backend available."""
    from .backprojection import (
        _ResidentTensorRTRingFatalError,
        _trt_engine_from_autobackend,
        resident_trt_pipeline_persistence_enabled,
    )
    from .cuda_backend import GpuRenderedYoloSource, GpuTileRenderedYoloSource, native_trt_ring_enabled
    from .inference import resident_trt_cuda_graphs_enabled, resident_trt_ring_enabled

    backend = getattr(predictor, 'model', None)
    task = str(getattr(cfg, 'task', 'segment'))
    enabled = (env_flag('YOLO_TTA_SEMANTIC_TRT_RING', True) if task == 'semantic'
               else resident_trt_ring_enabled())
    batch = int(getattr(cfg, 'batch', 1))
    if (not enabled or not resident_trt_pipeline_persistence_enabled()
            or not isinstance(source, (GpuRenderedYoloSource, GpuTileRenderedYoloSource))
            or getattr(getattr(source, 'engine', None), '_mode', '') != 'resident'
            or source.bs != batch or source.nf <= 0
            or not source.engine.device.type == 'cuda'
            or callable(getattr(source, 'restore_prediction', None))
            or callable(getattr(source, 'restore_prediction_planes', None))):
        return None
    family = str(source.view.family)
    if family in ('radial', 'spherical') and not native_trt_ring_enabled(family):
        return None
    engine = _trt_engine_from_autobackend(backend)
    if engine is None or not callable(getattr(engine, 'get_tensor_shape', None)):
        return None
    if batch == 1 and not bool(getattr(backend, 'dynamic', False)):
        return None  # Keep the established batch-one static rings.
    shape = (batch, int(source.channel_count), int(source.out_size), int(source.out_size))
    observations = int(source.nf) + int(source.azimuthal_padding_count)
    executor = None
    key = id(backend)
    try:
        plan = _binding_plan(backend, engine, shape, task)
        # Generic dynamic tails require the named-I/O AutoBackend, which
        # allocates its reusable output storage at profile MAX, not legacy OPT.
        supports_generic_tail = (
            not hasattr(engine, 'num_bindings') and bool(getattr(backend, 'dynamic', False))
            and int(getattr(getattr(backend, 'context', None), 'active_optimization_profile', 0)) == 0
        )
        graphs_enabled = (env_flag('YOLO_TTA_SEMANTIC_TRT_GRAPHS', True) if task == 'semantic'
                          else resident_trt_cuda_graphs_enabled())
        with _CACHE_LOCK:
            executor = _CACHE.get(key)
        if executor is not None and executor.active:
            raise _ResidentTensorRTRingFatalError('A second source attempted to use the active TensorRT batch bridge')
        if graphs_enabled and supports_generic_tail and plan.min_batch < batch:
            try:
                tail_bindings = _require_ordinary_tail_storage(
                    backend, engine, plan, batch - 1, source.engine.device)
                _witness_ordinary_address_restore(tail_bindings)
                observed_tail = observations % batch
                if observed_tail:
                    execution_rows = plan.execution_rows(observed_tail)
                    if execution_rows < batch:
                        actual_tail = _require_ordinary_tail_storage(
                            backend, engine, plan, execution_rows, source.engine.device)
                        _probe_ordinary_tail_shape(actual_tail, (execution_rows, *plan.input_shape[1:]))
            except _ResidentTensorRTRingFatalError:
                raise
            except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as error:
                from .runtime import runtime_telemetry
                runtime_telemetry().fallback('trt_batch.ordinary_tail_admission', error)
                supports_generic_tail = False
        capture_graphs = bool(graphs_enabled and (not plan.dynamic or supports_generic_tail))
        if executor is not None and (executor.engine is not engine or executor.plan != plan
                                     or executor.device != source.engine.device or executor.task != task
                                     or executor.capture_graphs != capture_graphs):
            _discard(executor)
            executor = None
        if executor is None:
            executor = _BatchedForwardExecutor(
                backend, engine, plan, source.engine.device, task, capture_graphs=capture_graphs)
            with _CACHE_LOCK:
                _CACHE[key] = executor
        sizes = [batch] if observations >= batch else []
        tail = observations % batch
        if tail:
            sizes.append(plan.execution_rows(tail))
        executor.validate(sizes)
    except _ResidentTensorRTRingFatalError:
        raise
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        if executor is not None:
            _discard(executor)
        from .runtime import runtime_telemetry
        runtime_telemetry().fallback('trt_batch.admission', exc)
        return None
    return executor


class PrivateSlotOutputs(tuple):
    """Views of a private TRT slot, readable on one stream until iteration resumes."""

    def __new__(cls, outputs, torch, reader_stream):
        values = super().__new__(cls, outputs)
        values.torch = torch
        values.reader_stream = reader_stream
        return values

    def reader_context(self):
        return self.torch.cuda.stream(self.reader_stream)


def batched_resident_trt_outputs(executor, predictor, source):
    """Yield decoder-ready batches while owning the alternate CUDA binding slot."""
    from .backprojection import _ResidentTensorRTRingFatalError
    from .inference import _mark_native_fanout_consumed
    from .runtime import runtime_telemetry

    torch = executor.torch
    pending = deque()
    batch = executor.plan.input_shape[0]
    observations = int(source.nf) + int(source.azimuthal_padding_count)
    submitted = 0
    forwards = 0
    graph_forwards = 0
    generic_tail_forwards = 0
    executed_rows = 0
    executor.active = True
    success = False

    def retire(slot, tensor, observed_rows, rendered_rows):
        stream = torch.cuda.current_stream(executor.device)
        stream.wait_event(slot.infer_done)
        slot.unfenced_reader = stream
        try:
            output = PrivateSlotOutputs((value[:observed_rows] for value in slot.outputs), torch, stream)
            yield tensor[:observed_rows], output, rendered_rows
        finally:
            # On a generator error/close the partially consumed decoder may
            # already have issued kernels reading these bindings.
            slot.read_done.record(stream)
            slot.read_pending = True
            slot.unfenced_reader = None

    try:
        _mark_native_fanout_consumed(source)
        for _, images, _ in iter(source):
            observed_rows = min(batch, observations - submitted)
            if observed_rows <= 0:
                raise RuntimeError('Resident source yielded more batches than its observation contract')
            execution_rows = executor.plan.execution_rows(observed_rows)
            rendered_rows = len(images)
            if rendered_rows != batch:
                raise RuntimeError('Resident source violated its configured render batch shape')
            submitted += observed_rows
            forwards += 1
            executed_rows += execution_rows
            if executor.infer_graph_count and execution_rows < batch:
                while pending:
                    yield from retire(*pending.popleft())
                executor.drain()
                tensor, outputs = executor.submit_tail(lambda: predictor.preprocess(images), execution_rows)
                generic_tail_forwards += 1
                try:
                    yield tensor[:observed_rows], tuple(value[:observed_rows] for value in outputs), rendered_rows
                finally:
                    # No private slot owns this tail. Finish its consumer reads
                    # before handing the ordinary context back or freeing it.
                    executor.drain_tail()
                continue
            slot = executor.slots[(forwards - 1) & 1]
            tensor = executor.submit(slot, lambda: predictor.preprocess(images), execution_rows)
            pending.append((slot, tensor, observed_rows, rendered_rows))
            graph_forwards += int(bool(executor.infer_graph_count))
            if len(pending) == 2:
                yield from retire(*pending.popleft())
        if submitted != observations:
            raise RuntimeError(f'Resident source supplied {submitted}/{observations} observations')
        while pending:
            yield from retire(*pending.popleft())
        source._tta_batched_trt_forward_stats = {
            'forwards': forwards, 'observations': observations, 'executed_rows': executed_rows,
            'wrapped_seam_rows': int(source.azimuthal_padding_count),
            'infer_graphs': executor.infer_graph_count, 'graph_forwards': graph_forwards,
            'generic_tail_forwards': generic_tail_forwards,
        }
        success = True
        runtime_telemetry().add('trt_batch.forwards', forwards)
        runtime_telemetry().add('trt_batch.observations', observations)
        runtime_telemetry().add('trt_batch.executed_rows', executed_rows)
        runtime_telemetry().add('trt_batch.graph_forwards', graph_forwards)
        runtime_telemetry().add('trt_batch.generic_tail_forwards', generic_tail_forwards)
    except Exception as error:
        raise _ResidentTensorRTRingFatalError(
            'Resident TensorRT batch failed after entering the source; replay is unsafe') from error
    finally:
        executor.active = False
        if not success:
            _discard(executor)
