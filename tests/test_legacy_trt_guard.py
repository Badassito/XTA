from types import SimpleNamespace

import pytest

from XTA.trt_legacy_bindings import (
    _guard_legacy_dynamic_trt_forward,
    _guard_legacy_trt_stock_results,
)


class LegacyEngine:
    num_bindings = 3

    def __init__(self, outputs):
        self.names = ['images', *outputs]
        self.outputs = outputs

    def create_execution_context(self):
        raise AssertionError('the guard must never create or mutate a TensorRT context')

    def get_binding_index(self, name):
        return self.names.index(name)

    def get_profile_shape(self, profile, index):
        assert profile == index == 0
        return (1, 1, 32, 32), (8, 1, 64, 64), (16, 1, 128, 128)

    def get_binding_format(self, index):
        return 'LINEAR'

    def get_location(self, index):
        return 'DEVICE'

    def get_binding_shape(self, index):
        return self.outputs[self.names[index]]


class Storage:
    def __init__(self, capacity):
        self.capacity = capacity

    def nbytes(self):
        return self.capacity


class Tensor:
    def __init__(self, ptr, capacity):
        self.ptr = ptr
        self.storage = Storage(capacity)

    def data_ptr(self):
        return self.ptr

    def element_size(self):
        return 4

    def untyped_storage(self):
        return self.storage

    def storage_offset(self):
        return 0


@pytest.fixture(params=[
    {'head': (-1, 37, 100), 'proto': (-1, 32, 4, 5)},
    {'logits': (-1, 2, 64, 64)},
], ids=['segmentation', 'semantic'])
def backend(request):
    from math import prod

    outputs = request.param
    return SimpleNamespace(
        model=LegacyEngine(outputs), context=SimpleNamespace(active_optimization_profile=0),
        dynamic=True, output_names=tuple(outputs),
        bindings={name: SimpleNamespace(data=Tensor(index, 8 * prod(dims[1:]) * 4))
                  for index, (name, dims) in enumerate(outputs.items(), start=1)},
        binding_addrs={name: index for index, name in enumerate(outputs, start=1)},
    )


def test_smaller_batch_and_opt_batch_use_original_storage(backend):
    _guard_legacy_dynamic_trt_forward(backend, (1, 1, 64, 64))
    _guard_legacy_dynamic_trt_forward(backend, (8, 1, 64, 64))


@pytest.mark.parametrize('shape', [(9, 1, 64, 64), (1, 1, 65, 64), (1, 1, 64, 65)])
def test_in_profile_max_does_not_override_legacy_opt_allocation(backend, shape):
    with pytest.raises(RuntimeError, match='OPT.*--batch 1'):
        _guard_legacy_dynamic_trt_forward(backend, shape)


def test_stale_addresses_are_rejected_before_enqueuing_even_at_batch_one(backend):
    backend.bindings[backend.output_names[0]].data.ptr = 1000
    with pytest.raises(RuntimeError, match='stale TensorRT binding address'):
        _guard_legacy_dynamic_trt_forward(backend, (1, 1, 64, 64))


def test_real_output_storage_is_checked_even_when_opt_and_pointers_match(backend):
    backend.bindings[backend.output_names[-1]].data.storage.capacity -= 4
    with pytest.raises(RuntimeError, match='only .* bytes allocated'):
        _guard_legacy_dynamic_trt_forward(backend, (8, 1, 64, 64))


def test_stock_validation_uses_loaded_predictor_before_first_result(backend):
    calls = []

    def predict():
        calls.append('started')
        yield 'result'

    model = SimpleNamespace(predictor=SimpleNamespace(model=backend))
    results = predict()
    with pytest.raises(RuntimeError, match='OPT'):
        _guard_legacy_trt_stock_results(
            results, model, SimpleNamespace(batch=9, input_channels=1), 64)
    assert calls == []
    assert _guard_legacy_trt_stock_results(
        results, model, SimpleNamespace(batch=8, input_channels=1), 64) is results
    assert next(results) == 'result'


def test_static_named_and_non_trt_backends_are_untouched():
    modern = SimpleNamespace(create_execution_context=lambda: None)
    _guard_legacy_dynamic_trt_forward(SimpleNamespace(dynamic=True, model=modern), (16, 1, 64, 64))
    _guard_legacy_dynamic_trt_forward(SimpleNamespace(dynamic=False, model=LegacyEngine({})), (16, 1, 64, 64))
    _guard_legacy_dynamic_trt_forward(SimpleNamespace(dynamic=True, model=object()), (16, 1, 64, 64))
