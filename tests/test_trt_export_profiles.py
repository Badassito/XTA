"""Local TensorRT export profiles, mixed ONNX typing and versioned builder APIs."""
import sys
from types import SimpleNamespace

import pytest

from tools import export_local_trt_engine as exporter


@pytest.mark.parametrize('maximum,requested,legacy,expected', [
    (1, None, False, 1), (16, None, False, 8), (11, 3, False, 3),
    (16, None, True, 16), (8, 8, True, 8),
])
def test_batch_profile_choice(maximum, requested, legacy, expected):
    assert exporter._optimization_batch(maximum, requested, legacy_bindings=legacy) == expected


def test_legacy_profile_cannot_exceed_its_output_allocation_optimum():
    with pytest.raises(ValueError, match='equal to --max-batch'):
        exporter._optimization_batch(16, 8, legacy_bindings=True)


def test_trt11_missing_modelopt_refuses_before_creating_partial_artifacts(tmp_path, monkeypatch, capsys):
    output = tmp_path / 'not-created'
    monkeypatch.setattr(sys, 'argv', ['export', '--model', str(tmp_path / 'model.pt'),
                                    '--output-dir', str(output)])
    monkeypatch.setitem(sys.modules, 'tensorrt', SimpleNamespace(__version__='11.2.1.2'))
    def missing(_name):
        raise exporter.distribution_metadata.PackageNotFoundError('nvidia-modelopt')
    monkeypatch.setattr(exporter.distribution_metadata, 'version', missing)
    with pytest.raises(SystemExit) as failure:
        exporter.main()
    assert failure.value.code == 2
    assert 'nvidia-modelopt[onnx]' in capsys.readouterr().err
    assert not output.exists()


def _onnx_pair(tmp_path):
    onnx = pytest.importorskip('onnx')
    from onnx import TensorProto as T, helper as h

    inp = h.make_tensor_value_info('images', T.FLOAT, ['batch', 1, 8, 8])
    head = h.make_tensor_value_info('output0', T.FLOAT, ['batch', 1, 64])
    proto = h.make_tensor_value_info('output1', T.FLOAT, ['batch', 1, 8, 8])
    shape = h.make_tensor('shape', T.INT64, [3], [0, 1, 64])
    def save(path, typed):
        nodes = ([h.make_node('Cast', ['images'], ['low'], to=T.FLOAT16),
                  h.make_node('Cast', ['low'], ['output1'], to=T.FLOAT)] if typed else
                 [h.make_node('Identity', ['images'], ['output1'])])
        nodes.append(h.make_node('Reshape', ['output1', 'shape'], ['output0']))
        graph = h.make_graph(nodes, 'segmentation-fixture', [inp], [head, proto], initializer=[shape])
        onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid('', 17)]), path)
    fp32, mixed = tmp_path/'source.onnx', tmp_path/'source.fp16.onnx'
    save(fp32, False)
    save(mixed, True)
    return onnx, fp32, mixed


def test_mixed_graph_preserves_public_types_and_low_precision(tmp_path):
    onnx, fp32, mixed = _onnx_pair(tmp_path)
    exporter._check_mixed_onnx(onnx, mixed, (1, 8, 8), True)
    with pytest.raises(RuntimeError, match='no FP16'):
        exporter._check_mixed_onnx(onnx, fp32, (1, 8, 8), True)
    model = onnx.load(mixed)
    model.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
    onnx.save(model, mixed)
    with pytest.raises(RuntimeError, match='FP32'):
        exporter._check_mixed_onnx(onnx, mixed, (1, 8, 8), True)


@pytest.mark.parametrize('strongly_typed', [False, True])
def test_versioned_builds_share_graph_and_use_only_valid_precision_apis(tmp_path, strongly_typed):
    import hashlib
    from pathlib import Path

    _onnx, fp32, mixed = _onnx_pair(tmp_path)
    src = mixed if strongly_typed else fp32
    seen, profiles, precision_flags, dtype_writes = [], [], [], []
    class Output:
        @property
        def dtype(self):
            return 'float32'
        @dtype.setter
        def dtype(self, val):
            assert not strongly_typed
            dtype_writes.append(val)
    class Network:
        num_inputs, num_outputs = 1, 2
        def __init__(self):
            self.input = SimpleNamespace(name='images', shape=(-1, 1, 8, 8))
        def get_input(self, index):
            return self.input
        def get_output(self, index):
            return Output()
    class Parser:
        def __init__(self, network, logger):
            pass
        def parse_from_file(self, path):
            assert strongly_typed
            seen.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
            return True
        def parse(self, data):
            assert not strongly_typed
            seen.append(hashlib.sha256(data).hexdigest())
            return True
    class Config:
        def set_memory_pool_limit(self, key, value):
            assert value == 2**30
        def set_flag(self, flag):
            assert not strongly_typed
            precision_flags.append(flag)
        def add_optimization_profile(self, prof):
            return 0
    class Builder:
        def __init__(self, logger):
            pass
        def create_network(self, flags):
            assert flags == (0 if strongly_typed else 1)
            self.network = Network()
            return self.network
        def create_builder_config(self):
            return Config()
        def create_optimization_profile(self):
            return SimpleNamespace(set_shape=lambda *args: profiles.append(args))
        def build_serialized_network(self, network, config):
            return str(network.input.shape[0]).encode()
    names = ('images', 'output0', 'output1')
    class Engine:
        num_io_tensors = 3
        def __init__(self, batch):
            self.batch = batch
        def get_tensor_shape(self, name):
            return (self.batch, *((1,64) if name == 'output0' else (1,8,8)))
        def get_tensor_name(self, i):
            return names[i]
        def get_tensor_dtype(self, name):
            return 'float32'
        def create_execution_context(self):
            ctx = Engine(self.batch)
            def set_shape(name, shape):
                ctx.batch = shape[0]
                return True
            ctx.set_input_shape = set_shape
            return ctx
    class Logger:
        WARNING = 2
        def __init__(self, level):
            pass
    trt = SimpleNamespace(Logger=Logger, Builder=Builder, OnnxParser=Parser,
                          MemoryPoolType=SimpleNamespace(WORKSPACE=0), float32='float32',
                          Runtime=lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda data: Engine(int(data))))
    if not strongly_typed:
        trt.NetworkDefinitionCreationFlag = SimpleNamespace(EXPLICIT_BATCH=0)
        trt.BuilderFlag = SimpleNamespace(FP16='fp16')
    outputs = ((1,1,64), (1,1,8,8))
    for fixed, optimum, maximum in ((None, 8, 16), (8, 8, 8), (1, 1, 1)):
        plan, bindings, _ = exporter._build_plan(trt, src, (1,8,8), outputs, fixed=fixed, optimum=optimum,
                                                maximum=maximum, workspace_gib=1, strongly_typed=strongly_typed)
        assert int(plan) == (fixed or -1)
        assert [b['shape'][0] for b in bindings] == [fixed or -1] * 3
    assert len(set(seen)) == 1 and len(seen) == 3
    assert profiles == [('images', (1,1,8,8), (8,1,8,8), (16,1,8,8))]
    assert len(precision_flags) == (0 if strongly_typed else 3)
    assert len(dtype_writes) == (0 if strongly_typed else 6)


@pytest.mark.parametrize('maximum,controls,error', [
    (16, [8, 8], 'distinct'),
    (16, [8, 17], '1 <= B <= max-batch'),
    (16, [0], '1 <= B <= max-batch'),
    (1, [1], 'dynamic primary'),
])
def test_static_control_validation_before_creating_artifacts(tmp_path, monkeypatch, capsys, maximum, controls, error):
    dest = tmp_path / 'absent'
    args = ['export', '--model', 'unused.pt', '--output-dir', str(dest), '--max-batch', str(maximum)]
    for size in controls:
        args.extend(['--also-static-batch', str(size)])
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(SystemExit) as failure:
        exporter.main()
    assert failure.value.code == 2 and error in capsys.readouterr().err
    assert not dest.exists()


@pytest.mark.parametrize('controls', [(8,), (8, 1), (1, 8)])
def test_existing_last_control_refused_before_any_build(tmp_path, monkeypatch, capsys, controls):
    marker = tmp_path / f'local-4090-256-fp16-static-b{controls[-1]}.engine'
    marker.write_bytes(b'keep')
    args = ['export', '--model', 'unused.pt', '--output-dir', str(tmp_path)]
    for size in controls:
        args.extend(['--also-static-batch', str(size)])
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setitem(sys.modules, 'tensorrt', SimpleNamespace(__version__='10.16.1.11', ICudaEngine=object))
    with pytest.raises(SystemExit) as failure:
        exporter.main()
    assert failure.value.code == 2 and 'Refusing to replace' in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [marker] and marker.read_bytes() == b'keep'
