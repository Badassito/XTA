"""Export a local FP16 segmentation validation engine with an explicit batch profile."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as distribution_metadata
import json
import os
from pathlib import Path
import time


def _optimization_batch(maximum: int, requested: int | None, *, legacy_bindings: bool) -> int:
    optimum = (maximum if legacy_bindings else min(8, maximum)) if requested is None else requested
    if not 1 <= optimum <= maximum:
        raise ValueError('Batch sizes must satisfy 1 <= opt-batch <= max-batch')
    if legacy_bindings and optimum != maximum:
        # The legacy Ultralytics adapter allocates outputs at profile OPT and
        # keeps their original addresses when resizing. MAX is safe for every lane count.
        raise ValueError('Legacy TensorRT binding adapters require --opt-batch equal to --max-batch')
    return optimum


def _check_mixed_onnx(onnx, path, image_shape, dynamic):
    """Check the precision policy and public bindings before an expensive build."""
    onnx.checker.check_model(str(path))
    graph = onnx.load(str(path), load_external_data=False).graph
    if [item.name for item in graph.input] != ['images'] or [item.name for item in graph.output] != ['output0', 'output1']:
        raise RuntimeError('Mixed-precision ONNX changed the segmentation binding names')
    for value, rank in zip((*graph.input, *graph.output), (4, 3, 4)):
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT or len(tensor.shape.dim) != rank:
            raise RuntimeError(f'Mixed-precision ONNX changed FP32 type or rank of {value.name}')
    dimensions = graph.input[0].type.tensor_type.shape.dim
    if (tuple(d.dim_value for d in dimensions[1:]) != image_shape
            or (not dimensions[0].dim_param if dynamic else dimensions[0].dim_value != 1)):
        raise RuntimeError('Mixed-precision ONNX changed the exported input shape')
    fp16 = onnx.TensorProto.FLOAT16
    if not (any(value.data_type == fp16 for value in graph.initializer)
            or any(node.op_type == 'Cast' and any(a.name == 'to' and a.i == fp16 for a in node.attribute)
                   for node in graph.node)):
        raise RuntimeError('ModelOpt produced no FP16 weights or casts in the exported model')


def _build_plan(trt, path, image_shape, output_shapes, *, fixed, optimum, maximum, workspace_gib, strongly_typed):
    """Build and verify one plan. Each call parses exactly the same read-only ONNX file."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0 if strongly_typed else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    parsed = parser.parse_from_file(str(path)) if strongly_typed else parser.parse(path.read_bytes())
    if not parsed:
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    configuration = builder.create_builder_config()
    configuration.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * 2**30))
    if not strongly_typed:
        configuration.set_flag(trt.BuilderFlag.FP16)
        for index in range(network.num_outputs):
            network.get_output(index).dtype = trt.float32
    images = network.get_input(0)
    declared = tuple(images.shape)
    if network.num_inputs != 1 or network.num_outputs != 2 or images.name != 'images':
        raise RuntimeError('Expected one images binding and segmentation head/prototype outputs')
    if fixed is None:
        if declared != (-1, *image_shape):
            raise RuntimeError(f'Expected only a dynamic batch dimension, got input {declared}')
        profile = builder.create_optimization_profile()
        accepted = profile.set_shape(images.name, (1, *image_shape), (optimum, *image_shape),
                                     (maximum, *image_shape))
        if accepted is False or configuration.add_optimization_profile(profile) < 0:
            raise RuntimeError('TensorRT rejected the requested batch profile')
    elif declared == (-1, *image_shape):
        images.shape = (fixed, *image_shape)
    elif declared != (fixed, *image_shape):
        raise RuntimeError(f'Cannot build static batch {fixed} from input {declared}')
    started = time.perf_counter()
    plan = builder.build_serialized_network(network, configuration)
    seconds = time.perf_counter() - started
    if plan is None:
        raise RuntimeError('TensorRT failed to build the local validation engine')
    serialized = bytes(plan)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError('TensorRT could not deserialize the new plan')
    if tuple(engine.get_tensor_shape('images')) != (fixed if fixed is not None else -1, *image_shape):
        raise RuntimeError('TensorRT changed the declared engine batch or spatial dimensions')
    bindings = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        dtype = engine.get_tensor_dtype(name)
        if dtype != trt.float32:
            raise RuntimeError(f'Expected an FP32 engine binding for {name}, got {dtype}')
        bindings.append({'name': name, 'shape': list(engine.get_tensor_shape(name)), 'dtype': str(dtype)})
    context = engine.create_execution_context() if fixed is None else None
    for batch in (sorted({1, optimum, maximum}) if fixed is None else (fixed,)):
        if fixed is None and (context is None or not context.set_input_shape('images', (batch, *image_shape))):
            raise RuntimeError(f'TensorRT rejected batch {batch} from its own profile')
        shape_provider = context if fixed is None else engine
        for name, expected in zip(('output0', 'output1'), output_shapes):
            shape = tuple(shape_provider.get_tensor_shape(name))
            if shape != (batch, *expected[1:]):
                raise RuntimeError(f'Incorrect {name} shape at batch {batch}: {shape}')
    return serialized, bindings, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=256)
    parser.add_argument('--workspace-gib', type=float, default=1.)
    parser.add_argument('--max-batch', type=int, default=16,
                        help='Maximum supported batch; 1 writes a legacy static batch-one engine')
    parser.add_argument('--opt-batch', type=int, default=None,
                        help='TensorRT optimization batch (default min(8, max-batch); legacy binding adapters require max)')
    parser.add_argument('--also-static-batch', type=int, action='append', default=[], metavar='B',
                        help='Also build a fixed-B engine from the same graph; repeat for other batch sizes')
    args = parser.parse_args()
    if args.max_batch < 1 or (args.opt_batch is not None and not 1 <= args.opt_batch <= args.max_batch):
        parser.error('Batch sizes must satisfy 1 <= opt-batch <= max-batch')
    dynamic = args.max_batch > 1
    if any(not dynamic or not 1 <= fixed <= args.max_batch for fixed in args.also_static_batch):
        parser.error('--also-static-batch requires a dynamic primary export and 1 <= B <= max-batch')
    if len(args.also_static_batch) != len(set(args.also_static_batch)):
        parser.error('--also-static-batch sizes must be distinct')
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    if output.is_relative_to(root) or args.imgsz <= 0 or args.imgsz % 64 or args.workspace_gib <= 0:
        parser.error('Use task Scratch, a positive multiple-of-64 size, and positive workspace')
    import tensorrt as trt
    strongly_typed = int(trt.__version__.split('.', 1)[0]) >= 11
    modelopt_version = None
    if strongly_typed:
        from packaging.version import Version
        try:
            modelopt_version = distribution_metadata.version('nvidia-modelopt')
            if Version(modelopt_version) < Version('0.44'):
                raise ImportError(f'found ModelOpt {modelopt_version}')
            from modelopt.onnx import autocast  # check the optional ONNX stack before creating outputs
        except (distribution_metadata.PackageNotFoundError, ImportError) as error:
            parser.error(f'TensorRT 11 FP16 validation export requires nvidia-modelopt[onnx]>=0.44 ({error})')
    try:
        opt_batch = _optimization_batch(args.max_batch, args.opt_batch,
                                        legacy_bindings=hasattr(trt.ICudaEngine, 'num_bindings'))
    except ValueError as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    suffix = f'-b1-opt{opt_batch}-max{args.max_batch}' if dynamic else ''
    engine_path = output / f'local-4090-{args.imgsz}-fp16{suffix}.engine'
    onnx_path = engine_path.with_suffix('.onnx')
    builds = [(engine_path, None if dynamic else 1, opt_batch, args.max_batch)]
    for fixed in args.also_static_batch:
        static_path = output / f'local-4090-{args.imgsz}-fp16-static-b{fixed}.engine'
        builds.append((static_path, fixed, fixed, fixed))
    destinations = [onnx_path, *(path for path, *_ in builds), *(path.with_suffix('.json') for path, *_ in builds)]
    if strongly_typed:
        destinations.append(onnx_path.with_suffix('.fp16.onnx'))
    if any(destination.exists() for destination in destinations):
        parser.error('Refusing to replace an existing engine, receipt or ONNX export')
    config = output / 'ultralytics-config'
    config.mkdir(exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(config)
    os.environ['YOLO_AUTOINSTALL'] = 'false'

    import torch
    import onnx
    from ultralytics import YOLO
    from ultralytics.nn.modules import C2f, Detect

    torch.set_num_threads(2)
    model = YOLO(str(args.model.resolve())).model.eval().float().cuda()
    model = model.fuse(verbose=False, imgsz=(args.imgsz, args.imgsz))
    channels = next(m.in_channels for m in model.modules() if isinstance(m, torch.nn.Conv2d))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, Detect):
            if getattr(module, 'end2end', False):
                raise ValueError('Validation exporter requires a non-end-to-end segmentation head')
            module.export, module.dynamic, module.format = True, False, 'onnx'
            module.shape = None
        elif isinstance(module, C2f):
            module.forward = module.forward_split
    sample = torch.zeros((1, channels, args.imgsz, args.imgsz), device='cuda')
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model(sample)
        if (not isinstance(outputs, (tuple, list)) or len(outputs) != 2
                or outputs[0].ndim != 3 or outputs[1].ndim != 4):
            raise ValueError('Expected an exported segmentation head and prototype pair')
        shapes = [tuple(value.shape) for value in outputs]
        torch.onnx.export(model, sample, str(onnx_path), input_names=['images'],
                          output_names=['output0', 'output1'], opset_version=17,
                          dynamic_axes=({'images': {0: 'batch'}, 'output0': {0: 'batch'},
                                         'output1': {0: 'batch'}} if dynamic else None),
                          do_constant_folding=True, dynamo=False)
    export_seconds = time.perf_counter() - started
    onnx.checker.check_model(str(onnx_path))
    names = dict(model.names)
    stride = int(model.stride.max())
    del outputs, model, sample
    torch.cuda.empty_cache()

    image_shape = (channels, args.imgsz, args.imgsz)
    precision_graph = onnx_path
    precision_record = {}
    if strongly_typed:
        from ultralytics.utils.export.engine import modelopt_quantize_onnx
        # AutoCast's sample is CPU-generated. Seeding the CPU generator inside
        # its own scope keeps the validation conversion repeatable.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            precision_graph = Path(modelopt_quantize_onnx(
                str(onnx_path), quantize=16, shape=(1, *image_shape), dynamic=dynamic,
            ))
        _check_mixed_onnx(onnx, precision_graph, image_shape, dynamic)
        precision_record = {'precision_workflow': 'ultralytics_modelopt_mixed_fp16_keep_io_types',
                            'modelopt_version': modelopt_version, 'calibration_seed': 0,
                            'fp32_onnx': str(onnx_path),
                            'precision_onnx_sha256': hashlib.sha256(precision_graph.read_bytes()).hexdigest()}

    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    for path, fixed, optimum, maximum in builds:
        plan, bindings, build_seconds = _build_plan(
            trt, precision_graph, image_shape, shapes, fixed=fixed, optimum=optimum, maximum=maximum,
            workspace_gib=args.workspace_gib, strongly_typed=strongly_typed,
        )
        metadata = {'task': 'segment', 'batch': maximum, 'imgsz': [args.imgsz, args.imgsz],
                    'stride': stride, 'names': names, 'channels': channels,
                    'description': 'Local 4090 validation copy; not the H100 reference engine'}
        encoded = json.dumps(metadata).encode('utf-8')
        with path.open('xb') as destination:
            destination.write(len(encoded).to_bytes(4, 'little', signed=True))
            destination.write(encoded)
            destination.write(plan)
        result = {'engine': str(path), 'onnx': str(precision_graph), 'bindings': bindings,
                  'source_model_sha256': model_hash,
                  'engine_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
                  'tensorrt': trt.__version__, 'onnx_version': onnx.__version__,
                  'export_seconds': export_seconds, 'build_seconds': build_seconds,
                  'workspace_gib': args.workspace_gib,
                  'expected_outputs': [(fixed or 1, *shape[1:]) for shape in shapes],
                  'batch_profile': {'min': fixed or 1, 'opt': optimum, 'max': maximum}, **precision_record}
        with path.with_suffix('.json').open('x', encoding='utf-8') as receipt:
            receipt.write(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
