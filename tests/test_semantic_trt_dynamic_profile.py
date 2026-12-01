from types import SimpleNamespace
import os

import pytest

from XTA import semantic_trt


class BatchProfile:
    num_io_tensors = 2

    def __init__(self, *, output_batch=-1, max_size=16):
        self.output_batch = output_batch
        self.max_size = max_size

    def get_tensor_name(self, index):
        return ('images', 'logits')[index]

    def get_tensor_format(self, name):
        return 'TensorFormat.LINEAR'

    def get_tensor_location(self, name):
        return 'TensorLocation.DEVICE'

    def get_tensor_shape(self, name):
        return (-1, 1, 16, 16) if name == 'images' else (self.output_batch, 2, 8, 8)

    def get_tensor_profile_shape(self, name, index):
        assert (name, index) == ('images', 0)
        return [(1, 1, 16, 16), (8, 1, 16, 16), (16, 1, self.max_size, self.max_size)]


def test_resolve_only_supported_batch_and_output_axes():
    model = SimpleNamespace(input_name='images', output_names=['logits'])
    for batch in (1, 3, 8, 11, 16):
        plan = semantic_trt.semantic_trt_binding_plan(model, BatchProfile(),
                                                     batch=batch, channels=1, out_size=16)
        assert plan.input_shape == (batch, 1, 16, 16)
        assert plan.output_shape == (batch, 2, 8, 8)
    for engine, batch in ((BatchProfile(), 17), (BatchProfile(max_size=32), 8),
                          (BatchProfile(output_batch=1), 8)):
        with pytest.raises(ValueError):
            semantic_trt.semantic_trt_binding_plan(model, engine, batch=batch, channels=1, out_size=16)
    vectorized = BatchProfile()
    vectorized.get_tensor_format = lambda name: 'TensorFormat.CHW2' if name == 'logits' else 'TensorFormat.LINEAR'
    with pytest.raises(ValueError, match='linear device'):
        semantic_trt.semantic_trt_binding_plan(model, vectorized, batch=8, channels=1, out_size=16)


def test_two_contexts_execute_dynamic_batches_and_discard_only_repeat_lanes(monkeypatch):
    if os.environ.get('XTA_TEST_REAL_TRT') != '1':
        pytest.skip('set XTA_TEST_REAL_TRT=1 to build and execute the TensorRT fixture')
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA and TensorRT')
    trt = pytest.importorskip('tensorrt')
    monkeypatch.setenv('YOLO_TTA_SEMANTIC_TRT_RING', '1')
    monkeypatch.setenv('YOLO_TTA_SEMANTIC_TRT_GRAPHS', '1')
    monkeypatch.setattr(semantic_trt, '_CACHE', {})
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 11 removed the legacy flag and always uses explicit batch.
    flags = 0
    if int(trt.__version__.split('.', 1)[0]) < 11:
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    image = network.add_input('images', trt.float32, (-1, 1, 16, 16))
    activation = network.add_activation(image, trt.ActivationType.RELU).get_output(0)
    activation.name = 'logits'
    network.mark_output(activation)
    profile = builder.create_optimization_profile()
    profile.set_shape('images', (1, 1, 16, 16), (8, 1, 16, 16), (16, 1, 16, 16))
    config = builder.create_builder_config()
    assert config.add_optimization_profile(profile) == 0
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    backend = SimpleNamespace(model=engine, dynamic=True, device='cuda:0', input_name='images',
                              output_names=['logits'])

    class Batch(list):
        pass

    class Source:
        def __init__(self, images, batch):
            self.frames = images
            self.bs = batch

        def __iter__(self):
            for start in range(0, len(self.frames), self.bs):
                indices = [min(i, len(self.frames) - 1) for i in range(start, start + self.bs)]
                payload = Batch(indices)
                payload._tta_gpu_tensor = self.frames[indices]
                payload._tta_gpu_ready_event = torch.cuda.Event()
                payload._tta_gpu_ready_event.record()
                yield None, payload, None

    try:
        for batch in (1, 3, 8, 11, 16):
            count = 2 * batch + 1
            frames = torch.arange(count * 256, dtype=torch.float32, device='cuda').view(count, 1, 16, 16)
            frames = frames - 128
            observed = []
            seen = []
            def consume(logits, specs, _stream):
                for values, spec in zip(logits, specs):
                    if spec is not None:
                        seen.append(spec.task_index)
                        observed.append(values.clone())
            stats = semantic_trt.try_semantic_trt_ring(
                SimpleNamespace(model=backend), Source(frames, batch),
                SimpleNamespace(batch=batch, input_channels=1), num_frames=count,
                out_size=16, consume_batch=consume,
            )
            assert stats is not None and stats['semantic_trt_ring_frames'] == count
            assert stats['semantic_trt_ring_batches'] == 3
            assert seen == list(range(count))
            assert torch.equal(torch.stack(observed), frames.relu())
        # A one-frame cylinder wraps twice in B=3. Give each lane a distinct
        # square so losing a wrapped observation or its inverse horizontal
        # transform causes a different decoded mask.
        import numpy as np
        from XTA import inference
        from XTA.geometry import batch_result_frame_spec_for_view
        # The production CUDA worker publishes this setting on initialization;
        # a standalone helper otherwise intentionally defaults to CPU masks.
        monkeypatch.setattr(inference, '_RETINA_MASK_PROCESSOR_IS_CPU', None)
        inference.set_retina_mask_processor('gpu')
        class SeamSource(Source):
            channel_count = 1
            azimuthal_padding_count = 2
            def result_frame_spec(self, index):
                return batch_result_frame_spec_for_view(
                    SimpleNamespace(family='azimuthal', num_slices=1), index, num_frames=1, batch_size=3)
        source_frames = torch.zeros(3, 1, 16, 16, device='cuda')
        source_frames[0, 0, 1:3, 2:4] = 4
        source_frames[1, 0, 2:4, 3:5] = 4
        source_frames[2, 0, 3:5, 4:6] = 4
        mask = np.zeros((1, 16, 16), np.uint8)
        score = np.zeros_like(mask)
        padding = np.zeros((2, 16, 16), np.uint8)
        padding_score = np.zeros_like(padding)
        # Only the model/provider adapters are supplied; native CUDA decode,
        # worker target routing, retirement, and slot execution remain real.
        monkeypatch.setattr(inference, 'ensure_yolo_ready_for_predict', lambda *_: None)
        monkeypatch.setattr(inference, 'validate_yolo_model_input_channels', lambda *a, **kw: None)
        monkeypatch.setattr(inference, 'maybe_wrap_source_with_gpu_input_staging', lambda source, *_: source)
        monkeypatch.setattr(inference, '_ensure_predictor_for_direct_predict', lambda model, cfg: model.predictor)
        stats = inference.predict_source_and_accumulate(
            SimpleNamespace(predictor=SimpleNamespace(model=backend)), SeamSource(source_frames, 3),
            source_label='semantic-seam', num_frames=1, out_size=16,
            cfg=inference.PredictConfig(imgsz=16, conf=.75, device='cuda:0', quantize=16, task='semantic', batch=3),
            view_union_mm=mask, view_confmap_mm=score, native_h=16, native_w=16,
            M_out_to_native=np.eye(2, 3, dtype=np.float32),
            azimuthal_padding_union_mm=padding, azimuthal_padding_confmap_mm=padding_score,
        )
        assert stats['semantic_trt_ring_used'] == 1
        assert stats['semantic_trt_ring_frames'] == 1 and stats['azimuthal_padding_processed'] == 2
        expected = source_frames[:, 0].gt(0).cpu().numpy()
        np.testing.assert_array_equal(mask[0], expected[0])
        np.testing.assert_array_equal(padding[0], expected[1, :, ::-1])
        np.testing.assert_array_equal(padding[1], expected[2])
        # The live logits are +4 inside every square. All other logits are 0
        # and below the 0.75 cutoff. Compare the actual score, not just support.
        np.testing.assert_array_equal(score[0], np.uint8(250) * expected[0])
        np.testing.assert_array_equal(padding_score, np.uint8(250) * padding)
    finally:
        semantic_trt.release_semantic_trt_cache()
