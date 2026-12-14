"""Compare fused per-lane masks and confidence on an explicitly reserved GPU."""
import os
import pytest
from XTA import inference


@pytest.mark.parametrize('own_inputs', [True, False])
def test_adversarial_batch_exact_cuda_retina(monkeypatch, own_inputs):
    if os.environ.get('XTA_TEST_BATCHED_RETINA_CUDA') != '1':
        pytest.skip('requires explicit CUDA qualification')
    import torch

    device = torch.device('cuda:0')
    # Every detection occupies the same ROI. Distinct frame/anchor coefficients and
    # gate values exercise index bases, contested cells, and empty intervening frames.
    head = torch.zeros((5, 7, 4), dtype=torch.float16, device=device)
    head[:, 0:2] = 8
    head[:, 2:4] = 8
    head[0, 4] = torch.tensor([.5, .5, float('inf'), float('nan')], device=device)
    head[2, 4] = torch.tensor([.3, .7, .9, .2], device=device)
    head[3, 4] = .7
    head[4, 4, 1] = .5
    head[:, 5] = torch.tensor([1, -1, 1, -2], device=device)
    head[:, 6] = torch.tensor([1, 2, 1, -2], device=device)
    proto = torch.arange(5 * 2 * 4 * 4, dtype=torch.float32, device=device).reshape(5, 2, 4, 4)
    proto = (proto % 7 - 3) * 0.125
    image = torch.empty((5, 1, 16, 16), device=device)
    inference.set_gpu_flatten_conf_tracking(True)
    try:
        expected = [inference._build_direct_device_compacted_payload(h, p, image, .5)
                    for h, p in zip(head, proto)]
        snapshots = []
        raw_ptrs = {head.data_ptr(), proto.data_ptr()}
        original_clone = torch.Tensor.clone

        def counted_clone(tensor, *args, **kwargs):
            if tensor.data_ptr() in raw_ptrs:
                snapshots.append(tensor.data_ptr())
            return original_clone(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, 'clone', counted_clone)
        producer = torch.cuda.current_stream(device)
        reader, worker = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
        reader.wait_stream(producer)
        with torch.cuda.stream(reader):
            actual = inference._build_batched_retina_payloads(head, proto, image, .5,
                min_conf_applied=False, own_inputs=own_inputs)
            scalar = inference._build_direct_device_compacted_payload(
                head[0], proto[0], image, .5, own_inputs=own_inputs)
            read_done = reader.record_event()
        assert snapshots == ([head.data_ptr(), proto.data_ptr()] * 2 if own_inputs else [])
        assert scalar is not None
        if not own_inputs:
            assert not scalar.device_refs
        # Overwrite both bindings as the slot's next forward would. Deferred
        # workers consume the older payloads after their original inputs changed.
        producer.wait_event(read_done)
        head.zero_()
        proto.zero_()
        worker.wait_stream(producer)
        with torch.cuda.stream(worker):
            for payload in actual:
                worker.wait_event(payload.ready_event)
            actual_masks = [payload.union_gpu.cpu() for payload in actual]
            actual_scores = [payload.conf_gpu.cpu() for payload in actual]
            worker.wait_event(scalar.ready_event)
            assert torch.equal(scalar.union_gpu.cpu(), actual_masks[0])
            assert torch.equal(scalar.conf_gpu.cpu(), actual_scores[0])
            assert torch.equal(scalar.instance_count_device.cpu(), actual[0].instance_count_device.cpu())
        for index, (left, right) in enumerate(zip(expected, actual)):
            assert left is not None
            assert torch.equal(left.union_gpu.cpu(), actual_masks[index])
            assert torch.equal(left.conf_gpu.cpu(), actual_scores[index])
            assert torch.equal(left.instance_count_device, right.instance_count_device)
        assert [int(item.instance_count_device) for item in actual] == [3, 0, 2, 4, 1]
        assert actual[0].union_gpu.any() and not actual[1].union_gpu.any()
    finally:
        inference.set_gpu_flatten_conf_tracking(False)
