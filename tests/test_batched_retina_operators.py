"""Compare fused per-lane masks and confidence on an explicitly reserved GPU."""
import os
import pytest
from XTA import inference


def test_adversarial_batch_exact_cuda_retina():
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
        actual = inference._build_batched_retina_payloads(head, proto, image, .5,
                                                          min_conf_applied=False)
        for left, right in zip(expected, actual):
            assert left is not None
            assert torch.equal(left.union_gpu, right.union_gpu)
            assert torch.equal(left.conf_gpu, right.conf_gpu)
            assert torch.equal(left.instance_count_device, right.instance_count_device)
        assert [int(item.instance_count_device) for item in actual] == [3, 0, 2, 4, 1]
        assert actual[0].union_gpu.any() and not actual[1].union_gpu.any()
    finally:
        inference.set_gpu_flatten_conf_tracking(False)
