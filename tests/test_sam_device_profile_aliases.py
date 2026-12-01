"""SAM automatically selects the declared profile for exact hardware identities."""
from types import SimpleNamespace

import pytest

from XTA.lta_sam import resolve_sam_device_profile


def _device(name, capability):
    return SimpleNamespace(cuda=SimpleNamespace(
        get_device_name=lambda _index: name, get_device_capability=lambda _index: capability,
    ))


@pytest.mark.parametrize(('name', 'capability'), [
    ('NVIDIA A30', (8, 0)),
    ('NVIDIA A40', (8, 6)),
    ('NVIDIA L4', (8, 9)),
    ('NVIDIA L40', (8, 9)),
    ('NVIDIA L40S', (8, 9)),
    ('NVIDIA RTX 6000 Ada', (8, 9)),
    ('NVIDIA RTX 6000 Ada Generation', (8, 9)),
])
def test_datacenter_alias_selects_float32_storage_and_sdpa(name, capability):
    profile = resolve_sam_device_profile(_device(name, capability), 0, attention_backend='auto')
    assert profile['name'] == 'ampere_ada'
    assert profile['weight_storage'] == 'float32'
    assert profile['runtime_autocast_dtype'] == 'bfloat16'
    assert profile['attention_backend'] == 'torch_sdpa_flash_efficient_math'
    assert not profile['use_fa3'] and not profile['constrained_batches']


@pytest.mark.parametrize(('name', 'capability'), [
    ('NVIDIA A30', (8, 6)),
    ('NVIDIA A40', (8, 0)),
    ('NVIDIA A300', (8, 0)),
    ('NVIDIA A30 MIG 1g.6gb', (8, 0)),
    ('NVIDIA L4', (8, 6)),
    ('NVIDIA L400', (8, 9)),
    ('NVIDIA L40S-vGPU', (8, 9)),
    ('NVIDIA RTX 5000 Ada Generation', (8, 9)),
    ('NVIDIA RTX A6000', (8, 6)),
    ('NVIDIA GeForce RTX 3080', (8, 6)),
    ('NVIDIA GeForce RTX 4060', (8, 9)),
    ('NVIDIA Orin', (8, 7)),
])
def test_sam_datacenter_aliases_fail_closed_for_other_names_or_architectures(name, capability):
    with pytest.raises(ValueError) as error:
        resolve_sam_device_profile(_device(name, capability), 0, attention_backend='auto')
    assert name in str(error.value)


@pytest.mark.parametrize(('name', 'capability', 'profile', 'storage'), [
    ('NVIDIA H100', (9, 0), 'h100', 'float32'),
    ('NVIDIA A100-SXM4-80GB', (8, 0), 'a100', 'float32'),
    ('NVIDIA GeForce RTX 4090 Laptop GPU', (8, 9), 'egpu', 'bfloat16_egpu'),
    ('NVIDIA GeForce RTX 4090', (8, 9), 'egpu', 'bfloat16_egpu'),
])
def test_legacy_sam_auto_routes_match_explicit_profiles(name, capability, profile, storage):
    device = _device(name, capability)
    automatic = resolve_sam_device_profile(device, 0, attention_backend='auto')
    explicit = resolve_sam_device_profile(device, 0, requested=profile, attention_backend='auto')
    assert automatic == explicit
    assert (automatic['name'], automatic['weight_storage']) == (profile, storage)
