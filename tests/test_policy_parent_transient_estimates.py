"""The preflight estimate funds the same applicable phases as preparation."""
from types import SimpleNamespace

import pytest

from XTA.tta_prepare_planning import (
    GIB, _parent_prepare_transient_bytes, _policy_parent_prepare_transient_bytes,
)
from tests.native_detector_test_support import detector_view


@pytest.mark.parametrize('processing_gib,expected_gib', [(35, 74), (5, 24)])
def test_tilted_parent_funds_largest_sequential_phase(processing_gib, expected_gib):
    view = SimpleNamespace(name='tilted_coronal')
    assert _parent_prepare_transient_bytes(
        view, processing_gib*GIB, 20*GIB, interpolation_enabled=True,
    ) == expected_gib*GIB


def test_policy_preflight_uses_packed_parent_cleanup_and_staging_charge(monkeypatch):
    monkeypatch.setenv('YOLO_TTA_PACKED_PARENT', '1')
    monkeypatch.setenv('YOLO_TTA_NATIVE_PULL_BACKEND', 'compiled')
    monkeypatch.setenv('YOLO_TTA_PACKED_PARENT_MIN_MIB', '1')
    shape = (3072, 3072, 3072)
    view = detector_view(name='tilted_coronal', family='tilted')
    volume_bytes = 3072**3
    task = dict(view=view, kind='fullframe', processing_shape=shape,
                result_mode='file', bounded_parent_admission=True)
    kwargs = dict(interpolation_distance=0, retain_confidence=False,
                  source_shape=shape, component_layers=True, cleanup_is_simple=True)
    expected = _parent_prepare_transient_bytes(
        view, volume_bytes, volume_bytes, interpolation_enabled=False,
        packed_native_source=True, native_shape=shape, source_shape=shape,
        cleanup_workers=160, cleanup_is_simple=True,
    )
    assert expected > volume_bytes + 4*GIB
    actual = _policy_parent_prepare_transient_bytes([task], volume_bytes, 160, **kwargs)
    assert actual == expected
    assert _policy_parent_prepare_transient_bytes(
        [task], volume_bytes, 160, **kwargs, tiled=True,
    ) == volume_bytes + 4*GIB
    assert _policy_parent_prepare_transient_bytes(
        [dict(task, bounded_parent_admission=False)], volume_bytes, 160, **kwargs,
    ) == volume_bytes + 4*GIB
