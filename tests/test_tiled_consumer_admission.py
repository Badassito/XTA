"""A tiled producer still reports scalar full frames that share detector devices."""

from types import SimpleNamespace

import pytest

from XTA import confidence_sweep, sweep_tile_fanout
from XTA.sweep_view_schedule import SweepViewSchedule


@pytest.mark.parametrize('requested_parallel', (None, 4))
def test_shared_tile_receipts_keep_detector_worker_consumers_sequential(
        monkeypatch, tmp_path, requested_parallel):
    monkeypatch.setenv('XTA_YOLO_SWEEP_NATIVE_ROLE', 'produce')
    monkeypatch.setenv('XTA_YOLO_SWEEP_CUTOFFS_HUNDREDTHS', '25,50,75')
    monkeypatch.setenv('XTA_YOLO_SWEEP_OUTPUT_ROOT', str(tmp_path))
    monkeypatch.setenv('XTA_YOLO_SWEEP_ID', 'tile-serialization-fixture')
    config = SimpleNamespace(augmentation_ratio=1, min_conf=0, min_radius=0, enable_2D_hole_fill=[],
                             gpu_batch=1, cpu_batch=1, capture_component_replay=None)
    tiles = [{'config_id': 'tile-config', 'tile_size': 8, 'tile_stride': 4}]
    schedule = SweepViewSchedule(config, cutoff=25, tiles=tiles, save_options={'nrrd'}, gpu=True, cpu=False,
                                 interpolation=SimpleNamespace(enabled=False, extrapolation_enabled=False))
    monkeypatch.setattr(sweep_tile_fanout, 'seal_tile_task', lambda *_: {'status': 'ready', 'stored_bytes': 32})
    schedule.observe_tile_task({'sweep_fanout_eligible': True, 'slice_count': 4},
                               {'sweep_native_fanout': {'counters': {'forward_calls': 4}}})
    evidence = schedule.summary(2)
    assert evidence['produced_tile_tasks'] == 1
    assert evidence['scalar_views'] == 2 and evidence['produced_views'] == 0
    execution = confidence_sweep._consumer_execution(requested_parallel, 2, evidence, (4, 8, 8),
                                                     geometry={'tiles': tiles})
    assert execution['mode'] == 'sequential' and execution['limit'] == 1
    assert execution['reason'] == 'producer recorded 2 detector scalar-fallback views'
    schedule.close()
