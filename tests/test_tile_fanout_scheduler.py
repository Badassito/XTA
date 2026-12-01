"""Check real native tile admission with synthetic producer and replay actors."""

from pathlib import Path

import pytest

from XTA.tta_scheduler import TtaSchedulerCallbacks
from tests.native_scheduler_cases import finish_actor
from tests.native_detector_test_support import DetectorRun, detector_inputs, detector_view
from tests.test_tta_scheduler_boundary import _tile


@pytest.mark.parametrize('mode', ('produce', 'replay'))
def test_tile_fanout_keeps_one_raw_grant_and_releases_empty_results(tmp_path, mode):
    inputs = detector_inputs(tmp_path, tiling_active=True, gpu_worker_tile_result_task_limit=1)
    inputs.gpu_worker_result_dir.mkdir()
    view = detector_view(name='crop-view', num_slices=4)
    empty, populated = [_tile(tmp_path, i, view, cpu=True, confidence=True) for i in (1, 2)]
    receipts = []

    with DetectorRun(tmp_path, inputs=inputs) as run:
        actor = run.worker(0, kind='cpu')

        def retire(task):
            for channel in ('result_mask_path', 'result_conf_path'):
                Path(task[channel]).unlink()
            run.scheduler.release_tile_result_for_key(
                task['model_name'], view.name, task['job_id'], reason='both raw result channels closed')

        def consume(task, stats):
            receipts.append((task['task_id'], stats))
            if not stats['frames_with_predictions']:
                retire(task)

        run.scheduler.bind_result_callbacks(TtaSchedulerCallbacks(None, consume, lambda: None, lambda: None))
        run.start_transport()
        run.declare(empty, populated)

        for task, count in ((empty, 0), (populated, 1)):
            command = run.take(0, kind='cpu')
            assert command['task_id'] == task['task_id']
            snapshot = run.native.snapshot()
            assert snapshot['tile_result_bytes'] == 32
            assert snapshot['tile_result_tickets'] == 1
            assert snapshot['dispatched'] == task['task_id']
            # A small opaque multicutoff acknowledgement crosses the regular final.
            # Raw result charging is independent of the number of journal cutoffs.
            stats = {'frames_with_predictions': count, 'prediction_count': count}
            if mode == 'produce':
                stats['sweep_native_fanout'] = {'status': 'complete', 'cutoffs': (25, 50, 75)}
            else:
                stats['sweep_tile_fanout_hydrated'] = True
            data = bytes([count]) * 16
            for channel in ('result_mask_path', 'result_conf_path'):
                Path(command[channel]).write_bytes(data)
            finish_actor(actor, command, cpu=True, stats=stats)
            run.drain_until(lambda: len(receipts) == task['task_id'])
            assert receipts[-1] == (task['task_id'], dict(stats, frames=view.num_slices))
            assert run.native.snapshot()['final'] == task['task_id']
            if count == 0:
                # Publication and the final arrive on independent controller ports.
                run.drain_until(lambda: task['task_id'] not in run.state.gpu_worker_tile_pending_result_ids_by_task)

        assert all(not Path(empty[channel]).exists() for channel in ('result_mask_path', 'result_conf_path'))
        assert run.native.snapshot()['tile_result_bytes'] == 32
        retire(populated)
        run.drain_until(lambda: not run.scheduler.publication_outstanding())
        snapshot = run.native.snapshot()
        assert snapshot['tile_result_bytes'] == snapshot['tile_result_tickets'] == 0
        assert not run.scheduler.process_quiescence_issues()


@pytest.mark.parametrize('reason', ('missing committed journal', 'corrupt committed journal'))
def test_tile_replay_failure_never_publishes_or_funds_successor(tmp_path, reason):
    inputs = detector_inputs(tmp_path, tiling_active=True, gpu_worker_tile_result_task_limit=1)
    view = detector_view(name='crop-view', num_slices=4)
    first, second = [_tile(tmp_path, i, view, cpu=True, confidence=True) for i in (1, 2)]

    with DetectorRun(tmp_path, inputs=inputs) as run:
        actor = run.worker(0, kind='cpu')
        run.declare(first, second)
        command = run.take(0, kind='cpu')
        assert command['task_id'] == first['task_id']
        actor.installed(first['task_id'])
        actor.put(dict(type='result', worker_kind='cpu', cpu_index=0,
                       task_id=first['task_id'], ok=False, error=reason))

        with pytest.raises(RuntimeError, match=reason):
            run.native.wait_publication(3)
        snapshot = run.native.snapshot()
        assert snapshot['failed'] == snapshot['installed'] == snapshot['dispatched'] == 1
        assert snapshot['tile_result_tickets'] == snapshot['blocked_tile_results'] == 1
        assert snapshot['final'] == 0 and snapshot['tile_result_bytes'] == 32
        assert not run.results
