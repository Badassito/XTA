from unittest import mock

import pytest

from XTA.tta_prepare_planning import _spherical_detector_preparation_order
from tests.native_detector_test_support import DetectorRun, detector_inputs, detector_view
from tests.native_scheduler_cases import detector_task, finish_actor


def _task(task_id, family, frames=1, **overrides):
    view = detector_view(name=f'{family}_{task_id}', family=family, num_slices=frames)
    task = detector_task(task_id, view=view, count=frames, sweep_fanout_eligible=True)
    return dict(task, **overrides)


def _inventory(families):
    return {index: _task(index, family) for index, family in enumerate(families)}


def test_pacing_bounds_preferred_groups_and_preserves_family_order():
    tasks = _inventory(['orthogonal'] * 5 + ['spherical'] * 12)
    tasks[2] = _task(2, 'radial', frames=80, result_mode='d1_owner')
    assert _spherical_detector_preparation_order(tasks, startup_window=2) == (
        0, 1, 2, 5, 6, 7, 8, 3, 9, 10, 11, 12, 4, 13, 14, 15, 16)


@pytest.mark.parametrize('families, startup_window', [
    (['spherical'] * 5, 2),
    (['orthogonal'] * 5, 2),
    (['orthogonal', 'spherical'] * 4, 2),
    (['orthogonal'] * 2 + ['spherical'] * 5, 2),
])
def test_pacing_leaves_single_family_existing_mix_and_warmup_unchanged(families, startup_window):
    tasks = _inventory(families)
    assert _spherical_detector_preparation_order(tasks, startup_window=startup_window) == tuple(tasks)


@pytest.mark.parametrize('override', [
    {'sweep_fanout_eligible': False},
    {'model_name': 'second-model'},
    {'bounded_parent_admission': True},
    {'augmentation_pass_tasks': ('policy-pass',)},
    {'result_mode': 'd1_owner'},
])
def test_pacing_leaves_other_routes_and_exclusive_spherical_parents_unchanged(override):
    tasks = _inventory(['orthogonal'] * 5 + ['spherical'] * 5)
    tasks[5].update(override)
    assert _spherical_detector_preparation_order(tasks, startup_window=1) == tuple(tasks)


def test_native_preparation_paces_spherical_without_changing_task_or_owner(tmp_path):
    tasks = _inventory(['orthogonal'] * 5 + ['spherical'] * 4)
    tasks[2]['result_mode'] = 'd1_owner'
    # Real native scheduling with one preparation slot makes the preference and
    # the turn boundary observable independently of detector/model timing.
    inputs = detector_inputs(tmp_path, direct_union_inference_view_limit=1)
    with DetectorRun(tmp_path, inputs=inputs) as run:
        actor = run.worker(0)
        run.start_transport()
        with mock.patch.object(run.native, 'declare_parent', wraps=run.native.declare_parent) as declare:
            run.declare(*tasks.values())
        seen = []
        for _ in tasks:
            task = run.take(0)
            seen.append(task['task_id'])
            original = tasks[task['task_id']]
            assert task['view'] == original['view']
            assert task['result_mode'] == original['result_mode']
            assert (task['slice_start'], task['slice_count']) == (0, 1)
            assert run.native.snapshot()['active'] == 1
            finish_actor(actor, task)
            run.drain_until(lambda: len(run.results) == len(seen))
        run.drain_until(lambda: len(run.results) == len(tasks) and not run.scheduler.publication_outstanding())
        assert seen == [0, 1, 5, 2, 6, 3, 7, 4, 8]
        assert [call.args[0] for call in declare.call_args_list] == [task_id + 1 for task_id in seen]
        assert declare.call_args_list[3].kwargs['exclusive_worker_kind'] == 2
        assert not run.scheduler.process_quiescence_issues()
        assert run.native.snapshot()['bytes_used'] == 0
