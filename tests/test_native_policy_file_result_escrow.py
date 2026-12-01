"""Policy file results and dense canvases spend separate native capacity."""
from contextlib import ExitStack
from dataclasses import replace
import os
import socket
from types import SimpleNamespace

import pytest

from XTA.native_scheduler import CPU, GPU, PreparedWorkScheduler, recv_dispatch, send_receipt
from XTA.publication_memory import (
    GIB, native_fullframe_dense_reserve, policy_parent_memory_plan, retained_payload_plan,
)
from tests.native_detector_test_support import DetectorRun, detector_inputs, detector_view


def policy_file_tasks(tmp_path):
    tasks = []
    for pass_index in range(4):
        view = detector_view(name=f'flat_policy_{pass_index}', num_slices=35, src_h=32768, src_w=32768)
        tasks.append(dict(task_id=0, kind='fullframe', model_name='detector', view=view,
                          processing_shape=(35, 32768, 32768), slice_count=35, result_mode='file',
                          bounded_parent_admission=True, result_mask_path=str(tmp_path/f'mask{pass_index}'),
                          gpu_eligible=True, cpu_eligible=True, augmentation_settings=SimpleNamespace(coverage='none')))
    tasks[0]['augmentation_pass_tasks'] = tuple(tasks[1:])
    return tasks[:1]


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_planned_140_gib_policy_file_parent_can_use_its_real_escrow(tmp_path, backend, monkeypatch):
    monkeypatch.setattr('XTA.confidence_evidence.confidence_evidence_enabled', lambda: False)
    tasks = policy_file_tasks(tmp_path)
    plan = policy_parent_memory_plan(
        tasks, requested_dense_limit=256*GIB, available_ram_bytes=1024*GIB, source_shape=(1, 1, 1),
    )
    assert plan['dense_limit_bytes'] == plan['file_result_reserve_bytes'] == 256*GIB
    assert native_fullframe_dense_reserve(tasks, total_dense_limit=256*GIB) == 140*GIB
    inputs = detector_inputs(tmp_path, direct_union_total_dense_byte_limit=256*GIB,
        direct_union_inference_byte_limit=256*GIB, policy_file_result_byte_limit=plan['file_result_reserve_bytes'])
    with DetectorRun(tmp_path, inputs=inputs) as run:
        run.worker(0, kind=backend)
        run.declare(*tasks)
        assert run.native.wait_preparation(3) is not None
        snapshot = run.native.snapshot()
        assert snapshot['bytes_used'] == snapshot['inference_bytes'] == 140*GIB
        assert snapshot['file_result_bytes'] == 140*GIB
        assert snapshot['byte_capacity'] == snapshot['pressure_byte_capacity'] == 256*GIB
        assert snapshot['file_result_byte_capacity'] == 256*GIB


@pytest.mark.parametrize('worker_kind', [CPU, GPU])
def test_escrow_cannot_fund_dense_or_refund_before_component_receipt(worker_kind):
    with ExitStack() as stack:
        owner = stack.enter_context(PreparedWorkScheduler(76, 100, 3))
        actor, scheduler_stream = map(stack.enter_context, socket.socketpair())
        owner.register_worker(0, 1, os.getpid(), worker_kind, 1, scheduler_stream)
        owner.configure_capacity(100, 3, 100, 3, file_result_byte_capacity=100)
        first = owner.declare_parent(1, 1, 80, file_result_bytes=70)
        assert owner.wait_preparation(3) == (1, first)
        second = owner.declare_parent(2, 1, 10, file_result_bytes=40)
        third = owner.declare_parent(3, 1, 25)
        assert owner.wait_preparation(.05) is None
        assert not owner.try_resize_capacity(60, 45)

        owner.submit_prepared(12, 1, b'payload', worker_kind)
        lease, _ = recv_dispatch(actor)
        send_receipt(actor, lease, 'installed')
        send_receipt(actor, lease, 'final')
        assert owner.wait_publication(3) == (1, first)
        with pytest.raises(RuntimeError, match='completed science receipt'):
            owner.set_parent_remaining_bytes(1, first, 80)
        owner.adopt_postprocess(1, first)
        assert owner.snapshot()['file_result_bytes'] == 70
        assert owner.wait_preparation(.05) is None

        # Same dense byte count, but the implementation now refunds result
        # files separately after the coordinator's science callback.
        owner.set_parent_remaining_bytes(1, first, 80)
        assert owner.wait_preparation(3) == (2, second)
        assert owner.snapshot()['file_result_bytes'] == 40
        assert owner.snapshot()['bytes_used'] == 90
        assert owner.wait_preparation(.05) is None
        with pytest.raises(RuntimeError, match='component retirement'):
            owner.set_parent_remaining_bytes(1, first, 80)
        owner.retire_parent(1, first)
        assert owner.wait_preparation(3) == (3, third)
        assert owner.snapshot()['bytes_used'] == 35


def test_escrow_exact_capacity_bounds_and_full_parent_retirement():
    with ExitStack() as stack:
        owner = stack.enter_context(PreparedWorkScheduler(77, 32, 3))
        actor, scheduler_stream = map(stack.enter_context, socket.socketpair())
        owner.register_worker(0, 1, os.getpid(), GPU, 1, scheduler_stream)
        owner.configure_capacity(32, 3, 16, 3, file_result_byte_capacity=8)
        with pytest.raises(RuntimeError, match='file-result reservation'):
            owner.declare_parent(1, 1, 8, file_result_bytes=9)
        with pytest.raises(RuntimeError, match='file-result reservation'):
            owner.declare_parent(1, 0, 8, file_result_bytes=1, allow_oversize_host=True)
        first = owner.declare_parent(1, 1, 16, file_result_bytes=8, exclusive_worker_kind=GPU)
        assert owner.wait_preparation(3) == (1, first)
        second = owner.declare_parent(2, 1, 8, file_result_bytes=8)
        owner.submit_prepared(1, 1, b'payload', GPU)
        lease, _ = recv_dispatch(actor)
        send_receipt(actor, lease, 'installed')
        send_receipt(actor, lease, 'final')
        assert owner.wait_publication(3) == (1, first)
        assert owner.wait_preparation(.05) is None
        owner.retire_parent(1, first)
        assert owner.wait_preparation(3) == (2, second)
        assert owner.snapshot()['file_result_bytes'] == 8


def test_publication_uses_overlapping_policy_memory_envelope_as_floor():
    kwargs = dict(shapes=[(20, 1024, 1024)], available=100*GIB,
                  worker_count=0, publication_pending=1, unpack_bytes=0)
    base = retained_payload_plan(**kwargs)
    assert base['reserve_bytes'] < 90*GIB
    assert retained_payload_plan(**kwargs, host_reserve_floor=1) == base
    planned = retained_payload_plan(**kwargs, host_reserve_floor=90*GIB)
    assert planned['reserve_bytes'] == 90*GIB
    assert planned['budget_bytes'] == 5*GIB


def test_adapter_refunds_result_files_after_callback_and_keeps_live_canvas(tmp_path, monkeypatch):
    monkeypatch.setattr('XTA.confidence_evidence.confidence_evidence_enabled', lambda: False)
    inputs = detector_inputs(tmp_path, direct_union_total_dense_byte_limit=4,
                             direct_union_inference_byte_limit=4, policy_file_result_byte_limit=4)
    view = detector_view(name='tiny_file', num_slices=1, src_h=2, src_w=2)
    task = dict(task_id=0, kind='fullframe', model_name='detector', view=view,
                result_mode='file', bounded_parent_admission=True, gpu_eligible=True,
                processing_shape=(1, 2, 2), slice_count=1, result_mask_path=str(tmp_path/'result'))
    with DetectorRun(tmp_path, inputs=inputs) as run:
        actor = run.worker(0)
        key = ('detector', view.name)
        borrowed = SimpleNamespace(nbytes=4, phase='inference', owner_count=1)

        def prepare(_task):
            run.state.direct_union_backing_leases[key] = borrowed
            return True

        callback = []

        def collect(_task, _stats):
            callback.append(run.native.snapshot()['file_result_bytes'])
            borrowed.phase = 'postprocess'

        run.scheduler.inputs = replace(run.scheduler.inputs, request_baseline_workspaces=prepare)
        run.scheduler._callbacks = replace(run.scheduler._callbacks, handle_fullframe_worker_result=collect)
        run.start_transport()
        run.declare(task)
        run.drain_until(lambda: run.native.snapshot()['dispatched'] == 1)
        assert actor.get()['task_id'] == 0
        actor.installed(0)
        actor.compute_done(0)
        actor.put(dict(type='result', task_id=0, ok=True, gpu_index=0, stats={}))
        run.drain_until(lambda: callback and not run.native.snapshot()['file_result_bytes'])
        assert callback == [4]
        assert run.native.snapshot()['bytes_used'] == 4
        assert run.native.snapshot()['retained_parent_bytes'] == 4
        borrowed.phase, borrowed.owner_count = 'released', 0
        del run.state.direct_union_backing_leases[key]
        run.scheduler.service_preparation()
        assert run.native.snapshot()['bytes_used'] == 0
