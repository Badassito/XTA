"""Host admission pressure through the existing CPU tile and journal fixtures."""

from contextlib import closing

import pytest

from XTA.sweep_view_schedule import _tile_journal_memory
from tests.test_tiled_native_fanout import (
    CUTOFFS, _branch, _consume_tile, _produce_tile, _run_scalar, _schedule, _tile_tail,
    _view_status, tile_fixture,
)


def _cost(task):
    return _tile_journal_memory(task, len(CUTOFFS), cpu_output_limit=2)


def test_tile_ram_decline_preserves_the_next_tile_and_config(tile_fixture, monkeypatch):
    floor, sibling = CUTOFFS[:2]
    _branch(monkeypatch, 'disabled', sibling)
    scalar_root, scalar = tile_fixture.build_tasks('memory-scalar')
    for task in scalar:
        _run_scalar(task, sibling)
    expected = _tile_tail(scalar_root, scalar, tile_fixture, sibling)

    _branch(monkeypatch, 'produce', floor)
    _, tasks = tile_fixture.build_tasks('memory-producer')
    for task in tasks:
        task['cpu_eligible'] = True
    writer, reader, seal = _cost(tasks[0])
    resident_quota = 1024**2
    with closing(_schedule(tile_fixture, floor)) as plan:
        scratch = plan.plan_tile_journal_memory(tasks, available=resident_quota + writer + seal,
            worker_count=2, raw_ticket_limit=2, cpu_output_limit=2, family_storage_bytes=resident_quota)
        assert scratch == (writer + seal, resident_quota, 2)
        assert 'sweep_tile_journal_decline_reason' not in tasks[0]
        assert all('sweep_tile_journal_decline_reason' in task for task in tasks[1:])
        for task in reversed(tasks):
            _produce_tile(task, plan)
        evidence = plan.summary(1)
    assert evidence['produced_tile_tasks'] == 1
    assert evidence['tile_fallbacks'] == {'insufficient admitted RAM for native tile journal': len(tasks) - 1}
    assert evidence['work']['tile_journal_ram_refusals'] == len(tasks) - 1

    _branch(monkeypatch, 'consume', sibling)
    root, consumers = tile_fixture.build_tasks('memory-consumer')
    with closing(_schedule(tile_fixture, sibling)) as plan:
        planned = plan.plan_tile_journal_memory(consumers, available=reader, worker_count=2,
                                                raw_ticket_limit=2, cpu_output_limit=2)
        assert planned == (reader, 0, 2)
        for index, task in enumerate(consumers):
            assert _view_status(task, sibling) == ('ready' if index == 0 else 'fallback')
            _consume_tile(task, plan, sibling, expect_hydration=index == 0)
    assert _tile_tail(root, consumers, tile_fixture, sibling) == expected


def test_consumer_reduces_concurrency_before_opening_sealed_payload(tile_fixture, monkeypatch):
    floor, sibling = CUTOFFS[:2]
    _branch(monkeypatch, 'produce', floor)
    _, tasks = tile_fixture.build_tasks('ready-producer')
    with closing(_schedule(tile_fixture, floor)) as plan:
        for task in tasks:
            _produce_tile(task, plan)

    _branch(monkeypatch, 'consume', sibling)
    _, consumers = tile_fixture.build_tasks('ready-consumer')
    reader = max(_cost(task)[1] for task in consumers)
    with closing(_schedule(tile_fixture, sibling)) as plan:
        admitted = plan.plan_tile_journal_memory(consumers, available=reader, worker_count=2,
                                                 raw_ticket_limit=2, cpu_output_limit=2)
        assert admitted == (reader, 0, 1)
        with pytest.raises(RuntimeError, match='Insufficient host RAM for one acknowledged'):
            plan.plan_tile_journal_memory(consumers, available=reader - 1, worker_count=2,
                                          raw_ticket_limit=2, cpu_output_limit=2)
        for task in consumers:
            _consume_tile(task, plan, sibling)


def test_deep_small_crop_charges_indexes_independent_of_raw_bytes():
    task = dict(processing_shape=(50000, 2, 2), out_size=8, cpu_eligible=True)
    writer, reader, seal = _tile_journal_memory(task, 100, cpu_output_limit=4)
    assert min(writer, reader, seal) > 1000 * 50000 * 4


def test_memory_backed_journal_reserves_family_quota_before_dispatch(tile_fixture, monkeypatch):
    floor = CUTOFFS[0]
    _branch(monkeypatch, 'produce', floor)
    _, (task, *_) = tile_fixture.build_tasks('tmpfs-quota')
    writer, _, seal = _cost(task)
    with closing(_schedule(tile_fixture, floor)) as plan:
        admitted = plan.plan_tile_journal_memory([task], available=writer + seal, worker_count=1,
            raw_ticket_limit=2, cpu_output_limit=2, family_storage_bytes=1)
        assert admitted == (0, 0, 2)
        _produce_tile(task, plan)
        assert plan.summary(1)['tile_fallbacks'] == {
            'insufficient admitted RAM for the retained native tile journal quota': 1,
        }


def test_openvino_worker_checks_actual_output_concurrency(tile_fixture, monkeypatch):
    floor = CUTOFFS[0]
    _branch(monkeypatch, 'produce', floor)
    _, tasks = tile_fixture.build_tasks('cpu-output-lanes')
    with closing(_schedule(tile_fixture, floor)) as plan:
        tasks[0]['sweep_tile_cpu_output_limit'] = 1
        _produce_tile(tasks[0], plan)
        _produce_tile(tasks[1], plan)
        assert plan.summary(1)['tile_fallbacks'] == {
            'OpenVINO tile output concurrency exceeds its journal RAM grant': 1,
        }
    assert _view_status(tasks[0], CUTOFFS[1]) == 'fallback'
    assert _view_status(tasks[1], CUTOFFS[1]) == 'ready'
