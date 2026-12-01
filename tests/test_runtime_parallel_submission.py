"""Exercise executor failure before borrowed callback storage can retire."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from queue import Queue
from threading import Event, Thread, current_thread

import pytest

from XTA import runtime


@pytest.fixture
def pool_cache(monkeypatch):
    cache = {}
    monkeypatch.setattr(runtime, "_PARALLEL_POOL_CACHE", cache)
    monkeypatch.setattr(runtime, "_parallel_pool_cache_max_threads", lambda: 2)
    yield cache
    runtime.shutdown_parallel_pool_cache()


@pytest.fixture(params=["indices", "chunked", "in_order", "unordered"])
def parallel_helper(request):
    def run(callback):
        if request.param in {"in_order", "unordered"}:
            helper = getattr(runtime, f"parallel_map_{request.param}")
            return list(helper(callback, range(2), max_workers=2, max_pending=2))
        kwargs = dict(max_workers=2, desc="test borrowed storage", show_progress=False)
        if request.param == "chunked":
            runtime.parallel_for_indices_chunked(2, callback, chunk_size=1, **kwargs)
        else:
            runtime.parallel_for_indices(2, callback, **kwargs)

    return run


def test_thread_start_failure_waits_and_discards_executor(monkeypatch, pool_cache, parallel_helper):
    callback_started = Event()
    release_callback = Event()
    backing_retired = Event()
    boundary = Queue()
    errors = []
    completed = []
    start_error = RuntimeError("injected second worker start failure")
    worker_prefix = "test-submit-failure"
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix=worker_prefix)
    monkeypatch.setattr(runtime, "_acquire_parallel_pool", lambda _: pool)

    def callback(index):
        callback_started.set()
        assert release_callback.wait(10)
        completed.append((index, backing_retired.is_set()))

    def run_helper():
        try:
            parallel_helper(callback)
        except BaseException as error:
            errors.append(error)
        finally:
            backing_retired.set()
            boundary.put("returned")

    owner = Thread(target=run_helper)
    start = Thread.start
    join = Thread.join
    settle = runtime._settle_parallel_futures

    def fail_second_worker_start(thread, *args, **kwargs):
        if thread.name == f"{worker_prefix}_1":
            assert callback_started.wait(5)
            # The real executor has queued the second work item at this point.
            raise start_error
        return start(thread, *args, **kwargs)

    def observe_worker_join(thread, *args, **kwargs):
        if thread.name == f"{worker_prefix}_0" and current_thread() is owner:
            boundary.put("joining")
        return join(thread, *args, **kwargs)

    def observe_future_settlement(futures):
        if current_thread() is owner:
            boundary.put("settling tracked futures")
        return settle(futures)

    monkeypatch.setattr(Thread, "start", fail_second_worker_start)
    monkeypatch.setattr(Thread, "join", observe_worker_join)
    monkeypatch.setattr(runtime, "_settle_parallel_futures", observe_future_settlement)
    owner.start()
    try:
        assert boundary.get(timeout=5) == "joining"
        assert not backing_retired.is_set()
    finally:
        release_callback.set()
        owner.join(5)
        pool.shutdown(wait=True, cancel_futures=True)

    assert not owner.is_alive()
    assert errors == [start_error]
    assert completed == [(0, False)]
    assert not pool_cache.get(2)


def test_callback_failure_keeps_executor_reusable(pool_cache, parallel_helper):
    task_error = ValueError("injected callback failure")
    pool = runtime._acquire_parallel_pool(2)
    runtime._release_parallel_pool(2, pool)

    def callback(index):
        if index == 0:
            raise task_error

    with pytest.raises(ValueError) as caught:
        parallel_helper(callback)

    assert caught.value is task_error
    assert pool_cache.get(2) == [pool]
    parallel_helper(lambda _: None)
    assert pool_cache.get(2) == [pool]


@pytest.mark.parametrize("map_name", ["parallel_map_in_order", "parallel_map_unordered"])
def test_map_close_waits_for_callbacks_without_refilling(monkeypatch, pool_cache, map_name):
    second_started = Event()
    release_second = Event()
    close_settling = Event()
    close_returned = Event()
    consumed = []
    results = []
    errors = []
    settle = runtime._settle_parallel_futures
    helper = getattr(runtime, map_name)

    def items():
        for index in range(8):
            consumed.append(index)
            yield index

    def callback(index):
        if index == 0:
            assert second_started.wait(5)
        elif index == 1:
            second_started.set()
            assert release_second.wait(10)
        return index

    def observe_settlement(futures):
        close_settling.set()
        return settle(futures)

    def consume_one():
        try:
            with closing(helper(callback, items(), max_workers=2, max_pending=2)) as stream:
                results.append(next(stream))
        except BaseException as error:
            errors.append(error)
        finally:
            close_returned.set()

    monkeypatch.setattr(runtime, "_settle_parallel_futures", observe_settlement)
    owner = Thread(target=consume_one)
    owner.start()
    try:
        assert close_settling.wait(5)
        assert not close_returned.is_set()
        assert consumed == [0, 1]
    finally:
        release_second.set()
        owner.join(5)

    assert not owner.is_alive()
    assert not errors
    assert results == [0]
    assert consumed == [0, 1]
    [pool] = pool_cache[2]
    assert sorted(helper(lambda value: value, range(2), max_workers=2, max_pending=2)) == [0, 1]
    assert pool_cache[2] == [pool]
