"""Parent-to-rank retirement fence for PTA's persistent shared mappings."""

from __future__ import annotations

from contextlib import contextmanager
import threading


class WorkerMappingFence:
    """A rank reports its oldest mapped generation until its mappings close.

    Results settle before the parent advances the watermark. An idle rank has
    its own listener, so retirement does not depend on how Pool assigns jobs.
    """

    def __init__(self, context, workers):
        self.cutoff = context.RawValue("q", -1)
        self.oldest = context.RawArray("q", [-1] * workers)
        self.pids = context.RawArray("q", workers)
        self.failed = context.RawArray("b", workers)
        self.stopping = context.RawValue("b", False)
        self.lock = context.Lock()
        self.requests = [context.Semaphore(0) for _ in range(workers)]
        self.replies = context.Semaphore(0)

    @contextmanager
    def _state(self):
        # The critical section only copies scalar state. If a process died
        # holding the lock, do not wait indefinitely to return memory credit.
        if not self.lock.acquire(timeout=10):
            raise RuntimeError("PTA process mapping state is unavailable")
        try:
            yield
        finally:
            self.lock.release()

    def register(self, pid):
        with self._state():
            for rank, owner in enumerate(self.pids):
                if not owner:
                    self.pids[rank] = pid
                    return rank
        raise RuntimeError("A persistent PTA process exited unexpectedly")

    def mapped(self, rank, generation):
        with self._state():
            was_pending = 0 <= self.oldest[rank] <= self.cutoff.value
            self.oldest[rank] = generation
        if was_pending:
            self.replies.release()

    def listen(self, rank, task_lock, release):
        def retire():
            try:
                while True:
                    self.requests[rank].acquire()
                    with self._state():
                        if self.stopping.value:
                            return
                        cutoff = self.cutoff.value
                        if not 0 <= self.oldest[rank] <= cutoff:
                            continue
                    # A handoff or render can be racing the parent's request.
                    # The lock covers device fences, early uploads, and arrays.
                    with task_lock:
                        oldest = release(cutoff)
                        self.mapped(rank, oldest)
            except BaseException:
                with self._state():
                    self.failed[rank] = 1
                self.replies.release()
                raise

        threading.Thread(target=retire, name="pta-mapping-retirement", daemon=True).start()

    def stop(self):
        with self._state():
            self.stopping.value = True
        for request in self.requests:
            request.release()

    def retire_through(self, generation, live_pids):
        with self._state():
            self.cutoff.value = max(self.cutoff.value, generation)
            for rank, oldest in enumerate(self.oldest):
                if 0 <= oldest <= generation:
                    self.requests[rank].release()
        while True:
            with self._state():
                pending = [(self.pids[rank], self.failed[rank]) for rank, oldest in enumerate(self.oldest)
                           if 0 <= oldest <= generation]
            if not pending:
                return
            alive = live_pids()
            for pid, failed in pending:
                if failed or pid not in alive:
                    raise RuntimeError(f"PTA process {pid} could not retire generation {generation}")
            self.replies.acquire(timeout=1)
