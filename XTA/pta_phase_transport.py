"""Parent-side PTA frame ordering and bounded render submission."""
from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby, islice
from operator import attrgetter
import pickle
import queue
import sqlite3
from threading import Lock
from weakref import finalize, ref


# Small phases sort references in memory. Beyond this size the global LPT/CPR
# order is indexed on temporary storage; only admitted envelopes enter Python.
IN_MEMORY_CANDIDATES = 32768


class RetainedRenderCandidates:
    """Iterate finalized keep decisions without a second phase-sized pointer list."""

    def __init__(self, source):
        self.source = source
        self.count = sum(1 for candidate in source if candidate.keep)

    def __iter__(self):
        return (candidate for candidate in self.source if candidate.keep)

    def __len__(self):
        return self.count


class IndexedRenderTasks(Sequence):
    """Index the existing candidates; construct envelopes only for requested tasks."""

    def __init__(self, plans, candidates, gpu_batch_size, frame_type, batch_type):
        self.frame_type, self.batch_type = frame_type, batch_type
        self.plan_index = {plan.tag: index for index, plan in enumerate(plans)}
        self.candidates = sorted(candidates, key=lambda c: (
            self.plan_index[c.parent_view_tag], int(c.frame_idx), str(c.item_key),
            int(c.augmentation_index), int(c.order)))
        self.frame_starts = array("Q", [0])
        priorities = []
        for (tag, frame), members in groupby(self.candidates, attrgetter("parent_view_tag", "frame_idx")):
            count = augmented = 0
            for candidate in members:
                count += 1
                augmented += int(candidate.augmentation_index) > 0
            priorities.append((-augmented, -count, self.plan_index[tag], int(frame)))
            self.frame_starts.append(self.frame_starts[-1] + count)

        ordered = sorted(range(len(priorities)), key=priorities.__getitem__)
        self.gpu = int(gpu_batch_size) > 0
        if self.gpu:
            cpr, ordinary = [], []
            for frame in ordered:
                view = plans[priorities[frame][2]].view
                (cpr if view.family == "cpr" else ordinary).append(frame)
            if cpr and any(plans[priorities[f][2]].view.shared_view is not None for f in ordinary):
                ordered.clear()
                start = 0
                for i, frame in enumerate(ordinary, 1):
                    ordered.append(frame)
                    stop = (i * len(cpr) + len(ordinary) - 1) // len(ordinary)
                    ordered.extend(cpr[start:stop])
                    start = stop
        self.frame_order = array("Q", ordered)
        self.batch_starts = array("Q", [0])
        if self.gpu:
            limit = 2 * int(gpu_batch_size)
            size = 0
            for index, frame in enumerate(ordered):
                count = -priorities[frame][1]
                if size and size + count > limit:
                    self.batch_starts.append(index)
                    size = 0
                size += count
            if ordered:
                self.batch_starts.append(len(ordered))

    def __len__(self):
        return len(self.batch_starts) - 1 if self.gpu else len(self.frame_order)

    def _frame(self, index):
        frame = self.frame_order[index]
        start, stop = self.frame_starts[frame:frame + 2]
        first = self.candidates[start]
        members = (self.candidates[i] for i in range(start, stop))
        groups = tuple((str(key), tuple(group)) for key, group in groupby(members, attrgetter("item_key")))
        return self.frame_type(self.plan_index[first.parent_view_tag], int(first.frame_idx), groups)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if not self.gpu:
            return self._frame(index)
        start, stop = self.batch_starts[index:index + 2]
        return self.batch_type(tuple(self._frame(i) for i in range(start, stop)))


class DiskIndexedRenderTasks(Sequence):
    """Bound sorting memory independently of the number of retained candidates.

    The parent already owns the candidate records for final manifests. Store
    only numeric offsets in a private SQLite temporary database. Its sort files
    and page cache are bounded in RAM; the connection removes files on close.
    """

    def __init__(self, plans, candidates, gpu_batch_size, frame_type, batch_type):
        filtered = isinstance(candidates, RetainedRenderCandidates)
        self.candidates = candidates.source if filtered else candidates
        self.frame_type, self.batch_type = frame_type, batch_type
        self.gpu = int(gpu_batch_size) > 0
        self.lock = Lock()
        db = self.db = sqlite3.connect('', check_same_thread=False)
        self._close = finalize(self, db.close)
        try:
            db.execute('PRAGMA temp_store=FILE')
            db.execute('PRAGMA cache_size=-2048')
            db.execute('PRAGMA journal_mode=OFF')
            db.execute('CREATE TABLE candidates (plan INTEGER, frame INTEGER, idx INTEGER, aug INTEGER)')
            by_tag = {plan.tag: index for index, plan in enumerate(plans)}
            db.executemany('INSERT INTO candidates VALUES (?,?,?,?)', (
                (by_tag[c.parent_view_tag], int(c.frame_idx), i, int(c.augmentation_index) > 0)
                for i, c in enumerate(self.candidates) if not filtered or c.keep))
            db.execute('CREATE INDEX by_frame ON candidates(plan,frame,idx)')
            db.execute('CREATE TABLE plans (id INTEGER PRIMARY KEY, cpr INTEGER, shared INTEGER)')
            db.executemany('INSERT INTO plans VALUES (?,?,?)', (
                (i, self.gpu and p.view.family == 'cpr', self.gpu and p.view.shared_view is not None)
                for i, p in enumerate(plans)))
            db.execute('''CREATE TABLE frames AS SELECT plan,frame,COUNT(*) AS size,
                       SUM(aug) AS augmented,cpr,shared FROM candidates JOIN plans ON plan=id
                       GROUP BY plan,frame''')
            db.execute('CREATE TABLE ordered (task INTEGER, plan INTEGER, frame INTEGER)')
            order = self._ordered_frames(db)
            self.count = 0
            size = 0
            for plan, frame, count in order:
                if not size or not self.gpu or size + count > 2 * gpu_batch_size:
                    self.count += 1
                    size = 0
                size += count
                db.execute('INSERT INTO ordered VALUES (?,?,?)', (self.count - 1, plan, frame))
            db.execute('CREATE INDEX by_task ON ordered(task)')
            db.commit()
        except BaseException:
            self._close()
            raise

    def _ordered_frames(self, db):
        fields = 'SELECT plan,frame,size FROM frames '
        order = ' ORDER BY augmented DESC,size DESC,plan,frame'
        cpr_count, ordinary_count, have_shared = db.execute(
            'SELECT SUM(cpr),SUM(1-cpr),MAX(shared AND NOT cpr) FROM frames').fetchone()
        if not (self.gpu and cpr_count and have_shared):
            yield from db.execute(fields + order)
            return
        cpr = db.execute(fields + 'WHERE cpr=1' + order)
        start = 0
        for i, frame in enumerate(db.execute(fields + 'WHERE cpr=0' + order), 1):
            yield frame
            stop = (i * cpr_count + ordinary_count - 1) // ordinary_count
            yield from islice(cpr, stop - start)
            start = stop

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        frames = []
        with self.lock:
            for plan, frame in self.db.execute(
                'SELECT plan,frame FROM ordered WHERE task=? ORDER BY rowid', (index,)
            ):
                rows = self.db.execute('SELECT idx FROM candidates WHERE plan=? AND frame=? ORDER BY idx',
                                       (plan, frame))
                members = sorted((self.candidates[i] for (i,) in rows), key=lambda c: (
                    str(c.item_key), int(c.augmentation_index), int(c.order)))
                groups = tuple((str(key), tuple(group))
                               for key, group in groupby(members, attrgetter('item_key')))
                frames.append(self.frame_type(plan, frame, groups))
        return self.batch_type(tuple(frames)) if self.gpu else frames[0]


def index_render_tasks(plans, candidates, gpu_batch_size, frame_type, batch_type):
    index = DiskIndexedRenderTasks if len(candidates) > IN_MEMORY_CANDIDATES else IndexedRenderTasks
    return index(plans, candidates, gpu_batch_size, frame_type, batch_type)


@dataclass
class PackedTask:
    """Serialize the task once; Pool's transport reconstructs its normal entry argument."""

    data: bytes

    def __reduce__(self):
        return pickle.loads, (self.data,)


class RenderCompletion(tuple):
    """Preserve the established (meta, result, error) queue interface."""

    def __new__(cls, meta, result, error, byte_count):
        entry = super().__new__(cls, (meta, result, error))
        entry.byte_count = byte_count
        return entry


class RenderResultQueue(queue.Queue):
    """Direct coordinator reads also release credits when no progress reducer is used."""

    def __init__(self, pool):
        super().__init__()
        self._pool = ref(pool)

    def get(self, block=True, timeout=None):
        entry = self.get_for_reduction(block, timeout)
        pool = self._pool()
        if pool is not None and isinstance(entry, RenderCompletion):
            window = pool._render_window
            window.consumed(entry)
            if entry[2] is None:
                window.fill(pool._dispatch_render, pack=pool._pool is not None)
        return entry

    def get_for_reduction(self, block=True, timeout=None):
        # The reducer returns its credit after merging the result successfully.
        return super().get(block, timeout)


@dataclass
class _Phase:
    handle: object
    meta: tuple
    index: int = 0


class RenderWindow:
    """Only the coordinator refills. Completed results keep their credit until consumed."""

    def __init__(self, workers, *, byte_limit=8 * 1024**2):
        self.capacity = max(1, 4 * workers)
        self.byte_limit = byte_limit
        self.phases = deque()
        self.staged = None
        self.count = self.bytes = 0
        self.progress = {}
        self.unclaimed = {}

    def fill(self, dispatch, *, pack):
        while self.phases and self.count < self.capacity and self.bytes < self.byte_limit:
            phase = self.phases[0]
            if self.staged is None:
                if pack:
                    data = pickle.dumps(phase.handle.tasks[phase.index], protocol=pickle.HIGHEST_PROTOCOL)
                    self.staged = (PackedTask(data), len(data))
                else:
                    # The thread backend indexes the same parent-owned plan.
                    self.staged = (phase.index, 0)
            argument, size = self.staged
            if self.count and self.bytes + size > self.byte_limit:
                break
            dispatch(phase.handle, phase.meta, argument, size)
            self.staged = None
            self.count += 1
            self.bytes += size
            phase.index += 1
            if phase.index == len(phase.handle.tasks):
                self.phases.popleft()

    def add(self, handle, meta, progress):
        if len(handle.tasks):
            self.phases.append(_Phase(handle, meta))
            if progress is not None:
                self.progress[int(meta[0])] = progress

    def consumed(self, entry):
        self.count -= 1
        self.bytes -= entry.byte_count
