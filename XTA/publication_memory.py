"""Reserve bounded retained-payload RAM before dispatching native shell owners."""
from __future__ import annotations

import os
import math
import mmap
from pathlib import Path
from .config import GIB
from .runtime import HYBRID_DEFERRED_RESULT_MODE, _register_memfd_owner, memfd_workspace_enabled, workspace_anon_cap_bytes, scratch_dir_is_memory_backed
from . import workspace
from .workspace import _env_flag, _env_float


def publication_ram_headroom():
    """Use physical/cgroup headroom only; spare swap is not a RAM cache budget.

    The sample starts after this call. Memfd page ownership relies on that order.
    """
    if os.name == 'nt':
        info = workspace._read_meminfo_bytes()
        if 'MemAvailable' not in info:
            try:
                import psutil
                return max(0, int(psutil.virtual_memory().available))
            except (ImportError, OSError, ValueError, AttributeError):
                return 0
        anon = workspace.available_anon_work_bytes(meminfo=info)
    else:
        info, cgroup, _ = workspace._memory_sample(include_meminfo=True, include_cgroup=True)
        anon = workspace._anon_headroom(info, cgroup)
    return max(0, min(int(info.get('MemAvailable', 0)), anon))


def d1_score_projection_workers(tasks, *, cpu_count, ram_bytes, scratch_bytes,
                                workspace_bytes, anon_cap=0):
    """Size concurrent eager score projections before issuing host memory grants."""
    by_view = {}
    for task in tasks:
        if 'd1_output_shape' in task:
            key = (task['model_name'], task['view'].name)
            # All leases for a view share one complete native score mmap.
            by_view[key] = max(by_view.get(key, 0), math.prod(task['processing_shape']))
    if not by_view:
        return 0, 0
    # Reserve most RAM and scratch for in-flight inference and staged outputs.
    # Charge the largest possible simultaneous set rather than the mean view.
    budget = min(max(0, int(ram_bytes)), max(0, int(scratch_bytes))) // 8
    if anon_cap > 0:
        budget = min(budget, anon_cap)
    limit = min(16, max(1, cpu_count // 4))
    reserved = 0
    workers = 0
    for native_bytes in sorted(by_view.values(), reverse=True)[:limit]:
        required = native_bytes + workspace_bytes
        if workers and reserved + required > budget:
            break
        # Keep the existing one-view path even on a small allocation.
        reserved += required
        workers += 1
    return workers, reserved


def policy_cpu_worker_buffer_plan(*, worker_count, cache_mib, batch_size, out_size,
                                  channels, prefetch_frames=0, strip_rows=128):
    """Reserve the CPU policy adapter's host buffers before admitting parents.

    The LRU can remain full while a new replay is constructed. Returned replay
    lists keep their maps alive after eviction, and assignment of the next pass
    overlaps the old and new batch. Image processing is sample-local, while
    rendered/output images and OpenVINO input buffers are batch-sized. Newton's
    float64 work arrays are bounded by strips, independently of raster height.
    These are CPU policy buffers only; callers add their existing CUDA reserve.
    """
    workers = max(0, int(worker_count))
    batch, raster, channel_count = (max(1, int(value)) for value in (batch_size, out_size, channels))
    rows = min(raster, max(1, int(strip_rows)))
    prefetch = max(batch, int(prefetch_frames))
    pixels = raster * raster
    cache = max(0, int(cache_mib)) * 1024**2
    # Forward/inverse float32 xy plus bool support is 17 bytes per pixel.
    # Charge the two live batch lists in addition to the persistent cache.
    replay = 2 * batch * pixels * 17
    # Retain render/augmented byte batches and normalized inference storage;
    # reserve additional single-sample photometry (noise/quantization/CLAHE).
    images = pixels * channel_count * (16 * batch + 64)
    rendering = pixels * channel_count * prefetch
    # Elastic field, mgrid intermediates, and affine/source map construction.
    maps = pixels * 64
    # Bilinear gathers, exact derivatives, residuals, Jacobians and Newton
    # updates overlap with prior-iteration values in NumPy expressions.
    inverse = rows * raster * 512
    per_worker = cache + replay + images + rendering + maps + inverse
    return dict(worker_count=workers, batch_size=batch, out_size=raster,
                channels=channel_count, prefetch_frames=prefetch, inverse_strip_rows=rows,
                cache_bytes_per_worker=cache, replay_bytes_per_worker=replay,
                image_bytes_per_worker=images, map_bytes_per_worker=maps,
                render_prefetch_bytes_per_worker=rendering,
                inverse_bytes_per_worker=inverse,
                bytes_per_worker=per_worker, total_bytes=workers * per_worker)


def native_fullframe_dense_reserve(tasks, *, total_dense_limit, min_conf=0.,
                                   tiling=False, nrrd_layers=False,
                                   retain_confidence=False):
    """Charge admitted native parents separately from packed D1 publication grants.

    Policy groups share the retirement window only when every parent is
    explicitly enrolled in scheduler admission with the same storage contract.
    Legacy file tasks still have no lifetime bound and reserve all canvases.
    This charges file-backed canvases too: a pathname on tmpfs is still RAM,
    and dirty pages on ordinary scratch are not immediately reclaimable.
    """
    parents = {}
    policy_groups = {}
    count = (2 if float(min_conf) > 0 or retain_confidence else 1) + (
        (3 if nrrd_layers else 1) if tiling else 0)
    has_policy_groups = False
    for grouped_task in tasks:
        siblings = grouped_task.get('augmentation_pass_tasks') or ()
        has_policy_groups = has_policy_groups or bool(siblings)
        members = (grouped_task, *siblings)
        if any(task.get('bounded_parent_admission', False) for task in members):
            if not all(task.get('bounded_parent_admission', False)
                       and task.get('kind') == 'fullframe' for task in members):
                raise ValueError('Native policy memory plan requires admission for every sibling parent')
            if {str(task.get('result_mode', 'file')) for task in members} not in ({'file'}, {'direct_union'}):
                raise ValueError('Native policy memory plan requires a uniform file or shared-parent contract')
        group = {}
        for task in members:
            mode = str(task.get('result_mode', 'file'))
            if task.get('kind') != 'fullframe' or mode not in ('file', 'direct_union', HYBRID_DEFERRED_RESULT_MODE):
                continue
            key = (str(task['model_name']), str(task['view'].name))
            shape = tuple(int(v) for v in task['processing_shape'])
            if len(shape) != 3 or min(shape) <= 0:
                raise ValueError('Native parent memory plan requires a positive 3D processing shape')
            bounded_policy = bool(mode in ('file', 'direct_union')
                                  and task.get('bounded_parent_admission', False))
            entry = (mode, math.prod(shape) * count, bounded_policy)
            if bounded_policy and key in group:
                raise ValueError(f'Native policy memory plan repeats a sibling parent: {key}')
            if key in parents and parents[key] != entry:
                raise ValueError(f'Native parent memory plan has inconsistent tasks for {key}')
            parents[key] = entry
            group[key] = entry
        if any(entry[2] for entry in group.values()):
            if not all(entry[2] for entry in group.values()):
                raise ValueError('Native policy memory plan requires admission for every sibling parent')
            group_key = frozenset(group)
            for key in group:
                previous = policy_groups.get(key)
                if previous is not None and previous != group_key:
                    raise ValueError(f'Native policy parent belongs to inconsistent admission groups: {key}')
                policy_groups[key] = group_key
            group_bytes = sum(entry[1] for entry in group.values())
            if group_bytes > int(total_dense_limit):
                raise RuntimeError(
                    f'External-policy parent group requires {group_bytes / GIB:.1f} GiB '
                    f'of simultaneous dense canvases, exceeding the '
                    f'{int(total_dense_limit) / GIB:.1f} GiB dense admission limit. '
                    'All passes of one group must fit together to reuse each rendered batch. '
                    'Reduce --augmentation_ratio or raise YOLO_TTA_DIRECT_UNION_TOTAL_GIB '
                    'only with sufficient physical/cgroup memory headroom.')
    unbounded = sum(size for mode, size, bounded in parents.values() if mode == 'file' and not bounded)
    if unbounded > int(total_dense_limit) and len(parents) > 1:
        advice = (
            'External-policy passes require bounded parent retirement to share a memory window; '
            'reduce --augmentation_ratio or selected '
            'views/angles, or increase YOLO_TTA_DIRECT_UNION_TOTAL_GIB only with sufficient '
            'real memory headroom. '
            if has_policy_groups else
            'Reduce the requested native views or use process workers for bounded shared unions. '
        )
        raise RuntimeError(
            f'File-mode full-frame unions require {unbounded / GIB:.1f} GiB of retained '
            f'parent canvases, exceeding the {int(total_dense_limit) / GIB:.1f} GiB dense limit. '
            + advice + 'File-mode unions have no parent admission.')
    shared = [size for mode, size, bounded in parents.values() if mode != 'file' or bounded]
    # Preserve the established emergency lane for ordinary shared parents.
    # Policy groups require their complete set of passes to fit the hard window.
    oversized_shared = max((size for mode, size, bounded in parents.values()
                            if mode != 'file' and not bounded), default=0)
    admitted = min(sum(shared), max(int(total_dense_limit), oversized_shared))
    return int(unbounded + admitted)


def policy_parent_memory_plan(tasks, *, requested_dense_limit, available_ram_bytes,
                              source_shape, output_reserve_bytes=0,
                              parent_transient_reserve_bytes=0,
                              worker_buffer_reserve_bytes=0, batch_size=1):
    """Bound policy parents and auxiliary outputs within physical/cgroup RAM.

    Policy full-frame leases partition each parent and cannot be split again.
    Shared workers write directly into admitted parent windows; no second copy
    is retained for normal result masks. File compatibility additionally retains
    at most one window's worth of results until coordinator collection. Explicit
    azimuthal seam files remain charged under both storage contracts.
    Packed support also includes its raw and pending compressed representations;
    its ratio uses actual model-raster versus processing-plane dimensions.
    Caller supplies RAM headroom without swap and the independently admitted
    transient/output/batch bounds. Persistent output on tmpfs needs a separate
    retained-storage budget; it cannot be treated as ordinary disk spill.
    """
    shape = tuple(int(v) for v in source_shape)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError('Policy memory plan requires a positive 3D source shape')
    coverage_numerator, coverage_denominator = 0, 1
    results_numerator, results_denominator = 0, 1
    for task in tasks:
        if task.get('kind') != 'fullframe' or not task.get('augmentation_pass_tasks'):
            continue
        group = (task, *task['augmentation_pass_tasks'])
        modes = {str(parent.get('result_mode', 'file')) for parent in group}
        if modes not in ({'file'}, {'direct_union'}):
            raise ValueError('Policy memory plan requires a uniform file or shared-parent contract')
        marked = [bool(parent.get('bounded_parent_admission', False)) for parent in group]
        if ((modes == {'direct_union'} or any(marked)) and not all(marked)):
            raise ValueError('Policy memory plan requires admission for every sibling parent')
        if not all(parent.get('kind') == 'fullframe' for parent in group):
            raise ValueError('Policy parent memory plan cannot combine full-frame and tile outputs')
        parent_plane_bytes = 0
        support_bytes = 0
        slices = max(1, int(task.get('slice_count', task['processing_shape'][0])))
        padding = 0
        if str(getattr(task.get('view'), 'family', '')) == 'azimuthal':
            from .geometry import azimuthal_batch_padding_count
            padding = int(azimuthal_batch_padding_count(task['view'], slices,
                max(1, int(task.get('prediction_batch', batch_size))),
                slice_offset=int(task.get('slice_start', 0))))
        # Shared policy parents receive D2H directly into their disjoint window.
        # Only explicit seam slots need separate files; fallback mode also keeps
        # the normal task-window result until coordinator collection.
        result_slices = padding + (0 if str(task.get('result_mode', 'file')) == 'direct_union' else slices)
        if result_slices * results_denominator > results_numerator * slices:
            results_numerator, results_denominator = result_slices, slices
        for index, parent in enumerate(group):
            plane_shape = tuple(int(v) for v in parent['processing_shape'])
            if len(plane_shape) != 3 or min(plane_shape) <= 0:
                raise ValueError('Policy memory plan requires positive 3D processing shapes')
            # Counting only union canvases is conservative when confidence or
            # tile category canvases make the admitted dense set larger.
            parent_plane_bytes += plane_shape[1] * plane_shape[2]
            settings = parent.get('augmentation_settings', task.get('augmentation_settings'))
            if index and str(getattr(settings, 'coverage', 'packed')) != 'none':
                raster = max(1, int(parent.get('out_size', max(plane_shape[1:]))))
                support_bytes += raster * ((raster + 7) // 8)
        # npz may expand incompressible support slightly. Include both its raw
        # and compressed files; small per-file headers fit the safety margin.
        numerator = 201 * support_bytes * (slices + padding)
        denominator = 100 * parent_plane_bytes * slices
        if numerator * coverage_denominator > coverage_numerator * denominator:
            coverage_numerator, coverage_denominator = numerator, denominator

    available = max(0, int(available_ram_bytes))
    requested = max(0, int(requested_dense_limit))
    safety = min(32 * GIB, max(64 * 1024**2, available // 32))
    topology = 5 * math.prod(shape)
    output = max(0, int(output_reserve_bytes))
    transient = max(0, int(parent_transient_reserve_bytes))
    workers = max(0, int(worker_buffer_reserve_bytes))
    fixed = safety + topology + output + transient + workers
    remaining = max(0, available - fixed)
    denominator = coverage_denominator * results_denominator
    numerator = (denominator + results_numerator * coverage_denominator
                 + coverage_numerator * results_denominator)
    # Individual ceilings below may add two bytes; keep that rounding inside RAM.
    dense = min(requested, max(0, remaining - 2) * denominator // numerator)
    results = (dense * results_numerator + results_denominator - 1) // results_denominator
    coverage = (dense * coverage_numerator + coverage_denominator - 1) // coverage_denominator
    return dict(requested_dense_limit_bytes=requested, available_ram_bytes=available,
        dense_limit_bytes=dense, file_result_reserve_bytes=results,
        coverage_reserve_bytes=coverage, safety_reserve_bytes=safety,
        source_topology_reserve_bytes=topology, output_reserve_bytes=output,
        parent_transient_reserve_bytes=transient, worker_buffer_reserve_bytes=workers,
        fixed_reserve_bytes=fixed, total_reserve_bytes=fixed + dense + results + coverage,
        file_result_ratio_numerator=results_numerator,
        file_result_ratio_denominator=results_denominator,
        coverage_ratio_numerator=coverage_numerator,
        coverage_ratio_denominator=coverage_denominator)


def retained_payload_plan(shapes, available, worker_count, publication_pending, unpack_bytes, *, cap=0,
                          output_reserve_bytes=0, native_dense_reserve_bytes=0, worker_buffer_reserve_bytes=0,
                          host_reserve_floor=0):
    """Reserve future topology/union and all admitted host publication bitsets.

    Each independent backing owns whole pages up to its worst-case packed
    payload until the producer seals it. Writers still receive the exact byte
    limit. Independent workers cannot promise themselves the same free RAM.
    """
    shapes = [tuple(map(int, s)) for s in shapes]
    if any(len(s) != 3 or min(s) <= 0 for s in shapes):
        raise ValueError('Publication memory plan requires positive 3D shapes')
    dense = max((t * h * w for t, h, w in shapes), default=0)
    words = ((dense + 31) // 32) * 4
    # Five uint8-volume equivalents reserve the final union and worst-case uint32
    # local label raster. Host bitsets cover every publication credit, plus the
    # currently computing owner on each worker. Other work keeps a fixed margin.
    safety = 32 * GIB
    reserve = safety + 5 * dense + max(0, int(worker_count)) * (
        (max(0, int(publication_pending)) + 1) * words
        + 2 * max(1, int(publication_pending)) * max(0, int(unpack_bytes)))
    reserve += max(0, int(output_reserve_bytes))
    reserve += max(0, int(native_dense_reserve_bytes))
    reserve += max(0, int(worker_buffer_reserve_bytes))
    # Policy preflight describes the same shared host space, with a separate
    # file-result partition and coverage. Its envelope is a floor, not another sum.
    reserve = max(reserve, int(host_reserve_floor))
    budget = max(0, int(available) - reserve) // 2
    if int(cap) > 0:
        budget = min(budget, int(cap))
    remaining = budget
    grants = []
    for t, h, w in shapes:
        need = RetainedPublicationGrants._page_bytes(t * h * ((w + 7) // 8))
        grant = need if need <= remaining else 0
        grants.append(grant)
        remaining -= grant
    return dict(reserve_bytes=reserve, budget_bytes=budget, safety_reserve_bytes=safety,
                worker_buffer_reserve_bytes=max(0, int(worker_buffer_reserve_bytes)),
                reserved_bytes=budget - remaining, grants=grants)


def publication_output_reserve(sink, window_bytes, member_bytes):
    """Budget actual sink concurrency, mirror canvases and gzip input/output windows."""
    if sink is None:
        return 0
    mirrors = list(sink.low_quality_specs)
    canvases = sum(int(np_size.output_shape_t_y_x[0]) * int(np_size.output_shape_t_y_x[1]) *
                   int(np_size.output_shape_t_y_x[2]) for np_size in mirrors)
    lanes = 1 + min(4, len(mirrors))
    windows = lanes * 2 * (max(0, int(window_bytes)) + 2 * max(0, int(member_bytes)))
    dense = int(sink.output_shape[0]) * int(sink.output_shape[1]) * int(sink.output_shape[2])
    # Include a worst-case global compressed spool as well as per-writer windows.
    return int(sink.max_workers) * (canvases + windows) + dense + dense // 100 + 1024**2


def terminal_parent_output_specs(tasks, *, temp_dir, source_shape, retire_dense,
        component_layers, tiled, interpolate, interpolation_passes, extrapolate):
    """Describe only terminal parents that execute the packed native route."""
    from .assembly import _terminal_packed_layer_destination
    from .packed_tilted_projection import terminal_native_source_packing_eligible
    output_shape = tuple(map(int, source_shape))
    if len(output_shape) != 3 or min(output_shape) < 1:
        raise ValueError('Projected parent output requires a positive source-grid shape')
    by_key = {}
    paths = {}
    for task in tasks:
        for member in (task, *task.get('augmentation_pass_tasks', ())):
            if (str(member.get('kind')) != 'fullframe'
                    or str(member.get('result_mode')) != 'direct_union'):
                continue
            shape = tuple(map(int, member.get('processing_shape', ())))
            if len(shape) != 3 or min(shape) < 1:
                continue
            view = member['view']
            if not terminal_native_source_packing_eligible(view, native_bytes=math.prod(shape),
                    retire_dense=retire_dense, component_layers=component_layers, tiled=tiled,
                    prepublished=False, interpolate=interpolate,
                    interpolation_passes=interpolation_passes, extrapolate=extrapolate):
                continue
            key = (str(member['model_name']), str(view.name))
            _layer_key, path = _terminal_packed_layer_destination(temp_dir, view)
            path = str(path.absolute())
            if path in paths and paths[path] != key:
                raise ValueError('Projected parent publication path belongs to multiple layer identities')
            paths[path] = key
            by_key[key] = dict(key=key, path=path, shape=output_shape)
    return list(by_key.values())


class RetainedPublicationGrants:
    """Coordinator-owned, single-use layer grants. Only successful producers can seal."""

    def __init__(self, entries, reserve, descriptor_limit):
        self.entries = {entry['key']: entry for entry in entries}
        if len(self.entries) != len(entries):
            raise ValueError('Publication grants require unique model/view identities')
        self.reserve = reserve
        self.descriptor_limit = descriptor_limit
        self.issued = 0
        self.available = 0
        self.active = {}
        self.waiting = set()

    @staticmethod
    def _page_bytes(size):
        return ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE

    def issue(self, entry):
        """Bind one new descriptor to this layer, including all its worker chunks."""
        key, path, shape = entry['key'], entry['path'], entry['shape']
        limit = entry['payload_bytes']
        fd = os.memfd_create('xta-packed-publication', flags=getattr(os, 'MFD_CLOEXEC', 0))
        try:
            registration = _register_memfd_owner(str(Path(path) / 'chunks.bin'), fd,
                                                  'planned packed source contribution')
        except BaseException:
            os.close(fd)
            raise
        backing = f'/proc/{os.getpid()}/fd/{fd}'
        self.active[key] = (limit, registration)
        self.issued += 1
        if entry['tasks'] is not None:
            for task in entry['tasks']:
                task.update(d1_memory_payload_path=backing, d1_memory_payload_limit=limit,
                            d1_memory_payload_reserve=self.reserve)
        return dict(key=key, path=path, shape=shape, payload_backing=backing,
                    payload_limit=limit, reserve_bytes=self.reserve)

    def claim(self, key):
        """Use the pool's spare and returned pages for a complete bound, or take disk immediately."""
        if key not in self.waiting:
            return None
        self.waiting.remove(key)
        entry = self.entries[key]
        cost = self._page_bytes(entry['payload_bytes'])
        if cost > self.available or self.issued >= self.descriptor_limit:
            return None
        try:
            descriptor = self.issue(entry)
        except OSError:
            return None
        self.available -= cost
        from .runtime import runtime_telemetry
        runtime_telemetry().add('publication.reassigned_grant_bytes', cost)
        return descriptor

    def needs_worker_preparation(self, key):
        return key in self.waiting and self.entries[key]['tasks'] is not None

    def seal(self, key, *, path=None):
        """Return only impossible growth. Readers keep the original FD and its pages."""
        from .runtime import _pinned_memfd_owners
        grant = self.active.get(key)
        if grant is None:
            return 0
        limit, registration = grant
        store = Path(self.entries[key]['path'])
        if path is not None and Path(path).absolute() != store:
            raise RuntimeError(f'Publication for {key} returned an unexpected store')
        payload = str(store / 'chunks.bin')
        with _pinned_memfd_owners([payload]) as pins:
            if payload not in pins or pins[payload].entry is not registration:
                del self.active[key]
                return 0
            size = os.fstat(pins[payload].fd).st_size
        if size > limit:
            raise RuntimeError(f'Sealed publication {key} exceeds its retained payload grant')
        returned = self._page_bytes(limit) - self._page_bytes(size)
        del self.active[key]
        self.available += returned
        from .runtime import runtime_telemetry
        runtime_telemetry().add('publication.sealed_payload_bytes', size)
        runtime_telemetry().add('publication.returned_grant_bytes', returned)
        return returned


def plan_native_publication_memory(tasks, *, worker_count, publication_pending, unpack_bytes,
                                   output_reserve_bytes=0, native_dense_reserve_bytes=0, worker_buffer_reserve_bytes=0,
                                   projected_parent_outputs=(), host_reserve_floor=0, reserve_remainder=True):
    """Create parent-owned empty memfds; immutable task grants bound their growth."""
    if (not memfd_workspace_enabled() or scratch_dir_is_memory_backed()
            or not _env_flag('YOLO_TTA_PUBLICATION_RAM', True)
            or not _env_flag('YOLO_TTA_PACKED_OWNER_PUBLICATION', True)):
        return None
    by_path = {}
    for task in tasks:
        if (task.get('projection_contract') == 'radial_native_pull_v1'
                and task.get('result_mode') == 'd1_owner'
                and not task.get('d1_view_shadow_required')):
            by_path.setdefault(str(task['d1_store_dir']), []).append(task)
    parent_specs = list(projected_parent_outputs)
    if not by_path and not parent_specs:
        return None
    groups = list(by_path.values())
    shapes = [group[0]['d1_output_shape'] for group in groups]
    for group, shape in zip(groups, shapes):
        owners = {(str(task['model_name']), str(task['view'].name)) for task in group}
        if len(owners) != 1 or any(task['d1_output_shape'] != shape for task in group):
            print('Native publication RAM plan declined ambiguous layer identities; retaining disk backings.', flush=True)
            return None
    # All retained layers share one future-payload budget. A native parent
    # cannot independently promise itself RAM already granted to Radial D1.
    entries = [dict(path=str(Path(group[0]['d1_store_dir']).absolute()),
                    tasks=group, key=(str(group[0]['model_name']), str(group[0]['view'].name)),
                    shape=tuple(map(int, shape))) for group, shape in zip(groups, shapes)]
    parent_paths = {entry['path'] for entry in entries}
    parent_keys = set()
    for spec in parent_specs:
        key = tuple(map(str, spec['key']))
        path = str(Path(spec['path']).absolute())
        shape = tuple(map(int, spec['shape']))
        if len(key) != 2 or key in parent_keys or path in parent_paths:
            raise ValueError('Projected parent RAM plan requires unique layer keys and paths')
        parent_keys.add(key)
        parent_paths.add(path)
        shapes.append(shape)
        entries.append(dict(path=path, tasks=None, key=key, shape=shape))
    if parent_specs:
        # Parent fallback is a large raw source-grid CVOL; Radial D1 already
        # falls back to compact row bits. Fund those expensive parent fallbacks
        # first while preserving the same single worst-case retained budget.
        count = len(parent_specs)
        entries = entries[-count:] + entries[:-count]
        shapes = shapes[-count:] + shapes[:-count]
    cap = max(0, int(_env_float('YOLO_TTA_PUBLICATION_RAM_GIB', 0.) * GIB))
    workspace_cap = int(workspace_anon_cap_bytes())
    if workspace_cap > 0:
        cap = min(cap, workspace_cap) if cap else workspace_cap
    headroom = publication_ram_headroom()
    plan = retained_payload_plan(shapes, headroom, worker_count, publication_pending, unpack_bytes,
                                 cap=cap, output_reserve_bytes=output_reserve_bytes,
                                 native_dense_reserve_bytes=native_dense_reserve_bytes,
                                 worker_buffer_reserve_bytes=worker_buffer_reserve_bytes,
                                 host_reserve_floor=host_reserve_floor)
    # Small volumes can admit many more layers than a process can hold open.
    # Leave descriptors for inference IPC, readers, codecs and final output.
    try:
        import resource
        soft_limit = int(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
        used_fds = len(os.listdir('/proc/self/fd'))
        descriptor_budget = 256 if soft_limit < 0 else max(0, min(256, (soft_limit-used_fds-64)//2))
    except (ImportError, OSError, ValueError):
        descriptor_budget = 0
    admitted = 0
    plan['parent_outputs'] = []
    for entry in entries:
        depth, height, width = entry['shape']
        entry['payload_bytes'] = depth * height * ((width + 7) // 8)
    ledger = RetainedPublicationGrants(entries, int(plan['reserve_bytes']), descriptor_budget)
    plan['ledger'] = ledger
    for index, (entry, grant) in enumerate(zip(entries, plan['grants'])):
        if not grant or admitted >= descriptor_budget:
            plan['grants'][index] = 0
            continue
        try:
            descriptor = ledger.issue(entry)
            if entry['tasks'] is None:
                plan['parent_outputs'].append(descriptor)
            admitted += 1
        except OSError as exc:
            plan['grants'][index] = 0
            print(f'Publication RAM backing unavailable; keeping disk payload: {exc}', flush=True)
    charged = sum(plan['grants'])
    if admitted < descriptor_budget and charged:
        # A later claim can combine released pages with the pool's unassigned
        # whole pages. Do not promise that remainder when tile journals need
        # priority, or when there is no possible recipient for it.
        capacity = plan['budget_bytes'] if reserve_remainder else charged
        spare = (capacity // mmap.PAGESIZE) * mmap.PAGESIZE - charged
        for entry, grant in zip(entries, plan['grants']):
            if grant:
                continue
            cost = ledger._page_bytes(entry['payload_bytes'])
            if cost <= capacity:
                ledger.waiting.add(entry['key'])
                # A failed descriptor creation can leave more spare RAM than
                # any remaining layer could use. Fund at most one such layer.
                ledger.available = max(ledger.available, min(spare, cost))
    plan['reuse_reserve_bytes'] = ledger.available
    plan['reserved_bytes'] = charged + ledger.available
    plan['parent_admitted_count'] = len(plan['parent_outputs'])
    plan['radial_admitted_count'] = admitted - plan['parent_admitted_count']
    plan['parent_reserved_bytes'] = sum(plan['grants'][:len(parent_specs)])
    plan['radial_reserved_bytes'] = charged - plan['parent_reserved_bytes']
    from .runtime import runtime_telemetry
    runtime_telemetry().gauge('publication.retained_memory_plan', dict(
        available_bytes=int(headroom), reserve_bytes=int(plan['reserve_bytes']),
        budget_bytes=int(plan['budget_bytes']), reserved_bytes=int(plan['reserved_bytes']),
        reuse_reserve_bytes=plan['reuse_reserve_bytes'],
        parent_count=len(parent_specs), parent_admitted_count=int(plan['parent_admitted_count']),
        parent_reserved_bytes=int(plan['parent_reserved_bytes']), radial_count=len(groups),
        radial_admitted_count=int(plan['radial_admitted_count']),
        radial_reserved_bytes=int(plan['radial_reserved_bytes']), descriptor_budget=descriptor_budget))
    print('Native publication RAM plan: '
          f'physical/cgroup_headroom={headroom / GIB:.1f} GiB, '
          f'future_work_reserve={plan["reserve_bytes"] / GIB:.1f} GiB, '
          f'native_dense_window={int(native_dense_reserve_bytes) / GIB:.1f} GiB, '
          f'retained_budget={plan["budget_bytes"] / GIB:.1f} GiB, '
          f'worst_case_reserved={plan["reserved_bytes"] / GIB:.1f} GiB '
          f'(including {plan["reuse_reserve_bytes"] / GIB:.1f} GiB for reuse); '
          f'{admitted}/{len(entries)} layers admitted (fd_budget={descriptor_budget}); '
          f'parent={plan["parent_admitted_count"]}/{len(parent_specs)} '
          f'({plan["parent_reserved_bytes"] / GIB:.1f} GiB), '
          f'Radial={plan["radial_admitted_count"]}/{len(groups)} '
          f'({plan["radial_reserved_bytes"] / GIB:.1f} GiB), disk spill remains available.', flush=True)
    return plan
