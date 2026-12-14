"""TTA adapter for the frontend-independent reconciliation engine."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .reconciliation import EvidenceLayer, evidence_role, reconcile
from .reconciliation_policy import load_reconciliation_policy, validate_policy
from .runtime import close_memmap_array_without_flush, runtime_telemetry
from .workspace import _cpu_count


_MAX_UNION_COUNT_WORKERS = 2


def union_nrrd_exports_can_overlap(layer_sink, assembled_union, *, policy, source_shape_tyx):
    """Allow union postprocessing beside completed, independent component stores.

    Called only after scheduler producers have joined. The final sink wait still
    precedes output-manifest publication and scratch cleanup. Unknown backings,
    live arrays and ordinary raw maps retain the earlier export barrier.
    """
    from .interpolation import CTILE_INDEX_DTYPE, MASK_STORE_FORMATS

    policy = validate_policy(policy)
    if (policy['mode'] != 'union' or policy['decide'] is not None
            or not isinstance(assembled_union, np.ndarray)
            or tuple(assembled_union.shape) != tuple(source_shape_tyx)
            or assembled_union.dtype not in (np.dtype(np.uint8), np.dtype(np.bool_))):
        return False
    snapshot = getattr(layer_sink, 'pending_layer_refs', None)
    if not callable(snapshot):
        return False

    # np.asarray(memmap) and its views retain the memmap in their base chain.
    # An unidentifiable external buffer cannot prove file-backed non-aliasing.
    union_files = set()
    owner = assembled_union
    seen = set()
    while isinstance(owner, np.ndarray) and id(owner) not in seen:
        seen.add(id(owner))
        if isinstance(owner, np.memmap):
            try:
                identity = os.stat(owner.filename)
            except (OSError, TypeError, ValueError):
                return False
            if not identity.st_ino:
                return False
            union_files.add((identity.st_dev, identity.st_ino))
            break
        if owner.base is None and owner.flags.owndata:
            break
        owner = owner.base
    else:
        return False

    for ref in snapshot():
        if (getattr(ref, 'live_array', None) is not None
                or getattr(ref, 'storage_format', '') not in MASK_STORE_FORMATS):
            return False
        try:
            root = Path(ref.path)
            metadata = json.loads((root / 'meta.json').read_text(encoding='utf-8'))
            shape = tuple(int(value) for value in metadata['shape'])
            paths = [root / name for name in ('meta.json', 'index.bin', 'chunks.bin')]
            identities = [path.stat() for path in paths]
            # Raw-bbox writers publish meta.json after closing the payload and
            # writing the final index. Their immutable files remain owned by the
            # run until the final sink join; check that this is a complete store.
            if (metadata['format'] != ref.storage_format or shape != tuple(ref.shape)
                    or len(shape) != 3 or min(shape) <= 0
                    or metadata['index_record_bytes'] != CTILE_INDEX_DTYPE.itemsize
                    or identities[1].st_size != shape[0] * CTILE_INDEX_DTYPE.itemsize
                    or metadata['stats']['raw_payload_bytes'] != identities[2].st_size
                    or any(not item.st_ino or (item.st_dev, item.st_ino) in union_files
                           for item in identities)):
                return False
        except (OSError, ValueError, TypeError, KeyError):
            return False
    return True


def preflight_reconciliation(views, *, source_shape_tyx, processing_shape_tyx, settings, policy,
                             include_extrapolation=False):
    """Check a conservative planned-view workspace before model inference begins."""
    from .reconciliation import voting_memory_plan
    from .reconciliation_geometry import section_descriptor
    context = dict(views_by_name={str(view.name): view for view in views},
                   source_shape_tyx=tuple(source_shape_tyx), processing_shape_tyx=tuple(processing_shape_tyx))
    groups = set()
    union_only = policy['mode'] == 'union' and policy['decide'] is None
    if union_only:
        return {**_union_reuse_count_plan(source_shape_tyx, settings.memory_mib),
                'planned_group_count': 0, 'memory_mib': settings.memory_mib}
    if not union_only:
        for view in views:
            metadata = dict(view_name=view.name, physical_view_name=view.physical_view_name or view.name,
                            view_family=view.family)
            key = (section_descriptor(metadata, geometry_context=context)['group_key']
                   if policy['grouping'] == 'sections' else metadata['physical_view_name'])
            groups.add(key)
    plan = voting_memory_plan(source_shape_tyx, len(groups), settings.memory_mib,
        union_only=union_only, include_extrapolation=include_extrapolation)
    if policy['island_weighting'] and not union_only:
        from .reconciliation_components import _plan_slabs
        _plan_slabs(source_shape_tyx, float(settings.memory_mib) * .8)
    return {**plan, 'planned_group_count': len(groups), 'memory_mib': settings.memory_mib}


class RuntimeLayer:
    """Read an immutable component backing with the existing output mapping."""
    def __init__(self, ref, output_shape):
        from .outputs import _open_nrrd_layer_ref, _nrrd_layer_ref_is_raw_bbox_store
        from .interpolation import RawBBoxMaskStore
        self.ref, self.shape_tyx = ref, tuple(map(int, output_shape))
        self.source = (RawBBoxMaskStore.open(ref.path, mmap_payload=True)
                       if _nrrd_layer_ref_is_raw_bbox_store(ref) else _open_nrrd_layer_ref(ref))
        self.read_mask_crop = (self.source.decode_slice_crop if isinstance(self.source, RawBBoxMaskStore)
                               and self.source.shape == self.shape_tyx else None)

    def mask_crop_bounds(self):
        """Bound foreground using the same slice index as the packed decoder."""
        if self.read_mask_crop is None:
            return None
        index = self.source.index
        if np.any((index['kind'] != 0) & (index['kind'] != 1)):
            return None
        occupied = np.flatnonzero(index['kind'] == 1)
        if not occupied.size:
            return (0, 0, 0, 0, 0, 0)
        bounds = index[occupied]
        if (np.any(bounds['y0'] < 0) or np.any(bounds['x0'] < 0)
                or np.any(bounds['y1'] <= bounds['y0']) or np.any(bounds['x1'] <= bounds['x0'])
                or np.any(bounds['y1'] > self.shape_tyx[1]) or np.any(bounds['x1'] > self.shape_tyx[2])):
            return None
        return (int(occupied[0]), int(occupied[-1])+1,
                int(bounds['y0'].min()), int(bounds['y1'].max()),
                int(bounds['x0'].min()), int(bounds['x1'].max()))

    def read_slab(self, z0, z1):
        from .interpolation import RawBBoxMaskStore
        from .outputs import _read_layer_slice_in_output_shape
        if not 0 <= z0 <= z1 <= self.shape_tyx[0]:
            raise IndexError('Reconciliation read is outside the reference grid')
        if z0 == z1:
            raise ValueError('need at least one array to stack')
        native_shape = self.source.shape == self.shape_tyx
        if native_shape and not isinstance(self.source, RawBBoxMaskStore):
            return np.array(self.source[z0:z1], dtype=np.uint8, copy=True, order='C')
        slab = np.empty((z1-z0, *self.shape_tyx[1:]), np.uint8)
        for destination, z in zip(slab, range(z0, z1)):
            if native_shape:
                self.source.fill_decoded_slice_into(z, destination)
            else:
                destination[:] = _read_layer_slice_in_output_shape(self.source, self.shape_tyx, z)
        return slab

    def close(self):
        from .outputs import _close_nrrd_layer_source
        self.read_mask_crop = None
        if self.source is not None:
            _close_nrrd_layer_source(self.source)
            self.source = None


def _union_reuse_count_plan(shape_tyx, memory_mib):
    """Bound count windows while borrowing the pipeline's already-owned union."""
    shape = tuple(int(value) for value in shape_tyx)
    if len(shape) != 3 or min(shape) <= 0 or not math.isfinite(float(memory_mib)) or memory_mib <= 0:
        raise ValueError('Union reuse requires a positive TYX shape and memory budget')
    budget = int(float(memory_mib) * 1024**2)
    if budget < shape[2]:
        raise ValueError(f'Union counting needs at least {shape[2]} bytes for one row')
    rows = min(shape[1], max(1, budget // shape[2]))
    window_bytes = rows * shape[2]
    # Each scan borrows a disjoint Z range. Leave small inputs on the calling
    # thread, and cap the number of streams competing for memory bandwidth.
    workers = max(1, min(_MAX_UNION_COUNT_WORKERS, _cpu_count(), shape[0], budget // window_bytes,
                         math.prod(shape) // (64 * 1024**2)))
    return dict(strategy='reuse_assembled_union', slab_depth=1, count_window_rows=rows,
                minimum_working_bytes=shape[2], planned_working_bytes=workers * window_bytes,
                bytes_per_voxel=1, new_source_volume_bytes=0, count_workers=workers)


def _reconciliation_refs(refs, shape, *, needs_confidence, packed_components=()):
    """Resolve layer identity and metadata without opening component payloads."""
    from .confidence_evidence import lookup_confidence_evidence
    from .outputs import _nrrd_layer_zero_skip_window
    result, seen = [], {}
    for ref in refs:
        if (str(getattr(ref, 'layer_role', 'additive_component')) != 'additive_component'
                or str(getattr(ref, 'recomposition_op', 'union')) != 'union'
                or str(getattr(ref, 'source', '')) == 'global'):
            continue
        identity = f'{ref.model_name}/{ref.key}'
        signature = (str(Path(ref.path).resolve()), tuple(ref.shape), ref.source, ref.mask_kind)
        if identity in seen:
            if seen[identity] != signature:
                raise ValueError(f'Conflicting reconciliation layer identity: {identity}')
            continue
        seen[identity] = signature
        metadata = {field.name: getattr(ref, field.name) for field in fields(ref)
                    if field.name not in {'live_array', 'path'}}
        metadata.update(layer_key=ref.key, empty_segment=_nrrd_layer_zero_skip_window(ref, shape) == (0, 0))
        if (str(metadata.get('interpolation_backend', '')).lower() == 'sam'
                and metadata.get('mask_kind') == 'bridge'):
            if metadata.get('proposal_selection_status') != 'policy_selected':
                raise ValueError('SAM source reconciliation requires completed proposal-quality selection')
            if metadata.get('interpolation_direction') not in {'forward', 'backward'}:
                raise ValueError('SAM source reconciliation requires explicit view-native direction')
        evidence_role(metadata)
        if metadata.get('mask_kind') == 'extrapolation':
            tail = metadata.get('extrapolation_provenance') or {}
            if tail.get('backend') != 'sam' or tail.get('direction') not in {'forward', 'backward'}:
                raise ValueError('SAM extrapolation reconciliation requires explicit tail provenance')
        confidence = lookup_confidence_evidence(ref)
        if confidence is not None:
            if needs_confidence and tuple(confidence.shape) != shape:
                raise ValueError(f'Confidence grid does not match layer {identity}')
            metadata['confidence_evidence'] = str(confidence.path)
            metadata['confidence_coordinate_space'] = getattr(confidence, 'coordinate_space', 'source')
            metadata['confidence_storage_shape_tyx'] = list(getattr(confidence, 'storage_shape', confidence.shape))
        result.append((identity, ref, metadata, confidence))
    for component in packed_components:
        from .sweep_packed_handoff import PublishedUnionComponent
        if not isinstance(component, PublishedUnionComponent) or tuple(component.shape) != shape:
            raise ValueError('Invalid packed sweep component metadata')
        identity = f'{component.model_name}/{component.key}'
        if identity in seen:
            raise ValueError(f'Conflicting reconciliation layer identity: {identity}')
        seen[identity] = None
        metadata = dict(component.metadata, layer_key=component.key,
                        empty_segment=_nrrd_layer_zero_skip_window(component, shape) == (0, 0))
        evidence_role(metadata)
        result.append((identity, component, metadata, None))
    return sorted(result, key=lambda item: item[0])


def _publish_reconciliation_report(report, records, settings, output_dir, *, publish=True):
    """Prepare the report, optionally publishing it as a standalone artifact."""
    from .confidence_evidence import current_published_confidence_manifest
    from .outputs import interpolation_layer_provenance

    output_dir = Path(output_dir)
    run_dir = output_dir.parent if publish else output_dir.resolve()
    confidence_manifest = current_published_confidence_manifest(run_dir)
    report.update(policy_path=settings.path, policy_sha256=settings.sha256,
                  stage='source_grid_before_global_postprocessing',
                  confidence_evidence=(confidence_manifest.relative_to(run_dir).as_posix()
                                       if confidence_manifest is not None else None),
                  source_layers_preserved=True)
    for identity, _ref, metadata, _confidence in records:
        report['layers'][identity]['metadata'] = {
            key: metadata.get(key) for key in ('model_name', 'layer_key', 'view_name',
                'physical_view_name', 'view_family', 'source', 'mask_kind', 'tile_config_id',
                'tile_acceptance', 'stage', 'confidence_evidence', 'confidence_coordinate_space',
                'confidence_storage_shape_tyx')}
        layer_metadata = report['layers'][identity]['metadata']
        if confidence_manifest is None:
            layer_metadata['confidence_evidence'] = None
        elif not publish and layer_metadata['confidence_evidence'] is not None:
            confidence_path = Path(layer_metadata['confidence_evidence']).resolve()
            layer_metadata['confidence_evidence'] = confidence_path.relative_to(run_dir).as_posix()
            layer_metadata['confidence_evidence_path_base'] = 'manifest_directory'
        layer_metadata.update(interpolation_layer_provenance(_ref, relative_to=output_dir))
        if metadata.get('interpolation_backend') == 'sam' and metadata.get('mask_kind') == 'bridge':
            report['layers'][identity]['final_connection_survival'] = 'not_assessed_after_global_postprocessing'
    if not publish:
        settings.assert_unchanged()
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    pending = output_dir / 'manifest.json.partial'
    try:
        pending.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        settings.assert_unchanged()
        pending.replace(output_dir / 'manifest.json')
    finally:
        pending.unlink(missing_ok=True)


def _reuse_assembled_union(assembled_union, records, *, shape, settings, policy, output_dir,
                           publish_report, packed_union):
    """Borrow the final additive union, counting it once without rebuilding it."""
    if (not isinstance(assembled_union, np.ndarray) or tuple(assembled_union.shape) != shape
            or assembled_union.dtype not in (np.dtype(np.uint8), np.dtype(np.bool_))):
        raise ValueError('Assembled reconciliation union must be a uint8/bool array on the source grid')
    plan = _union_reuse_count_plan(shape, settings.memory_mib)
    if packed_union is not None and packed_union.volume is assembled_union:
        total = packed_union.foreground_voxels
        counting = dict(count_source=packed_union.count_source, count_windows=0,
                        logical_union_count_bytes=0,
                        binary_validation=('packed_binary_expansion'
                                           if packed_union.count_source == 'packed_union_expansion'
                                           else 'assembled_binary_count'),
                        count_window_rows=0, count_workers=0)
    else:
        # Windows are bounded even when a native XY plane exceeds the budget.
        rows = plan['count_window_rows']
        check_binary = assembled_union.dtype == np.uint8
        workers = plan['count_workers']

        def count_range(worker):
            total = 0
            first = worker * shape[0] // workers
            stop = (worker + 1) * shape[0] // workers
            for z in range(first, stop):
                for y in range(0, shape[1], rows):
                    window = assembled_union[z, y:y + rows]
                    if check_binary and int(window.max(initial=0)) > 1:
                        raise ValueError('Assembled reconciliation union must contain binary 0/1 values')
                    total += int(np.count_nonzero(window))
            return total

        if workers == 1:
            total = count_range(0)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='xta-union-count') as pool:
                total = sum(pool.map(count_range, range(workers)))
        counting = dict(count_source='bounded_assembled_union_count',
                        count_windows=shape[0] * ((shape[1] + rows - 1) // rows),
                        logical_union_count_bytes=math.prod(shape) * assembled_union.dtype.itemsize,
                        binary_validation='maximum_per_count_window' if check_binary else 'boolean_dtype',
                        count_window_rows=rows, count_workers=workers)
    layers = {identity: dict(group=0, role=evidence_role(metadata), island_weight=1.,
        foreground_voxels=0 if metadata['empty_segment'] else None,
        foreground_count_source='empty_segment_metadata' if metadata['empty_segment'] else 'not_rescanned')
        for identity, _ref, metadata, _confidence in records}
    report = dict(schema='xta.reconciliation/1', policy={key: value for key, value in policy.items()
                                                       if key not in {'decide', 'select_proposals'}},
        shape_tyx=list(shape), memory_mib=settings.memory_mib,
        slab_depth=plan['slab_depth'], planned_working_bytes=plan['planned_working_bytes'],
        layer_count=len(records), group_count=int(bool(records)), groups=['union'] if records else [],
        layers=layers, components={},
        counts=dict(candidate_voxels=total, retained_voxels=total, rejected_voxels=0,
                    duplicate_group_support_removed=None, confidence_known_voxels=None,
                    confidence_unknown_prediction_voxels=None, anchored_voxels=None),
        execution=dict(strategy='reuse_assembled_union', output_ownership='borrowed',
                       component_payload_reads=0, confidence_payload_reads=0, new_source_volume_bytes=0,
                        **counting),
        unmeasured_counts=['layer_foreground_voxels_without_empty_metadata',
                           'confidence_known_voxels', 'confidence_unknown_prediction_voxels',
                           'duplicate_group_support_removed', 'anchored_voxels'],
        evidence_interpretation='reuse of the pipeline-assembled additive union before global postprocessing')
    _record_source_bridge_survival(report, records, assembled_union, settings)
    _publish_reconciliation_report(report, records, settings, output_dir, publish=publish_report)
    return assembled_union, report


def reconcile_tta_layers(refs, *, views, source_shape_tyx, processing_shape_tyx,
                         settings, output_dir, workspace, policy=None, assembled_union=None,
                         packed_union=None, publish_report=True, packed_components=()):
    """Produce one source-grid result; component backings remain unmodified."""
    from .confidence_evidence import ConfidenceEvidenceRef
    from .confidence_storage import BLOCK_LAYOUT, BLOCK_SCHEMA

    policy = load_reconciliation_policy(settings) if policy is None else validate_policy(policy)
    settings.assert_unchanged()
    shape = tuple(map(int, source_shape_tyx))
    needs_confidence = policy['mode'] == 'confidence'
    if packed_components:
        from .sweep_packed_handoff import stock_additive_union
        if assembled_union is None or not stock_additive_union(settings, policy):
            raise ValueError('Packed sweep metadata requires a prepared stock additive union')
    records = _reconciliation_refs(refs, shape, needs_confidence=needs_confidence,
                                   packed_components=packed_components)
    if policy['mode'] == 'union' and policy['decide'] is None and assembled_union is not None:
        return _reuse_assembled_union(assembled_union, records, shape=shape, settings=settings,
                                     policy=policy, output_dir=output_dir, publish_report=publish_report,
                                     packed_union=packed_union)
    output_dir, workspace = Path(output_dir), Path(workspace)
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / 'reconciled_union.u8.dat'
    if path.exists():
        raise FileExistsError(f'Reconciliation output already exists: {path}')
    context = dict(views_by_name={str(view.name): view for view in views},
                   source_shape_tyx=shape, processing_shape_tyx=tuple(map(int, processing_shape_tyx)))
    owners, confidence_owners, layers = [], [], []
    parallel_layer_costs = {}
    output = None
    try:
        for identity, ref, metadata, confidence in records:
            owner = RuntimeLayer(ref, shape)
            owners.append(owner)
            confidence_reader = confidence.reader() if needs_confidence and confidence is not None else None
            if confidence_reader is not None:
                confidence_owners.append(confidence_reader)
            # Each runtime layer owns an independent directory-backed mask
            # reader and, in confidence mode, an independent source score reader.
            private_scores = confidence_reader is None or (
                type(confidence) is ConfidenceEvidenceRef and confidence.coordinate_space == 'source'
                and confidence.metadata.get('schema') == BLOCK_SCHEMA
                and confidence.metadata.get('layout') == BLOCK_LAYOUT)
            if (owner.read_mask_crop is not None and getattr(ref, 'live_array', None) is None
                    and Path(ref.path).is_dir() and private_scores):
                index = owner.source.index
                decoded_bytes = int(index['payload_nbytes'].sum(dtype=np.uint64))
                parallel_layer_costs[identity] = max(shape[0] * 64, decoded_bytes) if np.any(index['kind']) else 0
            layers.append(EvidenceLayer(identity, shape, metadata, owner.read_slab,
                                        confidence_reader, read_mask_crop=owner.read_mask_crop,
                                        mask_crop_bounds=owner.mask_crop_bounds() if policy['island_weighting'] else None))
        output = np.memmap(path, mode='w+', dtype=np.uint8, shape=shape)
        last = [0.]
        def progress(stage, current, total):
            now = time.monotonic()
            if now - last[0] >= 5 or current == total:
                print(f'Reconciliation {stage}: {current}/{total}', flush=True)
                last[0] = now
        def write(z0, z1, value):
            output[z0:z1] = value
        telemetry = runtime_telemetry()
        report = reconcile(layers, shape_tyx=shape, policy=policy, write_slab=write,
                           memory_mib=settings.memory_mib, geometry_context=context, progress=progress,
                           managed_workers=_cpu_count(), parallel_layer_costs=parallel_layer_costs,
                           phase_span=telemetry.span if telemetry.enabled else None)
        settings.assert_unchanged()
        output.flush()
        _record_source_bridge_survival(report, records, output, settings)
        _publish_reconciliation_report(report, records, settings, output_dir, publish=publish_report)
        return output, report
    except BaseException:
        if output is not None:
            close_memmap_array_without_flush(output, unlink_path=path if path.exists() else None)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # The last array consumer triggers deferred scratch deletion.
        raise
    finally:
        try:
            with ExitStack() as cleanup:
                for owner in owners:
                    cleanup.callback(owner.close)
                for owner in confidence_owners:
                    close = getattr(owner, 'close', None)
                    if callable(close):
                        cleanup.callback(close)
        except BaseException:
            if output is not None:
                close_memmap_array_without_flush(output, unlink_path=path if path.exists() else None)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def _record_source_bridge_survival(report, records, output, settings):
    """Record source filtering separately from native selection and final cleanup."""
    from .tta_outputs import measure_bridge_output_survival
    refs = [ref for _identity, ref, _metadata, _confidence in records]
    with runtime_telemetry().span('tta.survival.source_audit'):
        receipts = measure_bridge_output_survival(
            refs, output, memory_mib=settings.memory_mib,
            stage='source_grid_before_global_postprocessing',
        )
    for receipt in receipts:
        identity = f"{receipt['model_name']}/{receipt['layer_key']}"
        report['layers'][identity]['source_reconciliation_survival'] = receipt
        report['layers'][identity]['foreground_voxels'] = receipt['selected_voxels']
        report['layers'][identity]['foreground_count_source'] = 'selected_sam_source_survival_audit'
    if receipts:
        execution = report.setdefault('execution', {})
        audits = sum(receipt['component_payload_reads'] for receipt in receipts)
        execution['sam_survival_component_payload_reads'] = audits
        if execution.get('strategy') == 'reuse_assembled_union':
            execution['component_payload_reads'] = audits
        report['sam_connection_survival'] = dict(
            selected_bridge_selection='completed_before_source_reconciliation',
            source_grid_support='measured_per_directional_layer',
            source_grid_local_connectivity=('measured' if all(
                receipt['connection_survival'] in {'survived', 'connection_lost'} for receipt in receipts)
                else 'partially_assessed' if any(receipt['connection_survival'] in {'survived', 'connection_lost'}
                for receipt in receipts) else 'not_assessed'),
            final_output_after_global_postprocessing='not_assessed',
        )
