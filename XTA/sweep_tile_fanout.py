"""Share one complete crop-local detector result while each cutoff owns its tile cleanup."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np

from . import sweep_views


def _digest(fields):
    return hashlib.sha256(json.dumps(fields, ensure_ascii=True, separators=(',', ':'),
                                     allow_nan=False).encode('ascii')).hexdigest()


def tile_product(task):
    """Bind the logical tile to the exact parent, raster, crop, affine and score lane."""
    view, job = task['view'], task['job']
    crop = tuple(map(int, task['parent_crop']))
    shape = tuple(map(int, task['processing_shape']))
    height, width = map(int, task['threshold_plane_shape'])
    y0, y1, x0, x1 = crop
    parent_identity = task['sweep_fanout_identity']
    raster_digest = task['raster_plan_spec']['plan_digest']
    affine = np.asarray(task['M_out_to_processing'], dtype=np.float32)
    if (not parent_identity or not raster_digest or tuple(job.parent_crop) != crop
            or not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width)
            or shape != (int(view.num_slices), y1 - y0, x1 - x0)
            or int(task['slice_start']) != 0 or int(task['slice_count']) != shape[0]
            or affine.shape != (2, 3) or not np.isfinite(affine).all()
            or not np.array_equal(affine, job.M_out_to_crop)):
        raise sweep_views.SweepViewIntegrityError('Tile journal geometry or frame ownership differs')
    label = ['tile', str(view.name), str(job.config_id), str(job.tile_id)]
    identity = _digest([label, parent_identity, raster_digest, crop, shape, [height, width],
                        affine.tolist(), bool(task.get('result_conf_path'))])
    return 'tile/' + _digest(label), identity


def seal_tile_task(task, stats, cutoffs):
    """Commit exactly one complete crop or the worker's scalar-fallback decision."""
    name, identity = tile_product(task)
    receipt = stats.get('sweep_native_fanout')
    if receipt is None:
        receipt = dict(status='unsupported', reason='worker route has no native multi-cut decoder')
    return sweep_views.seal_view_family(task['model_name'], name, task['processing_shape'],
                                        cutoffs, receipts=[receipt], identity=identity)


def hydrate_worker_tile(task):
    """Restore crop-local bytes into an admitted native tile task's own result files."""
    if not task.get('sweep_tile_replay'):
        return None
    if (os.environ.get('XTA_YOLO_SWEEP_NATIVE_ROLE') != 'consume'
            or task.get('kind') != 'tile' or task.get('result_mode') != 'file'):
        raise sweep_views.SweepViewIntegrityError('Tile replay requires a consumer file-result ticket')
    name, identity = tile_product(task)
    model, shape = task['model_name'], tuple(map(int, task['processing_shape']))
    cutoff = int(os.environ['XTA_YOLO_SWEEP_CUTOFF_HUNDREDTHS'])
    state = sweep_views.view_family_status(model, name, cutoff, native_shape=shape, identity=identity)
    if state == 'fallback':
        return None
    if state != 'ready':
        raise sweep_views.SweepViewIntegrityError(f'Unexpected tile journal state {state!r}')

    from .runtime import close_memmap_array_without_flush, wait_for_retired_memmap_unlinks
    paths = [Path(task['result_mask_path'])]
    if task.get('result_conf_path'):
        paths.append(Path(task['result_conf_path']))
    preallocated = bool(task.get('result_workspace_preallocated'))
    mappings = []
    try:
        for path in paths:
            mappings.append(np.memmap(path, dtype=np.uint8, mode='r+' if preallocated else 'w+', shape=shape))
        metadata = sweep_views.hydrate(model, name, cutoff, *mappings,
                                      targets_zeroed=not preallocated, identity=identity)
        # A successful actor result still has parent-side CTILE cleanup and
        # configuration joins ahead. The sweep owns the immutable tile journal
        # and its disk quota until every branch has settled.
    except BaseException as error:
        # A reader exception can hold a derived view. Release it before Windows unlink.
        traceback.clear_frames(error.__traceback__)
        opened = paths[:len(mappings)]
        for index, path in enumerate(opened):
            try:
                close_memmap_array_without_flush(mappings[index], unlink_path=path)
            except Exception as cleanup:
                if hasattr(error, 'add_note'):
                    error.add_note(f'Closing incomplete tile result {path} failed: {cleanup}')
        mappings.clear()
        for path in opened:
            try:
                wait_for_retired_memmap_unlinks(path=path)
            except Exception as cleanup:
                if hasattr(error, 'add_note'):
                    error.add_note(f'Retiring incomplete tile result {path} failed: {cleanup}')
        raise
    finally:
        mappings.clear()
    return dict(prediction_count=metadata['prediction_count'], frames_with_predictions=metadata['frames_with_predictions'],
                azimuthal_padding_processed=0, render_path='sweep_tile_journal', render_frames=0,
                render_recovered_on_cpu=False, sweep_tile_fanout_hydrated=True)
