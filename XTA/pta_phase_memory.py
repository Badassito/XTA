"""Host volume and frame-buffer estimates for PTA phase admission."""

from __future__ import annotations

import math

import numpy as np


def sequence_frames_fit_decode_plane(spec, shape):
    """An invalid later frame can still allocate before OpenCV reports a mismatch."""
    if spec.kind != "sequence":
        return True
    try:
        from PIL import Image
        plane = math.prod(shape[1:])
        for path in spec.image_paths_by_index.values():
            with Image.open(path) as header:
                if header.width * header.height > plane:
                    return False
    except Exception:
        # Unsupported headers keep the loader's normal decoder/error path.
        return False
    return True


def raw_load_bytes(spec, shape, *, workers, jpeg_batch_size, jpeg_device_count, image_file_bytes=0):
    if shape is None or spec.label_source == "nrrd":
        # NRRD conversion can read a different source extent and scalar type.
        return None
    depth, height, width = shape
    plane = height * width
    if spec.kind == "video":
        # FFmpeg writes gray8 directly to the volume.
        return depth * plane + 4 * plane
    jpeg_lanes = 0
    if jpeg_device_count and all(path.suffix.lower() in (".jpg", ".jpeg")
                                for path in spec.image_paths_by_index.values()):
        jpeg_lanes = jpeg_batch_size * jpeg_device_count
    lanes = min(depth, max(1, workers, jpeg_lanes))
    # The destination, the OpenCV header/first frame, and concurrent
    # color decode, conversion, and gray8 handoff buffers.
    return plane * (depth + 1 + 16 * lanes) + image_file_bytes * lanes


def preparation_bytes(src, args, *, native_only, target_shape, workers, cpr):
    """Use decoded dimensions and the options that actually apply to this source."""
    shape = src.volume.shape
    labeled = src.label_source in ("nrrd", "yolo")
    if labeled and not native_only and (cpr or args.enable_3d_void_fill
            or args.enable_2D_hole_fill or args.save_nrrd):
        # Connected components, centerlines and NRRD codec work can depend
        # on image content. Run their preparation without another volume.
        return None
    coverage = bool(args.save_semantic and src.label_source == "yolo"
                    and src.volume_class == "partially_labeled" and not native_only)
    arrays = 1 + int(labeled) + int(coverage)
    source = math.prod(shape)
    target = math.prod(target_shape)
    # Include the possible shared publication copy of native mask/coverage,
    # fitted image/mask destinations, and parallel interpolate/threshold slabs.
    owners = source * (arrays + int(labeled) + int(coverage))
    if shape != target_shape:
        owners += arrays * target
    planes = min(workers, max(shape[0], target_shape[0]))
    scratch = planes * max(math.prod(shape[1:]), math.prod(target_shape[1:])) * 16
    if labeled and not native_only and args.gaussian_smoothing > 0 and args.gaussian_smoothing_passes:
        scratch += source * 16
    return owners + scratch


def prepared_backing_bytes(prep):
    """Each shared name or ndarray backing contributes once, including scalar masks."""
    blocks = {block.name: block.nbytes for block in prep.shm_blocks}
    arrays = ((prep.src.volume, prep.src.volume_block),
              (prep.src.mask_volume, None),
              (prep.volume_for_render, prep.volume_render_block),
              (prep.mask_for_render, prep.mask_render_block),
              (prep.semantic_coverage_for_render, prep.semantic_coverage_render_block))
    private = {}
    for array, block in arrays:
        if array is None or block is not None:
            continue
        backing = array
        while isinstance(backing.base, np.ndarray):
            backing = backing.base
        owner = backing.base if backing.base is not None else backing
        if isinstance(owner, memoryview):
            owner = owner.obj
        try:
            size = memoryview(owner).nbytes
        except TypeError:
            size = backing.nbytes
        private[id(owner)] = size
    return sum(blocks.values()) + sum(private.values())


def spherical_workspace_bytes(plans, *, owners):
    from .spherical_cuda import spherical_direction_key
    from .spherical_host_cache import pta_spherical_host_cache_budget, spherical_host_table_bytes

    keys = {spherical_direction_key(plan.view.shared_view, "cuda") for plan in plans
            if plan.view.family == "spherical" and plan.view.shared_view is not None}
    sizes = [sum(spherical_host_table_bytes(key[3], key[4], 8)) for key in keys]
    # Radius, output channels and categorical/intensity roles share a QSC patch.
    # If the cache declines a build, the owner can still use an uncached table.
    return owners * (min(pta_spherical_host_cache_budget(), sum(sizes)) + max(sizes, default=0))


def render_workspace_bytes(prep, *, workers, batch_size, overlay_workers=0,
                           overlay_pending_frames=0, overlay_tile_writer_limit=1):
    """Account concurrent frame, channel, tile and encoder staging arrays."""
    largest = largest_overlay = 0
    overlay_plans = [plan for plan in prep.plans if plan.overlay_path is not None] if prep.save_overlay else []
    overlay_lanes = min(len(overlay_plans), overlay_tile_writer_limit,
                        overlay_workers or min(16, max(1, workers // 4)))
    overlay_frames = max(1, workers // max(1, overlay_lanes))
    pending = overlay_pending_frames or min(64, 2 * overlay_frames)
    for plan in prep.plans:
        affine = plan.aff
        plane = max(plan.view.src_h * plan.view.src_w, affine.canvas_h * affine.canvas_w,
                    affine.out_h * affine.out_w)
        tiles = sum(tile.out_h * tile.out_w for tile in plan.tile_layout)
        channels = max(3, len(plan.channel_variant.offsets))
        # Geometry coordinates, foreground, coverage, channel construction,
        # detached encoder inputs, and publication can coexist on a lane.
        largest = max(largest, (plane + tiles) * (32 + 4 * channels))
        if overlay_lanes and plan.overlay_path is not None:
            # Ordered publication can hold completed RGB payloads behind a
            # late frame while other variants continue rendering.
            queued = min(plan.view.num_slices, pending) + 1
            largest_overlay = max(largest_overlay, 3 * (plane + tiles) * queued)
    return max(largest * workers * max(1, batch_size),
               largest * workers + largest_overlay * overlay_lanes)
