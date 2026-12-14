"""Publish TTA cutoffs as stock Slicer segments and count overlays.

Managed sweeps publish canonical groups for every exported grid using their
private cutoff files. Offline packaging of existing scalar branches leaves
their NRRDs in place and can keep the native grid reference-only when a preview
grid exists.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from urllib.parse import quote
import uuid

from .artifact_archive import split_reference
from .confidence_retention import published_confidence_manifest
from .grouped_seg_nrrd import GroupedSegment, write_grouped_seg_nrrd
from .json_publication import _fsync_parent_directory, _staged_sweep_directory, write_json_atomic
from .reconciliation_io import FileLayer, LayerCollection, _budget, _same_geometry, read_layer_manifest
from .review_compression import review_gzip_pool
from .sweep_coverage import DirectCoverage, plan_direct_coverage, write_coverage_colors
from .sweep_grouped_reader import embedded_catalogue_bytes, embedded_layer_metadata


SCHEMA = "xta.sweep_review/1"
GROUPED = "grouped"
REFERENCE_ONLY = "reference_only"
_MAX_CHANNELS = 64
_EMBEDDED_CATALOGUE_DERIVED_FIELDS = frozenset({
    "layout", "run_id", "exported_axes", "output_shape_tyx", "layer_count", "layers",
    "notes", "stored_layout", "source_storage", "review_manifest", "grid_id", "cutoff_cent",
})
# Bound the padded volume created by bundling multiple otherwise sparse masks.
_MAX_GROUP_BYTES = 2 * 1024**3
_MAX_WORKERS = 8
_EMPTY = (0, -1, 0, -1, 0, -1)


def _relative(path, base):
    return Path(os.path.relpath(path, base)).as_posix()


def _identifier(*parts):
    # Hash only names/identities, never the volume payload.
    encoded = json.dumps(parts, ensure_ascii=True, separators=(",", ":"))
    return uuid.uuid5(uuid.NAMESPACE_URL, "xta.sweep_review/1/" + encoded).hex


def _read_identity(path):
    content = path.read_bytes()
    return content, hashlib.sha256(content).hexdigest()


def _manifest_paths(branch):
    candidates = list((branch / "nrrd").glob("*_nrrd_manifest.json"))
    candidates += list((branch / "low_quality").glob("*/nrrd/*_nrrd_manifest.json"))
    grids = {}
    for path in sorted(candidates):
        rel = path.relative_to(branch)
        grid_id = "native" if rel.parts[0] == "nrrd" else f"low_quality/{rel.parts[1]}"
        if grid_id in grids:
            raise ValueError(f"Multiple source NRRD manifests for grid {grid_id} in {branch}")
        if not path.resolve().is_relative_to(branch):
            raise ValueError(f"Source NRRD manifest escapes its scalar output directory: {path}")
        grids[grid_id] = path
    return grids


def _role(metadata):
    kind = metadata.get("mask_kind")
    stage = str(metadata.get("stage", ""))
    if (kind == "yolo" and metadata.get("layer_role") == "additive_component"
            and metadata.get("recomposition_op") == "union" and
            (stage == "pre_interpolation" or stage == "pre_tile_interpolation"
             or stage.endswith("_pre_tile_interpolation"))):
        return "direct"
    if kind in ("bridge", "extrapolation"):
        return "generated"
    if metadata.get("source") == "global" and stage == "final_output_after_all_postprocessing":
        return "global"
    return "derived"


def _extent(layer):
    if not layer.header:  # explicitly empty layers can have no payload
        return _EMPTY
    values = tuple(int(v) for v in layer.header["Segment0_Extent"].split())
    if values[1] < values[0]:
        return _EMPTY
    return tuple(v + origin for i, origin in enumerate(reversed(layer.offset_tyx))
                 for v in values[2*i:2*i+2])


def _union(a, b):
    if a == _EMPTY:
        return b
    if b == _EMPTY:
        return a
    return tuple(v for i in range(3) for v in (min(a[2*i], b[2*i]), max(a[2*i+1], b[2*i+1])))


def _volume(extent):
    return math.prod(max(0, extent[i+1]-extent[i]+1) for i in (0,2,4))


@dataclass
class _Member:
    cutoff: int
    source: FileLayer
    info: dict
    extent: tuple

    def descriptor(self, sweep_id, grid_id, coverage, *, consolidated=False):
        _, y, x = self.source.offset_tyx
        _, height, width = self.source.stored_shape_tyx

        tags = {}
        for entry in self.source.header.get("Segment0_Tags", "").split("|"):
            key, separator, value = entry.partition(":")
            if separator and key:
                tags[key] = value
        tags.update({"XTA.SweepID": sweep_id, "XTA.GridID": grid_id,
                "XTA.SegmentID": self.info["segment_id"], "XTA.LogicalID": self.info["logical_id"],
                "XTA.CutoffCent": str(self.cutoff), "XTA.Role": self.info["role"],
                "XTA.Model": quote(self.info["model_name"], safe="._-/"),
                "XTA.LayerKey": quote(self.info["layer_key"], safe="._-/")})
        managed_source = None
        if consolidated and grid_id == "native":
            from .managed_review_source import read_native_review_source

            managed_source = read_native_review_source(self.source.path)
        direct = self.info["role"] == "direct"
        return GroupedSegment(self.info["segment_id"], self.info["display_name"],
                              tuple(self.info["color_rgb"]), None, tags, self.extent,
                              source_window_yx=(y, x, y + height, x + width),
                              source_layer=self.source, managed_source=managed_source,
                              observe_plane=coverage.observe_plane if direct else None,
                              observe_packed_plane=(coverage.observe_packed_plane
                                                    if direct and managed_source is not None else None))


def _member(cutoff, layer, sweep_id, grid_id):
    meta = layer.metadata
    filename = meta["filename"]
    name = meta.get("segment_name") or layer.header.get("Segment0_Name") or filename
    color = meta.get("segment_color_rgb")
    if color is None:
        color = [float(c) for c in layer.header.get("Segment0_Color", "0.5 0.5 0.5").split()]
    model = str(meta.get("model_name", ""))
    key = str(meta.get("layer_key", ""))
    role = _role(meta)
    logical_id = _identifier(model, key or meta.get("suffix") or filename, meta.get("suffix", ""), role)
    sid = "xta_" + _identifier(sweep_id, grid_id, cutoff, logical_id)
    info = {k: meta.get(k, "") for k in
            ("view_name", "physical_view_name", "view_family", "source", "mask_kind", "stage",
             "layer_role", "recomposition_op", "tile_config_id", "tta_aug_id")}
    info.update(segment_id=sid, logical_id=logical_id, cutoff_cent=cutoff, model_name=model,
                layer_key=key, role=role, segment_name=name, display_name=f"{name} [conf {cutoff/100:.2f}]",
                color_rgb=color, source_filename=filename)
    return _Member(cutoff, layer, info, _extent(layer))


def _packs(members):
    """Group one cutoff's layers at a time, without combining distant tiny ROIs.

    A group never mixes cutoffs, so a review can load a subset of cutoffs as
    whole files. Within a cutoff, like layers of one model/view stay adjacent.
    """
    ordered = sorted(members, key=lambda m: (m.cutoff, m.info["model_name"], m.info["view_name"],
                     m.info["layer_key"], m.info["logical_id"]))
    group, extent, active_volume = [], _EMPTY, 0
    for member in ordered:
        combined = _union(extent, member.extent)
        covered = active_volume + _volume(member.extent)
        expanded_size = len(group) + 1
        padded = _volume(combined) * expanded_size
        if group and (member.cutoff != group[0].cutoff or len(group) >= _MAX_CHANNELS
                      or padded > _MAX_GROUP_BYTES or (padded > 8*1024**2 and padded > max(1, covered)*4)):
            yield group
            group, extent, active_volume = [], _EMPTY, 0
        group.append(member)
        extent = _union(extent, member.extent)
        active_volume += _volume(member.extent)
    if group:
        yield group


def _rebase_source_reference(metadata, field, old_directory, new_directory):
    if not metadata.get(field):
        return
    value = Path(metadata[field])
    original = value if value.is_absolute() else old_directory / value
    archived = split_reference(original)
    physical = archived[0] if archived is not None else original
    relative = _relative(physical, new_directory)
    metadata[field] = relative if archived is None else relative + "#/" + archived[1]
    metadata[field + "_base"] = "manifest_directory"


def _embed_source_metadata(member, shape, old_directory, review):
    """Keep provenance fields the review's own segment row does not already carry."""
    row = dict(member.source.metadata)
    for field in ("stored_layout", "stored_shape_tyx", "stored_offset_tyx"):
        row.pop(field, None)
    _rebase_source_reference(row, "proposal_evidence_path", old_directory, review)
    if isinstance(row.get("extrapolation"), dict):
        row["extrapolation"] = dict(row["extrapolation"])
        _rebase_source_reference(row["extrapolation"], "evidence_path", old_directory, review)
    defaults = embedded_layer_metadata({**member.info, "empty_segment": member.extent == _EMPTY}, list(shape))
    extra = {key: value for key, value in row.items() if key not in defaults or defaults[key] != value}
    if extra:
        member.info["source_metadata"] = extra


def _grid_sources(grid_id, branches, review, scratch, sweep_id, memory_mib, source_mode, resources,
                  *, embedded=False, expected_shape=None):
    """Read each cutoff's manifest and NRRD headers; payloads stay unopened."""
    origins, members = [], []
    geometry = None
    for cutoff, branch, run_digest, paths, run_id, confidence_manifest in branches:
        path = paths[grid_id]
        data, manifest_digest = _read_identity(path)
        collection = resources.enter_context(read_layer_manifest(path, workspace=scratch,
            memory_mib=memory_mib, max_open=_MAX_CHANNELS, include_all_layers=True,
            manifest_bytes=data, prefer_fast_gzip=True))
        if expected_shape is not None and tuple(collection.shape_tyx) != expected_shape:
            raise ValueError(f"NRRD dimensions differ from the requested output grid: {path}")
        layer_run_id = collection.manifest.get("run_id")
        if ("run_id" in collection.manifest and not layer_run_id) or layer_run_id != run_id:
            raise ValueError(f"Scalar run and NRRD manifest run_id differ: {path}")
        if geometry is None:
            geometry = collection.geometry
        elif not _same_geometry(geometry, collection.geometry):
            raise ValueError(f"Physical geometry changed at cutoff {cutoff} on {grid_id}")
        origin = {"cutoff_cent":cutoff, "source_mode":source_mode, "run_id":run_id,
                        "branch_dir":_relative(branch, review),
                        "run_manifest":_relative(branch / "manifest.json", review),
                        "run_manifest_sha256":run_digest,
                        "observed_confidence_manifest":(_relative(confidence_manifest, review)
                            if confidence_manifest is not None else None)}
        cutoff_members = [_member(cutoff, layer, sweep_id, grid_id) for layer in collection]
        if embedded:
            for member in cutoff_members:
                _embed_source_metadata(member, collection.shape_tyx, path.parent, review)
            origin.update(source_storage="grouped", source_catalog="embedded", source_manifest="manifest.json")
            extra = {key: value for key, value in collection.manifest.items()
                     if key not in _EMBEDDED_CATALOGUE_DERIVED_FIELDS}
            extra["source_manifest_name"] = path.name
            origin["source_catalog_metadata"] = extra
        else:
            origin.update(source_manifest=_relative(path, review), source_manifest_sha256=manifest_digest)
        origins.append(origin)
        members.extend(cutoff_members)
    ids = [m.info["segment_id"] for m in members]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate source layer identity on {grid_id}")
    return geometry, origins, members


def _grid_record(grid_id, geometry, payload, origins, groups, overlays):
    return {"grid_id":grid_id, "payload":payload, "shape_tyx":list(geometry.shape_tyx),
            "space":geometry.space, "directions_xyz":geometry.directions_xyz,
            "origin_xyz":geometry.origin_xyz, "branches":origins, "groups":groups, "coverage":overlays}


def _reference_grid(grid_id, branches, review, scratch, sweep_id, memory_mib, source_mode,
                    *, expected_shape=None):
    """Publish identities only; the edit export binds these rows to the preview grid."""
    with ExitStack() as resources:
        geometry, origins, members = _grid_sources(grid_id, branches, review, scratch, sweep_id,
                                                   memory_mib, source_mode, resources,
                                                   expected_shape=expected_shape)
    rows = [dict(m.info) for m in sorted(members, key=lambda m: (m.cutoff, m.info["model_name"],
            m.info["view_name"], m.info["layer_key"], m.info["logical_id"]))]
    record = _grid_record(grid_id, geometry, REFERENCE_ONLY, origins, [], [])
    record["segments"] = rows
    record["reference_reason"] = ("A low-quality review grid exists. Native masks remain in their scalar "
                                  "branch NRRDs; these rows bind exported preview edits to them.")
    return record


def _review_working_bytes():
    from .runtime import workspace_anon_cap_bytes
    from .sam_resources import physical_sam_headroom

    # This also accounts for SLURM and cgroup memory limits. Every cutoff
    # shares the same allowance while groups and gzip jobs use their buffers.
    headroom = physical_sam_headroom()
    allowance = headroom - headroom // 4
    cap = workspace_anon_cap_bytes()
    return min(allowance, cap) if cap > 0 else allowance


def _native_coverage_plans(geometry, by_cut, memory_mib, workers, allowance=None):
    if allowance is None:
        allowance = _review_working_bytes()
    remaining = max(0, allowance - _budget(memory_mib) * workers)
    plans = {
        cutoff: plan_direct_coverage(geometry.shape_tyx, (
            member.extent for member in members if member.info["role"] == "direct"))
        for cutoff, members in by_cut.items()
    }
    admitted = {}
    for cutoff in sorted(plans, key=lambda cut: -plans[cut].size_bytes):
        plan = plans[cutoff]
        if 0 < plan.size_bytes <= remaining:
            admitted[cutoff] = plan
            remaining -= plan.size_bytes
    reserved = sum(plan.size_bytes for plan in admitted.values())
    print(f"Native review coverage: in-memory count bands for {len(admitted)} cutoff(s), "
          f"{reserved / 1024**3:.2f} GiB reserved.", flush=True)
    return admitted


def _publish_grid(grid_id, branches, stage, review, scratch, sweep_id, memory_mib, source_mode,
                  workers=1, *, member_pool, consolidated=False, expected_shape=None):
    destination = stage / grid_id
    destination.mkdir(parents=True)
    with ExitStack() as resources:
        geometry, origins, members = _grid_sources(grid_id, branches, review, scratch, sweep_id,
                                                   memory_mib, source_mode, resources, embedded=consolidated,
                                                   expected_shape=expected_shape)
        by_cut = defaultdict(list)
        for member in members:
            by_cut[member.cutoff].append(member)
        direct_by_cut = {cutoff: [m.info["segment_id"] for m in by_cut[cutoff] if m.info["role"] == "direct"]
                         for cutoff, *_ in branches}
        # Assign stable output names before scheduling by estimated amount of input.
        packs = list(enumerate(_packs(members), start=1))
        cutoffs = [cutoff for cutoff, *_ in branches]
        allowance = _review_working_bytes()
        capacity = max(1, allowance // _budget(memory_mib))
        workers = min(workers, capacity, max(len(packs), len(cutoffs)))
        if not consolidated:
            # Offline packaging retains its existing concurrency and memory ceiling.
            workers = min(workers, len(cutoffs))
        coverage_plans = (_native_coverage_plans(geometry, by_cut, memory_mib, workers, allowance)
                          if consolidated and grid_id == "native" else {})
        counters = {}
        for cutoff in cutoffs:
            counter = DirectCoverage(scratch, geometry, len(direct_by_cut[cutoff]),
                                     dense_plan=coverage_plans.get(cutoff))
            resources.callback(counter.close)
            counters[cutoff] = counter
        table = destination / "direct_layer_count.ctbl"
        write_coverage_colors(table, max(map(len, direct_by_cut.values()), default=0), durable=consolidated)
        catalogues = {cutoff: paths[grid_id] for cutoff, _, _, paths, _, _ in branches}

        def publish_group(index, pack):
            cutoff = pack[0].cutoff
            path = destination / f"group_{index:04d}.seg.nrrd"
            # Each layer appears in precisely one pack. Give it a private decoder
            # owner so concurrent readers never race on a shared open-file count.
            owner = pack[0].source._owner
            with LayerCollection(owner.manifest, [member.source for member in pack], geometry, scratch,
                                 owner._budget_bytes, max_open=1, manifest_path=catalogues[cutoff],
                                 fast_gzip_reader=owner._fast_gzip_reader, grouped_catalog=owner.grouped_catalog):
                descriptors = [m.descriptor(sweep_id, grid_id, counters[cutoff], consolidated=consolidated)
                               for m in pack]
                stats = write_grouped_seg_nrrd(path, shape_tyx=geometry.shape_tyx, segments=descriptors,
                                               geometry=geometry, memory_mib=memory_mib, temp_dir=scratch,
                                               member_pool=member_pool, index_segments=consolidated)
            records, votes = [], 0
            for member, written in zip(pack, stats["segments"], strict=True):
                row = {**member.info, "empty_segment":written["empty_segment"],
                       "extent_xyz":written["extent_xyz"], "layer":written["layer"],
                       "foreground_voxels":written["foreground_voxels"]}
                if consolidated:
                    row.update({field: written[field] for field in ("label_value", "gzip_offset", "gzip_bytes")})
                records.append(row)
                if member.info["role"] == "direct":
                    votes += written["foreground_voxels"]
            group = {"path":_relative(path, stage), "cutoff_cent":cutoff, "segments":records,
                     "bytes":stats["bytes"], "stored_shape_tyx":stats["stored_shape_tyx"],
                     "offset_xyz":stats["offset_xyz"]}
            if consolidated:
                group["sha256"] = stats["sha256"]
            return group, votes, stats

        def publish_coverage(cutoff, votes):
            path = destination / f"conf_{cutoff:03d}_coverage.label.nrrd"
            info = counters[cutoff].write(path, sweep_id=sweep_id, grid_id=grid_id, cutoff_cent=cutoff,
                                          memory_mib=memory_mib, durable=consolidated, member_pool=member_pool)
            if info["voxel_votes"] != votes:
                raise RuntimeError(f"Direct coverage count conservation failed for {grid_id}, cutoff {cutoff}")
            return {"cutoff_cent":cutoff, "path":_relative(path, stage), "color_table":_relative(table, stage),
                    "role":"direct_layer_count", "source_segment_ids":direct_by_cut[cutoff], **info}

        todo = deque(sorted(packs, key=lambda job: -sum(_volume(m.extent) for m in job[1])))
        remaining = Counter(pack[0].cutoff for _, pack in packs)
        coverage_ready = deque(c for c in cutoffs if not remaining[c])
        groups = [None] * len(packs)
        coverage_by_cut = {}
        votes_by_cut, managed_by_cut, repacked_by_cut, totals = Counter(), Counter(), Counter(), Counter()
        # Bound submitted work as well as active buffers. A cutoff's last group
        # releases its coverage writer, which can overlap work at other cutoffs.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="xta-review") as pool:
            active = {}
            try:
                while todo or coverage_ready or active:
                    while len(active) < workers and (todo or coverage_ready):
                        if coverage_ready:
                            cutoff = coverage_ready.popleft()
                            future = pool.submit(publish_coverage, cutoff, votes_by_cut[cutoff])
                            active[future] = (cutoff, None)
                        else:
                            index, pack = todo.popleft()
                            active[pool.submit(publish_group, index, pack)] = (pack[0].cutoff, index)
                    done, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in done:
                        cutoff, index = active.pop(future)
                        if index is None:
                            coverage_by_cut[cutoff] = future.result()
                            counters[cutoff].close()
                            if managed_by_cut[cutoff]:
                                print(f"Confidence review cutoff {cutoff / 100:.2f} reused "
                                      f"{managed_by_cut[cutoff]} scalar gzip spans without inflation.", flush=True)
                            if repacked_by_cut[cutoff]:
                                print(f"Confidence review cutoff {cutoff / 100:.2f} repacked "
                                      f"{repacked_by_cut[cutoff]} channels from retained mask crops.", flush=True)
                        else:
                            group, votes, stats = future.result()
                            groups[index-1] = group
                            votes_by_cut[cutoff] += votes
                            managed_by_cut[cutoff] += stats.get("managed_gzip_spans", 0)
                            repacked_by_cut[cutoff] += stats.get("managed_repacked_channels", 0)
                            totals.update({k: stats["gzip_spans"][k] for k in (
                                "reused_spans", "reused_bytes", "reused_compressed_bytes", "data_bytes", "zero_bytes")})
                            remaining[cutoff] -= 1
                            if not remaining[cutoff]:
                                coverage_ready.append(cutoff)
            except BaseException:
                for future in active:
                    future.cancel()
                raise
        overlays = [coverage_by_cut[c] for c in cutoffs]
    grid = _grid_record(grid_id, geometry, GROUPED, origins, groups, overlays)
    grid["group_compression"] = dict(totals, data_codec=member_pool.backend,
                                     worker_limit=member_pool.max_workers)
    if consolidated:
        for origin in origins:
            origin["source_manifest_sha256"] = hashlib.sha256(embedded_catalogue_bytes(grid, origin)).hexdigest()
    return grid


def _copy_index_to_grid_folders(stage, products):
    """Copy the staged review index, byte for byte, into each grouped grid folder.

    The grid folder then opens in Slicer on its own. The importer recognizes
    the copy by its grid's group paths and uses the review's own manifest when
    the copy still sits inside its review.
    """
    content = (stage / "manifest.json").read_bytes()
    for product in products:
        if product["payload"] != GROUPED:
            continue
        destination = stage.joinpath(*product["grid_id"].split("/")) / "manifest.json"
        with open(destination, "xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())


def _independent_identity(run, cutoff, branch):
    from .config import _confidence_hundredths

    if run.get("launcher", {}).get("mode") != "tta":
        raise ValueError(f"Existing scalar run must be TTA: {branch}")
    config = run.get("resolved_configuration", {})
    recorded = config.get("conf")
    if recorded is None or _confidence_hundredths(str(recorded), "recorded cutoff") != cutoff:
        raise ValueError(f"Recorded scalar cutoff differs from the supplied cutoff: {branch}")
    inputs = run.get("inputs", {})
    source = inputs.get("source") or {}
    digest = source.get("sha256")
    if digest:
        source_id = ("sha256", str(digest).lower())
    else:
        fields = ("path", "size_bytes", "modified_time_ns", "change_or_creation_time_ns", "device", "file_id")
        if any(source.get(k) is None for k in fields):
            raise ValueError(f"Scalar run lacks a recorded source content digest or complete file identity: {branch}")
        source_id = tuple(source[k] for k in fields)
    def valid_digest(value):
        return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in value)
    if digest and not valid_digest(digest):
        raise ValueError(f"Invalid recorded source SHA256: {branch}")
    model_ids = []
    for backend, model in sorted((inputs.get("models") or {}).items()):
        if model is None:
            continue
        artifacts = model.get("artifacts") or []
        if not artifacts or any(not valid_digest(a.get("sha256")) for a in artifacts):
            raise ValueError(f"Scalar run lacks recorded model artifact SHA256s: {branch}")
        model_ids.append((backend, tuple(a["sha256"].lower() for a in artifacts)))
    if not model_ids:
        raise ValueError(f"No model artifact identities in scalar run: {branch}")
    shape = inputs.get("source_shape_t_y_x")
    if not isinstance(shape, list) or len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError(f"Scalar run lacks the source volume dimensions: {branch}")
    return source_id, tuple(shape), tuple(model_ids)


def publish_sweep_review(output_dir, branches, *, sweep_id, memory_mib=128,
                         source_mode="confidence_sweep", review_name="review", temp_dir=None,
                         workers=None, nrrd_stage_root=None, sweep_status="complete",
                         expected_grids=None):
    """Atomically publish a new review directory for one multi-cutoff scalar-input family.

    Each (hundredth, branch output directory) must designate a completed scalar
    run below output_dir. With no requested scalar NRRDs there is nothing to package.
    Paths in review/manifest.json are relative to that manifest. For independent
    scalar packaging, each grouped grid folder still includes a copy of the index.
    Seek-heavy coverage spools and intermediate compression use temp_dir or the
    system temporary filesystem. Complete review assets stage beside their destination.

    Managed runs provide their private NRRD stage and publish every grid as
    canonical grouped NRRDs. A managed partial run can publish validated masks
    with its incomplete or failed family status recorded in the index.
    When supplied, expected_grids defines the exact grid IDs and TYX shapes.
    Offline publication keeps the native grid reference-only when a preview
    exists, because its original scalar NRRDs remain available.
    Group files and completed cutoffs' coverage maps share up to ``workers``
    threads, limited by physical memory for each writer's ``memory_mib`` slab
    and gzip queue budget. Managed review defaults to half the allocated CPUs
    (at most 32). All writers share the review's CPU gzip compression pool.
    """
    _budget(memory_mib)
    if workers is None:
        from .workspace import _cpu_count, _slurm_allocated_cpu_count
        available = _cpu_count()
        allocated = min(available, _slurm_allocated_cpu_count() or available)
        workers = (max(1, min(32, allocated // 2)) if nrrd_stage_root is not None
                   else max(1, min(_MAX_WORKERS, allocated)))
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    output_dir = Path(output_dir).resolve()
    if source_mode not in ("confidence_sweep", "independent_scalar"):
        raise ValueError("Unknown sweep publication source mode")
    consolidated = nrrd_stage_root is not None
    if (sweep_status not in ("complete", "incomplete", "failed", "cancelled")
            or (consolidated and source_mode != "confidence_sweep")
            or (not consolidated and sweep_status != "complete")):
        raise ValueError("Invalid staging scope or status for sweep publication")
    source_root = Path(nrrd_stage_root).resolve() if consolidated else None
    if (not isinstance(review_name, str) or not review_name.strip() or review_name in (".", "..")
            or "/" in review_name or "\\" in review_name or ":" in review_name):
        raise ValueError("Review name must be a single directory name")
    review = output_dir / review_name
    if not isinstance(sweep_id, str) or not sweep_id or not sweep_id.isascii() or not all(
        c.isalnum() or c in "-_" for c in sweep_id
    ):
        raise ValueError("Invalid sweep ID")
    if os.path.lexists(review):
        raise FileExistsError(f"Review output already exists: {review}")
    resolved = []
    seen = set()
    common_identity = first_config = None
    different_options = set()
    for cutoff, value in branches:
        if isinstance(cutoff, bool) or not isinstance(cutoff, int) or not 0 <= cutoff <= 100 or cutoff in seen:
            raise ValueError("Sweep cutoffs must be distinct integer hundredths in [0,100]")
        seen.add(cutoff)
        branch = Path(value).resolve()
        if (not branch.is_relative_to(output_dir) or branch == output_dir
                or review.is_relative_to(branch) or branch.is_relative_to(review)):
            raise ValueError(f"Scalar branch lies outside the sweep output: {branch}")
        run_path = branch / "manifest.json"
        if not run_path.resolve().is_relative_to(branch):
            raise ValueError(f"Scalar run manifest escapes its output directory: {run_path}")
        run_data, digest = _read_identity(run_path)
        run = json.loads(run_data)
        identity = run.get("confidence_sweep") or {}
        if run.get("status") != "complete" and not (
            consolidated and sweep_status != "complete" and run.get("status") == "incomplete"
        ):
            raise ValueError(f"Scalar branch is incomplete: {branch}")
        if source_mode == "confidence_sweep":
            if identity.get("sweep_id") != sweep_id or identity.get("cutoff_hundredths") != cutoff:
                raise ValueError(f"Scalar branch has the wrong sweep/cutoff identity: {branch}")
        else:
            current_identity = _independent_identity(run, cutoff, branch)
            configuration = run["resolved_configuration"]
            if common_identity is None:
                common_identity, first_config = current_identity, configuration
            elif current_identity != common_identity:
                raise ValueError(f"Independent scalar inputs, source shape or model identities differ: {branch}")
            different_options.update(k for k in first_config.keys() | configuration.keys()
                                     if k != "conf" and first_config.get(k) != configuration.get(k))
        run_id = run.get("run_id")
        if "run_id" in run and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError(f"Invalid scalar run_id: {branch}")
        backing = source_root / f"conf_{cutoff:03d}" if source_root is not None else branch
        if source_root is not None and not backing.resolve().is_relative_to(source_root):
            raise ValueError(f"Staged NRRD paths escape the sweep workspace: {backing}")
        paths = _manifest_paths(backing)
        if consolidated and bool(paths) != (identity.get("nrrd_storage") == "grouped"):
            raise ValueError(f"Staged NRRD catalogs differ from the cutoff receipt: {branch}")
        confidence_manifest = published_confidence_manifest(branch, run=run) if paths else None
        resolved.append((cutoff, branch, digest, paths, run_id, confidence_manifest))
    if not resolved:
        raise ValueError("Sweep publication requires at least one cutoff")
    resolved.sort(key=lambda b: b[0])
    grids = set(resolved[0][3])
    if any(set(row[3]) != grids for row in resolved):
        raise ValueError("Scalar branches exported different review grids")
    if expected_grids is not None and grids != expected_grids.keys():
        raise ValueError("Scalar branch NRRDs differ from the requested review grids")
    if not grids:
        if source_mode == "independent_scalar":
            raise ValueError("Independent runs contain no decomposed NRRD manifests to package")
        return None
    if temp_dir is not None:
        temp_dir = Path(temp_dir).expanduser().resolve()
        if temp_dir.is_relative_to(review):
            raise ValueError("The temporary directory must be outside the review being published")
        temp_dir.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(prefix="xta-review-work-", dir=temp_dir) as workspace,
          _staged_sweep_directory(review, prefix=".review.atomic-result-") as stage,
          review_gzip_pool() as member_pool):
        scratch = Path(workspace)
        reference_native = not consolidated and any(g != "native" for g in grids)
        products = []
        for grid_id in sorted(grids, key=lambda g: (g != "native", g)):
            expected_shape = None if expected_grids is None else expected_grids[grid_id]
            grid_started = time.monotonic()
            if consolidated:
                print(f"Confidence review grid {grid_id} started.", flush=True)
            if grid_id == "native" and reference_native:
                products.append(_reference_grid(grid_id, resolved, review, scratch, sweep_id,
                                                memory_mib, source_mode, expected_shape=expected_shape))
            else:
                products.append(_publish_grid(grid_id, resolved, stage, review, scratch, sweep_id,
                                              memory_mib, source_mode, workers, member_pool=member_pool,
                                              consolidated=consolidated, expected_shape=expected_shape))
            if consolidated:
                groups = products[-1]["groups"]
                print(f"Confidence review grid {grid_id} staged {len(groups)} groups "
                      f"({sum(group['bytes'] for group in groups)} compressed group bytes) "
                      f"in {time.monotonic() - grid_started:.1f}s.", flush=True)
        write_json_atomic(stage / "manifest.json", {
            "schema":SCHEMA, "status":"complete", "sweep_id":sweep_id, "source_mode":source_mode,
            **({"source_storage": "grouped", "source_catalog": "embedded",
                "sweep_status": sweep_status} if consolidated else {}),
            "independent_scalar_configuration_differences":sorted(different_options),
            "cutoffs_cent":sorted(seen), "default_cutoff_cent":min(seen), "grids":products,
            "coverage_semantics":"Count of contributing published direct YOLO prediction layers at the selected cutoff; zero denotes no direct layer. Correlated views can contribute.",
            "generated_only_display":"Accent generated/final foreground where the selected cutoff's current direct layer count is zero. Generated and Global layers contribute no votes.",
            "logical_identity":"A logical ID identifies a model/layer export slot across grids and cutoffs. Independently generated geometry in that slot may differ.",
            "grid_payloads":"A grouped grid has stock .seg.nrrd groups, each holding one cutoff, and per-cutoff direct coverage labelmaps. A reference_only grid lists its segment identities and branch origins but no review payload; open its scalar branch NRRDs directly.",
            "source_retention": (
                "Review groups are the canonical NRRD payloads. Layer provenance is embedded in the index."
                if consolidated else
                "Scalar branch NRRDs remain in their original directories. Review groups carry the same binary masks, original colors and per-cutoff identities."
            ),
        })
        if not consolidated:
            _copy_index_to_grid_folders(stage, products)
        if consolidated:
            for directory, _, _ in os.walk(stage, topdown=False):
                _fsync_parent_directory(Path(directory))
    return review / "manifest.json"


def publish_sweep_archives(destination, archive_branches, *, sweep_id, expected_grids, native_shape):
    """Commit one complete family archive per selected grid, independently of NRRDs."""
    from .review_archive import merge_review_archives

    destination = Path(destination)
    records = []
    cutoffs = sorted(archive_branches)
    with _staged_sweep_directory(destination, prefix=".review-archives.atomic-result-") as stage:
        for grid_id, shape in expected_grids.items():
            relative = Path(f"{grid_id}.xtareview")
            merge_review_archives(
                stage / relative,
                {cutoff: archive_branches[cutoff][grid_id] for cutoff in cutoffs},
                review_id=sweep_id,
                expected_grid_id=grid_id,
                expected_shape_tyx=shape,
                expected_native_shape_tyx=native_shape,
            )
            records.append({
                "grid": grid_id,
                "path": (Path(destination.name) / relative).as_posix(),
                "shape_t_y_x": list(shape),
                "cutoffs_hundredths": cutoffs,
            })
        for directory, _, _ in os.walk(stage, topdown=False):
            _fsync_parent_directory(Path(directory))
    return records


class SweepArchiveWriter:
    """One private family writer consumes settled CVOLs while later children run."""

    def __init__(self, destination, *, sweep_id, cutoffs, expected_grids, native_shape):
        self.destination = Path(destination)
        self.sweep_id = sweep_id
        self.cutoffs = tuple(sorted(cutoffs))
        self.expected_grids = expected_grids
        self.native_shape = tuple(native_shape)
        self.metadata = {}
        self.rows = defaultdict(list)
        self.seals = defaultdict(dict)
        self.pending = deque()
        self.directory = _staged_sweep_directory(self.destination, prefix=".review-archives.atomic-result-")
        self.stage = self.directory.__enter__()
        try:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-family")
        except BaseException as error:
            self.directory.__exit__(type(error), error, error.__traceback__)
            raise
        self.closed = False

    def submit(self, cutoff, contributions):
        # Only small path/digest descriptors queue. A single writer owns all
        # packed preparation memory and all SQLite writes across all grids.
        while self.pending and (self.pending[0].done() or len(self.pending) >= 2):
            self.pending.popleft().result()
        self.pending.append(self.executor.submit(self._ingest, cutoff, contributions))

    def _ingest(self, cutoff, contributions):
        from .review_archive import _emit_layers, _initialize_archive, _metadata, _source_without_scalar_cutoff
        from .review_layer_sources import read_review_contribution

        if cutoff not in self.cutoffs or set(contributions) != set(self.expected_grids):
            raise ValueError("Review contribution grid or cutoff inventory differs from the request")
        for grid, (path, seal, source_dir) in contributions.items():
            branch, layers = read_review_contribution(path, seal, source_dir)
            with closing(layers):
                if (branch["grid_id"] != grid or tuple(branch["shape"]) != tuple(self.expected_grids[grid])
                        or tuple(branch["native_shape_tyx"]) != self.native_shape):
                    raise ValueError("Review archive geometry differs from the requested output grid")
                source = branch["source_record"]
                if (branch["cutoffs"] != [cutoff] or source.get("confidence_threshold_exact") != cutoff / 100
                        or "preview_edit" in source or cutoff in self.seals[grid]):
                    raise ValueError("Review contribution does not bind a unique original scalar cutoff")
                family = _metadata(self.sweep_id, grid, branch["shape"], self.native_shape, branch["geometry"],
                                   self.cutoffs, None, branch["chunk_shape"], _source_without_scalar_cutoff(source),
                                   branch["axial_crop"])
                if family != self.metadata.setdefault(grid, family) or family["grid_role"] != branch["grid_role"]:
                    raise ValueError("Review branches disagree on source or grid geometry")
                archive = self.stage / f"{grid}.xtareview"
                archive.parent.mkdir(parents=True, exist_ok=True)
                with closing(sqlite3.connect(archive)) as db:
                    if not self.seals[grid]:
                        _initialize_archive(db)
                    else:
                        db.execute("PRAGMA journal_mode=OFF")
                        db.execute("PRAGMA synchronous=OFF")
                    self.rows[grid].extend(_emit_layers(db, branch, layers))
                    db.commit()
                self.seals[grid][cutoff] = seal

    def finish(self):
        from .review_archive import _seal_archive

        try:
            for future in self.pending:
                future.result()
            records = []
            for grid, shape in self.expected_grids.items():
                if set(self.seals[grid]) != set(self.cutoffs):
                    raise ValueError("Review contributions are incomplete")
                relative = Path(f"{grid}.xtareview")
                path = self.stage / relative
                metadata = self.metadata[grid]
                metadata["source_contribution_ids"] = self.seals[grid]
                with closing(sqlite3.connect(path)) as db:
                    db.execute("PRAGMA journal_mode=OFF")
                    db.execute("PRAGMA synchronous=OFF")
                    _seal_archive(db, metadata, self.rows[grid])
                with path.open("rb+") as stream:
                    os.fsync(stream.fileno())
                records.append(dict(grid=grid, path=(Path(self.destination.name) / relative).as_posix(),
                                    shape_t_y_x=list(shape), cutoffs_hundredths=list(self.cutoffs)))
            for directory, _, _ in os.walk(self.stage, topdown=False):
                _fsync_parent_directory(Path(directory))
        except BaseException:
            self.abort()
            raise
        self.executor.shutdown(wait=True)
        self.closed = True
        self.directory.__exit__(None, None, None)
        return records

    def abort(self):
        if not self.closed:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.closed = True
            error = RuntimeError("Discarding incomplete private review archives")
            self.directory.__exit__(type(error), error, None)
