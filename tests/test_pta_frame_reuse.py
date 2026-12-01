"""Task-local reuse must preserve canonical grid sampling and private rasters."""

from collections import Counter
from dataclasses import replace
import weakref

import numpy as np
import pytest

from XTA import geometry, pta, pta_rendering
from XTA.pta_config import parse_pta_args


@pytest.fixture
def inputs():
    volume = np.random.default_rng(735).integers(0, 256, (11, 13, 15), dtype=np.uint8)
    return volume, ((volume % 9) < 5).astype(np.uint8) * 37


@pytest.fixture
def native_calls(monkeypatch):
    counts = Counter()
    live = []
    for name in ("get_view_frame_by_index", "get_categorical_view_frame_by_index"):
        original = getattr(geometry, name)

        def record(source, view, index, view_frames=None, *, original=original):
            pixels = original(source, view, index, view_frames=view_frames)
            if view_frames is None:
                counts[(id(source), index)] += 1
                live.append(weakref.ref(pixels))
            return pixels

        monkeypatch.setattr(geometry, name, record)
    return counts, live


def _plan(tmp_path, family, channel, angle, reverse):
    options, kind = {
        "azimuthal": (["--enable_azimuthal", "transverse:90"], "azimuthal"),
        "radial": (["--enable_radial", "transverse", "--radial_min_radius", "2"], "radial"),
        "spherical": (["--enable_spherical", "transverse", "--spherical_min_radius", "2"], "spherical"),
        "tilted": (["--enable_tilted", "transverse:15:horizontal"], "tilted_transverse"),
    }[family]
    config = parse_pta_args([
        "--input", "dataset", "--imgsz", "8", "--channel_format", channel, *options,
    ])
    views, _ = pta.compile_v18_pta_views(
        t_dim=11, h=13, w=15, config=config, azimuthal_native_raster=8,
    )
    view = next(view for view in views if view.family == kind)
    affine = pta.build_affine(
        view.src_w, view.src_h, angle, view.pad_mode, 8, shared_view=view.shared_view,
    )
    variant = pta.expand_channel_variants([config.channel_format])[-1 if reverse else 0]
    return pta.build_render_plan(
        view=view, aff=affine, tag=view.name, out_dir=tmp_path, stem="sample",
        tile_configs=(pta.TileConfig(4, 4, "s4_st4"),), save_overlay=False, imgsz=8,
        label_enabled=True, publish_images=False, publish_labels=False, channel_variant=variant,
    )


@pytest.mark.parametrize(("family", "channel", "angle", "reverse", "need_full", "need_image"), [
    ("azimuthal", "gray", 0, False, True, True),
    ("azimuthal", "C3S1", 29, False, True, True),
    ("azimuthal", "C3S1", 29, True, False, True),
    ("radial", "rgb", 0, False, True, True),
    ("spherical", "C3S1", 90, True, True, True),
    ("spherical", "gray", 29, False, False, False),
])
def test_native_frame_reuse_matches_independent_canonical_grid_sampling(
    tmp_path, inputs, native_calls, family, channel, angle, reverse, need_full, need_image,
):
    volume, mask = inputs
    plan = _plan(tmp_path, family, channel, angle, reverse)
    view = plan.view.shared_view
    if channel == "C3S1":
        addresses = tuple(geometry.channel_view_slice_source(view, offset)
                          for offset in plan.channel_variant.offsets)
        if family == "azimuthal":
            assert {(1, True), (1, False)} <= set(addresses)
    else:
        addresses = ((0, False),)

    source = pta_rendering.render_plan_frame_source(
        volume=volume, mask=mask, plan=plan, idx=0, need_full=need_full, need_image=need_image,
    )
    counts, live = native_calls
    expected = Counter({(id(mask), 0): 1})
    if need_image:
        expected.update((id(volume), index) for index in {index for index, _ in addresses})
    assert counts == expected
    assert all(ref() is None for ref in live)
    assert source.img_canvas is source.mask_canvas is None
    if not need_full:
        assert source.img_full is source.mask_full is None
    assert tuple(source.tile_arrays) == tuple(tile.tile_tag for tile in plan.tile_layout)

    grids = ((None,) if need_full else ()) + plan.tile_layout
    for tile in grids:
        if tile is None:
            actual_image, actual_mask = source.img_full, source.mask_full
            affine, height, width = plan.aff, plan.aff.out_h, plan.aff.out_w
        else:
            actual_image, actual_mask = source.tile_arrays[tile.tile_tag]
            affine = tile.shared_job
            height = width = affine.out_size
        grid = dict(M_src_to_out=affine.M_src_to_out, M_out_to_src=affine.M_out_to_src,
                    output_height=height, output_width=width)
        expected_mask = geometry.render_categorical_frame_on_grid(mask, view, 0, **grid)
        assert actual_mask.dtype == np.uint8 and actual_mask.flags.c_contiguous
        np.testing.assert_array_equal(actual_mask, expected_mask)
        if not need_image:
            assert actual_image is None
            continue
        planes = [
            geometry.render_intensity_frame_on_grid(volume, view, index, mirror_azimuthal_u=mirror, **grid)
            for index, mirror in addresses
        ]
        if channel == "rgb":
            planes = planes * 3
        expected_image = planes[0] if channel == "gray" else np.stack(planes, axis=2)
        assert actual_image.dtype == np.uint8 and actual_image.flags.c_contiguous
        np.testing.assert_array_equal(actual_image, expected_image)


def test_identity_full_and_tile_detach_from_native_and_each_other(tmp_path, inputs, native_calls):
    volume, mask = inputs
    plan = _plan(tmp_path, "spherical", "gray", 0, False)
    assert (plan.view.src_h, plan.view.src_w) == (plan.aff.out_h, plan.aff.out_w)
    assert np.allclose(plan.aff.M_src_to_out, np.eye(2, 3))
    tile = plan.tile_layout[0]
    tile = replace(tile, shared_job=replace(
        tile.shared_job, M_src_to_out=plan.aff.M_src_to_out, M_out_to_src=plan.aff.M_out_to_src,
    ))
    plan = replace(plan, tile_layout=(tile,))
    source = pta_rendering.render_plan_frame_source(volume=volume, mask=mask, plan=plan, idx=0)
    assert native_calls[0] == {(id(volume), 0): 1, (id(mask), 0): 1}
    assert all(ref() is None for ref in native_calls[1])
    for full, tiled in zip((source.img_full, source.mask_full), source.tile_arrays[tile.tile_tag], strict=True):
        assert not np.shares_memory(full, tiled)
        original = tiled.copy()
        full[:] ^= 1
        np.testing.assert_array_equal(tiled, original)


@pytest.mark.parametrize("reason", ["single-tile", "stack", "mirror", "tilted"])
def test_native_reuse_declines_unsupported_or_oversized_work(
    tmp_path, inputs, native_calls, monkeypatch, reason,
):
    volume, mask = inputs
    plan = _plan(tmp_path, "tilted" if reason == "tilted" else "azimuthal", "C3S1", 0, False)
    if reason in {"stack", "single-tile"}:
        tile = plan.tile_layout[0]
        if reason == "stack":
            tile = replace(tile, shared_job=replace(tile.shared_job, out_size=64))
        plan = replace(plan, tile_layout=(tile,))
    elif reason == "mirror":
        tiles = tuple(replace(tile, shared_job=replace(tile.shared_job, out_size=2))
                      for tile in plan.tile_layout)
        plan = replace(plan, aff=replace(plan.aff, out_w=2, out_h=2), tile_layout=tiles)
    options = dict(volume=volume, mask=mask, plan=plan, idx=0, need_full=reason != "single-tile")
    actual = pta_rendering.render_plan_frame_source(**options)
    counts, _ = native_calls
    before = counts.copy()
    counts.clear()
    monkeypatch.setattr(pta_rendering, "_render_reused_native_frame_source", lambda *args, **kw: None)
    expected = pta_rendering.render_plan_frame_source(**options)
    assert counts == before
    np.testing.assert_array_equal(actual.img_full, expected.img_full)
    np.testing.assert_array_equal(actual.mask_full, expected.mask_full)
    for key, arrays in actual.tile_arrays.items():
        for got, want in zip(arrays, expected.tile_arrays[key], strict=True):
            np.testing.assert_array_equal(got, want)
