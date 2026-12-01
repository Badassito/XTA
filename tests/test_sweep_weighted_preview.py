"""Preserve cutoff identity through native pack, weighted XY and repeated Z bins."""
from contextlib import closing

import cv2
import numpy as np

from XTA import assembly, geometry, media, outputs
from XTA.interpolation import RawBBoxMaskStore


def test_ranked_view_preview_keeps_weighted_fringe_and_reused_source_slices(tmp_path):
    shape = (7, 51, 51)
    mirror = (3, 10, 10)
    rank = np.zeros(shape, dtype=np.uint8)
    # Both input z=2 and z=4 belong to two destination bins; their active
    # crops have different positions. A reused plane must follow source identity.
    rank[2, 5, 5] = 62
    rank[4, 33:37, 40:44] = 46
    rank[1, 9:12, 20:29] = 16
    rank[6, 38:49, 2:9] = 23
    cuts = (1, 2, 15, 16, 17, 22, 23, 24, 25, 28, 45, 46, 47, 50, 60, 61, 62, 63, 64)
    lanes = {cent: (rank >= cent).astype(np.uint8) for cent in cuts}
    # A non-monotone branch cannot borrow the previous branch's packed pixels.
    lanes[24][0, 12:17, 30:36] = 1
    view = geometry.ViewInfo("transverse", *shape, "clamp", full_t=7, full_h=51, full_w=51)
    metrics = {}
    refs = assembly.project_sweep_view(
        view=view, model_name="segmentation", cutoffs_hundredths=cuts,
        native_shape=shape, output_shape=shape, read_mask_plane=lambda cent, z: lanes[cent][z],
        work_dir=tmp_path / "products", workers=1, metrics=metrics,
    )
    assert metrics["nested_chain_count"] == 2
    for cent, ref in refs.items():
        if cent > 62:
            assert ref is None
            continue
        mask = lanes[cent]
        with closing(RawBBoxMaskStore.open(ref.path)) as packed_native:
            for z in range(shape[0]):
                np.testing.assert_array_equal(packed_native.decode_slice(z), mask[z])
        resized = np.stack([
            cv2.resize(plane * np.uint8(255), (10, 10), interpolation=cv2.INTER_AREA) > 0
            for plane in mask
        ])
        for z in range(shape[0]):
            np.testing.assert_array_equal(media.resize_binary_plane_to_output_xy(mask[z], 10, 10),
                                          resized[z])
        if cent == 62:
            # A sole corner pixel touches four output footprints. The weakest
            # fractional overlap rounds to zero under the original gray8 rule.
            np.testing.assert_array_equal(resized[2, :2, :2], [[0, 1], [1, 1]])
        expected = np.stack([resized[:3].any(0), resized[2:5].any(0), resized[4:].any(0)])
        target = tmp_path / f"review-{cent}"
        assert outputs._try_stage_identity_review_mirror(ref, shape, mirror, target)
        with closing(RawBBoxMaskStore.open(target)) as result:
            observed = np.stack([result.decode_slice(z) for z in range(mirror[0])])
            np.testing.assert_array_equal(observed, expected)
            assert int(result.meta["stats"]["foreground_voxels"]) == np.count_nonzero(expected)
            assert tuple(result.meta["segment_extent_ijk"]) == outputs.compute_segment_extent_zyx(expected)
