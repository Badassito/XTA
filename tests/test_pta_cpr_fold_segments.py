"""Discrete signed-volume qualification for CPR categorical fold masking."""
import numpy as np

from XTA.pta_cpr import (
    _cpr_segment_jacobians, _mask_folded_segment, build_cpr_geometry, render_cpr_frame,
)


def _hairpin():
    axis = np.arange(30.0, 45.0, 0.5)
    left = np.column_stack((axis, np.full_like(axis, 30.0), np.full_like(axis, 30.0)))
    right = np.column_stack((axis[::-1] - 0.13, np.full_like(axis, 30.7), np.full_like(axis, 30.0)))
    return np.vstack((left, right))


def test_cpr_hairpin_masks_folded_samples_on_both_adjacent_planes():
    # Independent determinant evaluated from the affine 3D plane maps. The
    # node-tangent estimate used to retain [13,0,22] through a local fold.
    shape = (80, 80, 80)
    active = build_cpr_geometry(_hairpin(), shape, raster_size=29, mask_folds=True)
    plain = build_cpr_geometry(_hairpin(), shape, raster_size=29, mask_folds=False)
    vol = np.ones(shape, dtype=np.uint8)
    offsets = np.arange(active.width) - active.center_coordinate
    col, row = np.meshgrid(offsets, offsets)
    p, n, b = (np.asarray(v, dtype=np.float64)
               for v in (active.points_tyx, active.normals_tyx, active.binormals_tyx))
    expected = np.ones((active.num_slices, active.height, active.width), dtype=bool)
    for i in range(active.num_slices - 1):
        delta = ((p[i+1] - p[i]) + col[..., None] * (n[i+1] - n[i])
                 + row[..., None] * (b[i+1] - b[i]))
        delta /= np.linalg.norm(p[i+1] - p[i])
        good = np.ones(col.shape, dtype=bool)
        for w in np.linspace(0, 1, 81):
            u = (1 - w) * n[i] + w * n[i+1]
            v = (1 - w) * b[i] + w * b[i+1]
            good &= delta @ np.cross(u, v) > 0.05
        expected[i] &= good
        expected[i+1] &= good
    assert not expected[13, 0, 22] and not expected[14, 0, 22]
    for i in range(active.num_slices):
        original = render_cpr_frame(vol, plain, i, categorical=True)
        np.testing.assert_array_equal(render_cpr_frame(vol, active, i, categorical=True),
                                      original * expected[i])
        np.testing.assert_array_equal(render_cpr_frame(vol, active, i), render_cpr_frame(vol, plain, i))


def test_cpr_circle_inner_edge_and_straight_coverage():
    vol = np.ones((90, 90, 90), dtype=np.uint8)
    angle = np.linspace(-1, 1, 201)
    radius = 10.
    arc = np.column_stack((np.full_like(angle, 40.), 40. + radius * np.sin(angle),
                           40. + radius * np.cos(angle)))
    shaped = build_cpr_geometry(arc, vol.shape, raster_size=35, mask_folds=True)
    i = shaped.num_slices // 2
    inward = (np.array([40.,40.,40.]) - shaped.points_tyx[i]) / radius
    kn = (inward @ shaped.normals_tyx[i]) / radius
    kb = (inward @ shaped.binormals_tyx[i]) / radius
    u = np.arange(shaped.width) - shaped.center_coordinate
    expected = (1. - kn * u[None, :] - kb * u[:, None]) > .05
    np.testing.assert_array_equal(render_cpr_frame(vol, shaped, i, categorical=True), expected)
    for length in (1, 11):
        straight = np.asarray([[4.,40.,40.],[4.+length,40.,40.]])
        a = build_cpr_geometry(straight, vol.shape, raster_size=30, mask_folds=False)
        b = build_cpr_geometry(straight, vol.shape, raster_size=30)
        assert a.label_segment_jacobians is None
        assert b.label_segment_jacobians.shape == (b.num_slices-1, 3, 3)
        for k in range(a.num_slices):
            np.testing.assert_array_equal(render_cpr_frame(vol, a, k, categorical=True),
                                          render_cpr_frame(vol, b, k, categorical=True))


def test_cpr_collapsed_interval_preserves_branch_and_intensity():
    points = np.array([[4, 5, 6], [4.5, 5, 6], [5, 5, 6], [5.55, 5, 6],
                       [5, 5, 6], [4.5, 5, 6], [4, 5, 6]])
    volume = np.ones((20, 20, 20), np.uint8)
    baseline = build_cpr_geometry(points, volume.shape, raster_size=5, mask_folds=False)
    active = build_cpr_geometry(points, volume.shape, raster_size=5)
    np.testing.assert_array_equal(active.points_tyx, baseline.points_tyx)
    collapsed = np.flatnonzero(np.linalg.norm(np.diff(active.points_tyx, axis=0), axis=1) == 0)
    assert collapsed.size
    for segment in collapsed:
        assert not np.any(active.label_segment_jacobians[segment])
        for frame in (int(segment), int(segment + 1)):
            assert not np.any(render_cpr_frame(volume, active, frame, categorical=True))
            np.testing.assert_array_equal(render_cpr_frame(volume, active, frame),
                                          render_cpr_frame(volume, baseline, frame))


def test_cpr_interval_detects_orientation_loss_strictly_between_positive_ends():
    # Synthetic pair with a 180-degree twist about the same tangent. Both end
    # determinants are +1 and the center determinant is zero.
    p = np.array([[0.,0.,0.],[3.,0.,0.]])
    n = np.array([[0.,1.,0.],[0.,-1.,0.]])
    b = np.array([[0.,0.,1.],[0.,0.,-1.]])
    controls = _cpr_segment_jacobians(p,n,b)[0]
    np.testing.assert_array_equal(controls[:,0], [1.,-1.,1.])
    labels = np.array([[255]], dtype=np.uint8)
    _mask_folded_segment(labels, controls, np.array([0.]), np.array([0.]))
    assert labels[0,0] == 0
    # The middle Bernstein coefficient is not itself the midpoint value.
    # This slight twist has positive minimum, and all three samples survive.
    controls[:,0] = [1.,-.5,1.]
    labels[...] = 255
    _mask_folded_segment(labels, controls, np.array([0.]), np.array([0.]))
    assert labels[0,0] == 255
