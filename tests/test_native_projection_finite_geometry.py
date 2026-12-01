from dataclasses import replace

import numpy as np
import pytest

from XTA import cylindrical_projection as radial
from XTA import geometry
from XTA.native_cpu import kernels
from XTA.spherical_geometry import build_spherical_view_infos
from XTA.spherical_projection_cpu import pull_spherical_chunk_native


SHAPE = (9, 9, 9)


@pytest.fixture
def radial_geometry():
    view = next(view for view in geometry.get_view_infos(
        *SHAPE, cartesian_views=(), radial_views=('transverse',), radial_min_radius=1., radial_patch_size=16,
    ) if view.family == 'radial')
    source = np.ones((view.num_slices, view.src_h, view.src_w), np.uint8)
    return view, source, np.asarray(geometry.radial_global_radii(view), np.float64)


@pytest.mark.parametrize('limits', [(float('nan'), 4.), (1., float('inf')), (4., 1.)])
def test_radial_planfree_invalid_limits_do_not_modify_output(radial_geometry, limits):
    view, source, radii = radial_geometry
    view = replace(view, radial_min_radius=limits[0], radial_max_radius=limits[1])
    arguments = radial._radial_planfree_arguments(source, view, radii, SHAPE)
    output = np.full(SHAPE[1] * SHAPE[2], 197, dtype=np.uint8)
    with pytest.raises(ValueError, match='Radial radius bounds must be finite and ordered'):
        kernels.pull_radial_range_into(output, arguments[0], arguments[1], 4, 0, *arguments[2:], False)
    np.testing.assert_array_equal(output, 197)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_radial_planfree_checks_noncontiguous_radii_before_write(radial_geometry, value):
    view, source, original_radii = radial_geometry
    radii = np.repeat(original_radii, 2)[::2]
    radii[-1] = value
    arguments = radial._radial_planfree_arguments(source, view, radii, SHAPE)
    output = np.full(SHAPE[1] * SHAPE[2], 197, dtype=np.uint8)
    with pytest.raises(ValueError, match='Radial shell radii must be finite'):
        kernels.pull_radial_range_into(output, arguments[0], arguments[1], 4, 0, *arguments[2:], False)
    np.testing.assert_array_equal(output, 197)


@pytest.mark.parametrize('field', ['radii', 'rotation'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_spherical_rejects_nonfinite_radii_and_rotation(field, value):
    view = build_spherical_view_infos(
        *SHAPE, targets=('transverse',), min_radius=1., patch_size=17, tilted_views=(),
    )[0]
    source = np.ones((view.num_slices, view.src_h, view.src_w), np.uint8)
    radii = np.repeat(np.asarray(view.spherical_radii, np.float64), 2)[::2]
    rotation = np.eye(3, dtype=np.float64).T
    if field == 'radii':
        radii[0] = value
        error = 'Spherical shell radii must be finite'
    else:
        rotation[0, 1] = value
        error = 'Spherical rotation must be finite'
    with pytest.raises(ValueError, match=error):
        pull_spherical_chunk_native(source, view, radii, rotation, SHAPE, 4, 0, 81)
