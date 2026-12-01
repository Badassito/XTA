"""Sparse native T interpolation preserves the materialized canonical affine phase."""
import threading
from unittest import mock

import numpy as np
import pytest

from XTA import geometry, media
from XTA._deps import cv2
from XTA.media import LazyProcessingCube,resize_volume_to_processing_cube_gray8
from XTA.sam_transverse_cache_rendering import iter_transverse_crop_batches, native_crop_bbox
from tests.test_sam_view_image_cache import context_for,demand,crop_from


@pytest.mark.parametrize('source_shape,out_t', [((3,13,17),8),((17,23,29),7),((7,19,33),12)])
@pytest.mark.parametrize('budget', [8192,32768,256*1024])
def test_variable_crop_widths_and_canonical_phase_match_materialized(source_shape,out_t,budget, tmp_path):
    source=np.random.default_rng(17).integers(0,256,size=source_shape,dtype=np.uint8)
    out_shape=(out_t,*source_shape[1:]);affine=np.array([[.83,0.,-.4375],[0.,.83,-.21875]],np.float32)
    inverse=cv2.invertAffineTransform(affine).astype(np.float32)
    requests=[(frame, (1,2,10,13+(frame%2))) for frame in range(out_t) for _ in range(2)]
    resized=resize_volume_to_processing_cube_gray8(source, out_shape, tmp_path/'cube.dat',
        destination=np.empty(out_shape, np.uint8))
    from XTA.sam_canvas_rendering import render_canonical_crop
    view=geometry.get_view_infos(*out_shape,cartesian_views=('transverse',))[0]
    actual=[]
    for batch,stats in iter_transverse_crop_batches(source,out_shape,requests,affine=affine,inverse=inverse,
            canvas_width=23,max_workspace_bytes=budget):
        if stats.get('batches'):
            assert stats['peak_resize_workspace_bytes']<=budget
            assert stats['output_bytes']<=budget//4
            assert stats['native_prepared_pixels']<=budget//4
        for frame,bbox,image in batch:
            if image is None:continue
            expected=render_canonical_crop(resized,view,frame,affine=affine,inverse=inverse,
                output_origin_yx=bbox[:2],output_height=bbox[2]-bbox[0],output_width=bbox[3]-bbox[1],
                output_canvas_width=23)
            np.testing.assert_array_equal(image,expected)
            actual.append(frame)
    assert actual == [frame for frame, _ in requests]  # Repeated same-frame demand shares native work.


def test_drifting_unique_frames_use_tight_crops_without_materializing_cube(tmp_path):
    source=np.random.default_rng(9).integers(0,256,size=(7,17,19),dtype=np.uint8)
    lazy=LazyProcessingCube(source,(13,17,19),tmp_path/'never.dat',workers=1,
        request_path=tmp_path/'request',ready_path=tmp_path/'ready',failed_path=tmp_path/'failed')
    view=geometry.get_view_infos(*lazy.shape,cartesian_views=('transverse',))[0]
    context=context_for(tmp_path,lazy);shape=(13,23,23)
    frames={frame:(2, 1+frame, 15, 9+frame) for frame in range(1,12)}
    affine,inverse,_=context._canvas_transform(view,shape)
    expected={frame:context._render_demand_crop(view,frame,affine,inverse,output_height=box[2]-box[0],
        output_width=box[3]-box[1],output_origin_yx=box[:2],output_canvas_width=23)
        for frame, box in frames.items()}
    try:
        with mock.patch.object(media,'_render_gray8_t_crop',wraps=media._render_gray8_t_crop) as render:
            reference=context.image_provider(view,shape,demand(shape,frames))
            assert [call.args[2] for call in render.call_args_list] == list(frames)
            assert [call.kwargs['bounds_yx'] for call in render.call_args_list] == [
                native_crop_bbox(box, inverse, source.shape[1:]) for box in frames.values()]
        assert not lazy.materialized and not (tmp_path/'never.dat').exists()
        for frame,bbox in frames.items():np.testing.assert_array_equal(crop_from(reference,frame,bbox),expected[frame])
    finally:context.close();lazy.close()


@pytest.mark.parametrize('streaming_backend', [False, True])
@pytest.mark.parametrize('in_t', [1, 5])
def test_lazy_demand_matches_materialized_strided_crop_and_waits_only_for_taps(
        tmp_path, monkeypatch, streaming_backend, in_t):
    source = np.random.default_rng(551).integers(0, 256, (in_t, 19, 38), dtype=np.uint8)
    source = source[::-1, ::-1, ::2]
    out_shape = (13, *source.shape[1:])
    cube = resize_volume_to_processing_cube_gray8(source, out_shape, tmp_path/'material.dat',
        destination=np.empty(out_shape, np.uint8))
    lazy = LazyProcessingCube(source, out_shape, tmp_path/'unused.dat', workers=1,
        request_path=tmp_path/'request', ready_path=tmp_path/'ready', failed_path=tmp_path/'failed',
        streaming_backend=streaming_backend)
    view = geometry.get_view_infos(*out_shape, cartesian_views=('transverse',))[0]
    context = context_for(tmp_path, lazy)
    from XTA.sam_canvas_rendering import render_canonical_crop
    affine = np.array([[.83, 0., -.4375], [0., .83, -.21875]], np.float32)
    inverse = cv2.invertAffineTransform(affine)
    wait_full = media.wait_for_volume_ready
    waits = []

    def reject_full_source_wait(volume):
        assert volume is not source and volume is not lazy
        wait_full(volume)

    def capture_tap_wait(volume, index):
        assert volume is source
        waits.append(index)

    monkeypatch.setattr(media, 'wait_for_volume_ready', reject_full_source_wait)
    monkeypatch.setattr(media, 'wait_for_volume_slice_ready', capture_tap_wait)
    crop_options = dict(output_origin_yx=(2, 3), output_height=9, output_width=13, output_canvas_width=23)
    try:
        for frame, taps in ((0, [0]), (4, [1, 2] if in_t > 1 else [0]), (12, [in_t - 1])):
            waits.clear()
            actual = context._render_demand_crop(view, frame, affine, inverse, **crop_options)
            assert waits == taps
            expected = render_canonical_crop(cube, view, frame, affine=affine, inverse=inverse, **crop_options)
            np.testing.assert_array_equal(actual, expected)
        assert not lazy.materialized and not lazy.backing_path.exists()
    finally:
        context.close()
        lazy.close()


def test_lazy_demand_declines_before_sampling_unfunded_tap_controls(tmp_path, monkeypatch):
    source = np.zeros((2, 7, 9), np.uint8)
    lazy = LazyProcessingCube(source, (3, 7, 9), tmp_path/'unused.dat', workers=1,
        request_path=tmp_path/'request', ready_path=tmp_path/'ready', failed_path=tmp_path/'failed')
    view = geometry.get_view_infos(*lazy.shape, cartesian_views=('transverse',))[0]
    context = context_for(tmp_path, lazy)
    identity = np.array([[1., 0., 0.], [0., 1., 0.]], np.float32)
    # Identity at the origin borrows a 3x3 native crop for one output pixel.
    monkeypatch.setenv('YOLO_TTA_SAM_RENDER_MAX_BYTES', str(9 + media.GRAY8_T_CROP_CONTROL_BYTES - 1))
    try:
        with mock.patch.object(media, '_render_gray8_t_crop') as render:
            with pytest.raises(RuntimeError, match='SAM native crop exceeds'):
                context._render_demand_crop(view, 1, identity, identity, output_height=1, output_width=1)
        render.assert_not_called()
        assert not lazy.materialized
    finally:
        context.close()
        lazy.close()


def test_sparse_batch_reuses_requested_frame_and_keeps_constant_size_tap_controls(monkeypatch):
    decoded = np.zeros((2, 13, 19), np.uint8)
    decoded[1] = 255

    class SparseSource:
        shape = decoded.shape

        def __getitem__(self, key):
            depth, _, _ = key
            assert depth.start is not None and depth.stop is not None
            assert 1 <= depth.stop - depth.start <= 2
            windows.append((depth.start, depth.stop))
            return decoded[key]

    windows = []
    source = SparseSource()
    depth = 100_000_001
    middle = depth // 2
    identity = np.array([[1., 0., 0.], [0., 1., 0.]], np.float32)
    requests = [(middle, (1, 2, 6, 8)), (middle, (3, 4, 7, 9)), (depth - 1, (3, 4, 7, 9))]
    original_time_map = media._center_aligned_t_map
    mapped = []

    def assert_one_frame_map(in_t, out_t, *, index=None):
        assert index is not None
        result = original_time_map(in_t, out_t, index=index)
        assert all(array.shape == (1,) for array in result)
        mapped.append(index)
        return result

    monkeypatch.setattr(media, '_center_aligned_t_map', assert_one_frame_map)
    ((outputs, stats),) = list(iter_transverse_crop_batches(source, (depth, 13, 19), requests,
        affine=identity, inverse=identity, canvas_width=19, max_workspace_bytes=8192))
    assert mapped == [middle, depth - 1]
    assert windows == [(0, 2), (1, 2)]
    assert stats['resize_calls'] == 2
    assert stats['decoded_slab_bytes'] * 2 == stats['native_prepared_pixels'] * 3
    assert stats['peak_resize_workspace_bytes'] == stats['native_prepared_pixels'] + media.GRAY8_T_CROP_CONTROL_BYTES
    for (frame, box, pixels), request in zip(outputs, requests, strict=True):
        assert (frame, box) == request
        np.testing.assert_array_equal(pixels, 128 if frame == middle else 255)


def test_far_disjoint_crops_keep_independent_rendering():
    source=np.zeros((3,100,100),np.uint8);identity=np.array([[1.,0.,0.],[0.,1.,0.]],np.float32)
    requests=[(0,(1,1,3,3)),(1,(90,90,93,93))]
    result=list(iter_transverse_crop_batches(source,(5,100,100),requests,affine=identity,inverse=identity,
        canvas_width=100,max_workspace_bytes=8192))
    assert all(stats=={'independent_frames':1} and batch[0][2]is None for batch,stats in result)


def test_low_budget_stays_independent_and_cancellation_stops_before_resize():
    source=np.zeros((3,17,19),np.uint8);identity=np.array([[1.,0.,0.],[0.,1.,0.]],np.float32)
    requests=[(0,(1,2,15,17)), (0,(1,2,15,17))]
    assert all(batch[0][2]is None for batch,_stats in iter_transverse_crop_batches(source,(5,17,19),requests,
        affine=identity,inverse=identity,canvas_width=19,max_workspace_bytes=1024))
    stop=threading.Event();stop.set()
    with mock.patch.object(media,'_render_gray8_t_crop',side_effect=AssertionError('resized cancelled demand')):
        with pytest.raises(RuntimeError,match='cancelled'):
            list(iter_transverse_crop_batches(source,(5,17,19),requests,affine=identity,inverse=identity,
                canvas_width=19,max_workspace_bytes=8192,cancel_event=stop))


def test_combined_native_planes_outputs_and_remap_row_can_force_safe_independent_fallback():
    source=np.zeros((3,5,45),np.uint8);identity=np.array([[1.,0.,0.],[0.,1.,0.]],np.float32)
    requests=[(0,(1,2,2,41)), (0,(1,2,2,41))]
    batches=list(iter_transverse_crop_batches(source,(7,5,45),requests,affine=identity,inverse=identity,
        canvas_width=45,max_workspace_bytes=3280))
    assert all(batch[0][2]is None for batch,_stats in batches)


def test_already_materialized_context_keeps_original_sampler(tmp_path):
    source=np.arange(3*13*17,dtype=np.uint16).astype(np.uint8).reshape(3,13,17)
    lazy=LazyProcessingCube(source,(7,13,17),tmp_path/'cube.dat',workers=1,
        request_path=tmp_path/'request',ready_path=tmp_path/'ready',failed_path=tmp_path/'failed');lazy.materialize()
    context=context_for(tmp_path,lazy);view=geometry.get_view_infos(*lazy.shape,cartesian_views=('transverse',))[0]
    try:
        with mock.patch.object(context,'_render_demand_crop',wraps=context._render_demand_crop)as render:
            reference=context.image_provider(view,lazy.shape,demand(lazy.shape,{1:(1,2,10,13),3:(1,2,10,13)}))
            assert render.call_count==0 and context.exact_backing_reuses==1
            assert reference.path==lazy.backing_path
    finally:context.close();lazy.close()


def test_batch_budget_is_clamped_to_live_remaining_profile_and_rejects_saved_metadata(tmp_path):
    from XTA import sam_resources
    from XTA.interpolation import _ByteAdmissionPool
    source=np.zeros((3,13,17),np.uint8)
    lazy=LazyProcessingCube(source,(7,13,17),tmp_path/'unused.dat',workers=1,
        request_path=tmp_path/'request',ready_path=tmp_path/'ready',failed_path=tmp_path/'failed')
    context=context_for(tmp_path,lazy);view=geometry.get_view_infos(*lazy.shape,cartesian_views=('transverse',))[0]
    affine,inverse,_=context._canvas_transform(view,lazy.shape)
    records=[(frame,1,2,10,13,position*99)for position,frame in enumerate((1,1,3))]
    addresses={frame:{'native_index':frame,'mirror_u':False}for frame in (1,3,5)}
    try:
        pool=_ByteAdmissionPool(65536,'test')
        with sam_resources.admit_sam_parent_resources(pool,8192,'render',base_allowance_bytes=8192,
                headroom_probe=lambda:65536)as profile:
            context._resource_local.profile=profile
            iterator=context._transverse_batch_iterator(view,lazy.shape,records,addresses,
                affine,inverse,'geometry',297)
            batch,stats=next(iterator)
            # Observation and contract metadata each retain one quarter of the fixed base.
            assert stats['admitted_workspace_bytes']==8192//2-297
            assert stats['peak_resize_workspace_bytes']<=8192//2-297
            iterator.close();del batch
            context._resource_local.profile=profile.metadata()
            with pytest.raises(TypeError,match='live SamResourceProfile'):
                context._transverse_batch_iterator(view,lazy.shape,records,addresses,
                    affine,inverse,'geometry',297)
        context._resource_local.profile=profile
        with pytest.raises(RuntimeError,match='expired'):
            context._transverse_batch_iterator(view,lazy.shape,records,addresses,
                affine,inverse,'geometry',297)
    finally:context.close();lazy.close()
