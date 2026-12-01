"""PTA process workers attach image buffers and reconstruct implicit empty masks."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest

from XTA import pta, pta_workers
from XTA.pta_config import parse_pta_args
from XTA.pta_runtime import build_runtime_options


def _prepare(root, stack, *, depth, labeled):
    shape = (depth, 5, 5)
    mask = None
    if labeled:
        mask = np.zeros(shape, np.uint8)
        mask[:, 1:4, 1:4] = 1
    source = pta.SourceVolume(
        input_dir=root, stem='manual' if labeled else 'unlabeled', kind='sequence',
        image_paths=[], video_path=None, labels_by_frame={},
        segmentation_nrrd_path=root / 'manual.nrrd' if labeled else None, mask_volume=mask,
        volume_class='fully_labeled' if labeled else 'unlabeled', label_source='nrrd' if labeled else 'none',
        input_start_index=0, encoded_indices=tuple(range(depth)),
        volume=np.arange(np.prod(shape), dtype=np.uint8).reshape(shape), fps=1.,
    )
    blocks = []

    def allocate(array_shape):
        block = pta.SharedBlock(int(np.prod(array_shape)))
        stack.callback(block.release)
        blocks.append(block)
        return block.ndarray(array_shape), block

    args = build_runtime_options(parse_pta_args([
        '--input', str(root), '--imgsz', '8', '--enable_cartesian', 'transverse', '--save', 'images',
    ]))
    prepared = pta.prepare_loaded_source(
        source, args=args, warnings=pta.WarningLog(), workers=1, out_dir=root, tile_configs=(),
        channel_variants=pta.expand_channel_variants(pta.resolve_channel_formats(args.channel_format)),
        write_side_effects=False, allocator=allocate,
    )
    return prepared, blocks


@pytest.mark.parametrize('depth', [2, 5])
def test_unlabeled_preparation_allocates_only_its_image_buffer(tmp_path, depth):
    with ExitStack() as stack:
        prepared, blocks = _prepare(tmp_path, stack, depth=depth, labeled=False)
        assert blocks == [prepared.volume_render_block]
        assert prepared.mask_render_block is None
        assert prepared.annotation_states == (pta.ANNOTATION_UNANNOTATED,) * depth
        mask = prepared.mask_for_render
        assert mask.shape == prepared.volume_for_render.shape == (5, 5, 5)
        assert mask.dtype == np.uint8 and not mask.any()
        assert mask.strides == (0, 0, 0) and not mask.flags.writeable
        assert mask.base.nbytes == 1


def test_cube_resize_writes_only_the_supplied_image_destination_for_an_implicit_mask(tmp_path):
    shape = (5, 5, 5)
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    empty = np.broadcast_to(np.uint8(0), shape)
    image_destination = np.full(shape, 201, np.uint8)
    mask_destination = np.full(shape, 202, np.uint8)
    options = dict(warnings=pta.WarningLog(), work_dir=tmp_path, implicit_empty_mask=True)

    with pytest.raises(ValueError, match='does not use a mask destination'):
        pta.resize_to_approximately_cube(image, empty, destinations=(image_destination, mask_destination), **options)
    assert np.all(image_destination == 201) and np.all(mask_destination == 202)

    resized, mask, output_shape = pta.resize_to_approximately_cube(
        image, empty, destinations=(image_destination, None), **options,
    )
    assert resized is image_destination and output_shape == shape
    np.testing.assert_array_equal(resized, image)
    assert mask.shape == shape and mask.strides == (0, 0, 0) and not mask.any()


def test_process_worker_attaches_real_buffers_for_unlabeled_and_labeled_input(tmp_path):
    # Install actual process metadata. The subprocess only opens the production
    # worker buffers, so this does not render files or start a second pool.
    worker = dedent('''\
        import hashlib, json, sys
        from XTA import pta_workers

        result = []
        for name, nbytes in json.loads(sys.argv[1]):
            payload = pta_workers._worker_load_payload(name, nbytes)
            volume, mask, coverage = pta_workers._worker_volume_arrays(payload)
            result.append(dict(
                image_hash=hashlib.sha256(volume.tobytes()).hexdigest(),
                mask_hash=hashlib.sha256(mask.tobytes()).hexdigest(),
                shape=mask.shape, strides=mask.strides, writeable=mask.flags.writeable,
                mask_shm=payload['mask_shm'], has_coverage=coverage is not None,
            ))
        print(json.dumps(result))
    ''')
    with ExitStack() as stack:
        pool = object.__new__(pta_workers.PersistentRenderPool)
        pool.backend = 'process'
        prepared_volumes = []
        jobs = []
        for gen, labeled in enumerate((False, True), start=1):
            prepared, blocks = _prepare(tmp_path, stack, depth=2, labeled=labeled)
            assert len(blocks) == (2 if labeled else 1)
            if labeled:
                assert prepared.mask_render_block is not None
                expected_mask = np.zeros((5, 5, 5), np.uint8)
                expected_mask[:, 1:4, 1:4] = 1
                np.testing.assert_array_equal(prepared.mask_for_render, expected_mask)
            handle = pool.install_phase(gen=gen, prep=prepared, tasks=())
            stack.callback(handle.payload_block.release)
            prepared.volume_for_render[0, 0, 0] = 211 + gen
            prepared_volumes.append(prepared)
            jobs.append((handle.payload_name, handle.payload_nbytes))

        process = subprocess.run(
            [sys.executable, '-B', '-c', worker, json.dumps(jobs)], capture_output=True,
            text=True, timeout=30, cwd=Path(pta_workers.__file__).resolve().parents[1],
        )
        assert process.returncode == 0, process.stderr
        results = json.loads(process.stdout)
        for prepared, received in zip(prepared_volumes, results, strict=True):
            assert received['image_hash'] == hashlib.sha256(prepared.volume_for_render.tobytes()).hexdigest()
            assert received['mask_hash'] == hashlib.sha256(prepared.mask_for_render.tobytes()).hexdigest()
            assert received['shape'] == list(prepared.processing_shape) and not received['has_coverage']
        assert results[0]['mask_shm'] is None
        assert results[0]['strides'] == [0, 0, 0] and not results[0]['writeable']
        assert results[1]['mask_shm'] == prepared_volumes[1].mask_render_block.name
