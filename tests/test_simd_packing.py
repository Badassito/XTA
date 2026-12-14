"""Exact packing, decoding, and encoded counts through each native SIMD tier."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from XTA.native_cpu import kernels


@pytest.fixture(params=("baseline", "avx2", "avx512"))
def simd_tier(request):
    tier = request.param
    if tier not in kernels.simd_info()["available"]:
        pytest.skip(f"{tier} is unavailable on this CPU and OS")
    previous = kernels._set_simd_test_tier(tier)
    try:
        yield tier
    finally:
        kernels._set_simd_test_tier(previous)


WIDTHS = (1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 3022)


def _reference_fields(source, first, count, output_first):
    expected = np.zeros((count, 8), np.int64)
    payloads = []
    position = 0
    for z, plane in enumerate(source[first:first + count]):
        expected[z, [0, 6]] = (output_first + z, position)
        rows, columns = np.nonzero(plane)
        if rows.size:
            y0, y1 = rows.min(), rows.max() + 1
            x0, x1 = columns.min(), columns.max() + 1
            crop = plane[y0:y1, x0:x1] != 0
            payload = np.packbits(crop, axis=1, bitorder="little").ravel()
            expected[z, 1:6] = (y0, y1, x0, x1, rows.size)
            expected[z, 7] = payload.size
            payloads.append(payload)
            position += payload.size
    return expected, np.concatenate(payloads) if payloads else np.empty(0, np.uint8)


def test_dense_scan_and_crop_pack_boundaries(simd_tier):
    rng = np.random.default_rng(2781)
    for width in WIDTHS:
        storage = np.zeros((5, 4, 2 * width + 3), np.uint8)
        start = int(width > 4)
        for view in (storage[:, :, 1:width + 1], storage[::-1, ::-1, 1:2 * width + 1:2],
                     storage[:, ::-1, width:0:-1]):
            view.fill(0)
            view[1, 1:3, start:width - start] = rng.choice(
                np.array([0, 0, 0, 1, 128, 255], np.uint8), (2, width - 2 * start),
            )
            view[1, 1, start] = 255
            view[2, 2, -1] = 128
            view[3, :, :] = 255
            source_before = view.copy()
            expected_fields, expected_bytes = _reference_fields(view, 1, 4, 13)
            fields, payload_size = kernels.dense_mask_fields(view, 1, 4, 13)
            np.testing.assert_array_equal(fields, expected_fields)
            # Mix a cropped scan, an unproved plane, and a proved empty
            # plane in one block. The cropped scan can tighten its input.
            support = fields[:, 1:5].copy()
            support[0, 0] = 0
            support[1] = -1
            cropped_fields, cropped_size = kernels.dense_mask_fields(view, 1, 4, 13, support)
            np.testing.assert_array_equal(cropped_fields, expected_fields)
            assert cropped_size == payload_size
            np.testing.assert_array_equal(kernels.dense_mask_metadata(view, 1, 4), fields[:, 1:6])
            output = np.full(payload_size + 2, 213, np.uint8)
            kernels.dense_mask_encode(view, 1, fields[:, 1:6], output[1:-1])
            np.testing.assert_array_equal(output[1:-1], expected_bytes)
            np.testing.assert_array_equal(output[[0, -1]], [213, 213])
            np.testing.assert_array_equal(view, source_before)


def test_dense_packing_alias_uses_same_groups_as_baseline(simd_tier):
    def encode_in_place(storage):
        source = storage.reshape(1, 1, -1)
        metadata = np.array([[0, 1, 0, source.shape[2], 0]], np.int64)
        # The first SSE2 group overwrites bytes read by the second group.
        kernels.dense_mask_encode(source, 0, metadata, storage[18:18 + storage.size // 8])
        return storage

    initial = np.zeros(128, np.uint8)
    initial[1:128:3] = 255
    previous = kernels._set_simd_test_tier("baseline")
    try:
        expected = encode_in_place(initial.copy())
    finally:
        kernels._set_simd_test_tier(previous)
    np.testing.assert_array_equal(encode_in_place(initial.copy()), expected)


def test_unpack_counts_ignore_dirty_padding_and_leave_guards_intact(simd_tier):
    rng = np.random.default_rng(874)
    for width in WIDTHS:
        row_bytes = (width + 7) // 8
        packed_storage = rng.integers(0, 256, 5 * row_bytes + 2, dtype=np.uint8)
        packed = packed_storage[1:-1].reshape(5, row_bytes)
        if width % 8:
            packed[:, -1] |= 256 - (1 << (width % 8))
        packed.flags.writeable = False
        expected = np.unpackbits(packed, axis=1, count=width, bitorder="little")
        storage = np.full(5 * width + 2, 213, np.uint8)
        destination = storage[1:-1].reshape(expected.shape)
        assert kernels.unpack_packed_plane_and_count(packed, destination) == np.count_nonzero(expected)
        np.testing.assert_array_equal(destination, expected)
        np.testing.assert_array_equal(storage[[0, -1]], [213, 213])

    storage = np.full(128, 213, np.uint8)
    with pytest.raises(ValueError, match="disjoint"):
        kernels.unpack_packed_plane_and_count(storage[1:17].reshape(1, 16), storage.reshape(1, 128))
    assert np.all(storage == 213)


@pytest.mark.parametrize("packed", [False, True])
def test_encoded_counts_respect_offsets_strides_and_padding(simd_tier, packed):
    from XTA.interpolation import CTILE_INDEX_DTYPE

    rng = np.random.default_rng(234)
    widths = (7, 8, 31, 32, 33, 63, 64, 65, 247, 255, 256, 257, 511, 512, 513, 1024, 1031)
    records = np.zeros(len(widths) + 1, CTILE_INDEX_DTYPE)
    payloads = [np.full(3, 255, np.uint8)]
    foreground = 0
    total = 0
    offset = payloads[0].size
    for width, record in zip(widths, records[1:]):
        expected = rng.choice(np.array([0, 0, 1, 128, 255], np.uint8), (3, width))
        values = expected.copy()
        if packed:
            values = np.packbits(expected != 0, axis=1, bitorder="little")
            if width % 8:
                values[:, -1] |= 256 - (1 << (width % 8))
        record["kind"] = 1
        record["offset"] = offset
        record["payload_size"] = values.size
        record["y1"] = 3
        record["x0"], record["x1"] = 5, 5 + width
        foreground += np.count_nonzero(expected)
        total += values.size
        payloads.extend((values.ravel(), np.full(1, 255, np.uint8)))
        offset += values.size + 1

    dense = np.concatenate(payloads)
    strided = np.full(dense.size * 2 + 1, 255, np.uint8)[-2::-2]
    strided[:] = dense
    index_storage = np.zeros(records.nbytes + 1, np.uint8)
    index = index_storage[1:].reshape(records.size, records.dtype.itemsize)
    index[:] = records.view(np.uint8).reshape(index.shape)
    for data in (dense, strided, np.broadcast_to(np.array(255, np.uint8), dense.shape)):
        expected_foreground = foreground if data.strides[0] else (3 * sum(widths) if packed else total)
        assert kernels._encoded_input_totals(data, index[::-1], packed) == (total, expected_foreground)


def _guarded_packing_probe():
    import ctypes
    import mmap

    from XTA.interpolation import CTILE_INDEX_DTYPE

    page_size = mmap.PAGESIZE
    if sys.platform == "win32":
        api = ctypes.WinDLL("kernel32", use_last_error=True).VirtualProtect
        api.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
                        ctypes.POINTER(ctypes.c_uint32))

        def protect(address):
            previous = ctypes.c_uint32()
            if not api(address, page_size, 1, ctypes.byref(previous)):  # PAGE_NOACCESS
                raise ctypes.WinError(ctypes.get_last_error())
    else:
        api = ctypes.CDLL(None, use_errno=True).mprotect
        api.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)

        def protect(address):
            if api(address, page_size, 0):  # PROT_NONE
                raise OSError(ctypes.get_errno(), "mprotect")

    def guarded(shape):
        size = int(np.prod(shape))
        region = mmap.mmap(-1, 2 * page_size)
        address = ctypes.addressof(ctypes.c_char.from_buffer(region))
        protect(address + page_size)
        return np.ndarray(shape, np.uint8, buffer=region, offset=page_size - size)

    record = np.zeros(1, CTILE_INDEX_DTYPE)
    record["kind"] = 1
    index = record.view(np.uint8).reshape(1, -1)
    for tier in kernels.simd_info()["available"]:
        kernels._set_simd_test_tier(tier)
        for width in (31, 32, 33, 63, 64, 65, 97, 127, 128, 129, 3022):
            source = guarded((1, 1, width))
            source[:, :, 1:width - 1:3] = 255
            source[0, 0, -1] = 1
            fields, payload = _reference_fields(source, 0, 1, 0)
            actual, size = kernels.dense_mask_fields(source, 0, 1, 0)
            np.testing.assert_array_equal(actual, fields)
            assert size == payload.size
            out = guarded((size,))
            kernels.dense_mask_encode(source, 0, fields[:, 1:6], out)
            np.testing.assert_array_equal(out, payload)

            packed = guarded((1, (width + 7) // 8))
            packed[:] = np.packbits(source[0] != 0, axis=1, bitorder="little")
            expanded = guarded((1, width))
            foreground = np.count_nonzero(source)
            assert kernels.unpack_packed_plane_and_count(packed, expanded) == foreground
            np.testing.assert_array_equal(expanded, source[0] != 0)

            record["x1"] = width
            for data, is_packed in ((source.ravel(), False), (packed.ravel(), True)):
                record["payload_size"] = data.size
                assert kernels._encoded_input_totals(data, index, is_packed) == (data.size, foreground)


def test_packing_never_crosses_the_end_of_a_buffer():
    if not (sys.platform in ("win32", "darwin") or sys.platform.startswith("linux")):
        pytest.skip("guard page setup requires VirtualProtect or mprotect")
    path = Path(__file__).resolve()
    script = f"import runpy; runpy.run_path({str(path)!r})['_guarded_packing_probe']()"
    result = subprocess.run([sys.executable, "-B", "-c", script], cwd=path.parents[1],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
