from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest

from XTA import cuda_backend as backend
from XTA.runtime import _allocate_memfd_workspace_array, close_memmap_array


pytestmark = pytest.mark.skipif(
    not sys.platform.startswith('linux') or not hasattr(os, 'memfd_create'),
    reason='requires Linux memfd and procfs',
)


def _proc_fd(fd):
    return Path(f'/proc/{os.getpid()}/fd/{fd}')


def _memfd(stack, name, shape):
    fd = os.memfd_create(name, flags=os.MFD_CLOEXEC)
    stack.callback(os.close, fd)
    os.ftruncate(fd, int(np.prod(shape)))
    return fd


def _open(stack, fd, shape, mode='r'):
    array = backend.open_existing_gray_memmap(_proc_fd(fd), shape, mode=mode)
    stack.callback(array._mmap.close)
    return array


def test_sliced_memfd_destinations_and_reopened_sources_use_exact_native_union(monkeypatch):
    monkeypatch.setenv('YOLO_TTA_MEMFD_WORKSPACES', '1')
    shape = (5, 3, 33)
    rng = np.random.default_rng(986)
    start_mask, source_mask = [rng.choice([0, 1, 17, 255], shape).astype(np.uint8) for _ in range(2)]
    start_score, source_score = [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(2)]
    with ExitStack() as stack:
        destinations = []
        for name, values in [('destination-mask', start_mask), ('destination-score', start_score)]:
            array = _allocate_memfd_workspace_array(shape, np.uint8, name, initialize_zero=False)
            stack.callback(close_memmap_array, array)
            array[:] = values
            destinations.append(array)
        sources = []
        for name, values in [('source-mask', source_mask), ('source-score', source_score)]:
            fd = _memfd(stack, name, shape)
            assert os.write(fd, values.tobytes()) == values.nbytes
            sources.append(_open(stack, fd, shape))
        arrays = (*destinations, *sources)
        window = tuple(array[1:4] for array in arrays)
        assert backend._union_conf_fused_eligible(window)
        kernel = Mock(wraps=backend._native_cpu_kernels.union_conf_slice_inplace)
        with patch.object(backend, '_native_cpu_kernels', Mock(union_conf_slice_inplace=kernel)):
            backend.union_conf_volume_into_volume_inplace(*window, workers=2)
        assert kernel.call_count == 3
        take = (source_mask[1:4] > 0) & ((source_score[1:4] > start_score[1:4]) | (start_mask[1:4] == 0))
        start_mask[1:4] = np.where(take, source_mask[1:4], start_mask[1:4])
        start_score[1:4] = np.where(take, source_score[1:4], start_score[1:4])
        np.testing.assert_array_equal(destinations[0], start_mask)
        np.testing.assert_array_equal(destinations[1], start_score)
        np.testing.assert_array_equal(sources[0], source_mask)
        np.testing.assert_array_equal(sources[1], source_score)


def test_separate_mappings_remain_aliased_after_proc_fd_reuse():
    shape = (3, 2, 65)
    with ExitStack() as stack:
        first = _memfd(stack, 'same-real-memfd', shape)
        other = _memfd(stack, 'unrelated-replacement', shape)
        second = os.dup(first)
        stack.callback(os.close, second)
        destination = _open(stack, first, shape, 'r+')[1:]
        source = _open(stack, second, shape)[1:]
        assert not np.may_share_memory(destination, source)
        os.dup2(other, second)
        assert os.stat(_proc_fd(first)).st_ino != os.stat(_proc_fd(second)).st_ino
        dc, sc = (np.zeros(destination.shape, np.uint8) for _ in range(2))
        assert not backend._union_conf_fused_eligible((destination, dc, source, sc))


def test_disjoint_reopened_mapping_stays_eligible_after_proc_fd_reuse():
    shape = (3, 2, 65)
    with ExitStack() as stack:
        first = _memfd(stack, 'destination', shape)
        second = _memfd(stack, 'independent-source', shape)
        destination = _open(stack, first, shape, 'r+')[1:]
        source = _open(stack, second, shape)[1:]
        os.dup2(first, second)
        assert os.stat(_proc_fd(first)).st_ino == os.stat(_proc_fd(second)).st_ino
        dc, sc = (np.zeros(destination.shape, np.uint8) for _ in range(2))
        assert backend._union_conf_fused_eligible((destination, dc, source, sc))
