"""CPU-only coverage of the GPU slice-labeling eligibility gate."""

import builtins
import sys
from types import SimpleNamespace

import pytest

from XTA import topology


@pytest.mark.parametrize(
    ("worker", "children_enabled", "loaded", "warm", "eligible"),
    [
        (True, False, False, False, False),
        (True, False, True, False, False),
        (True, False, True, True, True),
        (True, True, False, False, True),
        (False, False, False, False, True),
    ],
    ids=("cold-unloaded-child", "cold-loaded-child", "warm-child", "opted-in-child", "parent"),
)
def test_slice_labeling_only_probes_eligible_gpu_hosts(
    monkeypatch, worker, children_enabled, loaded, warm, eligible
):
    calls = []
    torch = SimpleNamespace(cuda=SimpleNamespace(
        is_initialized=lambda: calls.append("initialized") or warm,
        is_available=lambda: calls.append("available") or True,
    ))
    original_import = builtins.__import__

    def record_import(name, *args, **kwargs):
        if name == "torch":
            calls.append("import")
            return torch
        return original_import(name, *args, **kwargs)

    monkeypatch.setenv("YOLO_TTA_GPU_SLICE_LABELING", "1")
    monkeypatch.setenv("YOLO_TTA_GPU_SLICE_LABELING_IN_CHILDREN", str(int(children_enabled)))
    monkeypatch.setattr(topology, "interpolation_process_worker_active", lambda: worker)
    monkeypatch.setattr(topology, "_try_import_cupy_ndimage", lambda: calls.append("cupy"))
    if loaded:
        monkeypatch.setitem(sys.modules, "torch", torch)
    else:
        monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", record_import)

    assert topology._try_label_slices_stage_a_gpu(None, None, None, None, None) == (False, None)
    if eligible:
        assert calls[-1:] == ["cupy"]
    else:
        assert not {"import", "available", "cupy"}.intersection(calls)
