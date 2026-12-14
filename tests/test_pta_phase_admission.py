"""Volume owners, speculative lookahead and process-rank retirement."""

from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from XTA import pta, pta_inputs, pta_workers
from XTA.pta_phase_memory import prepared_backing_bytes, sequence_frames_fit_decode_plane, spherical_workspace_bytes
from XTA.pta_scheduler import PtaHostAdmission
from XTA.pta_worker_retirement import WorkerMappingFence
from tests.test_pta_multi_input import artifacts, run, sequence


def test_unknown_and_oversize_reservations_get_one_exclusive_attempt():
    admission = PtaHostAdmission(100)
    assert admission.admit(0, "raw", 20)
    assert admission.admit(0, "prepare", 60)
    assert not admission.admit(1, "raw", 11)
    assert admission.admit(1, "raw", 10)
    assert not admission.admit(1, "prepare", None)
    assert admission.live[1] == ("raw", 10)
    admission.retire(0)
    assert admission.admit(1, "prepare", None)
    assert not admission.admit(2, "raw", 1)
    assert admission.admit(1, "render", 80)
    assert not admission.admit(2, "raw", 1)
    admission.retire(1)
    assert admission.admit(2, "prepare", 5) and admission.admit(3, "raw", 5)
    unknown = PtaHostAdmission(None)
    assert unknown.admit(0, "raw", None)
    assert not unknown.admit(1, "raw", 1)


def test_spherical_geometry_bound_uses_reachable_patches_and_configured_cap(monkeypatch):
    monkeypatch.setenv("YOLO_TTA_PTA_SPHERICAL_HOST_CACHE_MIB", "1")
    def plan(side):
        shared = SimpleNamespace(spherical_face=1, spherical_face_intervals=64,
            src_h=side, src_w=side, spherical_u_origin=0, spherical_v_origin=0,
            spherical_rotation_xyz=(0, 0, 0))
        return SimpleNamespace(view=SimpleNamespace(family="spherical", shared_view=shared))
    cartesian = SimpleNamespace(view=SimpleNamespace(family="transverse", shared_view=None))
    assert spherical_workspace_bytes([cartesian], owners=4) == 0
    small = 4 * 4 * (25 + 512)
    assert spherical_workspace_bytes([plan(4), plan(4)], owners=2) == 2 * (small + small)
    large = 256 * 256 * 25 + 64 * 256 * 512
    assert spherical_workspace_bytes([plan(256)], owners=1) == 1024**2 + large


def test_aliases_and_zero_strides_charge_physical_backing():
    source = np.zeros((3, 4, 5), np.uint8)
    zero = np.broadcast_to(np.uint8(0), (500, 400, 600))
    shared = SimpleNamespace(name="owned", nbytes=90)
    prep = SimpleNamespace(shm_blocks=[shared, shared], src=SimpleNamespace(
        volume=source, volume_block=None, mask_volume=None),
        volume_for_render=source[::2], volume_render_block=None,
        mask_for_render=zero, mask_render_block=None,
        semantic_coverage_for_render=source, semantic_coverage_render_block=None)
    assert prepared_backing_bytes(prep) == 90 + 60 + 1


def test_raw_header_guard_avoids_decoding_an_unknown_or_oversize_frame(tmp_path, monkeypatch):
    small, large = tmp_path / "small.png", tmp_path / "large.png"
    assert pta.cv2.imwrite(str(small), np.zeros((8, 8), np.uint8))
    assert pta.cv2.imwrite(str(large), np.zeros((128, 16), np.uint8))
    monkeypatch.setattr(pta_inputs.shutil, "which", lambda *_: None)
    def unexpected_decode(*_):
        pytest.fail("host admission decoded a full raster before reserving it")
    monkeypatch.setattr(pta_inputs, "_read_gray_image_opencv", unexpected_decode)
    assert pta_inputs.probe_image_dimensions(small, metadata_only=True) == (8, 8)
    paths = {1: small, 2: large}
    spec = SimpleNamespace(kind="sequence", image_paths_by_index=paths)
    assert not sequence_frames_fit_decode_plane(spec, (2, 8, 8))
    paths[2] = tmp_path / "unreadable"
    assert not sequence_frames_fit_decode_plane(spec, (2, 8, 8))


def test_phase_payload_refusal_precedes_shared_allocation(monkeypatch):
    pool = object.__new__(pta_workers.PersistentRenderPool)
    pool.backend = "process"
    def refuse(gen, serialized_bytes, private_bytes):
        assert gen == 1 and 0 < serialized_bytes < private_bytes
        raise MemoryError("isolated metadata failure")
    pool.admit_phase_payload = refuse
    monkeypatch.setattr(pta_workers, "SharedBlock", lambda *_: pytest.fail("allocation preceded admission"))
    src = SimpleNamespace(stem="s")
    block = SimpleNamespace(name="volume")
    prep = SimpleNamespace(src=src, volume_render_block=block, mask_render_block=None,
        semantic_coverage_render_block=None, semantic_coverage_for_render=None, label_enabled=False,
        volume_for_render=np.zeros((1, 1, 1)), mask_for_render=np.zeros((1, 1, 1)), plans=[])
    with pytest.raises(MemoryError, match="isolated metadata failure"):
        pool.install_phase(gen=1, prep=prep, tasks=())


@pytest.mark.parametrize("depth", [1, 2])
def test_outlier_and_unknown_load_are_local_to_their_generations(tmp_path, monkeypatch, depth):
    roots = [sequence(tmp_path / name, name) for name in ("a", "b", "c", "d", "e")]
    events = []
    monkeypatch.setattr(pta, "runtime_trace_event",
                        lambda event, **values: events.append((event, values)))
    monkeypatch.setattr(pta, "available_memory_budget_bytes", lambda: 50_000)
    original = pta.raw_load_bytes

    def estimate(spec, *args, **kwargs):
        if spec.stem == "b":
            return 100_000
        if spec.stem == "c":
            return None
        return original(spec, *args, **kwargs)

    monkeypatch.setattr(pta, "raw_load_bytes", estimate)
    manifest = run(roots, tmp_path / "output", depth=depth)
    assert [record["stem"] for record in manifest["volumes"]] == list("abcde")
    active = set()
    loaded_with = {}
    prepared_with = {}
    denied = set()
    for event, fields in events:
        if event == "pta.volume_complete":
            active.remove(ord(fields["stem"]) - ord("a"))
        elif event == "pta.host_phase_admission":
            generation = fields["generation"]
            if fields["phase"] == "raw":
                if fields["admitted"]:
                    loaded_with[generation] = set(active)
                else:
                    denied.add(generation)
            elif fields["phase"] == "prepare" and fields["admitted"]:
                prepared_with[generation] = set(active)
                active.add(generation)
    assert denied >= {1, 2}
    assert loaded_with[1] == loaded_with[2] == set()
    assert loaded_with[4] == ({3} if depth == 1 else {2, 3})
    assert bool(prepared_with[4]) == (depth == 2)


def _inspect_idle_rank(fence, pipe, name, generation):
    pta_workers._render_worker_initializer(mapping_fence=fence)
    payload = dict(gen=generation, volume_shm=name, volume_shape=(2, 2, 2),
                   mask_shm=None, mask_shape=(2, 2, 2))
    with pta_workers._WORKER_TASK_LOCK:
        volume, _, _ = pta_workers._worker_volume_arrays(payload)
        mapping = pta_workers._WORKER_GEN_CACHE[generation]["shms"][0]
        pipe.send(int(volume[0, 0, 0]))
        del volume
        # Exercise a last reader in one process while a second rank is idle.
        if generation == 0:
            pipe.recv()
    while True:
        command = pipe.recv()
        if command == "exit":
            return
        pipe.send((sorted(pta_workers._WORKER_GEN_CACHE), mapping._mmap is None))


def test_real_idle_ranks_acknowledge_only_after_last_reader():
    context = multiprocessing.get_context("spawn")
    fence = WorkerMappingFence(context, 2)
    block = pta_workers.SharedBlock(8)
    block.shm.buf[:] = bytes([42]) * 8
    children, pipes = [], []
    try:
        for generation in (0, 1):
            parent, child = context.Pipe()
            process = context.Process(target=_inspect_idle_rank, args=(fence, child, block.name, generation))
            process.start()
            child.close()
            children.append(process)
            pipes.append(parent)
        for pipe in pipes:
            assert pipe.poll(45) and pipe.recv() == 42
        retiring = Event()
        def live():
            retiring.set()
            return {process.pid for process in children if process.is_alive()}
        with ThreadPoolExecutor(1) as executor:
            retired = executor.submit(fence.retire_through, 0, live)
            assert retiring.wait(10)
            assert not retired.done()
            pipes[0].send("release")
            retired.result(timeout=20)
        for pipe in pipes:
            pipe.send("report")
        assert pipes[0].recv() == ([], True)
        assert pipes[1].recv() == ([1], False)
        fence.retire_through(1, live)
        pipes[1].send("report")
        assert pipes[1].recv() == ([], True)
        fence.stop()
        for pipe in pipes:
            pipe.send("exit")
        for process in children:
            process.join(20)
            assert process.exitcode == 0
    finally:
        for process in children:
            if process.is_alive():
                process.terminate()
                process.join(10)
        for pipe in pipes:
            pipe.close()
        block.release()


def test_process_pipeline_releases_sources_and_matches_thread_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(pta, "available_memory_budget_bytes", lambda: 64 * 1024**2)
    roots = [sequence(tmp_path / name, name, labels={1, 2, 3, 4}) for name in ("first", "second")]
    serial = tmp_path / "serial"
    pipelined = tmp_path / "process"
    reference = run(roots, serial, depth=1)
    measured = run(roots, pipelined, extra=("--worker_backend", "process", "--frame_workers", "2"))
    assert measured["volumes"] == reference["volumes"]
    assert artifacts(serial, "images") == artifacts(pipelined, "images")
    assert artifacts(serial, "labels") == artifacts(pipelined, "labels")


@pytest.mark.parametrize("legacy_outlier", [False, True])
def test_preprocessing_devices_stay_on_baseline_route(tmp_path, monkeypatch, legacy_outlier):
    roots = [sequence(tmp_path / name, name) for name in ("a", "b", "c", "d")]
    topology = SimpleNamespace(cuda_device_ids=(2,), gpu_cpu_sets=((0,),),
        worker_cpu_order=(), allowed_cpus=(0, 1, 2), summary="instrumented device routing")
    monkeypatch.setattr(pta, "discover_topology", lambda **kwargs: topology)
    monkeypatch.setattr(pta, "available_memory_budget_bytes", lambda: 200_000)
    probe = pta._probe_spec_shape
    monkeypatch.setattr(pta, "_probe_spec_shape", lambda spec:
        (64, 64, 64) if spec.stem == "b" and legacy_outlier else probe(spec))
    raw = pta.raw_load_bytes
    monkeypatch.setattr(pta, "raw_load_bytes", lambda spec, *args, **kwargs:
        None if spec.stem == "b" else raw(spec, *args, **kwargs))
    devices = []
    prepare = pta.prepare_loaded_source

    def instrumented(src, **kwargs):
        devices.append(tuple(kwargs["preprocessing_device_ids"]))
        # This fixture only records routing; device execution is unnecessary.
        assert not kwargs["args"].gaussian_smoothing and not kwargs["args"].enable_3d_void_fill
        return prepare(src, **kwargs)

    monkeypatch.setattr(pta, "prepare_loaded_source", instrumented)
    run(roots, tmp_path / "output", depth=2)
    assert devices == ([(2,)] * 4 if legacy_outlier else [(2,), (), (), ()])
