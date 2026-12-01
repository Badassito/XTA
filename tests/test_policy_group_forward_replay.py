"""Cross two scalar cutoffs with the real policy loop/direct loop/cache on CPU."""
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock

import numpy as np
import torch

from XTA import forward_replay, inference
from XTA.cuda_backend import GpuRenderedYoloSource, _GpuWorkerRenderEngine
from XTA.geometry import (ViewInfo, build_aug_job_for_variant, expand_views_into_policy_variants,
                          expand_views_into_tta_variants)
from XTA.tta_augmentation import GpuPolicyAdapter
from XTA.tta_augmentation_config import resolve_tta_augmentation
from XTA import tta_augmentation_runtime as runtime
from tests.test_tta_external_augmentation import FakeEvent, FakeStream, Hook


def test_grouped_policy_cross_cutoff_replays_only_real_base_batch(tmp_path, monkeypatch):
    size, count, batch = 12, 5, 2
    volume = ViewInfo("transverse", count, size, size, "clamp", family="orthogonal")
    view = expand_views_into_tta_variants([volume], [31])[0]
    passes = expand_views_into_policy_variants([view], 3)
    job = build_aug_job_for_variant(view, size)
    policy = Path(inference.__file__).parent / "examples/external_augmentations/GPU_light.py"
    settings = resolve_tta_augmentation(SimpleNamespace(augmentation=[f"gpu:{policy}"],
        augmentation_ratio=3, augmentation_coverage="packed"), gpu_devices=("0",), cpu_enabled=False)
    monkeypatch.setenv("XTA_YOLO_SWEEP_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("XTA_YOLO_SWEEP_CACHE_GIB", ".01")
    monkeypatch.setenv("XTA_YOLO_SWEEP_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("XTA_YOLO_SWEEP_FLOOR_HUNDREDTHS", "20")
    model = tmp_path / "fixture.pt"
    model.write_bytes(b"two-cutoff cpu shadow")
    cache = forward_replay.replay_for_model([model], backend="gpu-segmentation-direct", settings={})
    assert cache is not None
    cache_enabled = True
    monkeypatch.setattr(forward_replay, "torch_replay_for_predictor", lambda *args: cache if cache_enabled else None)
    monkeypatch.setattr(inference, "angle_variant_gpu_fastpath", lambda: None)
    monkeypatch.setattr(inference, "direct_device_compaction_enabled", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", PropertyMock(return_value=True))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda *args: nullcontext())
    monkeypatch.setattr(runtime, "worker_policy", lambda *args, **kwargs:
                        GpuPolicyAdapter(Hook(), "custom", require_cuda=False))
    calls = Counter()
    active = None

    class Backend:
        names = {0: "foreground"}

        def __call__(self, inputs):
            calls[active.name] += 1
            head = torch.zeros(batch, 6, 128)
            head[:, :4, :2] = torch.tensor([size/2, size/2, size, size]).reshape(1,4,1)
            head[:, 4, 0] = .6
            head[:, 4, 1] = .9
            return head, inputs.clone()

    predictor = SimpleNamespace(model=Backend(), preprocess=lambda images: images._tta_gpu_tensor)

    def decode(head, proto, image, threshold, **kwargs):
        retained = int((head[4] >= threshold).sum())
        mask = (proto[0] > .2).float()
        if retained == 1:
            mask[:, :5] = 0
        return inference.GpuFlattenedRetinaPayload(mask, mask * .9, retained)

    monkeypatch.setattr(inference, "_build_direct_device_compacted_payload", decode)

    def predict(model, local, **kwargs):
        nonlocal active
        active = local
        total = 0
        for i, result in enumerate(inference._direct_predict_stream(predictor, local, kwargs["cfg"], local.name)):
            spec = local.result_frame_spec(i)
            if spec is None:
                continue
            payload = local.restore_prediction(spec, result._tta_gpu_flattened_payload)
            kwargs["view_union_mm"][spec.task_index] |= payload.union_gpu.numpy().astype(np.uint8)
            kwargs["view_confmap_mm"][spec.task_index] = (payload.conf_gpu * 255).round().numpy().astype(np.uint8)
            total += payload.instance_count
        return dict(prediction_count=total, frames_with_predictions=local.nf)

    monkeypatch.setattr(inference, "predict_source_and_accumulate", predict)

    path = tmp_path / "source.gray8"
    volume_bytes = np.arange(count * size * size, dtype=np.uint8).reshape(count,size,size)
    path.write_bytes(volume_bytes.tobytes())
    path.with_suffix(".gray8.json").write_text("{}", encoding="ascii")
    engine = _GpuWorkerRenderEngine.__new__(_GpuWorkerRenderEngine)
    engine.torch, engine.F, engine.device = torch, torch.nn.functional, "cpu"
    engine._stream, engine._mode, engine._radial_source_t = FakeStream(), "resident", None
    engine._logical_t = count
    engine._volume_mm = np.memmap(path, np.uint8, mode="r", shape=volume_bytes.shape)
    engine._volume_key = (str(path), volume_bytes.shape, count)
    engine._volume_gpu = torch.from_numpy(volume_bytes.copy())

    def proof_for(active_view, **task_options):
        active_job = build_aug_job_for_variant(active_view, size)
        src = GpuRenderedYoloSource(engine, active_view, active_job, slice_offset=0,
            num_frames=count, batch_size=batch, out_size=size, fp16=False, name="proof")
        probe = dict(view=active_view, job=active_job, kind="fullframe", source_volume_path=str(path),
                     source_shape=volume_bytes.shape, source_dtype="uint8",
                     sweep_source_stamp=("fixture", 17), augmentation_pass_tasks=[{}])
        forward_replay.bind_worker_replay_source(src, {**probe, **task_options}, "gpu_resident")
        assert not hasattr(src, "_xta_forward_identity")
        return getattr(src, "_xta_policy_base_forward_identity", None)

    normal = proof_for(view)
    assert normal is not None
    unrotated = expand_views_into_tta_variants([volume], [0])[0]
    assert proof_for(unrotated) != normal
    assert proof_for(view, native_resize={"path": str(path)}) is None
    assert proof_for(view, kind="tile") is None
    engine._volume_key = (str(path), (2,size,size), count)
    assert proof_for(view) is None
    engine._volume_key = (str(path), volume_bytes.shape, count)
    cube = tmp_path / "cube.gray8"
    cube.write_bytes((255-volume_bytes).tobytes())
    cube.with_suffix(".gray8.json").write_text("{}", encoding="ascii")
    engine._volume_key = (str(cube), volume_bytes.shape, count)
    with monkeypatch.context() as physical:
        physical.setattr(engine, "_volume_mm", np.memmap(cube,np.uint8,mode="r",shape=volume_bytes.shape))
        realized = proof_for(view, source_volume_path=str(cube))
        assert realized is not None and realized != normal
    engine._volume_key = (str(path), volume_bytes.shape, count)
    azimuthal = replace(view, family="azimuthal")
    with monkeypatch.context() as broken:
        broken.setenv("YOLO_TTA_GPU_AZIMUTHAL_DIRECT_TEXTURE_GRID", "1")
        broken.setattr(engine, "_render_azimuthal_texture_grid", lambda *args: torch.ones(size,size))
        broken.setattr(engine, "_render_native_plane", lambda *args: torch.zeros(size,size))
        broken.setattr(engine, "_fused_warned_families", set(), raising=False)
        direct = engine._render_fullframe_frame(azimuthal, job.aff, 0, size)
        assert proof_for(azimuthal) is None

        def texture_failure(*args):
            raise RuntimeError("injected per-frame fallback")

        broken.setattr(engine, "_render_azimuthal_texture_grid", texture_failure)
        fallback = engine._render_fullframe_frame(azimuthal, job.aff, 0, size)
        assert not torch.equal(direct, fallback)
        assert proof_for(azimuthal) is None

    def run(label, cutoff):
        output = tmp_path / label
        output.mkdir()
        task = dict(view=view, job=job, job_id=job.aug_id, kind="fullframe", task_id=1,
                    slice_count=count, slice_start=0, sweep_source_stamp=("fixture", 17),
                    source_volume_path=str(path), source_shape=volume_bytes.shape, source_dtype="uint8",
                    M_out_to_processing=job.aff.M_out_to_src, augmentation_settings=settings,
                    augmentation_support_dir=str(output / "support"))
        siblings = [dict(task, view=v, result_mask_path=str(output / (v.name + ".mask")),
                    result_conf_path=str(output / (v.name + ".score"))) for v in passes[1:]]
        task["augmentation_pass_tasks"] = siblings
        source = GpuRenderedYoloSource(engine, view, job, slice_offset=0, num_frames=count,
            batch_size=batch, out_size=size, fp16=False, name="original")
        forward_replay.bind_worker_replay_source(source, task, "gpu_resident")
        assert source._xta_policy_base_forward_identity
        mask = np.zeros((count,size,size), np.uint8)
        scores = np.zeros_like(mask)
        cfg = inference.PredictConfig(size, cutoff, "cuda:0", "fp32", batch=batch)
        stats = runtime.predict_policy_source(model,source,task=task,cfg=cfg,
            predict_kwargs=dict(view_union_mm=mask,view_confmap_mm=scores,out_size=size))
        assert stats["augmentation_execution"]["rendered_batches"] == 3
        assert stats["augmentation_execution"]["model_batches"] == 9
        records = []
        for item in stats["augmentation_records"]:
            with np.load(item["path"], allow_pickle=False) as packed:
                records.append(tuple(packed[k].tobytes() for k in ("validity_bits","seeds","global_destinations","mirror_azimuthal_u")))
        return (mask.tobytes(), scores.tobytes(), stats["prediction_count"],
                tuple((Path(t["result_mask_path"]).read_bytes(), Path(t["result_conf_path"]).read_bytes(),
                       result["prediction_count"]) for t, result in zip(siblings, stats["augmentation_results"])),
                tuple(records))

    first = run("cold", .5)
    assert calls == {v.name:3 for v in passes}
    calls.clear()
    warm = run("warm", .8)
    assert calls == {v.name:3 for v in passes[1:]}
    events = forward_replay.replay_cache_summary(cache.root)["by_backend"][cache.backend]
    assert events["sparse_instance_stored"] == events["hit"] == 3
    assert warm[:3] != first[:3]
    cache_enabled = False
    calls.clear()
    fresh = run("independent", .8)
    assert calls == {v.name:3 for v in passes}
    assert fresh == warm
    print("31-degree group, 5 frames, 2 policy copies: cold 9 forwards, warm 6, independent 9. "
          "Mask/confidence bytes, counts, seeds, coverage, destinations and mirror flags match.")
