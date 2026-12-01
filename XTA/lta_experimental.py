"""Pinned private SAM tracker adapter used by production mask propagation.

This module quarantines SAM 3.1 session internals used by LTA and TTA to seed
tracker state from authoritative masks. Predictor construction belongs to
``lta_sam``. Imports remain accelerator-light; NumPy and Torch are loaded only
while a session is executing. The module name is retained for existing callers.
"""

from __future__ import annotations

import math
import operator
from collections import deque
import gc
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Callable, Mapping

from .lta_sam import (
    LTA_MAX_NUM_OBJECTS,
    SamFramePrediction,
    SamSessionPlan,
    normalize_video_frame_output,
)


MASK_SEED_ANCHOR_IOU = 0.99
MASK_SEED_EXACT_IOU = 0.999999
MASK_SEED_MIN_EXCLUSIVE_FRACTION = 0.95
_REMOVED_OBJECT_SCORE_LOGIT = -1e4

# Fixed cardinality: no frame, object, crop, or session IDs become timer keys.
SAM_SESSION_HOST_TIMING_STAGES = (
    "session_init", "seed_prepare", "seed_feature_prepare", "seed_mask_injection",
    "seed_mask_d2h", "propagation_preflight", "frame_feature_prepare",
    "frame_propagation", "frame_score_d2h", "frame_mask_d2h", "frame_observation",
    "prediction_callback", "raw_callback", "iterator_close", "close_session",
    "close_session_gc", "anchor_diagnostics",
)


class _SessionHostTimings:
    """Bounded host diagnostics; asynchronous CUDA work is never synchronized.

    Seed substeps nest in seed_prepare; callbacks nest in frame_observation;
    GC callbacks nest in close_session. Wall time includes host waits, while
    thread CPU time covers only the calling thread. Neither is kernel time.
    """

    def __init__(self, *, wall_clock=None, cpu_clock=None):
        self._wall = time.perf_counter if wall_clock is None else wall_clock
        self._cpu = time.thread_time if cpu_clock is None else cpu_clock
        self._stages = {name: dict(calls=0, host_seconds=0., thread_cpu_seconds=0.)
                        for name in SAM_SESSION_HOST_TIMING_STAGES}

    def start(self):
        return self._wall(), self._cpu()

    def finish(self, stage, started):
        wall, cpu = self._wall(), self._cpu()
        record = self._stages[stage]
        record['calls'] += 1
        record['host_seconds'] += max(0., wall-started[0])
        record['thread_cpu_seconds'] += max(0., cpu-started[1])

    @contextmanager
    def measure(self, stage):
        started = self.start()
        try:
            yield
        finally:
            self.finish(stage, started)

    @contextmanager
    def close_gc(self):
        """Observe existing GC on this thread during close; never request GC."""
        owner = threading.get_ident()
        started = None

        def observe(phase, _info):
            nonlocal started
            if threading.get_ident() != owner:
                return
            if phase == 'start':
                started = self.start()
            elif phase == 'stop' and started is not None:
                self.finish('close_session_gc', started)
                started = None

        gc.callbacks.append(observe)
        try:
            yield
        finally:
            # Remove only our callback; retain all pre-existing callbacks.
            if observe in gc.callbacks:
                gc.callbacks.remove(observe)

    def receipt(self):
        return dict(schema='xta.sam_session_host_timings/1',
            clocks='perf_counter_wall_and_calling_thread_cpu',
            cuda_synchronized=False,
            nested_stages=dict(seed_prepare=('seed_feature_prepare', 'seed_mask_injection', 'seed_mask_d2h'),
                frame_observation=('prediction_callback', 'raw_callback'),
                close_session=('close_session_gc',)),
            stages={name: dict(record) for name, record in self._stages.items()})


@dataclass(frozen=True)
class SamRawFrameObservation:
    """A tracker observation before score filtering or publication cleanup.

    A removal sentinel remains explicit bookkeeping rather than becoming a
    probability or an invented empty mask. Detector confidence is deliberately
    absent: injecting a mask does not make it a confidence-one annotation.
    """

    sequence_id: str
    session_index: int
    frame_index: int
    object_id: int
    binary_mask: Any
    frame_tracker_score: float | None
    status: str
    detector_confidence: float | None = None


def mask_metrics(expected: Any, actual: Any) -> dict[str, Any]:
    """Return the established binary overlap and component diagnostics."""

    import cv2
    import numpy as np

    left = np.asarray(expected, dtype=bool)
    right = np.asarray(actual, dtype=bool)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError(
            f"mask metrics require equal two-dimensional shapes; got {left.shape}/{right.shape}"
        )
    true_positive = int(np.count_nonzero(left & right))
    false_positive = int(np.count_nonzero(~left & right))
    false_negative = int(np.count_nonzero(left & ~right))
    expected_pixels = int(np.count_nonzero(left))
    actual_pixels = int(np.count_nonzero(right))
    union = true_positive + false_positive + false_negative
    denominator = 2 * true_positive + false_positive + false_negative
    count, _, stats, _ = cv2.connectedComponentsWithStats(right.astype(np.uint8), connectivity=8)
    component_areas = stats[1:, cv2.CC_STAT_AREA]
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "iou": 1.0 if union == 0 else float(true_positive / union),
        "dice": 1.0 if denominator == 0 else float(2 * true_positive / denominator),
        "precision": 1.0 if actual_pixels == 0 else float(true_positive / actual_pixels),
        "recall": 1.0 if expected_pixels == 0 else float(true_positive / expected_pixels),
        "ground_truth_pixels": expected_pixels,
        "prediction_pixels": actual_pixels,
        "area_ratio": (
            None if expected_pixels == 0 else float(actual_pixels / expected_pixels)
        ),
        "component_count": count - 1,
        "largest_component_fraction": (
            float(component_areas.max() / actual_pixels)
            if actual_pixels
            else 0.0
        ),
    }


def resolve_mask_seed_capacity(object_count: int) -> int:
    """Size the diagnostic tracker explicitly without silently truncating objects."""

    if isinstance(object_count, bool):
        raise TypeError("mask-seed object count must be an integer")
    try:
        count = operator.index(object_count)
    except Exception as exc:
        raise TypeError("mask-seed object count must be an integer") from exc
    if not 1 <= count <= LTA_MAX_NUM_OBJECTS:
        raise ValueError(
            f"mask-seed object count must be in [1,{LTA_MAX_NUM_OBJECTS}]; got {count}"
        )
    quantum = 16
    return min(LTA_MAX_NUM_OBJECTS, max(quantum, ((count + quantum - 1) // quantum) * quantum))


def _resolve_empty_frame_limit(value: int | None) -> int | None:
    """Validate the optional tracker-only empty-mask termination threshold."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("empty-frame limit must be a positive integer or None")
    try:
        limit = operator.index(value)
    except Exception as exc:
        raise TypeError("empty-frame limit must be a positive integer or None") from exc
    if limit < 1:
        raise ValueError(f"empty-frame limit must be >= 1; got {limit}")
    return int(limit)


def _global_half_open_ranges(
    indices: set[int],
    *,
    frame_start: int,
) -> tuple[tuple[int, int], ...]:
    """Compress local frame indexes into sorted global half-open ranges."""

    ordered = sorted(int(value) for value in indices)
    if not ordered:
        return ()
    ranges: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value != previous + 1:
            ranges.append((int(frame_start) + start, int(frame_start) + previous + 1))
            start = value
        previous = value
    ranges.append((int(frame_start) + start, int(frame_start) + previous + 1))
    return tuple(ranges)


def _sigmoid_tracker_score_logits(
    scores: Any,
    *,
    expected_count: int,
    torch_module: Any,
) -> tuple[float | None, ...]:
    """Normalize tracker logits while filtering SAM's exact removal sentinel.

    Pinned SAM 3.1 uses exactly ``-1e4`` as a bookkeeping marker for a newly
    removed object. It is not a low-confidence observation and therefore must
    not be converted to, or exposed as, a probability. Other finite logits
    retain their ordinary sigmoid interpretation.
    """
    device_values = _tracker_score_device_values(
        scores, expected_count=expected_count, torch_module=torch_module)
    return _normalize_tracker_score_host_values(
        device_values.cpu().tolist(), expected_count=expected_count)


def _tracker_score_device_values(scores: Any, *, expected_count: int, torch_module: Any) -> Any:
    """Validate tracker logits; compute probability, sentinel and finite rows on their device."""
    if not isinstance(scores, torch_module.Tensor):
        raise RuntimeError(
            "tracker-only propagation returned non-tensor object_score_logits: "
            f"{type(scores).__name__}"
        )
    shape = tuple(int(value) for value in scores.shape)
    allowed = {(int(expected_count),), (int(expected_count), 1)}
    if shape not in allowed:
        raise RuntimeError(
            "tracker-only object_score_logits shape must contain one scalar per object; "
            f"got {shape}, expected one of {sorted(allowed)}"
        )
    flattened = scores.reshape(int(expected_count))
    if not torch_module.is_floating_point(flattened):
        raise RuntimeError(
            "tracker-only object_score_logits must have a real floating dtype; "
            f"got {flattened.dtype}"
        )
    # The pinned SAM tracker names and stores this tensor as object_score_logits
    # (shape N x 1, with 10.0 documented as sigmoid(10) ~= 1).  Persist a
    # probability because SamFramePrediction deliberately accepts only [0, 1].
    removed = flattened == float(_REMOVED_OBJECT_SCORE_LOGIT)
    probabilities = torch_module.sigmoid(flattened.to(dtype=torch_module.float64))
    # Preserve the exact GPU float64 sigmoid and sentinel checks while
    # transferring the three small vectors together. An early .item() plus
    # two separate .cpu() calls serializes three host/device boundaries.
    return torch_module.stack((
        probabilities,
        removed.to(dtype=torch_module.float64),
        torch_module.isfinite(flattened).to(dtype=torch_module.float64),
    )).detach()


def _normalize_tracker_score_host_values(host_values: Any, *, expected_count: int) -> tuple[float | None, ...]:
    """Host half of tracker score normalization (see ``_sigmoid_tracker_score_logits``)."""
    if not all(bool(value) for value in host_values[2]):
        raise RuntimeError("tracker-only object_score_logits contains a non-finite value")
    probability_values = tuple(
        float(value) for value in host_values[0]
    )
    removed_values = tuple(bool(value) for value in host_values[1])
    normalized = tuple(
        None if is_removed else probability
        for probability, is_removed in zip(probability_values, removed_values)
    )
    if (
        len(normalized) != int(expected_count)
        or len(removed_values) != int(expected_count)
        or not all(
            value is None or (math.isfinite(value) and 0.0 <= value <= 1.0)
            for value in normalized
        )
    ):
        raise RuntimeError("could not normalize tracker-only object_score_logits")
    return normalized


def _binary_mask_batch_to_host(masks: Any, *, expected_count: int) -> tuple[Any, ...]:
    """Threshold and transfer one object batch, retaining independent CPU masks."""
    return _split_host_mask_batch(
        _binary_mask_batch_device(masks, expected_count=expected_count).cpu().numpy(),
        expected_count=expected_count)


def _binary_mask_batch_device(masks: Any, *, expected_count: int) -> Any:
    shape = tuple(int(value) for value in masks.shape)
    if (
        len(shape) not in (3, 4)
        or shape[0] < int(expected_count)
        or any(value < 1 for value in shape)
        or (len(shape) == 4 and shape[1] != 1)
    ):
        raise RuntimeError(f"tracker mask batch has incompatible shape {shape}")
    return (masks[:int(expected_count)] > 0).detach()


def _split_host_mask_batch(host: Any, *, expected_count: int) -> tuple[Any, ...]:
    if host.ndim == 4:
        host = host[:, 0]
    # Independent copies preserve the retained diagnostic path's ownership:
    # keeping one active object must not pin all suppressed objects' masks.
    return tuple(host[index].copy() for index in range(int(expected_count)))


_DEFERRED_FRAME_DEPTH = 2


class _DeferredFrameTransfer:
    """One frame's score rows and binary masks, copied to pinned host memory asynchronously.

    Device-side values are computed exactly as in the synchronous helpers; only
    the host wait moves later, so the next frame's propagation is queued before
    this frame's results are read. Source tensors stay referenced until the copy
    event completes.
    """

    __slots__ = ("local_frame", "_sources", "_scores", "_masks", "_event")

    def __init__(self, local_frame, scores, masks, *, expected_count, torch_module):
        device_scores = _tracker_score_device_values(
            scores, expected_count=expected_count, torch_module=torch_module)
        device_masks = _binary_mask_batch_device(masks, expected_count=expected_count)
        self.local_frame = int(local_frame)
        self._scores = torch_module.empty(device_scores.shape, dtype=device_scores.dtype, pin_memory=True)
        self._masks = torch_module.empty(device_masks.shape, dtype=device_masks.dtype, pin_memory=True)
        self._scores.copy_(device_scores, non_blocking=True)
        self._masks.copy_(device_masks, non_blocking=True)
        self._event = torch_module.cuda.Event()
        self._event.record()
        self._sources = (device_scores, device_masks)

    def finish(self, *, expected_count, host_timings):
        with host_timings.measure("frame_score_d2h"):
            self._event.synchronize()
            self._sources = None
            scores = _normalize_tracker_score_host_values(
                self._scores.tolist(), expected_count=expected_count)
        with host_timings.measure("frame_mask_d2h"):
            masks = _split_host_mask_batch(self._masks.numpy(), expected_count=expected_count)
        self._scores = self._masks = None
        return scores, masks


def _defer_frame_transfers(scores: Any, masks: Any, *, empty_frame_limit: int | None, torch_module: Any) -> bool:
    """Defer only when no per-frame host decision (early termination) is needed."""
    from .lta_tracker_features import async_frame_io_enabled
    return (empty_frame_limit is None and async_frame_io_enabled()
            and isinstance(scores, torch_module.Tensor) and isinstance(masks, torch_module.Tensor)
            and bool(scores.is_cuda) and bool(masks.is_cuda))


def run_mask_seed_session(
    measured: Any,
    raw_predictor: Any,
    *,
    resource: list[Any],
    session: SamSessionPlan,
    prompt_frame: int,
    ground_truth: Any,
    seed: Any | None,
    object_masks: tuple[Any, ...] | None,
    conf: float,
    propagation_mode: str,
    empty_frame_limit: int | None = None,
    propagation_direction: str = "both",
    prediction_callback: Callable[[SamFramePrediction], None] | None = None,
    retain_predictions: bool = True,
    seed_roundtrip_policy: str = "exact",
    raw_observation_callback: Callable[[SamRawFrameObservation], None] | None = None,
    retain_raw_observations: bool = False,
    feature_cache: Any | None = None,
    cache_frame_identity: Callable[[int], object] | None = None,
) -> dict[str, Any]:
    resolved_empty_frame_limit = _resolve_empty_frame_limit(empty_frame_limit)
    direction = str(propagation_direction).strip().lower()
    if direction not in {"both", "forward", "backward"}:
        raise ValueError(
            "propagation_direction must be 'both', 'forward', or 'backward'"
        )
    if propagation_mode == "merged" and direction != "both":
        raise ValueError("merged propagation supports only propagation_direction='both'")
    if resolved_empty_frame_limit is not None and propagation_mode != "tracker-only":
        raise ValueError("empty-frame termination is supported only by tracker-only propagation")
    if prediction_callback is not None and not callable(prediction_callback):
        raise TypeError("prediction_callback must be callable or None")
    if not isinstance(retain_predictions, bool):
        raise TypeError("retain_predictions must be a bool")
    if raw_observation_callback is not None and not callable(raw_observation_callback):
        raise TypeError("raw_observation_callback must be callable or None")
    if not isinstance(retain_raw_observations, bool):
        raise TypeError("retain_raw_observations must be a bool")
    raw_requested = raw_observation_callback is not None or retain_raw_observations
    if raw_requested and propagation_mode != "tracker-only":
        raise ValueError("raw observations require tracker-only propagation")
    if feature_cache is not None and (propagation_mode != 'tracker-only' or not callable(cache_frame_identity)):
        raise ValueError('Shared feature reuse requires tracker-only propagation and exact frame identity')
    feature_options = ({} if feature_cache is None else {
        'feature_cache': feature_cache, 'cache_frame_identity': cache_frame_identity,
    })
    confidence_threshold = float(conf)
    if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("conf must be finite and in [0,1]")
    roundtrip_policy = str(seed_roundtrip_policy).strip().lower()
    if roundtrip_policy not in {"exact", "overlap-aware"}:
        raise ValueError("seed_roundtrip_policy must be 'exact' or 'overlap-aware'")
    import numpy as np
    import torch
    from .lta_tracker_features import (
        TRACKER_FEATURE_AUDIT_KEY,
        prepare_tracker_frame_features,
        verify_cached_frame_image_ids,
    )

    raw_shape = None
    if raw_requested:
        from PIL import Image
        if not isinstance(resource, list) or len(resource) != int(session.frame_count):
            raise ValueError("raw observation resource must contain every fixed session frame")
        if not 0 <= int(prompt_frame) - int(session.frame_start) < int(session.frame_count):
            raise ValueError("raw observation prompt lies outside the fixed session")
        raw_shape = tuple(int(value) for value in np.asarray(ground_truth).shape)
        if len(raw_shape) != 2 or any(value < 1 for value in raw_shape):
            raise ValueError("raw observation seed must have nonempty HxW geometry")
        for frame in resource:
            if isinstance(frame, Image.Image):
                if frame.mode != "RGB" or frame.size != (raw_shape[1], raw_shape[0]):
                    raise ValueError("raw observation RGB resource geometry differs from its seed")
                continue
            frame_array = np.asarray(frame)
            if frame_array.dtype != np.uint8 or tuple(frame_array.shape) != (*raw_shape, 3):
                raise ValueError("raw observation RGB resource geometry differs from its seed")
        if object_masks is not None and any(
            tuple(np.asarray(mask).shape) != raw_shape for mask in object_masks
        ):
            raise ValueError("raw observation object masks differ from resource geometry")

    local_prompt = int(prompt_frame) - int(session.frame_start)
    host_timings = _SessionHostTimings()
    sdk_session_init_started = perf_counter()
    with host_timings.measure("session_init"):
        started = measured.handle_request(
            {
                "type": "start_session",
                "resource_path": resource,
                "offload_video_to_cpu": True,
            }
        )
    sdk_session_init_seconds = perf_counter() - sdk_session_init_started
    if not isinstance(started, Mapping) or not str(started.get("session_id", "")).strip():
        raise RuntimeError("mask-seed start_session returned no session_id")
    session_id = str(started["session_id"])
    stream = None
    predictions: list[SamFramePrediction] = []
    prediction_count = 0
    raw_observations: list[SamRawFrameObservation] = []
    raw_observation_count = 0
    raw_callback_count = 0
    callback_prediction_count = 0
    active_frame_values: set[int] = set()
    anchor_masks_by_object: dict[int, Any] = {}
    below_confidence_observation_count = 0
    seen = set()
    policy_zero_frames: set[int] = set()
    termination_receipts: list[dict[str, Any]] = []
    removed_object_observations: list[dict[str, Any]] = []
    tracker_state = None
    inference_state = None
    tracker_feature_preparation: dict[str, object] = {}
    feature = None
    video_masks = None
    deferred_transfers = None
    active_error: BaseException | None = None

    def publish_prediction(prediction: SamFramePrediction) -> None:
        """Update bounded diagnostics and optionally retain/stream one raw mask."""

        nonlocal prediction_count, callback_prediction_count
        prediction_count += 1
        mask = np.asarray(prediction.binary_mask, dtype=bool)
        if bool(mask.any()):
            active_frame_values.add(int(prediction.frame_index))
        if int(prediction.frame_index) == int(prompt_frame):
            # Anchor diagnostics require at most one mask per seeded object.
            # Copy before invoking user code so callback mutation cannot alter
            # the adapter's integrity receipt.
            anchor_masks_by_object[int(prediction.object_id)] = mask.copy()
        if retain_predictions:
            predictions.append(prediction)
        if prediction_callback is not None:
            with host_timings.measure("prediction_callback"):
                prediction_callback(prediction)
            callback_prediction_count += 1

    try:
        with host_timings.measure("seed_prepare"):
            registry = getattr(raw_predictor, "_all_inference_states", None)
            if not isinstance(registry, Mapping) or session_id not in registry:
                raise RuntimeError("pinned predictor session registry is unavailable")
            inference_state = registry[session_id]["state"]
            model = raw_predictor.model
            tracker = model.tracker
            add_masks = getattr(tracker, "add_new_masks", None)
            if not callable(add_masks):
                raise RuntimeError("pinned multiplex tracker exposes no add_new_masks boundary")
            if object_masks is None:
                if seed is None:
                    raise ValueError("selected-mask seeding requires an object-creation point")
                created = measured.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": local_prompt,
                        "obj_id": 0,
                        "points": [[seed.x, seed.y]],
                        "point_labels": [1],
                        "clear_old_points": True,
                        "rel_coordinates": True,
                    }
                )
                if not isinstance(created, Mapping) or not isinstance(created.get("outputs"), Mapping):
                    raise RuntimeError("could not create the tracker object before mask seeding")
                get_states = getattr(model, "_get_sam2_inference_states_by_obj_ids", None)
                if not callable(get_states):
                    raise RuntimeError("pinned SAM 3.1 model exposes no SAM2 state lookup")
                states = get_states(inference_state, [0])
                if len(states) != 1:
                    raise RuntimeError(f"expected one SAM2 state for object 0; got {len(states)}")
                tracker_state = states[0]
                expected_ids = (0,)
                mask_tensor = torch.from_numpy(np.asarray(ground_truth, dtype=np.float32))[None]
                reconditioning = True
            else:
                if propagation_mode != "tracker-only":
                    raise ValueError(
                        "multi-mask seeding is supported only by tracker-only propagation"
                    )
                if not object_masks:
                    raise ValueError("multi-mask seeding requires at least one nonempty object mask")
                initialize = getattr(model, "_init_new_sam2_state", None)
                if not callable(initialize):
                    raise RuntimeError("pinned SAM model exposes no tracker-state initializer")
                tracker_state = initialize(inference_state)
                prepare_anchor = getattr(model, "_prepare_backbone_feats", None)
                if not callable(prepare_anchor):
                    raise RuntimeError("pinned SAM model exposes no shared anchor feature bridge")
                with torch.inference_mode():
                    with host_timings.measure("seed_feature_prepare"):
                        prepare_tracker_frame_features(model, inference_state, local_prompt, reverse=False,
                                                       **feature_options)
                expected_ids = tuple(range(len(object_masks)))
                mask_tensor = torch.from_numpy(
                    np.stack([np.asarray(mask, dtype=np.float32) for mask in object_masks])
                )
                reconditioning = False
            with host_timings.measure("seed_mask_injection"):
                _frame, object_ids, _low_res, video_masks = add_masks(
                    tracker_state,
                    frame_idx=local_prompt,
                    obj_ids=list(expected_ids),
                    masks=mask_tensor,
                    reconditioning=reconditioning,
                )
            if (
                int(_frame) != local_prompt
                or tuple(int(value) for value in object_ids) != expected_ids
            ):
                raise RuntimeError("private mask seed returned an unexpected object/frame")
            if video_masks is None or len(video_masks) < len(expected_ids):
                raise RuntimeError("private mask seed returned no anchor mask")
            seeded_masks = (video_masks[: len(expected_ids)] > 0).to(torch.bool)
            expected_seed_masks = (
                (np.asarray(ground_truth, dtype=bool),)
                if object_masks is None
                else tuple(np.asarray(mask, dtype=bool) for mask in object_masks)
            )
            empty_expected_ids = tuple(
                expected_ids[index]
                for index, expected_mask in enumerate(expected_seed_masks)
                if not bool(expected_mask.any())
            )
            if empty_expected_ids:
                raise ValueError(
                    "mask seeding requires every expected object mask to contain "
                    f"foreground; empty object ids={empty_expected_ids}"
                )
            with host_timings.measure("seed_mask_d2h"):
                seeded_arrays = _binary_mask_batch_to_host(
                    seeded_masks, expected_count=len(expected_ids),
                )
            seed_object_metrics = tuple(
                mask_metrics(expected_mask, seeded_array)
                for expected_mask, seeded_array in zip(expected_seed_masks, seeded_arrays)
            )
            changed = [
                index
                for index, metrics in enumerate(seed_object_metrics)
                if float(metrics["iou"]) < MASK_SEED_EXACT_IOU
            ]
            if roundtrip_policy == "overlap-aware" and len(expected_seed_masks) > 1:
                stacked_expected = np.stack(expected_seed_masks, axis=0)
                coverage_count = stacked_expected.sum(axis=0)
                seed_shared_domain = coverage_count > 1
                roundtrip_expected_masks = tuple(
                    expected & (coverage_count == 1) for expected in expected_seed_masks
                )
            else:
                seed_shared_domain = np.zeros_like(expected_seed_masks[0], dtype=bool)
                roundtrip_expected_masks = expected_seed_masks
            seed_object_shared_domains = tuple(
                expected & seed_shared_domain for expected in expected_seed_masks
            )
            seed_roundtrip_object_audit = tuple(
                {
                    "object_id": expected_ids[index],
                    "expected_pixels": int(np.count_nonzero(expected)),
                    "shared_pixels": int(np.count_nonzero(expected & ~representable)),
                    "exclusive_pixels": int(np.count_nonzero(representable)),
                    "exclusive_fraction": float(
                        np.count_nonzero(representable) / np.count_nonzero(expected)
                    ),
                    "raw_metrics": seed_object_metrics[index],
                    "comparison_metrics": mask_metrics(representable, actual),
                    "exact_comparison_match": bool(np.array_equal(representable, actual)),
                }
                for index, (expected, representable, actual) in enumerate(
                    zip(expected_seed_masks, roundtrip_expected_masks, seeded_arrays)
                )
            )
            insufficient_exclusive = [
                audit
                for audit in seed_roundtrip_object_audit
                if int(audit["exclusive_pixels"]) < 1
                or float(audit["exclusive_fraction"])
                < MASK_SEED_MIN_EXCLUSIVE_FRACTION
            ]
            if insufficient_exclusive:
                raise RuntimeError(
                    "overlapping session seed masks leave insufficient exclusive support "
                    f"for stable object identity (minimum fraction "
                    f"{MASK_SEED_MIN_EXCLUSIVE_FRACTION}); run conflicting lineages "
                    f"in separate tracker sessions: {insufficient_exclusive}"
                )
            failed_roundtrip = [
                audit
                for audit in seed_roundtrip_object_audit
                if not bool(audit["exact_comparison_match"])
            ]
            if failed_roundtrip:
                raise RuntimeError(
                    "private mask seed materially changed object mask(s) outside the "
                    f"pinned overlap-suppression contract: {failed_roundtrip}"
                )
            seeded_mask = seeded_masks.any(dim=0)
            seeded_np = np.logical_or.reduce(seeded_arrays)
            seed_metrics = mask_metrics(ground_truth, seeded_np)
            roundtrip_expected_union = np.logical_or.reduce(roundtrip_expected_masks)
            if np.array_equal(roundtrip_expected_union, ground_truth):
                seed_roundtrip_union_metrics = seed_metrics.copy()
            else:
                seed_roundtrip_union_metrics = mask_metrics(roundtrip_expected_union, seeded_np)
            if not bool(np.array_equal(roundtrip_expected_union, seeded_np)):
                raise RuntimeError(
                    "private mask seed materially changed the representable anchor union "
                    f"outside the pinned overlap-suppression contract: "
                    f"{seed_roundtrip_union_metrics}"
                )
            if object_masks is None:
                cache = getattr(model, "_cache_frame_outputs", None)
                if not callable(cache):
                    raise RuntimeError("pinned SAM model exposes no frame-cache boundary")
                cache(inference_state, local_prompt, {0: seeded_mask})

        if propagation_mode == "merged":
            stream = measured.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "both",
                    "start_frame_index": local_prompt,
                    "max_frame_num_to_track": int(session.frame_count),
                    "output_prob_thresh": float(conf),
                }
            )
            for response in stream:
                if not isinstance(response, Mapping):
                    raise RuntimeError("mask-seed propagation yielded a non-mapping response")
                local_frame = int(response.get("frame_index", -1))
                if not 0 <= local_frame < session.frame_count or local_frame in seen:
                    raise RuntimeError(
                        f"mask-seed propagation yielded invalid frame {local_frame}"
                    )
                seen.add(local_frame)
                outputs = response.get("outputs")
                if not isinstance(outputs, Mapping):
                    raise RuntimeError("mask-seed propagation response has no outputs")
                normalized = normalize_video_frame_output(
                    outputs,
                    sequence_id=str(session.sequence_id),
                    session_index=int(session.session_index),
                    global_frame_index=int(session.frame_start) + local_frame,
                    # A mask-seeded high-level run is propagation_partial: it
                    # performs no detector admission and upstream therefore
                    # emits no mandatory Multiplex drop statistics.  The
                    # normalizer still validates and rejects any nonzero stats
                    # that are present.
                    require_drop_stats=False,
                )
                for item in normalized:
                    if item.object_id == 0:
                        publish_prediction(item)
        elif propagation_mode == "tracker-only":
            preflight = getattr(tracker, "propagate_in_video_preflight", None)
            propagate = getattr(tracker, "propagate_in_video", None)
            if not callable(preflight) or not callable(propagate):
                raise RuntimeError("pinned tracker exposes no direct propagation boundary")
            with host_timings.measure("propagation_preflight"):
                preflight(tracker_state, run_mem_encoder=True)
            prepare_features = getattr(model, "_prepare_backbone_feats", None)
            if not callable(prepare_features):
                raise RuntimeError("pinned SAM model exposes no shared feature bridge")
            # The prompt must be model-visited exactly once so its propagated
            # mask can be audited.  In a two-leg run the forward leg owns it;
            # in a backward-only run the backward leg must own it instead.
            all_orders = (
                ("forward", False, range(local_prompt, int(session.frame_count))),
                (
                    "backward",
                    True,
                    range(
                        local_prompt if direction == "backward" else local_prompt - 1,
                        -1,
                        -1,
                    ),
                ),
            )
            orders = tuple(
                item
                for item in all_orders
                if direction == "both" or item[0] == direction
            )
            # With no per-frame host decision, a frame's score/mask transfer is
            # finished after up to _DEFERRED_FRAME_DEPTH later frames are queued.
            # Trailing None markers drain the remaining frames in order through
            # the unchanged observation code below.
            drain_markers = (None,) * _DEFERRED_FRAME_DEPTH
            for propagation_leg, reverse, order in orders:
                # The prompt never contributes to an empty streak. Keep the
                # check when the threshold can be reached, including on the
                # final frame where it still produces a termination receipt.
                non_prompt_count = len(order) - int(local_prompt in order)
                leg_empty_frame_limit = resolved_empty_frame_limit
                if leg_empty_frame_limit is not None and leg_empty_frame_limit > non_prompt_count:
                    leg_empty_frame_limit = None
                deferred_transfers = None
                consecutive_empty = 0
                empty_streak_start = None
                for requested_frame in (*order, *drain_markers):
                    if requested_frame is None:
                        if not deferred_transfers:
                            continue
                        pending_transfer = deferred_transfers.popleft()
                        local_frame = pending_transfer.local_frame
                        tracker_scores, frame_masks = pending_transfer.finish(
                            expected_count=len(expected_ids), host_timings=host_timings)
                        pending_transfer = None
                    else:
                        with torch.inference_mode():
                            with host_timings.measure("frame_feature_prepare"):
                                prepare_tracker_frame_features(
                                    model, inference_state, requested_frame, reverse=reverse,
                                    **feature_options,
                                )
                            feature = inference_state["feature_cache"].get(requested_frame)
                            if feature is None:
                                raise RuntimeError(
                                    f"shared SAM feature was not cached for frame {requested_frame}"
                                )
                            tracker_state["cached_features"] = {requested_frame: feature}
                            with host_timings.measure("frame_propagation"):
                                one_frame = propagate(
                                    tracker_state,
                                    start_frame_idx=requested_frame,
                                    max_frame_num_to_track=0,
                                    reverse=reverse,
                                    tqdm_disable=True,
                                    run_mem_encoder=True,
                                )
                                outputs = tuple(one_frame)
                        if len(outputs) != 1:
                            raise RuntimeError(
                                f"tracker-only one-frame bridge returned {len(outputs)} frames"
                            )
                        local_frame, object_ids, _low_res, video_masks, _scores = outputs[0]
                        local_frame = int(local_frame)
                        if local_frame != requested_frame or local_frame in seen:
                            raise RuntimeError(
                                f"tracker-only propagation yielded invalid frame {local_frame}"
                            )
                        seen.add(local_frame)
                        ids = tuple(int(value) for value in object_ids)
                        if (
                            ids != expected_ids
                            or video_masks is None
                            or len(video_masks) < len(expected_ids)
                        ):
                            raise RuntimeError(
                                "tracker-only propagation returned "
                                f"ids={ids}, masks={getattr(video_masks, 'shape', None)}"
                            )
                        if deferred_transfers is None and _defer_frame_transfers(
                                _scores, video_masks, empty_frame_limit=leg_empty_frame_limit,
                                torch_module=torch):
                            deferred_transfers = deque()
                        if deferred_transfers is not None:
                            with host_timings.measure("frame_score_d2h"):
                                deferred_transfers.append(_DeferredFrameTransfer(
                                    local_frame, _scores, video_masks,
                                    expected_count=len(expected_ids), torch_module=torch))
                            one_frame = outputs = _low_res = video_masks = _scores = None
                            if len(deferred_transfers) <= _DEFERRED_FRAME_DEPTH:
                                continue
                            pending_transfer = deferred_transfers.popleft()
                            local_frame = pending_transfer.local_frame
                            tracker_scores, frame_masks = pending_transfer.finish(
                                expected_count=len(expected_ids), host_timings=host_timings)
                            pending_transfer = None
                        else:
                            with host_timings.measure("frame_score_d2h"):
                                tracker_scores = _sigmoid_tracker_score_logits(
                                    _scores,
                                    expected_count=len(expected_ids),
                                    torch_module=torch,
                                )
                            with host_timings.measure("frame_mask_d2h"):
                                frame_masks = _binary_mask_batch_to_host(
                                    video_masks, expected_count=len(expected_ids),
                                )
                    with host_timings.measure("frame_observation"):
                        removed_ids = tuple(
                            object_id
                            for object_id, tracker_score in zip(expected_ids, tracker_scores)
                            if tracker_score is None
                        )
                        if removed_ids:
                            removed_object_observations.append(
                                {
                                    "frame_index": int(session.frame_start) + local_frame,
                                    "object_ids": removed_ids,
                                    "source_value": float(_REMOVED_OBJECT_SCORE_LOGIT),
                                    "disposition": "filtered_bookkeeping_state",
                                }
                            )
                        for object_id, binary, tracker_score in zip(
                            expected_ids, frame_masks, tracker_scores
                        ):
                            if raw_requested:
                                if tuple(binary.shape) != raw_shape:
                                    raise RuntimeError(
                                        f"raw tracker mask geometry {binary.shape} != {raw_shape}"
                                    )
                                # The published LTA path owns a separate array so a
                                # consumer cannot alter its integrity diagnostics.
                                raw_binary = binary.copy()
                                raw_binary.setflags(write=False)
                                observation = SamRawFrameObservation(
                                    sequence_id=str(session.sequence_id),
                                    session_index=int(session.session_index),
                                    frame_index=int(session.frame_start) + local_frame,
                                    object_id=int(object_id),
                                    binary_mask=raw_binary,
                                    frame_tracker_score=tracker_score,
                                    status=("removed" if tracker_score is None else "observed"),
                                )
                                raw_observation_count += 1
                                if retain_raw_observations:
                                    raw_observations.append(observation)
                                if raw_observation_callback is not None:
                                    with host_timings.measure("raw_callback"):
                                        raw_observation_callback(observation)
                                    raw_callback_count += 1
                            if tracker_score is None:
                                continue
                            if tracker_score < confidence_threshold:
                                below_confidence_observation_count += 1
                                continue
                            publish_prediction(
                                SamFramePrediction(
                                    sequence_id=str(session.sequence_id),
                                    session_index=int(session.session_index),
                                    frame_index=int(session.frame_start) + local_frame,
                                    object_id=object_id,
                                    initial_detection_score=1.0,
                                    frame_tracker_score=tracker_score,
                                    binary_mask=binary,
                                )
                            )
                    # The authoritative prompt is visited in the forward leg so
                    # its identity can be audited, but it never contributes to
                    # an empty-propagation streak.
                    if (
                        leg_empty_frame_limit is not None
                        and local_frame != local_prompt
                    ):
                        all_objects_empty = not any(
                            tracker_score is not None
                            and tracker_score >= confidence_threshold
                            and bool(mask.any())
                            for mask, tracker_score in zip(frame_masks, tracker_scores)
                        )
                        if all_objects_empty:
                            if consecutive_empty == 0:
                                empty_streak_start = local_frame
                            consecutive_empty += 1
                        else:
                            consecutive_empty = 0
                            empty_streak_start = None
                        if consecutive_empty >= leg_empty_frame_limit:
                            if empty_streak_start is None:  # pragma: no cover - guarded above
                                raise RuntimeError("empty-frame streak has no start frame")
                            if reverse:
                                skipped_start, skipped_stop = 0, local_frame
                            else:
                                skipped_start = local_frame + 1
                                skipped_stop = int(session.frame_count)
                            skipped = set(range(skipped_start, skipped_stop))
                            if seen & skipped or policy_zero_frames & skipped:
                                raise RuntimeError(
                                    "empty-frame termination produced overlapping frame ownership"
                                )
                            policy_zero_frames.update(skipped)
                            streak_low = min(int(empty_streak_start), local_frame)
                            streak_high = max(int(empty_streak_start), local_frame) + 1
                            global_start = int(session.frame_start)
                            termination_receipts.append(
                                {
                                    "direction": propagation_leg,
                                    "reason": "consecutive_all_object_empty_masks",
                                    "empty_frame_limit": int(resolved_empty_frame_limit),
                                    "empty_definition": (
                                        "all expected object masks contain zero pixels after "
                                        "the tracker mask-logit > 0 threshold"
                                    ),
                                    "first_empty_frame_in_propagation_order": (
                                        global_start + int(empty_streak_start)
                                    ),
                                    "threshold_frame": global_start + local_frame,
                                    "empty_streak_frame_range": [
                                        global_start + streak_low,
                                        global_start + streak_high,
                                    ],
                                    "last_model_visited_frame": global_start + local_frame,
                                    "policy_zero_frame_range": [
                                        global_start + skipped_start,
                                        global_start + skipped_stop,
                                    ],
                                    "policy_zero_frame_count": len(skipped),
                                    "terminated_early": bool(skipped),
                                }
                            )
                            break
            # One batched re-read replaces the per-frame image-id syncs.
            verify_cached_frame_image_ids(inference_state)
        else:
            raise ValueError(f"unknown propagation_mode: {propagation_mode}")
        expected = (
            set(range(session.frame_count))
            if direction == "both"
            else (
                set(range(local_prompt, session.frame_count))
                if direction == "forward"
                else set(range(0, local_prompt + 1))
            )
        )
        overlap = seen & policy_zero_frames
        missing = expected - seen - policy_zero_frames
        extra = (seen | policy_zero_frames) - expected
        if overlap or missing or extra:
            raise RuntimeError(
                "mask-seed propagation did not partition model-visited and policy-zero frames; "
                f"missing={sorted(missing)}, overlap={sorted(overlap)}, extra={sorted(extra)}"
            )
    except BaseException as exc:
        active_error = exc
        predictions.clear()
        raw_observations.clear()
        anchor_masks_by_object.clear()
        raise
    finally:
        deferred_transfers = None
        if isinstance(inference_state, dict):
            tracker_feature_preparation = dict(
                inference_state.get(TRACKER_FEATURE_AUDIT_KEY, {})
            )
        cleanup_errors: list[tuple[str, Exception]] = []
        close_response = None
        close_completed = False
        close_stream = getattr(stream, "close", None)
        iterator_settled = True if stream is None else None
        if callable(close_stream):
            try:
                with host_timings.measure("iterator_close"):
                    close_stream()
                iterator_settled = True
            except Exception as exc:
                cleanup_errors.append(("propagation iterator", exc))
        try:
            with host_timings.measure("close_session"), host_timings.close_gc():
                close_response = measured.handle_request({"type": "close_session", "session_id": session_id})
            close_completed = True
        except Exception as exc:
            cleanup_errors.append(("close_session", exc))
        try:
            if isinstance(tracker_state, dict):
                tracker_state.clear()
        except Exception as exc:
            cleanup_errors.append(("private tracker-state clear", exc))
        live_registry = getattr(raw_predictor, "_all_inference_states", None)
        session_retirement = dict(
            schema="xta.sam_session_retirement/1", session_id=session_id,
            close_call_completed=close_completed,
            propagation_iterator_settled=iterator_settled,
            session_registry_removed=(session_id not in live_registry
                                      if isinstance(live_registry, Mapping) else None),
            inference_state_cleared=(not inference_state if isinstance(inference_state, dict) else None),
            private_tracker_state_cleared=(not tracker_state if isinstance(tracker_state, dict) else None),
        )
        # Custom predictors can close successfully without the pinned ownership protocol.
        pinned_close = (isinstance(close_response, Mapping)
                        and type(close_response.get("is_success")) is bool)
        checks = [session_retirement[key] for key in (
            "close_call_completed", "propagation_iterator_settled", "session_registry_removed",
            "inference_state_cleared", "private_tracker_state_cleared")]
        if pinned_close:
            checks.append(close_response["is_success"])
        session_retirement["verified"] = (
            None if not pinned_close else False if any(value is False for value in checks)
            else None if any(value is None for value in checks) else True
        )
        feature = None
        video_masks = None
        mask_tensor = None
        seeded_masks = None
        seeded_mask = None
        one_frame = None
        outputs = None
        _low_res = None
        _scores = None
        tracker_state = None
        inference_state = None
        if active_error is not None:
            add_note = getattr(active_error, "add_note", None)
            if callable(add_note):
                for boundary, cleanup_error in cleanup_errors:
                    add_note(
                        f"SAM {boundary} also failed while handling the primary error: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
        elif cleanup_errors:
            boundary, cleanup_error = cleanup_errors[0]
            add_note = getattr(cleanup_error, "add_note", None)
            if callable(add_note):
                for secondary_boundary, secondary_error in cleanup_errors[1:]:
                    add_note(
                        f"SAM {secondary_boundary} also failed during cleanup: "
                        f"{type(secondary_error).__name__}: {secondary_error}"
                    )
            raise cleanup_error

    with host_timings.measure("anchor_diagnostics"):
        anchor_iou = None
        anchor_object_metrics = None
        anchor_integrity_object_metrics = None
        anchor_integrity_union_metrics = None
        anchor_ids = tuple(sorted(anchor_masks_by_object))
        if anchor_ids == expected_ids:
            anchor_masks = tuple(
                anchor_masks_by_object[object_id] for object_id in expected_ids
            )
            anchor_union = np.logical_or.reduce(anchor_masks)
            anchor_iou = mask_metrics(ground_truth, anchor_union)["iou"]
            anchor_object_metrics = tuple(
                mask_metrics(expected_mask, actual_mask)
                for expected_mask, actual_mask in zip(expected_seed_masks, anchor_masks)
            )
            anchor_integrity_masks = tuple(
                np.asarray(actual_mask, dtype=bool) & ~object_shared_domain
                for actual_mask, object_shared_domain in zip(
                    anchor_masks,
                    seed_object_shared_domains,
                )
            )
            anchor_integrity_object_metrics = tuple(
                mask_metrics(expected_mask, actual_mask)
                for expected_mask, actual_mask in zip(
                    roundtrip_expected_masks,
                    anchor_integrity_masks,
                )
            )
            anchor_integrity_union_metrics = mask_metrics(
                np.logical_or.reduce(roundtrip_expected_masks),
                np.logical_or.reduce(anchor_integrity_masks),
            )
        passed = (
            anchor_integrity_union_metrics is not None
            and float(anchor_integrity_union_metrics["iou"]) >= MASK_SEED_ANCHOR_IOU
            and anchor_integrity_object_metrics is not None
            and all(
                float(metrics["iou"]) >= MASK_SEED_ANCHOR_IOU
                for metrics in anchor_integrity_object_metrics
            )
        )
        active_frames = sorted(active_frame_values)
        non_anchor_active_frames = [
            frame_index for frame_index in active_frames if frame_index != int(prompt_frame)
        ]
        anchor_integrity_passed = bool(passed)
        diagnostic_propagation_gate_passed = bool(
            anchor_integrity_passed and non_anchor_active_frames
        )
    return {
        "session_retirement": session_retirement,
        "session_host_timings": host_timings.receipt(),
        # Includes SDK input loading and session-state allocation, not pure CPU or H2D time.
        "sdk_session_init_seconds": sdk_session_init_seconds,
        "strategy": "private_mask_seed" if object_masks is None else "private_multi_mask_seed",
        "initial_clicks": () if seed is None else (seed,),
        "final_clicks": () if seed is None else (seed,),
        "iterations": (
            {
                "round": 0,
                "new_clicks": [] if seed is None else [asdict(seed)],
                "click_count": 0 if seed is None else 1,
                "metrics": seed_metrics,
                "preview_active": True,
                "mask": seeded_np,
            },
        ),
        "stop_reason": "authoritative_mask_seed",
        "final_metrics": seed_metrics,
        "best_metrics": seed_metrics,
        "best_round": 0,
        "best_click_count": 0 if seed is None else 1,
        # ``success`` remains only as the compatibility input consumed by the
        # shared diagnostic artifact writer.  It means the explicitly named
        # activity gate below, never label quality or publication acceptance.
        "success": diagnostic_propagation_gate_passed,
        "success_definition": (
            "diagnostic propagation gate only: anchor integrity plus at least one "
            "non-anchor active frame; not a quality or publication claim"
        ),
        "anchor_integrity_passed": anchor_integrity_passed,
        "anchor_integrity_policy": roundtrip_policy,
        "anchor_integrity_minimum_iou": MASK_SEED_ANCHOR_IOU,
        "diagnostic_propagation_gate_passed": diagnostic_propagation_gate_passed,
        "non_anchor_active_frames": non_anchor_active_frames,
        "drop_stats_applicable": False,
        "propagated_revision": {
            "selection": "authoritative_mask_seed",
            "round": 0,
            "click_count": 0 if seed is None else 1,
            "equals_best": True,
        },
        "propagation": tuple(
            sorted(predictions, key=lambda item: (item.frame_index, item.object_id))
        ),
        "propagation_prediction_count": prediction_count,
        "propagation_predictions_retained": retain_predictions,
        "propagation_callback_prediction_count": callback_prediction_count,
        "raw_observations": tuple(sorted(
            raw_observations, key=lambda item: (item.frame_index, item.object_id)
        )),
        "raw_observation_count": raw_observation_count,
        "raw_observation_callback_count": raw_callback_count,
        "raw_observations_retained": retain_raw_observations,
        "raw_observation_boundary": (
            "tracker video mask-logit > 0 before score filtering, clipping, or cleanup"
            if raw_requested else None
        ),
        "raw_observation_complete": (
            bool(not policy_zero_frames and raw_observation_count == len(expected) * len(expected_ids))
            if raw_requested else None
        ),
        "propagation_response_count": len(seen),
        "model_visited_frame_ranges": _global_half_open_ranges(
            seen, frame_start=int(session.frame_start)
        ),
        "policy_zero_frame_ranges": _global_half_open_ranges(
            policy_zero_frames, frame_start=int(session.frame_start)
        ),
        "policy_zero_frame_count": len(policy_zero_frames),
        "empty_frame_limit": resolved_empty_frame_limit,
        "empty_frame_termination_receipts": tuple(termination_receipts),
        "propagation_active_frames": active_frames,
        "anchor_preview_propagation_iou": anchor_iou,
        "anchor_propagation_object_metrics": anchor_object_metrics,
        "anchor_integrity_object_metrics": anchor_integrity_object_metrics,
        "anchor_integrity_union_metrics": anchor_integrity_union_metrics,
        "anchor_expected_object_ids": expected_ids,
        "anchor_returned_object_ids": anchor_ids,
        "propagation_mode": str(propagation_mode),
        "propagation_direction": direction,
        "tracker_feature_preparation": tracker_feature_preparation,
        "frame_tracker_score_semantics": {
            "source": (
                "tracker.propagate_in_video fifth return value: object_score_logits"
                if propagation_mode == "tracker-only"
                else None
            ),
            "source_representation": (
                "logit" if propagation_mode == "tracker-only" else None
            ),
            "stored_representation": (
                "sigmoid_probability" if propagation_mode == "tracker-only" else None
            ),
            "raw_logits_persisted": False,
            "removed_object_sentinel": (
                float(_REMOVED_OBJECT_SCORE_LOGIT)
                if propagation_mode == "tracker-only"
                else None
            ),
            "removed_object_sentinel_disposition": (
                "filtered_bookkeeping_state"
                if propagation_mode == "tracker-only"
                else None
            ),
        },
        "tracker_confidence_filter": {
            "applied": propagation_mode == "tracker-only",
            "threshold": confidence_threshold if propagation_mode == "tracker-only" else None,
            "comparison": (
                "sigmoid(object_score_logits) >= threshold"
                if propagation_mode == "tracker-only"
                else None
            ),
            "below_threshold_object_observation_count": (
                below_confidence_observation_count
                if propagation_mode == "tracker-only"
                else 0
            ),
            "below_threshold_disposition": (
                "not_published_and_inactive_for_empty_frame_policy"
                if propagation_mode == "tracker-only"
                else None
            ),
            "authoritative_prompt_policy": (
                "production wrapper reinjects the filled hard-positive mask independently"
                if propagation_mode == "tracker-only"
                else None
            ),
        },
        "removed_object_observations": tuple(removed_object_observations),
        "seeded_object_count": len(expected_ids),
        "seed_object_metrics": seed_object_metrics,
        "seed_roundtrip_policy": roundtrip_policy,
        "seed_roundtrip_minimum_exclusive_fraction": (
            MASK_SEED_MIN_EXCLUSIVE_FRACTION
            if roundtrip_policy == "overlap-aware"
            else 1.0
        ),
        "seed_roundtrip_object_audit": seed_roundtrip_object_audit,
        "seed_roundtrip_union_metrics": seed_roundtrip_union_metrics,
        "seed_roundtrip_passed": True,
        "seed_roundtrip_exact": not bool(changed),
        "seed_roundtrip_changed_object_ids": tuple(
            expected_ids[index] for index in changed
        ),
    }

__all__ = (
    "MASK_SEED_ANCHOR_IOU",
    "MASK_SEED_EXACT_IOU",
    "MASK_SEED_MIN_EXCLUSIVE_FRACTION",
    "mask_metrics",
    "resolve_mask_seed_capacity",
    "run_mask_seed_session",
)
