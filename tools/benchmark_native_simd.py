"""Measure local native SIMD tiers and verify their complete public outputs."""

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEED = 261202


@dataclass(frozen=True)
class Case:
    name: str
    input_shape: tuple[int, ...]
    run: Callable[[], object]
    prepare: Callable[[], None] | None = None


def build_cases(native):
    rng = np.random.default_rng(SEED)
    planes, height, width = 4, 256, 2048
    masks = rng.integers(0, 4, (planes, height, width), dtype=np.uint8)
    np.equal(masks, 0, out=masks)
    masks[:, 0, 0] = masks[:, -1, -1] = 1
    fields = np.tile([0, height, 0, width, 0], (planes, 1)).astype(np.int64)
    fields[:, 4] = np.count_nonzero(masks, axis=(1, 2))
    packed_plane = np.packbits(masks[0], axis=1, bitorder="little")
    packed_volume = np.empty(planes * packed_plane.size, np.uint8)
    unpacked_plane = np.empty_like(masks[0])
    template_scores = rng.integers(0, 256, masks.size, dtype=np.uint8)
    flat_scores = np.empty_like(template_scores)
    flat_masks = masks.ravel()

    source = rng.integers(0, 256, (2, height, width), dtype=np.uint8)
    rendered = np.empty_like(source[0])
    lo, hi = np.array([0], np.int64), np.array([1], np.int64)
    weights = np.array([.3275], np.float32)
    journal_scores = template_scores.reshape(masks.shape)[0]

    tile = 32
    group_shape = (5, 2, 128, 512)
    group_scores = rng.standard_normal(group_shape, dtype=np.float32)
    group_scores[:, 0, 0, 0] = (2**24, 1, -2**24, 1, 0)
    direct = rng.integers(0, 2, group_shape, dtype=np.uint8).view(bool)
    extrapolated = rng.integers(0, 2, group_shape, dtype=np.uint8).view(bool)
    active = rng.integers(0, 4, (5, 2, 128 // tile, 512 // tile), dtype=np.uint8) != 0
    active[:, 0, 0, 0] = True

    retina_height, retina_width = 64, 512
    prototypes = rng.standard_normal((32, retina_height, retina_width), dtype=np.float32)
    coefficients = rng.standard_normal((4, 32), dtype=np.float32)
    boxes = np.array([[0, 0, 512, 64], [24, 5, 489, 55], [59, 2, 505, 41], [9, 17, 414, 63]], np.float32)
    confidences = np.array([.35, .63, .81, .92], np.float32)

    def encode_dense():
        native.dense_mask_encode(masks, 0, fields, packed_volume)
        return packed_volume

    def unpack_plane():
        count = native.unpack_packed_plane_and_count(packed_plane, unpacked_plane)
        return unpacked_plane, count

    def mask_flat_scores():
        native.zero_unmasked_scores_flat(flat_masks, flat_scores, 0, flat_scores.size)
        return flat_scores

    def render_cartesian():
        native.render_cartesian_t_lerp_gray8(source, lo, hi, weights, 0, 0, rendered)
        return rendered

    def reduce_groups():
        return native.reconciliation_reduce_vote_groups(group_scores, direct, extrapolated, active, tile)

    return (
        Case("dense_mask_fields", masks.shape, lambda: native.dense_mask_fields(masks, 0, planes, 0)),
        Case("dense_mask_encode", masks.shape, encode_dense, lambda: packed_volume.fill(0xA5)),
        Case("unpack_packed_plane_and_count", unpacked_plane.shape, unpack_plane,
             lambda: unpacked_plane.fill(0xA5)),
        Case("zero_unmasked_scores_flat", masks.shape, mask_flat_scores,
             lambda: np.copyto(flat_scores, template_scores)),
        Case("render_cartesian_t_lerp_gray8", source.shape, render_cartesian, lambda: rendered.fill(0xA5)),
        Case("journal_encode_crop", masks[0].shape, lambda: native.journal_encode_crop(masks[0], journal_scores)),
        Case("reconciliation_reduce_vote_groups", group_shape, reduce_groups),
        Case("accumulate_retina_rois", prototypes.shape, lambda: native.accumulate_retina_rois(
            prototypes, coefficients, boxes, confidences, 0, 0, retina_height, retina_width,
            retina_height, retina_width, True,
        )),
    )


def fingerprint(value):
    if isinstance(value, tuple):
        return [fingerprint(part) for part in value]
    if isinstance(value, np.ndarray):
        raw = memoryview(np.ascontiguousarray(value)).cast("B")
        return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": raw.nbytes,
                "shape": list(value.shape), "dtype": value.dtype.str}
    if isinstance(value, bytes):
        return {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
    if value is None or isinstance(value, int):
        return value
    raise TypeError(f"Unexpected native output type {type(value)!r}")


def heatsoak(work, seconds):
    workers = min(4, os.cpu_count() or 1)
    start = time.perf_counter()
    deadline = start + seconds

    def warm_worker(_index):
        count = 0
        while time.perf_counter() < deadline:
            work()
            count += 1
        return count

    with ThreadPoolExecutor(max_workers=workers) as executor:
        iterations = list(executor.map(warm_worker, range(workers)))
    return {"threads": workers, "seconds": time.perf_counter() - start, "rounds_per_thread": iterations}


def measure_case(native, case, tiers, repetitions):
    by_tier = {tier: [] for tier in tiers}
    native._set_simd_test_tier("baseline")
    if case.prepare is not None:
        case.prepare()
    reference = fingerprint(case.run())

    orders = []
    for index in range(repetitions):
        shift = index % len(tiers)
        order = tiers[shift:] + tiers[:shift]
        if (index // len(tiers)) % 2:
            order = order[::-1]
        orders.append(order)
        for tier in order:
            native._set_simd_test_tier(tier)
            if case.prepare is not None:
                case.prepare()
            start = time.perf_counter_ns()
            result = case.run()
            elapsed = time.perf_counter_ns() - start
            actual = fingerprint(result)
            del result
            if actual != reference:
                raise RuntimeError(f"{case.name} output differs from baseline on {tier}, sample {index + 1}")
            by_tier[tier].append(elapsed)

    medians = {tier: median(samples) for tier, samples in by_tier.items()}
    return {
        "name": case.name,
        "input_shape": case.input_shape,
        "baseline_output": reference,
        "equal_output_for_every_sample": True,
        "tier_order": orders,
        "samples_ns": by_tier,
        "median_ns": medians,
        "speedup_vs_baseline": {tier: medians["baseline"] / value for tier, value in medians.items()},
        "speedup_vs_avx2": ({tier: medians["avx2"] / value for tier, value in medians.items()}
                            if "avx2" in medians else None),
    }


def processor_name():
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                label, sep, value = line.partition(":")
                if sep and label.strip() == "model name":
                    return value.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def run(args):
    sys.path.insert(0, str(ROOT))
    from tools.native_cpu_provenance import native_cpu_provenance
    from XTA.native_cpu import load_native_cpu

    native = load_native_cpu()
    cases = build_cases(native)
    provenance = native_cpu_provenance("_set_simd_test_tier", *(case.name for case in cases))
    tiers = tuple(provenance["simd_dispatch"]["available"])
    previous = native._set_simd_test_tier("auto")
    try:
        warm_case = next(case for case in cases if case.name == "reconciliation_reduce_vote_groups")
        warmup = heatsoak(warm_case.run, args.warmup_seconds)
        results = [measure_case(native, case, tiers, args.repetitions) for case in cases]
    finally:
        native._set_simd_test_tier(previous)

    report = {
        "scope": "Local, single-call CPU timings. Cluster throughput is unmeasured.",
        "native_cpu": provenance,
        "compiler": native.COMPILER,
        "fp_contract": native.FP_CONTRACT,
        "system": platform.platform(),
        "processor": processor_name(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "seed": SEED,
        "warmup_requested_seconds": args.warmup_seconds,
        "warmup": warmup,
        "repetitions_per_tier": args.repetitions,
        "cases": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "benchmark-results.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new evidence directory outside the checkout")
    parser.add_argument("--warmup-seconds", type=float, default=60.)
    parser.add_argument("--repetitions", type=int, default=12)
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.is_relative_to(ROOT):
        parser.error("--output-dir must be outside the source checkout")
    if (args.output_dir / "benchmark-results.json").exists():
        parser.error("--output-dir already contains benchmark results")
    if not math.isfinite(args.warmup_seconds) or args.warmup_seconds < 30:
        parser.error("--warmup-seconds must be finite and at least 30")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    run(args)


if __name__ == "__main__":
    main()
