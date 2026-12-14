"""Lossless ordered codes shared by one-class YOLO sibling cutoffs."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True, eq=False)
class RankEncoding:
    thresholds: tuple[int, ...]
    q0: int
    width: int
    scores: np.ndarray | None


@lru_cache(maxsize=64)
def rank_encoding(cutoffs, has_scores):
    """Choose the width using the actual encoded gates, excluding the scalar floor.

    For each positive logit let k be the number of passed gates and q the
    observed score byte. Both are monotone in raw confidence, so any two
    distinct reachable (k, q) pairs have distinct, ordered sums. Code 0 is
    reserved for background, even when a passing score quantizes to 0.
    """
    if (not cutoffs or cutoffs != tuple(sorted(set(cutoffs)))
            or any(type(c) is not int or not 0 <= c <= 100 for c in cutoffs)):
        raise ValueError('Expected increasing cutoff hundredths in [0, 100]')
    levels = tuple(range(1, len(cutoffs) + 1))
    if not has_scores:
        return RankEncoding(levels, -1, 1, None)
    # Match the FP32 comparison gate and the CUDA double-precision multiply
    # with round-to-nearest-even. For example, the 0.90 gate gives 229.
    quantized = [round(float(np.float32(c / 100)) * 255) for c in cutoffs]
    q0 = quantized[0]
    thresholds = tuple(k + q - q0 for k, q in zip(levels, quantized))
    maximum = len(cutoffs) + 255 - q0
    codes = np.arange(maximum + 1)
    ranks = np.searchsorted(thresholds, codes, side='right')
    scores = (codes - ranks + q0).astype(np.uint8)
    scores[0] = 0
    scores.setflags(write=False)
    return RankEncoding(thresholds, q0, 1 if maximum <= 255 else 2, scores)


def rank_bounds(rows, columns, threshold):
    """Compute a tight native bbox from the maximum code on each axis."""
    y = np.flatnonzero(rows >= threshold)
    if not y.size:
        return (0, 0, 0, 0)
    x = np.flatnonzero(columns >= threshold)
    return int(y[0]), int(y[-1]) + 1, int(x[0]), int(x[-1]) + 1


def expand_rank_crop(plane, bbox, origin, encoding, level):
    """Return independent, compact arrays suitable for deferred journal writes."""
    y0, y1, x0, x1 = bbox
    y, x = origin
    codes = plane[y0-y:y1-y, x0-x:x1-x]
    mask = (codes >= encoding.thresholds[level]).view(np.uint8)
    scores = None
    if encoding.scores is not None:
        scores = encoding.scores[codes]
        np.multiply(scores, mask, out=scores)
    return mask, scores
