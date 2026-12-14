"""One-pass sibling ranks and disjoint candidate bins for one-class CUDA Retina."""
from __future__ import annotations

from functools import lru_cache
import os


@lru_cache(maxsize=32)
def _gates(cutoffs, device, pid):
    import torch

    return torch.tensor([cent / 100 for cent in cutoffs], dtype=torch.float32, device=device)


def _candidate_bins(head, cutoffs):
    """Pack accepted anchors in ascending score order, using the scalar CUDA >= gate."""
    import torch

    gates = _gates(cutoffs, head.device, os.getpid())
    scores = head[4].float()
    accepted = (scores >= gates[0]).nonzero(as_tuple=True)[0]
    if accepted.numel() == 0:
        return None, [0] * (len(cutoffs) + 1)
    sorted_scores, order = scores.index_select(0, accepted).sort()
    offsets = torch.searchsorted(sorted_scores, gates).tolist()
    offsets.append(accepted.numel())
    return head.index_select(1, accepted.index_select(0, order)), offsets


def _native_rank_crop(ordered, warp, shape, width):
    """Gather all cutoffs once and copy only the loosest nonzero rectangle."""
    import numpy as np
    from .sweep_rank_encoding import rank_bounds

    empty = np.empty((0, 0), dtype=np.uint8 if width == 1 else np.uint16)
    if ordered is None:
        return empty, empty.ravel(), empty.ravel(), (0, 0)
    import torch
    from .inference import _torch_warp_planes_to_native

    size, matrix = warp
    # The existing sampler converts to float32 before its nearest gather,
    # which represents every possible code (0..356) exactly.
    native, = _torch_warp_planes_to_native([ordered], matrix, size, *shape)
    maxima = torch.cat((native.amax(dim=1), native.amax(dim=0))).cpu().numpy()
    rows, columns = maxima[:shape[0]], maxima[shape[0]:]
    y0, y1, x0, x1 = rank_bounds(rows, columns, 1)
    if y1 <= y0:
        return empty, rows, columns, (0, 0)
    crop = native[y0:y1, x0:x1].to(ordered.dtype).cpu().numpy()
    return crop, rows, columns, (y0, x0)


def consume_sibling_ranks(sink, result_index, head, proto, image):
    """Try a single exact decode. A decline never commits a partial frame."""
    cutoffs = tuple(sink.cutoffs)
    warp = getattr(sink, 'rank_warp', None)
    if (len(cutoffs) <= 4 or warp is None or not getattr(head, 'is_cuda', False)
            or head.ndim != 2 or proto.ndim != 3 or head.shape[0] != 5 + proto.shape[0]
            or head.device != proto.device):
        return False
    import torch
    from . import inference
    from .sweep_rank_encoding import rank_encoding

    if (head.dtype not in (torch.float16, torch.float32)
            or proto.dtype not in (torch.float16, torch.float32)
            or (sink.has_scores and not inference.gpu_flatten_conf_tracking_enabled())):
        return False
    encoding = rank_encoding(cutoffs, sink.has_scores)
    from .sweep_rank_cuda import decode_ranked_retina, rank_kernels, supports_wide_codes

    image_hw = tuple(map(int, image.shape[-2:]))
    crop = inference._scale_masks_crop_slices_np(tuple(proto.shape[-2:]), image_hw)
    try:
        if encoding.width == 2 and not supports_wide_codes(head.device):
            return False
        compiled = rank_kernels(head.device.index)
        if compiled is None:
            return False
        gates = _gates(cutoffs, head.device, os.getpid())
        result = decode_ranked_retina(head, proto, image_hw, crop, gates, encoding, compiled)
        if result is None:
            sink.record_rank_decline()
            return False
        histogram, ordered = result
        packet = _native_rank_crop(ordered, warp, sink.shape, encoding.width)
    except (ImportError, torch.OutOfMemoryError):
        return False
    # Never retry a frame after any cutoff has reached the journal.
    sink.consume_ranked(result_index, encoding, histogram, *packet)
    return True


def consume_sibling_bins(sink, result_index, head, proto, image):
    """Consume exact sibling masks while this frame's raw prototypes are still resident.

    Decode every accepted instance in only one bin. Union and positive-score
    maxima commute across the independently decoded bins, even at overlapping
    box edges. Only the accumulated planes and the current bin are resident.
    """
    from . import inference

    cutoffs = tuple(sink.cutoffs)
    # At up to four siblings, the original direct decoder was faster than
    # binning the real 1024/2048 heads. Both routes consume the same forward.
    if (len(cutoffs) <= 4 or not getattr(head, 'is_cuda', False)
            or head.ndim != 2 or proto.ndim != 3 or head.shape[0] != 5 + proto.shape[0]):
        return False
    if consume_sibling_ranks(sink, result_index, head, proto, image):
        return True
    import torch

    try:
        packed, offsets = _candidate_bins(head, cutoffs)
    except torch.OutOfMemoryError:
        return False  # The existing per-cut decoder uses a different workspace.
    total = offsets[-1]
    bins = sum(lo != hi for lo, hi in zip(offsets, offsets[1:]))
    sink.record_proto_work(total, sum(total - lo for lo in offsets[:-1]), bins)
    union = scores = None
    payload = inference.GpuFlattenedRetinaPayload(union_gpu=None, conf_gpu=None, instance_count=0)
    proto = proto.contiguous()
    previous_cutoff = None
    for index in range(len(cutoffs)-1, -1, -1):
        cent = cutoffs[index]
        lo, hi = offsets[index:index+2]
        if hi > lo:
            # The caller consumes each output before reusing its live backend bindings.
            bin_payload = inference._build_direct_device_compacted_payload(
                packed[:, lo:hi], proto, image, cent / 100,
                own_inputs=False,
            )
            if bin_payload is None:
                sink.disable("CUDA retina decoding is unavailable for sibling cutoffs")
                return True
            bin_union, bin_scores = bin_payload.union_gpu, bin_payload.conf_gpu
            if union is None:
                union, scores = bin_union, bin_scores
            else:
                torch.maximum(union, bin_union, out=union)
                if scores is not None:
                    torch.maximum(scores, bin_scores, out=scores)
            payload = inference._direct_payload_from_planes(
                union, scores, count=total-lo, refs=(bin_payload,),
            )
            sink.record_detector_work(mask_decodes=1)
        elif (previous_cutoff is not None and hasattr(sink, 'consume_same_result')
              and sink.consume_same_result(result_index, cent, previous_cutoff)):
            previous_cutoff = cent
            continue
        sink.consume_result(result_index, cent, payload)
        previous_cutoff = cent
    return True
