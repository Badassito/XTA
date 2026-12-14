"""CUDA transport for a single ordered rank/score plane per sibling family."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .retina_cuda import _SOURCE

# A contested cell scans every selected box. Keep that search bounded and use
# the established disjoint-bin route for dense heads. No anchor is truncated.
_MAX_MERGED_ANCHORS = 64


@lru_cache(maxsize=16)
def supports_wide_codes(device):
    """Some Torch builds expose uint16 but lack its CUDA conversion kernels."""
    import torch

    if not hasattr(torch, 'uint16'):
        return False
    try:
        sample = torch.zeros(1, device=device, dtype=torch.uint16)
        host = (sample.float() + 356).to(torch.uint16).cpu().numpy()
    except (NotImplementedError, TypeError):
        return False
    except RuntimeError as exc:
        if 'not implemented' in str(exc).lower() and 'uint16' in str(exc).lower():
            return False
        raise
    return host.dtype == np.uint16 and host.item() == 356


_RANK_SOURCE = _SOURCE + r"""
template <typename H>
__device__ void select_ranks(const H* head, int anchors, const float* gates, int n,
                             int q0, int limit, int* indices, int* codes, int* hist) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= anchors) return;
    const float confidence = value(head, 4 * anchors + a);
    if (!(confidence >= gates[0])) return;
    int lo = 1, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (confidence >= gates[mid]) lo = mid + 1;
        else hi = mid;
    }
    // Histogram includes anchors with clipped-away boxes or empty logits.
    atomicAdd(hist + lo, 1);
    const int d = atomicAdd(hist, 1);
    if (d < limit) {
        indices[d] = a;
        const float clipped = fminf(1.f, fmaxf(0.f, confidence));
        codes[d] = q0 < 0 ? lo : lo + (int)__double2uint_rn((double)clipped * 255.0) - q0;
    }
}

#define SELECT(NAME, H) \
extern "C" __global__ void NAME(const H* head, int anchors, const float* gates, int n, \
    int q0, int limit, int* indices, int* codes, int* hist) { \
    select_ranks(head, anchors, gates, n, q0, limit, indices, codes, hist); \
}
SELECT(select_f16, half)
SELECT(select_f32, float)

#define ORDERED(NAME, H, P, C) \
extern "C" __global__ void NAME(const H* head, const P* proto, int anchors, int channels, \
    int proto_h, int proto_w, int ph, int pw, int py, int px, int ih, int iw, \
    const int* indices, const int* count, const int4* boxes, const int* owners, \
    C* ordered, const int* codes) { \
    decode_cells<true, C>(head, proto, anchors, channels, 5, proto_h, proto_w, ph, pw, py, px, \
                          ih, iw, indices, count, boxes, owners, nullptr, nullptr, ordered, codes); \
}
ORDERED(ordered_f16_f16_1, half, half, unsigned char)
ORDERED(ordered_f16_f32_1, half, float, unsigned char)
ORDERED(ordered_f32_f16_1, float, half, unsigned char)
ORDERED(ordered_f32_f32_1, float, float, unsigned char)
ORDERED(ordered_f16_f16_2, half, half, unsigned short)
ORDERED(ordered_f16_f32_2, half, float, unsigned short)
ORDERED(ordered_f32_f16_2, float, half, unsigned short)
ORDERED(ordered_f32_f32_2, float, float, unsigned short)
"""


@lru_cache(maxsize=16)
def rank_kernels(device_id):
    """Resolve both widths once. Only decline known pre-launch capability failures."""
    try:
        import cupy as cp
    except ImportError:
        return None

    tags = ('f16', 'f32')
    names = ['select_f16', 'select_f32', 'mark_f16', 'mark_f32']
    names.extend(f'ordered_{h}_{p}_{size}' for h in tags for p in tags for size in (1, 2))
    with cp.cuda.Device(device_id):
        try:
            module = cp.RawModule(code=_RANK_SOURCE, options=('--std=c++11',), name_expressions=names)
            return cp, {name: module.get_function(name) for name in names}
        except (cp.cuda.compiler.CompileException, cp.cuda.nvrtc.NVRTCError,
                ImportError, OSError, AttributeError, KeyError, ValueError) as exc:
            reason = exc
        except cp.cuda.driver.CUDADriverError as exc:
            # Driver module errors: bad image, no binary, bad/unsupported PTX,
            # invalid source or missing symbol. Never hide asynchronous device faults.
            if exc.status not in (200, 209, 218, 222, 300, 500):
                raise
            reason = exc
    print(f'CUDA rank decoder unavailable on device {device_id}, using sibling bins '
          f'({type(reason).__name__}: {str(reason)[:240]})', flush=True)
    return None


def decode_ranked_retina(head, proto, image_hw, proto_crop, gates, encoding, compiled):
    """Return (counts by highest passed gate, ordered pixels) or decline before output."""
    import torch
    from .cuda_backend import _cupy_external_stream

    device = head.device
    ih, iw = image_hw
    channels, proto_h, proto_w = map(int, proto.shape)
    anchors = int(head.shape[1])
    y, x = proto_crop
    ph, pw = y.stop - y.start, x.stop - x.start
    if (min(ih, iw, channels, ph, pw, anchors) <= 0 or
            max(head.numel(), proto.numel(), ih * iw) > np.iinfo(np.int32).max):
        return None
    code_dtype = torch.uint8 if encoding.width == 1 else torch.uint16
    htag = 'f16' if head.dtype == torch.float16 else 'f32'
    ptag = 'f16' if proto.dtype == torch.float16 else 'f32'
    cp, kernels = compiled
    limit = min(anchors, _MAX_MERGED_ANCHORS)
    head = head.contiguous()
    indices = torch.empty(limit, dtype=torch.int32, device=device)
    codes = torch.empty_like(indices)
    histogram = torch.zeros(gates.numel() + 1, dtype=torch.int32, device=device)
    # All borrowed inputs, temporaries, kernels and the native warp use the
    # caller's Torch stream. Handoff to the journal completes before slot reuse.
    stream = _cupy_external_stream(cp, torch.cuda.current_stream(device))
    i = np.int32
    def ptr(tensor):
        return np.uintp(tensor.data_ptr())
    with cp.cuda.Device(device.index):
        kernels['select_' + htag](
            ((anchors + 255) // 256,), (256,),
            (ptr(head), i(anchors), ptr(gates), i(gates.numel()), i(encoding.q0),
             i(limit), ptr(indices), ptr(codes), ptr(histogram)), stream=stream)
        total, *counts = histogram.cpu().tolist()
        if total > limit:
            return None
        if not total:
            return counts, None
        proto = proto.contiguous()
        boxes = torch.empty((total, 4), dtype=torch.int32, device=device)
        owners = torch.zeros((ph, pw), dtype=torch.int32, device=device)
        ordered = torch.zeros(image_hw, dtype=code_dtype, device=device)
        kernels['mark_' + htag](
            (total,), (128,),
            (ptr(head), i(anchors), ptr(indices), ptr(histogram), i(0), i(ph), i(pw),
             i(ih), i(iw), ptr(boxes), ptr(owners)), stream=stream)
        kernels[f'ordered_{htag}_{ptag}_{encoding.width}'](
            ((ph * pw + 127) // 128,), (128,),
            (ptr(head), ptr(proto), i(anchors), i(channels), i(proto_h), i(proto_w),
             i(ph), i(pw), i(y.start), i(x.start), i(ih), i(iw), ptr(indices),
             ptr(histogram), ptr(boxes), ptr(owners), ptr(ordered), ptr(codes)), stream=stream)
        return counts, ordered
