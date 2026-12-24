"""Reusable batch-one YOLO preprocessing with exact OpenCV letterboxing.

The TensorRT engine remains FP16. Its exported ONNX input is float32, so this
module deliberately preserves float32 inputs rather than changing precision.
"""
from __future__ import annotations
import os
os.environ.setdefault('TRITON_CACHE_DIR', '/tmp/method_triton_cache')
import cv2
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _bgr_hwc_to_rgb_chw(src, dst, PIXELS: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = p < PIXELS
    b = tl.load(src + p * 3, valid, other=0).to(tl.float32)
    g = tl.load(src + p * 3 + 1, valid, other=0).to(tl.float32)
    r = tl.load(src + p * 3 + 2, valid, other=0).to(tl.float32)
    tl.store(dst + p, r * (1.0 / 255.0), valid)
    tl.store(dst + PIXELS + p, g * (1.0 / 255.0), valid)
    tl.store(dst + 2 * PIXELS + p, b * (1.0 / 255.0), valid)


class BufferedYOLOPreprocessor:
    """Fixed-size CPU resize plus one fused GPU color/layout/normalization pass.

    Buffers are single-flight and owned by this object; do not call concurrently.
    A copy-completion event protects the pinned host buffer from premature reuse.
    """
    def __init__(self, source_shape, target_size=1280, device='cuda:0'):
        self.source_shape = tuple(source_shape)
        if len(self.source_shape) != 3 or self.source_shape[2] != 3:
            raise ValueError('Expected a fixed HWC three-channel image')
        h, w = self.source_shape[:2]
        self.size = target_size
        scale = min(target_size / h, target_size / w)
        self.width, self.height = round(w * scale), round(h * scale)
        self.top = round((target_size - self.height) / 2 - .1)
        self.left = round((target_size - self.width) / 2 - .1)
        self.host = torch.empty((target_size, target_size, 3), dtype=torch.uint8, pin_memory=True)
        self.host_array = self.host.numpy()
        self.host_array.fill(114)
        self.destination = self.host_array[self.top:self.top+self.height, self.left:self.left+self.width]
        self.device_bytes = torch.empty(self.host.shape, dtype=torch.uint8, device=device)
        self.output = torch.empty((1, 3, target_size, target_size), dtype=torch.float32, device=device)
        self.copy_done = torch.cuda.Event()
        self.copy_pending = False

    def __call__(self, image):
        if image.shape != self.source_shape or image.dtype != np.uint8:
            raise ValueError('Source shape/dtype changed; construct a new preprocessor')
        if self.copy_pending:
            self.copy_done.synchronize()
        if image.shape[1::-1] == (self.width, self.height):
            np.copyto(self.destination, image)
        else:
            cv2.resize(image, (self.width, self.height), dst=self.destination, interpolation=cv2.INTER_LINEAR)
        self.device_bytes.copy_(self.host, non_blocking=True)
        self.copy_done.record(torch.cuda.current_stream(self.device_bytes.device))
        self.copy_pending = True
        pixels = self.size * self.size
        _bgr_hwc_to_rgb_chw[(triton.cdiv(pixels, 256),)](self.device_bytes, self.output, pixels, 256)
        return self.output
