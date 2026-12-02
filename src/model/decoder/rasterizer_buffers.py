"""Decode the full-resolution, 128-byte-aligned CUDA ImageState buffers."""

import torch
from torch import Tensor


def decode_image_state(buffer: Tensor, image_shape: tuple[int, int], include_denom=False):
    h, w = image_shape
    if h <= 0 or w <= 0:
        raise ValueError("Image dimensions must be positive")
    n = h * w
    aligned = lambda size: (size + 127) // 128 * 128
    sizes = [4*n, 4*n, 8*n, 4*n, 4*n]
    if include_denom:
        sizes.append(4*n)
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + aligned(size))
    raw = buffer.view(torch.uint8).reshape(-1)
    if raw.numel() < offsets[-1]:
        raise ValueError("CUDA ImageState buffer is smaller than its declared image layout")

    def read(index, dtype):
        start = offsets[index]
        return raw[start:start + 4*n].view(dtype).reshape(h, w)

    accumulation = read(0, torch.float32)
    mask = (read(1, torch.uint32).to(torch.int64) > 0).float()
    reflection = read(3, torch.float32)
    denominator = read(5, torch.float32) if include_denom else None
    return accumulation, reflection, mask, denominator
