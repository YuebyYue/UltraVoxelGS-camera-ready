"""Test byte offsets independently of the CUDA extension."""
import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "rasterizer_buffers", Path(__file__).resolve().parents[1] / "src/model/decoder/rasterizer_buffers.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _fixture(h, w, denom):
    n = h*w
    sizes = [4*n, 4*n, 8*n, 4*n, 4*n] + ([4*n] if denom else [])
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + ((size+127)//128)*128)
    buffer = torch.full((offsets[-1],), 255, dtype=torch.uint8)
    ramp = torch.arange(n, dtype=torch.float32).reshape(h, w)
    expected = [ramp/100, ramp+7, (ramp.remainder(3)>0).float(), ramp+20 if denom else None]
    counts = ramp.remainder(3).to(torch.uint32)
    for index, values in [(0,expected[0]),(1,counts),(3,expected[1])] + ([(5,expected[3])] if denom else []):
        buffer[offsets[index]:offsets[index]+4*n] = values.reshape(-1).view(torch.uint8)
    return buffer, expected


def test_full_resolution_and_alignment():
    for h,w in [(7,11),(160,88),(256,256),(512,512)]:
        for denom in [False,True]:
            buffer,expected = _fixture(h,w,denom)
            actual = module.decode_image_state(buffer,(h,w),denom)
            for a,b in zip(actual,expected):
                assert (a is None and b is None) or torch.equal(a,b)


def test_truncated_image_state_is_rejected():
    buffer,_ = _fixture(7,11,True)
    try:
        module.decode_image_state(buffer[:-1],(7,11),True)
    except ValueError:
        return
    raise AssertionError("Truncated buffer was accepted")
