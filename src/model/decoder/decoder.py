from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar, Optional

from jaxtyping import Float
from torch import Tensor, nn

from ..types import Gaussians

DepthRenderingMode = Literal[
    "depth",
    "log",
    "disparity",
    "relative_disparity",
]


@dataclass
class DecoderOutput:
    color: Float[Tensor, "batch view 3 height width"]
    radii: Optional[Tensor] = None
    beta: Optional[Float[Tensor, "batch view height width"]] = None
    # Auxiliary buffers retain the rasterizer's native spatial resolution.
    accum: Optional[Float[Tensor, "batch view buffer_height buffer_width"]] = None
    src_img: Optional[Float[Tensor, "batch view buffer_height buffer_width"]] = None
    depth: Optional[Float[Tensor, "batch view ... height width"]] = None
    masks: Optional[Float[Tensor, "batch view buffer_height buffer_width"]] = None
    denom: Optional[Float[Tensor, "batch view buffer_height buffer_width"]] = None


T = TypeVar("T")


class Decoder(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: Optional[DepthRenderingMode] = None,
    ) -> DecoderOutput:
        pass
