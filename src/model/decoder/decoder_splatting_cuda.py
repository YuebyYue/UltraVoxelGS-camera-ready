from dataclasses import dataclass
from typing import Literal, Optional

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor

from ...dataset import DatasetCfg
from ..types import Gaussians
from .cuda_splatting import DepthRenderingMode, render_cuda
from .decoder import Decoder, DecoderOutput


@dataclass
class DecoderSplattingCUDACfg:
    name: Literal["splatting_cuda"]
    background_color: list[float]
    make_scale_invariant: bool
    kernel_voxel_size: float = 0.00075
    kernel_fov: Optional[list[float]] = None
    render_equation: Literal[
        "current_attenuation",
        "hybrid_normalized_attenuation",
    ] = "current_attenuation"
    ultragauss_alpha_bg: float = 1.0e-6
    ultragauss_c_bg: float = 0.0


class DecoderSplattingCUDA(Decoder[DecoderSplattingCUDACfg]):
    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: DecoderSplattingCUDACfg,
    ) -> None:
        super().__init__(cfg)
        self.make_scale_invariant = cfg.make_scale_invariant
        self.kernel_voxel_size = cfg.kernel_voxel_size
        self.register_buffer(
            "background_color",
            torch.tensor(cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: Optional[DepthRenderingMode] = None,
        cam_rot_delta: Optional[Float[Tensor, "batch view 3"]] = None,
        cam_trans_delta: Optional[Float[Tensor, "batch view 3"]] = None,
        accumulation: bool = False,
    ) -> DecoderOutput:
        b, v, _, _ = extrinsics.shape
        
        # Convert to FP32 for CUDA rasterization (doesn't support FP16)
        extrinsics_fp32 = extrinsics.float()
        intrinsics_fp32 = intrinsics.float()
        near_fp32 = near.float()
        far_fp32 = far.float()
        
        # Check if gaussians are already multi-view flattened [B*V, G, ...] or single [B, G, ...]
        # If gaussians.means.shape[0] == b*v, they're already flattened (independent per view)
        # If gaussians.means.shape[0] == b, they need to be repeated (shared across views)
        is_already_flattened = (gaussians.means.shape[0] == b * v)
        
        if is_already_flattened:
            # Gaussians are already [B*V, G, ...] - independent per view, no repeat needed
            means = gaussians.means.float()
            covariances = gaussians.covariances.float()
            harmonics = gaussians.harmonics.float()
            beta = gaussians.beta.float()
            opacities = gaussians.opacities.float()
        else:
            # Gaussians are [B, G, ...] - shared across views, need to repeat
            means = repeat(gaussians.means.float(), "b g xyz -> (b v) g xyz", v=v)
            covariances = repeat(gaussians.covariances.float(), "b g i j -> (b v) g i j", v=v)
            harmonics = repeat(gaussians.harmonics.float(), "b g c d_sh -> (b v) g c d_sh", v=v)
            beta = repeat(gaussians.beta.float(), "b g -> (b v) g", v=v)
            opacities = repeat(gaussians.opacities.float(), "b g -> (b v) g", v=v)
        
        render_result = render_cuda(
            rearrange(extrinsics_fp32, "b v i j -> (b v) i j"),
            rearrange(intrinsics_fp32, "b v i j -> (b v) i j"),
            rearrange(near_fp32, "b v -> (b v)"),
            rearrange(far_fp32, "b v -> (b v)"),
            image_shape,
            repeat(self.background_color.float(), "c -> (b v) c", b=b, v=v),
            means,
            covariances,
            harmonics,
            beta,
            opacities,
            return_radii=True,
            scale_invariant=self.make_scale_invariant,
            kernel_voxel_size=self.kernel_voxel_size,
            kernel_fov=(tuple(self.cfg.kernel_fov) if self.cfg.kernel_fov is not None else None),
            render_equation=self.cfg.render_equation,
            ultragauss_alpha_bg=self.cfg.ultragauss_alpha_bg,
            ultragauss_c_bg=self.cfg.ultragauss_c_bg,
            cam_rot_delta=rearrange(cam_rot_delta, "b v i -> (b v) i") if cam_rot_delta is not None else None,
            cam_trans_delta=rearrange(cam_trans_delta, "b v i -> (b v) i") if cam_trans_delta is not None else None,
        )
        radii = render_result[-1]
        render_result = render_result[:-1]
        if len(render_result) == 6:
            color, accum, src_imgs, beta_map, masks, denom = render_result
        else:
            color, accum, src_imgs, beta_map, masks = render_result
            denom = None
        color = rearrange(color, "(b v) c h w -> b v c h w", b=b, v=v)
        beta_map = rearrange(beta_map, "(b v) h w -> b v h w", b=b, v=v)

        # The ultrasound rasterizer exposes the attenuation/beta map on its third output.
        # Keep the historical depth alias for compatibility while surfacing it explicitly.

        out = DecoderOutput(
            color=color,
            radii=rearrange(radii, "(b v) ... -> b v ...", b=b, v=v),
            beta=beta_map,
            accum=rearrange(accum, "1 (b v) h w -> b v h w", b=b, v=v),
            src_img=rearrange(src_imgs, "1 (b v) h w -> b v h w", b=b, v=v),
            depth=beta_map,
            masks=rearrange(masks, "1 (b v) h w -> b v h w", b=b, v=v),
            denom=(rearrange(denom, "1 (b v) h w -> b v h w", b=b, v=v)
                   if denom is not None else None),
        )

        return out
