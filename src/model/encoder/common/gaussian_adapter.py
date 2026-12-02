from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor, nn

from ....geometry.projection import get_world_rays
from ....misc.sh_rotation import rotate_sh
from .gaussians import build_covariance, precision_l_to_covariance


@dataclass
class Gaussians:
    means: Float[Tensor, "*batch 3"]
    covariances: Float[Tensor, "*batch 3 3"]
    scales: Float[Tensor, "*batch 3"]
    rotations: Float[Tensor, "*batch 4"]
    harmonics: Float[Tensor, "*batch 3 _"]
    beta: Float[Tensor, "*batch"]
    opacities: Float[Tensor, " *batch"]
    precision_l: Optional[Float[Tensor, "*batch 6"]] = None


@dataclass
class GaussianAdapterCfg:
    gaussian_scale_min: float
    gaussian_scale_max: float
    sh_degree: int
    unified_scale_fixed: bool = True
    fixed_scale_value: float = 0.75
    geometry_parameterization: Literal["scale_rotation", "precision_l"] = "scale_rotation"
    precision_l_diag_eps: float = 1e-4


class GaussianAdapter(nn.Module):
    cfg: GaussianAdapterCfg

    def __init__(self, cfg: GaussianAdapterCfg):
        super().__init__()
        self.cfg = cfg
        if self.cfg.sh_degree not in {0, 2, 3}:
            raise ValueError(
                f"Explicit beta migration only supports sh_degree in {{0, 2, 3}}, got {self.cfg.sh_degree}"
            )
        if self.cfg.geometry_parameterization not in {"scale_rotation", "precision_l"}:
            raise ValueError(
                "geometry_parameterization must be 'scale_rotation' or 'precision_l', "
                f"got {self.cfg.geometry_parameterization!r}"
            )

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

    def forward(
        self,
        extrinsics: Float[Tensor, "*#batch 4 4"],
        intrinsics: Float[Tensor, "*#batch 3 3"],
        coordinates: Float[Tensor, "*#batch 2"],
        depths: Float[Tensor, "*#batch"],
        opacities: Float[Tensor, "*#batch"],
        raw_gaussians: Float[Tensor, "*#batch _"],
        image_shape: tuple[int, int],
        eps: float = 1e-8,
        predict_scale: bool = False,
        scale_delta_max_log: float = 0.25,
        scale_delta_bound: bool = True,
    ) -> Gaussians:
        geometry, sh, beta = raw_gaussians.split((7, self.d_sh, 1), dim=-1)
        sh = torch.sigmoid(sh)
        beta = torch.sigmoid(beta).squeeze(-1)
        precision_l = None
        if self.cfg.geometry_parameterization == "precision_l":
            precision_l = geometry[..., :6]
            covariances = precision_l_to_covariance(
                precision_l,
                diag_eps=self.cfg.precision_l_diag_eps,
            )
            scales = precision_l.new_ones((*precision_l.shape[:-1], 3))
            rotations = precision_l.new_zeros((*precision_l.shape[:-1], 4))
            rotations[..., 3] = 1.0
        else:
            scales, rotations = geometry.split((3, 4), dim=-1)
            # Map scale features to valid scale range.
            if predict_scale:
                if scale_delta_bound:
                    scale_delta = torch.tanh(scales) * float(scale_delta_max_log)
                else:
                    scale_delta = scales
                scales = float(self.cfg.fixed_scale_value) * torch.exp(scale_delta)
            else:
                scale_min = self.cfg.gaussian_scale_min
                scale_max = self.cfg.gaussian_scale_max
                scales = scale_min + (scale_max - scale_min) * scales.sigmoid()

            # Normalize the quaternion features to yield a valid quaternion.
            rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
            covariances = build_covariance(scales, rotations)

        # Predict grayscale intensity SH once, then replicate across RGB for the kernel.
        sh = (sh * self.sh_mask).unsqueeze(-2).expand(*opacities.shape, 3, self.d_sh)

        # Compute Gaussian means.
        origins, directions = get_world_rays(coordinates, extrinsics, intrinsics)
        means = origins + directions * depths[..., None]

        return Gaussians(
            means=means,
            covariances=covariances,
            # harmonics=rotate_sh(sh, c2w_rotations[..., None, :, :]),
            harmonics=sh,
            beta=beta,
            opacities=opacities,
            # Note: These aren't yet rotated into world space, but they're only used for
            # exporting Gaussians to ply files. This needs to be fixed...
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
            precision_l=precision_l,
        )

    def get_scale_multiplier(
        self,
        intrinsics: Float[Tensor, "*#batch 3 3"],
        pixel_size: Float[Tensor, "*#batch 2"],
        multiplier: float = 0.1,
    ) -> Float[Tensor, " *batch"]:
        xy_multipliers = multiplier * einsum(
            intrinsics[..., :2, :2].inverse(),
            pixel_size,
            "... i j, j -> ... i",
        )
        return xy_multipliers.sum(dim=-1)

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        return 8 + self.d_sh


class UnifiedGaussianAdapter(GaussianAdapter):
    def forward(
        self,
        means: Float[Tensor, "*#batch 3"],
        depths: Float[Tensor, "*#batch"],
        opacities: Float[Tensor, "*#batch"],
        raw_gaussians: Float[Tensor, "*#batch _"],
        eps: float = 1e-8,
        intrinsics: Optional[Float[Tensor, "*#batch 3 3"]] = None,
        coordinates: Optional[Float[Tensor, "*#batch 2"]] = None,
        predict_scale: bool = False,
        scale_delta_max_log: float = 0.25,
        scale_delta_bound: bool = True,
    ) -> Gaussians:
        geometry, sh, beta = raw_gaussians.split((7, self.d_sh, 1), dim=-1)
        sh = torch.sigmoid(sh)
        beta = torch.sigmoid(beta).squeeze(-1)
        precision_l = None

        if self.cfg.geometry_parameterization == "precision_l":
            precision_l = geometry[..., :6]
            covariances = precision_l_to_covariance(
                precision_l,
                diag_eps=self.cfg.precision_l_diag_eps,
            )
            scales = precision_l.new_ones((*precision_l.shape[:-1], 3))
            rotations = precision_l.new_zeros((*precision_l.shape[:-1], 4))
            rotations[..., 3] = 1.0
        else:
            scales, rotations = geometry.split((3, 4), dim=-1)

            # scales =F.ssoftplus(scales)
            # scales = scales.clamp_max(5)
            # scales = 0.37 + 4.5 * torch.sigmoid(scales)
            # scale_min = 0.55
            # scales = scale_min + F.softplus(scales).clamp_max(5)
            if predict_scale:
                if scale_delta_bound:
                    scale_delta = torch.tanh(scales) * float(scale_delta_max_log)
                else:
                    scale_delta = scales
                scales = float(self.cfg.fixed_scale_value) * torch.exp(scale_delta)
            elif self.cfg.unified_scale_fixed:
                scales = self.cfg.fixed_scale_value * torch.ones_like(scales, device=scales.device)
            else:
                scale_min = self.cfg.gaussian_scale_min
                scale_max = self.cfg.gaussian_scale_max
                scales = scale_min + (scale_max - scale_min) * scales.sigmoid()

            # tag
            # rotations = torch.zeros_like(rotations)
            # rotations[..., 0] = 1.0
            # Normalize the quaternion features to yield a valid quaternion.
            rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
            covariances = build_covariance(scales, rotations)

        sh = (sh * self.sh_mask).unsqueeze(-2).expand(*opacities.shape, 3, self.d_sh)

        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=sh,
            beta=beta,
            opacities=opacities,
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
            precision_l=precision_l,
        )
