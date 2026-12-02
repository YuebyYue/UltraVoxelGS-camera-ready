"""
Single-View NoPoSplat Encoder
Minimal invasive adaptation from EncoderNoPoSplat for single-view processing (view=1)
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn

from .backbone.croco.misc import transpose_to_landscape
from .heads import head_factory
from ...dataset.shims.bounds_shim import apply_bounds_shim
from ...dataset.shims.normalize_shim import apply_normalize_shim
from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.projection import sample_image_grid
from ..types import Gaussians
from .backbone import Backbone, BackboneCfg, get_backbone
from .common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg, UnifiedGaussianAdapter
from .encoder import Encoder
from .visualization.encoder_visualizer_epipolar_cfg import EncoderVisualizerEpipolarCfg


inf = float('inf')


@dataclass
class OpacityMappingCfg:
    initial: float
    final: float
    warm_up: int


@dataclass
class EncoderNoPoSplatSingleCfg:
    name: Literal["noposplat_single"]
    d_feature: int
    num_monocular_samples: int
    backbone: BackboneCfg
    visualizer: EncoderVisualizerEpipolarCfg
    gaussian_adapter: GaussianAdapterCfg
    apply_bounds_shim: bool
    opacity_mapping: OpacityMappingCfg
    predict_opacity: bool
    gaussians_per_pixel: int
    num_surfaces: int
    gs_params_head_type: str
    input_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    input_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    pretrained_weights: str = ""
    pose_free: bool = True
    is_pretraining: bool = False
    predict_center: bool = False
    center_offset_max_voxels: float = 0.25
    center_offset_bound: bool = True
    center_offset_zero_init: bool = True
    predict_scale: bool = False
    scale_delta_max_log: float = 0.25
    scale_delta_bound: bool = True
    scale_delta_zero_init: bool = True


def rearrange_head(feat, patch_size, H, W):
    B = feat.shape[0]
    feat = feat.transpose(-1, -2).view(B, -1, H // patch_size, W // patch_size)
    feat = F.pixel_shuffle(feat, patch_size)  # B,D,H,W
    feat = rearrange(feat, "b d h w -> b (h w) d")
    return feat


class EncoderNoPoSplatSingle(Encoder[EncoderNoPoSplatSingleCfg]):
    backbone: nn.Module
    gaussian_adapter: GaussianAdapter

    def __init__(self, cfg: EncoderNoPoSplatSingleCfg) -> None:
        super().__init__(cfg)

        self.backbone = get_backbone(cfg.backbone, 3)

        self.pose_free = cfg.pose_free
        if self.pose_free:
            self.gaussian_adapter = UnifiedGaussianAdapter(cfg.gaussian_adapter)
        else:
            self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)

        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.raw_gs_dim = 1 + self.gaussian_adapter.d_in  # 1 for opacity
        self.predict_center = bool(getattr(cfg, "predict_center", False))
        self.predict_scale = bool(getattr(cfg, "predict_scale", False))
        self.center_extra_dim = 3 if self.predict_center else 0

        self.gs_params_head_type = cfg.gs_params_head_type
        self.is_pretraining = getattr(cfg, 'is_pretraining', False)
        # Initialize heads based on mode
        if self.is_pretraining:
            self.set_pretraining_heads(cfg)
        else:
            self.set_gs_params_head(cfg, cfg.gs_params_head_type)

    def set_gs_params_head(self, cfg, head_type):
        if head_type == 'linear':
            # 检测是否为体素输入模式
            is_voxel_mode = getattr(cfg.backbone, 'patch_embed_cls', 'PatchEmbed') == 'PatchEmbedVoxel'

            if is_voxel_mode:
                # 体素模式：使用 LinearGSVoxel
                from .heads.linear_head import LinearGSVoxel
                self.gaussian_param_head = LinearGSVoxel(
                    gs_dim=self.raw_gs_dim,
                    embed_dim=self.backbone.dec_embed_dim,
                    voxel_per_patch=512,  # 8×8×8
                    extra_dim=self.center_extra_dim,
                    zero_init_extra=getattr(cfg, "center_offset_zero_init", True),
                    zero_init_base_indices=(1, 2, 3)
                    if self.predict_scale and getattr(cfg, "scale_delta_zero_init", True)
                    else (),
                )
            else:
                # 图像模式：使用标准 Linear head
                self.gaussian_param_head = nn.Sequential(
                    nn.ReLU(),
                    nn.Linear(
                        self.backbone.dec_embed_dim,
                        cfg.num_surfaces * self.patch_size ** 2 * self.raw_gs_dim,
                    ),
                )
        elif head_type == 'dpt':
            self.gaussian_param_head = head_factory(head_type, 'gs_params', self.backbone, has_conf=False, out_nchan=self.raw_gs_dim)
        else:
            raise NotImplementedError(f"unexpected {head_type=}")

    def set_pretraining_heads(self, cfg: EncoderNoPoSplatSingleCfg):
        """Initialize voxel reconstruction and coordinate prediction heads."""
        from .heads.voxel_recon_head import VoxelReconHead
        from .heads.linear_head import LinearVoxelCoords3D

        self.recon_head = VoxelReconHead(
            embed_dim=self.backbone.dec_embed_dim,
            voxel_per_patch=512,
            voxel_channels=4,
            loss_type='l2',
        )
        self.coords_head = LinearVoxelCoords3D(
            embed_dim=self.backbone.dec_embed_dim,
            patch_size=8,
        )
        self.gaussian_param_head = None

    def map_pdf_to_opacity(
        self,
        pdf: Float[Tensor, " *batch"],
        global_step: int,
    ) -> Float[Tensor, " *batch"]:
        # https://www.desmos.com/calculator/opvwti3ba9

        # Figure out the exponent.
        cfg = self.cfg.opacity_mapping
        x = cfg.initial + min(global_step / cfg.warm_up, 1) * (cfg.final - cfg.initial)
        exponent = 2**x

        # Map the probability density to an opacity.
        return 0.5 * (1 - (1 - pdf) ** exponent + pdf ** (1 / exponent))

    def forward(
        self,
        context: dict,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
    ) -> Gaussians:
        """
        Forward pass supporting both GS param generation and voxel reconstruction.

        In pretraining mode (is_pretraining=True):
        - Returns voxel reconstruction output and reconstruction loss
        - Expects context to contain: "voxels" (masked), "voxels_target" (original), "mask_indices"

        In normal mode (is_pretraining=False):
        - Returns Gaussians as usual
        - Expected context format unchanged
        """
        # ===== PRETRAINING MODE =====
        if self.is_pretraining:
            return self._forward_pretrain(context, global_step)

        # Gaussian prediction.
        return self._forward_gs(context, global_step, visualization_dump)

    def _forward_pretrain(self, context: dict, global_step: int = 0) -> dict:
        """Forward pass for multi-task MAE-style pretraining.

        **Multi-Task Learning**:
        1. Voxel Reconstruction: Reconstructs masked voxel features [gray, dir_x, dir_y, dir_z]
        2. 3D Coordinate Estimation: Predicts 3D positions aligned with coords_world

        Returns:
            dict with keys:
                'recon_output': reconstructed voxel values
                'recon_loss': voxel reconstruction loss (L2)
                'coords_pred': predicted 3D coordinates
                'coords_loss': coordinate estimation loss (L2 with coords_world)
                'total_loss': combined multi-task loss
        """
        device = context["voxels"].device

        # Encoder-decoder forward pass with masked voxels
        dec, _, shape, _ = self.backbone(context, return_views=False)

        voxels_target = context.get("voxels_target", None)
        coords_world = context.get("coords_world", None)  # [B, V, P, 8, 8, 8, 3] ground truth
        decoder_tokens = dec[-1]
        recon_output, recon_loss = self.recon_head(decoder_tokens, voxels_target)

        # Coordinate prediction uses the same voxel ordering as reconstruction.
        coords_loss = torch.tensor(0.0, device=device, requires_grad=True)
        coords_pred = None

        if hasattr(self, 'coords_head') and coords_world is not None:
            # Predict 3D coordinates from decoder tokens
            coords_pred = self.coords_head(dec)  # [B*V, P, 8, 8, 8, 3] (V flattened by backbone)

            # Align with ground truth coords_world shape
            # coords_world is [B, V, P, 8, 8, 8, 3], need to flatten V dimension to match decoder
            if coords_world.dim() == 7:  # [B, V, P, 8, 8, 8, 3]
                from einops import rearrange
                # Flatten V into B: [B, V, P, 8, 8, 8, 3] -> [B*V, P, 8, 8, 8, 3]
                coords_world_target = rearrange(coords_world, "b v p h w d c -> (b v) p h w d c")
            else:
                coords_world_target = coords_world  # [B, P, 8, 8, 8, 3]

            # Compute L2 loss between predicted and ground truth coordinates
            coords_loss = F.mse_loss(coords_pred, coords_world_target)

        # ===== Combine Losses =====
        coords_loss_weight = 0.2
        total_loss = recon_loss + coords_loss_weight * coords_loss

        # Return multi-task result
        result = {
            'recon_output': recon_output,
            'recon_loss': recon_loss,
            'coords_pred': coords_pred,
            'coords_loss': coords_loss,
            'total_loss': total_loss,  # Combined loss for backward
        }

        if "mask_indices" in context:
            result['mask_indices'] = context["mask_indices"]

        return result

    def _forward_gs(
        self,
        context: dict,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
    ) -> Gaussians:
        """Predict Gaussian parameters from the voxel context."""
        device = context["image"].device
        b, v, _, h, w = context["image"].shape
        bv = b * v  # 保存 flatten 后的 batch size

        # Encode the context images (single-view backbone returns single decoder output)
        # backbone 会自动 flatten V 到 B: [B, V, ...] -> [B*V, ...]
        dec, _, shape, _ = self.backbone(context, return_views=False)

        # 对于体素输入，从 decoder 输出推断实际补丁网格大小
        num_tokens = dec[-1].shape[1]
        is_voxel_input = False
        if shape is not None:
            shape_val = shape[0]
            if hasattr(shape_val, 'all'):
                is_voxel_input = (shape_val == 0).all()
            else:
                is_voxel_input = shape_val == 0

        if is_voxel_input:
            # 从 token 数推断出合理的 H, W
            sqrt_tokens = int(num_tokens ** 0.5)
            for nh in range(sqrt_tokens, 0, -1):
                if num_tokens % nh == 0:
                    nw = num_tokens // nh
                    break
            dpt_stride = 28  # stride_level * P_H (4 * 7 = 28)
            virtual_h = nh * dpt_stride
            virtual_w = nw * dpt_stride
            img_shape_for_dpt = [virtual_h, virtual_w]
        else:
            # Try to get shape from shape[0], handle both tensor and scalar cases
            try:
                img_shape_for_dpt = shape[0].cpu().tolist() if hasattr(shape[0], 'cpu') else list(shape[0])
            except (AttributeError, TypeError):
                img_shape_for_dpt = [h, w]

        with torch.amp.autocast('cuda', enabled=False):
            # Generate Gaussian parameters
            if self.gs_params_head_type == 'linear':
                # Linear head
                is_voxel_linear = hasattr(self.gaussian_param_head, 'voxel_per_patch')

                if is_voxel_linear:
                    # 体素模式：直接得到 [B, num_patches*512, C]
                    GS_res = self.gaussian_param_head(dec, img_shape=None)
                else:
                    # 图像模式：需要 rearrange
                    GS_res = rearrange_head(self.gaussian_param_head(dec[-1]), self.patch_size, h, w)
            elif self.gs_params_head_type == 'dpt':
                GS_res = self.gaussian_param_head([tok.float() for tok in dec], img_shape_for_dpt)
                GS_res = rearrange(GS_res, "b d h w -> b (h w) d")

        # 点云坐标直接从 context["coords"] 获取
        # 原始格式：[B, V, NumPatch, 8, 8, 8, 3]
        pts_all_orig = context["coords"]

        # 确保 pts_all 有 V 维度
        if pts_all_orig.dim() == 6:
            # [B, NumPatch, 8, 8, 8, 3] -> [B, 1, NumPatch, 8, 8, 8, 3]
            pts_all_orig = pts_all_orig.unsqueeze(1)

        # 完全flatten: [B, V, P, 8, 8, 8, 3] -> [B*V, P*8*8*8, 3]
        pts_all = rearrange(pts_all_orig, "b v p h w d c -> (b v) (p h w d) c")  # [B*V, N, 3]

        anchor_pts_all = pts_all
        center_anchor_loss = None
        center_offset_norm = None
        if self.predict_center:
            center_raw = GS_res[..., -3:]
            GS_res = GS_res[..., :-3]

            voxel_size = context["voxel_size"]
            if torch.is_tensor(voxel_size):
                if voxel_size.dim() == 3:
                    voxel_size_t = voxel_size[..., :1]
                elif voxel_size.dim() == 2:
                    voxel_size_t = voxel_size[:, :1].unsqueeze(1)
                else:
                    voxel_size_t = voxel_size.reshape(-1, 1, 1)
            else:
                voxel_size_t = torch.tensor(voxel_size, device=device, dtype=pts_all.dtype)
            voxel_size_t = voxel_size_t.to(device=device, dtype=pts_all.dtype)
            if voxel_size_t.dim() == 3:
                voxel_size_t = rearrange(voxel_size_t, "b v c -> (b v) () c")
            elif voxel_size_t.dim() == 2:
                voxel_size_t = voxel_size_t.unsqueeze(1)
            elif voxel_size_t.dim() == 0:
                voxel_size_t = voxel_size_t.view(1, 1, 1)

            max_offset = float(getattr(self.cfg, "center_offset_max_voxels", 0.25))
            if bool(getattr(self.cfg, "center_offset_bound", True)):
                center_offset_norm = torch.tanh(center_raw) * max_offset
            else:
                center_offset_norm = center_raw
            pts_all = anchor_pts_all + center_offset_norm * voxel_size_t
            center_anchor_loss = F.smooth_l1_loss(
                center_offset_norm,
                torch.zeros_like(center_offset_norm),
                beta=0.1,
            )

        # 添加surface维度：[B*V, N, 3] -> [B*V, N, 1, 3]
        pts_all = pts_all.unsqueeze(2)

        depths = pts_all[..., -1].unsqueeze(-1)  # [B*V, N, 1, 1]

        # rearrange: [B*V, N, (srf*c)] -> [B*V, N, srf, c]
        gaussians = rearrange(GS_res, "bv n (srf c) -> bv n srf c", srf=self.cfg.num_surfaces)
        densities = gaussians[..., 0].sigmoid().unsqueeze(-1)  # [B*V, N, srf, 1]

        opacity_values = densities if self.cfg.predict_opacity else torch.ones_like(densities)
        scale_anchor_loss = None
        scale_log_ratio = None
        scale_ratio = None
        if self.predict_scale:
            scale_raw = gaussians[..., 1:4]
            max_log = float(getattr(self.cfg, "scale_delta_max_log", 0.25))
            if bool(getattr(self.cfg, "scale_delta_bound", True)):
                scale_log_ratio = torch.tanh(scale_raw) * max_log
            else:
                scale_log_ratio = scale_raw
            scale_ratio = torch.exp(scale_log_ratio)
            scale_anchor_loss = F.smooth_l1_loss(
                scale_log_ratio,
                torch.zeros_like(scale_log_ratio),
                beta=0.05,
            )

        # Convert the features and depths into Gaussians.
        if self.pose_free:
            # 对于 pose_free，直接处理 flatten 的数据
            # 输入给 gaussian_adapter：
            # - pts: [B*V, N, 1, 3]
            # - depths: [B*V, N, srf, 1]
            # - opacities: [B*V, N, srf, 1]
            # - sh: [B*V, N, srf, 1, C]
            # unifiedadapter注意！！！
                            # self.map_pdf_to_opacity(densities, global_step),  # [B*V, N, srf, 1]

            gaussians = self.gaussian_adapter.forward(
                pts_all,  # [B*V, N, 1, 3]
                depths,  # [B*V, N, srf, 1]
                opacity_values,
                rearrange(gaussians[..., 1:], "bv n srf c -> bv n srf () c"),  # [B*V, N, srf, 1, C]
                predict_scale=self.predict_scale,
                scale_delta_max_log=float(getattr(self.cfg, "scale_delta_max_log", 0.25)),
                scale_delta_bound=bool(getattr(self.cfg, "scale_delta_bound", True)),
            )
        else:
            # 对于非 pose_free，需要外参和内参信息
            # 这种情况下需要重塑回 [B, V, ...] 格式
            xy_ray, _ = sample_image_grid((h, w), device)
            xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
            xy_ray = xy_ray[None, None, ...].expand(b, v, -1, -1, -1)

            # 重塑数据回 [B, V, ...] 格式
            pts_bv = rearrange(pts_all, "bv n srf xyz -> (b v) n srf xyz", b=b)
            depths_bv = rearrange(depths, "bv n srf c -> (b v) n srf c", b=b)
            opacities_bv = rearrange(opacity_values, "bv n srf c -> (b v) n srf c", b=b)
            # sh_bv = rearrange(gaussians[..., 1:], "bv n srf c -> (b v) n srf () c", b=b)

            sh_bv = rearrange(self.map_pdf_to_opacity(gaussians[..., 1:],global_step), "bv n srf c -> (b v) n srf () c", b=b)

            gaussians = self.gaussian_adapter.forward(
                rearrange(context["extrinsics"], "b v i j -> b v () () () i j"),
                rearrange(context["intrinsics"], "b v i j -> b v () () () i j"),
                rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
                depths_bv.view(b, v, -1, self.cfg.num_surfaces, 1),
                opacities_bv.view(b, v, -1, self.cfg.num_surfaces, 1),
                sh_bv.view(b, v, -1, self.cfg.num_surfaces, 1, -1),
                (h, w),
                predict_scale=self.predict_scale,
                scale_delta_max_log=float(getattr(self.cfg, "scale_delta_max_log", 0.25)),
                scale_delta_bound=bool(getattr(self.cfg, "scale_delta_bound", True)),
            )

        # Dump visualizations if needed.
        if visualization_dump is not None:
            visualization_dump["depth"] = rearrange(
                depths, "bv n srf c -> bv (n srf) c"
            )
            visualization_dump["scales"] = rearrange(
                gaussians.scales, "bv n srf spp xyz -> bv (n srf spp) xyz"
            )
            visualization_dump["rotations"] = rearrange(
                gaussians.rotations, "bv n srf spp xyzw -> bv (n srf spp) xyzw"
            )
            visualization_dump["means"] = rearrange(
                gaussians.means, "bv n srf spp xyz -> bv (n srf spp) xyz"
            )
            visualization_dump['opacities'] = rearrange(
                gaussians.opacities, "bv n srf spp -> bv (n srf spp)"
            )

        # 返回时保持 [B*V, ...] 的格式，移除 srf 维度（rearrange）
        result = Gaussians(
            rearrange(
                pts_all,
                "bv n srf xyz -> bv (n srf) xyz",
            ),
            rearrange(
                gaussians.covariances,
                "bv n srf spp i j -> bv (n srf spp) i j",
            ),
            rearrange(
                gaussians.harmonics,
                "bv n srf spp c d_sh -> bv (n srf spp) c d_sh",
            ),
            rearrange(
                gaussians.beta,
                "bv n srf spp -> bv (n srf spp)",
            ),
            rearrange(
                gaussians.opacities,
                "bv n srf spp -> bv (n srf spp)",
            ),
        )
        if self.predict_center and center_offset_norm is not None:
            offset_l2 = center_offset_norm.norm(dim=-1)
            result.center_anchor_loss = center_anchor_loss
            result.center_offset_l2_mean_voxels = offset_l2.mean()
            result.center_offset_l2_p95_voxels = torch.quantile(
                offset_l2.detach().reshape(-1),
                0.95,
            )
            result.center_offset_l2_max_voxels = offset_l2.max()
            result.center_offset_over_half_voxel_ratio = (offset_l2 > 0.5).float().mean()
            result.center_offset_over_one_voxel_ratio = (offset_l2 > 1.0).float().mean()
        if self.predict_scale and scale_anchor_loss is not None and scale_log_ratio is not None:
            scale_log_ratio_flat = rearrange(
                scale_log_ratio,
                "bv n srf xyz -> bv (n srf) xyz",
            )
            scale_ratio_flat = rearrange(
                scale_ratio,
                "bv n srf xyz -> bv (n srf) xyz",
            )
            result.scale_anchor_loss = scale_anchor_loss
            result.scale_log_ratio = scale_log_ratio_flat
            result.scale_ratio_mean = scale_ratio_flat.mean()
            result.scale_ratio_std = scale_ratio_flat.std(unbiased=False)
            result.scale_ratio_min = scale_ratio_flat.min()
            result.scale_ratio_max = scale_ratio_flat.max()
            scale_delta_abs = scale_log_ratio_flat.abs().reshape(-1)
            result.scale_log_ratio_abs_p95 = torch.quantile(scale_delta_abs.detach(), 0.95)
            result.scale_log_ratio_abs_max = scale_delta_abs.max()
        return result

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_normalize_shim(
                batch,
                self.cfg.input_mean,
                self.cfg.input_std,
            )
            return batch

        return data_shim
