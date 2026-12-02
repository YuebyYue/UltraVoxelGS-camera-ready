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
class EncoderNoPoSplatCfg:
    name: Literal["noposplat", "noposplat_single"]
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
    is_pretraining: bool = False  # Enable recon head for MAE pretrain mode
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


class EncoderNoPoSplat(Encoder[EncoderNoPoSplatCfg]):
    backbone: nn.Module
    gaussian_adapter: GaussianAdapter

    def __init__(self, cfg: EncoderNoPoSplatCfg) -> None:
        super().__init__(cfg)

        self.backbone = get_backbone(cfg.backbone, 3)

        self.pose_free = cfg.pose_free
        if self.pose_free:
            self.gaussian_adapter = UnifiedGaussianAdapter(cfg.gaussian_adapter)
        else:
            self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)

        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.raw_gs_dim = 1 + self.gaussian_adapter.d_in  # 1 for opacity

        self.gs_params_head_type = cfg.gs_params_head_type

        # 点云头已注释 - 使用 context["coords"] 直接获取体素点云坐标
        # self.set_center_head(output_mode='pts3d', head_type='dpt', landscape_only=True,
        #                    depth_mode=('exp', -inf, inf), conf_mode=None,)
        self.set_gs_params_head(cfg, cfg.gs_params_head_type)

    def set_center_head(self, output_mode, head_type, landscape_only, depth_mode, conf_mode):
        """已注释 - 使用 context["coords"] 代替"""
        # self.backbone.depth_mode = depth_mode
        # self.backbone.conf_mode = conf_mode
        # # allocate heads
        # self.downstream_head1 = head_factory(head_type, output_mode, self.backbone, has_conf=bool(conf_mode))
        # self.downstream_head2 = head_factory(head_type, output_mode, self.backbone, has_conf=bool(conf_mode))
        #
        # # magic wrapper
        # self.head1 = transpose_to_landscape(self.downstream_head1, activate=landscape_only)
        # self.head2 = transpose_to_landscape(self.downstream_head2, activate=landscape_only)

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
                    voxel_per_patch=512  # 8×8×8
                )
                self.gaussian_param_head2 = LinearGSVoxel(
                    gs_dim=self.raw_gs_dim,
                    embed_dim=self.backbone.dec_embed_dim,
                    voxel_per_patch=512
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
                self.gaussian_param_head2 = deepcopy(self.gaussian_param_head)
        elif head_type == 'dpt':
            self.gaussian_param_head = head_factory(head_type, 'gs_params', self.backbone, has_conf=False, out_nchan=self.raw_gs_dim)  # for view1 3DGS
            self.gaussian_param_head2 = head_factory(head_type, 'gs_params', self.backbone, has_conf=False, out_nchan=self.raw_gs_dim)  # for view2 3DGS

        else:
            raise NotImplementedError(f"unexpected {head_type=}")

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

    def _downstream_head(self, head_num, decout, img_shape, ray_embedding=None):
        B, S, D = decout[-1].shape
        # img_shape = tuple(map(int, img_shape))
        head = getattr(self, f'head{head_num}')
        return head(decout, img_shape, ray_embedding=ray_embedding)

    def forward(
        self,
        context: dict,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
    ) -> Gaussians:
        device = context["image"].device
        b, v, _, h, w = context["image"].shape

        # Encode the context images.
        dec1, dec2, shape1, shape2, view1, view2 = self.backbone(context, return_views=True)
        
        # 对于体素输入，从 decoder 输出推断实际补丁网格大小
        # dec1[-1] 形状为 [B, NumTokens, C]
        num_tokens = dec1[-1].shape[1]
        is_voxel_input = (shape1[0] == 0).all()  # 体素输入时 shape1 被设置为零
        
        if is_voxel_input:
            # 从 token 数推断出合理的 H, W
            # 假设补丁是近似方形的网格排列
            sqrt_tokens = int(num_tokens ** 0.5)
            # 尽量找到接近的整数分解（如果 sqrt_tokens 不是完全平方数）
            for nh in range(sqrt_tokens, 0, -1):
                if num_tokens % nh == 0:
                    nw = num_tokens // nh
                    break
            # 根据 DPT 的计算方式反推 H, W
            # N_H = H // (stride_level * P_H), 假设 stride_level=4, P_H=7
            # 但我们不确定确切的值，所以使用一个合理的乘数
            dpt_stride = 28  # stride_level * P_H (4 * 7 = 28)
            virtual_h = nh * dpt_stride
            virtual_w = nw * dpt_stride
            img_shape_for_dpt = [virtual_h, virtual_w]
        else:
            img_shape_for_dpt = shape1[0].cpu().tolist()
        
        with torch.amp.autocast('cuda', enabled=False):
            # 点云头已注释 - 使用 context["coords"] 直接获取
            # res1 = self._downstream_head(1, [tok.float() for tok in dec1], shape1)
            # res2 = self._downstream_head(2, [tok.float() for tok in dec2], shape2)

            # for the 3DGS heads
            if self.gs_params_head_type == 'linear':
                # Linear head: 直接投影 tokens 到 Gaussian 参数
                # 检测是否为体素模式
                is_voxel_linear = hasattr(self.gaussian_param_head, 'voxel_per_patch')
                
                if is_voxel_linear:
                    # 体素模式：直接得到 [B, num_patches*512, C]
                    GS_res1 = self.gaussian_param_head(dec1, img_shape=None)  # [B, 102400, C]
                    GS_res2 = self.gaussian_param_head2(dec2, img_shape=None)  # [B, 102400, C]
                else:
                    # 图像模式：需要 rearrange
                    GS_res1 = rearrange_head(self.gaussian_param_head(dec1[-1]), self.patch_size, h, w)
                    GS_res2 = rearrange_head(self.gaussian_param_head2(dec2[-1]), self.patch_size, h, w)
            elif self.gs_params_head_type == 'dpt':
                GS_res1 = self.gaussian_param_head([tok.float() for tok in dec1], img_shape_for_dpt)
                GS_res1 = rearrange(GS_res1, "b d h w -> b (h w) d")
                
                # 对 dec2 也做同样的计算
                if is_voxel_input:
                    num_tokens2 = dec2[-1].shape[1]
                    sqrt_tokens2 = int(num_tokens2 ** 0.5)
                    for nh2 in range(sqrt_tokens2, 0, -1):
                        if num_tokens2 % nh2 == 0:
                            nw2 = num_tokens2 // nh2
                            break
                    virtual_h2 = nh2 * dpt_stride
                    virtual_w2 = nw2 * dpt_stride
                    img_shape_for_dpt2 = [virtual_h2, virtual_w2]
                else:
                    img_shape_for_dpt2 = shape2[0].cpu().tolist()
                
                GS_res2 = self.gaussian_param_head2([tok.float() for tok in dec2], img_shape_for_dpt2)
                GS_res2 = rearrange(GS_res2, "b d h w -> b (h w) d")

        # 点云坐标直接从 context["coords"] 获取 [B, 2, NumPatch, 8, 8, 8, 3]
        pts_all = context["coords"]  #[1, 2, 200, 8, 8, 8, 3]
        
        # 重塑为标准格式 [B, V, NumPatch*8*8*8, 1, 3]
        b_voxel, v_voxel = pts_all.shape[:2]
        pts_all = rearrange(pts_all, "b v p h w d c -> b v (p h w d) c")
        pts_all = pts_all.unsqueeze(-2)  # for cfg.num_surfaces

        depths = pts_all[..., -1].unsqueeze(-1)

        gaussians = torch.stack([GS_res1, GS_res2], dim=1)
        gaussians = rearrange(gaussians, "... (srf c) -> ... srf c", srf=self.cfg.num_surfaces)
        densities = gaussians[..., 0].sigmoid().unsqueeze(-1)

        opacity_values = densities if self.cfg.predict_opacity else torch.ones_like(densities)

        # Convert the features and depths into Gaussians.
        if self.pose_free:
            gaussians = self.gaussian_adapter.forward(
                pts_all.unsqueeze(-2),
                depths,
                opacity_values,
                rearrange(gaussians[..., 1:], "b v r srf c -> b v r srf () c"),
            )
        else:
            xy_ray, _ = sample_image_grid((h, w), device)
            xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
            xy_ray = xy_ray[None, None, ...].expand(b, v, -1, -1, -1)

            gaussians = self.gaussian_adapter.forward(
                rearrange(context["extrinsics"], "b v i j -> b v () () () i j"),
                rearrange(context["intrinsics"], "b v i j -> b v () () () i j"),
                rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
                depths,
                opacity_values,
                rearrange(gaussians[..., 1:], "b v r srf c -> b v r srf () c"),
                (h, w),
            )

        # Dump visualizations if needed.
        if visualization_dump is not None:
            visualization_dump["depth"] = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            )
            visualization_dump["scales"] = rearrange(
                gaussians.scales, "b v r srf spp xyz -> b (v r srf spp) xyz"
            )
            visualization_dump["rotations"] = rearrange(
                gaussians.rotations, "b v r srf spp xyzw -> b (v r srf spp) xyzw"
            )
            visualization_dump["means"] = rearrange(
                gaussians.means, "b v (h w) srf spp xyz -> b v h w (srf spp) xyz", h=h, w=w
            )
            visualization_dump['opacities'] = rearrange(
                gaussians.opacities, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            )

        return Gaussians(
            rearrange(
                pts_all,
                "b v p srf xyz -> b (v p srf) xyz",
            ),
            rearrange(
                gaussians.covariances,
                "b v r srf spp i j -> b (v r srf spp) i j",
            ),
            rearrange(
                gaussians.harmonics,
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",
            ),
            rearrange(
                gaussians.beta,
                "b v r srf spp -> b (v r srf spp)",
            ),
            rearrange(
                gaussians.opacities,
                "b v r srf spp -> b (v r srf spp)",
            ),
        )


    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_normalize_shim(
                batch,
                self.cfg.input_mean,
                self.cfg.input_std,
            )

            return batch

        return data_shim
