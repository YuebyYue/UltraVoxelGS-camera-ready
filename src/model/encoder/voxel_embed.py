"""
3D Voxel Patch Embedding for Ultrasound Data
Converts [B, NumPatch, 8, 8, 8, K] voxel patches to [B, NumPatch, embed_dim] tokens
"""
import math
import torch
import torch.nn as nn
from typing import Optional, Union
from jaxtyping import Float
from torch import Tensor


class SHEncoder(nn.Module):
    """Spherical Harmonics encoder for directional information"""
    def __init__(self, L: int = 2):
        super().__init__()
        self.L = L
        self.out_dim = (L + 1) ** 2

    def forward(self, d: Float[Tensor, "... 3"]) -> Float[Tensor, "... out_dim"]:
        """
        Args:
            d: direction vectors [..., 3], should be normalized
        Returns:
            SH basis functions [..., out_dim]
        """
        return self._sh_basis(d, self.L)

    @staticmethod
    def _sh_basis(d: Float[Tensor, "... 3"], L: int) -> Float[Tensor, "..."]:
        """Compute SH basis up to degree L"""
        x, y, z = d[..., 0:1], d[..., 1:2], d[..., 2:3]
        
        # L=0
        sh = [torch.ones_like(x) * 0.28209479177387814]  # 0.5 * sqrt(1/pi)
        
        if L >= 1:
            # L=1
            sh.extend([
                0.4886025119029199 * y,   # sqrt(3/(4pi)) * y
                0.4886025119029199 * z,   # sqrt(3/(4pi)) * z
                0.4886025119029199 * x,   # sqrt(3/(4pi)) * x
            ])
        
        if L >= 2:
            # L=2
            sh.extend([
                1.0925484305920792 * x * y,                    # sqrt(15/(4pi)) * xy
                1.0925484305920792 * y * z,                    # sqrt(15/(4pi)) * yz
                0.31539156525252005 * (3 * z * z - 1),         # sqrt(5/(16pi)) * (3z^2-1)
                1.0925484305920792 * x * z,                    # sqrt(15/(4pi)) * xz
                0.5462742152960396 * (x * x - y * y),          # sqrt(15/(16pi)) * (x^2-y^2)
            ])
        
        return torch.cat(sh, dim=-1)


class PatchEmbed3D(nn.Module):
    """
    3D Voxel Patch Embedding with directional encoding
    
    Input:  [B, NumPatch, 8, 8, 8, K]  where K samples per voxel, each sample is [gray, dir_x, dir_y, dir_z]
    Output: [B, NumPatch, embed_dim]
    """
    
    def __init__(
        self,
        patch_size: int = 8,
        embed_dim: int = 256,
        sh_L: int = 2,
        use_sh: bool = False,
        use_hierarchical_conv: bool = True,  # 使用多层小卷积代替单层大卷积
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.use_sh = use_sh
        self.use_hierarchical_conv = use_hierarchical_conv
        
        if use_sh:
            self.sh = SHEncoder(L=sh_L)
            sh_dim = self.sh.out_dim
            
            # voxel-wise direction-conditioned encoder
            self.dir_mlp = nn.Sequential(
                nn.Linear(1 + sh_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim)
            )
        else:
            # simple MLP without SH encoding
            self.dir_mlp = nn.Sequential(
                nn.Linear(1, embed_dim),  # [gray, dx, dy, dz]
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim)
            )

        
        # patch projection: 8x8x8 -> 1x1x1
        if use_hierarchical_conv:
            # 多层小卷积: 8→4→2→1 (参数量更少，表达能力更强)
            # 总参数量: embed_dim² × (8+8+8) = embed_dim² × 24 (相比512减少95%)
            # 使用 LayerNorm 代替 GroupNorm 以支持任意 embed_dim
            self.proj = nn.Sequential(
                # 8→4: 2x2x2 conv, stride=2
                nn.Conv3d(embed_dim, embed_dim, kernel_size=2, stride=2),
                nn.BatchNorm3d(embed_dim),  # 使用 BatchNorm3d 代替 GroupNorm
                nn.GELU(),
                
                # 4→2: 2x2x2 conv, stride=2
                nn.Conv3d(embed_dim, embed_dim, kernel_size=2, stride=2),
                nn.BatchNorm3d(embed_dim),
                nn.GELU(),
                
                # 2→1: 2x2x2 conv, stride=2
                nn.Conv3d(embed_dim, embed_dim, kernel_size=2, stride=2),
            )
        else:
            # 单层大卷积 (原始方式，参数量大)
            # 参数量: embed_dim² × 512
            self.proj = nn.Conv3d(
                embed_dim,
                embed_dim,
                kernel_size=patch_size,
                stride=patch_size
            )
        
        self.norm = nn.LayerNorm(embed_dim)
    
    def _init_weights(self):
        """Initialize weights for CroCo integration"""
        # Initialize projection conv3d (支持Sequential和单层)
        for m in self.proj.modules() if isinstance(self.proj, nn.Sequential) else [self.proj]:
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # Initialize MLP weights
        for m in self.dir_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(
        self,
        x: Float[Tensor, "B NP D H W K"],
        x_mask: Optional[Float[Tensor, "B NP D H W K"]] = None
    ) -> Float[Tensor, "B NP embed_dim"]:
        """
        Args:
            x: [B, NumPatch, 8, 8, 8, K] voxel data, last dim is [gray, dir_x, dir_y, dir_z]
            x_mask: [B, NumPatch, 8, 8, 8, K] optional mask for valid samples
            
        Returns:
            [B, NumPatch, embed_dim] patch tokens
        """
        B, NP, D, H, W, K = x.shape
        assert D == H == W == self.patch_size, f"Patch size mismatch: expected {self.patch_size}, got {D}x{H}x{W}"
        
        if x_mask is None:
            x_mask = torch.ones_like(x[..., :1])  # [B, NP, D, H, W, 1]
        
        # ---- (1) 分离灰度值和方向信息 ----
        if x.shape[-1] == 4:
            x_val = x[..., :1]   # [B, NP, 8, 8, 8, 1] grayscale
            x_dir = x[..., 1:]   # [B, NP, 8, 8, 8, 3] direction
        else:
            # 如果是多采样格式 [B, NP, 8, 8, 8, K, 4]
            x_val = x[..., :1]
            x_dir = x[..., 1:4]
        
        if self.use_sh:
            # ---- (2) SH 编码方向 ----
            # normalize direction vectors
            dir_norm = torch.norm(x_dir, dim=-1, keepdim=True).clamp(min=1e-6)
            x_dir_normalized = x_dir / dir_norm
            
            sh = self.sh(x_dir_normalized)  # [B, NP, 8, 8, 8, sh_dim]
            
            # ---- (3) 拼接灰度和 SH 特征 ----
            feat = torch.cat([x_val, sh], dim=-1)  # [B, NP, 8, 8, 8, 1+sh_dim]
        else:
            # 直接使用原始特征
            feat = x_val  # [B, NP, 8, 8, 8, 4]
        
        # ---- (4) 通过 MLP 编码 ----
        feat = self.dir_mlp(feat)  # [B, NP, 8, 8, 8, embed_dim]
        
        # ---- (5) 如果有多采样，进行掩码平均 ----
        if len(x_mask.shape) == 6 and x_mask.shape[-1] > 1:
            # x_mask: [B, NP, 8, 8, 8, K]
            x_mask = x_mask.unsqueeze(-1)  # [B, NP, 8, 8, 8, K, 1]
            feat = (feat * x_mask).sum(dim=-2) / (x_mask.sum(dim=-2) + 1e-6)
        
        # ---- (6) Reshape 为 Conv3D 输入 ----
        feat = feat.view(B * NP, self.embed_dim, D, H, W)
        
        # ---- (7) Conv3D 投影: 8x8x8 -> 1x1x1 ----
        feat = self.proj(feat)  # [B*NP, embed_dim, 1, 1, 1]
        
        # ---- (8) Flatten 和 normalize ----
        feat = feat.flatten(2).transpose(1, 2)  # [B*NP, 1, embed_dim]
        feat = self.norm(feat)
        
        # ---- (9) Reshape 回 batch ----
        feat = feat.view(B, NP, self.embed_dim)  # [B, NP, embed_dim]
        
        return feat


class RoPE3DContinuous(nn.Module):
    """
    RoPE for 3D continuous coordinates.
    
    Usage:
        rope = RoPE3DContinuous(dim=head_dim, base=100.0)
        q = rope(q, pos_xyz)   # q: [B,H,N,D], pos_xyz: [B,N,3]
        k = rope(k, pos_xyz)
    """

    def __init__(
        self,
        dim: int,
        base: float = 100.0,
        coord_scale: Union[str, float] = "none",  # "none", "auto", or float
        eps: float = 1e-6,
    ):
        """
        Args:
            dim: embedding dimension (will be adjusted to nearest multiple of 6 if needed)
            base: frequency base for RoPE
            coord_scale: coordinate normalization strategy:
                - "none": no normalization, use raw world coordinates (推荐用于固定世界空间)
                - "auto": auto-scale per batch (会丢失绝对位置信息)
                - float: fixed scale factor (推荐用固定的场景范围，如 voxel_size * grid_size)
            eps: epsilon for numerical stability
        """
        super().__init__()
        
        # 自动调整维度到最接近的能被6整除的值（因为需要同时满足: dim%3==0 且 (dim//3)%2==0）
        self.original_dim = dim
        if dim % 6 != 0:
            # 向下取整到最近的能被6整除的数
            self.dim = (dim // 6) * 6
            if self.dim == 0:
                self.dim = 6  # 至少使用6维
            print(f"[RoPE3D] Warning: dim={dim} is not divisible by 6, using dim={self.dim} instead")
        else:
            self.dim = dim
        
        self.base = float(base)
        self.coord_scale = coord_scale
        self.eps = eps

        self.d_each = self.dim // 3
        assert self.d_each % 2 == 0, f"Each axis dim must be even for RoPE, got {self.d_each}"

        # inv_freq: [d_each/2]
        half = self.d_each // 2
        inv_freq = 1.0 / (self.base ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _rotate_half(x: Float[Tensor, "... D"]) -> Float[Tensor, "... D"]:
        D = x.shape[-1]
        x1, x2 = x[..., : D // 2], x[..., D // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    def _get_scale(self, pos_xyz: Float[Tensor, "B N 3"]) -> Float[Tensor, ""]:
        """
        Get coordinate scaling factor
        
        注意：如果你的数据来自同一世界坐标系，应该使用：
        - "none": 不归一化，保留绝对位置
        - float: 固定 scale（如场景大小），保证不同 batch 间的一致性
        
        "auto" 会丢失绝对位置信息，仅适用于每个 batch 独立的场景
        """
        if self.coord_scale == "none":
            return pos_xyz.new_tensor(1.0)  # 不归一化
        elif isinstance(self.coord_scale, (float, int)):
            return pos_xyz.new_tensor(float(self.coord_scale))  # 固定 scale

        # "auto": robust scale based on extent (会丢失绝对位置)
        center = pos_xyz.mean(dim=1, keepdim=True)  # [B,1,3]
        disp = pos_xyz - center  # [B,N,3]
        r = torch.linalg.norm(disp, dim=-1)  # [B,N]
        scale = r.max(dim=1).values.clamp_min(self.eps)  # [B]
        return scale.mean()

    def _apply_rope_1d(
        self,
        x: Float[Tensor, "B H N d_each"],
        pos1d: Float[Tensor, "B N"]
    ) -> Float[Tensor, "B H N d_each"]:
        """Apply RoPE on one axis"""
        # angles: [B,N,half]
        angles = pos1d[..., None] * self.inv_freq[None, None, :]
        angles = angles[:, None, :, :]  # [B,1,N,half]

        cos = torch.cos(angles)
        sin = torch.sin(angles)

        # interleave to full dim
        cos = torch.repeat_interleave(cos, repeats=2, dim=-1)  # [B,1,N,d_each]
        sin = torch.repeat_interleave(sin, repeats=2, dim=-1)

        return x * cos + self._rotate_half(x) * sin

    def forward(
        self,
        tokens: Float[Tensor, "B H N D"],
        pos_xyz: Float[Tensor, "B N 3"]
    ) -> Float[Tensor, "B H N D"]:
        """
        Args:
            tokens: [B, H, N, D] query or key tensors
            pos_xyz: [B, N, 3] 3D positions (x,y,z)
        
        Returns:
            [B, H, N, D] tokens with positional encoding applied
        """
        B, H, N, D = tokens.shape
        assert pos_xyz.shape == (B, N, 3), f"pos_xyz shape mismatch: {pos_xyz.shape}"

        # 如果输入维度大于 RoPE 维度，只对部分应用 RoPE
        if D > self.dim:
            # 分离出前 self.dim 维度应用 RoPE，剩余部分保持不变
            tokens_rope = tokens[..., :self.dim]
            tokens_rest = tokens[..., self.dim:]
        else:
            tokens_rope = tokens
            tokens_rest = None

        # normalize coords
        scale = self._get_scale(pos_xyz)
        pos = pos_xyz / scale

        # split token dim into 3 axes
        x_tok, y_tok, z_tok = tokens_rope.split(self.d_each, dim=-1)
        
        # split coordinates
        x_pos = pos[:, :, 0]
        y_pos = pos[:, :, 1]
        z_pos = pos[:, :, 2]

        # apply RoPE on each axis
        x_tok = self._apply_rope_1d(x_tok, x_pos)
        y_tok = self._apply_rope_1d(y_tok, y_pos)
        z_tok = self._apply_rope_1d(z_tok, z_pos)

        result = torch.cat([x_tok, y_tok, z_tok], dim=-1)
        
        # 如果有剩余维度，拼接回去
        if tokens_rest is not None:
            result = torch.cat([result, tokens_rest], dim=-1)
        
        return result
