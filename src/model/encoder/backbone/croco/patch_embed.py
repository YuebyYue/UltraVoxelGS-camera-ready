# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# PatchEmbed implementation for DUST3R,
# in particular ManyAR_PatchEmbed that Handle images with non-square aspect ratio
# --------------------------------------------------------
import torch

from .blocks import PatchEmbed


def get_patch_embed(patch_embed_cls, img_size, patch_size, enc_embed_dim, in_chans=3):
    assert patch_embed_cls in ['PatchEmbedDust3R', 'ManyAR_PatchEmbed', 'PatchEmbedVoxel']
    patch_embed = eval(patch_embed_cls)(img_size, patch_size, in_chans, enc_embed_dim)
    return patch_embed


class PatchEmbedDust3R(PatchEmbed):
    def forward(self, x, **kw):
        B, C, H, W = x.shape
        assert H % self.patch_size[0] == 0, f"Input image height ({H}) is not a multiple of patch size ({self.patch_size[0]})."
        assert W % self.patch_size[1] == 0, f"Input image width ({W}) is not a multiple of patch size ({self.patch_size[1]})."
        x = self.proj(x)
        pos = self.position_getter(B, x.size(2), x.size(3), x.device)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x, pos


class ManyAR_PatchEmbed (PatchEmbed):
    """ Handle images with non-square aspect ratio.
        All images in the same batch have the same aspect ratio.
        true_shape = [(height, width) ...] indicates the actual shape of each image.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None, flatten=True):
        self.embed_dim = embed_dim
        super().__init__(img_size, patch_size, in_chans, embed_dim, norm_layer, flatten)

    def forward(self, img, true_shape):
        B, C, H, W = img.shape
        assert W >= H, f'img should be in landscape mode, but got {W=} {H=}'
        assert H % self.patch_size[0] == 0, f"Input image height ({H}) is not a multiple of patch size ({self.patch_size[0]})."
        assert W % self.patch_size[1] == 0, f"Input image width ({W}) is not a multiple of patch size ({self.patch_size[1]})."
        assert true_shape.shape == (B, 2), f"true_shape has the wrong shape={true_shape.shape}"

        # size expressed in tokens
        W //= self.patch_size[0]
        H //= self.patch_size[1]
        n_tokens = H * W

        height, width = true_shape.T
        is_landscape = (width >= height)
        is_portrait = ~is_landscape

        # allocate result
        x = img.new_zeros((B, n_tokens, self.embed_dim))
        pos = img.new_zeros((B, n_tokens, 2), dtype=torch.int64)

        # linear projection, transposed if necessary
        x[is_landscape] = self.proj(img[is_landscape]).permute(0, 2, 3, 1).flatten(1, 2).float()
        x[is_portrait] = self.proj(img[is_portrait].swapaxes(-1, -2)).permute(0, 2, 3, 1).flatten(1, 2).float()

        pos[is_landscape] = self.position_getter(1, H, W, pos.device)
        pos[is_portrait] = self.position_getter(1, W, H, pos.device)

        x = self.norm(x)
        return x, pos


class PatchEmbedVoxel(PatchEmbed):
    """
    Voxel Patch Embedding for 3D ultrasound data
    Handles voxel input: [B, NumPatch, 8, 8, 8, 4]
    Compatible with CroCo backbone architecture
    """
    def __init__(self, img_size=224, patch_size=8, in_chans=4, embed_dim=768, norm_layer=None, flatten=True):
        # Import here to avoid circular dependency
        from ...voxel_embed import PatchEmbed3D
        
        # 强制使用 voxel patch_size=8，忽略传入的 patch_size（通常是 16 from CroCo）
        voxel_patch_size = 8
        super().__init__(img_size, voxel_patch_size, in_chans, embed_dim, norm_layer, flatten)
        
        # Replace proj with 3D voxel embedding
        self.proj = PatchEmbed3D(
            patch_size=voxel_patch_size,
            embed_dim=embed_dim,
            sh_L=2,  # 可以通过配置传入
            use_sh=False,
        )
    
    def _init_weights(self):
        """Delegate initialization to PatchEmbed3D"""
        self.proj._init_weights()
    
    def forward(self, voxels, true_shape=None, **kw):
        """
        Args:
            voxels: [B, NumPatch, 8, 8, 8, 4] or dict with 'voxels' and 'centers'
            true_shape: ignored for voxel input
        
        Returns:
            x: [B, NumPatch, embed_dim] tokens
            pos: [B, NumPatch, 3] 3D positions (from centers)
        """
        # Handle different input formats
        if isinstance(voxels, dict):
            voxel_data = voxels['voxels']  # [B, NumPatch, 8, 8, 8, 4]
            centers = voxels.get('centers', None)  # [B, NumPatch, 3]
        else:
            voxel_data = voxels
            centers = None
        
        # Embed voxel patches
        x = self.proj(voxel_data)  # [B, NumPatch, embed_dim]
        
        # Use centers as positional encoding
        # Convert from world coords to token positions
        if centers is not None:
            # 确保 pos 是 float32 类型，与模型权重一致
            pos = centers.float() if centers.dtype != torch.float32 else centers  # [B, NumPatch, 3]
        else:
            # Generate default positions
            B, NP = x.shape[:2]
            pos = torch.zeros(B, NP, 3, device=x.device, dtype=torch.float32)
        
        return x, pos
