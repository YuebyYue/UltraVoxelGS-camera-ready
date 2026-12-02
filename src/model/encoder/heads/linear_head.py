# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# linear head implementation for DUST3R
# --------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from .postprocess import postprocess


class LinearPts3d (nn.Module):
    """ 
    Linear head for dust3r
    Each token outputs: - 16x16 3D points (+ confidence)
    """

    def __init__(self, net, has_conf=False):
        super().__init__()
        self.patch_size = net.patch_embed.patch_size[0]
        self.depth_mode = net.depth_mode
        self.conf_mode = net.conf_mode
        self.has_conf = has_conf

        self.proj = nn.Linear(net.dec_embed_dim, (3 + has_conf)*self.patch_size**2)

    def setup(self, croconet):
        pass

    def forward(self, decout, img_shape):
        H, W = img_shape
        tokens = decout[-1]
        B, S, D = tokens.shape

        # extract 3D points
        feat = self.proj(tokens)  # B,S,D
        feat = feat.transpose(-1, -2).view(B, -1, H//self.patch_size, W//self.patch_size)
        feat = F.pixel_shuffle(feat, self.patch_size)  # B,3,H,W

        # permute + norm depth
        return postprocess(feat, self.depth_mode, self.conf_mode)


class LinearGS(nn.Module):
    """
    Linear head for GS parameter prediction
    Each token outputs: - 16x16 3D points (+ confidence)
    """

    def __init__(self, net, has_conf=False):
        super().__init__()
        self.patch_size = net.patch_embed.patch_size[0]
        self.depth_mode = net.depth_mode
        self.conf_mode = net.conf_mode
        self.has_conf = has_conf

        self.proj = nn.Linear(net.dec_embed_dim, (2 + 1 + net.gaussian_adapter.d_in)*self.patch_size**2)  # 2 for xy offset, 1 for opacity

    def setup(self, croconet):
        pass

    def forward(self, decout, img_shape):
        H, W = img_shape
        tokens = decout[-1]
        B, S, D = tokens.shape

        # extract 3D points
        feat = self.proj(tokens)  # B,S,D
        feat = feat.transpose(-1, -2).view(B, -1, H//self.patch_size, W//self.patch_size)
        feat = F.pixel_shuffle(feat, self.patch_size)  # B,3,H,W

        # permute + norm depth
        return postprocess(feat, self.depth_mode, self.conf_mode)


class LinearGSVoxel(nn.Module):
    """
    Linear head for GS parameter prediction on voxel patches
    For voxel input: each token (voxel patch) outputs 512 (8×8×8) Gaussian parameters
    """

    def __init__(
        self,
        gs_dim,
        embed_dim,
        voxel_per_patch=512,
        extra_dim=0,
        zero_init_extra=True,
        zero_init_base_indices=None,
    ):
        super().__init__()
        self.voxel_per_patch = voxel_per_patch  # 8×8×8 = 512
        self.gs_dim = gs_dim  # 1 + d_in (opacity + position)
        self.extra_dim = extra_dim
        self.total_dim = gs_dim + extra_dim
        self.zero_init_base_indices = tuple(zero_init_base_indices or ())

        # Project from token embedding to Gaussian parameters for all voxels in patch
        # Output: gs_dim per voxel × number of voxels per patch
        out_dim = self.total_dim * voxel_per_patch
        self.proj = nn.Linear(embed_dim, out_dim)
        if self.zero_init_base_indices:
            self._zero_init_base_channels()
        if zero_init_extra and extra_dim > 0:
            self._zero_init_extra_channels()

    def _zero_init_base_channels(self):
        with torch.no_grad():
            weight = self.proj.weight.view(self.voxel_per_patch, self.total_dim, -1)
            for idx in self.zero_init_base_indices:
                if 0 <= idx < self.gs_dim:
                    weight[:, idx, :].zero_()
            if self.proj.bias is not None:
                bias = self.proj.bias.view(self.voxel_per_patch, self.total_dim)
                for idx in self.zero_init_base_indices:
                    if 0 <= idx < self.gs_dim:
                        bias[:, idx].zero_()

    def _zero_init_extra_channels(self):
        with torch.no_grad():
            weight = self.proj.weight.view(self.voxel_per_patch, self.total_dim, -1)
            weight[:, self.gs_dim :, :].zero_()
            if self.proj.bias is not None:
                bias = self.proj.bias.view(self.voxel_per_patch, self.total_dim)
                bias[:, self.gs_dim :].zero_()

    def setup(self, croconet):
        pass

    def forward(self, decout, img_shape=None):
        # img_shape unused for voxel mode (kept for API compatibility)
        tokens = decout[-1]  # [B, num_patches, embed_dim]
        B, num_patches, D = tokens.shape

        # Linear projection to voxel parameters
        feat = self.proj(tokens)  # [B, num_patches, gs_dim*512]
        
        # Reshape to flatten voxel dimension
        # [B, num_patches, total_dim*512] → [B, num_patches*512, total_dim]
        feat = feat.view(B, num_patches * self.voxel_per_patch, self.total_dim)
        
        return feat


class LinearVoxelCoords3D(nn.Module):
    """
    Linear head for 3D coordinate estimation on voxel patches (Multi-task auxiliary head)
    
    Each patch token (representing 8×8×8 voxels) outputs 512 3D coordinates.
    Used as auxiliary task alongside voxel reconstruction for better geometric learning.
    
    Args:
        embed_dim: Decoder token embedding dimension
        patch_size: Voxel patch size (default 8 for 8×8×8 patches)
    """

    def __init__(self, embed_dim, patch_size=8):
        super().__init__()
        self.patch_size = patch_size
        self.voxel_per_patch = patch_size ** 3  # 8×8×8 = 512

        # Project from token embedding to 3D coordinates for all voxels in patch
        # Output: 3 coordinates (x, y, z) per voxel × number of voxels per patch
        out_dim = 3 * self.voxel_per_patch
        self.proj = nn.Linear(embed_dim, out_dim)

    def setup(self, croconet):
        pass

    def forward(self, decout, img_shape=None):
        """
        Forward pass to estimate 3D coordinates.
        
        Args:
            decout: List of decoder outputs, last element [B, num_patches, embed_dim]
            img_shape: Unused (kept for API compatibility)
        
        Returns:
            coords_pred: [B, num_patches, 8, 8, 8, 3] predicted 3D coordinates
        """
        tokens = decout[-1]  # [B, num_patches, embed_dim]
        B, num_patches, D = tokens.shape

        # Linear projection to 3D coordinates
        feat = self.proj(tokens)  # [B, num_patches, 3*512]
        
        # Reshape to voxel grid structure
        # [B, num_patches, 3*512] → [B, num_patches, 8, 8, 8, 3]
        feat = feat.view(B, num_patches, self.patch_size, self.patch_size, self.patch_size, 3)
        
        return feat


class LinearVoxelPts3d(nn.Module):
    """
    Linear head for 3D point cloud regression on voxel patches (MAE pretraining)
    
    Similar to LinearPts3d but adapted for voxel input:
    - Each token (patch) outputs 512 (8×8×8) 3D coordinates
    - No confidence prediction (simple regression)
    - Direct coordinate prediction for MAE-style reconstruction
    """

    def __init__(self, embed_dim, patch_size=8):
        super().__init__()
        self.patch_size = patch_size  # 8
        self.voxel_per_patch = patch_size ** 3  # 512

        # Linear projection: embed_dim → 3D coords per voxel (xyz only, no confidence)
        out_dim = 3 * self.voxel_per_patch
        self.proj = nn.Linear(embed_dim, out_dim)

    def setup(self, croconet):
        pass

    def forward(self, decout, img_shape=None):
        """
        Args:
            decout: List of decoder outputs, use last layer [-1]
                    Shape: [B, num_patches, embed_dim]
            img_shape: Unused (kept for API compatibility)
        
        Returns:
            pts3d: [B, num_patches*512, 3] predicted 3D coordinates
        """
        tokens = decout[-1]  # [B, num_patches, embed_dim]
        B, num_patches, D = tokens.shape

        # Linear projection to 3D coordinates
        feat = self.proj(tokens)  # [B, num_patches, 3*512]
        
        # Reshape to voxel-level coordinates
        # [B, num_patches, 3*512] → [B, num_patches*512, 3]
        pts3d = feat.view(B, num_patches * self.voxel_per_patch, 3)
        
        return pts3d
