"""
Voxel Reconstruction Head for MAE-style Pretraining

Direct voxel value reconstruction from decoder tokens.
Used in pretraining to learn spatial representations through masked token recovery.
"""

import torch
import torch.nn as nn


class VoxelReconHead(nn.Module):
    """
    MAE-style voxel reconstruction head.
    
    Maps decoder output tokens directly to voxel space values.
    Supervision: L2/L1 loss between reconstructed and original voxels.
    
    Input: decoder output tokens [B, num_patches, embed_dim]
    Output: reconstructed voxel values [B, num_patches, voxel_per_patch*voxel_channels]
    """
    
    def __init__(self, embed_dim, voxel_per_patch=512, voxel_channels=4, 
                 loss_type='l2', **kwargs):
        super().__init__()
        self.embed_dim = embed_dim
        self.voxel_per_patch = voxel_per_patch
        self.voxel_channels = voxel_channels
        self.loss_type = loss_type
        
        # Linear projection from token embedding to voxel values
        out_dim = voxel_per_patch * voxel_channels
        self.proj = nn.Linear(embed_dim, out_dim)
        
        # Loss function
        if loss_type == 'l2':
            self.loss_fn = nn.MSELoss(reduction='mean')
        elif loss_type == 'l1':
            self.loss_fn = nn.L1Loss(reduction='mean')
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
    
    def forward(self, decoder_tokens, voxels_target=None):
        """
        Forward pass.
        
        Args:
            decoder_tokens: [B, num_patches, embed_dim]
            voxels_target: [B, num_patches, voxel_per_patch, voxel_channels] or None
        
        Returns:
            recon_output: [B, num_patches, voxel_per_patch*voxel_channels]
            loss: scalar or None
        """
        B, P, D = decoder_tokens.shape
        
        # Project to voxel space
        recon_output = self.proj(decoder_tokens)  # [B, P, 512*4]
        
        loss = None
        if voxels_target is not None:
            # Reshape target to match output
            target_flat = voxels_target.view(B, P, -1)  # [B, P, 512*4]
            loss = self.loss_fn(recon_output, target_flat)
        
        return recon_output, loss
