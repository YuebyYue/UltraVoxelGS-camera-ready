"""
Single-View CroCo Backbone
Minimal invasive adaptation from AsymmetricCroCo for single-view voxel processing
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from .croco.blocks import Block
from .croco.croco import CroCoNet
from .croco.misc import fill_default_args, freeze_all_params
from .croco.patch_embed import get_patch_embed
from .backbone import Backbone


@dataclass
class BackboneSingleViewCrocoCfg:
    """Single-view CroCo configuration (aligned with BackboneCrocoCfg)"""
    name: Literal["croco_single"]
    model: Literal["ViTLarge_BaseDecoder", "ViT_B_BaseDecoder"]
    patch_embed_cls: str = 'PatchEmbedVoxel'  # Only voxel mode for now
    intrinsics_embed_loc: Literal["encoder", "decoder", "none"] = 'none'
    intrinsics_embed_degree: int = 0
    intrinsics_embed_type: Literal["pixelwise", "linear", "token"] = 'token'


croco_single_params = {
    'ViTLarge_BaseDecoder': {
        'enc_depth': 24,
        'dec_depth': 12,
        'enc_embed_dim': 1024,
        'dec_embed_dim': 768,
        'enc_num_heads': 16,
        'dec_num_heads': 12,
        'pos_embed': 'RoPE100',
        'img_size': (512, 512),
    },
    'ViT_B_BaseDecoder': {
        'enc_depth': 12,
        'dec_depth': 8,
        'enc_embed_dim': 720,
        'dec_embed_dim': 512,
        'enc_num_heads': 12,
        'dec_num_heads': 8,
        'pos_embed': 'RoPE100',
        'img_size': (512, 512),
    },
}


class SingleViewCroCo(CroCoNet):
    """
    Single-view encoder-decoder for voxel processing.
    Minimal invasive adaptation: removes cross-attention, keeps self-attention only.
    
    Input shape convention:
        - Original: context["voxels"] = [B, V, NP, 8, 8, 8, 4]
        - Flattened: Merge V into B -> [B*V, NP, 8, 8, 8, 4]
        - Output: [B*V, ...] -> reshape back to [B, V, ...]
    """

    def __init__(self, cfg: BackboneSingleViewCrocoCfg, d_in: int) -> None:
        
        self.intrinsics_embed_loc = cfg.intrinsics_embed_loc
        self.intrinsics_embed_degree = cfg.intrinsics_embed_degree
        self.intrinsics_embed_type = cfg.intrinsics_embed_type
        self.intrinsics_embed_encoder_dim = 0
        self.intrinsics_embed_decoder_dim = 0
        
        if self.intrinsics_embed_loc == 'encoder' and self.intrinsics_embed_type == 'pixelwise':
            self.intrinsics_embed_encoder_dim = (self.intrinsics_embed_degree + 1) ** 2 if self.intrinsics_embed_degree > 0 else 3
        elif self.intrinsics_embed_loc == 'decoder' and self.intrinsics_embed_type == 'pixelwise':
            self.intrinsics_embed_decoder_dim = (self.intrinsics_embed_degree + 1) ** 2 if self.intrinsics_embed_degree > 0 else 3

        self.patch_embed_cls = cfg.patch_embed_cls
        self.croco_args = fill_default_args(croco_single_params[cfg.model], CroCoNet.__init__)

        super().__init__(**croco_single_params[cfg.model])

        # Initialize 3D RoPE for voxel mode
        if self.patch_embed_cls == 'PatchEmbedVoxel':
            from ..voxel_embed import RoPE3DContinuous
            head_dim = self.croco_args['enc_embed_dim'] // self.croco_args['enc_num_heads']
            self.rope = RoPE3DContinuous(dim=head_dim, base=100.0, coord_scale='none')
            
            # Update encoder blocks with 3D RoPE
            for blk in self.enc_blocks:
                blk.attn.rope = self.rope
            
            # Update decoder blocks with 3D RoPE (self-attn only, no cross-attn)
            for blk in self.dec_blocks:
                blk.attn.rope = self.rope

        if self.intrinsics_embed_type == 'linear' or self.intrinsics_embed_type == 'token':
            self.intrinsic_encoder = nn.Linear(9, 1024)

        self.depth_mode = None
        self.conf_mode = None

    def _set_patch_embed(self, img_size=224, patch_size=16, enc_embed_dim=768, in_chans=3):
        in_chans = in_chans + self.intrinsics_embed_encoder_dim
        self.patch_embed = get_patch_embed(self.patch_embed_cls, img_size, patch_size, enc_embed_dim, in_chans)

    def _set_decoder(self, enc_embed_dim, dec_embed_dim, dec_num_heads, dec_depth, mlp_ratio, norm_layer, norm_im2_in_dec):
        """
        Single-view decoder: only self-attention, no cross-attention
        """
        self.dec_depth = dec_depth
        self.dec_embed_dim = dec_embed_dim
        
        enc_embed_dim = enc_embed_dim + self.intrinsics_embed_decoder_dim
        self.decoder_embed = nn.Linear(enc_embed_dim, dec_embed_dim, bias=True)
        
        # Use standard transformer blocks (self-attn only)
        self.dec_blocks = nn.ModuleList([
            Block(dec_embed_dim, dec_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer, rope=self.rope)
            for i in range(dec_depth)
        ])
        
        self.dec_norm = norm_layer(dec_embed_dim)

    def _set_prediction_head(self, *args, **kwargs):
        """No prediction head"""
        return

    def _encode_single_view(self, view_input, true_shape, intrinsics_embed=None):
        """
        Encode single view (voxel or image)
        
        Args:
            view_input: dict with 'voxels' and 'centers' for voxel mode
                       or tensor [B, C, H, W] for image mode
            true_shape: [B, 2] shape tensor (placeholder for voxel mode)
            intrinsics_embed: optional intrinsics embedding
            
        Returns:
            x: [B, S, D] encoded features
            pos: [B, S, D] positional encoding
        """
        # Embed the input into patches
        x, pos = self.patch_embed(view_input, true_shape=true_shape)

        if intrinsics_embed is not None:
            if self.intrinsics_embed_type == 'linear':
                x = x + intrinsics_embed
            elif self.intrinsics_embed_type == 'token':
                x = torch.cat((x, intrinsics_embed), dim=1)
                add_pose = pos[:, 0:1, :].clone()
                add_pose[:, :, 0] += (pos[:, -1, 0].unsqueeze(-1) + 1)
                pos = torch.cat((pos, add_pose), dim=1)

        # Positional embedding (no cls token)
        assert self.enc_pos_embed is None

        # Apply encoder blocks
        for blk in self.enc_blocks:
            x = blk(x, pos)

        x = self.enc_norm(x)
        return x, pos

    def _decode_single_view(self, feat, pos, extra_embed=None):
        """
        Decode single view features (self-attention only)
        
        Args:
            feat: [B, S, D] encoder output
            pos: [B, S, D] positional encoding
            extra_embed: optional extra embedding (e.g., intrinsics)
            
        Returns:
            List of decoder layer outputs
        """
        final_output = [feat]  # before projection

        if extra_embed is not None:
            feat = torch.cat((feat, extra_embed), dim=-1)

        # Project to decoder dim
        feat = self.decoder_embed(feat)
        final_output.append(feat)

        # Apply decoder blocks (self-attn only)
        for blk in self.dec_blocks:
            feat = blk(feat, pos)
            final_output.append(feat)

        # Normalize last output
        del final_output[1]  # duplicate with final_output[0]
        final_output[-1] = self.dec_norm(final_output[-1])
        
        return final_output

    def forward(self, context: dict, symmetrize_batch=False, return_views=False):
        """
        Forward pass for single-view mode
        
        Input convention:
            - context["voxels"]: [B, V, NP, 8, 8, 8, 4]
            - We flatten V into B: [B*V, NP, 8, 8, 8, 4]
            - Process as single batch
            - Reshape output back to [B, V, ...]
            
        Returns:
            dec: list of decoder outputs [B*V, S, D]
            shape: output shape info
        """
        # Check input type: voxel or image
        if "voxels" in context:
            # Voxel input mode
            b, v, np_voxel = context["voxels"].shape[:3]
            device = context["voxels"].device
            
            # Flatten V into B: [B, V, NP, 8, 8, 8, 4] -> [B*V, NP, 8, 8, 8, 4]
            voxels_flat = context["voxels"].reshape(b * v, *context["voxels"].shape[2:])
            centers_flat = context["centers"].reshape(b * v, *context["centers"].shape[2:]) if "centers" in context else None
            
            # Construct view dict
            view_input = {
                'voxels': voxels_flat,
                'centers': centers_flat,
            }
            
            # Placeholder true_shape (not used in voxel mode)
            true_shape = torch.zeros(b * v, 2, dtype=torch.long, device=device)
            
            intrinsics_embed = None
            
        else:
            # Image input mode
            b, v, _, h, w = context["image"].shape
            device = context["image"].device
            
            # Flatten V into B
            img_flat = context["image"].reshape(b * v, *context["image"].shape[2:])
            view_input = img_flat
            
            # Recover true_shape when available
            true_shape = context.get('true_shape', torch.tensor(img_flat.shape[-2:])[None].repeat(b * v, 1))
            
            # Handle intrinsics embedding
            intrinsics_embed = None
            if self.intrinsics_embed_loc == 'encoder' and (self.intrinsics_embed_type == 'token' or self.intrinsics_embed_type == 'linear'):
                intrinsics_flat = context["intrinsics"].reshape(b * v, 3, 3)
                intrinsic_embedding = self.intrinsic_encoder(intrinsics_flat.flatten(1))
                intrinsics_embed = intrinsic_embedding.unsqueeze(1)

        # Encode
        feat, pos = self._encode_single_view(view_input, true_shape, intrinsics_embed)

        # Handle decoder intrinsics embedding
        extra_embed = None
        if self.intrinsics_embed_loc == 'decoder':
            # TODO: implement decoder intrinsics embedding if needed
            pass

        # Decode
        dec = self._decode_single_view(feat, pos, extra_embed)

        # Remove intrinsics token if present
        if self.intrinsics_embed_loc == 'encoder' and self.intrinsics_embed_type == 'token':
            dec = [d[:, :-1] for d in dec]

        # Store original batch/view dims for potential reshaping
        output_shape = (b, v)

        if return_views:
            return dec, output_shape, view_input
        return dec, output_shape

    @property
    def patch_size(self) -> int:
        return 16

    @property
    def d_out(self) -> int:
        return 768  # dec_embed_dim


class BackboneSingleViewCroCo(Backbone):
    """Wrapper for SingleViewCroCo to match Backbone interface"""
    
    def __init__(self, cfg: BackboneSingleViewCrocoCfg, d_in: int):
        super().__init__(cfg)
        self.backbone = SingleViewCroCo(cfg, d_in)
        
    def forward(self, context: dict, **kwargs):
        """
        Forward pass
        
        Returns decoder outputs and shape info
        To match AsymmetricCroCo interface, we return:
            - dec1: decoder output for "view1" (all flattened views)
            - dec2: None (no second view in single-view mode)
            - shape1: (B, V) tuple
            - shape2: None
        """
        dec, output_shape = self.backbone(context, **kwargs)
        
        # Return in format compatible with AsymmetricCroCo
        # dec1 = decoder outputs, dec2 = None, shape1 = (B,V), shape2 = None
        return dec, None, output_shape, None
    
    @property
    def patch_embed(self):
        """Expose patch_embed from wrapped backbone"""
        return self.backbone.patch_embed
    
    @property
    def patch_size(self) -> int:
        return self.backbone.patch_size
    
    @property
    def d_out(self) -> int:
        return self.backbone.d_out
    
    @property
    def dec_embed_dim(self) -> int:
        """Expose dec_embed_dim from wrapped backbone"""
        return self.backbone.dec_embed_dim
    
    @property
    def enc_embed_dim(self) -> int:
        """Expose enc_embed_dim from wrapped backbone"""
        return self.backbone.enc_embed_dim
