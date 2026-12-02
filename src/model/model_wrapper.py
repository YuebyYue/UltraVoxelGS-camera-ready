from dataclasses import dataclass
import math
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Optional, Protocol, runtime_checkable, Any, Union
import time
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from einops import pack, rearrange, repeat
from jaxtyping import Float
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from tabulate import tabulate
from torch import Tensor, nn, optim
from torch.cuda.amp import GradScaler

from ..dataset.data_module import get_data_shim
from ..dataset.pose_noise import (
    interpolate_bracketed_pose,
    relative_pose_error,
)
from ..dataset.types import BatchedExample
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..loss import Loss
from ..loss.loss_point import Regr3D
from ..loss.loss_ssim import ssim
from ..misc.benchmarker import Benchmarker
from ..misc.cam_utils import update_pose, get_pnp_pose
from ..misc.image_io import prep_image, save_image, save_video
from ..misc.LocalLogger import LOG_PATH, LocalLogger
from ..misc.nn_module_tools import convert_to_buffer
from ..misc.step_tracker import StepTracker
from ..misc.utils import inverse_normalize, vis_depth_map, confidence_map, get_overlap_tag
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.color_map import apply_color_map_to_image
from ..visualization.layout import add_border, hcat, vcat
from ..visualization.validation_in_3d import render_cameras, render_projections
from .decoder.decoder import Decoder, DepthRenderingMode
from .encoder import Encoder
from .encoder.visualization.encoder_visualizer import EncoderVisualizer
from .raa_anchor import compute_anchor_geometry, select_anchor
from .types import Gaussians as GaussiansType
from .render_acceleration import gaussian_scene, gather_blocks

def rasterize_slice_mask(
            means,              # [B, N, 3] world
            extrinsics_c2w,     # [B, V, 4, 4]
            H=160,
            W=176//2,
            x_range=(-0.02, 0.02),
            z_range=(0.00, 0.077),
            eps=0.005 ,
        ):
            """
            Returns:
                mask_img: [B, V, 3, H, W]   (0/1 float mask)
                xyz_cam:  [B, V, N, 3]
                slice_mask: [B, V, N]
            """

            # means: [B, N, 3]
            # extrinsics_c2w: [B, V, 4, 4]
            B, N, _ = means.shape
            V = extrinsics_c2w.shape[1]

            # Ensure same dtype
            means = means.float()
            extrinsics_c2w = extrinsics_c2w.float()

            # homogeneous
            ones = torch.ones(B, N, 1, device=means.device, dtype=means.dtype)
            pts_h = torch.cat([means, ones], dim=-1)   # [B, N, 4]

            # w2c
            w2c = torch.inverse(extrinsics_c2w)        # [B, V, 4, 4]

            # world → cam
            pts_cam = torch.einsum("bvij,bnj->bvni", w2c, pts_h)   # [B, V, N, 4]
            xyz = pts_cam[..., :3]
                # [B, V, N, 3]

            x = xyz[..., 0]
            y = xyz[..., 1]
            z = xyz[..., 2]

            # ------------------------------------------------
            # slice condition
            # ------------------------------------------------
            mask_y = torch.abs(y) < eps
            mask_x = (x >= x_range[0]) & (x <= x_range[1])
            mask_z = (z >= z_range[0]) & (z <= z_range[1])
            slice_mask = mask_y & mask_x & mask_z                 # [B, V, N]

            # ------------------------------------------------
            # map x,z -> pixel coords
            # ------------------------------------------------
            # normalize to [0,1]
            u = (x - x_range[0]) / (x_range[1] - x_range[0])
            v = (z - z_range[0]) / (z_range[1] - z_range[0])

            # pixel index
            px = (u * (W - 1)).long()
            py = (v * (H - 1)).long()

            # ------------------------------------------------
            # build mask image
            # ------------------------------------------------
            mask_img = torch.zeros(B, V, H, W, device=means.device)

            for b in range(B):
                for v_ in range(V):
                    valid = slice_mask[b, v_]
                    if valid.any():
                        xs = px[b, v_, valid]
                        ys = py[b, v_, valid]
                        mask_img[b, v_, ys, xs] = 1.0

            # expand to 3 channels
            mask_img = mask_img[:, :, None].repeat(1, 1, 3, 1, 1)

            return mask_img, xyz, slice_mask
@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    backbone_lr_multiplier: float
    encoder_lr: Optional[float] = None
    decider_lr: Optional[float] = None
    head_lr: Optional[float] = None


@dataclass
class TestCfg:
    output_path: Path
    align_pose: bool
    pose_align_steps: int
    rot_opt_lr: float
    trans_opt_lr: float
    compute_scores: bool
    save_image: bool
    save_video: bool
    save_compare: bool
    post_optimization_enable: bool = False
    post_optimization_allow_novel_eval: bool = False
    post_optimization_mode: str = "harmonics"
    post_optimization_steps: int = 0
    post_optimization_batch_size: int = 1
    post_optimization_lr_harmonics: float = 1e-3
    post_optimization_lr_beta: float = 1e-3
    post_optimization_lr_means: float = 1e-5
    post_optimization_lr_covariances: float = 5e-5
    post_optimization_log_every: int = 50
    post_optimization_eval_views: int = 8
    post_optimization_holdout_views: int = 0
    post_optimization_select_every: int = 200
    post_optimization_seed: int = 0
    post_optimization_shuffle_views: bool = False
    post_optimization_harmonics_reg_weight: float = 0.0
    post_optimization_beta_reg_weight: float = 0.0
    post_optimization_means_reg_weight: float = 1e-2
    post_optimization_means_delta_max: float = 7.5e-5
    post_optimization_covariance_reg_weight: float = 1e-4
    post_optimization_pseudo_label_weight: float = 1.0
    post_optimization_pseudo_label_interval: int = 1
    post_optimization_pseudo_gate_mode: str = "topk_consistency"
    post_optimization_pseudo_topk_neighbors: int = 3
    post_optimization_pseudo_topk_consistency_threshold: float = 0.8
    post_optimization_pseudo_topk_min_keep: int = 1
    test_time_view_id: int = -1
    test_time_visible_only: bool = False
    test_time_adam_beta1: float = 0.9
    test_time_keep_gpu_cache: bool = False
    test_time_slab_prefilter: bool = False
    test_time_slab_expansion_m: float = 0.0025
    test_time_slab_block_radius_scale: float = 1.0
    test_time_steps: int = -1
    test_time_eval_interval: int = 50
    test_time_optimize_mode: str = "all"
    test_time_means_delta_max: float = 7.5e-5
    test_time_anchor_mode: str = "nearest"
    test_time_anchor_seed: int = 0
    test_time_anchor_slab_half_width_voxels: float = 2.0
    test_time_anchor_overlap_sample_side: int = 32
    source_pose_anchor_uses_noisy: bool = False
    source_pose_query_mode: str = "gt"
    tracking_condition_label: str = "clean"
    fused_gaussian_cache_save_path: str = ""
    fused_gaussian_cache_load_path: str = ""


@dataclass
class TrainCfg:
    depth_mode: Optional[DepthRenderingMode]
    extended_visualization: bool
    print_log_every_n_steps: int
    distiller: str
    distill_max_steps: int
    validation_render_mode: str = "view_aligned"
    consistency_beta_var_weight: float = 0.0
    consistency_intensity_var_weight: float = 0.0
    consistency_center_var_weight: float = 0.0
    consistency_center_start_step: int = 0
    consistency_scale_var_weight: float = 0.0
    consistency_scale_start_step: int = 0
    consistency_loss_interval: int = 1
    consistency_loss_max_overlap_blocks: int = 0
    center_anchor_weight_initial: float = 0.0
    center_anchor_weight_final: float = 0.0
    center_anchor_decay_steps: int = 1
    scale_anchor_weight_initial: float = 0.0
    scale_anchor_weight_final: float = 0.0
    scale_anchor_decay_start: int = 0
    scale_anchor_decay_end: int = 1
    freeze_encoder: bool = False
    freeze_decider: bool = False
    freeze_head: bool = False


@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> tuple[
        Float[Tensor, "batch view 4 4"],  # extrinsics
        Float[Tensor, "batch view 3 3"],  # intrinsics
    ]:
        pass


class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    encoder: nn.Module
    encoder_visualizer: Optional[EncoderVisualizer]
    decoder: Decoder
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: Optional[StepTracker]

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        encoder_visualizer: Optional[EncoderVisualizer],
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: Optional[StepTracker],
        distiller: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker

        # Set up the model.
        self.encoder = encoder
        self.encoder_visualizer = encoder_visualizer
        self.decoder = decoder
        self.data_shim = get_data_shim(self.encoder)
        self.losses = nn.ModuleList(losses)

        self.distiller = distiller
        self.distiller_loss = None
        if self.distiller is not None:
            convert_to_buffer(self.distiller, persistent=False)
            self.distiller_loss = Regr3D()

        self._apply_freeze()

        # AMP support for mixed precision training
        cfg = get_cfg()
        disable_amp = cfg.model.get('disable_amp', False) if hasattr(cfg, 'model') else False
        self.use_amp = torch.cuda.is_available() and not disable_amp
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        
        # Enable manual optimization for GradScaler control
        self.automatic_optimization = False

        # This is used for testing.
        self.benchmarker = Benchmarker()

    def _scheduled_center_anchor_weight(self) -> float:
        initial = float(self.train_cfg.center_anchor_weight_initial)
        final = float(self.train_cfg.center_anchor_weight_final)
        decay_steps = max(int(self.train_cfg.center_anchor_decay_steps), 1)
        progress = min(max(float(self.global_step) / decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return final + (initial - final) * cosine

    def _scheduled_scale_anchor_weight(self) -> float:
        initial = float(self.train_cfg.scale_anchor_weight_initial)
        final = float(self.train_cfg.scale_anchor_weight_final)
        start = int(self.train_cfg.scale_anchor_decay_start)
        end = max(int(self.train_cfg.scale_anchor_decay_end), start + 1)
        if self.global_step <= start:
            return initial
        if self.global_step >= end:
            return final
        progress = (float(self.global_step) - start) / float(end - start)
        return initial + (final - initial) * progress

    @staticmethod
    def _console_print(message: str) -> None:
        """Bypass stdout wrappers so Slurm log files still receive step prints."""
        print(message, file=sys.__stdout__, flush=True)

    def _apply_freeze(self) -> None:
        if not (self.train_cfg.freeze_encoder or self.train_cfg.freeze_decider or self.train_cfg.freeze_head):
            return

        def set_requires_grad(modules: list[Union[nn.Module, nn.Parameter]], requires_grad: bool) -> None:
            for module in modules:
                if isinstance(module, nn.Parameter):
                    module.requires_grad = requires_grad
                    continue
                for param in module.parameters():
                    param.requires_grad = requires_grad

        backbone = getattr(self.encoder, "backbone", None)
        if backbone is not None and hasattr(backbone, "backbone"):
            backbone = backbone.backbone

        encoder_modules: list[nn.Module] = []
        decider_modules: list[nn.Module] = []
        if backbone is not None:
            for attr in ("patch_embed", "enc_blocks", "enc_norm", "mask_token", "intrinsic_encoder"):
                module = getattr(backbone, attr, None)
                if module is not None:
                    encoder_modules.append(module)
            for attr in ("decoder_embed", "dec_blocks", "dec_norm"):
                module = getattr(backbone, attr, None)
                if module is not None:
                    decider_modules.append(module)

        head_modules: list[nn.Module] = []
        for attr in (
            "gaussian_param_head",
            "gaussian_param_head2",
            "recon_head",
            "coords_head",
        ):
            module = getattr(self.encoder, attr, None)
            if module is not None:
                head_modules.append(module)

        if self.train_cfg.freeze_encoder:
            set_requires_grad(encoder_modules, False)
        if self.train_cfg.freeze_decider:
            set_requires_grad(decider_modules, False)
        if self.train_cfg.freeze_head:
            set_requires_grad(head_modules, False)

    @staticmethod
    def _mse_channel_aligned(pred: Tensor, target: Tensor) -> Tensor:
        if target.shape[2] == 1 and pred.shape[2] == 3:
            pred = pred.mean(dim=2, keepdim=True)
        elif target.shape[2] == 3 and pred.shape[2] == 1:
            target = target.mean(dim=2, keepdim=True)
        return F.mse_loss(pred, target)

    @staticmethod
    def _psnr_from_mse(mse: float) -> float:
        return float(-10.0 * torch.log10(torch.tensor(max(mse, 1e-12))).item())

    @staticmethod
    def _stack_supervision_views(supervision_views: list[dict[str, Any]], view_indices: list[int]) -> dict[str, Tensor]:
        images = torch.stack([supervision_views[i]["image"] for i in view_indices], dim=0).unsqueeze(0)
        extrinsics = torch.stack([supervision_views[i]["extrinsics"] for i in view_indices], dim=0).unsqueeze(0)
        intrinsics = torch.stack([supervision_views[i]["intrinsics"] for i in view_indices], dim=0).unsqueeze(0)
        near = torch.stack([supervision_views[i]["near"] for i in view_indices], dim=0).unsqueeze(0)
        far = torch.stack([supervision_views[i]["far"] for i in view_indices], dim=0).unsqueeze(0)
        return {
            "image": images,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "near": near,
            "far": far,
        }

    @staticmethod
    def _topk_pairwise_ssim_cpu(images: list[Tensor]) -> Optional[float]:
        if len(images) < 2:
            return None
        values = []
        for i in range(len(images)):
            for j in range(i + 1, len(images)):
                lhs = images[i].detach().float().cpu().clamp(0.0, 1.0).unsqueeze(0)
                rhs = images[j].detach().float().cpu().clamp(0.0, 1.0).unsqueeze(0)
                values.append(float(compute_ssim(lhs, rhs).mean().item()))
        return float(sum(values) / len(values)) if values else None

    def _build_topk_pseudo_supervision_views(
        self,
        dataset_key: str,
        supervision_views: list[dict[str, Any]],
        pseudo_pose_views: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        gate_mode = str(
            getattr(self.test_cfg, "post_optimization_pseudo_gate_mode", "topk_consistency")
        ).lower()
        topk = max(1, int(getattr(self.test_cfg, "post_optimization_pseudo_topk_neighbors", 3)))
        threshold = float(
            getattr(self.test_cfg, "post_optimization_pseudo_topk_consistency_threshold", 0.8)
        )
        min_keep = max(1, int(getattr(self.test_cfg, "post_optimization_pseudo_topk_min_keep", 1)))
        stats: dict[str, Any] = {
            "gate_mode": gate_mode,
            "topk_neighbors": topk,
            "topk_consistency_threshold": threshold,
            "topk_min_keep": min_keep,
            "pair_count_before_gate": len(pseudo_pose_views),
            "pair_count_after_gate": 0,
        }

        if not supervision_views or not pseudo_pose_views:
            print(
                f"[VA][POST][PSEUDO] {dataset_key}: skipped, "
                f"source_views={len(supervision_views)}, pseudo_pose_views={len(pseudo_pose_views)}"
            )
            return [], stats

        source_centers = torch.stack(
            [view["extrinsics"].float()[:3, 3] for view in supervision_views],
            dim=0,
        )
        rows = []
        k = min(topk, len(supervision_views))
        for pseudo_view in pseudo_pose_views:
            pseudo_center = pseudo_view["extrinsics"].float()[:3, 3]
            distances = torch.linalg.norm(source_centers - pseudo_center, dim=-1)
            topk_indices = torch.argsort(distances)[:k].tolist()
            top1_idx = int(topk_indices[0])
            topk_images = [supervision_views[int(idx)]["image"] for idx in topk_indices]
            consistency = self._topk_pairwise_ssim_cpu(topk_images)
            pseudo_supervision = {
                "view_id": int(pseudo_view["view_id"]),
                "pseudo_target_view_id": int(supervision_views[top1_idx]["view_id"]),
                "image": supervision_views[top1_idx]["image"].clone(),
                "extrinsics": pseudo_view["extrinsics"].clone(),
                "intrinsics": pseudo_view["intrinsics"].clone(),
                "near": pseudo_view["near"].clone(),
                "far": pseudo_view["far"].clone(),
                "topk_neighbor_k": k,
                "topk_train_view_ids": [int(supervision_views[int(idx)]["view_id"]) for idx in topk_indices],
                "topk_train_scores": [float(distances[int(idx)].item()) for idx in topk_indices],
                "topk_train_consistency_ssim": consistency,
            }
            rows.append(
                {
                    "view": pseudo_supervision,
                    "consistency": consistency,
                }
            )

        valid_rows = [row for row in rows if row["consistency"] is not None]
        if gate_mode in {"none", "nogate", "no_gate"}:
            kept_rows = rows
        elif gate_mode == "topk_consistency":
            kept_rows = [
                row for row in valid_rows
                if float(row["consistency"]) >= threshold
            ]
            if len(kept_rows) < min_keep:
                kept_rows = sorted(
                    valid_rows or rows,
                    key=lambda row: float(row["consistency"] if row["consistency"] is not None else -1.0),
                    reverse=True,
                )[:min_keep]
        else:
            raise ValueError(f"Unknown pseudo gate mode: {gate_mode}")

        if valid_rows:
            values = torch.tensor([float(row["consistency"]) for row in valid_rows], dtype=torch.float32)
            stats["topk_consistency_mean"] = float(values.mean().item())
            stats["topk_consistency_median"] = float(torch.median(values).item())
            stats["topk_consistency_min"] = float(values.min().item())
            stats["topk_consistency_max"] = float(values.max().item())
        stats["pair_count_after_gate"] = len(kept_rows)

        print(
            f"[VA][POST][PSEUDO] {dataset_key}: enabled=True, "
            f"gate_mode={gate_mode}, "
            f"pairs_before={stats['pair_count_before_gate']}, "
            f"pairs_after={stats['pair_count_after_gate']}, topk={k}, "
            f"threshold={threshold:.4f}, "
            f"mean_ssim={stats.get('topk_consistency_mean', float('nan')):.4f}"
        )
        return [row["view"] for row in kept_rows], stats

    @staticmethod
    def _select_supervision_eval_indices(num_views: int, eval_count: int) -> list[int]:
        if num_views <= 0 or eval_count <= 0:
            return []

        eval_count = min(eval_count, num_views)
        if eval_count == num_views:
            return list(range(num_views))
        if eval_count == 1:
            return [num_views // 2]

        raw_indices = torch.linspace(0, num_views - 1, steps=eval_count).round().long().tolist()
        indices: list[int] = []
        seen: set[int] = set()
        for idx in raw_indices:
            if idx not in seen:
                indices.append(idx)
                seen.add(idx)

        if len(indices) < eval_count:
            for idx in range(num_views):
                if idx in seen:
                    continue
                indices.append(idx)
                seen.add(idx)
                if len(indices) == eval_count:
                    break

        return indices

    @staticmethod
    def _split_supervision_views(
        supervision_views: list[dict[str, Any]],
        holdout_count: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        num_views = len(supervision_views)
        holdout_count = min(max(0, holdout_count), max(0, num_views - 1))
        if holdout_count == 0:
            return supervision_views, []

        holdout_indices = set(
            ModelWrapper._select_supervision_eval_indices(num_views, holdout_count)
        )
        train_views = [
            view for idx, view in enumerate(supervision_views)
            if idx not in holdout_indices
        ]
        holdout_views = [
            view for idx, view in enumerate(supervision_views)
            if idx in holdout_indices
        ]
        return train_views, holdout_views

    def _checkpoint_fingerprint(self) -> dict[str, Any]:
        cfg = get_cfg()
        ckpt_path = getattr(getattr(cfg, "checkpointing", None), "load", None)
        if not ckpt_path:
            return {"path": None, "resolved_path": None, "size_bytes": None, "mtime": None, "sha256_16": None}

        resolved = os.path.realpath(ckpt_path)
        if not os.path.exists(resolved):
            return {
                "path": ckpt_path,
                "resolved_path": resolved,
                "size_bytes": None,
                "mtime": None,
                "sha256_16": None,
            }

        sha = hashlib.sha256()
        with open(resolved, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(chunk)

        stat = os.stat(resolved)
        return {
            "path": ckpt_path,
            "resolved_path": resolved,
            "size_bytes": stat.st_size,
            "mtime": stat.st_mtime,
            "sha256_16": sha.hexdigest()[:16],
        }

    @staticmethod
    def _va_empty_timing() -> dict[str, Any]:
        return {
            "phase0_start": time.perf_counter(),
            "encode_ms": [],
            "merge_ms": [],
            "finalise_ms": 0.0,
            "phase0_total_ms": 0.0,
            "render_ms": [],
            "render_total_ms": 0.0,
            "fallback_count": 0,
        }

    @staticmethod
    def _va_empty_novel_stats(batch) -> dict[str, Any]:
        return {
            "source_total_views": batch["_va_source_total_views"][0].item(),
            "novel_total_views": batch["_va_novel_total_views"][0].item(),
            "count": 0,
            "psnr_sum": 0.0,
            "ssim_sum": 0.0,
            "lpips_sum": 0.0,
            "best": {
                "ssim": float("-inf"),
                "view_id": None,
                "pred_path": None,
                "target_path": None,
                "triplet_path": None,
            },
            "worst": {
                "ssim": float("inf"),
                "view_id": None,
                "pred_path": None,
                "target_path": None,
                "triplet_path": None,
            },
        }

    def _va_save_fused_cache(self, dataset_key: str, save_path: str) -> None:
        if not save_path:
            return
        cache = self._va_cache[dataset_key]
        path = Path(save_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "dataset_key": dataset_key,
            "checkpoint_fingerprint": self._checkpoint_fingerprint(),
            "cache": {
                "all_means": cache["all_means"].cpu(),
                "all_covs": cache["all_covs"].cpu(),
                "all_harm": cache["all_harm"].cpu(),
                "all_beta": cache["all_beta"].cpu(),
                "all_opac": cache["all_opac"].cpu(),
                "block_centers_np": cache["block_centers_np"],
                "n_blocks": cache["n_blocks"],
                "voxel_size": cache["voxel_size"],
                "bbox": cache["bbox"],
                "supervision_views": cache.get("supervision_views", []),
                "pseudo_pose_views": cache.get("pseudo_pose_views", []),
                "source_pose_noise": cache.get("source_pose_noise", {}),
            },
        }
        torch.save(payload, path)
        print(
            f"[VA][CACHE] Saved fused Gaussian cache for {dataset_key}: "
            f"path={path}, blocks={cache['n_blocks']}, gaussians={cache['all_means'].shape[1]}"
        )

    def _va_load_fused_cache(self, dataset_key: str, load_path: str, batch, novel_eval: bool) -> None:
        path = Path(load_path).expanduser()
        payload = torch.load(path, map_location="cpu")
        cache = payload["cache"] if isinstance(payload, dict) and "cache" in payload else payload
        required = ("all_means", "all_covs", "all_harm", "all_beta", "all_opac", "bbox", "n_blocks")
        missing = [key for key in required if key not in cache]
        if missing:
            raise ValueError(f"Fused Gaussian cache missing keys: {missing}")
        cache = dict(cache)
        cache["timing"] = self._va_empty_timing()
        if novel_eval:
            cache["novel_eval"] = self._va_empty_novel_stats(batch)
        elif "novel_eval" in cache:
            del cache["novel_eval"]
        self._va_activate_supervision_pose_mode(cache)
        self._va_cache[dataset_key] = cache
        print(
            f"[VA][CACHE] Loaded fused Gaussian cache for {dataset_key}: "
            f"path={path}, blocks={cache['n_blocks']}, gaussians={cache['all_means'].shape[1]}"
        )

    def _va_activate_supervision_pose_mode(self, cache: dict[str, Any]) -> None:
        use_noisy = bool(
            getattr(self.test_cfg, "source_pose_anchor_uses_noisy", False)
        )
        pose_key = "extrinsics_noisy" if use_noisy else "extrinsics_gt"
        for view in cache.get("supervision_views", []):
            fallback = view.get("extrinsics")
            selected = view.get(pose_key, fallback)
            if selected is None:
                raise RuntimeError(
                    f"Supervision view {view.get('view_id')} has no pose for {pose_key}"
                )
            view["extrinsics"] = selected.detach().cpu().float()
        cache["active_anchor_pose_key"] = pose_key

    def _va_apply_query_pose(
        self,
        cache: dict[str, Any],
        batch: dict[str, Any],
        raw_view_id: int,
    ) -> dict[str, Any]:
        mode = str(
            getattr(self.test_cfg, "source_pose_query_mode", "gt")
        ).strip().lower()
        gt_pose = batch["target"]["extrinsics"][0, 0].detach().cpu().float()
        if mode in {"gt", "ground_truth", "oracle"}:
            query_pose = gt_pose
            interpolation = {
                "interpolation_kind": "none_gt",
                "left_view_id": None,
                "right_view_id": None,
                "alpha": None,
                "pose_key": "gt",
            }
        elif mode in {"interpolated_gt", "interp_gt"}:
            query_pose, interpolation = interpolate_bracketed_pose(
                raw_view_id,
                cache.get("supervision_views", []),
                "extrinsics_gt",
            )
        elif mode in {"interpolated_noisy", "interp_noisy"}:
            query_pose, interpolation = interpolate_bracketed_pose(
                raw_view_id,
                cache.get("supervision_views", []),
                "extrinsics_noisy",
            )
        else:
            raise ValueError(
                f"Unknown source_pose_query_mode={mode}; expected gt, "
                "interpolated_gt, or interpolated_noisy"
            )

        query_error = relative_pose_error(gt_pose, query_pose)
        cache["_tracking_gt_pose"] = gt_pose
        query_on_device = query_pose.to(
            device=batch["target"]["extrinsics"].device,
            dtype=batch["target"]["extrinsics"].dtype,
        )
        batch["target"]["extrinsics"][0, 0] = query_on_device
        if "context" in batch and "extrinsics" in batch["context"]:
            batch["context"]["extrinsics"][0, 0] = query_on_device
        return {
            "query_pose_mode": mode,
            "query_pose_error_translation_m": query_error["translation_m"],
            "query_pose_error_rotation_deg": query_error["rotation_deg"],
            "query_interpolation_kind": interpolation["interpolation_kind"],
            "query_interpolation_left_view": interpolation["left_view_id"],
            "query_interpolation_right_view": interpolation["right_view_id"],
            "query_interpolation_alpha": interpolation["alpha"],
            "query_interpolation_pose_key": interpolation["pose_key"],
        }

    def _va_render_with_cache_gaussians(self, gaussians: GaussiansType, render_batch: dict[str, Any]):
        _, v, _, h, w = render_batch["target"]["image"].shape
        return self.decoder.forward(
            gaussians,
            render_batch["target"]["extrinsics"].float(),
            render_batch["target"]["intrinsics"].float(),
            render_batch["target"]["near"].squeeze(-1).float(),
            render_batch["target"]["far"].squeeze(-1).float(),
            (h, w),
            "depth",
        )

    def _va_evaluate_gaussians_on_supervision(
        self,
        gaussians: GaussiansType,
        supervision_views: list[dict[str, Any]],
        eval_count: int,
    ) -> dict[str, float]:
        eval_count = min(eval_count, len(supervision_views))
        if eval_count == 0:
            return {"mse": 0.0, "psnr": 0.0, "render_avg_ms": 0.0}

        indices = self._select_supervision_eval_indices(len(supervision_views), eval_count)
        stats = {"mse": 0.0, "render_total_ms": 0.0}
        for idx in indices:
            view_batch = self._stack_supervision_views(supervision_views, [idx])
            target = view_batch["image"].to(self.device)
            render_t0 = time.perf_counter()
            with torch.no_grad():
                output = self.decoder.forward(
                    gaussians,
                    view_batch["extrinsics"].to(self.device).float(),
                    view_batch["intrinsics"].to(self.device).float(),
                    view_batch["near"].to(self.device).squeeze(-1).float(),
                    view_batch["far"].to(self.device).squeeze(-1).float(),
                    target.shape[-2:],
                    "depth",
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            stats["render_total_ms"] += (time.perf_counter() - render_t0) * 1000.0
            stats["mse"] += float(self._mse_channel_aligned(output.color, target).detach().cpu())

        mse = stats["mse"] / eval_count
        return {
            "mse": mse,
            "psnr": self._psnr_from_mse(mse),
            "render_avg_ms": stats["render_total_ms"] / eval_count,
        }

    def _va_run_post_optimization(self, dataset_key: str) -> None:
        cache = self._va_cache[dataset_key]
        supervision_views = cache.get("supervision_views", [])
        if not supervision_views:
            print(f"[VA][POST] {dataset_key}: skipped, no sample-view supervision cached")
            return

        mode = str(self.test_cfg.post_optimization_mode).lower()
        use_pseudo = mode == "pseudo" or mode.startswith("pseudo_")
        base_mode = "harmonics_beta" if mode == "pseudo" else mode
        if mode.startswith("pseudo_"):
            base_mode = mode[len("pseudo_"):]
        valid_modes = {
            "harmonics",
            "beta",
            "beta_only",
            "harmonics_beta",
            "harmonics_covariances",
            "covariances_only",
            "beta_covariances_only",
            "means_only",
            "means_covariances",
            "beta_means_covariances",
            "all",
        }
        if base_mode not in valid_modes:
            print(f"[VA][POST] {dataset_key}: unknown mode '{mode}', skip post optimization")
            return
        optimize_harmonics = base_mode in {"harmonics", "harmonics_beta", "harmonics_covariances", "all"}
        optimize_beta = base_mode in {
            "beta",
            "beta_only",
            "harmonics_beta",
            "beta_covariances_only",
            "beta_means_covariances",
            "all",
        }
        optimize_means = base_mode in {"means_only", "means_covariances", "beta_means_covariances", "all"}
        optimize_covariances = base_mode in {
            "harmonics_covariances",
            "covariances_only",
            "beta_covariances_only",
            "means_covariances",
            "beta_means_covariances",
            "all",
        }

        steps = int(self.test_cfg.post_optimization_steps)
        if steps <= 0:
            print(f"[VA][POST] {dataset_key}: steps <= 0, skip post optimization")
            return

        batch_size = max(1, int(self.test_cfg.post_optimization_batch_size))
        eval_views = max(1, int(self.test_cfg.post_optimization_eval_views))
        log_every = max(1, int(self.test_cfg.post_optimization_log_every))
        holdout_views = int(getattr(self.test_cfg, "post_optimization_holdout_views", 0))
        select_every = int(getattr(self.test_cfg, "post_optimization_select_every", 200))
        post_opt_seed = int(getattr(self.test_cfg, "post_optimization_seed", 0))
        shuffle_views = bool(getattr(self.test_cfg, "post_optimization_shuffle_views", False))
        harmonics_reg_weight = float(
            getattr(self.test_cfg, "post_optimization_harmonics_reg_weight", 0.0)
        )
        beta_reg_weight = float(
            getattr(self.test_cfg, "post_optimization_beta_reg_weight", 0.0)
        )
        means_reg_weight = float(
            getattr(self.test_cfg, "post_optimization_means_reg_weight", 1e-2)
        )
        means_delta_max = float(
            getattr(self.test_cfg, "post_optimization_means_delta_max", 7.5e-5)
        )
        pseudo_label_weight = float(
            getattr(self.test_cfg, "post_optimization_pseudo_label_weight", 1.0)
        )
        pseudo_label_interval = max(
            1,
            int(getattr(self.test_cfg, "post_optimization_pseudo_label_interval", 1)),
        )

        base_means = cache["all_means"].to(self.device).detach()
        base_covs = cache["all_covs"].to(self.device).detach()
        base_harm = cache["all_harm"].to(self.device).detach()
        base_beta = cache["all_beta"].to(self.device).detach()
        base_opac = cache["all_opac"].to(self.device).detach()
        train_supervision_views, holdout_supervision_views = self._split_supervision_views(
            supervision_views,
            holdout_views,
        )
        selection_views = holdout_supervision_views if holdout_supervision_views else supervision_views
        pseudo_supervision_views: list[dict[str, Any]] = []
        pseudo_pair_stats: Optional[dict[str, Any]] = None
        if use_pseudo:
            pseudo_supervision_views, pseudo_pair_stats = self._build_topk_pseudo_supervision_views(
                dataset_key,
                supervision_views,
                cache.get("pseudo_pose_views", []),
            )

        params = []

        harmonics_param = None
        if optimize_harmonics:
            harmonics_param = nn.Parameter(base_harm.clone())
            params.append(
                {
                    "params": [harmonics_param],
                    "lr": float(self.test_cfg.post_optimization_lr_harmonics),
                }
            )

        means_param = None
        if optimize_means:
            means_param = nn.Parameter(base_means.clone())
            params.append(
                {
                    "params": [means_param],
                    "lr": float(getattr(self.test_cfg, "post_optimization_lr_means", 1e-5)),
                }
            )

        beta_param = None
        if optimize_beta:
            beta_param = nn.Parameter(base_beta.clone())
            params.append(
                {
                    "params": [beta_param],
                    "lr": float(getattr(self.test_cfg, "post_optimization_lr_beta", 1e-3)),
                }
            )

        covariances_param = None
        if optimize_covariances:
            covariances_param = nn.Parameter(base_covs.clone())
            params.append(
                {
                    "params": [covariances_param],
                    "lr": float(self.test_cfg.post_optimization_lr_covariances),
                }
            )

        if not params:
            print(f"[VA][POST] {dataset_key}: no trainable params for mode '{mode}', skip")
            return

        optimizer = torch.optim.Adam(params)
        eval_before = self._va_evaluate_gaussians_on_supervision(
            GaussiansType(base_means, base_covs, base_harm, base_beta, base_opac),
            selection_views,
            eval_views,
        )

        loss_history = []
        pseudo_loss_history = []
        step_t0 = time.perf_counter()
        num_views = len(train_supervision_views)
        num_pseudo_views = len(pseudo_supervision_views)
        steps_per_epoch = max(1, (num_views + batch_size - 1) // batch_size)
        current_order = list(range(num_views))
        order_generator = torch.Generator(device="cpu")
        order_generator.manual_seed(post_opt_seed)
        best_eval = eval_before
        best_eval_step = 0
        best_eval_mse = eval_before["mse"]
        best_means = base_means.clone()
        best_harm = base_harm.clone()
        best_covs = base_covs.clone()
        best_beta = base_beta.clone()
        with torch.inference_mode(False), torch.enable_grad():
            for step in range(steps):
                epoch_step = step % steps_per_epoch
                if epoch_step == 0:
                    if shuffle_views and num_views > 1:
                        current_order = torch.randperm(
                            num_views,
                            generator=order_generator,
                        ).tolist()
                    else:
                        current_order = list(range(num_views))
                start_idx = epoch_step * batch_size
                indices = current_order[start_idx: min(start_idx + batch_size, num_views)]
                view_batch = self._stack_supervision_views(train_supervision_views, indices)
                target = view_batch["image"].to(self.device)

                cur_means = means_param if means_param is not None else base_means
                cur_covs = covariances_param if covariances_param is not None else base_covs
                cur_harm = harmonics_param if harmonics_param is not None else base_harm
                cur_beta = beta_param if beta_param is not None else base_beta
                gaussians = GaussiansType(cur_means, cur_covs, cur_harm, cur_beta, base_opac)

                optimizer.zero_grad(set_to_none=True)
                output = self.decoder.forward(
                    gaussians,
                    view_batch["extrinsics"].to(self.device).float(),
                    view_batch["intrinsics"].to(self.device).float(),
                    view_batch["near"].to(self.device).squeeze(-1).float(),
                    view_batch["far"].to(self.device).squeeze(-1).float(),
                    target.shape[-2:],
                    "depth",
                )
                loss = self._mse_channel_aligned(output.color, target)
                pseudo_loss_value = None
                if (
                    use_pseudo
                    and num_pseudo_views > 0
                    and (step + 1) % pseudo_label_interval == 0
                    and pseudo_label_weight != 0.0
                ):
                    pseudo_start = (step * batch_size) % num_pseudo_views
                    pseudo_indices = [
                        (pseudo_start + offset) % num_pseudo_views
                        for offset in range(batch_size)
                    ]
                    pseudo_batch = self._stack_supervision_views(
                        pseudo_supervision_views,
                        pseudo_indices,
                    )
                    pseudo_target = pseudo_batch["image"].to(self.device)
                    pseudo_output = self.decoder.forward(
                        gaussians,
                        pseudo_batch["extrinsics"].to(self.device).float(),
                        pseudo_batch["intrinsics"].to(self.device).float(),
                        pseudo_batch["near"].to(self.device).squeeze(-1).float(),
                        pseudo_batch["far"].to(self.device).squeeze(-1).float(),
                        pseudo_target.shape[-2:],
                        "depth",
                    )
                    pseudo_loss = self._mse_channel_aligned(pseudo_output.color, pseudo_target)
                    pseudo_loss_value = float(pseudo_loss.detach().cpu())
                    loss = loss + pseudo_label_weight * pseudo_loss
                if harmonics_param is not None and harmonics_reg_weight > 0.0:
                    loss = loss + harmonics_reg_weight * F.mse_loss(harmonics_param, base_harm)
                if beta_param is not None and beta_reg_weight > 0.0:
                    loss = loss + beta_reg_weight * F.mse_loss(beta_param, base_beta)
                if means_param is not None and means_reg_weight > 0.0:
                    means_delta = means_param - base_means
                    if means_delta_max > 0.0:
                        means_delta = means_delta / means_delta_max
                    loss = loss + means_reg_weight * means_delta.square().mean()
                if covariances_param is not None:
                    loss = loss + (
                        float(self.test_cfg.post_optimization_covariance_reg_weight)
                        * F.mse_loss(covariances_param, base_covs)
                    )
                loss.backward()
                optimizer.step()
                if beta_param is not None:
                    with torch.no_grad():
                        beta_param.clamp_(0.0, 1.0)
                if means_param is not None and means_delta_max > 0.0:
                    with torch.no_grad():
                        delta = (means_param - base_means).clamp(
                            min=-means_delta_max,
                            max=means_delta_max,
                        )
                        means_param.copy_(base_means + delta)

                loss_value = float(loss.detach().cpu())
                loss_history.append(loss_value)
                if pseudo_loss_value is not None:
                    pseudo_loss_history.append(pseudo_loss_value)
                should_select = (
                    select_every > 0
                    and ((step + 1) == 1 or (step + 1) % select_every == 0 or (step + 1) == steps)
                )
                if should_select:
                    candidate_means = means_param.detach() if means_param is not None else base_means
                    candidate_covs = covariances_param.detach() if covariances_param is not None else base_covs
                    candidate_harm = harmonics_param.detach() if harmonics_param is not None else base_harm
                    candidate_beta = beta_param.detach() if beta_param is not None else base_beta
                    candidate_eval = self._va_evaluate_gaussians_on_supervision(
                        GaussiansType(candidate_means, candidate_covs, candidate_harm, candidate_beta, base_opac),
                        selection_views,
                        eval_views,
                    )
                    if candidate_eval["mse"] <= best_eval_mse:
                        best_eval_mse = candidate_eval["mse"]
                        best_eval = candidate_eval
                        best_eval_step = step + 1
                        best_means = candidate_means.clone()
                        best_harm = candidate_harm.clone()
                        best_covs = candidate_covs.clone()
                        best_beta = candidate_beta.clone()
                if (step + 1) == 1 or (step + 1) % log_every == 0 or (step + 1) == steps:
                    pseudo_msg = ""
                    if pseudo_loss_value is not None:
                        pseudo_msg = f", pseudo_loss={pseudo_loss_value:.6f}"
                    print(
                        f"[VA][POST] {dataset_key}: step {step + 1}/{steps}, "
                        f"mode={mode}, loss={loss_value:.6f}{pseudo_msg}"
                    )

        elapsed_ms = (time.perf_counter() - step_t0) * 1000.0
        final_means = best_means
        final_covs = best_covs
        final_harm = best_harm
        final_beta = best_beta
        eval_after = best_eval

        cache["all_means"] = final_means.detach().cpu()
        cache["all_covs"] = final_covs.detach().cpu()
        cache["all_harm"] = final_harm.detach().cpu()
        cache["all_beta"] = final_beta.detach().cpu()
        final_means_delta = (final_means - base_means).detach()
        final_means_delta_l2 = torch.linalg.norm(final_means_delta, dim=-1)
        cache["post_optimization"] = {
            "enabled": True,
            "mode": mode,
            "steps": steps,
            "batch_size": batch_size,
            "elapsed_ms": elapsed_ms,
            "loss_start": loss_history[0] if loss_history else None,
            "loss_end": loss_history[-1] if loss_history else None,
            "pseudo_loss_start": pseudo_loss_history[0] if pseudo_loss_history else None,
            "pseudo_loss_end": pseudo_loss_history[-1] if pseudo_loss_history else None,
            "pseudo_pair_stats": pseudo_pair_stats,
            "pseudo_label_weight": pseudo_label_weight,
            "pseudo_label_interval": pseudo_label_interval,
            "base_mode": base_mode,
            "means_reg_weight": means_reg_weight,
            "means_delta_max": means_delta_max,
            "means_delta_abs_max_observed": float(final_means_delta.abs().max().detach().cpu()),
            "means_delta_l2_mean_observed": float(final_means_delta_l2.mean().detach().cpu()),
            "means_delta_l2_max_observed": float(final_means_delta_l2.max().detach().cpu()),
            "optimize_harmonics": optimize_harmonics,
            "optimize_beta": optimize_beta,
            "optimize_means": optimize_means,
            "optimize_covariances": optimize_covariances,
            "eval_before": eval_before,
            "eval_after": eval_after,
            "eval_best_step": best_eval_step,
            "seed": post_opt_seed,
            "shuffle_views": shuffle_views,
            "harmonics_reg_weight": harmonics_reg_weight,
            "beta_reg_weight": beta_reg_weight,
            "train_supervision_views": len(train_supervision_views),
            "holdout_supervision_views": len(holdout_supervision_views),
            "checkpoint_fingerprint": self._checkpoint_fingerprint(),
        }

        print(
            f"[VA][POST][SUMMARY] {dataset_key}: mode={mode}, steps={steps}, "
            f"loss_start={cache['post_optimization']['loss_start']:.6f}, "
            f"loss_end={cache['post_optimization']['loss_end']:.6f}, "
            f"eval_mse_before={eval_before['mse']:.6f}, eval_mse_after={eval_after['mse']:.6f}, "
            f"eval_psnr_before={eval_before['psnr']:.4f}, eval_psnr_after={eval_after['psnr']:.4f}, "
            f"eval_render_ms_before={eval_before['render_avg_ms']:.2f}, "
            f"eval_render_ms_after={eval_after['render_avg_ms']:.2f}, "
            f"shuffle_views={shuffle_views}, harm_reg={harmonics_reg_weight:.6f}, "
            f"beta_reg={beta_reg_weight:.6f}, "
            f"means_reg={means_reg_weight:.6f}, means_delta_max={means_delta_max:.8f}, "
            f"means_delta_l2_mean={cache['post_optimization']['means_delta_l2_mean_observed']:.8f}, "
            f"means_delta_l2_max={cache['post_optimization']['means_delta_l2_max_observed']:.8f}, "
            f"best_step={best_eval_step}, train_views={len(train_supervision_views)}, "
            f"holdout_views={len(holdout_supervision_views)}, "
            f"ckpt_sha16={cache['post_optimization']['checkpoint_fingerprint']['sha256_16']}"
        )

    @staticmethod
    def _va_post_opt_flags(base_mode: str) -> tuple[bool, bool, bool, bool]:
        optimize_harmonics = base_mode in {"harmonics", "harmonics_beta", "harmonics_covariances", "all"}
        optimize_beta = base_mode in {
            "beta",
            "beta_only",
            "harmonics_beta",
            "beta_covariances_only",
            "beta_means_covariances",
            "all",
        }
        optimize_means = base_mode in {"means_only", "means_covariances", "beta_means_covariances", "all"}
        optimize_covariances = base_mode in {
            "harmonics_covariances",
            "covariances_only",
            "beta_covariances_only",
            "means_covariances",
            "beta_means_covariances",
            "all",
        }
        return optimize_harmonics, optimize_beta, optimize_means, optimize_covariances

    def _va_build_single_pseudo_target(
        self,
        cache: dict[str, Any],
        target_extrinsics: Tensor,
        dataset_key: str,
        target_view_id: int,
        target_image: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        supervision_views = cache.get("supervision_views", [])
        if not supervision_views:
            raise RuntimeError("test-time pseudo target requires supervision_views in fused cache")
        bbox = cache.get("bbox", {})
        voxel_size = float(cache.get("voxel_size", bbox.get("voxel_size", 0.001)))
        slab_half_width_voxels = float(
            getattr(self.test_cfg, "test_time_anchor_slab_half_width_voxels", 2.0)
        )
        selection = select_anchor(
            supervision_views=supervision_views,
            target_c2w=target_extrinsics,
            mode=str(getattr(self.test_cfg, "test_time_anchor_mode", "nearest")),
            dataset_key=dataset_key,
            target_view_id=target_view_id,
            seed=int(getattr(self.test_cfg, "test_time_anchor_seed", 0)),
            fov_x=bbox.get("fov_x", [-0.02, 0.02]),
            fov_z=bbox.get("fov_z", [0.0, 0.077]),
            slab_half_thickness_m=slab_half_width_voxels * voxel_size,
            sample_side=int(
                getattr(self.test_cfg, "test_time_anchor_overlap_sample_side", 32)
            ),
            target_image=target_image,
            appearance_pool_size=int(
                getattr(self.test_cfg, "test_time_anchor_appearance_pool_size", 16)
            ),
            far_min_rank_fraction=float(
                getattr(self.test_cfg, "test_time_anchor_far_min_rank_fraction", 0.5)
            ),
            controlled_distance_min_gap_m=float(
                getattr(
                    self.test_cfg,
                    "test_time_anchor_controlled_distance_min_gap_m",
                    0.005,
                )
            ),
            controlled_distance_max_rotation_gap_deg=float(
                getattr(
                    self.test_cfg,
                    "test_time_anchor_controlled_distance_max_rotation_gap_deg",
                    0.5,
                )
            ),
            controlled_rotation_max_distance_gap_m=float(
                getattr(
                    self.test_cfg,
                    "test_time_anchor_controlled_rotation_max_distance_gap_m",
                    0.003,
                )
            ),
            controlled_rotation_min_gap_deg=float(
                getattr(
                    self.test_cfg,
                    "test_time_anchor_controlled_rotation_min_gap_deg",
                    1.0,
                )
            ),
            compute_appearance_diagnostics=bool(
                getattr(
                    self.test_cfg,
                    "test_time_anchor_compute_appearance_diagnostics",
                    True,
                )
            ),
        )
        selected_view = supervision_views[selection.index]
        pseudo = (
            selected_view["image"]
            .float()
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
            .clone()
        )
        metadata: dict[str, Any] = {
            "anchor_mode": str(
                getattr(self.test_cfg, "test_time_anchor_mode", "nearest")
            ),
            "anchor_source_view": int(selected_view["view_id"]),
            "anchor_rank_by_translation": selection.rank_by_translation,
            "anchor_rank_by_rotation": selection.rank_by_rotation,
            "anchor_appearance_ncc": selection.appearance_ncc,
            "anchor_rank_by_appearance": selection.rank_by_appearance,
            "anchor_candidate_pool_size": selection.candidate_pool_size,
            "anchor_selection_uses_target_image": selection.selection_uses_target_image,
            "anchor_matched_pair_translation_gap_m": (
                selection.matched_pair_translation_gap_m
            ),
            "anchor_matched_pair_rotation_gap_deg": (
                selection.matched_pair_rotation_gap_deg
            ),
            "anchor_matched_pair_normal_gap_deg": (
                selection.matched_pair_normal_gap_deg
            ),
            "anchor_matched_pair_ncc_gap": selection.matched_pair_ncc_gap,
            "slab_half_width_voxels": slab_half_width_voxels,
            **selection.geometry.to_dict(),
        }
        true_target_pose = cache.get("_tracking_gt_pose")
        true_anchor_pose = selected_view.get("extrinsics_gt")
        if true_target_pose is not None and true_anchor_pose is not None:
            true_geometry = compute_anchor_geometry(
                true_target_pose,
                true_anchor_pose,
                fov_x=bbox.get("fov_x", [-0.02, 0.02]),
                fov_z=bbox.get("fov_z", [0.0, 0.077]),
                slab_half_thickness_m=slab_half_width_voxels * voxel_size,
                sample_side=int(
                    getattr(
                        self.test_cfg,
                        "test_time_anchor_overlap_sample_side",
                        32,
                    )
                ),
            )
            metadata.update(
                {
                    f"true_{key}": value
                    for key, value in true_geometry.to_dict().items()
                }
            )
        return pseudo, metadata

    def _va_eval_render_against_target(self, output_color: Tensor, target: Tensor) -> tuple[float, float]:
        pred = output_color[0]
        gt = target
        if gt.shape[1] == 1 and pred.shape[1] == 3:
            pred = pred.mean(dim=1, keepdim=True)
        elif gt.shape[1] == 3 and pred.shape[1] == 1:
            gt = gt.mean(dim=1, keepdim=True)
        return (
            float(compute_psnr(gt, pred).mean().detach().cpu()),
            float(compute_ssim(gt, pred).mean().detach().cpu()),
        )

    def _va_run_test_time_single_view_optimization(
        self,
        dataset_key: str,
        cache: dict[str, Any],
        batch: dict[str, Any],
        raw_view_id: int,
    ) -> Optional[GaussiansType]:
        mode = str(getattr(self.test_cfg, "post_optimization_mode", "")).lower()
        if mode != "test_time" and not mode.startswith("test_time_"):
            return None

        selected_view_id = int(getattr(self.test_cfg, "test_time_view_id", -1))
        if selected_view_id >= 0 and raw_view_id != selected_view_id:
            return None

        base_mode = str(getattr(self.test_cfg, "test_time_optimize_mode", "means_covariances")).lower()
        if mode.startswith("test_time_") and len(mode) > len("test_time_"):
            base_mode = mode[len("test_time_"):]
        valid_modes = {
            "harmonics",
            "beta",
            "beta_only",
            "harmonics_beta",
            "harmonics_covariances",
            "covariances_only",
            "beta_covariances_only",
            "means_only",
            "means_covariances",
            "beta_means_covariances",
            "all",
        }
        if base_mode not in valid_modes:
            print(f"[VA][TT] {dataset_key}: unknown test-time mode '{base_mode}', skip")
            return None

        steps = int(getattr(self.test_cfg, "test_time_steps", -1))
        if steps < 0:
            steps = int(getattr(self.test_cfg, "post_optimization_steps", 0))
        if steps <= 0:
            print(f"[VA][TT] {dataset_key}: steps <= 0, skip")
            return None

        optimize_harmonics, optimize_beta, optimize_means, optimize_covariances = self._va_post_opt_flags(base_mode)
        base = gaussian_scene(cache, self.device, self.test_cfg.test_time_keep_gpu_cache)
        base_means, base_covs, base_harm, base_beta, base_opac = [
            value.detach() for value in (base.means, base.covariances, base.harmonics, base.beta, base.opacities)]

        full_gaussian_count = int(base_means.shape[1])
        regularization_fraction = 1.0
        if self.test_cfg.test_time_visible_only:
            if optimize_means or optimize_covariances:
                raise ValueError("Visible-only RAA requires fixed geometry")
            with torch.no_grad():
                probe = self.decoder.forward(
                    GaussiansType(base_means, base_covs, base_harm, base_beta, base_opac),
                    batch["target"]["extrinsics"].float(), batch["target"]["intrinsics"].float(),
                    batch["target"]["near"].squeeze(-1).float(), batch["target"]["far"].squeeze(-1).float(),
                    batch["target"]["image"].shape[-2:], "depth")
                visible = probe.radii[0, 0] > 0
                if visible.ndim > 1:
                    visible = visible.any(dim=-1)
                indices = torch.nonzero(visible, as_tuple=False).flatten()
            if indices.numel():
                base_means, base_covs, base_harm, base_beta, base_opac = [
                    value[:, indices].contiguous() for value in (base_means, base_covs, base_harm, base_beta, base_opac)]
                regularization_fraction = int(indices.numel()) / full_gaussian_count

        params = []
        harmonics_param = nn.Parameter(base_harm.clone()) if optimize_harmonics else None
        means_param = nn.Parameter(base_means.clone()) if optimize_means else None
        beta_param = nn.Parameter(base_beta.clone()) if optimize_beta else None
        covariances_param = nn.Parameter(base_covs.clone()) if optimize_covariances else None
        if harmonics_param is not None:
            params.append({"params": [harmonics_param], "lr": float(self.test_cfg.post_optimization_lr_harmonics)})
        if means_param is not None:
            params.append({"params": [means_param], "lr": float(getattr(self.test_cfg, "post_optimization_lr_means", 1e-5))})
        if beta_param is not None:
            params.append({"params": [beta_param], "lr": float(getattr(self.test_cfg, "post_optimization_lr_beta", 1e-3))})
        if covariances_param is not None:
            params.append({"params": [covariances_param], "lr": float(self.test_cfg.post_optimization_lr_covariances)})
        if not params:
            print(f"[VA][TT] {dataset_key}: no trainable params for mode '{base_mode}', skip")
            return None

        target = batch["target"]["image"][0].to(self.device).clone()
        target_extrinsics = batch["target"]["extrinsics"].to(self.device).float().clone()
        target_intrinsics = batch["target"]["intrinsics"].to(self.device).float().clone()
        target_near = batch["target"]["near"].to(self.device).squeeze(-1).float().clone()
        target_far = batch["target"]["far"].to(self.device).squeeze(-1).float().clone()
        pseudo_target, anchor_metadata = self._va_build_single_pseudo_target(
            cache,
            batch["target"]["extrinsics"][0, 0],
            dataset_key,
            raw_view_id,
            target_image=batch["target"]["image"][0, 0],
        )
        cache["_raa_current_anchor"] = anchor_metadata
        eval_interval = max(1, int(getattr(self.test_cfg, "test_time_eval_interval", 50)))
        means_reg_weight = float(getattr(self.test_cfg, "post_optimization_means_reg_weight", 1e-2))
        means_delta_max = float(
            getattr(
                self.test_cfg,
                "test_time_means_delta_max",
                getattr(self.test_cfg, "post_optimization_means_delta_max", 7.5e-5),
            )
        )
        covariance_reg_weight = float(getattr(self.test_cfg, "post_optimization_covariance_reg_weight", 1e-4))
        harmonics_reg_weight = float(getattr(self.test_cfg, "post_optimization_harmonics_reg_weight", 0.0))
        beta_reg_weight = float(getattr(self.test_cfg, "post_optimization_beta_reg_weight", 0.0))
        optimizer = torch.optim.Adam(params, betas=(self.test_cfg.test_time_adam_beta1, 0.999))
        best_loss = float("inf")
        best_state: dict[str, Tensor] = {}

        def _current_gaussians() -> GaussiansType:
            return GaussiansType(
                means_param if means_param is not None else base_means,
                covariances_param if covariances_param is not None else base_covs,
                harmonics_param if harmonics_param is not None else base_harm,
                beta_param if beta_param is not None else base_beta,
                base_opac,
            )

        def _loss_terms(color: Tensor):
            data_loss = self._mse_channel_aligned(color, pseudo_target)
            loss = data_loss
            harmonics_reg_mse = (
                F.mse_loss(harmonics_param, base_harm) * regularization_fraction
                if harmonics_param is not None
                else loss.new_zeros(())
            )
            beta_reg_mse = (
                F.mse_loss(beta_param, base_beta) * regularization_fraction
                if beta_param is not None
                else loss.new_zeros(())
            )
            if harmonics_param is not None and harmonics_reg_weight > 0.0:
                loss = loss + harmonics_reg_weight * harmonics_reg_mse
            if beta_param is not None and beta_reg_weight > 0.0:
                loss = loss + beta_reg_weight * beta_reg_mse
            if means_param is not None and means_reg_weight > 0.0:
                means_delta = means_param - base_means
                if means_delta_max > 0.0:
                    means_delta = means_delta / means_delta_max
                loss = loss + means_reg_weight * means_delta.square().mean()
            if covariances_param is not None:
                loss = loss + covariance_reg_weight * F.mse_loss(covariances_param, base_covs)
            return data_loss, harmonics_reg_mse, beta_reg_mse, loss

        best_loss_parts: dict[str, float] = {}

        def _snapshot_best(loss_terms) -> None:
            nonlocal best_loss, best_state, best_loss_parts
            loss_value = float(loss_terms[-1].detach().cpu())
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite RAA objective")
            if loss_value < best_loss:
                best_loss_parts = {
                    key: float(value.detach().cpu())
                    for key, value in zip(
                        ("data_loss", "harmonics_reg_mse", "beta_reg_mse", "total_loss"),
                        loss_terms,
                    )
                }
                best_loss = loss_value
                best_state = {
                    "means": (means_param.detach().clone() if means_param is not None else base_means),
                    "covs": (covariances_param.detach().clone() if covariances_param is not None else base_covs),
                    "harm": (harmonics_param.detach().clone() if harmonics_param is not None else base_harm),
                    "beta": (beta_param.detach().clone() if beta_param is not None else base_beta),
                }

        print(
            f"[VA][TT] {dataset_key}: view={raw_view_id}, "
            f"pseudo_source={anchor_metadata['anchor_source_view']}, "
            f"anchor_mode={anchor_metadata['anchor_mode']}, "
            f"dist={anchor_metadata['translation_m']:.6f}, "
            f"rot={anchor_metadata['rotation_deg']:.3f}, "
            f"normal={anchor_metadata['normal_angle_deg']:.3f}, "
            f"overlap={anchor_metadata['slab_overlap']:.4f}, "
            f"mode={base_mode}, steps={steps}, harm_reg={harmonics_reg_weight:.6g}, "
            f"beta_reg={beta_reg_weight:.6g}, means_delta_max={means_delta_max:.8f}"
        )

        last_loss_parts: dict[str, float] = {}
        with torch.enable_grad():
            for step in range(steps):
                gaussians = _current_gaussians()
                optimizer.zero_grad(set_to_none=True)
                output = self.decoder.forward(
                    gaussians,
                    target_extrinsics,
                    target_intrinsics,
                    target_near,
                    target_far,
                    target.shape[-2:],
                    "depth",
                )
                loss_terms = _loss_terms(output.color)
                _snapshot_best(loss_terms)
                loss = loss_terms[-1]
                loss.backward()
                optimizer.step()
                if beta_param is not None:
                    with torch.no_grad():
                        beta_param.clamp_(0.0, 1.0)
                if means_param is not None and means_delta_max > 0.0:
                    with torch.no_grad():
                        delta = (means_param - base_means).clamp(
                            min=-means_delta_max,
                            max=means_delta_max,
                        )
                        means_param.copy_(base_means + delta)

                if (step + 1) == 1 or (step + 1) % eval_interval == 0 or (step + 1) == steps:
                    with torch.no_grad():
                        probe = self.decoder.forward(
                            _current_gaussians(),
                            target_extrinsics,
                            target_intrinsics,
                            target_near,
                            target_far,
                            target.shape[-2:],
                            "depth",
                        )
                        probe_terms = _loss_terms(probe.color)
                        _snapshot_best(probe_terms)
                        last_loss_parts = {
                            key: float(value.detach().cpu())
                            for key, value in zip(
                                ("data_loss", "harmonics_reg_mse", "beta_reg_mse", "total_loss"),
                                probe_terms,
                            )
                        }
                        loss_value = last_loss_parts["total_loss"]
                        tgt_psnr, tgt_ssim = self._va_eval_render_against_target(probe.color, target)
                    print(
                        f"[VA][TT] {dataset_key}: view={raw_view_id}, step={step + 1}/{steps}, "
                        f"data_loss={last_loss_parts['data_loss']:.6f}, "
                        f"harm_reg_mse={last_loss_parts['harmonics_reg_mse']:.6g}, "
                        f"beta_reg_mse={last_loss_parts['beta_reg_mse']:.6g}, "
                        f"total_loss={loss_value:.6f}, target_psnr={tgt_psnr:.4f}, "
                        f"target_ssim={tgt_ssim:.6f}"
                    )

        final_means = best_state.get("means", base_means)
        final_covs = best_state.get("covs", base_covs)
        final_harm = best_state.get("harm", base_harm)
        final_beta = best_state.get("beta", base_beta)
        final_means_delta = (final_means - base_means).detach()
        final_means_delta_l2 = torch.linalg.norm(final_means_delta, dim=-1)
        final_harm_delta = (final_harm - base_harm).detach()
        final_beta_delta = (final_beta - base_beta).detach()
        adaptation_metadata = {
            "harmonics_reg_weight": harmonics_reg_weight,
            "beta_reg_weight": beta_reg_weight,
            "optimization_mode": base_mode,
            "optimize_harmonics": optimize_harmonics,
            "optimize_beta": optimize_beta,
            "harmonics_delta_mse": float((final_harm_delta.square().mean() * regularization_fraction).cpu()),
            "harmonics_delta_abs_mean": float((final_harm_delta.abs().mean() * regularization_fraction).cpu()),
            "harmonics_delta_abs_max": float(final_harm_delta.abs().max().cpu()),
            "beta_delta_mse": float((final_beta_delta.square().mean() * regularization_fraction).cpu()),
            "beta_delta_abs_mean": float((final_beta_delta.abs().mean() * regularization_fraction).cpu()),
            "beta_delta_abs_max": float(final_beta_delta.abs().max().cpu()),
            **best_loss_parts,
        }
        anchor_metadata.update(adaptation_metadata)
        print(
            f"[VA][TT][SUMMARY] {dataset_key}: view={raw_view_id}, mode={base_mode}, "
            f"best_total_loss={best_loss:.6f}, "
            f"pseudo_source={anchor_metadata['anchor_source_view']}, "
            f"harm_delta_mse={adaptation_metadata['harmonics_delta_mse']:.6g}, "
            f"beta_delta_mse={adaptation_metadata['beta_delta_mse']:.6g}, "
            f"means_delta_l2_mean={float(final_means_delta_l2.mean().detach().cpu()):.8f}, "
            f"means_delta_l2_max={float(final_means_delta_l2.max().detach().cpu()):.8f}"
        )
        return GaussiansType(final_means, final_covs, final_harm, final_beta, base_opac)

    def training_step(self, batch, batch_idx):
        # combine batch from different dataloaders
        if isinstance(batch, list):
            batch_combined = None
            for batch_per_dl in batch:
                if batch_combined is None:
                    batch_combined = batch_per_dl
                else:
                    for k in batch_combined.keys():
                        if isinstance(batch_combined[k], list):
                            batch_combined[k] += batch_per_dl[k]
                        elif isinstance(batch_combined[k], dict):
                            for kk in batch_combined[k].keys():
                                batch_combined[k][kk] = torch.cat([batch_combined[k][kk], batch_per_dl[k][kk]], dim=0)
                        else:
                            raise NotImplementedError
            batch = batch_combined
        _, _, _, h, w = batch["context"]["image"].shape

        # Run the model.
        visualization_dump = None
        if self.distiller is not None:
            visualization_dump = {}

        b, v, _, _ = batch["target"]["extrinsics"].shape
        is_mvc = batch.get("_mvc", False)
        if isinstance(is_mvc, torch.Tensor):
            is_mvc = is_mvc.item()
        is_mvc_v2 = batch.get("_mvc_v2", False)
        if isinstance(is_mvc_v2, torch.Tensor):
            is_mvc_v2 = is_mvc_v2.item()
        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            mode_str = "mvc_v2" if is_mvc_v2 else ("mvc" if is_mvc else "train")
            ctx_v = batch["context"]["image"].shape[1]
            self._console_print(
                f"train step {self.global_step}; entering training_step; "
                f"mode={mode_str}; ctx_V={ctx_v}; tgt_V={v}"
            )

        # Stage 1: Encoder forward with FP16 (autocast)
        # Input batch["context"]: [B, V, P, ...] -> Output gaussians: [B*V, G, ...]
        try:

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                gaussians = self.encoder(batch["context"], self.global_step, visualization_dump=visualization_dump)
                premerge_gaussians = gaussians
        except Exception as exc:
            raise RuntimeError(
                f"Encoder forward failed at training step {self.global_step}"
            ) from exc

        # VERIFY INDEPENDENT GAUSSIANS:
        if self.global_step % 100 == 0:
            mode_str = "[MVC-v2]" if is_mvc_v2 else ("[MVC]" if is_mvc else "[TRAIN]")
            ctx_v = batch["context"]["image"].shape[1]
            self._console_print(
                f"{mode_str} Step {self.global_step}: "
                f"Batch=[B={b}, ctx_V={ctx_v}, tgt_V={v}], "
                f"Gaussians shape={gaussians.means.shape}, "
                f"context_views={batch['context']['index'].shape if 'index' in batch['context'] else 'N/A'}"
            )
            if is_mvc_v2 and "_mvc_v2_source_view_ids" in batch and "_mvc_v2_target_view_ids" in batch:
                self._console_print(
                    f"[MVC-v2] n_views={int(batch.get('_mvc_v2_n_views', torch.tensor([ctx_v], device=self.device))[0].item())} "
                    f"source_view_ids={batch['_mvc_v2_source_view_ids'][0].tolist()} "
                    f"target_view_ids={batch['_mvc_v2_target_view_ids'][0].tolist()}"
                )

        consistency_stats = None
        consistency_interval = max(int(self.train_cfg.consistency_loss_interval), 1)
        consistency_enabled = (
            is_mvc_v2
            and (
                self.train_cfg.consistency_beta_var_weight > 0
                or self.train_cfg.consistency_intensity_var_weight > 0
                or self.train_cfg.consistency_center_var_weight > 0
                or self.train_cfg.consistency_scale_var_weight > 0
            )
        )
        if consistency_enabled and (self.global_step % consistency_interval == 0):
            consistency_stats = self._compute_cross_view_consistency_stats(
                gaussians,
                batch,
                compute_trace=False,
                max_overlap_blocks=int(self.train_cfg.consistency_loss_max_overlap_blocks),
            )
            if consistency_stats is not None:
                self.log("train/consistency/intensity_var", consistency_stats["intensity_var"])
                self.log("train/consistency/overlap_blocks", consistency_stats["overlap_blocks"])
                if "beta_var" in consistency_stats:
                    self.log("train/consistency/beta_var", consistency_stats["beta_var"])
                if "center_var" in consistency_stats:
                    self.log("train/consistency/center_var", consistency_stats["center_var"])
                if "scale_var" in consistency_stats:
                    self.log("train/consistency/scale_var", consistency_stats["scale_var"])

        # ------------------------------------------------------------------
        # MVC v2: merge independently predicted Gaussians before rendering.
        # Each view produced Gaussians independently. Now merge:
        #   - Same block position → average Gaussian parameters
        #   - Different block positions → concatenate
        # Result: one shared Gaussian set [B=1, G_merged, ...] for all views.
        # Decoder will auto-broadcast to V target views.
        # ------------------------------------------------------------------
        if is_mvc_v2:
            gaussians = self._merge_gaussians_mvc_v2(
                gaussians, batch, b, v
            )
        
        # Stage 2: Decoder (rendering) - CUDA kernel auto-converts to FP32
        # Decoder receives [B*V, ...] gaussians and [B, V, ...] extrinsics
        # It reshapes extrinsics to (b v) format internally, so:
        # - Gaussian [0] renders with camera [0] (view 0)
        # - Gaussian [1] renders with camera [1] (view 1)
        # This ensures independent per-view rendering
        output = self.decoder.forward(
            gaussians,
            batch["target"]["extrinsics"],
            batch["target"]["intrinsics"],
            batch["target"]["near"].squeeze(-1),
            batch["target"]["far"].squeeze(-1),
            (h, w),
            depth_mode=self.train_cfg.depth_mode,
        )
        target_gt = batch["target"]["image"]

        # Compute metrics.
        # Ensure channel alignment: if target is 1-channel, replicate to 3-channel
        target_for_metrics = target_gt
        if target_for_metrics.shape[2] == 1 and output.color.shape[2] == 3:
            target_for_metrics = repeat(target_for_metrics, "b v 1 h w -> b v 3 h w")
        elif target_for_metrics.shape[2] == 3 and output.color.shape[2] == 1:
            # Convert to grayscale by averaging channels
            target_for_metrics = target_for_metrics.mean(dim=2, keepdim=True)
        
        psnr_probabilistic = compute_psnr(
            rearrange(target_for_metrics, "b v c h w -> (b v) c h w"),
            rearrange(output.color, "b v c h w -> (b v) c h w"),
        )
        self.log("train/psnr_probabilistic", psnr_probabilistic.mean())

        # Stage 3: Loss computation with FP16 (autocast)
        with torch.amp.autocast("cuda", enabled=self.use_amp):
            total_loss = 0
            for loss_fn in self.losses:
                loss = loss_fn.forward(output, batch, gaussians, self.global_step)
                self.log(f"loss/{loss_fn.name}", loss)
                total_loss = total_loss + loss

            if consistency_stats is not None:
                beta_loss = consistency_stats.get("beta_var")
                intensity_loss = consistency_stats["intensity_var"]
                consistency_loss = intensity_loss * self.train_cfg.consistency_intensity_var_weight
                if beta_loss is not None:
                    consistency_loss = consistency_loss + beta_loss * self.train_cfg.consistency_beta_var_weight
                center_loss = consistency_stats.get("center_var")
                center_weight = float(self.train_cfg.consistency_center_var_weight)
                if (
                    center_loss is not None
                    and center_weight > 0
                    and self.global_step >= int(self.train_cfg.consistency_center_start_step)
                ):
                    consistency_loss = consistency_loss + center_loss * center_weight
                    self.log("loss/consistency_center_var", center_loss)
                scale_loss = consistency_stats.get("scale_var")
                scale_weight = float(self.train_cfg.consistency_scale_var_weight)
                if (
                    scale_loss is not None
                    and scale_weight > 0
                    and self.global_step >= int(self.train_cfg.consistency_scale_start_step)
                ):
                    consistency_loss = consistency_loss + scale_loss * scale_weight
                    self.log("loss/consistency_scale_var", scale_loss)
                self.log("loss/consistency_intensity_var", intensity_loss)
                if beta_loss is not None:
                    self.log("loss/consistency_beta_var", beta_loss)
                self.log("loss/consistency_total", consistency_loss)
                total_loss = total_loss + consistency_loss

            center_anchor_loss = getattr(premerge_gaussians, "center_anchor_loss", None)
            center_anchor_weight = self._scheduled_center_anchor_weight()
            if center_anchor_loss is not None and center_anchor_weight > 0:
                weighted_center_anchor = center_anchor_loss * center_anchor_weight
                self.log("loss/center_anchor", center_anchor_loss)
                self.log("loss/center_anchor_weighted", weighted_center_anchor)
                self.log("train/center_anchor_weight", center_anchor_weight)
                total_loss = total_loss + weighted_center_anchor
                for name in (
                    "center_offset_l2_mean_voxels",
                    "center_offset_l2_p95_voxels",
                    "center_offset_l2_max_voxels",
                    "center_offset_over_half_voxel_ratio",
                    "center_offset_over_one_voxel_ratio",
                ):
                    value = getattr(premerge_gaussians, name, None)
                    if value is not None:
                        self.log(f"train/{name}", value)

            scale_anchor_loss = getattr(premerge_gaussians, "scale_anchor_loss", None)
            scale_anchor_weight = self._scheduled_scale_anchor_weight()
            if scale_anchor_loss is not None and scale_anchor_weight > 0:
                weighted_scale_anchor = scale_anchor_loss * scale_anchor_weight
                self.log("loss/scale_anchor", scale_anchor_loss)
                self.log("loss/scale_anchor_weighted", weighted_scale_anchor)
                self.log("train/scale_anchor_weight", scale_anchor_weight)
                total_loss = total_loss + weighted_scale_anchor
                for name in (
                    "scale_ratio_mean",
                    "scale_ratio_std",
                    "scale_ratio_min",
                    "scale_ratio_max",
                    "scale_log_ratio_abs_p95",
                    "scale_log_ratio_abs_max",
                ):
                    value = getattr(premerge_gaussians, name, None)
                    if value is not None:
                        self.log(f"train/{name}", value)

            # distillation
            if self.distiller is not None and self.global_step <= self.train_cfg.distill_max_steps:
                with torch.no_grad():
                    pseudo_gt1, pseudo_gt2 = self.distiller(batch["target"], False)
                distillation_loss = self.distiller_loss(pseudo_gt1['pts3d'], pseudo_gt2['pts3d'],
                                                        visualization_dump['means'][:, 0].squeeze(-2),
                                                        visualization_dump['means'][:, 1].squeeze(-2),
                                                        pseudo_gt1['conf'], pseudo_gt2['conf'], disable_view1=False) * 0.1
                self.log("loss/distillation_loss", distillation_loss)
                total_loss = total_loss + distillation_loss


        self.log("loss/total", total_loss)
        
        # Manual optimization with GradScaler for AMP
        opt = self.optimizers()
        opt.zero_grad()

        self.scaler.scale(total_loss).backward()
        
        # Manual gradient clipping (replaces Lightning's automatic clipping)
        self.scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)

        self.scaler.step(opt)
        self.scaler.update()

        # Step the learning rate scheduler
        sch = self.lr_schedulers()
        if sch is not None:
            sch.step()

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            center_msg = ""
            center_anchor_loss = getattr(premerge_gaussians, "center_anchor_loss", None)
            if center_anchor_loss is not None:
                center_p95 = getattr(premerge_gaussians, "center_offset_l2_p95_voxels", None)
                center_max = getattr(premerge_gaussians, "center_offset_l2_max_voxels", None)
                center_msg = (
                    f"; center_anchor={float(center_anchor_loss.detach().cpu()):.6f}"
                    f"; center_p95_vox={float(center_p95.detach().cpu()) if center_p95 is not None else float('nan'):.6f}"
                    f"; center_max_vox={float(center_max.detach().cpu()) if center_max is not None else float('nan'):.6f}"
                )
            scale_msg = ""
            scale_anchor_loss = getattr(premerge_gaussians, "scale_anchor_loss", None)
            if scale_anchor_loss is not None:
                scale_ratio_min = getattr(premerge_gaussians, "scale_ratio_min", None)
                scale_ratio_max = getattr(premerge_gaussians, "scale_ratio_max", None)
                scale_log_p95 = getattr(premerge_gaussians, "scale_log_ratio_abs_p95", None)
                scale_msg = (
                    f"; scale_anchor={float(scale_anchor_loss.detach().cpu()):.6f}"
                    f"; scale_ratio_min={float(scale_ratio_min.detach().cpu()) if scale_ratio_min is not None else float('nan'):.6f}"
                    f"; scale_ratio_max={float(scale_ratio_max.detach().cpu()) if scale_ratio_max is not None else float('nan'):.6f}"
                    f"; scale_log_p95={float(scale_log_p95.detach().cpu()) if scale_log_p95 is not None else float('nan'):.6f}"
                )
            self._console_print(
                f"train step {self.global_step}; "
                # f"scene = {[x[:20] for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"loss = {total_loss:.6f}"
                f"{center_msg}"
                f"{scale_msg}"
            )
        self.log("info/global_step", self.global_step)  # hack for ckpt monitor

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        return total_loss

    def test_step(self, batch, batch_idx):
        if "_stream_phase" in batch:
            return self._test_step_streaming_local_update(batch, batch_idx, int(batch["_stream_phase"].reshape(-1)[0].item()))
        # ------------------------------------------------------------------
        # Global volume test mode: two-phase approach
        # ------------------------------------------------------------------
        gv_phase = batch.get("_gv_phase", None)
        if gv_phase is not None:
            return self._test_step_global_volume(batch, batch_idx, gv_phase[0].item())

        # ------------------------------------------------------------------
        # View-aligned volume test mode: two-phase approach
        # ------------------------------------------------------------------
        va_phase = batch.get("_va_phase", None)
        if va_phase is not None:
            return self._test_step_view_aligned_volume(batch, batch_idx, va_phase[0].item())

        # Do NOT apply data_shim for ultrasound data (ImageNet normalization
        # is inappropriate for single-channel grayscale).  Keep aligned with
        # validation_step which also skips data_shim.
        # batch: BatchedExample = self.data_shim(batch)

        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1
        if batch_idx % 100 == 0:
            print(f"Test step {batch_idx:0>6}.")

        cfg = get_cfg()
        dataset_cfg = getattr(cfg, "dataset", None)
        ultrasound_cfg = getattr(dataset_cfg, "ultrasound", None)
        sv_timing_enabled = bool(
            getattr(ultrasound_cfg, "compare_single_view_timing", False)
        )
        sv_dataset_key = None
        sv_view_idx = None
        sv_total_views = None
        if sv_timing_enabled and "_sv_dataset_key" in batch:
            sv_dataset_key = batch["_sv_dataset_key"][0]
            sv_view_idx = int(batch["_sv_view_idx"][0].item())
            sv_total_views = int(batch["_sv_total_views"][0].item())

        encode_ms = None
        render_ms = None

        # ------------------------------------------------------------------
        # Forward pass — wrapped in autocast(enabled=False) + try/except
        # to match validation_step behaviour.
        # ------------------------------------------------------------------
        try:
            with torch.cuda.amp.autocast(enabled=False):
                # Encoder
                if sv_timing_enabled and torch.cuda.is_available():
                    torch.cuda.synchronize()
                encode_t0 = time.perf_counter()
                with self.benchmarker.time("encoder"):
                    gaussians = self.encoder(
                        batch["context"],
                        self.global_step,
                    )
                    # Ensure all tensors are FP32 (same as validation_step)
                    gaussians.means = gaussians.means.float()
                    gaussians.covariances = gaussians.covariances.float()
                    gaussians.harmonics = gaussians.harmonics.float()
                    gaussians.beta = gaussians.beta.float()
                    gaussians.opacities = gaussians.opacities.float()
                if sv_timing_enabled:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    encode_ms = (time.perf_counter() - encode_t0) * 1000.0

                print(f"[TEST] Step {batch_idx}: "
                      f"Encoder output shape: {gaussians.means.shape} "
                      f"(expected [B*V={b*v}, G, ...] for {v} independent views)")

                # Decoder — use *target* extrinsics (aligned with training_step
                # and validation_step; the old code incorrectly used context).
                if self.test_cfg.align_pose:
                    if sv_timing_enabled and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    render_t0 = time.perf_counter()
                    output = self.test_step_align(batch, gaussians)
                    if sv_timing_enabled:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        render_ms = (time.perf_counter() - render_t0) * 1000.0
                else:
                    if sv_timing_enabled and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    render_t0 = time.perf_counter()
                    with self.benchmarker.time("decoder", num_calls=v):
                        output = self.decoder.forward(
                            gaussians,
                            batch["target"]["extrinsics"].float(),
                            batch["target"]["intrinsics"].float(),
                            batch["target"]["near"].squeeze(-1).float(),
                            batch["target"]["far"].squeeze(-1).float(),
                            (h, w),
                            "depth",
                        )
                    if sv_timing_enabled:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        render_ms = (time.perf_counter() - render_t0) * 1000.0
        except Exception as exc:
            raise RuntimeError(f"Test forward failed at batch {batch_idx}") from exc

        # ------------------------------------------------------------------
        # Collect auxiliary outputs (depth / accum / src_img / masks)
        # — mirrors validation_step for rich visualisation.
        # ------------------------------------------------------------------
        output_color = output.color  # [B, V, 3, H, W]

        # Depth
        if output.depth is not None:
            output_depth = output.depth  # [B, V, H, W]
            depth_pred_raw = output_depth.unsqueeze(2)  # [B, V, 1, H, W]
            depth_pred = depth_pred_raw[0].repeat(1, 3, 1, 1)  # [V, 3, H, W]
        else:
            depth_pred = torch.zeros(v, 3, h, w, device=output_color.device)

        # Accum
        if output.accum is not None:
            output_accum = output.accum.unsqueeze(2) if output.accum.dim() == 4 else output.accum
        else:
            output_accum = None

        # Src img
        if output.src_img is not None:
            output_src_img = output.src_img.unsqueeze(2) if output.src_img.dim() == 4 else output.src_img
        else:
            output_src_img = None

        # Masks
        if output.masks is not None:
            output_masks = output.masks.unsqueeze(2) if output.masks.dim() == 4 else output.masks
        else:
            output_masks = None

        rgb_pred = output_color  # [B, V, 3, H, W]
        accum = output_accum if output_accum is not None else torch.zeros(b, v, 1, h, w, device=rgb_pred.device)
        src_img = output_src_img if output_src_img is not None else torch.zeros(b, v, 1, h, w, device=rgb_pred.device)
        mask_con = output_masks if output_masks is not None else torch.zeros(b, v, 1, h, w, device=rgb_pred.device, dtype=torch.bool)

        # ------------------------------------------------------------------
        # Helper — same as validation_step
        # ------------------------------------------------------------------
        def _to_chw(img: torch.Tensor) -> torch.Tensor:
            img = img.cpu()
            if img.dim() == 2:
                return img.unsqueeze(0)
            if img.dim() == 3:
                C, H, W = img.shape
                if C in (1, 3):
                    return img
                if img.shape[-1] in (1, 3):
                    return img.permute(2, 0, 1)
                raise ValueError(f"Cannot determine channel dimension: {img.shape}")
            raise ValueError(f"Unsupported image tensor shape: {img.shape}")

        def _ensure_chw_list(x):
            imgs = []
            if isinstance(x, torch.Tensor):
                if x.dim() == 4:
                    for img in x:
                        imgs.append(_to_chw(img.cpu()))
                else:
                    imgs.append(_to_chw(x.cpu()))
            else:
                for img in x:
                    imgs.append(_to_chw(img.cpu()))
            return imgs

        # ------------------------------------------------------------------
        # Point-area mask (per-view slice projection) — same as validation_step
        # ------------------------------------------------------------------
        mask_imgs_list = []
        for view_idx in range(v):
            g_means_view = gaussians.means[b * view_idx : b * (view_idx + 1)].squeeze(0)
            extrin_view = batch["target"]["extrinsics"][:, view_idx:view_idx+1, :, :]
            mask_img_view, _, _ = rasterize_slice_mask(
                g_means_view.unsqueeze(0),
                extrin_view,
            )
            mask_img_view = mask_img_view[0, 0]  # [3, H_mask, W_mask]
            mask_imgs_list.append(mask_img_view)
        mask_imgs = mask_imgs_list

        # Prepare vis tensors
        accum_vis = accum[0].repeat(1, 3, 1, 1)
        src_vis = src_img[0].repeat(1, 3, 1, 1)
        mask_con_vis = mask_con[0].float().repeat(1, 3, 1, 1)
        accum_imgs = _ensure_chw_list(accum_vis)
        src_imgs = _ensure_chw_list(src_vis)
        mask_con_imgs = _ensure_chw_list(mask_con_vis)

        # ------------------------------------------------------------------
        # Channel alignment for GT — ultrasound is 1-ch, decoder outputs 3-ch
        # ------------------------------------------------------------------
        rgb_gt = batch["target"]["image"][0]  # [V, C_gt, H, W]

        # ------------------------------------------------------------------
        # Compute scores (with channel-alignment, safe overlap access)
        # ------------------------------------------------------------------
        if self.test_cfg.compute_scores:
            # Safe overlap access (ultrasound dataset may not provide it)
            overlap = batch["context"].get("overlap", None)
            overlap_tag = get_overlap_tag(overlap[0]) if overlap is not None else None

            # Channel-align for metrics (same logic as training_step)
            rgb_gt_metric = rgb_gt
            rgb_pred_metric = rgb_pred[0]  # [V, 3, H, W]
            if rgb_gt_metric.shape[1] == 1 and rgb_pred_metric.shape[1] == 3:
                rgb_pred_metric = rgb_pred_metric.mean(dim=1, keepdim=True)  # [V, 1, H, W]
            elif rgb_gt_metric.shape[1] == 3 and rgb_pred_metric.shape[1] == 1:
                rgb_gt_metric = rgb_gt_metric.mean(dim=1, keepdim=True)

            all_metrics = {
                f"lpips_ours": compute_lpips(rgb_gt_metric, rgb_pred_metric).mean(),
                f"ssim_ours": compute_ssim(rgb_gt_metric, rgb_pred_metric).mean(),
                f"psnr_ours": compute_psnr(rgb_gt_metric, rgb_pred_metric).mean(),
            }
            methods = ['ours']

            self.log_dict(all_metrics)
            self.print_preview_metrics(all_metrics, methods, overlap_tag=overlap_tag)

        # ------------------------------------------------------------------
        # Opacity statistics (aligned with validation_step)
        # ------------------------------------------------------------------
        with torch.no_grad():
            try:
                opacity = gaussians.opacities.float().reshape(-1)
                self.log("test/opacity_mean", opacity.mean())
                self.log("test/opacity_p10", torch.quantile(opacity, 0.1))
                self.log("test/opacity_p50", torch.quantile(opacity, 0.5))
                self.log("test/opacity_p90", torch.quantile(opacity, 0.9))

                # Color observation from SH DC term:
                # gaussians.harmonics shape: [B*V, N, C, d_sh]
                # d_sh=0 is the DC color; average over C (RGB) to get grayscale-like value.
                color_dc = gaussians.harmonics.float()[..., 0]   # [B*V, N, C]
                color_gray = color_dc.mean(dim=-1).reshape(-1)   # [B*V*N]
                self.log("test/color_dc_mean", color_gray.mean())
                self.log("test/color_dc_p10", torch.quantile(color_gray, 0.1))
                self.log("test/color_dc_p50", torch.quantile(color_gray, 0.5))
                self.log("test/color_dc_p90", torch.quantile(color_gray, 0.9))
            except Exception:
                pass

        # ------------------------------------------------------------------
        # Save images / video / comparison  (with safe scene access)
        # ------------------------------------------------------------------
        scene = batch["scene"][0] if "scene" in batch and batch["scene"] else f"sample_{batch_idx:0>6}"
        name = get_cfg()["wandb"]["name"]
        path = self.test_cfg.output_path / name

        if self.test_cfg.save_image:
            for index, color, target in zip(
                batch["target"]["index"][0],
                output.color[0],
                batch["target"]["image"][0],
            ):
                save_image(color, path / scene / f"color/{index:0>6}.png")
                target_to_save = target if target.shape[0] == 3 else target.repeat(3, 1, 1)
                save_image(target_to_save, path / scene / f"target/{index:0>6}.png")

        if self.test_cfg.save_video:
            frame_str = "_".join([str(x.item()) for x in batch["context"]["index"][0]])
            save_video(
                [a for a in output.color[0]],
                path / "video" / f"{scene}_frame_{frame_str}.mp4",
            )

        if self.test_cfg.save_compare:
            # Build rich comparison image aligned with validation_step
            context_img = batch["context"]["image"][0]  # [V, C, H, W]
            context_img = context_img if context_img.shape[1] == 3 else context_img.repeat(1, 3, 1, 1)
            vis_rgb_gt = rgb_gt if rgb_gt.shape[1] == 3 else rgb_gt.repeat(1, 3, 1, 1)
            vis_rgb_pred = rgb_pred[0]
            if vis_rgb_pred.shape[1] == 1:
                vis_rgb_pred = vis_rgb_pred.repeat(1, 3, 1, 1)

            vis_depth_pred_list = _ensure_chw_list(depth_pred)

            comparison = hcat(
                add_label(vcat(*[context_img[i] for i in range(context_img.shape[0])]), "Context"),
                add_label(vcat(*[vis_rgb_gt[i] for i in range(vis_rgb_gt.shape[0])]), "Target (GT)"),
                add_label(vcat(*[vis_rgb_pred[i] for i in range(vis_rgb_pred.shape[0])]), "Target (Pred)"),
                add_label(vcat(*vis_depth_pred_list), "Depth (Pred)"),
                add_label(vcat(*accum_imgs), "Accumulation"),
                add_label(vcat(*src_imgs), "Src Imgs"),
                add_label(vcat(*mask_con_imgs), "Mask"),
                add_label(vcat(*mask_imgs), "Point Area"),
            )
            save_image(comparison, path / f"{scene}.png")

        if sv_timing_enabled and sv_dataset_key is not None and encode_ms is not None and render_ms is not None:
            self._sv_update_timing(
                dataset_key=sv_dataset_key,
                view_idx=sv_view_idx,
                total_views=sv_total_views,
                encode_ms=encode_ms,
                render_ms=render_ms,
            )

    def _sv_update_timing(self, dataset_key, view_idx, total_views, encode_ms, render_ms):
        """Record single-view timing and print per-dataset summary when complete."""
        if not hasattr(self, "_sv_timing"):
            self._sv_timing = {}

        rec = self._sv_timing.get(dataset_key)
        if rec is None:
            rec = {
                "encode_ms": [],
                "render_ms": [],
                "seen_view_idx": set(),
                "total_views": int(total_views) if total_views is not None else 0,
                "printed": False,
            }
            self._sv_timing[dataset_key] = rec

        rec["encode_ms"].append(float(encode_ms))
        rec["render_ms"].append(float(render_ms))
        if view_idx is not None:
            rec["seen_view_idx"].add(int(view_idx))
        if total_views is not None:
            rec["total_views"] = int(total_views)

        if (
            not rec["printed"]
            and rec["total_views"] > 0
            and len(rec["seen_view_idx"]) >= rec["total_views"]
        ):
            self._sv_print_timing_summary(dataset_key)

    def _sv_print_timing_summary(self, dataset_key):
        """Print timing summary for one dataset in single-view test mode."""
        rec = self._sv_timing[dataset_key]
        if rec["printed"]:
            return

        pred_total = sum(rec["encode_ms"])
        render_total = sum(rec["render_ms"])
        n = len(rec["encode_ms"])
        pred_avg = pred_total / n if n > 0 else 0.0
        render_avg = render_total / n if n > 0 else 0.0
        print(
            f"[SV][TIME][SUMMARY] {dataset_key}: "
            f"single_gaussian_pred_avg={pred_avg:.2f}ms, "
            f"all_view_pred_total={pred_total:.2f}ms, "
            f"render_total={render_total:.2f}ms, "
            f"render_avg_per_view={render_avg:.2f}ms"
        )
        rec["printed"] = True

    # ==================================================================
    # Global Volume Test  —  two-phase: encode blocks → render views
    # ==================================================================

    def _test_step_global_volume(self, batch, batch_idx, phase):
        """Handle global volume test mode (phase 0=encode, 1=render)."""
        import numpy as np

        if not hasattr(self, "_gv_cache"):
            self._gv_cache = {}

        dataset_key = batch["_gv_dataset_key"][0]
        novel_eval_flag = batch.get("_gv_novel_eval", None)
        if novel_eval_flag is None:
            novel_eval = False
        elif isinstance(novel_eval_flag, torch.Tensor):
            novel_eval = bool(novel_eval_flag.reshape(-1)[0].item())
        else:
            novel_eval = bool(novel_eval_flag)

        # --- Phase 0: ENCODE (accumulate Gaussians on CPU) ---
        if phase == 0:
            chunk_idx = batch["_gv_chunk_idx"][0].item()
            total_chunks = batch["_gv_total_chunks"][0].item()

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            encode_t0 = time.perf_counter()

            with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                gaussians = self.encoder(batch["context"], self.global_step)
                gaussians.means = gaussians.means.float()
                gaussians.covariances = gaussians.covariances.float()
                gaussians.harmonics = gaussians.harmonics.float()
                gaussians.beta = gaussians.beta.float()
                gaussians.opacities = gaussians.opacities.float()

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            encode_ms = (time.perf_counter() - encode_t0) * 1000.0

            if dataset_key not in self._gv_cache:
                self._gv_cache[dataset_key] = {
                    "means": [], "covariances": [], "harmonics": [], "beta": [], "opacities": [],
                    "block_centers": [],
                    "supervision_views": [],
                    "timing": {
                        "phase0_start": encode_t0,
                        "encode_ms": [],
                        "phase0_total_ms": 0.0,
                        "render_ms": [],
                        "render_total_ms": 0.0,
                        "fallback_count": 0,
                    },
                    "bbox": {
                        "world_min": batch["_gv_world_min"][0].cpu().numpy(),
                        "voxel_size": batch["_gv_voxel_size"][0].cpu().item(),
                        "grid_shape": batch["_gv_grid_shape"][0].cpu().tolist(),
                        "fov_x": batch["_gv_fov_x"][0].cpu().tolist(),
                        "fov_z": batch["_gv_fov_z"][0].cpu().tolist(),
                        "target_res_hw": list(batch["context"]["image"].shape[-2:]),
                    },
                }
                if novel_eval:
                    self._gv_cache[dataset_key]["novel_eval"] = {
                        "source_total_views": batch["_gv_source_total_views"][0].item(),
                        "novel_total_views": batch["_gv_novel_total_views"][0].item(),
                        "count": 0,
                        "psnr_sum": 0.0,
                        "ssim_sum": 0.0,
                        "lpips_sum": 0.0,
                    }

            cache = self._gv_cache[dataset_key]
            before_supervision = len(cache.get("supervision_views", []))
            self._gv_store_supervision_views_from_batch(cache, batch)
            after_supervision = len(cache.get("supervision_views", []))
            if after_supervision > before_supervision:
                print(
                    f"[GV-HB50][CACHE] {dataset_key}: "
                    f"stored {after_supervision} source supervision views"
                )
            cache["timing"]["encode_ms"].append(encode_ms)
            cache["means"].append(gaussians.means.cpu())
            cache["covariances"].append(gaussians.covariances.cpu())
            cache["harmonics"].append(gaussians.harmonics.cpu())
            cache["beta"].append(gaussians.beta.cpu())
            cache["opacities"].append(gaussians.opacities.cpu())
            # Store block centers for OOM frustum fallback
            cache["block_centers"].append(
                batch["context"]["centers"][0, 0].cpu()  # [P_chunk, 3]
            )

            if (chunk_idx + 1) % 5 == 0 or (chunk_idx + 1) == total_chunks:
                total_gs = sum(m.shape[1] for m in cache["means"])
                print(f"[GV] Encoding {dataset_key}: chunk {chunk_idx+1}/{total_chunks}, "
                      f"accumulated {total_gs} Gaussians, encode={encode_ms:.2f}ms")
            if chunk_idx + 1 == total_chunks:
                timing = cache["timing"]
                timing["phase0_total_ms"] = (time.perf_counter() - timing["phase0_start"]) * 1000.0
                avg_chunk_ms = (
                    sum(timing["encode_ms"]) / len(timing["encode_ms"])
                    if timing["encode_ms"] else 0.0
                )
                print(
                    f"[GV][TIME] {dataset_key} prediction: "
                    f"chunk_pred_avg={avg_chunk_ms:.2f}ms, "
                    f"full_scene_pred_total={timing['phase0_total_ms']:.2f}ms"
                )
            return

        # --- Phase 1: RENDER (use cached Gaussians) ---
        cache = self._gv_cache[dataset_key]
        view_idx = batch["_gv_view_idx"][0].item()
        total_views = batch["_gv_total_views"][0].item()
        raw_view_id = int(batch.get("_gv_raw_view_id", batch["target"]["index"]).reshape(-1)[0].item())
        post_mode = str(getattr(self.test_cfg, "post_optimization_mode", "")).lower()
        hb50_mode = self._tt_is_hb50_mode(post_mode)
        selected_test_time_view = int(getattr(self.test_cfg, "test_time_view_id", -1))
        if hb50_mode and selected_test_time_view >= 0 and raw_view_id != selected_test_time_view:
            if view_idx + 1 == total_views:
                del self._gv_cache[dataset_key]
                torch.cuda.empty_cache()
                print(f"[GV] Done with {dataset_key}, cache freed")
            return

        b, v, _, h, w = batch["target"]["image"].shape
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        render_t0 = time.perf_counter()

        def _try_render(gaussians_obj):
            return self.decoder.forward(
                gaussians_obj,
                batch["target"]["extrinsics"].float(),
                batch["target"]["intrinsics"].float(),
                batch["target"]["near"].squeeze(-1).float(),
                batch["target"]["far"].squeeze(-1).float(),
                (h, w),
                "depth",
            )

        # --- Attempt full-scene rendering ---
        output = None
        gaussians = None
        try:
            all_means = torch.cat(cache["means"], dim=1).to(self.device)
            all_covs = torch.cat(cache["covariances"], dim=1).to(self.device)
            all_harm = torch.cat(cache["harmonics"], dim=1).to(self.device)
            all_beta = torch.cat(cache["beta"], dim=1).to(self.device)
            all_opac = torch.cat(cache["opacities"], dim=1).to(self.device)

            gaussians = GaussiansType(all_means, all_covs, all_harm, all_beta, all_opac)
            with torch.inference_mode(False):
                hb50_gaussians = self._gv_run_test_time_harmonics_beta(
                    dataset_key,
                    cache,
                    batch,
                    raw_view_id,
                    gaussians,
                )
            if hb50_gaussians is not None:
                gaussians = hb50_gaussians
            output = _try_render(gaussians)

            if view_idx == 0:
                render_tag = "GV-HB50" if hb50_mode else "GV"
                print(f"[{render_tag}] Rendering {dataset_key}: full scene "
                      f"({all_means.shape[1]} Gaussians)")

        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"[GV] OOM rendering {dataset_key} view {view_idx} with full Gaussians, "
                  f"falling back to frustum filtering")
            torch.cuda.empty_cache()
            cache["timing"]["fallback_count"] += 1
            gaussians = None
            output = None

        # --- OOM fallback: frustum-filtered rendering ---
        if output is None:
            try:
                c2w = batch["target"]["extrinsics"][0, 0].cpu().numpy()
                all_centers = torch.cat(cache["block_centers"], dim=0).numpy()
                bbox_info = cache["bbox"]

                mask = self._gv_find_relevant_blocks(
                    c2w, all_centers,
                    np.asarray(bbox_info["world_min"]),
                    bbox_info["voxel_size"],
                    bbox_info["grid_shape"],
                    bbox_info["fov_x"],
                    bbox_info["fov_z"],
                    bbox_info.get("target_res_hw"),
                )

                # Map block mask → Gaussian mask (512 Gaussians per block)
                block_mask = np.repeat(mask, 512)
                block_mask_t = torch.from_numpy(block_mask).bool()

                all_means_cpu = torch.cat(cache["means"], dim=1)
                all_covs_cpu = torch.cat(cache["covariances"], dim=1)
                all_harm_cpu = torch.cat(cache["harmonics"], dim=1)
                all_beta_cpu = torch.cat(cache["beta"], dim=1)
                all_opac_cpu = torch.cat(cache["opacities"], dim=1)

                gaussians = GaussiansType(
                    all_means_cpu[:, block_mask_t].to(self.device),
                    all_covs_cpu[:, block_mask_t].to(self.device),
                    all_harm_cpu[:, block_mask_t].to(self.device),
                    all_beta_cpu[:, block_mask_t].to(self.device),
                    all_opac_cpu[:, block_mask_t].to(self.device),
                )
                n_filt = gaussians.means.shape[1]
                n_blocks = mask.sum()
                print(f"[GV] Frustum filtered: {n_filt}/{all_means_cpu.shape[1]} Gaussians "
                      f"({n_blocks}/{len(mask)} blocks)")

                output = _try_render(gaussians)

            except Exception as exc:
                raise RuntimeError(
                    f"Global-volume render failed for {dataset_key}, view {view_idx}"
                ) from exc

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        render_ms = (time.perf_counter() - render_t0) * 1000.0
        cache["timing"]["render_ms"].append(render_ms)

        # --- Metrics & visualisation (mirrors original test_step) ---
        output_color = output.color  # [B, V, 3, H, W]
        rgb_pred = output_color
        rgb_gt = batch["target"]["image"][0]  # [V, C_gt, H, W]
        all_metrics = None

        if self.test_cfg.compute_scores:
            rgb_gt_metric = rgb_gt
            rgb_pred_metric = rgb_pred[0]
            if rgb_gt_metric.shape[1] == 1 and rgb_pred_metric.shape[1] == 3:
                rgb_pred_metric = rgb_pred_metric.mean(dim=1, keepdim=True)
            elif rgb_gt_metric.shape[1] == 3 and rgb_pred_metric.shape[1] == 1:
                rgb_gt_metric = rgb_gt_metric.mean(dim=1, keepdim=True)

            all_metrics = {
                "lpips_ours": compute_lpips(rgb_gt_metric, rgb_pred_metric).mean(),
                "ssim_ours": compute_ssim(rgb_gt_metric, rgb_pred_metric).mean(),
                "psnr_ours": compute_psnr(rgb_gt_metric, rgb_pred_metric).mean(),
            }
            self.log_dict(all_metrics)
            if not novel_eval:
                self.print_preview_metrics(all_metrics, ["ours"])

        # Save images
        scene = batch.get("scene", [f"gv_{dataset_key}/{batch_idx:0>6}"])[0]
        name = get_cfg()["wandb"]["name"]
        path = self.test_cfg.output_path / name

        if novel_eval and all_metrics is not None:
            source_total = int(batch["_gv_source_total_views"][0].item())
            novel_total = int(batch["_gv_novel_total_views"][0].item())
            novel_stats = cache.setdefault("novel_eval", {
                "source_total_views": source_total,
                "novel_total_views": novel_total,
                "count": 0,
                "psnr_sum": 0.0,
                "ssim_sum": 0.0,
                "lpips_sum": 0.0,
            })
            raw_view_id = int(batch.get("_gv_raw_view_id", batch["target"]["index"]).reshape(-1)[0].item())
            psnr_val = float(all_metrics["psnr_ours"].detach().cpu())
            ssim_val = float(all_metrics["ssim_ours"].detach().cpu())
            lpips_val = float(all_metrics["lpips_ours"].detach().cpu())
            novel_stats["count"] += 1
            novel_stats["psnr_sum"] += psnr_val
            novel_stats["ssim_sum"] += ssim_val
            novel_stats["lpips_sum"] += lpips_val
            novel_tag = "GV-HB50" if hb50_mode else "GV-NOVEL"
            print(
                f"[{novel_tag}][VIEW] {dataset_key}: "
                f"view={raw_view_id}, psnr={psnr_val:.6f}, "
                f"ssim={ssim_val:.6f}, lpips={lpips_val:.6f}"
            )

        if self.test_cfg.save_image:
            for index, color, target in zip(
                batch["target"]["index"][0],
                output.color[0],
                batch["target"]["image"][0],
            ):
                save_image(color, path / scene / f"color/{index:0>6}.png")
                target_to_save = target if target.shape[0] == 3 else target.repeat(3, 1, 1)
                save_image(target_to_save, path / scene / f"target/{index:0>6}.png")

        if self.test_cfg.save_compare:
            context_img = batch["context"]["image"][0]
            context_img = context_img if context_img.shape[1] == 3 else context_img.repeat(1, 3, 1, 1)
            vis_rgb_gt = rgb_gt if rgb_gt.shape[1] == 3 else rgb_gt.repeat(1, 3, 1, 1)
            vis_rgb_pred = rgb_pred[0]
            if vis_rgb_pred.shape[1] == 1:
                vis_rgb_pred = vis_rgb_pred.repeat(1, 3, 1, 1)

            # Depth vis
            if output.depth is not None:
                depth_pred = output.depth.unsqueeze(2)[0].repeat(1, 3, 1, 1)
            else:
                depth_pred = torch.zeros(v, 3, h, w, device=output_color.device)

            def _to_chw_gv(img):
                img = img.cpu()
                if img.dim() == 2:
                    return img.unsqueeze(0)
                if img.dim() == 3:
                    return img if img.shape[0] in (1, 3) else img.permute(2, 0, 1)
                raise ValueError(f"Unsupported shape: {img.shape}")

            comparison = hcat(
                add_label(vcat(*[context_img[i] for i in range(context_img.shape[0])]), "Context"),
                add_label(vcat(*[vis_rgb_gt[i] for i in range(vis_rgb_gt.shape[0])]), "Target (GT)"),
                add_label(vcat(*[vis_rgb_pred[i] for i in range(vis_rgb_pred.shape[0])]), "Target (Pred)"),
                add_label(vcat(*[_to_chw_gv(depth_pred[i]) for i in range(depth_pred.shape[0])]), "Depth"),
            )
            save_image(comparison, path / f"{scene}.png")

        if view_idx + 1 == total_views:
            timing = cache["timing"]
            timing["render_total_ms"] = sum(timing["render_ms"])
            avg_render_ms = (
                timing["render_total_ms"] / len(timing["render_ms"])
                if timing["render_ms"] else 0.0
            )
            avg_chunk_ms = (
                sum(timing["encode_ms"]) / len(timing["encode_ms"])
                if timing["encode_ms"] else 0.0
            )
            time_tag = "GV-HB50" if hb50_mode else "GV"
            tt_opt_total_ms = sum(timing.get("tt_opt_ms", []))
            print(
                f"[{time_tag}][TIME][SUMMARY] {dataset_key}: "
                f"chunk_pred_avg={avg_chunk_ms:.2f}ms, "
                f"full_scene_pred_total={timing['phase0_total_ms']:.2f}ms, "
                f"render_total={timing['render_total_ms']:.2f}ms, "
                f"render_avg_per_view={avg_render_ms:.2f}ms, "
                f"tt_opt_total={tt_opt_total_ms:.2f}ms, "
                f"oom_fallbacks={timing['fallback_count']}"
            )
            self.log("gv_time/chunk_pred_avg_ms", torch.tensor(avg_chunk_ms, device=self.device))
            self.log("gv_time/full_scene_pred_total_ms", torch.tensor(timing["phase0_total_ms"], device=self.device))
            self.log("gv_time/render_total_ms", torch.tensor(timing["render_total_ms"], device=self.device))
            self.log("gv_time/render_avg_per_view_ms", torch.tensor(avg_render_ms, device=self.device))

            if novel_eval and "novel_eval" in cache and cache["novel_eval"]["count"] > 0:
                novel_stats = cache["novel_eval"]
                novel_count = novel_stats["count"]
                mean_psnr = novel_stats["psnr_sum"] / novel_count
                mean_ssim = novel_stats["ssim_sum"] / novel_count
                mean_lpips = novel_stats["lpips_sum"] / novel_count
                summary_tag = "GV-HB50" if hb50_mode else "GV-NOVEL"
                print(
                    f"[{summary_tag}][SUMMARY] {dataset_key}: "
                    f"source_views={novel_stats['source_total_views']}, "
                    f"novel_views={novel_stats['novel_total_views']}, "
                    f"evaluated_views={novel_count}, "
                    f"psnr={mean_psnr:.6f}, ssim={mean_ssim:.6f}, lpips={mean_lpips:.6f}"
                )

            del self._gv_cache[dataset_key]
            torch.cuda.empty_cache()
            print(f"[GV] Done with {dataset_key}, cache freed")

    # ==================================================================
    # MVC v2: merge independently predicted Gaussians (gradient-safe)
    # ==================================================================

    def _merge_gaussians_mvc_v2(self, gaussians, batch, b, v):
        """Merge per-view Gaussians using block-key averaging (vectorized).

        Uses scatter_add for O(1) autograd nodes instead of per-block Python loops.
        Mathematical result and gradient flow are identical to the loop version.

        Args:
            gaussians: Gaussians with shape [B*V, G_per_view, ...]
                where G_per_view = P * GPB (GPB = 512 = 8^3)
            batch: contains _mvc_v2_block_keys [B, V, P, 3] and
                _mvc_v2_block_counts [B, V] (actual block count per view)
            b: batch size (should be 1)
            v: target view count; source count is read from block metadata

        Returns:
            Merged Gaussians [B=1, G_merged, ...] (shared for all views).
            The decoder will auto-broadcast to V views.
        """
        GPB = 512  # Gaussians per block (8^3)

        block_keys = batch["_mvc_v2_block_keys"]     # [B, V, P, 3]
        block_counts = batch["_mvc_v2_block_counts"]  # [B, V]

        assert b == 1, f"MVC-v2 only supports B=1, got B={b}"
        # Prediction batches follow source views, which can outnumber targets.
        v = block_keys.shape[1]
        assert gaussians.means.shape[0] == b * v

        P_padded = block_keys.shape[2]
        G_per_view = gaussians.means.shape[1]
        assert G_per_view == P_padded * GPB, (
            f"G_per_view={G_per_view} != P_padded*GPB={P_padded * GPB}"
        )
        d_sh = gaussians.harmonics.shape[-1]

        # Reshape per-view Gaussians to [V, P, GPB, ...]
        means_vp = gaussians.means.reshape(v, P_padded, GPB, 3)
        covs_vp = gaussians.covariances.reshape(v, P_padded, GPB, 3, 3)
        harm_vp = gaussians.harmonics.reshape(v, P_padded, GPB, 3, d_sh)
        beta_vp = gaussians.beta.reshape(v, P_padded, GPB)
        opac_vp = gaussians.opacities.reshape(v, P_padded, GPB)

        keys_vp = block_keys[0]      # [V, P, 3]
        counts_v = block_counts[0]    # [V]

        # Step 1: Build valid mask — block index < count AND key >= 0
        block_range = torch.arange(P_padded, device=keys_vp.device)
        valid_mask = (block_range.unsqueeze(0) < counts_v.unsqueeze(1)) & (keys_vp[:, :, 0] >= 0)
        # valid_mask: [V, P] bool

        # Step 2: Flatten valid blocks across all views
        vi_idx, pi_idx = valid_mask.nonzero(as_tuple=True)  # [N_total] each
        N_total = vi_idx.shape[0]
        flat_keys = keys_vp[vi_idx, pi_idx]  # [N_total, 3]

        # Step 3: Unique keys → group IDs
        unique_keys, inverse = torch.unique(flat_keys, dim=0, return_inverse=True)
        N_unique = unique_keys.shape[0]

        # Step 4: Gather Gaussian parameters (differentiable advanced indexing)
        flat_means = means_vp[vi_idx, pi_idx]  # [N_total, GPB, 3]
        flat_covs = covs_vp[vi_idx, pi_idx]    # [N_total, GPB, 3, 3]
        flat_harm = harm_vp[vi_idx, pi_idx]    # [N_total, GPB, 3, d_sh]
        flat_beta = beta_vp[vi_idx, pi_idx]    # [N_total, GPB]
        flat_opac = opac_vp[vi_idx, pi_idx]    # [N_total, GPB]

        # Step 5: Counts per unique key (for averaging)
        counts_per_key = torch.bincount(inverse, minlength=N_unique).float()

        # Step 6: scatter_add + divide = mean (gradient-safe)
        idx_m = inverse[:, None, None].expand(-1, GPB, 3)
        sum_m = flat_means.new_zeros(N_unique, GPB, 3).scatter_add(0, idx_m, flat_means)
        merged_means = sum_m / counts_per_key[:, None, None]

        idx_c = inverse[:, None, None, None].expand(-1, GPB, 3, 3)
        sum_c = flat_covs.new_zeros(N_unique, GPB, 3, 3).scatter_add(0, idx_c, flat_covs)
        merged_covs = sum_c / counts_per_key[:, None, None, None]

        idx_h = inverse[:, None, None, None].expand(-1, GPB, 3, d_sh)
        sum_h = flat_harm.new_zeros(N_unique, GPB, 3, d_sh).scatter_add(0, idx_h, flat_harm)
        merged_harm = sum_h / counts_per_key[:, None, None, None]

        idx_b = inverse[:, None].expand(-1, GPB)
        sum_b = flat_beta.new_zeros(N_unique, GPB).scatter_add(0, idx_b, flat_beta)
        merged_beta = sum_b / counts_per_key[:, None]

        idx_o = inverse[:, None].expand(-1, GPB)
        sum_o = flat_opac.new_zeros(N_unique, GPB).scatter_add(0, idx_o, flat_opac)
        merged_opac = sum_o / counts_per_key[:, None]

        # Reshape to [1, N_unique*GPB, ...]
        all_means = merged_means.reshape(1, -1, 3)
        all_covs = merged_covs.reshape(1, -1, 3, 3)
        all_harm = merged_harm.reshape(1, -1, 3, d_sh)
        all_beta = merged_beta.reshape(1, -1)
        all_opac = merged_opac.reshape(1, -1)

        if self.global_step % 100 == 0:
            n_overlap = (counts_per_key > 1).sum().item()
            print(f"[MVC-v2] Merged: {N_unique} blocks "
                  f"({n_overlap} overlapping, {N_unique - n_overlap} unique), "
                  f"total {all_means.shape[1]} Gaussians")

        return GaussiansType(all_means, all_covs, all_harm, all_beta, all_opac)

    # ==================================================================
    # View-Aligned Volume Test
    # ==================================================================

    def _test_step_view_aligned_volume(self, batch, batch_idx, phase):
        """Handle view-aligned volume test (phase 0=encode+merge, 1=render).

        Phase 0: For each view, encode its view-aligned blocks, merge with
        running cache (new blocks added, overlapping blocks averaged).
        Phase 1: Render each view using the accumulated global Gaussians.
        """
        import numpy as np

        if not hasattr(self, "_va_cache"):
            self._va_cache = {}

        dataset_key = batch["_va_dataset_key"][0]
        novel_eval_flag = batch.get("_va_novel_eval", None)
        if novel_eval_flag is None:
            novel_eval = False
        elif isinstance(novel_eval_flag, torch.Tensor):
            novel_eval = bool(novel_eval_flag.reshape(-1)[0].item())
        else:
            novel_eval = bool(novel_eval_flag)

        # --- Phase 0: ENCODE & MERGE ---
        if phase == 0:
            view_idx = batch["_va_view_idx"][0].item()
            total_views = batch["_va_total_views"][0].item()
            fused_cache_load_path = str(
                getattr(self.test_cfg, "fused_gaussian_cache_load_path", "") or ""
            )
            if fused_cache_load_path:
                if dataset_key not in self._va_cache or "all_means" not in self._va_cache[dataset_key]:
                    self._va_load_fused_cache(dataset_key, fused_cache_load_path, batch, novel_eval)
                cache = self._va_cache[dataset_key]
                if (view_idx + 1) == total_views:
                    allow_novel = bool(
                        getattr(self.test_cfg, "post_optimization_allow_novel_eval", False)
                    )
                    if self.test_cfg.post_optimization_enable and (allow_novel or not novel_eval):
                        self._va_run_post_optimization(dataset_key)
                    print(
                        f"[VA][TIME] {dataset_key} prediction: loaded fused cache, "
                        f"full_scene_pred_total={cache['timing']['phase0_total_ms']:.2f}ms"
                    )
                return

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            encode_t0 = time.perf_counter()

            with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                gaussians = self.encoder(batch["context"], self.global_step)
                gaussians.means = gaussians.means.float()
                gaussians.covariances = gaussians.covariances.float()
                gaussians.harmonics = gaussians.harmonics.float()
                gaussians.beta = gaussians.beta.float()
                gaussians.opacities = gaussians.opacities.float()

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            encode_ms = (time.perf_counter() - encode_t0) * 1000.0

            # Block centers for this view [P, 3]
            block_centers = batch["_va_block_centers"][0].cpu()
            P = block_centers.shape[0]
            GPB = 512  # Gaussians per block (8*8*8)

            g_means = gaussians.means[0].cpu().reshape(P, GPB, 3)
            g_covs = gaussians.covariances[0].cpu().reshape(P, GPB, 3, 3)
            g_harm = gaussians.harmonics[0].cpu()
            d_sh = g_harm.shape[-1]
            g_harm = g_harm.reshape(P, GPB, 3, d_sh)
            g_beta = gaussians.beta[0].cpu().reshape(P, GPB)
            g_opac = gaussians.opacities[0].cpu().reshape(P, GPB)

            # Initialise cache
            if dataset_key not in self._va_cache:
                voxel_size_val = batch["_va_voxel_size"][0].cpu().item()
                self._va_cache[dataset_key] = {
                    "block_data": {},
                    "supervision_views": [],
                    "voxel_size": voxel_size_val,
                    "source_pose_noise": {
                        "enabled": bool(
                            batch.get(
                                "_va_source_pose_noise_enabled",
                                torch.tensor([False]),
                            )[0].item()
                        ),
                        "translation_std_mm_per_axis": float(
                            batch.get(
                                "_va_source_pose_noise_translation_std_mm",
                                torch.tensor([0.0]),
                            )[0].item()
                        ),
                        "rotation_std_deg_per_axis": float(
                            batch.get(
                                "_va_source_pose_noise_rotation_std_deg",
                                torch.tensor([0.0]),
                            )[0].item()
                        ),
                        "seed": int(
                            batch.get(
                                "_va_source_pose_noise_seed",
                                torch.tensor([0]),
                            )[0].item()
                        ),
                        "realized_translation_rms_mm": float(
                            batch.get(
                                "_va_source_pose_noise_realized_translation_rms_mm",
                                torch.tensor([0.0]),
                            )[0].item()
                        ),
                        "realized_rotation_rms_deg": float(
                            batch.get(
                                "_va_source_pose_noise_realized_rotation_rms_deg",
                                torch.tensor([0.0]),
                            )[0].item()
                        ),
                    },
                    "timing": {
                        "phase0_start": time.perf_counter(),
                        "encode_ms": [],
                        "merge_ms": [],
                        "finalise_ms": 0.0,
                        "phase0_total_ms": 0.0,
                        "render_ms": [],
                        "render_total_ms": 0.0,
                        "fallback_count": 0,
                    },
                    "bbox": {
                        "world_min": batch["_va_world_min"][0].cpu().numpy(),
                        "voxel_size": voxel_size_val,
                        "grid_shape": batch["_va_grid_shape"][0].cpu().tolist(),
                        "fov_x": batch["_va_fov_x"][0].cpu().tolist(),
                        "fov_z": batch["_va_fov_z"][0].cpu().tolist(),
                        "target_res_hw": list(batch["context"]["image"].shape[-2:]),
                    },
                }
                if novel_eval:
                    self._va_cache[dataset_key]["novel_eval"] = {
                        "source_total_views": batch["_va_source_total_views"][0].item(),
                        "novel_total_views": batch["_va_novel_total_views"][0].item(),
                        "count": 0,
                        "psnr_sum": 0.0,
                        "ssim_sum": 0.0,
                        "lpips_sum": 0.0,
                        "best": {
                            "ssim": float("-inf"),
                            "view_id": None,
                            "pred_path": None,
                            "target_path": None,
                            "triplet_path": None,
                        },
                        "worst": {
                            "ssim": float("inf"),
                            "view_id": None,
                            "pred_path": None,
                            "target_path": None,
                            "triplet_path": None,
                        },
                    }

            cache = self._va_cache[dataset_key]
            timing = cache["timing"]
            timing["encode_ms"].append(encode_ms)

            if "_va_supervision_image" in batch:
                extrinsics_gt = batch.get(
                    "_va_supervision_extrinsics_gt",
                    batch["_va_supervision_extrinsics"],
                )[0].cpu()
                extrinsics_noisy = batch.get(
                    "_va_supervision_extrinsics_noisy",
                    batch["_va_supervision_extrinsics"],
                )[0].cpu()
                use_noisy_anchor = bool(
                    getattr(self.test_cfg, "source_pose_anchor_uses_noisy", False)
                )
                cache["supervision_views"].append(
                    {
                        "view_id": int(batch["_va_supervision_view_id"][0].item()),
                        "image": batch["_va_supervision_image"][0].cpu(),
                        "extrinsics": (
                            extrinsics_noisy if use_noisy_anchor else extrinsics_gt
                        ),
                        "extrinsics_gt": extrinsics_gt,
                        "extrinsics_noisy": extrinsics_noisy,
                        "intrinsics": batch["_va_supervision_intrinsics"][0].cpu(),
                        "near": batch["_va_supervision_near"][0].cpu(),
                        "far": batch["_va_supervision_far"][0].cpu(),
                    }
                )

            if "_va_pseudo_pose_view_ids" in batch and "pseudo_pose_views" not in cache:
                pseudo_view_ids = batch["_va_pseudo_pose_view_ids"]
                pseudo_extrinsics = batch["_va_pseudo_pose_extrinsics"]
                pseudo_intrinsics = batch["_va_pseudo_pose_intrinsics"]
                pseudo_near = batch["_va_pseudo_pose_near"]
                pseudo_far = batch["_va_pseudo_pose_far"]
                if pseudo_view_ids.dim() > 1:
                    pseudo_view_ids = pseudo_view_ids[0]
                if pseudo_extrinsics.dim() > 3:
                    pseudo_extrinsics = pseudo_extrinsics[0]
                if pseudo_intrinsics.dim() > 3:
                    pseudo_intrinsics = pseudo_intrinsics[0]
                if pseudo_near.dim() > 2:
                    pseudo_near = pseudo_near[0]
                if pseudo_far.dim() > 2:
                    pseudo_far = pseudo_far[0]

                cache["pseudo_pose_views"] = [
                    {
                        "view_id": int(pseudo_view_ids[i].item()),
                        "extrinsics": pseudo_extrinsics[i].cpu(),
                        "intrinsics": pseudo_intrinsics[i].cpu(),
                        "near": pseudo_near[i].cpu(),
                        "far": pseudo_far[i].cpu(),
                    }
                    for i in range(int(pseudo_view_ids.numel()))
                ]

            merge_t0 = time.perf_counter()
            w_min = cache["bbox"]["world_min"]
            vs = cache["voxel_size"]
            block_data = cache["block_data"]

            centers_np = block_centers.numpy()
            block_indices = np.floor(
                (centers_np - w_min) / vs / 8
            ).astype(np.int64)

            new_count = 0
            avg_count = 0
            for i in range(P):
                key = tuple(block_indices[i].tolist())
                if key not in block_data:
                    block_data[key] = {
                        "means": g_means[i],
                        "covariances": g_covs[i],
                        "harmonics": g_harm[i],
                        "beta": g_beta[i],
                        "opacities": g_opac[i],
                        "center": block_centers[i],
                        "count": 1,
                    }
                    new_count += 1
                else:
                    bd = block_data[key]
                    bd["means"] = bd["means"] + g_means[i]
                    bd["covariances"] = bd["covariances"] + g_covs[i]
                    bd["harmonics"] = bd["harmonics"] + g_harm[i]
                    bd["beta"] = bd["beta"] + g_beta[i]
                    bd["opacities"] = bd["opacities"] + g_opac[i]
                    bd["count"] += 1
                    avg_count += 1

            merge_ms = (time.perf_counter() - merge_t0) * 1000.0
            timing["merge_ms"].append(merge_ms)

            if (view_idx + 1) % 10 == 0 or (view_idx + 1) == total_views:
                tb = len(block_data)
                print(f"[VA] Encoding {dataset_key}: view {view_idx+1}/{total_views}, "
                      f"{tb} unique blocks (+{new_count} new, {avg_count} averaged), "
                      f"encode={encode_ms:.2f}ms, merge={merge_ms:.2f}ms")

            # When last encode view done, finalise averages
            if view_idx + 1 == total_views:
                finalise_t0 = time.perf_counter()
                self._va_activate_supervision_pose_mode(cache)
                self._va_finalise_cache(dataset_key)
                timing["finalise_ms"] = (time.perf_counter() - finalise_t0) * 1000.0
                timing["phase0_total_ms"] = (time.perf_counter() - timing["phase0_start"]) * 1000.0

                fused_cache_save_path = str(
                    getattr(self.test_cfg, "fused_gaussian_cache_save_path", "") or ""
                )
                if fused_cache_save_path:
                    self._va_save_fused_cache(dataset_key, fused_cache_save_path)

                allow_novel = bool(
                    getattr(self.test_cfg, "post_optimization_allow_novel_eval", False)
                )
                if self.test_cfg.post_optimization_enable and (allow_novel or not novel_eval):
                    self._va_run_post_optimization(dataset_key)

                avg_single_ms = (
                    sum(timing["encode_ms"]) / len(timing["encode_ms"]) if timing["encode_ms"] else 0.0
                )
                print(
                    f"[VA][TIME] {dataset_key} prediction: "
                    f"single_gaussian_pred_avg={avg_single_ms:.2f}ms, "
                    f"full_scene_pred_total={timing['phase0_total_ms']:.2f}ms, "
                    f"finalise={timing['finalise_ms']:.2f}ms"
                )
            return

        # --- Phase 1: RENDER ---
        cache = self._va_cache[dataset_key]
        view_idx = batch["_va_view_idx"][0].item()
        total_views = batch["_va_total_views"][0].item()
        b, v, _, h, w = batch["target"]["image"].shape
        raw_view_id = int(
            batch["_va_raw_view_id"][0].item()
            if "_va_raw_view_id" in batch
            else view_idx
        )
        post_mode = str(getattr(self.test_cfg, "post_optimization_mode", "")).lower()
        test_time_mode = post_mode == "test_time" or post_mode.startswith("test_time_")
        selected_test_time_view = int(getattr(self.test_cfg, "test_time_view_id", -1))
        if test_time_mode and selected_test_time_view >= 0 and raw_view_id != selected_test_time_view:
            if view_idx + 1 == total_views:
                del self._va_cache[dataset_key]
                torch.cuda.empty_cache()
                print(f"[VA] Done with {dataset_key}, cache freed")
            return

        tracking_metadata = self._va_apply_query_pose(
            cache,
            batch,
            raw_view_id,
        )
        cache["_tracking_current"] = tracking_metadata

        def _try_render(gs):
            return self.decoder.forward(
                gs,
                batch["target"]["extrinsics"].float(),
                batch["target"]["intrinsics"].float(),
                batch["target"]["near"].squeeze(-1).float(),
                batch["target"]["far"].squeeze(-1).float(),
                (h, w), "depth",
            )

        output = None
        render_t0 = time.perf_counter()
        try:
            gs = self._prepare_render_scene(cache, batch)
            with torch.inference_mode(False):
                test_time_gs = self._va_run_test_time_single_view_optimization(
                    dataset_key,
                    cache,
                    batch,
                    raw_view_id,
                )
            if test_time_gs is not None:
                gs = test_time_gs
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            render_forward_t0 = time.perf_counter()
            output = _try_render(gs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            render_forward_ms = (time.perf_counter() - render_forward_t0) * 1000.0
            if view_idx == 0:
                n_gs = cache["all_means"].shape[1]
                nb = cache["n_blocks"]
                print(f"[VA] Rendering {dataset_key}: {n_gs} Gaussians from {nb} blocks")
                print(f"[VA] First render forward time: {render_forward_ms:.2f}ms")
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"[VA] OOM rendering {dataset_key} view {view_idx}, "
                  "falling back to frustum filtering")
            torch.cuda.empty_cache()
            cache["timing"]["fallback_count"] += 1

        # OOM fallback
        if output is None:
            try:
                c2w = batch["target"]["extrinsics"][0, 0].cpu().numpy()
                bbox_info = cache["bbox"]
                mask = self._gv_find_relevant_blocks(
                    c2w, cache["block_centers_np"],
                    np.asarray(bbox_info["world_min"]),
                    bbox_info["voxel_size"],
                    bbox_info["grid_shape"],
                    bbox_info["fov_x"], bbox_info["fov_z"],
                    bbox_info.get("target_res_hw"),
                )
                GPB = 512
                bm = torch.from_numpy(np.repeat(mask, GPB)).bool()
                gs = GaussiansType(
                    cache["all_means"][:, bm].to(self.device),
                    cache["all_covs"][:, bm].to(self.device),
                    cache["all_harm"][:, bm].to(self.device),
                    cache["all_beta"][:, bm].to(self.device),
                    cache["all_opac"][:, bm].to(self.device),
                )
                nf = gs.means.shape[1]
                nb = mask.sum()
                print(f"[VA] Frustum filtered: {nf}/{cache['all_means'].shape[1]} "
                      f"Gaussians ({nb}/{len(mask)} blocks)")
                output = _try_render(gs)
            except Exception as exc:
                raise RuntimeError(
                    f"View-aligned render failed for {dataset_key}, view {view_idx}"
                ) from exc

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        render_ms = (time.perf_counter() - render_t0) * 1000.0
        cache["timing"]["render_ms"].append(render_ms)

        # --- Metrics & visualisation (same as GV) ---
        output_color = output.color
        rgb_pred = output_color
        rgb_gt = batch["target"]["image"][0]
        all_metrics = None

        if self.test_cfg.compute_scores:
            rgb_gt_m = rgb_gt
            rgb_pred_m = rgb_pred[0]
            if rgb_gt_m.shape[1] == 1 and rgb_pred_m.shape[1] == 3:
                rgb_pred_m = rgb_pred_m.mean(dim=1, keepdim=True)
            elif rgb_gt_m.shape[1] == 3 and rgb_pred_m.shape[1] == 1:
                rgb_gt_m = rgb_gt_m.mean(dim=1, keepdim=True)
            all_metrics = {
                "lpips_ours": compute_lpips(rgb_gt_m, rgb_pred_m).mean(),
                "ssim_ours": compute_ssim(rgb_gt_m, rgb_pred_m).mean(),
                "psnr_ours": compute_psnr(rgb_gt_m, rgb_pred_m).mean(),
            }
            self.log_dict(all_metrics)
            if not novel_eval:
                self.print_preview_metrics(all_metrics, ["ours"])

        scene = batch.get("scene", [f"va_{dataset_key}/{batch_idx:0>6}"])[0]
        name = get_cfg()["wandb"]["name"]
        path = self.test_cfg.output_path / name

        if novel_eval and all_metrics is not None:
            novel_stats = cache.setdefault("novel_eval", {
                "source_total_views": batch["_va_source_total_views"][0].item(),
                "novel_total_views": batch["_va_novel_total_views"][0].item(),
                "count": 0,
                "psnr_sum": 0.0,
                "ssim_sum": 0.0,
                "lpips_sum": 0.0,
                "best": {"ssim": float("-inf"), "view_id": None, "pred_path": None, "target_path": None, "triplet_path": None},
                "worst": {"ssim": float("inf"), "view_id": None, "pred_path": None, "target_path": None, "triplet_path": None},
            })
            psnr_val = float(all_metrics["psnr_ours"].detach().cpu())
            ssim_val = float(all_metrics["ssim_ours"].detach().cpu())
            lpips_val = float(all_metrics["lpips_ours"].detach().cpu())
            novel_stats["count"] += 1
            novel_stats["psnr_sum"] += psnr_val
            novel_stats["ssim_sum"] += ssim_val
            novel_stats["lpips_sum"] += lpips_val
            raa_anchor = cache.pop("_raa_current_anchor", None)
            raa_record: dict[str, Any] = {
                "dataset": dataset_key,
                "target_view": raw_view_id,
                "condition": (
                    f"raa_{raa_anchor['anchor_mode']}"
                    if raa_anchor is not None
                    else "no_raa"
                ),
                "psnr": psnr_val,
                "ssim": ssim_val,
                "lpips": lpips_val,
            }
            if raa_anchor is not None:
                raa_record.update(raa_anchor)
            print(
                "[RAA][METRIC] "
                + json.dumps(raa_record, sort_keys=True, ensure_ascii=True)
            )
            tracking_record: dict[str, Any] = {
                "dataset": dataset_key,
                "target_view": raw_view_id,
                "condition": str(
                    getattr(
                        self.test_cfg,
                        "tracking_condition_label",
                        "clean",
                    )
                ),
                "raa_enabled": raa_anchor is not None,
                "psnr": psnr_val,
                "ssim": ssim_val,
                "lpips": lpips_val,
                "anchor_pose_mode": cache.get(
                    "active_anchor_pose_key",
                    "extrinsics_gt",
                ),
                **cache.get("source_pose_noise", {}),
                **cache.pop("_tracking_current", {}),
            }
            if raa_anchor is not None:
                for key in (
                    "anchor_source_view",
                    "anchor_rank_by_translation",
                    "translation_m",
                    "rotation_deg",
                    "normal_angle_deg",
                    "slab_overlap",
                    "true_translation_m",
                    "true_rotation_deg",
                    "true_normal_angle_deg",
                    "true_slab_overlap",
                ):
                    if key in raa_anchor:
                        tracking_record[key] = raa_anchor[key]
            print(
                "[TRACKING][METRIC] "
                + json.dumps(
                    tracking_record,
                    sort_keys=True,
                    ensure_ascii=True,
                )
            )

            save_novel_extremes = self.test_cfg.save_image or self.test_cfg.save_compare

            def _to_vis(img: Tensor) -> Tensor:
                img = img.detach().cpu()
                if img.dim() == 2:
                    img = img.unsqueeze(0)
                if img.shape[0] == 1:
                    img = img.repeat(3, 1, 1)
                return img

            def _save_extreme(tag: str, view_id: int, score: float) -> tuple[str, str, str]:
                pred_vis = _to_vis(rgb_pred[0, 0])
                target_vis = _to_vis(rgb_gt[0])
                triplet = hcat(
                    add_label(target_vis, "Target"),
                    add_label(pred_vis, "Prediction"),
                )
                base_dir = path / "novel_view_extremes" / dataset_key
                pred_path = base_dir / f"{tag}_ssim_pred_view_{view_id:06d}.png"
                target_path = base_dir / f"{tag}_ssim_target_view_{view_id:06d}.png"
                triplet_path = base_dir / f"{tag}_ssim_triplet_view_{view_id:06d}.png"
                save_image(pred_vis, pred_path)
                save_image(target_vis, target_path)
                save_image(triplet, triplet_path)
                print(
                    f"[VA-NOVEL][{tag.upper()}] {dataset_key}: "
                    f"view={view_id}, ssim={score:.6f}, pred={pred_path}, "
                    f"target={target_path}, triplet={triplet_path}"
                )
                return str(pred_path), str(target_path), str(triplet_path)

            if save_novel_extremes and ssim_val > novel_stats["best"]["ssim"]:
                pred_path, target_path, triplet_path = _save_extreme("best", raw_view_id, ssim_val)
                novel_stats["best"] = {
                    "ssim": ssim_val,
                    "view_id": raw_view_id,
                    "pred_path": pred_path,
                    "target_path": target_path,
                    "triplet_path": triplet_path,
                }

            if save_novel_extremes and ssim_val < novel_stats["worst"]["ssim"]:
                pred_path, target_path, triplet_path = _save_extreme("worst", raw_view_id, ssim_val)
                novel_stats["worst"] = {
                    "ssim": ssim_val,
                    "view_id": raw_view_id,
                    "pred_path": pred_path,
                    "target_path": target_path,
                    "triplet_path": triplet_path,
                }

        if self.test_cfg.save_image:
            beta_maps = output.beta[0] if getattr(output, "beta", None) is not None else None
            source_atten_maps = batch["target"].get("attenuation")
            if source_atten_maps is not None:
                source_atten_maps = source_atten_maps[0]
            accum_maps = None
            if getattr(output, "accum", None) is not None:
                if output.accum.dim() == 5:
                    accum_maps = output.accum[0, :, 0]
                elif output.accum.dim() == 4:
                    accum_maps = output.accum[0]
                elif output.accum.dim() == 3:
                    accum_maps = output.accum
            pre_atten_maps = None
            if getattr(output, "src_img", None) is not None:
                if output.src_img.dim() == 5:
                    pre_atten_maps = output.src_img[0, :, 0]
                elif output.src_img.dim() == 4:
                    pre_atten_maps = output.src_img[0]
                elif output.src_img.dim() == 3:
                    pre_atten_maps = output.src_img

            def _save_scalar_npy(value: Tensor, destination: Path) -> None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                array = value.detach().float().cpu().squeeze().numpy()
                np.save(destination, array.astype(np.float32, copy=False))

            for save_i, (index, color, target) in enumerate(zip(
                batch["target"]["index"][0],
                output.color[0],
                batch["target"]["image"][0],
            )):
                save_image(color, path / scene / f"color/{index:0>6}.png")
                t_save = target if target.shape[0] == 3 else target.repeat(3, 1, 1)
                save_image(t_save, path / scene / f"target/{index:0>6}.png")
                if source_atten_maps is not None:
                    attenuation = source_atten_maps[save_i].detach()
                    attenuation_to_save = (
                        attenuation
                        if attenuation.shape[0] == 3
                        else attenuation.repeat(3, 1, 1)
                    )
                    save_image(
                        attenuation_to_save,
                        path / scene / f"source_attenuation/{index:0>6}.png",
                    )
                    _save_scalar_npy(
                        attenuation,
                        path / scene / f"source_attenuation_raw/{index:0>6}.npy",
                    )
                if beta_maps is not None:
                    beta = beta_maps[save_i].detach()
                    save_image(beta, path / scene / f"beta/{index:0>6}.png")
                    beta_min = beta.min()
                    beta_max = beta.max()
                    beta_norm = (beta - beta_min) / (beta_max - beta_min + 1e-8)
                    save_image(beta_norm, path / scene / f"beta_norm/{index:0>6}.png")
                    _save_scalar_npy(
                        beta,
                        path / scene / f"beta_raw/{index:0>6}.npy",
                    )
                if accum_maps is not None:
                    accumulation = accum_maps[save_i].detach()
                    save_image(
                        accumulation,
                        path / scene / f"model_accumulation/{index:0>6}.png",
                    )
                    accumulation_min = accumulation.min()
                    accumulation_max = accumulation.max()
                    accumulation_norm = (
                        (accumulation - accumulation_min)
                        / (accumulation_max - accumulation_min + 1e-8)
                    )
                    save_image(
                        accumulation_norm,
                        path / scene / f"model_accumulation_norm/{index:0>6}.png",
                    )
                    _save_scalar_npy(
                        accumulation,
                        path / scene / f"model_accumulation_raw/{index:0>6}.npy",
                    )
                if pre_atten_maps is not None:
                    pre_attenuation = pre_atten_maps[save_i].detach()
                    save_image(
                        pre_attenuation,
                        path / scene / f"pre_attenuation_color/{index:0>6}.png",
                    )
                    pre_min = pre_attenuation.min()
                    pre_max = pre_attenuation.max()
                    pre_norm = (
                        (pre_attenuation - pre_min)
                        / (pre_max - pre_min + 1e-8)
                    )
                    save_image(
                        pre_norm,
                        path / scene / f"pre_attenuation_color_norm/{index:0>6}.png",
                    )
                    _save_scalar_npy(
                        pre_attenuation,
                        path / scene / f"pre_attenuation_color_raw/{index:0>6}.npy",
                    )

        if self.test_cfg.save_compare:
            ctx_img = batch["context"]["image"][0]
            ctx_img = ctx_img if ctx_img.shape[1] == 3 else ctx_img.repeat(1, 3, 1, 1)
            vis_gt = rgb_gt if rgb_gt.shape[1] == 3 else rgb_gt.repeat(1, 3, 1, 1)
            vis_pred = rgb_pred[0]
            if vis_pred.shape[1] == 1:
                vis_pred = vis_pred.repeat(1, 3, 1, 1)
            if output.depth is not None:
                depth_pred = output.depth.unsqueeze(2)[0].repeat(1, 3, 1, 1)
            else:
                depth_pred = torch.zeros(v, 3, h, w, device=output_color.device)

            def _to_chw(img):
                img = img.cpu()
                if img.dim() == 2:
                    return img.unsqueeze(0)
                if img.dim() == 3:
                    return img if img.shape[0] in (1, 3) else img.permute(2, 0, 1)
                raise ValueError(f"Unsupported: {img.shape}")

            comparison = hcat(
                add_label(vcat(*[ctx_img[i] for i in range(ctx_img.shape[0])]), "Context"),
                add_label(vcat(*[vis_gt[i] for i in range(vis_gt.shape[0])]), "Target (GT)"),
                add_label(vcat(*[vis_pred[i] for i in range(vis_pred.shape[0])]), "Target (Pred)"),
                add_label(vcat(*[_to_chw(depth_pred[i]) for i in range(depth_pred.shape[0])]), "Depth"),
            )
            save_image(comparison, path / f"{scene}.png")

        if view_idx + 1 == total_views:
            timing = cache["timing"]
            timing["render_total_ms"] = sum(timing["render_ms"])
            avg_render_ms = (
                timing["render_total_ms"] / len(timing["render_ms"]) if timing["render_ms"] else 0.0
            )
            avg_single_ms = (
                sum(timing["encode_ms"]) / len(timing["encode_ms"]) if timing["encode_ms"] else 0.0
            )
            print(
                f"[VA][TIME][SUMMARY] {dataset_key}: "
                f"single_gaussian_pred_avg={avg_single_ms:.2f}ms, "
                f"full_scene_pred_total={timing['phase0_total_ms']:.2f}ms, "
                f"render_total={timing['render_total_ms']:.2f}ms, "
                f"render_avg_per_view={avg_render_ms:.2f}ms, "
                f"oom_fallbacks={timing['fallback_count']}"
            )

            self.log("va_time/single_pred_avg_ms", torch.tensor(avg_single_ms, device=self.device))
            self.log("va_time/full_scene_pred_total_ms", torch.tensor(timing["phase0_total_ms"], device=self.device))
            self.log("va_time/render_total_ms", torch.tensor(timing["render_total_ms"], device=self.device))
            self.log("va_time/render_avg_per_view_ms", torch.tensor(avg_render_ms, device=self.device))

            if "post_optimization" in cache:
                post_opt = cache["post_optimization"]
                self.log("va_post_opt/eval_mse_before", torch.tensor(post_opt["eval_before"]["mse"], device=self.device))
                self.log("va_post_opt/eval_mse_after", torch.tensor(post_opt["eval_after"]["mse"], device=self.device))
                self.log("va_post_opt/eval_psnr_before", torch.tensor(post_opt["eval_before"]["psnr"], device=self.device))
                self.log("va_post_opt/eval_psnr_after", torch.tensor(post_opt["eval_after"]["psnr"], device=self.device))
                print(
                    f"[VA][POST][REPRO] {dataset_key}: "
                    f"path={post_opt['checkpoint_fingerprint']['path']}, "
                    f"resolved={post_opt['checkpoint_fingerprint']['resolved_path']}, "
                    f"size_bytes={post_opt['checkpoint_fingerprint']['size_bytes']}, "
                    f"mtime={post_opt['checkpoint_fingerprint']['mtime']}, "
                    f"sha256_16={post_opt['checkpoint_fingerprint']['sha256_16']}"
                )

            if novel_eval and "novel_eval" in cache and cache["novel_eval"]["count"] > 0:
                novel_stats = cache["novel_eval"]
                novel_count = novel_stats["count"]
                mean_psnr = novel_stats["psnr_sum"] / novel_count
                mean_ssim = novel_stats["ssim_sum"] / novel_count
                mean_lpips = novel_stats["lpips_sum"] / novel_count
                print(
                    f"[VA-NOVEL][SUMMARY] {dataset_key}: "
                    f"source_views={novel_stats['source_total_views']}, "
                    f"novel_views={novel_stats['novel_total_views']}, "
                    f"psnr={mean_psnr:.6f}, ssim={mean_ssim:.6f}, lpips={mean_lpips:.6f}, "
                    f"best_view={novel_stats['best']['view_id']}, best_ssim={novel_stats['best']['ssim']:.6f}, "
                    f"worst_view={novel_stats['worst']['view_id']}, worst_ssim={novel_stats['worst']['ssim']:.6f}"
                )
                print(
                    f"[VA-NOVEL][ARTIFACTS] {dataset_key}: "
                    f"best_pred={novel_stats['best']['pred_path']}, "
                    f"best_target={novel_stats['best']['target_path']}, "
                    f"best_triplet={novel_stats['best']['triplet_path']}, "
                    f"worst_pred={novel_stats['worst']['pred_path']}, "
                    f"worst_target={novel_stats['worst']['target_path']}, "
                    f"worst_triplet={novel_stats['worst']['triplet_path']}"
                )

            del self._va_cache[dataset_key]
            torch.cuda.empty_cache()
            print(f"[VA] Done with {dataset_key}, cache freed")

    def _va_finalise_cache(self, dataset_key):
        """Compute per-block averages and flatten into render-ready tensors."""
        import numpy as np
        cache = self._va_cache[dataset_key]
        block_data = cache["block_data"]
        n_blocks = len(block_data)
        GPB = 512

        means_l, covs_l, harm_l, beta_l, opac_l, centers_l = [], [], [], [], [], []
        total_count = 0
        for key, bd in block_data.items():
            c = bd["count"]
            total_count += c
            means_l.append(bd["means"] / c)
            covs_l.append(bd["covariances"] / c)
            harm_l.append(bd["harmonics"] / c)
            beta_l.append(bd["beta"] / c)
            opac_l.append(bd["opacities"] / c)
            centers_l.append(bd["center"].numpy())

        cache["all_means"] = torch.stack(means_l).reshape(1, n_blocks * GPB, 3)
        cache["all_covs"] = torch.stack(covs_l).reshape(1, n_blocks * GPB, 3, 3)
        cache["all_harm"] = torch.stack(harm_l).reshape(1, n_blocks * GPB, 3, -1)
        cache["all_beta"] = torch.stack(beta_l).reshape(1, n_blocks * GPB)
        cache["all_opac"] = torch.stack(opac_l).reshape(1, n_blocks * GPB)
        cache["block_centers_np"] = np.stack(centers_l)
        cache["n_blocks"] = n_blocks
        del cache["block_data"]

        avg_views = total_count / n_blocks if n_blocks > 0 else 0
        print(f"[VA] Finalised {dataset_key}: {n_blocks} unique blocks, "
              f"{n_blocks * GPB} Gaussians, avg {avg_views:.1f} views/block")

    @staticmethod
    def _gv_find_relevant_blocks(c2w_np, block_centers_np, world_min, voxel_size,
                                  grid_shape, fov_x, fov_z, sample_res=None, expansion=0.01):
        """Determine which blocks intersect a view frustum (edge-expansion method).

        Returns boolean mask [P_total] aligned with block_centers_np.
        """
        import numpy as np

        if sample_res is None or len(sample_res) != 2:
            H, W = 160, 88
        else:
            H, W = int(sample_res[0]), int(sample_res[1])
        xs = np.linspace(fov_x[0] - expansion, fov_x[1] + expansion, W, dtype=np.float64)
        zs = np.linspace(fov_z[0] - expansion, fov_z[1] + expansion, H, dtype=np.float64)
        gx, gz = np.meshgrid(xs, zs)
        local = np.stack([gx.ravel(), np.zeros(H * W, dtype=np.float64), gz.ravel()], axis=1)
        local_h = np.concatenate([local, np.ones((H * W, 1), dtype=np.float64)], axis=1)

        world_pts = (c2w_np.astype(np.float64) @ local_h.T)[:3, :].T  # [N, 3]

        voxel_idx = np.floor((world_pts - world_min) / voxel_size).astype(np.int64)
        block_idx = voxel_idx // 8

        nb = [(g + 7) // 8 for g in grid_shape]
        block_idx[:, 0] = np.clip(block_idx[:, 0], 0, nb[0] - 1)
        block_idx[:, 1] = np.clip(block_idx[:, 1], 0, nb[1] - 1)
        block_idx[:, 2] = np.clip(block_idx[:, 2], 0, nb[2] - 1)

        frustum_blocks = set(map(tuple, np.unique(block_idx, axis=0)))

        # Map stored block_centers → block indices
        stored_bi = np.floor(
            (block_centers_np - world_min) / voxel_size / 8
        ).astype(np.int64)
        mask = np.array([tuple(bi) in frustum_blocks for bi in stored_bi])
        return mask

    def test_step_align(self, batch, gaussians):
        self.encoder.eval()
        # freeze all parameters
        for param in self.encoder.parameters():
            param.requires_grad = False

        b, v, _, h, w = batch["target"]["image"].shape
        with torch.set_grad_enabled(True):
            cam_rot_delta = nn.Parameter(torch.zeros([b, v, 3], requires_grad=True, device=self.device))
            cam_trans_delta = nn.Parameter(torch.zeros([b, v, 3], requires_grad=True, device=self.device))

            opt_params = []
            opt_params.append(
                {
                    "params": [cam_rot_delta],
                    "lr": self.test_cfg.rot_opt_lr,
                }
            )
            opt_params.append(
                {
                    "params": [cam_trans_delta],
                    "lr": self.test_cfg.trans_opt_lr,
                }
            )
            pose_optimizer = torch.optim.Adam(opt_params)

            extrinsics = batch["target"]["extrinsics"].clone()
            with self.benchmarker.time("optimize"):
                for i in range(self.test_cfg.pose_align_steps):
                    pose_optimizer.zero_grad()

                    output = self.decoder.forward(
                        gaussians,
                        extrinsics,
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                        cam_rot_delta=cam_rot_delta,
                        cam_trans_delta=cam_trans_delta,
                    )

                    # Compute and log loss.
                    total_loss = 0
                    for loss_fn in self.losses:
                        loss = loss_fn.forward(output, batch, gaussians, self.global_step)
                        total_loss = total_loss + loss

                    total_loss.backward()
                    with torch.no_grad():
                        pose_optimizer.step()
                        new_extrinsic = update_pose(cam_rot_delta=rearrange(cam_rot_delta, "b v i -> (b v) i"),
                                                    cam_trans_delta=rearrange(cam_trans_delta, "b v i -> (b v) i"),
                                                    extrinsics=rearrange(extrinsics, "b v i j -> (b v) i j")
                                                    )
                        cam_rot_delta.data.fill_(0)
                        cam_trans_delta.data.fill_(0)

                        extrinsics = rearrange(new_extrinsic, "(b v) i j -> b v i j", b=b, v=v)

        # Render Gaussians.
        output = self.decoder.forward(
            gaussians,
            extrinsics,
            batch["target"]["intrinsics"],
            batch["target"]["near"],
            batch["target"]["far"],
            (h, w),
        )

        return output

    def on_test_end(self) -> None:
        if hasattr(self, "_sv_timing") and self._sv_timing:
            # Ensure summaries are printed even if all views were not observed in-order.
            for dataset_key in sorted(self._sv_timing.keys()):
                self._sv_print_timing_summary(dataset_key)

            all_pred = 0.0
            all_render = 0.0
            all_views = 0
            for rec in self._sv_timing.values():
                all_pred += sum(rec["encode_ms"])
                all_render += sum(rec["render_ms"])
                all_views += len(rec["encode_ms"])
            pred_avg = (all_pred / all_views) if all_views > 0 else 0.0
            render_avg = (all_render / all_views) if all_views > 0 else 0.0
            print(
                f"[SV][TIME][GLOBAL] single_gaussian_pred_avg={pred_avg:.2f}ms, "
                f"all_view_pred_total={all_pred:.2f}ms, "
                f"render_total={all_render:.2f}ms, "
                f"render_avg_per_view={render_avg:.2f}ms, "
                f"views={all_views}"
            )

        name = get_cfg()["wandb"]["name"]
        self.benchmarker.dump(self.test_cfg.output_path / name / "benchmark.json")
        self.benchmarker.dump_memory(
            self.test_cfg.output_path / name / "peak_memory.json"
        )
        self.benchmarker.summarize()

        # Print final averaged metrics across all test samples
        if getattr(self, "running_metrics", None) is not None:
            n = getattr(self, "running_metric_steps", 0)
            print(f"\n{'=' * 60}")
            print(f"FINAL TEST RESULTS  (averaged over {n} samples)")
            print(f"{'=' * 60}")
            metric_list = ["psnr", "lpips", "ssim"]
            methods = ["ours"]
            table = []
            for method in methods:
                row = [
                    f"{self.running_metrics.get(f'{m}_{method}', 0):.4f}"
                    for m in metric_list
                ]
                table.append((method, *row))
            headers = ["Method"] + metric_list
            print(tabulate(table, headers))
            print(f"{'=' * 60}\n")

    def _compute_cross_view_consistency_stats(
        self,
        gaussians: GaussiansType,
        batch,
        compute_trace: bool = True,
        max_overlap_blocks: int = 0,
    ) -> Optional[dict[str, Tensor]]:
        """Measure Gaussian parameter variance across overlapping view-conditioned blocks."""
        if "_mvc_v2_block_keys" not in batch or "_mvc_v2_block_counts" not in batch:
            return None

        block_keys = batch["_mvc_v2_block_keys"]
        block_counts = batch["_mvc_v2_block_counts"]
        if block_keys.dim() != 4 or block_counts.dim() != 2:
            return None

        b, v, p_padded, _ = block_keys.shape
        if b != 1 or v < 2:
            return None

        GPB = 512
        d_sh = gaussians.harmonics.shape[-1]
        g_per_view = gaussians.means.shape[1]
        if g_per_view != p_padded * GPB:
            return None

        keys_vp = block_keys[0]
        counts_v = block_counts[0]
        block_range = torch.arange(p_padded, device=keys_vp.device)
        valid_mask = (block_range.unsqueeze(0) < counts_v.unsqueeze(1)) & (keys_vp[:, :, 0] >= 0)
        vi_idx, pi_idx = valid_mask.nonzero(as_tuple=True)
        if vi_idx.numel() == 0:
            return None

        flat_keys = keys_vp[vi_idx, pi_idx]
        _, inverse, counts_per_key = torch.unique(
            flat_keys, dim=0, return_inverse=True, return_counts=True
        )
        overlap_key_ids = torch.nonzero(counts_per_key >= 2, as_tuple=False).squeeze(-1)
        if overlap_key_ids.numel() == 0:
            return None
        if max_overlap_blocks > 0 and overlap_key_ids.numel() > max_overlap_blocks:
            sampled_idx = torch.randperm(overlap_key_ids.numel(), device=overlap_key_ids.device)[
                :max_overlap_blocks
            ]
            overlap_key_ids = overlap_key_ids[sampled_idx]

        means_vp = gaussians.means.reshape(v, p_padded, GPB, 3)
        scale_log_ratio = getattr(gaussians, "scale_log_ratio", None)
        scale_log_ratio_vp = None
        if scale_log_ratio is not None:
            scale_log_ratio_vp = scale_log_ratio.reshape(v, p_padded, GPB, 3)
        voxel_size = batch["context"].get("voxel_size", None)
        if voxel_size is not None:
            voxel_size_t = voxel_size.reshape(-1)[0].to(
                device=gaussians.means.device,
                dtype=gaussians.means.dtype,
            )
        else:
            voxel_size_t = torch.tensor(1.0, device=gaussians.means.device, dtype=gaussians.means.dtype)
        covs_vp = None
        if compute_trace:
            covs_vp = gaussians.covariances.reshape(v, p_padded, GPB, 3, 3)
        harm_vp = gaussians.harmonics.reshape(v, p_padded, GPB, 3, d_sh)
        beta_vp = gaussians.beta.reshape(v, p_padded, GPB)

        trace_vars = []
        beta_vars = []
        intensity_vars = []
        center_vars = []
        scale_vars = []

        for key_id in overlap_key_ids.tolist():
            member_mask = inverse == key_id
            member_vi = vi_idx[member_mask]
            member_pi = pi_idx[member_mask]
            if member_vi.numel() < 2:
                continue

            if compute_trace:
                cov_block = covs_vp[member_vi, member_pi]  # [V_overlap, GPB, 3, 3]
                trace = cov_block.diagonal(dim1=-2, dim2=-1).sum(-1)  # [V_overlap, GPB]
                trace_vars.append(torch.var(trace, dim=0, unbiased=False))

            means_block = means_vp[member_vi, member_pi] / voxel_size_t
            center_vars.append(torch.var(means_block, dim=0, unbiased=False).mean(dim=-1))

            if scale_log_ratio_vp is not None:
                scale_block = scale_log_ratio_vp[member_vi, member_pi]
                scale_vars.append(torch.var(scale_block, dim=0, unbiased=False).mean(dim=-1))

            harm_block = harm_vp[member_vi, member_pi]  # [V_overlap, GPB, 3, d_sh]
            beta_block = beta_vp[member_vi, member_pi]  # [V_overlap, GPB]
            beta_vars.append(torch.var(beta_block, dim=0, unbiased=False))

            intensity = harm_block[..., :, 0].mean(dim=-1)  # [V_overlap, GPB]
            intensity_vars.append(torch.var(intensity, dim=0, unbiased=False))

        if not intensity_vars:
            return None

        intensity_var = torch.cat(intensity_vars).mean()
        stats: dict[str, Tensor] = {
            "intensity_var": intensity_var,
            "overlap_blocks": torch.tensor(float(overlap_key_ids.numel()), device=self.device),
        }
        if compute_trace and trace_vars:
            stats["trace_var"] = torch.cat(trace_vars).mean()

        if beta_vars:
            stats["beta_var"] = torch.cat(beta_vars).mean()
        if center_vars:
            stats["center_var"] = torch.cat(center_vars).mean()
        if scale_vars:
            stats["scale_var"] = torch.cat(scale_vars).mean()

        return stats

    def _log_cross_view_consistency_metrics(self, gaussians: GaussiansType, batch) -> None:
        stats = self._compute_cross_view_consistency_stats(gaussians, batch)
        if stats is None:
            return

        self.log("val/consistency/trace_var", stats["trace_var"])
        self.log("val/consistency/intensity_var", stats["intensity_var"])

        if "beta_var" in stats:
            self.log("val/consistency/beta_var", stats["beta_var"])

        self.log("val/consistency/overlap_blocks", stats["overlap_blocks"])

    @rank_zero_only
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        # batch: BatchedExample = self.data_shim(batch)

        if self.global_rank == 0:
            print(
                f"validation step {self.global_step}; "
                f"context = {batch['context']['index'].tolist()}"
            )
            #                 f"scene = {batch['scene']}; "


        # Render Gaussians (multi-view parallel).
        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1
        is_mvc_v2 = batch.get("_mvc_v2", False)
        if isinstance(is_mvc_v2, torch.Tensor):
            is_mvc_v2 = bool(is_mvc_v2.reshape(-1)[0].item())
        
        visualization_dump = {}
        
        # Disable autocast for CUDA rasterization (doesn't support FP16)
        try:
            with torch.cuda.amp.autocast(enabled=False):
                gaussians = self.encoder(
                    batch["context"],
                    self.global_step,
                )
                # Ensure all tensors are FP32
                gaussians.means = gaussians.means.float()
                gaussians.covariances = gaussians.covariances.float()
                gaussians.harmonics = gaussians.harmonics.float()
                gaussians.beta = gaussians.beta.float()
                gaussians.opacities = gaussians.opacities.float()
                
                source_views = batch["context"]["image"].shape[1]
                print(f"[VAL] Step {self.global_step}: "
                      f"Encoder output shape: {gaussians.means.shape} "
                      f"(source_views={source_views}, target_views={v})")

                render_mode = str(getattr(self.train_cfg, "validation_render_mode", "view_aligned")).lower()
                render_gaussians = gaussians
                if is_mvc_v2 and render_mode == "view_aligned":
                    render_gaussians = self._merge_gaussians_mvc_v2(
                        gaussians, batch, b, v
                    )
                elif render_mode not in {"view_aligned", "single_view"}:
                    print(
                        f"[VAL] Unknown validation_render_mode='{render_mode}', "
                        "fallback to single_view"
                    )

                output = self.decoder.forward(
                    render_gaussians,
                    batch["target"]["extrinsics"].float(),
                    batch["target"]["intrinsics"].float(),
                    batch["target"]["near"].squeeze(-1).float(),
                    batch["target"]["far"].squeeze(-1).float(),
                    (h, w),
                    "depth",
                )
        except Exception as exc:
            raise RuntimeError(
                f"Validation forward failed at training step {self.global_step}"
            ) from exc

        # Decoder already reshapes outputs to [B, V, C, H, W] format
        # So output.color is [B, V, 3, H, W], output.depth is [B, V, H, W]
        output_color = output.color  # [B, V, 3, H, W]
        
        output_depth = output.depth  # [B, V, H, W] from decoder
        depth_pred_raw = output_depth.unsqueeze(2)  # [B, V, 1, H, W] for vis_depth_map
        # vis_depth_map expects [H, W] input, returns [3, H, W] colored depth map
        depth_pred = depth_pred_raw[0].repeat(1, 3, 1, 1)  # [V, 3, H, W]        
        # accum, src_img, masks are already in [B, V, H, W] or [B, V, ..., H, W] format from decoder
        # Just unsqueeze to add channel dim if needed: [B, V, H, W] -> [B, V, 1, H, W]
        if output.accum is not None:
            if output.accum.dim() == 4:  # [B, V, H, W]
                output_accum = output.accum.unsqueeze(2)  # [B, V, 1, H, W]
            else:
                output_accum = output.accum
        else:
            output_accum = None
            
        if output.src_img is not None:
            if output.src_img.dim() == 4:  # [B, V, H, W]
                output_src_img = output.src_img.unsqueeze(2)  # [B, V, 1, H, W]
            else:
                output_src_img = output.src_img
        else:
            output_src_img = None
            
        if output.masks is not None:
            if output.masks.dim() == 4:  # [B, V, H, W]
                output_masks = output.masks.unsqueeze(2)  # [B, V, 1, H, W]
            else:
                output_masks = output.masks
        else:
            output_masks = None
        
        rgb_pred = output_color  # [B, V, 3, H, W] already
        accum = output_accum if output_accum is not None else torch.zeros(b, v, 1, h, w, device=rgb_pred.device)
        src_img = output_src_img if output_src_img is not None else torch.zeros(b, v, 1, h, w, device=rgb_pred.device)
        mask_con = output_masks if output_masks is not None else torch.zeros(b, v, 1, h, w, device=rgb_pred.device, dtype=torch.bool)


        # Helper: ensure we pass a sequence of (C,H,W) tensors to vcat/hcat.
        def _to_chw(img: torch.Tensor) -> torch.Tensor:
            """
            Convert any image tensor to CHW format:
            - (H, W)          → (1, H, W)
            - (H, W, C)       → (C, H, W)
            - (C, H, W)       → (C, H, W)
            - No squeeze allowed.
            """
            img = img.cpu()

            # Case 1: grayscale, 2D
            if img.dim() == 2:
                return img.unsqueeze(0)

            # Case 2: 3D image
            if img.dim() == 3:
                C, H, W = img.shape

                # If CHW format already
                if C in (1, 3):
                    return img

                # If last dim is channel → HWC
                if img.shape[-1] in (1, 3):
                    return img.permute(2, 0, 1)

                raise ValueError(f"Cannot determine channel dimension for image: {img.shape}")

            raise ValueError(f"Unsupported image tensor shape: {img.shape}")


        def _ensure_chw_list(x):
            imgs = []
            if isinstance(x, torch.Tensor):
                if x.dim() == 4:
                    for img in x:
                        imgs.append(_to_chw(img.cpu()))
                else:
                    imgs.append(_to_chw(x.cpu()))
            else:
                for img in x:
                    imgs.append(_to_chw(img.cpu()))
            return imgs

        def _minmax_norm_per_view(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            """Normalize each view independently to [0, 1] for stable visualization."""
            x = x.float()
            x_min = x.amin(dim=(1, 2, 3), keepdim=True)
            x_max = x.amax(dim=(1, 2, 3), keepdim=True)
            return (x - x_min) / (x_max - x_min + eps)
        
        # Get point area mask: for each view, project its own independent Gaussian points
        # gaussians.means is [B*V, N, 3]
        # Split into per-view: gaussian[i] corresponds to view[i]
        mask_imgs_list = []
        for view_idx in range(v):
            # Get the Gaussian means for this view: [B, N, 3]
            g_means_view = gaussians.means[b * view_idx : b * (view_idx + 1)].squeeze(0)  # [N, 3]
            # Get the extrinsics for this view: [B, V, 4, 4] -> [B, 1, 4, 4]
            extrin_view = batch["target"]['extrinsics'][:, view_idx:view_idx+1, :, :]  # [B, 1, 4, 4]
            
            # Call rasterize_slice_mask for this view
            # It expects [B, N, 3] means and [B, V, 4, 4] extrinsics
            mask_img_view, _, _ = rasterize_slice_mask(
                g_means_view.unsqueeze(0),  # [1, N, 3]
                extrin_view  # [B, 1, 4, 4]
            )
            # mask_img_view: [B, 1, 3, H, W]
            mask_img_view = mask_img_view[0, 0]  # [3, H, W]
            mask_imgs_list.append(mask_img_view)
        
        # Stack all views: [V, 3, H, W]
        mask_imgs = mask_imgs_list

        # Reshape [B, V, 1, H, W] → [V, 3, H, W] for visualization (repeat channel from 1 to 3)
        accum_vis = accum[0].repeat(1, 3, 1, 1)  # [V, 1, H, W] → [V, 3, H, W]
        src_vis = src_img[0].repeat(1, 3, 1, 1)  # [V, 1, H, W] → [V, 3, H, W]
        mask_con_vis = mask_con[0].float().repeat(1, 3, 1, 1)  # [V, 1, H, W] → [V, 3, H, W]
        
        accum_imgs = _ensure_chw_list(accum_vis)
        src_imgs   = _ensure_chw_list(src_vis)
        mask_con_imgs = _ensure_chw_list(mask_con_vis)


        # Align channel count: gt may be 1-channel, pred is 3-channel
        rgb_gt = batch["target"]["image"][0]  # [V, 1, H, W]


        # direct depth from gaussian means (used for visualization only)
        # gaussian_means = visualization_dump["depth"][0].squeeze()
        # if gaussian_means.shape[-1] == 3:
        #     gaussian_means = gaussian_means.mean(dim=-1)

        # Compute validation metrics (use first view for metrics).
        # rgb_gt: [V, 1, H, W], rgb_pred: [B, V, C, H, W] after reshape
        rgb_gt_first = rgb_gt[0]  # [1, H, W]
        rgb_pred_first = rgb_pred[0, 0]  # [C, H, W]
        
        # If pred is 3-channel RGB, convert to 1-channel for comparison with gt
        if rgb_pred_first.shape[0] == 3:
            rgb_pred_first = rgb_pred_first.mean(dim=0, keepdim=True)  # [1, H, W]
        
        psnr = compute_psnr(rgb_gt_first.unsqueeze(0), rgb_pred_first.unsqueeze(0)).mean()
        self.log(f"val/psnr", psnr)
        lpips = compute_lpips(rgb_gt_first.unsqueeze(0), rgb_pred_first.unsqueeze(0)).mean()
        self.log(f"val/lpips", lpips)
        
        # For SSIM, ensure both are same shape
        rgb_pred_for_ssim = rgb_pred[0]  # [V, C, H, W]
        if rgb_pred_for_ssim.shape[1] == 3:
            rgb_pred_for_ssim = rgb_pred_for_ssim.mean(dim=1, keepdim=True)  # [V, 1, H, W]
        ssim = compute_ssim(rgb_gt, rgb_pred_for_ssim).mean()
        self.log(f"val/ssim", ssim)

        with torch.no_grad():
            try:
                self._log_cross_view_consistency_metrics(gaussians, batch)
            except Exception as e:
                print(f"[VAL] Cross-view consistency analysis failed at step {self.global_step}: {e}")

        # Compute covariance-based statistics for Gaussian analysis
        with torch.no_grad():
            try:
                # # gaussians.covariances: [B*V, N, 3, 3]
                # Sigma = gaussians.covariances.float()  # [B*V, N, 3, 3]
                
                # # Flatten to [B*V*N, 3, 3] for batch eigenvalue computation
                # Sigma_flat = Sigma.reshape(-1, 3, 3)  # [B*V*N, 3, 3]
                
                # # Compute eigenvalues (sorted ascending: smallest to largest)
                # eig = torch.linalg.eigvalsh(Sigma_flat)  # [B*V*N, 3]
                
                # # Compute sigma (sqrt of eigenvalues), ensuring stability
                # sigma = torch.sqrt(eig.clamp_min(1e-12))  # [B*V*N, 3]
                
                # # ① Effective Gaussian size
                # sigma_eff = sigma.mean(dim=-1)  # [B*V*N]
                # sigma_eff_p10 = torch.quantile(sigma_eff, 0.1)
                # sigma_eff_p50 = torch.quantile(sigma_eff, 0.5)
                # sigma_eff_p90 = torch.quantile(sigma_eff, 0.9)
                
                # # ② Anisotropy (极关键)
                # # sigma[:,0] is smallest eigenvalue, sigma[:,2] is largest
                # anisotropy = sigma[:, 2] / (sigma[:, 0] + 1e-6)  # [B*V*N]
                # anisotropy_mean = anisotropy.mean()
                
                # # ③ Volume footprint
                # det = torch.det(Sigma_flat)  # [B*V*N]
                # volume = torch.sqrt(det.clamp_min(1e-12))  # [B*V*N]
                # volume_median = torch.quantile(volume, 0.5)
                
                # # ④ Smallest eigenvalue (最推荐 - 最高空间频率能力)
                # sigma_min = sigma[:, 0]  # [B*V*N]
                # sigma_min_p50 = torch.quantile(sigma_min, 0.5)
                
                # # Log all covariance-based metrics
                # self.log("val/sigma_eff_p10", sigma_eff_p10)  # 高频能力
                # self.log("val/sigma_eff_p50", sigma_eff_p50)  # 整体模糊程度
                # self.log("val/sigma_eff_p90", sigma_eff_p90)  # 大结构覆盖
                # self.log("val/anisotropy_mean", anisotropy_mean)  # Gaussian拉伸程度
                # self.log("val/volume_median", volume_median)  # 整体体积（模糊度）
                # self.log("val/sigma_min_p50", sigma_min_p50)  # 最高空间频率（最敏感指标）

                # ⑤ Opacity distribution statistics
                # gaussians.opacities: [B*V, N] or [B*V, N, 1]
                opacity = gaussians.opacities.float().reshape(-1)
                opacity_mean = opacity.mean()
                opacity_median = torch.quantile(opacity, 0.5)
                opacity_p10 = torch.quantile(opacity, 0.1)
                opacity_p50 = torch.quantile(opacity, 0.5)
                opacity_p90 = torch.quantile(opacity, 0.9)

                self.log("val/opacity_mean", opacity_mean)
                self.log("val/opacity_median", opacity_median)
                self.log("val/opacity_p10", opacity_p10)
                self.log("val/opacity_p50", opacity_p50)
                self.log("val/opacity_p90", opacity_p90)

                # ⑥ Color observation from SH DC term
                # gaussians.harmonics: [B*V, N, C, d_sh], where d_sh=0 is DC color.
                # Average RGB channels to track grayscale-like color statistics.
                color_dc = gaussians.harmonics.float()[..., 0]  # [B*V, N, C]
                color_gray = color_dc.mean(dim=-1).reshape(-1)  # [B*V*N]
                color_mean = color_gray.mean()
                color_median = torch.quantile(color_gray, 0.5)
                color_p10 = torch.quantile(color_gray, 0.1)
                color_p50 = torch.quantile(color_gray, 0.5)
                color_p90 = torch.quantile(color_gray, 0.9)

                self.log("val/color_dc_mean", color_mean)
                self.log("val/color_dc_median", color_median)
                self.log("val/color_dc_p10", color_p10)
                self.log("val/color_dc_p50", color_p50)
                self.log("val/color_dc_p90", color_p90)
                
            except Exception as e:
                # If covariance analysis fails, skip silently to not interrupt validation
                print(f"[VAL] Covariance analysis failed at step {self.global_step}: {e}")

        # Construct comparison image (all views).
        context_img = batch["context"]["image"][0]  # [V, 1, H, W]
        # Ensure 3-channel for visualization inputs
        context_img = context_img if context_img.shape[1] == 3 else context_img.repeat(1, 3, 1, 1)
        vis_rgb_gt = rgb_gt if rgb_gt.shape[1] == 3 else rgb_gt.repeat(1, 3, 1, 1)  # [V, 3, H, W]
        
        # rgb_pred[0] is [V, C, H, W], ensure 3-channel
        vis_rgb_pred = rgb_pred[0]  # [V, C, H, W]
        if vis_rgb_pred.shape[1] == 1:
            vis_rgb_pred = vis_rgb_pred.repeat(1, 3, 1, 1)  # [V, 3, H, W]
        
        # depth_pred: vis_depth_map returns [3,H,W] colored depth, torch.stack gives [V,3,H,W]
        vis_depth_pred = depth_pred  # Already [V, 3, H, W]
        vis_depth_pred_norm = _minmax_norm_per_view(vis_depth_pred)
        src_vis_norm = _minmax_norm_per_view(src_vis)

        context = []
        for i in range(context_img.shape[0]):
            context.append(context_img[i])
        
        # Process gt and pred
        vis_rgb_gt_list = []
        for i in range(vis_rgb_gt.shape[0]):
            vis_rgb_gt_list.append(vis_rgb_gt[i])
        
        vis_rgb_pred_list = []
        for i in range(vis_rgb_pred.shape[0]):
            vis_rgb_pred_list.append(vis_rgb_pred[i])
        
        # Use _ensure_chw_list for depth_pred to handle proper conversion
        vis_depth_pred_list = _ensure_chw_list(vis_depth_pred)
        vis_depth_pred_norm_list = _ensure_chw_list(vis_depth_pred_norm)
        src_imgs_norm = _ensure_chw_list(src_vis_norm)
        
        comparison = hcat(
            add_label(vcat(*context), "Context"),
            add_label(vcat(*vis_rgb_gt_list), "Target (Ground Truth)"),
            add_label(vcat(*vis_rgb_pred_list), "Target (Prediction)"),
            add_label(vcat(*vis_depth_pred_list), "Depth (Prediction)"),
            add_label(vcat(*vis_depth_pred_norm_list), "Depth (Prediction, Norm)"),
            add_label(vcat(*accum_imgs), "accumulation"),
            add_label(vcat(*src_imgs), "src_imgs"),
            add_label(vcat(*src_imgs_norm), "src_imgs (norm)"),
            add_label(vcat(*mask_con_imgs), "mask_con_imgs"),
            add_label(vcat(*mask_imgs), "point area"),
        )

        if self.distiller is not None:
            with torch.no_grad():
                pseudo_gt_all = self.distiller(batch["context"], False)
            # pseudo_gt_all 包含 v 个视图的结果
            depth_list = [pseudo_gt_all[i]['pts3d'][..., -1] for i in range(v)]
            conf_list = [pseudo_gt_all[i]['conf'] for i in range(v)]
            depth_dust = torch.cat(depth_list, dim=0)
            depth_dust = vis_depth_map(depth_dust)
            conf_dust = torch.cat(conf_list, dim=0)
            conf_dust = confidence_map(conf_dust)
            dust_vis = torch.cat([depth_dust, conf_dust], dim=0)
            comparison = hcat(add_label(vcat(*dust_vis), "Context"), comparison)

        self.logger.log_image(
            "comparison",
            [prep_image(add_border(comparison))],
            step=self.global_step,
            # caption=batch["scene"],
        )

        # Render projections and construct projection image.
        # These are disabled for now, since RE10k scenes are effectively unbounded.
        # projections = hcat(
        #         *render_projections(
        #             gaussians,
        #             256,
        #             extra_label="",
        #         )[0]
        #     )
        # self.logger.log_image(
        #     "projection",
        #     [prep_image(add_border(projections))],
        #     step=self.global_step,
        # )

        # Draw cameras.
        # cameras = hcat(*render_cameras(batch, 256))
        # self.logger.log_image(
        #     "cameras", [prep_image(add_border(cameras))], step=self.global_step
        # )

        if self.encoder_visualizer is not None:
            for k, image in self.encoder_visualizer.visualize(
                batch["context"], self.global_step
            ).items():
                self.logger.log_image(k, [prep_image(image)], step=self.global_step)

        # Run video validation step.
        # self.render_video_interpolation(batch)
        # self.render_video_wobble(batch)
        # if self.train_cfg.extended_visualization:
        #     self.render_video_interpolation_exaggerated(batch)

    @rank_zero_only
    def render_video_wobble(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            extrinsics = generate_wobble(
                batch["context"]["extrinsics"][:, 0],
                delta * 0.25,
                t,
            )
            intrinsics = repeat(
                batch["context"]["intrinsics"][:, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return extrinsics, intrinsics

        return self.render_video_generic(batch, trajectory_fn, "wobble", num_frames=60)

    @rank_zero_only
    def render_video_interpolation(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t,
            )
            return extrinsics[None], intrinsics[None]

        return self.render_video_generic(batch, trajectory_fn, "rgb")

    @rank_zero_only
    def render_video_interpolation_exaggerated(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            tf = generate_wobble_transformation(
                delta * 0.5,
                t,
                5,
                scale_radius_with_t=False,
            )
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            return extrinsics @ tf, intrinsics[None]

        return self.render_video_generic(
            batch,
            trajectory_fn,
            "interpolation_exagerrated",
            num_frames=300,
            smooth=False,
            loop_reverse=False,
        )

    @rank_zero_only
    def render_video_generic(
        self,
        batch: BatchedExample,
        trajectory_fn: TrajectoryFn,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = True,
    ) -> None:
        # Render probabilistic estimate of scene.
        gaussians = self.encoder(batch["context"], self.global_step)

        t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=self.device)
        if smooth:
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2

        extrinsics, intrinsics = trajectory_fn(t)

        _, _, _, h, w = batch["context"]["image"].shape

        # TODO: Interpolate near and far planes?
        near = repeat(batch["context"]["near"][:, 0], "b -> b v", v=num_frames)
        far = repeat(batch["context"]["far"][:, 0], "b -> b v", v=num_frames)
        output = self.decoder.forward(
            gaussians, extrinsics, intrinsics, near, far, (h, w), "depth"
        )
        images = [
            vcat(rgb, depth)
            for rgb, depth in zip(output.color[0], vis_depth_map(output.depth[0]))
        ]

        video = torch.stack(images)
        video = (video.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
        if loop_reverse:
            video = pack([video, video[::-1][1:-1]], "* c h w")[0]
        visualizations = {
            f"video/{name}": wandb.Video(video[None], fps=30, format="mp4")
        }

        # Since the PyTorch Lightning doesn't support video logging, log to wandb directly.
        try:
            wandb.log(visualizations)
        except Exception:
            assert isinstance(self.logger, LocalLogger)
            for key, value in visualizations.items():
                tensor = value._prepare_video(value.data)
                clip = ImageSequenceClip(list(tensor), fps=20)
                dir = LOG_PATH / key
                dir.mkdir(exist_ok=True, parents=True)
                clip.write_videofile(
                    str(dir / f"{self.global_step:0>6}.mp4"), logger=None
                )

    def print_preview_metrics(self, metrics: dict[str, Union[float, Tensor]], methods: Optional[list[str]] = None, overlap_tag: Optional[str] = None) -> None:
        if getattr(self, "running_metrics", None) is None:
            self.running_metrics = metrics
            self.running_metric_steps = 1
        else:
            s = self.running_metric_steps
            self.running_metrics = {
                k: ((s * v) + metrics[k]) / (s + 1)
                for k, v in self.running_metrics.items()
            }
            self.running_metric_steps += 1

        if overlap_tag is not None:
            if getattr(self, "running_metrics_sub", None) is None:
                self.running_metrics_sub = {overlap_tag: metrics}
                self.running_metric_steps_sub = {overlap_tag: 1}
            elif overlap_tag not in self.running_metrics_sub:
                self.running_metrics_sub[overlap_tag] = metrics
                self.running_metric_steps_sub[overlap_tag] = 1
            else:
                s = self.running_metric_steps_sub[overlap_tag]
                self.running_metrics_sub[overlap_tag] = {k: ((s * v) + metrics[k]) / (s + 1)
                                                         for k, v in self.running_metrics_sub[overlap_tag].items()}
                self.running_metric_steps_sub[overlap_tag] += 1

        metric_list = ["psnr", "lpips", "ssim"]

        def print_metrics(runing_metric, methods=None):
            table = []
            if methods is None:
                methods = ['ours']

            for method in methods:
                row = [
                    f"{runing_metric[f'{metric}_{method}']:.3f}"
                    for metric in metric_list
                ]
                table.append((method, *row))

            headers = ["Method"] + metric_list
            table = tabulate(table, headers)
            print(table)

        print("All Pairs:")
        print_metrics(self.running_metrics, methods)
        if overlap_tag is not None:
            for k, v in self.running_metrics_sub.items():
                print(f"Overlap: {k}")
                print_metrics(v, methods)

    def configure_optimizers(self):
        base_lr = self.optimizer_cfg.lr
        encoder_lr = (
            self.optimizer_cfg.encoder_lr
            if self.optimizer_cfg.encoder_lr is not None
            else base_lr * self.optimizer_cfg.backbone_lr_multiplier
        )
        decider_lr = (
            self.optimizer_cfg.decider_lr
            if self.optimizer_cfg.decider_lr is not None
            else base_lr * self.optimizer_cfg.backbone_lr_multiplier
        )
        head_lr = self.optimizer_cfg.head_lr if self.optimizer_cfg.head_lr is not None else base_lr

        head_params = []
        decider_params = []
        encoder_params = []
        other_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if any(
                token in name
                for token in (
                    "gaussian_param_head",
                    "gaussian_param_head2",
                    "recon_head",
                    "coords_head",
                )
            ):
                head_params.append(param)
            elif any(
                token in name
                for token in (
                    "backbone.backbone.decoder_embed",
                    "backbone.backbone.dec_blocks",
                    "backbone.backbone.dec_norm",
                    "backbone.backbone.dec_",
                )
            ):
                decider_params.append(param)
            elif any(
                token in name
                for token in (
                    "backbone.backbone.patch_embed",
                    "backbone.backbone.enc_blocks",
                    "backbone.backbone.enc_norm",
                    "backbone.backbone.enc_",
                    "backbone.backbone.mask_token",
                    "backbone.backbone.intrinsic_encoder",
                )
            ):
                encoder_params.append(param)
            else:
                other_params.append(param)

        param_dicts = []
        if head_params:
            param_dicts.append({"params": head_params, "lr": head_lr})
        if decider_params:
            param_dicts.append({"params": decider_params, "lr": decider_lr})
        if encoder_params:
            param_dicts.append({"params": encoder_params, "lr": encoder_lr})
        if other_params:
            param_dicts.append({"params": other_params, "lr": encoder_lr})

        optimizer = torch.optim.AdamW(param_dicts, lr=base_lr, weight_decay=0.05, betas=(0.9, 0.95))
        warm_up_steps = self.optimizer_cfg.warm_up_steps
        warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            1 / warm_up_steps,
            1,
            total_iters=warm_up_steps,
        )

        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=get_cfg()["trainer"]["max_steps"], eta_min=self.optimizer_cfg.lr * 0.1)
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warm_up, lr_scheduler], milestones=[warm_up_steps])

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    @staticmethod
    def _stream_batch_string(value: Any) -> str:
        if isinstance(value, (list, tuple)):
            return str(value[0])
        return str(value)

    @staticmethod
    def _stream_batch_scalar(value: Any) -> int:
        if isinstance(value, Tensor):
            return int(value.reshape(-1)[0].item())
        if isinstance(value, (list, tuple)):
            return ModelWrapper._stream_batch_scalar(value[0])
        return int(value)

    def _stream_flatten_block_store(self, dataset_key: str) -> None:
        """Build render-ready tensors while retaining replaceable block state."""
        import numpy as np

        cache = self._stream_cache[dataset_key]
        block_store = cache["block_store"]
        keys = sorted(block_store)
        if not keys:
            raise RuntimeError(f"Streaming Gaussian store for {dataset_key} is empty")
        blocks = [block_store[key] for key in keys]
        cache["all_means"] = torch.stack(
            [block["means"] for block in blocks]
        ).reshape(1, -1, 3)
        cache["all_covs"] = torch.stack(
            [block["covariances"] for block in blocks]
        ).reshape(1, -1, 3, 3)
        cache["all_harm"] = torch.stack(
            [block["harmonics"] for block in blocks]
        ).reshape(1, -1, 3, blocks[0]["harmonics"].shape[-1])
        cache["all_beta"] = torch.stack(
            [block["beta"] for block in blocks]
        ).reshape(1, -1)
        cache["all_opac"] = torch.stack(
            [block["opacities"] for block in blocks]
        ).reshape(1, -1)
        cache["block_keys"] = torch.tensor(keys, dtype=torch.long)
        cache["block_centers_np"] = np.stack(
            [block["center"].numpy() for block in blocks]
        )
        cache["n_blocks"] = len(keys)

    def _test_step_streaming_local_update(self, batch, batch_idx, phase):
        """Incrementally replace Gaussian blocks predicted from touched voxels.

        Phase 0 predicts one chunk of dirty (local mode) or cumulative active
        (full-reference mode) blocks and directly replaces matching block keys.
        Phase 1 renders a causal held-out target from the persistent block store.
        """
        if not hasattr(self, "_stream_cache"):
            self._stream_cache = {}

        dataset_key = self._stream_batch_string(batch["_stream_dataset_key"])
        update_mode = self._stream_batch_string(batch["_stream_update_mode"])

        if phase == 0:
            window_index = self._stream_batch_scalar(batch["_stream_window_index"])
            total_windows = self._stream_batch_scalar(batch["_stream_total_windows"])
            chunk_index = self._stream_batch_scalar(batch["_stream_chunk_index"])
            total_chunks = self._stream_batch_scalar(batch["_stream_total_chunks"])
            chunk_last = bool(self._stream_batch_scalar(batch["_stream_chunk_last"]))
            reset_store = bool(
                self._stream_batch_scalar(batch["_stream_reset_store"])
            )

            if dataset_key not in self._stream_cache:
                voxel_size = float(batch["_stream_voxel_size"].reshape(-1)[0].item())
                self._stream_cache[dataset_key] = {
                    "block_store": {},
                    "supervision_views": [],
                    "voxel_size": voxel_size,
                    "bbox": {
                        "world_min": batch["_stream_world_min"][0].detach().cpu().numpy(),
                        "voxel_size": voxel_size,
                        "grid_shape": batch["_stream_grid_shape"][0].detach().cpu().tolist(),
                        "fov_x": batch["_stream_fov_x"][0].detach().cpu().tolist(),
                        "fov_z": batch["_stream_fov_z"][0].detach().cpu().tolist(),
                        "target_res_hw": list(batch["context"]["image"].shape[-2:]),
                    },
                    "timing": {"updates": [], "renders_ms": []},
                    "metrics": [],
                    "window_state": {},
                }
            cache = self._stream_cache[dataset_key]
            if reset_store:
                cache["block_store"].clear()

            state = cache["window_state"].setdefault(
                window_index,
                {
                    "start": time.perf_counter(),
                    "encode_ms": 0.0,
                    "replace_ms": 0.0,
                    "new_blocks": 0,
                    "replaced_blocks": 0,
                    "persistent_keys_before": set(cache["block_store"]),
                },
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            encode_t0 = time.perf_counter()
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                gaussians = self.encoder(batch["context"], self.global_step)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            state["encode_ms"] += (time.perf_counter() - encode_t0) * 1000.0

            keys = batch["_stream_block_keys"][0].detach().cpu().long()
            centers = batch["_stream_block_centers"][0].detach().cpu().float()
            block_count = int(keys.shape[0])
            gaussians_per_block = 8 ** 3
            means = gaussians.means[0].detach().float().cpu().reshape(
                block_count, gaussians_per_block, 3
            )
            covariances = gaussians.covariances[0].detach().float().cpu().reshape(
                block_count, gaussians_per_block, 3, 3
            )
            harmonics_raw = gaussians.harmonics[0].detach().float().cpu()
            harmonics = harmonics_raw.reshape(
                block_count, gaussians_per_block, 3, harmonics_raw.shape[-1]
            )
            beta = gaussians.beta[0].detach().float().cpu().reshape(
                block_count, gaussians_per_block
            )
            opacities = gaussians.opacities[0].detach().float().cpu().reshape(
                block_count, gaussians_per_block
            )

            replace_t0 = time.perf_counter()
            block_store = cache["block_store"]
            for block_index in range(block_count):
                key = tuple(int(v) for v in keys[block_index].tolist())
                existed = key in block_store
                block_store[key] = {
                    "means": means[block_index],
                    "covariances": covariances[block_index],
                    "harmonics": harmonics[block_index],
                    "beta": beta[block_index],
                    "opacities": opacities[block_index],
                    "center": centers[block_index],
                }
                state["replaced_blocks" if existed else "new_blocks"] += 1
            state["replace_ms"] += (time.perf_counter() - replace_t0) * 1000.0

            # Render-ready flattened tensors are stale after every replacement.
            for stale_key in (
                "all_means", "all_covs", "all_harm", "all_beta", "all_opac",
                "block_keys", "block_centers_np", "n_blocks",
            ):
                cache.pop(stale_key, None)

            if chunk_last and "_stream_new_source_images" in batch:
                source_ids = batch["_stream_new_source_view_ids"][0].detach().cpu()
                source_images = batch["_stream_new_source_images"][0].detach().cpu()
                source_extrinsics = batch[
                    "_stream_new_source_extrinsics"
                ][0].detach().cpu()
                source_intrinsics = batch[
                    "_stream_new_source_intrinsics"
                ][0].detach().cpu()
                for source_index in range(int(source_ids.numel())):
                    cache["supervision_views"].append(
                        {
                            "view_id": int(source_ids[source_index].item()),
                            "image": source_images[source_index],
                            "extrinsics": source_extrinsics[source_index],
                            "intrinsics": source_intrinsics[source_index],
                            "near": torch.tensor([0.1]),
                            "far": torch.tensor([100.0]),
                        }
                    )

            if chunk_last:
                if (
                    update_mode == "local"
                    and not state["persistent_keys_before"].issubset(block_store)
                ):
                    missing = state["persistent_keys_before"] - set(block_store)
                    raise RuntimeError(
                        "Local streaming update deleted persistent Gaussian "
                        f"blocks at window {window_index}: {len(missing)} missing"
                    )
                finalise_t0 = time.perf_counter()
                self._stream_flatten_block_store(dataset_key)
                finalise_ms = (time.perf_counter() - finalise_t0) * 1000.0
                update_record = {
                    "dataset": dataset_key,
                    "mode": update_mode,
                    "window": window_index,
                    "total_windows": total_windows,
                    "chunks": total_chunks,
                    "dirty_voxels": self._stream_batch_scalar(
                        batch["_stream_dirty_voxels"]
                    ),
                    "written_voxels": self._stream_batch_scalar(
                        batch["_stream_written_voxels"]
                    ),
                    "direction_dirty_voxels": self._stream_batch_scalar(
                        batch["_stream_direction_dirty_voxels"]
                    ),
                    "active_voxels": self._stream_batch_scalar(
                        batch["_stream_active_voxels"]
                    ),
                    "dirty_blocks": self._stream_batch_scalar(
                        batch["_stream_dirty_blocks"]
                    ),
                    "selected_blocks": self._stream_batch_scalar(
                        batch["_stream_selected_blocks"]
                    ),
                    "support_blocks": self._stream_batch_scalar(
                        batch["_stream_support_blocks"]
                    ),
                    "new_support_blocks": self._stream_batch_scalar(
                        batch["_stream_new_support_blocks"]
                    ),
                    "fusion_ms": float(
                        batch["_stream_fusion_ms"].reshape(-1)[0].item()
                    ),
                    "fusion_ms_cumulative": float(
                        batch["_stream_fusion_ms_cumulative"]
                        .reshape(-1)[0]
                        .item()
                    ),
                    "stored_blocks": int(cache["n_blocks"]),
                    "stored_blocks_previous": int(
                        len(state["persistent_keys_before"])
                    ),
                    "new_blocks": int(state["new_blocks"]),
                    "replaced_blocks": int(state["replaced_blocks"]),
                    "encode_ms": float(state["encode_ms"]),
                    "replace_ms": float(state["replace_ms"]),
                    "finalise_ms": float(finalise_ms),
                    "model_update_total_ms": float(
                        (time.perf_counter() - state["start"]) * 1000.0
                    ),
                }
                cache["timing"]["updates"].append(update_record)
                del cache["window_state"][window_index]
                print(f"[STREAM][UPDATE] {json.dumps(update_record, sort_keys=True)}")
            return

        if phase != 1:
            raise ValueError(f"Unknown streaming phase: {phase}")

        cache = self._stream_cache[dataset_key]
        window_index = self._stream_batch_scalar(batch["_stream_window_index"])
        raw_view_id = self._stream_batch_scalar(batch["_stream_raw_view_id"])
        if "all_means" not in cache:
            self._stream_flatten_block_store(dataset_key)
        gaussians = GaussiansType(
            cache["all_means"].to(self.device),
            cache["all_covs"].to(self.device),
            cache["all_harm"].to(self.device),
            cache["all_beta"].to(self.device),
            cache["all_opac"].to(self.device),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        adapt_t0 = time.perf_counter()
        with torch.inference_mode(False):
            adapted = self._va_run_test_time_single_view_optimization(
                dataset_key, cache, batch, raw_view_id
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        adapt_ms = (time.perf_counter() - adapt_t0) * 1000.0
        if adapted is not None:
            gaussians = adapted

        _, _, _, height, width = batch["target"]["image"].shape
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        render_t0 = time.perf_counter()
        output = self.decoder.forward(
            gaussians,
            batch["target"]["extrinsics"].float(),
            batch["target"]["intrinsics"].float(),
            batch["target"]["near"].squeeze(-1).float(),
            batch["target"]["far"].squeeze(-1).float(),
            (height, width),
            "depth",
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        render_ms = (time.perf_counter() - render_t0) * 1000.0
        cache["timing"]["renders_ms"].append(render_ms)

        prediction = output.color[0]
        target = batch["target"]["image"][0]
        if target.shape[1] == 1 and prediction.shape[1] == 3:
            prediction = prediction.mean(dim=1, keepdim=True)
        elif target.shape[1] == 3 and prediction.shape[1] == 1:
            target = target.mean(dim=1, keepdim=True)
        metric_record = {
            "dataset": dataset_key,
            "mode": update_mode,
            "window": window_index,
            "raw_view_id": raw_view_id,
            "window_source_start": self._stream_batch_scalar(
                batch["_stream_window_source_start"]
            ),
            "window_source_end": self._stream_batch_scalar(
                batch["_stream_window_source_end"]
            ),
            "cumulative_sources": self._stream_batch_scalar(
                batch["_stream_cumulative_sources"]
            ),
            "total_sources": self._stream_batch_scalar(
                batch["_stream_total_sources"]
            ),
            "window_target_count": self._stream_batch_scalar(
                batch["_stream_window_target_count"]
            ),
            "blocks": int(cache["n_blocks"]),
            "raa": adapted is not None,
            "adapt_ms": float(adapt_ms),
            "render_ms": float(render_ms),
            "psnr": float(compute_psnr(target, prediction).mean().detach().cpu()),
            "ssim": float(compute_ssim(target, prediction).mean().detach().cpu()),
            "lpips": float(compute_lpips(target, prediction).mean().detach().cpu()),
        }
        cache["metrics"].append(metric_record)
        print(f"[STREAM][METRIC] {json.dumps(metric_record, sort_keys=True)}")

        if self.test_cfg.save_image:
            run_name = get_cfg()["wandb"]["name"]
            output_dir = self.test_cfg.output_path / run_name / "streaming" / dataset_key
            save_image(
                output.color[0, 0],
                output_dir / f"{update_mode}_w{window_index:04d}_v{raw_view_id:06d}.png",
            )
            target_to_save = batch["target"]["image"][0, 0]
            if target_to_save.shape[0] == 1:
                target_to_save = target_to_save.repeat(3, 1, 1)
            save_image(
                target_to_save,
                output_dir / f"target_w{window_index:04d}_v{raw_view_id:06d}.png",
            )

        if bool(self._stream_batch_scalar(batch["_stream_last_sample"])):
            metrics = cache["metrics"]
            summary = {
                "dataset": dataset_key,
                "mode": update_mode,
                "count": len(metrics),
                "psnr": sum(row["psnr"] for row in metrics) / len(metrics),
                "ssim": sum(row["ssim"] for row in metrics) / len(metrics),
                "lpips": sum(row["lpips"] for row in metrics) / len(metrics),
                "render_ms": sum(row["render_ms"] for row in metrics) / len(metrics),
                "adapt_ms": sum(row["adapt_ms"] for row in metrics) / len(metrics),
                "total_model_update_ms": sum(
                    row["model_update_total_ms"]
                    for row in cache["timing"]["updates"]
                ),
            }
            print(f"[STREAM][SUMMARY] {json.dumps(summary, sort_keys=True)}")
            del self._stream_cache[dataset_key]
            torch.cuda.empty_cache()
        return metric_record

    @staticmethod
    def _tt_is_hb50_mode(mode: str) -> bool:
        mode = str(mode).lower()
        return mode == "test_time_harmonics_beta"

    @staticmethod
    def _tt_metric_pair(output_color: Tensor, target: Tensor) -> tuple[float, float]:
        pred = output_color[0]
        gt = target[0]
        if gt.shape[1] == 1 and pred.shape[1] == 3:
            pred = pred.mean(dim=1, keepdim=True)
        elif gt.shape[1] == 3 and pred.shape[1] == 1:
            gt = gt.mean(dim=1, keepdim=True)
        return (
            float(compute_psnr(gt, pred).mean().detach().cpu()),
            float(compute_ssim(gt, pred).mean().detach().cpu()),
        )

    @staticmethod
    def _gv_store_supervision_views_from_batch(cache: dict[str, Any], batch: dict[str, Any]) -> None:
        if "_gv_supervision_view_ids" not in batch:
            return
        if cache.get("supervision_views"):
            return

        view_ids = batch["_gv_supervision_view_ids"]
        images = batch["_gv_supervision_images"]
        extrinsics = batch["_gv_supervision_extrinsics"]
        intrinsics = batch["_gv_supervision_intrinsics"]
        near = batch["_gv_supervision_near"]
        far = batch["_gv_supervision_far"]

        if view_ids.dim() > 1:
            view_ids = view_ids[0]
        if images.dim() > 4:
            images = images[0]
        if extrinsics.dim() > 3:
            extrinsics = extrinsics[0]
        if intrinsics.dim() > 3:
            intrinsics = intrinsics[0]
        if near.dim() > 2:
            near = near[0]
        if far.dim() > 2:
            far = far[0]

        supervision_views = []
        for i in range(int(view_ids.numel())):
            supervision_views.append(
                {
                    "view_id": int(view_ids[i].item()),
                    "image": images[i].cpu(),
                    "extrinsics": extrinsics[i].cpu(),
                    "intrinsics": intrinsics[i].cpu(),
                    "near": near[i].cpu(),
                    "far": far[i].cpu(),
                }
            )
        cache["supervision_views"] = supervision_views

    @staticmethod
    def _va_find_relevant_blocks_slab(
        c2w_np,
        block_centers_np,
        fov_x,
        fov_z,
        voxel_size,
        expansion=0.01,
        block_radius_scale=1.0,
    ):
        """Conservatively keep spatial blocks that can intersect a probe slab.

        The fused cache stores each block's Gaussians contiguously.  Testing the
        small block-center array here avoids scanning every Gaussian in the CUDA
        rasterizer.  A rotated block is bounded by its half diagonal; expansion
        provides extra room for Gaussian covariance support beyond the block.
        """
        import numpy as np

        centers = np.asarray(block_centers_np, dtype=np.float64)
        if centers.size == 0:
            return np.zeros((0,), dtype=bool)

        pts_h = np.concatenate(
            [centers, np.ones((centers.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        w2c = np.linalg.inv(np.asarray(c2w_np, dtype=np.float64))
        local = (w2c @ pts_h.T)[:3, :].T

        block_size = 8.0 * float(voxel_size)
        block_half_diagonal = 0.5 * math.sqrt(3.0) * block_size
        margin = max(0.0, float(expansion)) + max(
            0.0, float(block_radius_scale)
        ) * block_half_diagonal
        fov_x = np.asarray(fov_x, dtype=np.float64)
        fov_z = np.asarray(fov_z, dtype=np.float64)
        mask = (
            (local[:, 0] >= fov_x[0] - margin)
            & (local[:, 0] <= fov_x[1] + margin)
            & (local[:, 2] >= fov_z[0] - margin)
            & (local[:, 2] <= fov_z[1] + margin)
            & (np.abs(local[:, 1]) <= margin)
        )
        if not mask.any():
            return np.ones(centers.shape[0], dtype=bool)
        return mask

    def _gv_run_test_time_harmonics_beta(self, dataset_key, cache, batch, raw_view_id, gaussians):
        adaptation_cache = dict(cache)
        for key, value in zip(("all_means", "all_covs", "all_harm", "all_beta", "all_opac"),
                              (gaussians.means, gaussians.covariances, gaussians.harmonics, gaussians.beta, gaussians.opacities)):
            adaptation_cache[key] = value
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = self._va_run_test_time_single_view_optimization(dataset_key, adaptation_cache, batch, raw_view_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cache.setdefault("timing", {}).setdefault("tt_opt_ms", []).append((time.perf_counter() - started) * 1000.0)
        return result

    def _prepare_render_scene(self, cache, batch):
        scene = gaussian_scene(cache, self.device, self.test_cfg.test_time_keep_gpu_cache)
        if not self.test_cfg.test_time_slab_prefilter:
            return scene
        if not self.test_cfg.test_time_keep_gpu_cache:
            raise ValueError("Slab prefilter requires a resident Gaussian cache")
        centers = cache.get("block_centers_np")
        if centers is None:
            raise ValueError("Slab prefilter requires block centers")
        bbox = cache["bbox"]
        mask = self._va_find_relevant_blocks_slab(
            batch["target"]["extrinsics"][0,0].detach().cpu().numpy(), centers,
            bbox["fov_x"], bbox["fov_z"], float(bbox["voxel_size"]),
            expansion=self.test_cfg.test_time_slab_expansion_m,
            block_radius_scale=self.test_cfg.test_time_slab_block_radius_scale)
        indices = torch.from_numpy(mask.nonzero()[0]).long().to(self.device)
        if indices.numel() == 0:
            return scene
        return gather_blocks(scene, indices, int(cache["n_blocks"]),
                             int(cache.get("group_size",512)), cache)








