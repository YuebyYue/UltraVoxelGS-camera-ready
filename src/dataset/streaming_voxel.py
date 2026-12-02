"""Persistent online voxel fusion for local streaming Gaussian updates.

The state deliberately has no change threshold.  A voxel is dirty exactly when
the current source window contributes a non-zero fusion weight to it.  Dirty
voxels are lifted to their containing 8^3 blocks for voxel-to-Gaussian updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class StreamingUpdate:
    view_ids: tuple[int, ...]
    dirty_voxel_flat: Tensor
    dirty_voxel_xyz: Tensor
    dirty_block_keys: Tensor
    window_support_block_keys: Tensor
    new_support_block_keys: Tensor
    active_voxels: int
    dirty_voxels: int
    written_voxels: int
    direction_dirty_voxels: int
    support_blocks: int


class StreamingVoxelAccumulator:
    """Incrementally fuse ultrasound slices into a fixed world voxel grid."""

    def __init__(
        self,
        *,
        world_min: Sequence[float],
        grid_shape: Sequence[int],
        voxel_size: float,
        fov_x: Sequence[float],
        fov_z: Sequence[float],
        target_res: Sequence[int],
        thickness: float,
        search_radius: float,
        decay_alpha: float,
        norm_value: float | None,
        block_voxels: int = 8,
        support_expansion: float = 0.01,
        projection_mode: str = "runtime_f32",
        quantize_uint8: bool = False,
        device: str | torch.device = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.support_world_min = torch.as_tensor(
            world_min, dtype=torch.float64, device=self.device
        )
        self.world_min = torch.as_tensor(
            world_min, dtype=torch.float32, device=self.device
        )
        self.grid_shape = torch.as_tensor(
            grid_shape, dtype=torch.long, device=self.device
        )
        self.grid_shape_tuple = tuple(int(v) for v in grid_shape)
        self.voxel_size = float(voxel_size)
        self.thickness = float(thickness)
        self.search_radius = float(search_radius)
        self.decay_alpha = float(decay_alpha)
        self.norm_value = None if norm_value is None else float(norm_value)
        self.block_voxels = int(block_voxels)
        self.support_expansion = float(support_expansion)
        self.projection_mode = str(projection_mode).strip().lower()
        self.quantize_uint8 = bool(quantize_uint8)
        if self.projection_mode not in {"runtime_f32", "legacy_f64_world_f32"}:
            raise ValueError(
                "projection_mode must be runtime_f32 or legacy_f64_world_f32"
            )
        if self.block_voxels <= 0:
            raise ValueError("block_voxels must be positive")
        if self.voxel_size <= 0 or self.search_radius <= 0:
            raise ValueError("voxel_size and search_radius must be positive")

        total = int(np.prod(self.grid_shape_tuple))
        self.fused_sum = torch.zeros(
            (total, 3), dtype=torch.float32, device=self.device
        )
        self.weight_sum = torch.zeros(
            total, dtype=torch.float32, device=self.device
        )
        self.nearest_camera_dist2 = torch.full(
            (total,), float("inf"), dtype=torch.float32, device=self.device
        )
        self.view_dirs = torch.zeros(
            (total, 3), dtype=torch.float32, device=self.device
        )
        self.voxel_grid = torch.zeros(
            (*self.grid_shape_tuple, 4), dtype=torch.float32, device="cpu"
        )
        self.local_points = self._make_local_points(
            target_res,
            fov_x,
            fov_z,
            self.device,
            dtype=(
                torch.float64
                if self.projection_mode == "legacy_f64_world_f32"
                else torch.float32
            ),
        )
        self.support_local_points = self._make_local_points(
            target_res,
            (
                float(fov_x[0]) - self.support_expansion,
                float(fov_x[1]) + self.support_expansion,
            ),
            (
                float(fov_z[0]) - self.support_expansion,
                float(fov_z[1]) + self.support_expansion,
            ),
            self.device,
            dtype=torch.float64,
        )
        self.offsets_27 = torch.tensor(
            [
                (dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ],
            dtype=torch.long,
            device=self.device,
        )
        self.observed_camera_centers: list[Tensor] = []
        padded_shape = (
            (self.grid_shape + self.block_voxels - 1) // self.block_voxels
        ) * self.block_voxels
        self.padded_grid_shape = padded_shape
        self.block_grid_shape = padded_shape // self.block_voxels
        self.support_block_mask = torch.zeros(
            int(torch.prod(self.block_grid_shape).item()),
            dtype=torch.bool,
            device=self.device,
        )

    @classmethod
    @torch.no_grad()
    def bbox_from_poses(
        cls,
        poses_c2w: Tensor,
        *,
        target_res: Sequence[int],
        fov_x: Sequence[float],
        fov_z: Sequence[float],
        voxel_size: float,
        device: str | torch.device = "cuda",
        pose_batch_size: int = 16,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Reproduce the original online-runtime bbox from source poses.

        The bbox deliberately uses the unexpanded image FOV.  FOV expansion is
        applied only when selecting support blocks, matching the historical
        online random-stride implementation.
        """
        generation_device = torch.device(device)
        poses = poses_c2w.to(generation_device, dtype=torch.float64)
        local = cls._make_local_points(
            target_res,
            fov_x,
            fov_z,
            generation_device,
            dtype=torch.float64,
        )
        minima: list[Tensor] = []
        maxima: list[Tensor] = []
        batch_size = max(1, int(pose_batch_size))
        for start in range(0, len(poses), batch_size):
            pose_batch = poses[start : start + batch_size]
            world = torch.bmm(
                pose_batch,
                local.T.unsqueeze(0).expand(len(pose_batch), -1, -1),
            )[:, :3]
            minima.append(world.amin(dim=(0, 2)))
            maxima.append(world.amax(dim=(0, 2)))
        world_min = torch.stack(minima).amin(dim=0)
        world_max = torch.stack(maxima).amax(dim=0)
        grid_shape = torch.clamp(
            torch.ceil((world_max - world_min) / float(voxel_size)).long(),
            min=1,
        )
        return world_min.cpu(), world_max.cpu(), grid_shape.cpu()

    @staticmethod
    def _make_local_points(
        target_res: Sequence[int],
        fov_x: Sequence[float],
        fov_z: Sequence[float],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        h, w = int(target_res[0]), int(target_res[1])
        xs = torch.linspace(
            float(fov_x[0]), float(fov_x[1]), w, device=device, dtype=dtype
        )
        zs = torch.linspace(
            float(fov_z[0]), float(fov_z[1]), h, device=device, dtype=dtype
        )
        grid_z, grid_x = torch.meshgrid(zs, xs, indexing="ij")
        return torch.stack(
            [
                grid_x.reshape(-1),
                torch.zeros(h * w, device=device, dtype=dtype),
                grid_z.reshape(-1),
                torch.ones(h * w, device=device, dtype=dtype),
            ],
            dim=1,
        ).to(dtype=dtype)

    @property
    def total_voxels(self) -> int:
        return int(self.weight_sum.numel())

    def _block_keys_to_flat(self, keys: Tensor) -> Tensor:
        if not keys.numel():
            return torch.empty(0, dtype=torch.long, device=self.device)
        keys = keys.to(self.device, dtype=torch.long)
        return (
            keys[:, 0] * self.block_grid_shape[1] * self.block_grid_shape[2]
            + keys[:, 1] * self.block_grid_shape[2]
            + keys[:, 2]
        )

    def _flat_to_block_keys(self, flat: Tensor) -> Tensor:
        if not flat.numel():
            return torch.empty((0, 3), dtype=torch.long, device=self.device)
        nby, nbz = self.block_grid_shape[1], self.block_grid_shape[2]
        bx = flat // (nby * nbz)
        by = (flat % (nby * nbz)) // nbz
        bz = flat % nbz
        return torch.stack([bx, by, bz], dim=1)

    @torch.no_grad()
    def support_blocks_for_poses(self, poses_c2w: Tensor) -> Tensor:
        """Return the original expanded-FOV block support for these poses."""
        poses = poses_c2w.to(self.device, dtype=torch.float64)
        world = torch.bmm(
            poses,
            self.support_local_points.T.unsqueeze(0).expand(len(poses), -1, -1),
        )[:, :3].transpose(1, 2)
        voxel_xyz = torch.floor(
            (world - self.support_world_min) / self.voxel_size
        ).long()
        voxel_xyz = torch.minimum(
            torch.maximum(voxel_xyz, torch.zeros_like(voxel_xyz)),
            self.padded_grid_shape - 1,
        )
        block_keys = voxel_xyz // self.block_voxels
        flat = self._block_keys_to_flat(block_keys.reshape(-1, 3))
        return self._flat_to_block_keys(torch.unique(flat, sorted=True))

    @torch.no_grad()
    def _register_support_blocks(self, window_keys: Tensor) -> Tensor:
        flat = self._block_keys_to_flat(window_keys)
        is_new = ~self.support_block_mask[flat]
        new_flat = flat[is_new]
        self.support_block_mask[flat] = True
        return self._flat_to_block_keys(new_flat)

    def support_block_keys(self) -> Tensor:
        flat = self.support_block_mask.nonzero(as_tuple=True)[0]
        return self._flat_to_block_keys(flat).cpu()

    def filter_supported_blocks(self, keys: Tensor) -> Tensor:
        """Keep dirty keys inside the geometric support universe."""
        if not keys.numel():
            return torch.empty((0, 3), dtype=torch.long)
        keys_device = keys.to(self.device, dtype=torch.long)
        flat = self._block_keys_to_flat(keys_device)
        return keys_device[self.support_block_mask[flat]].cpu()

    @torch.no_grad()
    def add_window(
        self,
        view_ids: Iterable[int],
        poses_c2w: Tensor,
        image_loader: Callable[[int], Tensor],
        *,
        view_batch_size: int = 4,
    ) -> StreamingUpdate:
        ids = tuple(int(v) for v in view_ids)
        if not ids:
            raise ValueError("streaming window must contain at least one view")
        selected_poses = poses_c2w[list(ids)]
        poses_f32 = selected_poses.to(self.device, dtype=torch.float32)
        window_support = self.support_blocks_for_poses(selected_poses)
        new_support = self._register_support_blocks(window_support)
        previously_active = self.weight_sum > 0
        window_dirty: list[Tensor] = []
        for start in range(0, len(ids), max(1, int(view_batch_size))):
            batch_ids = ids[start : start + max(1, int(view_batch_size))]
            batch_poses_f32 = poses_f32[start : start + len(batch_ids)]
            images = torch.stack(
                [image_loader(view_id).reshape(-1) for view_id in batch_ids],
                dim=0,
            ).to(self.device, dtype=torch.float32)
            projection_dtype = self.local_points.dtype
            batch_projection_poses = selected_poses[
                start : start + len(batch_ids)
            ].to(self.device, dtype=projection_dtype)
            world = torch.bmm(
                batch_projection_poses,
                self.local_points.T.unsqueeze(0).expand(len(batch_ids), -1, -1),
            )[:, :3, :].transpose(1, 2).float()
            dirty = self._scatter_batch(world, images, batch_poses_f32)
            if dirty.numel():
                window_dirty.append(dirty)

        camera_centers = poses_f32[:, :3, 3].detach()
        self.observed_camera_centers.extend(center for center in camera_centers)
        if window_dirty:
            dirty_flat = torch.unique(torch.cat(window_dirty), sorted=True)
        else:
            dirty_flat = torch.empty(0, dtype=torch.long, device=self.device)
        newly_active = dirty_flat[~previously_active[dirty_flat]]
        existing_active = previously_active.nonzero(as_tuple=True)[0]
        direction_dirty = self._update_nearest_directions(
            existing_active,
            camera_centers,
        )
        if newly_active.numel():
            all_camera_centers = torch.stack(self.observed_camera_centers, dim=0)
            self._update_nearest_directions(newly_active, all_camera_centers)
        feature_dirty = torch.unique(
            torch.cat([dirty_flat, direction_dirty]), sorted=True
        )
        dirty_xyz = self.flat_to_xyz(feature_dirty)
        self._refresh_voxel_features(feature_dirty, dirty_xyz)
        dirty_blocks = (
            torch.unique(dirty_xyz // self.block_voxels, dim=0, sorted=True)
            if dirty_xyz.numel()
            else torch.empty((0, 3), dtype=torch.long, device=self.device)
        )
        return StreamingUpdate(
            view_ids=ids,
            dirty_voxel_flat=feature_dirty.detach().cpu(),
            dirty_voxel_xyz=dirty_xyz.detach().cpu(),
            dirty_block_keys=dirty_blocks.detach().cpu(),
            window_support_block_keys=window_support.detach().cpu(),
            new_support_block_keys=new_support.detach().cpu(),
            active_voxels=int((self.weight_sum > 0).sum().item()),
            dirty_voxels=int(feature_dirty.numel()),
            written_voxels=int(dirty_flat.numel()),
            direction_dirty_voxels=int(direction_dirty.numel()),
            support_blocks=int(self.support_block_mask.sum().item()),
        )

    @torch.no_grad()
    def _scatter_batch(self, world_pts: Tensor, images: Tensor, c2w: Tensor) -> Tensor:
        batch, pixels, _ = world_pts.shape
        world_flat = world_pts.reshape(batch * pixels, 3)
        base = torch.floor(
            (world_flat - self.world_min) / self.voxel_size
        ).long()
        neighbors = base.unsqueeze(1) + self.offsets_27.unsqueeze(0)
        in_bounds = (
            (neighbors[..., 0] >= 0)
            & (neighbors[..., 0] < self.grid_shape[0])
            & (neighbors[..., 1] >= 0)
            & (neighbors[..., 1] < self.grid_shape[1])
            & (neighbors[..., 2] >= 0)
            & (neighbors[..., 2] < self.grid_shape[2])
        )
        clamped = neighbors.clamp_min(0)
        for axis in range(3):
            clamped[..., axis].clamp_max_(self.grid_shape[axis] - 1)
        centers = self.world_min + (clamped.float() + 0.5) * self.voxel_size
        distances = torch.linalg.norm(world_flat.unsqueeze(1) - centers, dim=2)
        normals = c2w[:, :3, 1]
        cameras = c2w[:, :3, 3]
        pixel_view = torch.arange(batch, device=self.device).repeat_interleave(pixels)
        plane_dist = (
            (centers - cameras[pixel_view].unsqueeze(1))
            * normals[pixel_view].unsqueeze(1)
        ).sum(dim=2)
        valid = (
            in_bounds
            & (distances <= self.search_radius)
            & (plane_dist.abs() <= self.thickness)
        ).reshape(-1)
        if not bool(valid.any()):
            return torch.empty(0, dtype=torch.long, device=self.device)

        flat_voxel = (
            clamped[..., 0] * self.grid_shape[1] * self.grid_shape[2]
            + clamped[..., 1] * self.grid_shape[2]
            + clamped[..., 2]
        ).reshape(-1)
        global_pixel = (
            torch.arange(batch * pixels, device=self.device)
            .unsqueeze(1)
            .expand(-1, 27)
            .reshape(-1)
        )
        voxel = flat_voxel[valid]
        dist = distances.reshape(-1)[valid]
        gpixel = global_pixel[valid]
        view = gpixel // pixels
        local_pixel = gpixel % pixels
        brightness = images[view, local_pixel]

        group_key = voxel * batch + view
        by_brightness = torch.argsort(-brightness, stable=True)
        by_group = torch.argsort(group_key[by_brightness], stable=True)
        order = by_brightness[by_group]
        voxel = voxel[order]
        dist = dist[order]
        view = view[order]
        local_pixel = local_pixel[order]
        group_key = group_key[order]
        is_new = torch.ones(len(voxel), dtype=torch.bool, device=self.device)
        if len(voxel) > 1:
            is_new[1:] = group_key[1:] != group_key[:-1]
        starts = is_new.nonzero(as_tuple=True)[0]
        group_id = torch.cumsum(is_new.long(), dim=0) - 1
        rank = torch.arange(len(voxel), device=self.device) - starts[group_id]
        keep = rank < 3
        voxel = voxel[keep]
        dist = dist[keep]
        view = view[keep]
        local_pixel = local_pixel[keep]

        weights = (1.0 / (1.0 + dist / self.search_radius)) ** self.decay_alpha
        values = images[view, local_pixel] * 255.0
        colors = values.unsqueeze(1).expand(-1, 3)
        self.fused_sum.scatter_add_(
            0, voxel.unsqueeze(1).expand(-1, 3), colors * weights.unsqueeze(1)
        )
        self.weight_sum.scatter_add_(0, voxel, weights)
        return torch.unique(voxel, sorted=False)

    def flat_to_xyz(self, flat: Tensor) -> Tensor:
        if not flat.numel():
            return torch.empty((0, 3), dtype=torch.long, device=flat.device)
        ny, nz = self.grid_shape[1], self.grid_shape[2]
        x = flat // (ny * nz)
        y = (flat % (ny * nz)) // nz
        z = flat % nz
        return torch.stack([x, y, z], dim=1)

    @torch.no_grad()
    def _update_nearest_directions(
        self,
        voxel_flat: Tensor,
        candidate_camera_centers: Tensor,
        *,
        voxel_batch_size: int = 20000,
    ) -> Tensor:
        """Update nearest-camera direction and return voxels whose value changed."""
        if not voxel_flat.numel() or not candidate_camera_centers.numel():
            return torch.empty(0, dtype=torch.long, device=self.device)
        cameras = candidate_camera_centers.to(self.device, dtype=torch.float32)
        changed: list[Tensor] = []
        for start in range(0, len(voxel_flat), max(1, int(voxel_batch_size))):
            flat = voxel_flat[start : start + max(1, int(voxel_batch_size))]
            xyz = self.flat_to_xyz(flat)
            centers = self.world_min + (xyz.float() + 0.5) * self.voxel_size
            delta = centers.unsqueeze(1) - cameras.unsqueeze(0)
            dist2 = delta.square().sum(dim=2)
            best_dist2, best_camera = dist2.min(dim=1)
            improve = best_dist2 < self.nearest_camera_dist2[flat]
            if bool(improve.any()):
                selected_flat = flat[improve]
                selected_delta = delta[improve, best_camera[improve]]
                self.nearest_camera_dist2[selected_flat] = best_dist2[improve]
                self.view_dirs[selected_flat] = selected_delta / (
                    torch.linalg.norm(selected_delta, dim=1, keepdim=True) + 1e-12
                )
                changed.append(selected_flat)
        if not changed:
            return torch.empty(0, dtype=torch.long, device=self.device)
        return torch.cat(changed)

    def _refresh_voxel_features(
        self, dirty_flat: Tensor, dirty_xyz: Tensor
    ) -> None:
        if not dirty_flat.numel():
            return
        gray = self.fused_sum[dirty_flat, 0] / self.weight_sum[dirty_flat]
        gray = gray.clamp(0, 255)
        if self.quantize_uint8:
            gray = gray.to(torch.uint8).float()
        gray = gray / 255.0
        if self.norm_value is not None:
            gray = gray / self.norm_value
        features = torch.cat(
            [gray.unsqueeze(1), self.view_dirs[dirty_flat]], dim=1
        ).detach().cpu()
        xyz = dirty_xyz.detach().cpu()
        self.voxel_grid[xyz[:, 0], xyz[:, 1], xyz[:, 2]] = features

    def active_block_keys(self) -> Tensor:
        active_flat = (self.weight_sum > 0).nonzero(as_tuple=True)[0]
        xyz = self.flat_to_xyz(active_flat)
        if not xyz.numel():
            return torch.empty((0, 3), dtype=torch.long)
        return torch.unique(xyz // self.block_voxels, dim=0, sorted=True).cpu()

    def gather_blocks(self, block_keys: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return centers, per-voxel world coordinates, and voxel features."""
        keys = torch.as_tensor(block_keys, dtype=torch.long, device="cpu")
        if keys.numel() == 0:
            return (
                torch.empty((0, 3), dtype=torch.float32),
                torch.empty((0, self.block_voxels, self.block_voxels, self.block_voxels, 3)),
                torch.empty((0, self.block_voxels, self.block_voxels, self.block_voxels, 4)),
            )
        offsets = torch.arange(self.block_voxels, dtype=torch.long)
        ox, oy, oz = torch.meshgrid(offsets, offsets, offsets, indexing="ij")
        local = torch.stack([ox, oy, oz], dim=-1)
        voxel_xyz = keys[:, None, None, None, :] * self.block_voxels + local
        shape = torch.as_tensor(self.grid_shape_tuple, dtype=torch.long)
        valid = ((voxel_xyz >= 0) & (voxel_xyz < shape)).all(dim=-1)
        safe = torch.minimum(torch.maximum(voxel_xyz, torch.zeros_like(voxel_xyz)), shape - 1)
        voxels = self.voxel_grid[safe[..., 0], safe[..., 1], safe[..., 2]]
        voxels = voxels * valid.unsqueeze(-1)
        world_min = self.world_min.detach().cpu()
        coords = world_min + (voxel_xyz.float() + 0.5) * self.voxel_size
        centers = world_min + (
            keys.float() * self.block_voxels + self.block_voxels / 2.0
        ) * self.voxel_size
        return centers.float(), coords.float(), voxels.float()
