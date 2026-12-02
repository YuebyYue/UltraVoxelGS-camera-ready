from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def _as_batched_world_min(world_min: Tensor, batch_size: int, device, dtype) -> Tensor:
    world_min = torch.as_tensor(world_min, device=device, dtype=dtype)
    if world_min.dim() == 1:
        world_min = world_min.unsqueeze(0)
    if world_min.shape[0] == 1 and batch_size > 1:
        world_min = world_min.expand(batch_size, -1)
    return world_min


def _as_batched_voxel_size(voxel_size: Tensor, batch_size: int, device, dtype) -> Tensor:
    voxel_size = torch.as_tensor(voxel_size, device=device, dtype=dtype)
    if voxel_size.dim() == 0:
        voxel_size = voxel_size.reshape(1, 1)
    elif voxel_size.dim() == 1:
        voxel_size = voxel_size.reshape(-1, 1)
    if voxel_size.shape[0] == 1 and batch_size > 1:
        voxel_size = voxel_size.expand(batch_size, -1)
    return voxel_size


def scatter_voxel_values_to_dense_grid(
    values: Tensor,
    coords_world: Tensor,
    world_min: Tensor,
    voxel_size: Tensor,
    grid_shape: Sequence[int],
    channel: int = 0,
) -> Tensor:
    """Scatter patch/head voxel values into a dense voxel grid."""
    if values.dim() == 3:
        b, p, flat = values.shape
        if flat % 512 != 0:
            raise ValueError(f"Expected last dim divisible by 512, got {values.shape}")
        c = flat // 512
        values = values.reshape(b, p, 512, c)
    elif values.dim() == 6:
        b, p, sx, sy, sz, c = values.shape
        values = values.reshape(b, p, sx * sy * sz, c)
    elif values.dim() != 4:
        raise ValueError(f"Unsupported values shape: {values.shape}")

    if coords_world.dim() == 6:
        b, p, sx, sy, sz, _ = coords_world.shape
        coords_world = coords_world.reshape(b, p, sx * sy * sz, 3)
    elif coords_world.dim() != 4:
        raise ValueError(f"Unsupported coords_world shape: {coords_world.shape}")

    if values.shape[:3] != coords_world.shape[:3]:
        raise ValueError(f"values/coords mismatch: {values.shape} vs {coords_world.shape}")

    device = values.device
    dtype = values.dtype
    batch_size = values.shape[0]
    nx, ny, nz = [int(x) for x in grid_shape]

    world_min = _as_batched_world_min(world_min, batch_size, device, dtype)
    voxel_size = _as_batched_voxel_size(voxel_size, batch_size, device, dtype)

    vals = values[..., channel].reshape(-1)
    coords = coords_world.reshape(batch_size, -1, 3)
    idx = torch.floor((coords - world_min[:, None, :]) / voxel_size[:, None, :]).long()

    batch_ids = torch.arange(batch_size, device=device).repeat_interleave(idx.shape[1])
    idx = idx.reshape(-1, 3)

    x = idx[:, 0]
    y = idx[:, 1]
    z = idx[:, 2]
    valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)

    dense = values.new_zeros((batch_size, nx, ny, nz))
    count = values.new_zeros((batch_size, nx, ny, nz))

    dense.index_put_(
        (batch_ids[valid], x[valid], y[valid], z[valid]),
        vals[valid],
        accumulate=True,
    )
    count.index_put_(
        (batch_ids[valid], x[valid], y[valid], z[valid]),
        torch.ones_like(vals[valid]),
        accumulate=True,
    )

    return dense / count.clamp_min(1.0)


def render_dense_voxel_grid_slab_trilinear(
    voxel_grid: Tensor,
    c2w: Tensor,
    world_min: Tensor,
    voxel_size: Tensor,
    target_hw: tuple[int, int],
    fov_x: tuple[float, float],
    fov_z: tuple[float, float],
    slab_half_width_voxels: int = 1,
    padding_mode: str = "zeros",
) -> Tensor:
    """Differentiable slab-trilinear slice renderer for ultrasound planes."""
    if voxel_grid.dim() == 4:
        voxel_grid = voxel_grid.unsqueeze(1)
    if voxel_grid.dim() != 5 or voxel_grid.shape[1] != 1:
        raise ValueError(
            f"voxel_grid must be [B,nx,ny,nz] or [B,1,nx,ny,nz], got {voxel_grid.shape}"
        )

    b, _, nx, ny, nz = voxel_grid.shape
    device = voxel_grid.device
    dtype = voxel_grid.dtype
    h, w = target_hw

    if c2w.dim() == 2:
        c2w = c2w.unsqueeze(0)
    if c2w.shape[0] == 1 and b > 1:
        c2w = c2w.expand(b, -1, -1)
    c2w = c2w.to(device=device, dtype=dtype)

    world_min = _as_batched_world_min(world_min, b, device, dtype)
    voxel_size = _as_batched_voxel_size(voxel_size, b, device, dtype)

    xs = torch.linspace(float(fov_x[0]), float(fov_x[1]), w, device=device, dtype=dtype)
    zs = torch.linspace(float(fov_z[0]), float(fov_z[1]), h, device=device, dtype=dtype)
    grid_z, grid_x = torch.meshgrid(zs, xs, indexing="ij")

    # grid_sample 5D input is [B, C, D, H, W]. The dense grid axes are
    # [x, y, z], so we permute to [z, y, x].
    volume = voxel_grid.permute(0, 1, 4, 3, 2).contiguous()

    rendered = []
    slab_half = max(0, int(slab_half_width_voxels))
    for off in range(-slab_half, slab_half + 1):
        y_offset = voxel_size.reshape(b, 1, 1) * float(off)
        local = torch.stack(
            [
                grid_x.expand(b, -1, -1),
                y_offset.expand(-1, h, w),
                grid_z.expand(b, -1, -1),
                torch.ones((b, h, w), device=device, dtype=dtype),
            ],
            dim=-1,
        )

        world = torch.matmul(local.reshape(b, h * w, 4), c2w.transpose(-1, -2))[..., :3]
        voxel_coord = (world - world_min[:, None, :]) / voxel_size[:, None, :]

        x_norm = 2.0 * voxel_coord[..., 0] / max(nx - 1, 1) - 1.0
        y_norm = 2.0 * voxel_coord[..., 1] / max(ny - 1, 1) - 1.0
        z_norm = 2.0 * voxel_coord[..., 2] / max(nz - 1, 1) - 1.0

        sample_grid = torch.stack([x_norm, y_norm, z_norm], dim=-1)
        sample_grid = sample_grid.reshape(b, 1, h, w, 3)

        img = F.grid_sample(
            volume,
            sample_grid,
            mode="bilinear",
            padding_mode=padding_mode,
            align_corners=True,
        )
        rendered.append(img[:, :, 0])

    return torch.stack(rendered, dim=0).mean(dim=0)


def render_predicted_voxels_from_patches(
    voxel_values: Tensor,
    coords_world: Tensor,
    world_min: Tensor,
    voxel_size: Tensor,
    grid_shape: Sequence[int],
    c2w: Tensor,
    target_hw: tuple[int, int],
    fov_x: tuple[float, float],
    fov_z: tuple[float, float],
    channel: int = 0,
    slab_half_width_voxels: int = 1,
) -> Tensor:
    """Patch/head output -> dense voxel grid -> slab-trilinear direct render."""
    dense = scatter_voxel_values_to_dense_grid(
        values=voxel_values,
        coords_world=coords_world,
        world_min=world_min,
        voxel_size=voxel_size,
        grid_shape=grid_shape,
        channel=channel,
    )
    return render_dense_voxel_grid_slab_trilinear(
        voxel_grid=dense,
        c2w=c2w,
        world_min=world_min,
        voxel_size=voxel_size,
        target_hw=target_hw,
        fov_x=fov_x,
        fov_z=fov_z,
        slab_half_width_voxels=slab_half_width_voxels,
    )
