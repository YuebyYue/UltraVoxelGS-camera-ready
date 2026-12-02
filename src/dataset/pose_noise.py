"""Deterministic SE(3) perturbations for simulation tracking experiments.

The simulation images stay fixed at their ground-truth acquisition poses.  A
perturbed source pose therefore represents tracker metadata error: the same
measured slab is inserted into the world representation at the wrong pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch
from torch import Tensor


@dataclass(frozen=True)
class PoseNoiseBundle:
    noisy_c2w: Tensor
    world_deltas: np.ndarray
    translation_norm_mm: np.ndarray
    rotation_angle_deg: np.ndarray
    metadata: dict[str, Any]


def _dataset_seed(base_seed: int, dataset_key: str) -> int:
    digest = hashlib.sha256(
        f"{int(base_seed)}:{dataset_key}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def build_iid_source_pose_noise(
    c2w_all: Tensor,
    source_view_ids: Sequence[int],
    translation_std_mm: float,
    rotation_std_deg: float,
    seed: int,
    dataset_key: str,
) -> PoseNoiseBundle:
    """Right-multiply each source C2W by independent local-frame SE(3) noise.

    ``translation_std_mm`` and ``rotation_std_deg`` are per-axis Gaussian
    standard deviations.  Non-source views remain exact ground truth.
    """

    c2w_np = c2w_all.detach().cpu().double().numpy()
    noisy = c2w_np.copy()
    world_deltas = np.broadcast_to(
        np.eye(4, dtype=np.float64), c2w_np.shape
    ).copy()
    translation_norm_mm = np.zeros(len(c2w_np), dtype=np.float64)
    rotation_angle_deg = np.zeros(len(c2w_np), dtype=np.float64)

    rng = np.random.default_rng(_dataset_seed(seed, dataset_key))
    trans_std_m = float(translation_std_mm) / 1000.0
    rot_std_rad = math.radians(float(rotation_std_deg))

    valid_source_ids = sorted(
        {int(view_id) for view_id in source_view_ids if 0 <= int(view_id) < len(c2w_np)}
    )
    for view_id in valid_source_ids:
        local_translation = rng.normal(0.0, trans_std_m, size=3)
        local_rotvec = rng.normal(0.0, rot_std_rad, size=3)
        local_delta = np.eye(4, dtype=np.float64)
        local_delta[:3, :3] = Rotation.from_rotvec(local_rotvec).as_matrix()
        local_delta[:3, 3] = local_translation

        noisy[view_id] = c2w_np[view_id] @ local_delta
        world_deltas[view_id] = noisy[view_id] @ np.linalg.inv(c2w_np[view_id])
        translation_norm_mm[view_id] = np.linalg.norm(local_translation) * 1000.0
        rotation_angle_deg[view_id] = math.degrees(np.linalg.norm(local_rotvec))

    source_translation = translation_norm_mm[valid_source_ids]
    source_rotation = rotation_angle_deg[valid_source_ids]
    metadata = {
        "enabled": bool(float(translation_std_mm) > 0.0 or float(rotation_std_deg) > 0.0),
        "model": "iid_local_se3_gaussian",
        "translation_std_mm_per_axis": float(translation_std_mm),
        "rotation_std_deg_per_axis": float(rotation_std_deg),
        "seed": int(seed),
        "dataset_seed": int(_dataset_seed(seed, dataset_key)),
        "source_views": len(valid_source_ids),
        "realized_translation_mean_mm": (
            float(source_translation.mean()) if len(source_translation) else 0.0
        ),
        "realized_translation_rms_mm": (
            float(np.sqrt(np.mean(source_translation**2)))
            if len(source_translation)
            else 0.0
        ),
        "realized_rotation_mean_deg": (
            float(source_rotation.mean()) if len(source_rotation) else 0.0
        ),
        "realized_rotation_rms_deg": (
            float(np.sqrt(np.mean(source_rotation**2)))
            if len(source_rotation)
            else 0.0
        ),
    }
    return PoseNoiseBundle(
        noisy_c2w=torch.from_numpy(noisy).to(dtype=c2w_all.dtype),
        world_deltas=world_deltas,
        translation_norm_mm=translation_norm_mm,
        rotation_angle_deg=rotation_angle_deg,
        metadata=metadata,
    )


def transform_points_by_pose_id(
    points: np.ndarray,
    pose_ids: np.ndarray,
    world_deltas: np.ndarray,
) -> np.ndarray:
    """Apply the per-pose world transform to a dense point array."""

    points = np.asarray(points, dtype=np.float64)
    pose_ids = np.asarray(pose_ids, dtype=np.int64)
    safe_ids = np.clip(pose_ids, 0, len(world_deltas) - 1)
    rotations = world_deltas[safe_ids, :3, :3]
    translations = world_deltas[safe_ids, :3, 3]
    transformed = np.einsum("nij,nj->ni", rotations, points) + translations
    invalid = (pose_ids < 0) | (pose_ids >= len(world_deltas))
    if np.any(invalid):
        transformed[invalid] = points[invalid]
    return transformed.astype(np.float32)


def transform_directions_by_pose_id(
    directions: np.ndarray,
    pose_ids: np.ndarray,
    world_deltas: np.ndarray,
) -> np.ndarray:
    """Rotate direction features consistently with their perturbed slabs."""

    directions = np.asarray(directions, dtype=np.float64)
    pose_ids = np.asarray(pose_ids, dtype=np.int64)
    safe_ids = np.clip(pose_ids, 0, len(world_deltas) - 1)
    rotations = world_deltas[safe_ids, :3, :3]
    transformed = np.einsum("nij,nj->ni", rotations, directions)
    invalid = (pose_ids < 0) | (pose_ids >= len(world_deltas))
    if np.any(invalid):
        transformed[invalid] = directions[invalid]
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    transformed = np.divide(
        transformed,
        np.maximum(norms, 1e-12),
        out=np.zeros_like(transformed),
        where=norms > 1e-12,
    )
    return transformed.astype(np.float32)


def transform_points(points: np.ndarray, world_delta: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    transformed = (
        points @ np.asarray(world_delta[:3, :3], dtype=np.float64).T
        + np.asarray(world_delta[:3, 3], dtype=np.float64)
    )
    return transformed.astype(np.float32)


def interpolate_bracketed_pose(
    target_view_id: int,
    supervision_views: Sequence[dict[str, Any]],
    pose_key: str,
) -> tuple[Tensor, dict[str, Any]]:
    """Interpolate a target pose between adjacent observed raw view IDs.

    Translation is linear and rotation uses SLERP.  The raw view index supplies
    the interpolation fraction, matching the simulation's ordered trajectory.
    """

    def _resolve_pose(view: dict[str, Any]) -> Tensor | None:
        if pose_key in view:
            return view[pose_key]
        # Caches produced before the tracking experiment only stored
        # ``extrinsics``.  That pose is the ground-truth acquisition pose, so
        # it is a valid backward-compatible source for interpolated_gt.
        if pose_key == "extrinsics_gt":
            return view.get("extrinsics")
        return None

    available = sorted(
        (
            int(view["view_id"]),
            pose.detach().cpu().double(),
        )
        for view in supervision_views
        if (pose := _resolve_pose(view)) is not None
    )
    if not available:
        raise RuntimeError(f"No supervision pose available for key={pose_key}")

    lower = [item for item in available if item[0] < int(target_view_id)]
    upper = [item for item in available if item[0] > int(target_view_id)]
    if not lower or not upper:
        nearest_id, nearest_pose = min(
            available, key=lambda item: abs(item[0] - int(target_view_id))
        )
        return nearest_pose.float(), {
            "interpolation_kind": "nearest_boundary",
            "left_view_id": nearest_id,
            "right_view_id": nearest_id,
            "alpha": 0.0,
            "pose_key": pose_key,
        }

    left_id, left_pose = lower[-1]
    right_id, right_pose = upper[0]
    alpha = (int(target_view_id) - left_id) / (right_id - left_id)

    translation = (
        (1.0 - alpha) * left_pose[:3, 3].numpy()
        + alpha * right_pose[:3, 3].numpy()
    )
    rotations = Rotation.from_matrix(
        np.stack((left_pose[:3, :3].numpy(), right_pose[:3, :3].numpy()))
    )
    rotation = Slerp([0.0, 1.0], rotations)([alpha]).as_matrix()[0]
    output = torch.eye(4, dtype=torch.float32)
    output[:3, :3] = torch.from_numpy(rotation).float()
    output[:3, 3] = torch.from_numpy(translation).float()
    return output, {
        "interpolation_kind": "translation_lerp_rotation_slerp",
        "left_view_id": left_id,
        "right_view_id": right_id,
        "alpha": float(alpha),
        "pose_key": pose_key,
    }


def relative_pose_error(reference_c2w: Tensor, estimated_c2w: Tensor) -> dict[str, float]:
    reference = reference_c2w.detach().cpu().double()
    estimated = estimated_c2w.detach().cpu().double()
    translation_m = float(
        torch.linalg.norm(reference[:3, 3] - estimated[:3, 3])
    )
    relative_rotation = reference[:3, :3].transpose(0, 1) @ estimated[:3, :3]
    cosine = ((torch.trace(relative_rotation) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return {
        "translation_m": translation_m,
        "rotation_deg": math.degrees(math.acos(float(cosine))),
    }
