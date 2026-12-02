from __future__ import annotations

import math

import numpy as np
import torch

from src.dataset.pose_noise import (
    build_iid_source_pose_noise,
    interpolate_bracketed_pose,
    relative_pose_error,
    transform_directions_by_pose_id,
    transform_points_by_pose_id,
)


def test_pose_noise_is_deterministic_and_source_only() -> None:
    poses = torch.eye(4).repeat(4, 1, 1)
    poses[:, 0, 3] = torch.arange(4, dtype=torch.float32)
    first = build_iid_source_pose_noise(
        poses,
        source_view_ids=[0, 2],
        translation_std_mm=1.0,
        rotation_std_deg=0.5,
        seed=7,
        dataset_key="case",
    )
    second = build_iid_source_pose_noise(
        poses,
        source_view_ids=[0, 2],
        translation_std_mm=1.0,
        rotation_std_deg=0.5,
        seed=7,
        dataset_key="case",
    )
    assert torch.equal(first.noisy_c2w, second.noisy_c2w)
    assert torch.equal(first.noisy_c2w[1], poses[1])
    assert torch.equal(first.noisy_c2w[3], poses[3])
    assert not torch.equal(first.noisy_c2w[0], poses[0])


def test_point_and_direction_transform_follow_pose_id() -> None:
    world_deltas = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    world_deltas[1, :3, :3] = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    world_deltas[1, :3, 3] = [1.0, 0.0, 0.0]
    points = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    directions = points.copy()
    pose_ids = np.array([0, 1])
    moved_points = transform_points_by_pose_id(points, pose_ids, world_deltas)
    moved_directions = transform_directions_by_pose_id(
        directions, pose_ids, world_deltas
    )
    np.testing.assert_allclose(moved_points[0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(moved_points[1], [1.0, 1.0, 0.0])
    np.testing.assert_allclose(moved_directions[1], [0.0, 1.0, 0.0])


def test_bracketed_pose_uses_lerp_and_slerp() -> None:
    left = torch.eye(4)
    right = torch.eye(4)
    right[0, 3] = 2.0
    right[:3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    views = [
        {"view_id": 0, "extrinsics_gt": left},
        {"view_id": 2, "extrinsics_gt": right},
    ]
    middle, metadata = interpolate_bracketed_pose(
        1, views, "extrinsics_gt"
    )
    assert metadata["alpha"] == 0.5
    assert math.isclose(float(middle[0, 3]), 1.0)
    expected = math.sqrt(0.5)
    assert math.isclose(float(middle[0, 0]), expected, rel_tol=1e-6)
    assert math.isclose(float(middle[1, 0]), expected, rel_tol=1e-6)
    error = relative_pose_error(left, middle)
    assert math.isclose(error["translation_m"], 1.0)
    assert math.isclose(error["rotation_deg"], 45.0, abs_tol=1e-5)


def test_interpolated_gt_supports_legacy_cache_extrinsics() -> None:
    left = torch.eye(4)
    right = torch.eye(4)
    right[0, 3] = 0.02
    pose, metadata = interpolate_bracketed_pose(
        1,
        [
            {"view_id": 0, "extrinsics": left},
            {"view_id": 2, "extrinsics": right},
        ],
        "extrinsics_gt",
    )
    assert torch.allclose(pose[:3, 3], torch.tensor([0.01, 0.0, 0.0]))
    assert metadata["pose_key"] == "extrinsics_gt"


if __name__ == "__main__":
    test_pose_noise_is_deterministic_and_source_only()
    test_point_and_direction_transform_follow_pose_id()
    test_bracketed_pose_uses_lerp_and_slerp()
    test_interpolated_gt_supports_legacy_cache_extrinsics()
    print("Source pose noise tests passed")
