import math

import torch

from src.model.raa_anchor import (
    compute_anchor_geometry,
    select_anchor,
)


FOV_X = (-0.05, 0.05)
FOV_Z = (0.0, 0.18)


def _pose(tx=0.0, ty=0.0, tz=0.0, rotation=None):
    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([tx, ty, tz])
    if rotation is not None:
        pose[:3, :3] = rotation
    return pose


def _view(view_id, pose, image=None):
    if image is None:
        image = torch.zeros(1, 8, 8)
    return {"view_id": view_id, "extrinsics": pose, "image": image}


def _rotation_z(degrees):
    angle = math.radians(degrees)
    return torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def test_identical_slice_has_full_overlap_and_zero_angles():
    geometry = compute_anchor_geometry(
        _pose(),
        _pose(),
        FOV_X,
        FOV_Z,
        slab_half_thickness_m=0.002,
        sample_side=16,
    )
    assert geometry.translation_m == 0.0
    assert geometry.rotation_deg == 0.0
    assert geometry.normal_angle_deg == 0.0
    assert geometry.slab_overlap == 1.0


def test_same_center_different_orientation_exposes_translation_ambiguity():
    angle = math.pi / 2
    rotation_x = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ]
    )
    geometry = compute_anchor_geometry(
        _pose(),
        _pose(rotation=rotation_x),
        FOV_X,
        FOV_Z,
        slab_half_thickness_m=0.002,
        sample_side=32,
    )
    assert geometry.translation_m == 0.0
    assert abs(geometry.rotation_deg - 90.0) < 1e-4
    assert abs(geometry.normal_angle_deg - 90.0) < 1e-4
    assert geometry.slab_overlap < 0.1


def test_anchor_modes_are_ranked_and_random_is_deterministic():
    views = [
        _view(10, _pose(tx=0.01, rotation=_rotation_z(30.0))),
        _view(20, _pose(tx=0.02, rotation=_rotation_z(10.0))),
        _view(30, _pose(tx=0.03, rotation=_rotation_z(20.0))),
    ]
    kwargs = dict(
        supervision_views=views,
        target_c2w=_pose(),
        dataset_key="case",
        target_view_id=7,
        seed=123,
        fov_x=FOV_X,
        fov_z=FOV_Z,
        slab_half_thickness_m=0.002,
        sample_side=8,
    )
    nearest = select_anchor(mode="nearest", **kwargs)
    second = select_anchor(mode="second", **kwargs)
    random_a = select_anchor(mode="random", **kwargs)
    random_b = select_anchor(mode="random", **kwargs)
    assert nearest.index == 0
    assert nearest.rank_by_translation == 0
    assert second.index == 1
    assert second.rank_by_translation == 1
    assert random_a.index == random_b.index
    assert select_anchor(mode="distance_top2", **kwargs).index == 1
    assert select_anchor(mode="distance_top5", **kwargs).index == 2
    assert select_anchor(mode="rotation_top2", **kwargs).index == 2
    assert select_anchor(mode="rotation_top5", **kwargs).index == 0


def test_crossed_spatial_appearance_modes_select_expected_quadrants():
    target = torch.tensor(
        [[
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ]]
    )
    similar = target.clone()
    dissimilar = 1.0 - target
    views = [
        _view(10, _pose(tx=0.01), similar),
        _view(20, _pose(tx=0.02), dissimilar),
        _view(30, _pose(tx=0.20), similar),
        _view(40, _pose(tx=0.30), dissimilar),
    ]
    kwargs = dict(
        supervision_views=views,
        target_c2w=_pose(),
        target_image=target,
        dataset_key="case",
        target_view_id=7,
        seed=123,
        fov_x=FOV_X,
        fov_z=FOV_Z,
        slab_half_thickness_m=0.002,
        sample_side=8,
        appearance_pool_size=2,
        far_min_rank_fraction=0.5,
    )
    assert select_anchor(mode="near_similar", **kwargs).index == 0
    assert select_anchor(mode="near_dissimilar", **kwargs).index == 1
    assert select_anchor(mode="far_similar", **kwargs).index == 2
    assert select_anchor(mode="far_dissimilar", **kwargs).index == 3
    near_matched_similar = select_anchor(mode="near_matched_similar", **kwargs)
    near_matched_dissimilar = select_anchor(
        mode="near_matched_dissimilar", **kwargs
    )
    assert near_matched_similar.index == 0
    assert near_matched_dissimilar.index == 1
    assert near_matched_similar.matched_pair_translation_gap_m is not None
    assert select_anchor(mode="far_matched_similar", **kwargs).index == 2
    assert select_anchor(mode="far_matched_dissimilar", **kwargs).index == 3
    assert select_anchor(mode="appearance_matched_near", **kwargs).index == 0
    assert select_anchor(mode="appearance_matched_far", **kwargs).index == 2


def test_controlled_anchor_interventions_change_one_pose_factor():
    views = [
        _view(10, _pose(tx=0.001, rotation=_rotation_z(0.1))),
        _view(20, _pose(tx=0.009, rotation=_rotation_z(0.3))),
        _view(30, _pose(tx=0.003, rotation=_rotation_z(2.0))),
        _view(40, _pose(tx=0.020, rotation=_rotation_z(8.0))),
    ]
    kwargs = dict(
        supervision_views=views,
        target_c2w=_pose(),
        dataset_key="case",
        target_view_id=7,
        seed=123,
        fov_x=FOV_X,
        fov_z=FOV_Z,
        slab_half_thickness_m=0.002,
        sample_side=8,
    )
    distance = select_anchor(mode="controlled_distance", **kwargs)
    rotation = select_anchor(mode="controlled_rotation", **kwargs)
    assert distance.index == 1
    assert distance.rank_by_translation > 0
    assert abs(distance.matched_pair_translation_gap_m - 0.008) < 1e-6
    assert distance.matched_pair_rotation_gap_deg < 0.5
    assert rotation.index == 2
    assert rotation.rank_by_translation > 0
    assert rotation.matched_pair_translation_gap_m < 0.0031
    assert rotation.matched_pair_rotation_gap_deg > 1.0


def test_controlled_anchor_intervention_falls_back_to_nearest():
    views = [
        _view(10, _pose(tx=0.001, rotation=_rotation_z(0.1))),
        _view(20, _pose(tx=0.020, rotation=_rotation_z(8.0))),
    ]
    kwargs = dict(
        supervision_views=views,
        target_c2w=_pose(),
        dataset_key="case",
        target_view_id=7,
        seed=123,
        fov_x=FOV_X,
        fov_z=FOV_Z,
        slab_half_thickness_m=0.002,
        sample_side=8,
    )
    for mode in ("controlled_distance", "controlled_rotation"):
        selected = select_anchor(mode=mode, **kwargs)
        assert selected.index == 0
        assert selected.rank_by_translation == 0
        assert selected.candidate_pool_size == 0


if __name__ == "__main__":
    test_identical_slice_has_full_overlap_and_zero_angles()
    test_same_center_different_orientation_exposes_translation_ambiguity()
    test_anchor_modes_are_ranked_and_random_is_deterministic()
    test_crossed_spatial_appearance_modes_select_expected_quadrants()
    test_controlled_anchor_interventions_change_one_pose_factor()
    test_controlled_anchor_intervention_falls_back_to_nearest()
    print("RAA anchor geometry tests passed")
