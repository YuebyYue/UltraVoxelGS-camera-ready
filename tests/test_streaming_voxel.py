import torch

from src.dataset.streaming_voxel import StreamingVoxelAccumulator


def make_state() -> StreamingVoxelAccumulator:
    return StreamingVoxelAccumulator(
        world_min=[-0.02, -0.02, 0.0],
        grid_shape=[8, 8, 8],
        voxel_size=0.005,
        fov_x=[-0.005, 0.005],
        fov_z=[0.005, 0.015],
        target_res=[2, 2],
        thickness=0.005,
        search_radius=0.005,
        decay_alpha=5.0,
        norm_value=None,
        block_voxels=8,
        device="cpu",
    )


def test_dirty_set_is_exactly_written_voxels_and_lifts_to_blocks():
    state = make_state()
    poses = torch.eye(4).repeat(2, 1, 1)
    update = state.add_window(
        [0], poses, lambda _view_id: torch.full((1, 2, 2), 0.5)
    )
    assert update.dirty_voxels > 0
    assert update.dirty_voxel_flat.numel() == update.dirty_voxels
    assert torch.equal(
        update.dirty_voxel_flat,
        torch.unique(update.dirty_voxel_flat, sorted=True),
    )
    assert update.dirty_block_keys.shape == (1, 3)
    assert torch.equal(update.dirty_block_keys[0], torch.tensor([0, 0, 0]))
    assert update.support_blocks == 1
    assert update.new_support_block_keys.shape == (1, 3)


def test_second_window_accumulates_and_leaves_untouched_voxels_unchanged():
    state = make_state()
    poses = torch.eye(4).repeat(2, 1, 1)
    first = state.add_window(
        [0], poses, lambda _view_id: torch.full((1, 2, 2), 0.25)
    )
    before_weights = state.weight_sum.clone()
    before_grid = state.voxel_grid.clone()
    second = state.add_window(
        [1], poses, lambda _view_id: torch.full((1, 2, 2), 0.75)
    )
    touched = second.dirty_voxel_flat
    untouched = torch.ones(state.total_voxels, dtype=torch.bool)
    untouched[touched] = False
    assert torch.all(state.weight_sum[touched] > before_weights[touched])
    assert torch.equal(
        state.voxel_grid.reshape(-1, 4)[untouched],
        before_grid.reshape(-1, 4)[untouched],
    )
    assert torch.equal(first.dirty_block_keys, second.dirty_block_keys)
    assert second.new_support_block_keys.numel() == 0
    assert second.support_blocks == first.support_blocks


def test_gather_blocks_matches_model_block_shape():
    state = make_state()
    poses = torch.eye(4).unsqueeze(0)
    update = state.add_window(
        [0], poses, lambda _view_id: torch.full((1, 2, 2), 0.5)
    )
    centers, coords, voxels = state.gather_blocks(update.dirty_block_keys)
    assert centers.shape == (1, 3)
    assert coords.shape == (1, 8, 8, 8, 3)
    assert voxels.shape == (1, 8, 8, 8, 4)
    assert torch.isfinite(voxels).all()


def test_bbox_from_poses_uses_unexpanded_fov():
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, 0, 3] = 0.01
    world_min, world_max, grid_shape = StreamingVoxelAccumulator.bbox_from_poses(
        poses,
        target_res=[2, 2],
        fov_x=[-0.005, 0.005],
        fov_z=[0.005, 0.015],
        voxel_size=0.005,
        device="cpu",
    )
    assert torch.allclose(
        world_min, torch.tensor([-0.005, 0.0, 0.005], dtype=world_min.dtype)
    )
    assert torch.allclose(
        world_max, torch.tensor([0.015, 0.0, 0.015], dtype=world_max.dtype)
    )
    assert torch.equal(grid_shape, torch.tensor([4, 1, 2]))


def test_geometric_support_can_include_unwritten_blocks():
    state = StreamingVoxelAccumulator(
        world_min=[-0.02, -0.02, 0.0],
        grid_shape=[32, 8, 32],
        voxel_size=0.005,
        fov_x=[0.0, 0.005],
        fov_z=[0.005, 0.01],
        target_res=[2, 2],
        thickness=0.005,
        search_radius=0.005,
        decay_alpha=5.0,
        norm_value=None,
        block_voxels=8,
        support_expansion=0.04,
        device="cpu",
    )
    poses = torch.eye(4).unsqueeze(0)
    update = state.add_window(
        [0], poses, lambda _view_id: torch.full((1, 2, 2), 0.5)
    )
    assert update.support_blocks > len(update.dirty_block_keys)
    assert len(update.new_support_block_keys) == update.support_blocks
    supported_dirty = state.filter_supported_blocks(update.dirty_block_keys)
    assert len(supported_dirty) <= len(update.dirty_block_keys)
    assert len(state.support_block_keys()) == update.support_blocks


def test_legacy_projection_and_uint8_quantization_are_opt_in():
    state = StreamingVoxelAccumulator(
        world_min=[-0.02, -0.02, 0.0],
        grid_shape=[8, 8, 8],
        voxel_size=0.005,
        fov_x=[-0.005, 0.005],
        fov_z=[0.005, 0.015],
        target_res=[2, 2],
        thickness=0.005,
        search_radius=0.005,
        decay_alpha=5.0,
        norm_value=None,
        projection_mode="legacy_f64_world_f32",
        quantize_uint8=True,
        block_voxels=8,
        device="cpu",
    )
    assert state.local_points.dtype == torch.float64
    poses = torch.eye(4, dtype=torch.float64).unsqueeze(0)
    update = state.add_window(
        [0], poses, lambda _view_id: torch.full((1, 2, 2), 0.5019)
    )
    gray = state.voxel_grid[..., 0].reshape(-1)[update.dirty_voxel_flat]
    assert torch.equal(gray * 255.0, (gray * 255.0).to(torch.uint8).float())
