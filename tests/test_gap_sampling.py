import random
from pathlib import Path
from types import SimpleNamespace

import torch

from src.dataset.dataset_ultrasound_gpu_v2 import DatasetSlicePatch_GPU_v2


def make_dataset(probability=1.0, used=(204, 206), holes=(205,)):
    dataset = DatasetSlicePatch_GPU_v2.__new__(DatasetSlicePatch_GPU_v2)
    dataset.cfg = SimpleNamespace(
        consistency_target_sampling="gap_aware_hole",
        consistency_n_views=len(used), consistency_n_views_mode="fixed",
        gap_target_probability=probability, gap_source_radius=3,
        gap_source_same_group=False,
    )
    poses = torch.eye(4).repeat(209, 1, 1)
    poses[:, 0, 3] = torch.arange(209)
    meta = dict(view_ids=list(used), N=len(used), images_all=list(range(209)),
                C2W_all=poses, bbox={"hole_view_indices": list(holes)},
                voxel_size=1., world_min=torch.zeros(3).numpy(),
                world_min_t=torch.zeros(3), voxel_size_t=torch.ones(1), K=torch.eye(3))
    dataset.data_roots = [Path("synthetic_training_case")]
    dataset._load_dataset_meta = lambda root: meta
    loaded_sources = []
    def assets(meta, view):
        loaded_sources.append(view)
        return dict(centers_t=torch.zeros(1, 3), coords_t=torch.zeros(1, 8, 8, 8, 3),
                    voxels=torch.full((1, 8, 8, 8, 4), float(view)),
                    block_keys_t=torch.zeros(1, 3, dtype=torch.long))
    dataset._get_view_block_assets = assets
    dataset._get_context_image = lambda meta, view: torch.full((1, 12, 12), float(view))
    dataset._get_target_image = lambda meta, view: torch.full((1, 12, 12), float(view))
    dataset._apply_voxel_mask = lambda vox, ratio: (vox, torch.zeros(vox.shape[0], dtype=torch.bool))
    dataset.mask_ratio = 0.
    dataset.stage = "train"
    dataset.target_res = (12, 12)
    dataset.near, dataset.far = torch.tensor([0.1]), torch.tensor([1.])
    return dataset, meta, loaded_sources


def test_gap_batch_separates_sources_target_and_gt_pose():
    dataset, meta, loaded = make_dataset()
    batch = dataset._sample_mvc_v2()
    assert loaded == [204, 206]
    assert batch["context"]["index"].tolist() == [204, 206]
    assert batch["target"]["index"].tolist() == [205]
    assert torch.equal(batch["target"]["extrinsics"], meta["C2W_all"][[205]])
    assert batch["target"]["intrinsics"].shape == (1, 3, 3)
    assert batch["target"]["near"].shape == batch["target"]["far"].shape == (1, 1)
    assert torch.all(batch["target"]["image"] == 205)
    assert set(batch["context"]["voxels"].unique().tolist()) == {204., 206.}


def test_gap_and_identity_survive_block_budget_trimming():
    for probability in [0., 1.]:
        dataset, _, _ = make_dataset(probability, (204, 206, 207))
        dataset._apply_mvc_v2_block_budget = lambda root, *lists: tuple(x[:2] for x in lists)
        batch = dataset._sample_mvc_v2()
        assert batch["context"]["index"].tolist() == [204, 206]
        assert batch["target"]["index"].tolist() == ([205] if probability else [204, 206])
        assert batch["target"]["intrinsics"].shape[0] == (1 if probability else 2)


def test_gap_mixture_and_global_fusion_exclusion():
    dataset, meta, _ = make_dataset(.8)
    state = random.getstate()
    try:
        random.seed(137)
        count = 0
        for _ in range(2000):
            sources, targets, hole = dataset._sample_gap_aware_hole_source_target(meta, 2)
            if hole:
                count += 1
                assert set(targets).isdisjoint(meta["view_ids"])
                assert set(targets).isdisjoint(sources)
            else:
                assert targets == sources
        assert 1500 < count < 1700
    finally:
        random.setstate(state)


def test_gap_boundaries_and_no_holes_fallback():
    dataset, meta, _ = make_dataset(1., (1, 2), (0, 208))
    for target in [0, 208]:
        meta["bbox"]["hole_view_indices"] = [target]
        sources, targets, hole = dataset._sample_gap_aware_hole_source_target(meta, 2)
        assert hole and targets == [target] and sources == [1, 2]
    meta["view_ids"] = list(range(209))
    sources, targets, hole = dataset._sample_gap_aware_hole_source_target(meta, 2)
    assert not hole and sources == targets


def test_gap_respects_frame_groups():
    dataset, meta, _ = make_dataset(1., (0, 1, 204, 206))
    dataset.cfg.gap_source_same_group = True
    meta["bbox"]["frame_groups"] = ["a"] * 200 + ["b"] * 9
    sources, targets, hole = dataset._sample_gap_aware_hole_source_target(meta, 2)
    assert hole and sources == [204, 206] and targets == [205]


def test_unknown_target_sampling_is_rejected():
    dataset, meta, _ = make_dataset()
    dataset.cfg.consistency_target_sampling = "misspelled_mode"
    try:
        dataset._sample_consistency_target_view_ids(meta, [204, 206], 2)
    except ValueError:
        return
    raise AssertionError("Unknown sampling must not silently become source reconstruction")


def test_merge_uses_source_count_when_only_one_target():
    from src.model.model_wrapper import ModelWrapper
    from src.model.types import Gaussians
    value = torch.arange(2., requires_grad=True)
    gaussians = Gaussians(
        value[:, None, None].expand(2, 512, 3),
        torch.eye(3).expand(2, 512, 3, 3),
        torch.zeros(2, 512, 3, 1), torch.ones(2, 512), torch.ones(2, 512),
    )
    batch = {"_mvc_v2_block_keys": torch.zeros(1, 2, 1, 3, dtype=torch.long),
             "_mvc_v2_block_counts": torch.ones(1, 2, dtype=torch.long)}
    result = ModelWrapper._merge_gaussians_mvc_v2(SimpleNamespace(global_step=1), gaussians, batch, 1, 1)
    assert result.means.shape == (1, 512, 3)
    assert torch.allclose(result.means, torch.full_like(result.means, .5))
    result.means.mean().backward()
    assert torch.allclose(value.grad, torch.tensor([.5, .5]))
