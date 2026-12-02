import torch
from src.model.render_acceleration import FIELDS, gaussian_scene, gather_blocks


def make_cache():
    generator = torch.Generator().manual_seed(12)
    shapes = [(1, 24, 3), (1, 24, 3, 3), (1, 24, 1, 25), (1, 24), (1, 24)]
    return {key: torch.randn(shape, generator=generator) for key, shape in zip(FIELDS, shapes)}


def test_packed_gather_preserves_every_gaussian_field_and_block_order():
    cache = make_cache()
    scene = gaussian_scene(cache, 'cpu', resident=True)
    result = gather_blocks(scene, torch.tensor([2, 0]), 3, group_size=8, cache=cache)
    expected_indices = torch.tensor(list(range(16, 24)) + list(range(8)))
    for field, original in zip(['means','covariances','harmonics','beta','opacities'], cache.values()):
        assert torch.equal(getattr(result, field), original[:, expected_indices])


def test_resident_cache_and_packed_blocks_refresh_after_streaming_replacement():
    cache = make_cache()
    first = gaussian_scene(cache, 'cpu', resident=True)
    assert gaussian_scene(cache, 'cpu', resident=True) is first
    gather_blocks(first, torch.tensor([0]), 3, group_size=8, cache=cache)
    cache['all_harm'] = cache['all_harm'] + 2
    second = gaussian_scene(cache, 'cpu', resident=True)
    assert second is not first
    assert '_packed_scene' not in cache
    result = gather_blocks(second, torch.tensor([0]), 3, group_size=8, cache=cache)
    assert torch.equal(result.harmonics, cache['all_harm'][:, :8])
