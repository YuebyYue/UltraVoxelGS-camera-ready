"""Resident Gaussian storage and packed block gathering."""
import torch
from .types import Gaussians

FIELDS = ('all_means', 'all_covs', 'all_harm', 'all_beta', 'all_opac')


def gaussian_scene(cache, device, resident=False):
    sources = tuple(cache[key] for key in FIELDS)
    previous = cache.get('_resident_sources', ())
    current = cache.get('_resident_scene')
    if resident and current is not None and current.means.device == torch.device(device) and len(previous) == len(sources) and all(a is b for a,b in zip(previous,sources)):
        return current
    result = Gaussians(*(value.to(device) for value in sources))
    if resident:
        cache['_resident_sources'] = sources
        cache['_resident_scene'] = result
        cache.pop('_packed_scene', None)
    return result


def gather_blocks(scene, indices, block_count, group_size=512, cache=None):
    if block_count * group_size != scene.means.shape[1]:
        raise ValueError('Block gathering requires contiguous groups of Gaussians')
    packed = None if cache is None else cache.get('_packed_scene')
    if packed is None:
        packed = torch.cat((scene.means, scene.covariances.flatten(2), scene.harmonics.flatten(2),
                            scene.beta.unsqueeze(-1), scene.opacities.unsqueeze(-1)), dim=-1)
        if cache is not None:
            cache['_packed_scene'] = packed
    width = packed.shape[-1]
    selected = packed.reshape(1, block_count, group_size, width).index_select(1, indices).reshape(1,-1,width)
    harmonic_shape = scene.harmonics.shape[2:]
    harmonic_width = scene.harmonics[0,0].numel()
    beta_start = 12 + harmonic_width
    return Gaussians(selected[...,:3].contiguous(), selected[...,3:12].reshape(1,-1,3,3).contiguous(),
                     selected[...,12:beta_start].reshape(1,-1,*harmonic_shape).contiguous(),
                     selected[...,beta_start].contiguous(), selected[...,beta_start+1].contiguous())
