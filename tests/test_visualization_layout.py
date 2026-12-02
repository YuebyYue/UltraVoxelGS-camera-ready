import torch
from beartype import beartype
from jaxtyping import jaxtyped

from src.visualization.layout import hcat, vcat


def test_variadic_images_accept_different_spatial_sizes():
    label = torch.ones(3, 11, 30)
    image = torch.zeros(3, 160, 88)
    vertical = jaxtyped(typechecker=beartype)(vcat)(label, image, gap=4)
    horizontal = jaxtyped(typechecker=beartype)(hcat)(label, image, gap=4)
    assert vertical.shape == (3, 175, 88)
    assert horizontal.shape == (3, 160, 122)
    assert torch.equal(vertical[:, -160:, :], image)
