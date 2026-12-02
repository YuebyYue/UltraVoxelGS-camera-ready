import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor


# https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py
def quaternion_to_matrix(
    quaternions: Float[Tensor, "*batch 4"],
    eps: float = 1e-8,
) -> Float[Tensor, "*batch 3 3"]:
    # Order changed to match scipy format!
    i, j, k, r = torch.unbind(quaternions, dim=-1)
    two_s = 2 / ((quaternions * quaternions).sum(dim=-1) + eps)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return rearrange(o, "... (i j) -> ... i j", i=3, j=3)


def build_covariance(
    scale: Float[Tensor, "*#batch 3"],
    rotation_xyzw: Float[Tensor, "*#batch 4"],
) -> Float[Tensor, "*batch 3 3"]:
    scale = scale.diag_embed()
    rotation = quaternion_to_matrix(rotation_xyzw)
    return (
        rotation
        @ scale
        @ rearrange(scale, "... i j -> ... j i")
        @ rearrange(rotation, "... i j -> ... j i")
    )


def precision_l_to_covariance(
    raw: Float[Tensor, "*batch 6"],
    diag_eps: float = 1e-4,
) -> Float[Tensor, "*batch 3 3"]:
    l00_raw, l10, l20, l11_raw, l21, l22_raw = raw.unbind(dim=-1)

    l00 = l00_raw.square() + diag_eps
    l11 = l11_raw.square() + diag_eps
    l22 = l22_raw.square() + diag_eps

    inv_l00 = l00.reciprocal()
    inv_l11 = l11.reciprocal()
    inv_l22 = l22.reciprocal()
    inv_l10 = -l10 * inv_l00 * inv_l11
    inv_l20 = (l21 * l10 - l20 * l11) * inv_l00 * inv_l11 * inv_l22
    inv_l21 = -l21 * inv_l11 * inv_l22

    cov00 = inv_l00.square() + inv_l10.square() + inv_l20.square()
    cov01 = inv_l10 * inv_l11 + inv_l20 * inv_l21
    cov02 = inv_l20 * inv_l22
    cov11 = inv_l11.square() + inv_l21.square()
    cov12 = inv_l21 * inv_l22
    cov22 = inv_l22.square()

    covariance = raw.new_empty((*raw.shape[:-1], 3, 3))
    covariance[..., 0, 0] = cov00
    covariance[..., 0, 1] = cov01
    covariance[..., 0, 2] = cov02
    covariance[..., 1, 0] = cov01
    covariance[..., 1, 1] = cov11
    covariance[..., 1, 2] = cov12
    covariance[..., 2, 0] = cov02
    covariance[..., 2, 1] = cov12
    covariance[..., 2, 2] = cov22
    return covariance
