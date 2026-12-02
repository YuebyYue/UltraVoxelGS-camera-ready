from .rasterizer_buffers import decode_image_state

from math import isqrt
from pathlib import Path
from typing import Literal, Optional

import torch
import sys

_RASTERIZER_ROOT = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "diff-gaussian-rasterization-ultra"
)
sys.path.insert(0, str(_RASTERIZER_ROOT))

from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from einops import einsum, rearrange, repeat
from jaxtyping import Float
from torch import Tensor

from ...geometry.projection import get_fov, homogenize_points


RenderEquation = Literal[
    "current_attenuation",
    "hybrid_normalized_attenuation",
]

_RENDER_EQUATION_CODES = {
    "current_attenuation": 0,
    "hybrid_normalized_attenuation": 3,
}


def _render_equation_code(render_equation: str) -> int:
    try:
        return _RENDER_EQUATION_CODES[render_equation]
    except KeyError as exc:
        supported = ", ".join(sorted(_RENDER_EQUATION_CODES))
        raise ValueError(
            f"Unsupported render_equation {render_equation!r}; expected one of: {supported}"
        ) from exc


def _add_supported_hybrid_settings(
    settings_kwargs: dict,
    render_equation_code: int,
    ultragauss_alpha_bg: float,
    ultragauss_c_bg: float,
) -> None:
    hybrid_kwargs = {
        "render_equation": render_equation_code,
        "ultragauss_alpha_bg": float(ultragauss_alpha_bg),
        "ultragauss_c_bg": float(ultragauss_c_bg),
    }
    supported_fields = getattr(GaussianRasterizationSettings, "_fields", None)
    if supported_fields is None:
        settings_kwargs.update(hybrid_kwargs)
        return

    settings_kwargs.update(
        {
            name: value
            for name, value in hybrid_kwargs.items()
            if name in supported_fields
        }
    )


def get_projection_matrix(
    near: Float[Tensor, " batch"],
    far: Float[Tensor, " batch"],
    fov_x: Float[Tensor, " batch"],
    fov_y: Float[Tensor, " batch"],
) -> Float[Tensor, "batch 4 4"]:
    """Maps points in the viewing frustum to (-1, 1) on the X/Y axes and (0, 1) on the Z
    axis. Differs from the OpenGL version in that Z doesn't have range (-1, 1) after
    transformation and that Z is flipped.
    """
    tan_fov_x = (0.5 * fov_x).tan()
    tan_fov_y = (0.5 * fov_y).tan()

    top = tan_fov_y * near
    bottom = -top
    right = tan_fov_x * near
    left = -right

    (b,) = near.shape
    result = torch.zeros((b, 4, 4), dtype=torch.float32, device=near.device)
    result[:, 0, 0] = 2 * near / (right - left)
    result[:, 1, 1] = 2 * near / (top - bottom)
    result[:, 0, 2] = (right + left) / (right - left)
    result[:, 1, 2] = (top + bottom) / (top - bottom)
    result[:, 3, 2] = 1
    result[:, 2, 2] = far / (far - near)
    result[:, 2, 3] = -(far * near) / (far - near)
    return result


def render_cuda(
    extrinsics: Float[Tensor, "batch 4 4"],
    intrinsics: Float[Tensor, "batch 3 3"],
    near: Float[Tensor, " batch"],
    far: Float[Tensor, " batch"],
    image_shape: tuple[int, int],
    background_color: Float[Tensor, "batch 3"],
    gaussian_means: Float[Tensor, "batch gaussian 3"],
    gaussian_covariances: Float[Tensor, "batch gaussian 3 3"],
    gaussian_sh_coefficients: Float[Tensor, "batch gaussian 3 d_sh"],
    gaussian_beta: Float[Tensor, "batch gaussian"],
    gaussian_opacities: Float[Tensor, "batch gaussian"],
    return_radii: bool = False,
    scale_invariant: bool = True,
    use_sh: bool = True,
    kernel_voxel_size: float = 0.00075,
    kernel_fov: Optional[tuple[float, float, float]] = None,
    render_equation: RenderEquation = "current_attenuation",
    ultragauss_alpha_bg: float = 1.0e-6,
    ultragauss_c_bg: float = 0.0,
    cam_rot_delta: Optional[Float[Tensor, "batch 3"]] = None,
    cam_trans_delta: Optional[Float[Tensor, "batch 3"]] = None,
):
    assert use_sh or gaussian_sh_coefficients.shape[-1] == 1
    # enforce float32 for kernel expectations
    extrinsics = extrinsics.float()
    intrinsics = intrinsics.float()
    near = near.float()
    far = far.float()
    background_color = background_color.float()
    gaussian_means = gaussian_means.float()
    gaussian_covariances = gaussian_covariances.float()
    gaussian_sh_coefficients = gaussian_sh_coefficients.float()
    gaussian_beta = gaussian_beta.float()
    gaussian_opacities = gaussian_opacities.float()
    if cam_rot_delta is not None:
        cam_rot_delta = cam_rot_delta.float()
    if cam_trans_delta is not None:
        cam_trans_delta = cam_trans_delta.float()
    render_equation_code = _render_equation_code(render_equation)
    decode_denom = render_equation_code == _RENDER_EQUATION_CODES[
        "hybrid_normalized_attenuation"
    ]

    scale_invariant = False
    # Make sure everything is in a range where numerical issues don't appear.
    if scale_invariant:
        scale = 1 / near
        extrinsics = extrinsics.clone()
        extrinsics[..., :3, 3] = extrinsics[..., :3, 3] * scale[:, None]
        gaussian_covariances = gaussian_covariances * (scale[:, None, None, None] ** 2)
        gaussian_means = gaussian_means * scale[:, None, None]
        near = near * scale
        far = far * scale

    _, _, _, n = gaussian_sh_coefficients.shape
    degree = isqrt(n) - 1
    shs = rearrange(gaussian_sh_coefficients, "b g xyz n -> b g n xyz").contiguous()
    
    # Ensure mean_gradients will be float32 as well
    b, _, _ = extrinsics.shape
    h, w = image_shape

    fov_x, fov_y = get_fov(intrinsics).unbind(dim=-1)
    tan_fov_x = (0.5 * fov_x).tan()
    tan_fov_y = (0.5 * fov_y).tan()

    projection_matrix = get_projection_matrix(near, far, fov_x, fov_y)
    projection_matrix = rearrange(projection_matrix, "b i j -> b j i")
    view_matrix = rearrange(extrinsics.inverse(), "b i j -> b j i")
    full_projection = view_matrix @ projection_matrix

    all_images = []
    all_radii = []
    all_beta_maps = []
    all_accum_alphas = []
    all_denoms = []
    src_imgs = []
    masks = []
    for i in range(b):
        # Set up a tensor for the gradients of the screen-space means (must be float32).
        mean_gradients = torch.zeros_like(gaussian_means[i], requires_grad=True, dtype=torch.float32)
        try:
            mean_gradients.retain_grad()
        except Exception:
            pass

        settings_kwargs = {
            "image_height": h,
            "image_width": w,
            "tanfovx": tan_fov_x[i].item(),
            "tanfovy": tan_fov_y[i].item(),
            "bg": background_color[i],
            "scale_modifier": 1.0,
            "viewmatrix": view_matrix[i],
            "projmatrix": full_projection[i],
            "sh_degree": degree,
            "campos": extrinsics[i, :3, 3],
            "prefiltered": False,  # This matches the original usage.
            "debug": False,
            "antialiasing": False,
            "kernel_voxel_size": kernel_voxel_size,
        }
        if kernel_fov is not None:
            if len(kernel_fov) != 3 or any(float(v) <= 0 for v in kernel_fov):
                raise ValueError("kernel_fov must contain three positive physical extents")
            settings_kwargs.update(zip(
                ("kernel_fov_x", "kernel_fov_y", "kernel_fov_z"),
                map(float, kernel_fov),
            ))
        _add_supported_hybrid_settings(
            settings_kwargs,
            render_equation_code,
            ultragauss_alpha_bg,
            ultragauss_c_bg,
        )
        settings = GaussianRasterizationSettings(**settings_kwargs)
        rasterizer = GaussianRasterizer(settings)

        row, col = torch.triu_indices(3, 3)

        image, radii, depth_image, imgBuffer = rasterizer(
            means3D=gaussian_means[i],
            means2D=mean_gradients,
            shs=shs[i] if use_sh else None,
            beta=gaussian_beta[i, ..., None],
            colors_precomp=None if use_sh else shs[i, :, 0, :],
            opacities=gaussian_opacities[i, ..., None],
            cov3D_precomp=gaussian_covariances[i, :, row, col],
        )

        accum_alpha, aux1, mask, denom = decode_image_state(
            imgBuffer, (h, w), include_denom=decode_denom
        )
        if denom is not None:
            all_denoms.append(denom)

        all_accum_alphas.append(accum_alpha)
        all_images.append(image)
        all_radii.append(radii)
        src_imgs.append(aux1.detach())
        masks.append(mask)
        all_beta_maps.append(depth_image.squeeze(0))
    result = (
        torch.stack(all_images),
        torch.stack(all_accum_alphas).unsqueeze(0),
        torch.stack(src_imgs).unsqueeze(0),
        torch.stack(all_beta_maps),
        torch.stack(masks).unsqueeze(0),
    )
    if decode_denom:
        result = (*result, torch.stack(all_denoms).unsqueeze(0))
    if return_radii:
        result = (*result, torch.stack(all_radii))
    return result
    # return torch.stack(all_images), torch.stack(all_depths)


def render_cuda_orthographic(
    extrinsics: Float[Tensor, "batch 4 4"],
    width: Float[Tensor, " batch"],
    height: Float[Tensor, " batch"],
    near: Float[Tensor, " batch"],
    far: Float[Tensor, " batch"],
    image_shape: tuple[int, int],
    background_color: Float[Tensor, "batch 3"],
    gaussian_means: Float[Tensor, "batch gaussian 3"],
    gaussian_covariances: Float[Tensor, "batch gaussian 3 3"],
    gaussian_sh_coefficients: Float[Tensor, "batch gaussian 3 d_sh"],
    gaussian_opacities: Float[Tensor, "batch gaussian"],
    fov_degrees: float = 0.1,
    use_sh: bool = True,
    dump: Optional[dict] = None,
) -> Float[Tensor, "batch 3 height width"]:
    b, _, _ = extrinsics.shape
    h, w = image_shape
    assert use_sh or gaussian_sh_coefficients.shape[-1] == 1

    # enforce float32 for kernel expectations
    extrinsics = extrinsics.float()
    width = width.float()
    height = height.float()
    near = near.float()
    far = far.float()
    background_color = background_color.float()
    gaussian_means = gaussian_means.float()
    gaussian_covariances = gaussian_covariances.float()
    gaussian_sh_coefficients = gaussian_sh_coefficients.float()
    gaussian_opacities = gaussian_opacities.float()

    _, _, _, n = gaussian_sh_coefficients.shape
    degree = isqrt(n) - 1
    shs = rearrange(gaussian_sh_coefficients, "b g xyz n -> b g n xyz").contiguous()

    # Create fake "orthographic" projection by moving the camera back and picking a
    # small field of view.
    fov_x = torch.tensor(fov_degrees, device=extrinsics.device).deg2rad()
    tan_fov_x = (0.5 * fov_x).tan()
    distance_to_near = (0.5 * width) / tan_fov_x
    tan_fov_y = 0.5 * height / distance_to_near
    fov_y = (2 * tan_fov_y).atan()
    near = near + distance_to_near
    far = far + distance_to_near
    move_back = torch.eye(4, dtype=torch.float32, device=extrinsics.device)
    move_back[2, 3] = -distance_to_near
    extrinsics = extrinsics @ move_back

    # Escape hatch for visualization/figures.
    if dump is not None:
        dump["extrinsics"] = extrinsics
        dump["fov_x"] = fov_x
        dump["fov_y"] = fov_y
        dump["near"] = near
        dump["far"] = far

    projection_matrix = get_projection_matrix(
        near, far, repeat(fov_x, "-> b", b=b), fov_y
    )
    projection_matrix = rearrange(projection_matrix, "b i j -> b j i")
    view_matrix = rearrange(extrinsics.inverse(), "b i j -> b j i")
    full_projection = view_matrix @ projection_matrix

    all_images = []
    all_radii = []
    for i in range(b):
        # Set up a tensor for the gradients of the screen-space means.
        mean_gradients = torch.zeros_like(gaussian_means[i], requires_grad=True)
        try:
            mean_gradients.retain_grad()
        except Exception:
            pass

        settings = GaussianRasterizationSettings(
            image_height=h,
            image_width=w,
            tanfovx=tan_fov_x.item(),
            tanfovy=tan_fov_y.item(),
            bg=background_color[i],
            scale_modifier=1.0,
            viewmatrix=view_matrix[i],
            projmatrix=full_projection[i],
            sh_degree=degree,
            campos=extrinsics[i, :3, 3],
            prefiltered=False,  # This matches the original usage.
            debug=False,
            antialiasing=False
        )
        rasterizer = GaussianRasterizer(settings)

        row, col = torch.triu_indices(3, 3)

        image, radii, depth_image, imgBuffer = rasterizer(
            means3D=gaussian_means[i],
            means2D=mean_gradients,
            shs=shs[i] if use_sh else None,
            colors_precomp=None if use_sh else shs[i, :, 0, :],
            opacities=gaussian_opacities[i, ..., None],
            cov3D_precomp=gaussian_covariances[i, :, row, col],
        )
        all_images.append(image)
        all_radii.append(radii)
    return torch.stack(all_images)

DepthRenderingMode = Literal["depth", "disparity", "relative_disparity", "log"]
