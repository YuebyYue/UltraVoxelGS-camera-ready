"""Pure geometry and selection helpers for RAA anchor analysis.

The ultrasound image lives in the camera-local x-z plane (y is the slice
normal).  These helpers intentionally stay CPU-only so selection and geometry
can be unit-tested without constructing the full Lightning model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import re
from typing import Any, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class AnchorGeometry:
    translation_m: float
    rotation_deg: float
    normal_angle_deg: float
    slab_overlap: float
    target_in_anchor: float
    anchor_in_target: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class AnchorSelection:
    index: int
    rank_by_translation: int
    rank_by_rotation: int
    geometry: AnchorGeometry
    appearance_ncc: float | None = None
    rank_by_appearance: int | None = None
    candidate_pool_size: int | None = None
    selection_uses_target_image: bool = False
    matched_pair_translation_gap_m: float | None = None
    matched_pair_rotation_gap_deg: float | None = None
    matched_pair_normal_gap_deg: float | None = None
    matched_pair_ncc_gap: float | None = None


def normalized_cross_correlation(left: Tensor, right: Tensor) -> float:
    """Return a scale/offset-invariant pixel-space appearance score."""
    left = left.detach().cpu().float()
    right = right.detach().cpu().float()
    while left.ndim > 3:
        left = left[0]
    while right.ndim > 3:
        right = right[0]
    if left.ndim == 2:
        left = left.unsqueeze(0)
    if right.ndim == 2:
        right = right.unsqueeze(0)
    if left.shape[-2:] != right.shape[-2:]:
        right = F.interpolate(
            right.unsqueeze(0),
            size=left.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0]
    if left.shape[0] != right.shape[0]:
        left = left.mean(dim=0, keepdim=True)
        right = right.mean(dim=0, keepdim=True)
    # Downsampling makes the diagnostic inexpensive and emphasizes slice-level
    # structure over individual speckle pixels.
    output_size = (min(64, left.shape[-2]), min(64, left.shape[-1]))
    left = F.adaptive_avg_pool2d(left.unsqueeze(0), output_size).reshape(-1)
    right = F.adaptive_avg_pool2d(right.unsqueeze(0), output_size).reshape(-1)
    left = left - left.mean()
    right = right - right.mean()
    denominator = torch.linalg.norm(left) * torch.linalg.norm(right)
    if float(denominator) <= 1e-12:
        return 0.0
    return float(torch.dot(left, right) / denominator)


def _matched_appearance_pair(
    pool: Tensor,
    distances: Tensor,
    appearance_scores: Tensor,
    target_c2w: Tensor,
    supervision_views: Sequence[dict[str, Any]],
) -> tuple[int, int, dict[str, float]]:
    """Find appearance-extreme anchors with closely matched target geometry."""
    pool_indices = [int(index) for index in pool]
    rotations = {
        index: rotation_geodesic_deg(
            target_c2w,
            supervision_views[index]["extrinsics"],
        )
        for index in pool_indices
    }
    normals = {
        index: slice_normal_angle_deg(
            target_c2w,
            supervision_views[index]["extrinsics"],
        )
        for index in pool_indices
    }
    pairs: list[tuple[float, float, float, float, int, int]] = []
    tolerance_schedule = (
        (0.002, 1.0, 1.0),
        (0.004, 2.0, 2.0),
        (0.008, 4.0, 4.0),
        (0.016, 8.0, 8.0),
        (float("inf"), float("inf"), float("inf")),
    )
    for translation_tolerance, rotation_tolerance, normal_tolerance in tolerance_schedule:
        pairs.clear()
        for left_position, left_index in enumerate(pool_indices):
            for right_index in pool_indices[left_position + 1 :]:
                translation_gap = abs(
                    float(distances[left_index]) - float(distances[right_index])
                )
                rotation_gap = abs(rotations[left_index] - rotations[right_index])
                normal_gap = abs(normals[left_index] - normals[right_index])
                if (
                    translation_gap <= translation_tolerance
                    and rotation_gap <= rotation_tolerance
                    and normal_gap <= normal_tolerance
                ):
                    ncc_gap = abs(
                        float(appearance_scores[left_index])
                        - float(appearance_scores[right_index])
                    )
                    pairs.append(
                        (
                            ncc_gap,
                            -translation_gap,
                            -rotation_gap,
                            -normal_gap,
                            left_index,
                            right_index,
                        )
                    )
        if pairs:
            break
    if not pairs:
        raise RuntimeError("Could not form a matched appearance anchor pair")
    _, _, _, _, left_index, right_index = max(pairs)
    if float(appearance_scores[left_index]) >= float(appearance_scores[right_index]):
        similar_index, dissimilar_index = left_index, right_index
    else:
        similar_index, dissimilar_index = right_index, left_index
    metadata = {
        "matched_pair_translation_gap_m": abs(
            float(distances[similar_index]) - float(distances[dissimilar_index])
        ),
        "matched_pair_rotation_gap_deg": abs(
            rotations[similar_index] - rotations[dissimilar_index]
        ),
        "matched_pair_normal_gap_deg": abs(
            normals[similar_index] - normals[dissimilar_index]
        ),
        "matched_pair_ncc_gap": abs(
            float(appearance_scores[similar_index])
            - float(appearance_scores[dissimilar_index])
        ),
    }
    return similar_index, dissimilar_index, metadata


def _appearance_matched_spatial_pair(
    near_pool: Tensor,
    far_pool: Tensor,
    distances: Tensor,
    appearance_scores: Tensor,
    target_c2w: Tensor,
    supervision_views: Sequence[dict[str, Any]],
) -> tuple[int, int, dict[str, float]]:
    """Find a near/far pair with nearly identical target-image NCC."""
    tolerance_schedule = (0.005, 0.01, 0.02, 0.05, 0.1, float("inf"))
    pairs: list[tuple[float, float, int, int]] = []
    for tolerance in tolerance_schedule:
        pairs.clear()
        for near_index_tensor in near_pool:
            near_index = int(near_index_tensor)
            for far_index_tensor in far_pool:
                far_index = int(far_index_tensor)
                ncc_gap = abs(
                    float(appearance_scores[near_index])
                    - float(appearance_scores[far_index])
                )
                if ncc_gap <= tolerance:
                    # Within the tightest feasible NCC tolerance, retain the
                    # most target-similar pair to avoid a trivial low-NCC match.
                    mean_ncc = 0.5 * (
                        float(appearance_scores[near_index])
                        + float(appearance_scores[far_index])
                    )
                    pairs.append((mean_ncc, -ncc_gap, near_index, far_index))
        if pairs:
            break
    if not pairs:
        raise RuntimeError("Could not form an appearance-matched spatial pair")
    _, _, near_index, far_index = max(pairs)
    near_rotation = rotation_geodesic_deg(
        target_c2w,
        supervision_views[near_index]["extrinsics"],
    )
    far_rotation = rotation_geodesic_deg(
        target_c2w,
        supervision_views[far_index]["extrinsics"],
    )
    near_normal = slice_normal_angle_deg(
        target_c2w,
        supervision_views[near_index]["extrinsics"],
    )
    far_normal = slice_normal_angle_deg(
        target_c2w,
        supervision_views[far_index]["extrinsics"],
    )
    metadata = {
        "matched_pair_translation_gap_m": abs(
            float(distances[near_index]) - float(distances[far_index])
        ),
        "matched_pair_rotation_gap_deg": abs(near_rotation - far_rotation),
        "matched_pair_normal_gap_deg": abs(near_normal - far_normal),
        "matched_pair_ncc_gap": abs(
            float(appearance_scores[near_index])
            - float(appearance_scores[far_index])
        ),
    }
    return near_index, far_index, metadata


def rotation_geodesic_deg(target_c2w: Tensor, anchor_c2w: Tensor) -> float:
    target_r = target_c2w[:3, :3].double()
    anchor_r = anchor_c2w[:3, :3].double()
    relative = target_r.transpose(0, 1) @ anchor_r
    cosine = ((torch.trace(relative) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def slice_normal_angle_deg(target_c2w: Tensor, anchor_c2w: Tensor) -> float:
    # Local y is normal to the ultrasound x-z image plane.  Opposite normal
    # directions describe the same unoriented plane, hence abs(dot).
    target_n = torch.nn.functional.normalize(target_c2w[:3, 1].double(), dim=0)
    anchor_n = torch.nn.functional.normalize(anchor_c2w[:3, 1].double(), dim=0)
    cosine = torch.dot(target_n, anchor_n).abs().clamp(0.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def _coverage_in_other_slab(
    source_c2w: Tensor,
    other_c2w: Tensor,
    fov_x: Sequence[float],
    fov_z: Sequence[float],
    slab_half_thickness_m: float,
    sample_side: int,
) -> float:
    dtype = torch.float64
    xs = torch.linspace(float(fov_x[0]), float(fov_x[1]), sample_side, dtype=dtype)
    zs = torch.linspace(float(fov_z[0]), float(fov_z[1]), sample_side, dtype=dtype)
    grid_x, grid_z = torch.meshgrid(xs, zs, indexing="xy")
    local = torch.stack(
        (grid_x.reshape(-1), torch.zeros(sample_side * sample_side, dtype=dtype), grid_z.reshape(-1)),
        dim=-1,
    )
    source_r = source_c2w[:3, :3].double()
    source_t = source_c2w[:3, 3].double()
    world = local @ source_r.transpose(0, 1) + source_t

    other_r = other_c2w[:3, :3].double()
    other_t = other_c2w[:3, 3].double()
    other_local = (world - other_t) @ other_r
    inside = (
        (other_local[:, 0] >= float(fov_x[0]))
        & (other_local[:, 0] <= float(fov_x[1]))
        & (other_local[:, 2] >= float(fov_z[0]))
        & (other_local[:, 2] <= float(fov_z[1]))
        & (other_local[:, 1].abs() <= float(slab_half_thickness_m))
    )
    return float(inside.double().mean())


def compute_anchor_geometry(
    target_c2w: Tensor,
    anchor_c2w: Tensor,
    fov_x: Sequence[float],
    fov_z: Sequence[float],
    slab_half_thickness_m: float,
    sample_side: int = 32,
) -> AnchorGeometry:
    target_c2w = target_c2w.detach().cpu().double()
    anchor_c2w = anchor_c2w.detach().cpu().double()
    translation_m = float(
        torch.linalg.norm(target_c2w[:3, 3] - anchor_c2w[:3, 3])
    )
    target_in_anchor = _coverage_in_other_slab(
        target_c2w,
        anchor_c2w,
        fov_x,
        fov_z,
        slab_half_thickness_m,
        sample_side,
    )
    anchor_in_target = _coverage_in_other_slab(
        anchor_c2w,
        target_c2w,
        fov_x,
        fov_z,
        slab_half_thickness_m,
        sample_side,
    )
    return AnchorGeometry(
        translation_m=translation_m,
        rotation_deg=rotation_geodesic_deg(target_c2w, anchor_c2w),
        normal_angle_deg=slice_normal_angle_deg(target_c2w, anchor_c2w),
        slab_overlap=0.5 * (target_in_anchor + anchor_in_target),
        target_in_anchor=target_in_anchor,
        anchor_in_target=anchor_in_target,
    )


def select_anchor(
    supervision_views: Sequence[dict[str, Any]],
    target_c2w: Tensor,
    mode: str,
    dataset_key: str,
    target_view_id: int,
    seed: int,
    fov_x: Sequence[float],
    fov_z: Sequence[float],
    slab_half_thickness_m: float,
    sample_side: int = 32,
    target_image: Tensor | None = None,
    appearance_pool_size: int = 16,
    far_min_rank_fraction: float = 0.5,
    controlled_distance_min_gap_m: float = 0.005,
    controlled_distance_max_rotation_gap_deg: float = 0.5,
    controlled_rotation_max_distance_gap_m: float = 0.003,
    controlled_rotation_min_gap_deg: float = 1.0,
    compute_appearance_diagnostics: bool = True,
) -> AnchorSelection:
    if not supervision_views:
        raise RuntimeError("RAA requires supervision views in the fused cache")

    target_center = target_c2w.detach().cpu().float()[:3, 3]
    source_centers = torch.stack(
        [view["extrinsics"].float()[:3, 3] for view in supervision_views],
        dim=0,
    )
    distances = torch.linalg.norm(source_centers - target_center, dim=-1)
    order = torch.argsort(distances, stable=True)
    normalized_mode = mode.lower().strip()
    candidate_rotations = torch.tensor(
        [
            rotation_geodesic_deg(
                target_c2w.detach().cpu(),
                view["extrinsics"],
            )
            for view in supervision_views
        ],
        dtype=torch.float64,
    )
    rotation_order = torch.argsort(candidate_rotations, stable=True)
    appearance_scores: Tensor | None = None
    selection_uses_target_image = False
    candidate_pool_size: int | None = None
    matched_pair_metadata: dict[str, float] = {}
    if normalized_mode in {"nearest", "nearest_translation"}:
        selected_idx = int(order[0])
    elif normalized_mode in {"second", "second_nearest", "second_translation"}:
        selected_idx = int(order[min(1, len(order) - 1)])
    elif match := re.fullmatch(r"(distance|translation)_top_?(\d+)", normalized_mode):
        # Top-k is one-indexed in the paper: top-1 is the nearest candidate.
        top_k = max(1, int(match.group(2)))
        selected_idx = int(order[min(top_k - 1, len(order) - 1)])
    elif match := re.fullmatch(r"rotation_top_?(\d+)", normalized_mode):
        top_k = max(1, int(match.group(1)))
        selected_idx = int(rotation_order[min(top_k - 1, len(rotation_order) - 1)])
    elif normalized_mode == "random":
        digest = hashlib.sha256(
            f"{dataset_key}:{target_view_id}:{seed}".encode("utf-8")
        ).digest()
        selected_idx = int.from_bytes(digest[:8], "little") % len(supervision_views)
    elif normalized_mode in {
        "controlled_distance",
        "controlled_rotation",
    }:
        # These two modes form a within-target intervention against the
        # nearest anchor.  They only select real observed slices and never use
        # the target image.  If the trajectory does not contain a feasible
        # counterfactual, selection falls back to nearest; downstream analysis
        # must restrict itself to rank_by_translation > 0.
        nearest_idx = int(order[0])
        nearest_distance = float(distances[nearest_idx])
        nearest_rotation = float(candidate_rotations[nearest_idx])
        if normalized_mode == "controlled_distance":
            feasible = (
                (distances.double() - nearest_distance)
                >= float(controlled_distance_min_gap_m)
            ) & (
                (candidate_rotations - nearest_rotation).abs()
                <= float(controlled_distance_max_rotation_gap_deg)
            )
            candidate_indices = torch.nonzero(feasible).flatten()
            selected_idx = (
                int(candidate_indices[torch.argmax(distances[candidate_indices])])
                if candidate_indices.numel()
                else nearest_idx
            )
        else:
            feasible = (
                (distances.double() - nearest_distance).abs()
                <= float(controlled_rotation_max_distance_gap_m)
            ) & (
                (candidate_rotations - nearest_rotation)
                >= float(controlled_rotation_min_gap_deg)
            )
            candidate_indices = torch.nonzero(feasible).flatten()
            selected_idx = (
                int(
                    candidate_indices[
                        torch.argmax(candidate_rotations[candidate_indices])
                    ]
                )
                if candidate_indices.numel()
                else nearest_idx
            )
        candidate_pool_size = int(candidate_indices.numel())
        selected_rotation = float(candidate_rotations[selected_idx])
        matched_pair_metadata = {
            "matched_pair_translation_gap_m": abs(
                float(distances[selected_idx]) - nearest_distance
            ),
            "matched_pair_rotation_gap_deg": abs(
                selected_rotation - nearest_rotation
            ),
        }
    elif normalized_mode in {
        "near_similar",
        "near_dissimilar",
        "far_similar",
        "far_dissimilar",
        "near_matched_similar",
        "near_matched_dissimilar",
        "far_matched_similar",
        "far_matched_dissimilar",
        "appearance_matched_near",
        "appearance_matched_far",
    }:
        if target_image is None:
            raise ValueError(f"Anchor mode '{mode}' requires target_image")
        appearance_scores = torch.tensor(
            [
                normalized_cross_correlation(target_image, view["image"])
                for view in supervision_views
            ],
            dtype=torch.float64,
        )
        if normalized_mode.startswith("near_"):
            pool = order[: min(max(2, int(appearance_pool_size)), len(order))]
        elif normalized_mode.startswith("appearance_matched_"):
            near_pool = order[
                : min(max(2, int(appearance_pool_size)), len(order))
            ]
            far_start = min(
                len(order) - 1,
                max(1, math.floor(len(order) * float(far_min_rank_fraction))),
            )
            far_pool = order[far_start:]
            pool = torch.cat((near_pool, far_pool))
        else:
            far_start = min(
                len(order) - 1,
                max(1, math.floor(len(order) * float(far_min_rank_fraction))),
            )
            pool = order[far_start:]
        candidate_pool_size = int(pool.numel())
        if normalized_mode.startswith("appearance_matched_"):
            near_idx, far_idx, matched_pair_metadata = (
                _appearance_matched_spatial_pair(
                    near_pool,
                    far_pool,
                    distances,
                    appearance_scores,
                    target_c2w.detach().cpu(),
                    supervision_views,
                )
            )
            selected_idx = (
                near_idx if normalized_mode.endswith("_near") else far_idx
            )
        elif "_matched_" in normalized_mode:
            similar_idx, dissimilar_idx, matched_pair_metadata = (
                _matched_appearance_pair(
                    pool,
                    distances,
                    appearance_scores,
                    target_c2w.detach().cpu(),
                    supervision_views,
                )
            )
            selected_idx = (
                similar_idx
                if normalized_mode.endswith("_similar")
                else dissimilar_idx
            )
        else:
            pool_scores = appearance_scores[pool]
            if normalized_mode.endswith("_similar"):
                selected_idx = int(pool[int(torch.argmax(pool_scores))])
            else:
                selected_idx = int(pool[int(torch.argmin(pool_scores))])
        selection_uses_target_image = True
    else:
        raise ValueError(
            f"Unknown RAA anchor mode '{mode}'; expected nearest, second, random, "
            "controlled_distance, controlled_rotation, or a near/far × "
            "[matched_]similar/dissimilar diagnostic mode"
        )

    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(len(order), dtype=order.dtype)
    rotation_ranks = torch.empty_like(rotation_order)
    rotation_ranks[rotation_order] = torch.arange(
        len(rotation_order),
        dtype=rotation_order.dtype,
    )
    if (
        target_image is not None
        and appearance_scores is None
        and compute_appearance_diagnostics
    ):
        appearance_scores = torch.tensor(
            [
                normalized_cross_correlation(target_image, view["image"])
                for view in supervision_views
            ],
            dtype=torch.float64,
        )
    appearance_ncc: float | None = None
    rank_by_appearance: int | None = None
    if appearance_scores is not None:
        appearance_order = torch.argsort(
            appearance_scores,
            descending=True,
            stable=True,
        )
        appearance_ranks = torch.empty_like(appearance_order)
        appearance_ranks[appearance_order] = torch.arange(
            len(appearance_order), dtype=appearance_order.dtype
        )
        appearance_ncc = float(appearance_scores[selected_idx])
        rank_by_appearance = int(appearance_ranks[selected_idx])
    elif target_image is not None:
        appearance_ncc = normalized_cross_correlation(
            target_image,
            supervision_views[selected_idx]["image"],
        )
    geometry = compute_anchor_geometry(
        target_c2w,
        supervision_views[selected_idx]["extrinsics"],
        fov_x,
        fov_z,
        slab_half_thickness_m,
        sample_side=sample_side,
    )
    return AnchorSelection(
        index=selected_idx,
        rank_by_translation=int(ranks[selected_idx]),
        rank_by_rotation=int(rotation_ranks[selected_idx]),
        geometry=geometry,
        appearance_ncc=appearance_ncc,
        rank_by_appearance=rank_by_appearance,
        candidate_pool_size=candidate_pool_size,
        selection_uses_target_image=selection_uses_target_image,
        matched_pair_translation_gap_m=matched_pair_metadata.get(
            "matched_pair_translation_gap_m"
        ),
        matched_pair_rotation_gap_deg=matched_pair_metadata.get(
            "matched_pair_rotation_gap_deg"
        ),
        matched_pair_normal_gap_deg=matched_pair_metadata.get(
            "matched_pair_normal_gap_deg"
        ),
        matched_pair_ncc_gap=matched_pair_metadata.get("matched_pair_ncc_gap"),
    )
