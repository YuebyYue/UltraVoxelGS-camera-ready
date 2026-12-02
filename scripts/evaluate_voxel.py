#!/usr/bin/env python3
"""Evaluate voxel pretrain checkpoint on R1 full-novel 3mod5 views.

This is a direct-voxel evaluator for the render-only pretrain path:
source step-5 views are encoded into predicted voxel values, predictions are
averaged into one dense grid, then raw views with view_id % 5 == 3 are rendered.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

os.environ.setdefault("JAXTYPING_NO_TYPECHECK", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from dacite import from_dict
from omegaconf import OmegaConf
from PIL import Image

from src.dataset.dataset_ultrasound_gpu_v2 import (
    DatasetSlicePatch_GPU_v2,
    DatasetUltrasoundCfg,
)
from src.dataset.view_sampler.view_sampler_arbitrary import ViewSamplerArbitraryCfg
from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from src.model.encoder.encoder_noposplat_single import (
    EncoderNoPoSplatSingle,
    EncoderNoPoSplatSingleCfg,
)
from src.model.voxel_direct_renderer import render_dense_voxel_grid_slab_trilinear


DEFAULT_OUTPUT_ROOT = str(REPO_ROOT / 'outputs')


@dataclass
class CaseResult:
    case: str
    raw_views: int
    source_views: int
    novel_views: int
    evaluated_views: int
    psnr: float
    ssim: float
    lpips: float | None
    encode_total_ms: float
    encode_avg_ms: float
    scatter_total_ms: float
    render_total_ms: float
    render_avg_ms: float
    total_ms: float
    best_view: int | None
    best_ssim: float | None
    worst_view: int | None
    worst_ssim: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Direct voxel-pretrain novel-view evaluation for R1 3mod5"
    )
    parser.add_argument("--config", default=str(REPO_ROOT / "config/pretrain_mae.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-list", required=True)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to experiments/logs/voxel_pretrain_r1_test_3mod5_<timestamp>",
    )
    parser.add_argument("--target-res", nargs=2, type=int, default=[88, 160])
    parser.add_argument("--modulo", type=int, default=5)
    parser.add_argument("--remainder", type=int, default=3)
    parser.add_argument("--norm-key", default="p95")
    parser.add_argument("--case-limit", type=int, default=None)
    parser.add_argument("--source-limit", type=int, default=None)
    parser.add_argument("--novel-limit", type=int, default=None)
    parser.add_argument("--slab-half-width-voxels", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--save-extremes", action="store_true")
    parser.add_argument("--save-all", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_roots(data_list: Path, case_limit: int | None) -> list[Path]:
    roots: list[Path] = []
    for line in data_list.read_text().splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        path = Path(value)
        if path.name.endswith("_R1"):
            roots.append(path)

    if case_limit is not None:
        roots = roots[:case_limit]
    if not roots:
        raise RuntimeError(f"No R1 roots found in {data_list}")
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
    return roots


def build_dataset(roots: list[Path], target_res: list[int], norm_key: str) -> DatasetSlicePatch_GPU_v2:
    view_sampler = ViewSamplerArbitraryCfg(
        name="arbitrary",
        num_target_views=1,
        num_context_views=1,
        context_views=None,
        target_views=None,
    )
    cfg = DatasetUltrasoundCfg(
        name="ultrasound",
        root=None,
        roots=[str(root) for root in roots],
        data_list_file=None,
        patch_dir="blocks_sdw_intersection_gpu",
        max_views=-1,
        view_step=5,
        target_res=target_res,
        fixed_view_id=None,
        blocks_method="sdw_intersection",
        mask_ratio=0.0,
        mask_type="random",
        num_views=1,
        split="test",
        global_volume_test=False,
        view_aligned_volume_test=False,
        view_aligned_novel_view_test=True,
        norm_key=norm_key,
        dataset_cache_size=1,
        cache_view_assets=False,
        preload_all_view_assets=False,
        preload_all_datasets_on_worker_start=False,
        original_image_shape=target_res,
        input_image_shape=target_res,
        background_color=[0.0, 0.0, 0.0],
        cameras_are_circular=False,
        overfit_to_scene=None,
        view_sampler=view_sampler,
    )
    return DatasetSlicePatch_GPU_v2(cfg, stage="test", view_sampler=None)


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device) -> EncoderNoPoSplatSingle:
    cfg = OmegaConf.load(config_path)
    cfg.model.is_pretraining = True
    cfg.model.pretrained_weights = ""

    model_cfg = from_dict(
        EncoderNoPoSplatSingleCfg,
        OmegaConf.to_container(cfg.model, resolve=True),
    )
    encoder = EncoderNoPoSplatSingle(model_cfg).to(device)

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state = (
        checkpoint.get("model_state_dict")
        or checkpoint.get("model")
        or checkpoint.get("state_dict")
    )
    if state is None:
        raise KeyError(f"Checkpoint has no model state: {checkpoint_path}")
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith('coords_head.') for key in missing):
        raise RuntimeError(f'Incompatible voxel checkpoint: missing={missing}, unexpected={unexpected}')
    print(
        f"[MODEL] loaded {checkpoint_path} "
        f"(missing={missing}, unexpected={unexpected})"
    )
    encoder.eval()
    return encoder


def reshape_recon_output(recon: torch.Tensor, patch_count: int) -> torch.Tensor:
    if recon.dim() == 3:
        if recon.shape[-1] != 512 * 4:
            raise ValueError(f"Unexpected recon shape: {tuple(recon.shape)}")
        return recon.reshape(recon.shape[0], patch_count, 512, 4)
    if recon.dim() == 4 and recon.shape[-2:] == (512, 4):
        return recon
    if recon.dim() == 6:
        return recon.reshape(recon.shape[0], patch_count, 512, 4)
    raise ValueError(f"Unsupported recon shape: {tuple(recon.shape)}")


def accumulate_channel0(
    dense_sum: torch.Tensor,
    dense_count: torch.Tensor,
    voxel_values: torch.Tensor,
    coords_world: torch.Tensor,
    world_min: torch.Tensor,
    voxel_size: torch.Tensor,
) -> None:
    """Accumulate reconstructed channel-0 voxels into dense_sum/count in place."""
    values = voxel_values[..., 0].reshape(-1)
    coords = coords_world.reshape(-1, 3).to(device=dense_sum.device, dtype=dense_sum.dtype)
    if values.numel() != coords.shape[0]:
        raise ValueError(
            f"values/coords voxel count mismatch: {values.numel()} vs {coords.shape[0]}"
        )
    world_min = world_min.to(device=dense_sum.device, dtype=dense_sum.dtype).reshape(1, 3)
    voxel_size = voxel_size.to(device=dense_sum.device, dtype=dense_sum.dtype).reshape(1, -1)
    if voxel_size.shape[1] == 1:
        voxel_size = voxel_size.expand(1, 3)

    idx = torch.floor((coords - world_min) / voxel_size).long()
    nx, ny, nz = dense_sum.shape
    x, y, z = idx[:, 0], idx[:, 1], idx[:, 2]
    valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
    if not bool(valid.any()):
        return

    values = values.to(device=dense_sum.device, dtype=dense_sum.dtype)
    dense_sum.index_put_((x[valid], y[valid], z[valid]), values[valid], accumulate=True)
    dense_count.index_put_(
        (x[valid], y[valid], z[valid]),
        torch.ones_like(values[valid]),
        accumulate=True,
    )


def to_metric_image(image: torch.Tensor) -> torch.Tensor:
    if image.dim() == 3:
        image = image.unsqueeze(0)
    return image.float().clamp(0.0, 1.0)


def to_lpips_image(image: torch.Tensor) -> torch.Tensor:
    image = to_metric_image(image)
    if image.shape[1] == 1:
        image = image.repeat(1, 3, 1, 1)
    return image


def save_gray_png(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = image.detach().float().clamp(0, 1).cpu()
    if arr.dim() == 4:
        arr = arr[0]
    if arr.dim() == 3:
        arr = arr[0]
    png = (arr.numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(png, mode="L").save(path)


def build_forward_context(
    dataset: DatasetSlicePatch_GPU_v2,
    meta: dict,
    view_id: int,
    device: torch.device,
    target_res: Iterable[int],
) -> tuple[dict, int]:
    asset = dataset._get_view_block_assets(meta, view_id)
    # Match the DataLoader shape used during training:
    # [batch=1, views=1, patches, 8, 8, 8, channels].
    voxels = asset["voxels"].unsqueeze(0).unsqueeze(0).to(device)
    coords = asset["coords_t"].unsqueeze(0).unsqueeze(0).to(device)
    centers = asset["centers_t"].unsqueeze(0).unsqueeze(0).to(device)
    patch_count = voxels.shape[2]
    h, w = target_res
    context = {
        "image": torch.zeros(1, 1, 1, h, w, device=device),
        "intrinsics": meta["K"].unsqueeze(0).unsqueeze(0).to(device),
        "extrinsics": meta["C2W_all"][view_id : view_id + 1].unsqueeze(0).to(device),
        "voxels": voxels,
        "voxels_target": voxels,
        "mask_indices": torch.zeros(1, 1, patch_count, dtype=torch.bool, device=device),
        "centers": centers,
        "coords": coords,
        "coords_world": coords,
        "world_min": meta["world_min_t"].reshape(1, 1, 3).to(device),
        "voxel_size": meta["voxel_size_t"].reshape(1, 1, 1).to(device),
    }
    return context, patch_count


def evaluate_case(
    encoder: EncoderNoPoSplatSingle,
    dataset: DatasetSlicePatch_GPU_v2,
    root: Path,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> CaseResult:
    case_t0 = time.perf_counter()
    meta = dataset._load_dataset_meta(root)
    source_view_ids = list(meta["view_ids"])
    raw_total_views = min(len(meta["images_all"]), int(meta["C2W_all"].shape[0]))
    source_set = set(source_view_ids)
    novel_view_ids = [
        view_id
        for view_id in range(raw_total_views)
        if view_id not in source_set and view_id % args.modulo == args.remainder
    ]
    if args.source_limit is not None:
        source_view_ids = source_view_ids[: args.source_limit]
    if args.novel_limit is not None:
        novel_view_ids = novel_view_ids[: args.novel_limit]
    if not source_view_ids or not novel_view_ids:
        raise RuntimeError(
            f"{root.name}: empty source/novel split "
            f"(source={len(source_view_ids)}, novel={len(novel_view_ids)})"
        )

    grid_shape = tuple(int(x) for x in meta["grid_shape"])
    dense_sum = torch.zeros(grid_shape, device=device, dtype=torch.float32)
    dense_count = torch.zeros(grid_shape, device=device, dtype=torch.float32)
    world_min = meta["world_min_t"].to(device)
    voxel_size = meta["voxel_size_t"].reshape(1).to(device)

    encode_ms = 0.0
    scatter_ms = 0.0
    print(
        f"[CASE] {root.name}: raw={raw_total_views}, "
        f"source={len(source_view_ids)}, novel={len(novel_view_ids)}, grid={grid_shape}"
    )

    for idx, view_id in enumerate(source_view_ids, start=1):
        context, patch_count = build_forward_context(dataset, meta, view_id, device, args.target_res)
        cuda_sync(device)
        encode_t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            output = encoder(context, global_step=0)
        cuda_sync(device)
        encode_ms += (time.perf_counter() - encode_t0) * 1000.0

        recon = reshape_recon_output(output["recon_output"].float(), patch_count)
        cuda_sync(device)
        scatter_t0 = time.perf_counter()
        accumulate_channel0(
            dense_sum=dense_sum,
            dense_count=dense_count,
            voxel_values=recon,
            coords_world=context["coords_world"],
            world_min=world_min,
            voxel_size=voxel_size,
        )
        cuda_sync(device)
        scatter_ms += (time.perf_counter() - scatter_t0) * 1000.0

        del context, output, recon
        if device.type == "cuda" and idx % 10 == 0:
            torch.cuda.empty_cache()
        if args.log_every and (idx % args.log_every == 0 or idx == len(source_view_ids)):
            print(
                f"[ENCODE] {root.name}: {idx}/{len(source_view_ids)} "
                f"avg={encode_ms / idx:.2f}ms/source"
            )

    dense_grid = dense_sum / dense_count.clamp_min(1.0)
    covered = int((dense_count > 0).sum().item())
    print(f"[FUSE] {root.name}: covered_voxels={covered:,}")
    del dense_sum, dense_count

    psnr_sum = ssim_sum = lpips_sum = 0.0
    lpips_count = 0
    render_ms = 0.0
    best_view = worst_view = None
    best_ssim = -math.inf
    worst_ssim = math.inf
    best_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    worst_pair: tuple[torch.Tensor, torch.Tensor] | None = None

    fov_x = tuple(float(x) for x in meta["bbox"].get("fov_x", [-0.02, 0.02]))
    fov_z = tuple(float(x) for x in meta["bbox"].get("fov_z", [0.0, 0.077]))
    h, w = args.target_res

    for idx, view_id in enumerate(novel_view_ids, start=1):
        c2w = meta["C2W_all"][view_id : view_id + 1].to(device)
        target = dataset._get_target_image(meta, view_id).unsqueeze(0).to(device)
        cuda_sync(device)
        render_t0 = time.perf_counter()
        with torch.no_grad():
            pred = render_dense_voxel_grid_slab_trilinear(
                voxel_grid=dense_grid.unsqueeze(0),
                c2w=c2w,
                world_min=world_min.unsqueeze(0),
                voxel_size=voxel_size.reshape(1, 1),
                target_hw=(h, w),
                fov_x=fov_x,
                fov_z=fov_z,
                slab_half_width_voxels=args.slab_half_width_voxels,
            )
        cuda_sync(device)
        render_ms += (time.perf_counter() - render_t0) * 1000.0

        pred_m = to_metric_image(pred)
        target_m = to_metric_image(target)
        if args.save_all:
            view_dir = output_dir / 'images' / 'voxel' / root.name / f'novel_view_{view_id:06d}'
            save_gray_png(pred, view_dir / 'color' / f'{view_id:06d}.png')
            save_gray_png(target, view_dir / 'target' / f'{view_id:06d}.png')
        psnr_val = float(compute_psnr(target_m, pred_m).mean().detach().cpu())
        ssim_val = float(compute_ssim(target_m, pred_m).mean().detach().cpu())
        psnr_sum += psnr_val
        ssim_sum += ssim_val

        if not args.no_lpips:
            lpips_val = float(
                compute_lpips(to_lpips_image(target), to_lpips_image(pred))
                .mean()
                .detach()
                .cpu()
            )
            lpips_sum += lpips_val
            lpips_count += 1

        if ssim_val > best_ssim:
            best_ssim = ssim_val
            best_view = view_id
            if args.save_extremes:
                best_pair = (pred.detach().cpu(), target.detach().cpu())
        if ssim_val < worst_ssim:
            worst_ssim = ssim_val
            worst_view = view_id
            if args.save_extremes:
                worst_pair = (pred.detach().cpu(), target.detach().cpu())

        if args.log_every and (idx % args.log_every == 0 or idx == len(novel_view_ids)):
            print(
                f"[RENDER] {root.name}: {idx}/{len(novel_view_ids)} "
                f"avg={render_ms / idx:.2f}ms/novel"
            )

    if args.save_extremes:
        extreme_dir = output_dir / "extremes" / root.name
        if best_pair is not None and best_view is not None:
            save_gray_png(best_pair[0], extreme_dir / f"best_pred_view_{best_view:06d}.png")
            save_gray_png(best_pair[1], extreme_dir / f"best_target_view_{best_view:06d}.png")
        if worst_pair is not None and worst_view is not None:
            save_gray_png(worst_pair[0], extreme_dir / f"worst_pred_view_{worst_view:06d}.png")
            save_gray_png(worst_pair[1], extreme_dir / f"worst_target_view_{worst_view:06d}.png")

    evaluated = len(novel_view_ids)
    total_ms = (time.perf_counter() - case_t0) * 1000.0
    result = CaseResult(
        case=root.name,
        raw_views=raw_total_views,
        source_views=len(source_view_ids),
        novel_views=len(novel_view_ids),
        evaluated_views=evaluated,
        psnr=psnr_sum / evaluated,
        ssim=ssim_sum / evaluated,
        lpips=(lpips_sum / lpips_count if lpips_count else None),
        encode_total_ms=encode_ms,
        encode_avg_ms=encode_ms / len(source_view_ids),
        scatter_total_ms=scatter_ms,
        render_total_ms=render_ms,
        render_avg_ms=render_ms / evaluated,
        total_ms=total_ms,
        best_view=best_view,
        best_ssim=(best_ssim if best_view is not None else None),
        worst_view=worst_view,
        worst_ssim=(worst_ssim if worst_view is not None else None),
    )
    print(
        f"[SUMMARY] {root.name}: source_views={result.source_views}, "
        f"novel_views={result.novel_views}, psnr={result.psnr:.6f}, "
        f"ssim={result.ssim:.6f}, lpips={result.lpips if result.lpips is not None else 'None'}, "
        f"render_avg={result.render_avg_ms:.2f}ms"
    )
    return result


def write_reports(
    output_dir: Path,
    args: argparse.Namespace,
    roots: list[Path],
    results: list[CaseResult],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "data_list": args.data_list,
        "roots": [str(root) for root in roots],
        "modulo": args.modulo,
        "remainder": args.remainder,
        "norm_key": args.norm_key,
        "target_res": args.target_res,
        "source_limit": args.source_limit,
        "novel_limit": args.novel_limit,
        "results": [asdict(result) for result in results],
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_views = sum(r.evaluated_views for r in results)
    weighted_psnr = sum(r.psnr * r.evaluated_views for r in results) / max(total_views, 1)
    weighted_ssim = sum(r.ssim * r.evaluated_views for r in results) / max(total_views, 1)
    lpips_terms = [
        (r.lpips or 0.0) * r.evaluated_views for r in results if r.lpips is not None
    ]
    lpips_views = sum(r.evaluated_views for r in results if r.lpips is not None)
    weighted_lpips = sum(lpips_terms) / lpips_views if lpips_views else None
    render_avg = (
        sum(r.render_total_ms for r in results) / max(total_views, 1)
        if total_views
        else 0.0
    )

    lines = [
        "# Voxel Pretrain R1 Test 3mod5 Novel-View Results",
        "",
        f"- checkpoint: `{args.checkpoint}`",
        f"- data list: `{args.data_list}`",
        f"- split: source step-5 views, novel raw views with `view_id % {args.modulo} == {args.remainder}`",
        f"- norm_key: `{args.norm_key}`",
        f"- target_res: `{args.target_res}`",
        "",
        "| case | raw | source | novel | PSNR | SSIM | LPIPS | encode/source | render/novel | best | worst |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        lpips = f"{r.lpips:.4f}" if r.lpips is not None else "NA"
        best = (
            f"view {r.best_view} / {r.best_ssim:.4f}"
            if r.best_view is not None and r.best_ssim is not None
            else "NA"
        )
        worst = (
            f"view {r.worst_view} / {r.worst_ssim:.4f}"
            if r.worst_view is not None and r.worst_ssim is not None
            else "NA"
        )
        lines.append(
            f"| {r.case} | {r.raw_views} | {r.source_views} | {r.novel_views} | "
            f"{r.psnr:.4f} | {r.ssim:.4f} | {lpips} | "
            f"{r.encode_avg_ms:.2f} ms | {r.render_avg_ms:.2f} ms | {best} | {worst} |"
        )

    lines.extend(
        [
            "",
            "## Aggregate",
            "",
            f"- cases: `{len(results)}`",
            f"- novel views: `{total_views}`",
            f"- weighted PSNR: `{weighted_psnr:.4f}`",
            f"- weighted SSIM: `{weighted_ssim:.4f}`",
            f"- weighted LPIPS: `{weighted_lpips:.4f}`" if weighted_lpips is not None else "- weighted LPIPS: `NA`",
            f"- render avg per novel view: `{render_avg:.2f} ms`",
        ]
    )
    (output_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.modulo <= 0:
        raise ValueError("--modulo must be positive")

    output_dir = Path(
        args.output_dir
        or (
            Path(DEFAULT_OUTPUT_ROOT)
            / f"voxel_pretrain_r1_test_3mod5_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[SKIP] CUDA is not available")
        return 2
    device = torch.device(args.device if args.device != "cuda" else "cuda:0")
    print(f"[DEVICE] {device}")
    roots = load_roots(Path(args.data_list), args.case_limit)
    print(f"[DATA] {len(roots)} R1 cases")

    dataset = build_dataset(roots, args.target_res, args.norm_key)
    encoder = load_model(Path(args.config), Path(args.checkpoint), device)

    results: list[CaseResult] = []
    for root in roots:
        result = evaluate_case(encoder, dataset, root, args, device, output_dir)
        results.append(result)
        write_reports(output_dir, args, roots, results)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_reports(output_dir, args, roots, results)
    print(f"[DONE] Results: {output_dir / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
