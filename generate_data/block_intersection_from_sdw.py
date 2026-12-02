#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal standalone script for block intersection generation.

Source of truth:
- adapted from test_combine_data/build_blocks_intersection_method_batch_fast_new.py

Reads:
- voxel_bbox_sdw_gpu.json from sparse voxel stage
- sparse/0/images_p.txt

Writes:
- blocks_sdw_intersection_gpu/*.json
- blocks_sdw_intersection_gpu/summary_sdw_intersection_gpu.json
- batch_summary_blocks_sdw_intersection_gpu_fast.json at dataset root
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def get_device():
    if TORCH_AVAILABLE and torch.cuda.is_available():
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda:0")
    logger.info("Using CPU")
    return torch.device("cpu") if TORCH_AVAILABLE else None


DEVICE = get_device()


def save_ply_ascii(path: Path, points: np.ndarray, color=(255, 0, 0)):
    n = points.shape[0]
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for point in points:
            f.write(f"{point[0]} {point[1]} {point[2]} {color[0]} {color[1]} {color[2]}\n")


def infer_geometry_from_meta(dataset_root: Path):
    meta_files = sorted((dataset_root / "metas").glob("*.json"))
    if not meta_files:
        return None

    with open(meta_files[0]) as f:
        meta = json.load(f)

    return {
        "sample_res": tuple(meta["image_size_hw"]),
        "fov_x": (-meta["field_width_mm"] / 2000.0, meta["field_width_mm"] / 2000.0),
        "fov_z": (0.0, meta["field_depth_mm"] / 1000.0),
    }


def infer_geometry_from_bbox(dataset_root: Path, bbox_name: str):
    bbox_path = dataset_root / bbox_name
    if not bbox_path.exists():
        return None

    with open(bbox_path) as f:
        bbox = json.load(f)

    inferred = {}
    if "target_res_hw" in bbox:
        inferred["sample_res"] = tuple(bbox["target_res_hw"])
    if "fov_x" in bbox:
        inferred["fov_x"] = tuple(bbox["fov_x"])
    if "fov_z" in bbox:
        inferred["fov_z"] = tuple(bbox["fov_z"])
    return inferred or None


def resolve_dataset_dirs(root: Path):
    if (root / "images").exists() and (root / "sparse/0").exists():
        return [root]
    return sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("URS"))


class LocalGridCache:
    def __init__(self, x_range, z_range, y_value, sample_res, expansion):
        self.x_range = x_range
        self.z_range = z_range
        self.y_value = y_value
        self.sample_res = sample_res
        self.expansion = expansion
        self._local_h_np = None
        self._local_h_torch = None

    def get_local_grid_np(self):
        if self._local_h_np is None:
            h, w = self.sample_res
            x_exp = (self.x_range[0] - self.expansion, self.x_range[1] + self.expansion)
            z_exp = (self.z_range[0] - self.expansion, self.z_range[1] + self.expansion)
            xs = np.linspace(x_exp[0], x_exp[1], w, dtype=np.float64)
            zs = np.linspace(z_exp[0], z_exp[1], h, dtype=np.float64)
            gx, gz = np.meshgrid(xs, zs)
            local = np.stack(
                [gx.reshape(-1), np.full(h * w, self.y_value, dtype=np.float64), gz.reshape(-1)],
                axis=1,
            )
            self._local_h_np = np.concatenate([local, np.ones((local.shape[0], 1), dtype=np.float64)], axis=1)
        return self._local_h_np

    def get_local_grid_torch(self, device):
        if self._local_h_torch is None or self._local_h_torch.device != device:
            self._local_h_torch = torch.from_numpy(self.get_local_grid_np()).to(device)
        return self._local_h_torch


def load_poses_and_names(pose_file: Path):
    c2w_list = []
    names = []
    with open(pose_file) as f:
        lines = [line.strip() for line in f]

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line or line.startswith("#"):
            i += 1
            continue

        fields = line.split()
        if len(fields) < 10:
            raise ValueError(f"Invalid pose line in {pose_file}: {line}")

        qw, qx, qy, qz = map(float, fields[1:5])
        tx, ty, tz = map(float, fields[5:8])
        image_name = fields[9]

        r_w2c = R.from_quat([qx, qy, qz, qw]).as_matrix()
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = r_w2c
        w2c[:3, 3] = [tx, ty, tz]

        c2w_list.append(np.linalg.inv(w2c))
        names.append(image_name)
        i += 2

    return c2w_list, names


def pad_to_8(n):
    return int(((n + 7) // 8) * 8)


def resolve_view_indices(bbox, num_total_views):
    used_view_indices = bbox.get("used_view_indices")
    if isinstance(used_view_indices, list) and used_view_indices:
        return [i for i in used_view_indices if 0 <= i < num_total_views]

    view_step = int(bbox.get("view_step", 1) or 1)
    if view_step <= 0:
        view_step = 1

    num_views_used = bbox.get("num_views_used")
    if num_views_used is None:
        max_views = int(bbox.get("max_views", -1) or -1)
        num_views_used = max_views if max_views > 0 else num_total_views

    return [i for i in range(0, min(num_total_views, int(num_views_used) * view_step), view_step)]


def find_blocks_batch_gpu(c2w_batch_np, local_grid, world_min, voxel_size, grid_shape_padded_xyz, block_size, device):
    batch = c2w_batch_np.shape[0]
    nx8, ny8, nz8 = grid_shape_padded_xyz
    nbx, nby, nbz = nx8 // block_size, ny8 // block_size, nz8 // block_size

    c2w_batch = torch.from_numpy(c2w_batch_np).to(device)
    local_h = local_grid.get_local_grid_torch(device)
    world_min_t = torch.from_numpy(world_min).to(device)

    world_batch = torch.bmm(c2w_batch, local_h.T.unsqueeze(0).expand(batch, -1, -1))[:, :3, :].transpose(1, 2)
    idx_batch = torch.floor((world_batch - world_min_t) / voxel_size).long()

    idx_batch[:, :, 0] = torch.clamp(idx_batch[:, :, 0], 0, nx8 - 1)
    idx_batch[:, :, 1] = torch.clamp(idx_batch[:, :, 1], 0, ny8 - 1)
    idx_batch[:, :, 2] = torch.clamp(idx_batch[:, :, 2], 0, nz8 - 1)

    block_idx_batch = (idx_batch // block_size).long()
    block_idx_batch[:, :, 0] = torch.clamp(block_idx_batch[:, :, 0], 0, nbx - 1)
    block_idx_batch[:, :, 1] = torch.clamp(block_idx_batch[:, :, 1], 0, nby - 1)
    block_idx_batch[:, :, 2] = torch.clamp(block_idx_batch[:, :, 2], 0, nbz - 1)

    blocks_list = []
    centers_list = []
    for i in range(batch):
        blocks_unique = np.unique(block_idx_batch[i].cpu().numpy(), axis=0)
        block_centers_voxel = blocks_unique * block_size + (block_size // 2)
        block_centers_world = block_centers_voxel * voxel_size + world_min
        blocks_list.append(blocks_unique)
        centers_list.append(block_centers_world)
    return blocks_list, centers_list


def find_blocks_batch_cpu(c2w_batch_np, local_grid, world_min, voxel_size, grid_shape_padded_xyz, block_size):
    nx8, ny8, nz8 = grid_shape_padded_xyz
    nbx, nby, nbz = nx8 // block_size, ny8 // block_size, nz8 // block_size
    local_h = local_grid.get_local_grid_np()

    blocks_list = []
    centers_list = []
    for c2w in c2w_batch_np:
        world = (c2w @ local_h.T).T[:, :3]
        idx = np.floor((world - world_min) / voxel_size).astype(np.int64)
        idx[:, 0] = np.clip(idx[:, 0], 0, nx8 - 1)
        idx[:, 1] = np.clip(idx[:, 1], 0, ny8 - 1)
        idx[:, 2] = np.clip(idx[:, 2], 0, nz8 - 1)

        block_idx = (idx // block_size).astype(np.int64)
        block_idx[:, 0] = np.clip(block_idx[:, 0], 0, nbx - 1)
        block_idx[:, 1] = np.clip(block_idx[:, 1], 0, nby - 1)
        block_idx[:, 2] = np.clip(block_idx[:, 2], 0, nbz - 1)

        blocks_unique = np.unique(block_idx, axis=0)
        block_centers_voxel = blocks_unique * block_size + (block_size // 2)
        block_centers_world = block_centers_voxel * voxel_size + world_min
        blocks_list.append(blocks_unique)
        centers_list.append(block_centers_world)
    return blocks_list, centers_list


def process_single_urs(urs_dir: Path, args):
    result = {
        "urs_name": urs_dir.name,
        "urs_dir": str(urs_dir),
        "success": False,
        "error": None,
        "num_views_processed": 0,
        "total_blocks": 0,
    }
    try:
        bbox_path = urs_dir / args.bbox_name
        pose_file = urs_dir / "sparse/0/images_p.txt"
        if not bbox_path.exists():
            raise FileNotFoundError(f"Missing bbox file: {bbox_path}")
        if not pose_file.exists():
            raise FileNotFoundError(f"Missing pose file: {pose_file}")

        with open(bbox_path) as f:
            bbox = json.load(f)

        world_min = np.array(bbox["world_min"], dtype=np.float64)
        grid_shape = np.array(bbox["grid_shape"], dtype=np.int64)
        voxel_size = float(bbox.get("voxel_size", args.voxel_size_default))
        nx, ny, nz = grid_shape.tolist()
        nx8, ny8, nz8 = pad_to_8(nx), pad_to_8(ny), pad_to_8(nz)

        c2w_list, image_names = load_poses_and_names(pose_file)
        used_view_indices = resolve_view_indices(bbox, len(c2w_list))
        local_grid = LocalGridCache(args.fov_x, args.fov_z, args.y_value, args.sample_res, args.expansion)

        out_dir = urs_dir / "blocks_sdw_intersection_gpu"
        out_dir.mkdir(exist_ok=True)

        all_blocks_stats = []
        num_batches = (len(used_view_indices) + args.view_batch_size - 1) // args.view_batch_size

        for batch_idx in range(num_batches):
            batch_start = batch_idx * args.view_batch_size
            batch_end = min(batch_start + args.view_batch_size, len(used_view_indices))
            batch_view_ids = used_view_indices[batch_start:batch_end]
            c2w_batch = np.array([c2w_list[vid].astype(np.float64) for vid in batch_view_ids])

            if DEVICE is not None and DEVICE.type == "cuda":
                blocks_list, centers_list = find_blocks_batch_gpu(
                    c2w_batch, local_grid, world_min, voxel_size, (nx8, ny8, nz8), args.block_voxel, DEVICE
                )
            else:
                blocks_list, centers_list = find_blocks_batch_cpu(
                    c2w_batch, local_grid, world_min, voxel_size, (nx8, ny8, nz8), args.block_voxel
                )

            for i, view_id in enumerate(batch_view_ids):
                blocks = blocks_list[i]
                block_centers_world = centers_list[i]
                record = {
                    "pose_id": int(view_id),
                    "image_name": image_names[view_id],
                    "method": "intersection_based_sdw_fusion_fast",
                    "block_indices": blocks.tolist(),
                    "block_centers_local": None,
                    "block_centers_world": block_centers_world.tolist(),
                    "block_size": args.block_voxel * voxel_size,
                    "voxel_size": voxel_size,
                    "x_range": list(args.fov_x),
                    "z_range": list(args.fov_z),
                    "y_value": args.y_value,
                    "sample_res": list(args.sample_res),
                    "expansion": args.expansion,
                    "fusion_method": bbox.get("fusion_method", "sdw_gpu"),
                    "sdw_search_radius": bbox.get("sdw_search_radius"),
                    "sdw_decay_alpha": bbox.get("sdw_decay_alpha"),
                }
                with open(out_dir / f"{view_id:06d}_sdw_intersection_gpu.json", "w") as f:
                    json.dump(record, f)

                all_blocks_stats.append(
                    {"view_id": int(view_id), "image_name": image_names[view_id], "block_count": len(blocks)}
                )

        total_blocks = int(sum(item["block_count"] for item in all_blocks_stats))
        avg_blocks = total_blocks / len(all_blocks_stats) if all_blocks_stats else 0.0

        with open(out_dir / "summary_sdw_intersection_gpu.json", "w") as f:
            json.dump(
                {
                    "urs_name": urs_dir.name,
                    "method": "intersection_based_sdw_fusion_fast",
                    "acceleration": "GPU + vectorized" if DEVICE and DEVICE.type == "cuda" else "CPU vectorized",
                    "num_views_used": len(used_view_indices),
                    "used_view_indices": used_view_indices,
                    "total_blocks": total_blocks,
                    "avg_blocks_per_view": avg_blocks,
                    "views_stats": all_blocks_stats,
                    "config": {
                        "voxel_size": voxel_size,
                        "block_voxel": args.block_voxel,
                        "block_world_size": args.block_voxel * voxel_size,
                        "x_range": list(args.fov_x),
                        "z_range": list(args.fov_z),
                        "y_value": args.y_value,
                        "sample_res": list(args.sample_res),
                        "expansion": args.expansion,
                        "batch_size": args.view_batch_size,
                        "bbox_name": args.bbox_name,
                    },
                },
                f,
                indent=2,
            )

        if args.export_ply and all_blocks_stats:
            unique_centers = []
            seen = set()
            for view_id in used_view_indices:
                json_path = out_dir / f"{view_id:06d}_sdw_intersection_gpu.json"
                with open(json_path) as f:
                    record = json.load(f)
                for center in record["block_centers_world"]:
                    key = tuple(round(float(x), 6) for x in center)
                    if key not in seen:
                        seen.add(key)
                        unique_centers.append(center)
            if unique_centers:
                block_ply = out_dir / "debug_block_centers_all_views.ply"
                save_ply_ascii(block_ply, np.asarray(unique_centers, dtype=np.float32), color=(255, 80, 80))
                logger.info(f"  Saved block PLY: {block_ply}")

        result["success"] = True
        result["num_views_processed"] = len(used_view_indices)
        result["total_blocks"] = total_blocks
        result["avg_blocks_per_view"] = avg_blocks
        result["output_dir"] = str(out_dir)
        logger.info(f"✓ {urs_dir.name}: {total_blocks} blocks across {len(used_view_indices)} views")
    except Exception as exc:
        result["error"] = str(exc)
        logger.exception(f"✗ Failed on {urs_dir.name}")
    return result


def build_parser():
    parser = argparse.ArgumentParser(description="Generate block intersections from SDW sparse voxels")
    parser.add_argument("--root", type=str, required=True, help="Dataset root containing URS* subfolders")
    parser.add_argument("--bbox-name", type=str, default="voxel_bbox_sdw_gpu.json")
    parser.add_argument("--fov-x", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    parser.add_argument("--fov-z", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    parser.add_argument("--sample-res", type=int, nargs=2, default=None, metavar=("H", "W"))
    parser.add_argument("--y-value", type=float, default=0.0)
    parser.add_argument("--expansion", type=float, default=0.1)
    parser.add_argument("--block-voxel", type=int, default=8)
    parser.add_argument("--view-batch-size", type=int, default=32)
    parser.add_argument("--voxel-size-default", type=float, default=0.00075)
    parser.add_argument("--export-ply", action="store_true", help="Export aggregated block-center PLY")
    return parser


def main():
    args = build_parser().parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Root does not exist: {root}")

    inferred_bbox = infer_geometry_from_bbox(root, args.bbox_name)
    inferred_meta = infer_geometry_from_meta(root)
    if args.fov_x is None:
        if inferred_bbox and "fov_x" in inferred_bbox:
            args.fov_x = inferred_bbox["fov_x"]
        else:
            args.fov_x = inferred_meta["fov_x"] if inferred_meta else (-0.02, 0.02)
    else:
        args.fov_x = tuple(args.fov_x)
    if args.fov_z is None:
        if inferred_bbox and "fov_z" in inferred_bbox:
            args.fov_z = inferred_bbox["fov_z"]
        else:
            args.fov_z = inferred_meta["fov_z"] if inferred_meta else (0.0, 0.077)
    else:
        args.fov_z = tuple(args.fov_z)
    if args.sample_res is None:
        if inferred_bbox and "sample_res" in inferred_bbox:
            args.sample_res = inferred_bbox["sample_res"]
        else:
            args.sample_res = inferred_meta["sample_res"] if inferred_meta else (160, 88)
    else:
        args.sample_res = tuple(args.sample_res)

    urs_dirs = resolve_dataset_dirs(root)
    if not urs_dirs:
        raise FileNotFoundError(f"No dataset directories found under {root}")

    if inferred_bbox:
        logger.info(
            "Inferred geometry from bbox: "
            f"sample_res={args.sample_res}, fov_x={args.fov_x}, fov_z={args.fov_z}"
        )
    elif inferred_meta:
        logger.info(
            "Inferred geometry from metas: "
            f"sample_res={args.sample_res}, fov_x={args.fov_x}, fov_z={args.fov_z}"
        )

    start_time = datetime.now()
    results = [process_single_urs(urs_dir, args) for urs_dir in urs_dirs]
    elapsed = (datetime.now() - start_time).total_seconds()

    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful
    total_views = sum(r["num_views_processed"] for r in results if r["success"])
    total_blocks = sum(r["total_blocks"] for r in results if r["success"])

    summary = {
        "timestamp": datetime.now().isoformat(),
        "root": str(root),
        "total_urs": len(urs_dirs),
        "successful": successful,
        "failed": failed,
        "total_views_processed": int(total_views),
        "total_blocks_generated": int(total_blocks),
        "elapsed_seconds": elapsed,
        "throughput_views_per_sec": 0 if elapsed <= 0 else total_views / elapsed,
        "results": results,
        "config": {
            "method": "intersection_based_sdw_fusion_fast",
            "acceleration": "GPU + vectorized" if DEVICE and DEVICE.type == "cuda" else "CPU vectorized",
            "block_voxel": args.block_voxel,
            "y_value": args.y_value,
            "expansion": args.expansion,
            "batch_size": args.view_batch_size,
            "bbox_name": args.bbox_name,
            "fov_x": list(args.fov_x),
            "fov_z": list(args.fov_z),
            "sample_res": list(args.sample_res),
        },
    }
    with open(root / "batch_summary_blocks_sdw_intersection_gpu_fast.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {root / 'batch_summary_blocks_sdw_intersection_gpu_fast.json'}")


if __name__ == "__main__":
    main()
