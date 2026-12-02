"""GPU scatter fusion with explicit source-view selection."""
import json
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation as R
from datetime import datetime
import logging
import argparse
import time
import torch
from concurrent.futures import ThreadPoolExecutor

# ============================================================
# Logging
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================
# Default Configuration
# ============================================================
DEFAULT_BBOX_NAME = "voxel_bbox_sdw_gpu.json"

TARGET_RES = (160, 88)       # (H, W)
FOV_X = (-0.02, 0.02)
FOV_Z = (0.0, 0.077)
VOXEL_SIZE = 0.00075
THICKNESS = 0.00075
SDW_SEARCH_RADIUS = 0.00075
SDW_DECAY_ALPHA = 5.0
MAX_VIEWS = 300
VIEW_STEP = 1

# Output suffix for saving (to distinguish from original)
OUTPUT_SUFFIX = "_fast"


# ============================================================
# GPU Setup
# ============================================================
def get_device(gpu_id=0):
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        name = torch.cuda.get_device_name(gpu_id)
        mem = torch.cuda.get_device_properties(gpu_id).total_memory / 1e9
        logger.info(f"GPU: {name}, {mem:.1f}GB")
        return device
    logger.warning("CUDA not available, using CPU (will be slow)")
    return torch.device("cpu")


# ============================================================
# Data Loading Helpers (compatible with original)
# ============================================================
def load_img(img_path, target_res):
    """Load and resize image to grayscale float32 [0, 1]."""
    img = Image.open(img_path).convert("L").resize((target_res[1], target_res[0]))
    return np.array(img).astype(np.float32) / 255.0


def load_poses_and_names_from_file(pose_file):
    """Load camera poses from images_p.txt -> list of C2W [4, 4] matrices and image names."""
    C2W_list = []
    names = []
    with open(pose_file) as f:
        lines = [l.strip() for l in f.readlines()]
    i = 0
    while i < len(lines):
        if lines[i].startswith("#") or len(lines[i]) == 0:
            i += 1
            continue
        elems = lines[i].split()
        qw, qx, qy, qz = map(float, elems[1:5])
        tx, ty, tz = map(float, elems[5:8])
        R_w2c = R.from_quat([qx, qy, qz, qw]).as_matrix()
        W2C = np.eye(4)
        W2C[:3, :3] = R_w2c
        W2C[:3, 3] = [tx, ty, tz]
        C2W_list.append(np.linalg.inv(W2C))
        names.append(elems[9])
        i += 2
    return C2W_list, names


def load_poses_from_file(pose_file):
    """Load camera poses from images_p.txt -> list of C2W [4, 4] matrices."""
    poses, _ = load_poses_and_names_from_file(pose_file)
    return poses


def parse_index_spec(spec, total_views):
    """Parse comma/range index specs such as '0,2,4-8'."""
    if spec is None or str(spec).strip() == "":
        return None
    out = set()
    for raw in str(spec).split(","):
        part = raw.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                start, end = end, start
            out.update(range(start, end + 1))
        else:
            out.add(int(part))
    invalid = sorted(i for i in out if i < 0 or i >= total_views)
    if invalid:
        raise ValueError(f"View indices out of range for {total_views} poses: {invalid[:10]}")
    return sorted(out)


def select_view_indices(total_views, max_views, view_step, include_view_indices=None, exclude_view_indices=None):
    """Match sparse_voxel_sdw_gpu.py view selection semantics."""
    include = parse_index_spec(include_view_indices, total_views)
    if include is not None:
        selected = include
    else:
        selected = list(range(0, total_views, view_step))
        if max_views is not None:
            selected = selected[:max_views]

    exclude = parse_index_spec(exclude_view_indices, total_views)
    if exclude is not None:
        excluded = set(exclude)
        selected = [idx for idx in selected if idx not in excluded]
    if not selected:
        raise ValueError("No valid views selected")
    return selected


def compute_slice_normal(C2W):
    n = C2W[:3, 1]
    return n / (np.linalg.norm(n) + 1e-12)


def signed_distance_to_plane(points, normal, origin):
    return (points - origin) @ normal


def voxel_to_world(voxel_idx, world_min, voxel_size):
    return world_min + (voxel_idx + 0.5) * voxel_size


# ============================================================
# Pre-compute 27 neighbor offsets
# ============================================================
def make_neighbor_offsets_27(device):
    """Generate 27 offsets for 3x3x3 neighborhood."""
    offsets = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                offsets.append([di, dj, dk])
    return torch.tensor(offsets, device=device, dtype=torch.int64)  # [27, 3]


# ============================================================
# Core: Fast Scatter-Based SDW Fusion
# ============================================================
class FastVolumeInterpolator:
    """
    Ultra-fast 3D volume interpolation using GPU scatter-based fusion.

    核心思路: 对每个像素, 直接计算其影响的体素, 然后通过 scatter 操作累积。
    消除了空间哈希/KDTree 构建, 所有计算在 GPU 上完成, 无 Python 循环。
    """

    def __init__(self, urs_dir, device, max_views=MAX_VIEWS, view_step=VIEW_STEP,
                 view_batch_size=30, save_suffix=OUTPUT_SUFFIX,
                 bbox_name=DEFAULT_BBOX_NAME, voxel_size=None,
                 thickness=None, search_radius=None, decay_alpha=None,
                 target_res=None, fov_x=None, fov_z=None,
                 include_view_indices=None, exclude_view_indices=None):
        self.urs_dir = Path(urs_dir)
        self.device = device
        self.max_views = max_views
        self.view_step = view_step
        self.view_batch_size = view_batch_size
        self.save_suffix = save_suffix
        self.bbox_name = bbox_name
        self.voxel_size_override = voxel_size
        self.thickness_override = thickness
        self.search_radius_override = search_radius
        self.decay_alpha_override = decay_alpha
        self.target_res = tuple(target_res) if target_res is not None else TARGET_RES
        self.fov_x = tuple(fov_x) if fov_x is not None else FOV_X
        self.fov_z = tuple(fov_z) if fov_z is not None else FOV_Z
        self.include_view_indices = include_view_indices
        self.exclude_view_indices = exclude_view_indices
        self.used_view_indices = []
        self.hole_view_indices = []
        self.source_total_views = 0
        self.pose_names = []

        # Will be populated by _load_data
        self.imgs_gpu = None       # [V, H*W] float32
        self.C2W_gpu = None        # [V, 4, 4] float32
        self.C2W_list = None
        self.local_h_gpu = None    # [H*W, 4] float32
        self.world_pts_gpu = None  # [V, H*W, 3] float32 (pre-computed in float64, stored as float32)
        self.world_min_gpu = None  # [3]
        self.grid_shape_gpu = None # [3] int64
        self.total_voxels = 0
        self.num_views = 0
        self.offsets_27 = None     # [27, 3]

        # Accumulators
        self.fused_sum_gpu = None  # [total_voxels, 3]
        self.weight_sum_gpu = None # [total_voxels]

        # Config from bbox
        self.voxel_size = VOXEL_SIZE
        self.thickness = THICKNESS
        self.search_radius = SDW_SEARCH_RADIUS
        self.decay_alpha = SDW_DECAY_ALPHA

        # Timing
        self.timings = {}

    def load_data(self):
        """Load all data and pre-compute static structures."""
        t0 = time.time()

        urs_dir = self.urs_dir
        device = self.device

        # --- Load bbox if available ---
        bbox_path = urs_dir / self.bbox_name
        bbox = None
        if bbox_path.exists():
            with open(bbox_path) as f:
                bbox = json.load(f)
            self.voxel_size = bbox.get("voxel_size", VOXEL_SIZE)
            self.thickness = bbox.get("thickness", THICKNESS)
            self.search_radius = bbox.get("sdw_search_radius", SDW_SEARCH_RADIUS)
            self.decay_alpha = bbox.get("sdw_decay_alpha", SDW_DECAY_ALPHA)
            logger.info(f"  Loaded bbox: voxel_size={self.voxel_size}, grid_shape={bbox.get('grid_shape')}")

        if self.voxel_size_override is not None:
            self.voxel_size = float(self.voxel_size_override)
            if self.thickness_override is None:
                self.thickness = self.voxel_size
            if self.search_radius_override is None:
                self.search_radius = self.voxel_size
        if self.thickness_override is not None:
            self.thickness = float(self.thickness_override)
        if self.search_radius_override is not None:
            self.search_radius = float(self.search_radius_override)
        if self.decay_alpha_override is not None:
            self.decay_alpha = float(self.decay_alpha_override)

        # --- Load poses and choose raw view ids first ---
        pose_file = urs_dir / "sparse/0/images_p.txt"
        C2W_all, pose_names = load_poses_and_names_from_file(pose_file)
        self.source_total_views = len(C2W_all)
        self.used_view_indices = select_view_indices(
            total_views=self.source_total_views,
            max_views=self.max_views,
            view_step=self.view_step,
            include_view_indices=self.include_view_indices,
            exclude_view_indices=self.exclude_view_indices,
        )
        used_set = set(self.used_view_indices)
        self.hole_view_indices = [idx for idx in range(self.source_total_views) if idx not in used_set]
        self.pose_names = [pose_names[idx] for idx in self.used_view_indices]
        C2W_list = [C2W_all[idx] for idx in self.used_view_indices]

        # --- Load images in the same raw pose order ---
        img_dir = urs_dir / "images"
        images = [img_dir / pose_names[idx] for idx in self.used_view_indices]
        missing = [str(path) for path in images if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing image file for selected pose: {missing[0]}")

        H, W = self.target_res
        def _load_one(p):
            return np.array(
                Image.open(p).convert("L").resize((W, H)),
                dtype=np.float32
            ).reshape(-1) / 255.0

        with ThreadPoolExecutor(max_workers=min(16, len(images))) as pool:
            img_list = list(pool.map(_load_one, images))
        imgs_np = np.stack(img_list)  # [V, H*W]
        self.num_views = len(images)
        logger.info(
            f"  Loaded {self.num_views}/{self.source_total_views} images ({H}x{W}); "
            f"used_raw={self.used_view_indices}"
        )

        self.imgs_gpu = torch.from_numpy(imgs_np).to(device, dtype=torch.float32)
        self.C2W_list = C2W_list

        C2W_np = np.stack(C2W_list).astype(np.float32)  # [V, 4, 4]
        self.C2W_gpu = torch.from_numpy(C2W_np).to(device)

        # --- Build local grid (pixels in camera-local coordinates) ---
        xs = np.linspace(self.fov_x[0], self.fov_x[1], W, dtype=np.float64)
        zs = np.linspace(self.fov_z[0], self.fov_z[1], H, dtype=np.float64)
        grid_x, grid_z = np.meshgrid(xs, zs)
        local_points = np.stack([
            grid_x.reshape(-1),
            np.zeros(H * W),
            grid_z.reshape(-1),
            np.ones(H * W)
        ], axis=1).astype(np.float32)  # [H*W, 4]
        self.local_h_gpu = torch.from_numpy(local_points).to(device)

        # --- Pre-compute ALL world points in float64 (matching original pipeline) ---
        # Original: C2W is float64, local_points promoted to float64 in numpy matmul
        # Then the result is converted to float32 for GPU operations.
        local_f64 = local_points.astype(np.float64)  # [H*W, 4]
        all_world_pts = np.zeros((self.num_views, H * W, 3), dtype=np.float32)
        for vi, C2W in enumerate(C2W_list):
            # C2W is float64 (from np.linalg.inv), local_f64 is float64 -> result is float64
            world_f64 = (C2W @ local_f64.T).T[:, :3]  # [H*W, 3] float64
            all_world_pts[vi] = world_f64.astype(np.float32)  # convert to float32
        self.world_pts_gpu = torch.from_numpy(all_world_pts).to(device)
        logger.info(f"  Pre-computed {self.num_views} x {H*W} world points "
                     f"({all_world_pts.nbytes / 1e6:.1f}MB)")
        del all_world_pts, local_f64

        # --- Compute world bounding box ---
        if bbox is not None and "world_min" in bbox:
            world_min = np.array(bbox["world_min"], dtype=np.float64)
            grid_shape = np.array(bbox["grid_shape"], dtype=np.int64)
        else:
            # Compute from all views
            all_pts = []
            for C2W in C2W_list:
                world = (C2W @ local_points.astype(np.float64).T).T[:, :3]
                all_pts.append(world)
            all_pts = np.concatenate(all_pts, axis=0)
            world_min = all_pts.min(axis=0)
            world_max = all_pts.max(axis=0)
            grid_shape = np.ceil((world_max - world_min) / self.voxel_size).astype(np.int64)
            grid_shape = np.maximum(grid_shape, 1)

        self.world_min_gpu = torch.from_numpy(world_min.astype(np.float32)).to(device)
        self.grid_shape_gpu = torch.from_numpy(grid_shape).to(device, dtype=torch.int64)
        self.grid_shape_np = grid_shape
        self.world_min_np = world_min.astype(np.float64)
        self.total_voxels = int(grid_shape[0] * grid_shape[1] * grid_shape[2])
        logger.info(f"  Grid: {grid_shape.tolist()}, total voxels: {self.total_voxels}")

        # --- Pre-compute offsets ---
        self.offsets_27 = make_neighbor_offsets_27(device)

        # --- Initialize accumulators ---
        self.fused_sum_gpu = torch.zeros((self.total_voxels, 3), device=device, dtype=torch.float32)
        self.weight_sum_gpu = torch.zeros(self.total_voxels, device=device, dtype=torch.float32)

        self.timings["load"] = time.time() - t0
        logger.info(f"  Data loaded in {self.timings['load']:.2f}s")

    @torch.no_grad()
    def _process_single_view(self, view_idx):
        """
        Process a single view using scatter-based fusion.

        For each pixel:
          1. Transform to world coordinates
          2. Find candidate voxels (27 neighbors of floor voxel)
          3. Filter by: bounds, euclidean distance, plane distance
          4. Group by voxel → top-3 by brightness
          5. Compute weights → scatter accumulate
        """
        device = self.device
        H_W = self.world_pts_gpu.shape[1]
        vs = self.voxel_size
        sr = self.search_radius
        alpha = self.decay_alpha
        thick = self.thickness

        C2W = self.C2W_gpu[view_idx]  # [4, 4]

        # 1. Use pre-computed world points (computed in float64, stored as float32)
        world_pts = self.world_pts_gpu[view_idx]  # [H*W, 3]

        # 2. Continuous voxel coordinates
        cont_voxel = (world_pts - self.world_min_gpu) / vs  # [H*W, 3]
        base_voxel = torch.floor(cont_voxel).to(torch.int64)  # [H*W, 3]

        # 3. Expand to 27 neighbors: [H*W, 27, 3]
        neighbor_voxels = base_voxel.unsqueeze(1) + self.offsets_27.unsqueeze(0)

        # 4. Bounds check
        gs = self.grid_shape_gpu  # [3]
        in_bounds = (
            (neighbor_voxels[..., 0] >= 0) & (neighbor_voxels[..., 0] < gs[0]) &
            (neighbor_voxels[..., 1] >= 0) & (neighbor_voxels[..., 1] < gs[1]) &
            (neighbor_voxels[..., 2] >= 0) & (neighbor_voxels[..., 2] < gs[2])
        )  # [H*W, 27]

        # 5. Neighbor voxel centers (only for in-bound voxels)
        # Clamp for safe indexing (out-of-bounds masked later)
        nv_clamped = torch.clamp(neighbor_voxels, min=0)
        nv_clamped[..., 0] = torch.clamp(nv_clamped[..., 0], max=gs[0] - 1)
        nv_clamped[..., 1] = torch.clamp(nv_clamped[..., 1], max=gs[1] - 1)
        nv_clamped[..., 2] = torch.clamp(nv_clamped[..., 2], max=gs[2] - 1)

        neighbor_centers = self.world_min_gpu + (nv_clamped.float() + 0.5) * vs  # [H*W, 27, 3]

        # 6. Euclidean distance from pixel to each neighbor voxel center
        dists = torch.norm(world_pts.unsqueeze(1) - neighbor_centers, dim=2)  # [H*W, 27]

        # 7. Plane distance of neighbor voxel centers
        plane_normal = C2W[:3, 1]       # [3]
        camera_center = C2W[:3, 3]      # [3]
        # Vector from camera center to neighbor center: [H*W, 27, 3]
        delta = neighbor_centers - camera_center
        plane_dist = delta @ plane_normal  # [H*W, 27]

        # 8. Combined validity mask
        valid = in_bounds & (dists <= sr) & (torch.abs(plane_dist) <= thick)  # [H*W, 27]

        # --- Extract valid contributions ---
        valid_flat = valid.reshape(-1)  # [H*W * 27]
        n_valid = valid_flat.sum().item()

        if n_valid == 0:
            return

        # Flat voxel index: i * ny * nz + j * nz + k
        flat_voxel_all = (
            nv_clamped[..., 0] * gs[1] * gs[2] +
            nv_clamped[..., 1] * gs[2] +
            nv_clamped[..., 2]
        )  # [H*W, 27]

        # Pixel index for each of the 27 offsets
        pixel_idx_all = torch.arange(H_W, device=device, dtype=torch.int64
                                     ).unsqueeze(1).expand(-1, 27)  # [H*W, 27]

        # Extract valid entries
        v_voxel = flat_voxel_all.reshape(-1)[valid_flat]      # [N]
        v_dist = dists.reshape(-1)[valid_flat]                 # [N]
        v_pixel = pixel_idx_all.reshape(-1)[valid_flat]        # [N]
        v_brightness = self.imgs_gpu[view_idx][v_pixel]        # [N] (0-1)

        # --- Top-3 per voxel selection ---
        # Two-pass stable sort: first by -brightness, then by voxel.
        # Stability guarantees: within same voxel, brightness order is preserved.
        idx1 = torch.argsort(-v_brightness, stable=True)
        idx2 = torch.argsort(v_voxel[idx1], stable=True)
        sorted_idx = idx1[idx2]

        s_voxel = v_voxel[sorted_idx]
        s_dist = v_dist[sorted_idx]
        s_pixel = v_pixel[sorted_idx]
        s_brightness = v_brightness[sorted_idx]

        # Compute within-group rank
        N = len(s_voxel)
        is_new_group = torch.ones(N, device=device, dtype=torch.bool)
        if N > 1:
            is_new_group[1:] = s_voxel[1:] != s_voxel[:-1]

        # Group start positions
        new_group_pos = is_new_group.nonzero(as_tuple=True)[0]  # [G]
        group_id = torch.cumsum(is_new_group.long(), dim=0) - 1  # [N]
        rank_within_group = torch.arange(N, device=device) - new_group_pos[group_id]

        # Keep top-3 per voxel
        top3_mask = rank_within_group < 3

        # --- Compute weights and accumulate ---
        kept_voxel = s_voxel[top3_mask]
        kept_dist = s_dist[top3_mask]
        kept_pixel = s_pixel[top3_mask]

        weights = (1.0 / (1.0 + kept_dist / sr)) ** alpha

        # Colors: grayscale pixel value * 255 → 3 channels
        pixel_val_255 = self.imgs_gpu[view_idx][kept_pixel] * 255.0  # [K]
        kept_colors = pixel_val_255.unsqueeze(1).expand(-1, 3)  # [K, 3]

        weighted_colors = kept_colors * weights.unsqueeze(1)  # [K, 3]

        # Scatter accumulate
        idx_expand = kept_voxel.unsqueeze(1).expand(-1, 3)  # [K, 3]
        self.fused_sum_gpu.scatter_add_(0, idx_expand, weighted_colors)
        self.weight_sum_gpu.scatter_add_(0, kept_voxel, weights)

        # Clean up
        del world_pts, cont_voxel, base_voxel, neighbor_voxels, nv_clamped
        del neighbor_centers, dists, plane_dist, delta, valid, valid_flat
        del flat_voxel_all, pixel_idx_all, v_voxel, v_dist, v_pixel, v_brightness
        del sorted_idx, s_voxel, s_dist, s_pixel, s_brightness
        del is_new_group, new_group_pos, group_id, rank_within_group, top3_mask
        del kept_voxel, kept_dist, kept_pixel, weights, pixel_val_255
        del kept_colors, weighted_colors, idx_expand

    @torch.no_grad()
    def _process_chunk_vectorized(self, view_indices):
        """
        Process a chunk of views in a FULLY vectorized manner.

        Instead of per-view Python loop, flattens all views into one pass:
        [B, H*W] → [B*H*W] → neighbor expand → filter → sort → top3 → scatter

        This eliminates per-view overhead and maximizes GPU utilization.
        """
        device = self.device
        B = len(view_indices)
        H_W = self.world_pts_gpu.shape[1]
        vs = self.voxel_size
        sr = self.search_radius
        alpha = self.decay_alpha
        thick = self.thickness
        gs = self.grid_shape_gpu

        BHW = B * H_W

        # 1. Flatten world points: [B*H*W, 3]
        world_pts_flat = self.world_pts_gpu[view_indices].reshape(BHW, 3)

        # 2. Base voxel: [B*H*W, 3]
        cont_voxel = (world_pts_flat - self.world_min_gpu) / vs
        base_voxel = torch.floor(cont_voxel).to(torch.int64)
        del cont_voxel

        # 3. 27 neighbors: [B*H*W, 27, 3]
        neighbor_voxels = base_voxel.unsqueeze(1) + self.offsets_27.unsqueeze(0)
        del base_voxel

        # 4. Bounds + clamp in one pass
        in_bounds = (
            (neighbor_voxels[..., 0] >= 0) & (neighbor_voxels[..., 0] < gs[0]) &
            (neighbor_voxels[..., 1] >= 0) & (neighbor_voxels[..., 1] < gs[1]) &
            (neighbor_voxels[..., 2] >= 0) & (neighbor_voxels[..., 2] < gs[2])
        )  # [B*H*W, 27]

        nv = torch.clamp(neighbor_voxels, min=0)
        nv[..., 0] = torch.clamp(nv[..., 0], max=gs[0] - 1)
        nv[..., 1] = torch.clamp(nv[..., 1], max=gs[1] - 1)
        nv[..., 2] = torch.clamp(nv[..., 2], max=gs[2] - 1)
        del neighbor_voxels

        # 5. Centers: [B*H*W, 27, 3]
        neighbor_centers = self.world_min_gpu + (nv.float() + 0.5) * vs

        # 6. Distances: [B*H*W, 27]
        dists = torch.norm(world_pts_flat.unsqueeze(1) - neighbor_centers, dim=2)
        dist_ok = dists <= sr

        # 7. Plane distance check: need per-view C2W
        C2W_batch = self.C2W_gpu[view_indices]  # [B, 4, 4]
        plane_normals = C2W_batch[:, :3, 1]     # [B, 3]
        camera_centers = C2W_batch[:, :3, 3]    # [B, 3]
        # Expand to [B*H*W]: each block of H*W entries shares the same view params
        pn = plane_normals.unsqueeze(1).expand(-1, H_W, -1).reshape(BHW, 3)  # [B*H*W, 3]
        cc = camera_centers.unsqueeze(1).expand(-1, H_W, -1).reshape(BHW, 3)
        delta = neighbor_centers - cc.unsqueeze(1)  # [B*H*W, 27, 3]
        plane_dist = (delta * pn.unsqueeze(1)).sum(dim=2)  # [B*H*W, 27]
        plane_ok = torch.abs(plane_dist) <= thick
        del neighbor_centers, delta, plane_dist, pn, cc, C2W_batch

        # 8. Valid mask
        valid = (in_bounds & dist_ok & plane_ok).reshape(-1)  # [B*H*W*27]
        del in_bounds, dist_ok, plane_ok

        n_valid = valid.sum().item()
        if n_valid == 0:
            del world_pts_flat, nv, dists, valid
            return

        # 9. Extract valid contributions
        flat_voxel = (nv[..., 0] * gs[1] * gs[2] + nv[..., 1] * gs[2] + nv[..., 2]).reshape(-1)
        del nv
        dists_flat = dists.reshape(-1)
        del dists

        v_voxel = flat_voxel[valid]
        v_dist = dists_flat[valid]
        del flat_voxel, dists_flat

        # Pixel index: [B*H*W, 27] → which pixel in the flattened img array
        # For view b, pixel p: img index = b * H_W + (entry_index % H_W)
        # But actually we just need the position within the view to get brightness
        global_pixel = torch.arange(BHW, device=device, dtype=torch.int64
                                    ).unsqueeze(1).expand(-1, 27).reshape(-1)
        v_gpixel = global_pixel[valid]  # global index in [0, B*H*W)
        del global_pixel

        # View index for each valid entry
        v_view = v_gpixel // H_W  # which view in [0, B)
        v_local_pixel = v_gpixel % H_W  # pixel index within view

        # Brightness: get from the correct view's image
        # self.imgs_gpu[view_indices[v_view], v_local_pixel]
        actual_view_idx = view_indices[v_view]
        v_brightness = self.imgs_gpu[actual_view_idx, v_local_pixel]

        # 10. Sort by (voxel, view, -brightness) using 2-pass stable sort
        # Group key = voxel * V_max + view, where V_max > max view index
        V_max = self.num_views
        group_key = v_voxel * V_max + v_view.to(torch.int64)

        # First sort by -brightness (descending)
        idx1 = torch.argsort(-v_brightness, stable=True)
        # Then sort by group_key (preserves brightness order within groups)
        idx2 = torch.argsort(group_key[idx1], stable=True)
        sorted_idx = idx1[idx2]
        del idx1, idx2

        s_voxel = v_voxel[sorted_idx]
        s_dist = v_dist[sorted_idx]
        s_view = v_view[sorted_idx]
        s_local_pixel = v_local_pixel[sorted_idx]
        s_actual_view = actual_view_idx[sorted_idx]
        s_group_key = group_key[sorted_idx]
        del v_voxel, v_dist, v_view, v_local_pixel, v_brightness, actual_view_idx
        del group_key, sorted_idx, v_gpixel, valid

        # 11. Within-group rank (group = same voxel + same view)
        N = len(s_voxel)
        is_new = torch.ones(N, device=device, dtype=torch.bool)
        if N > 1:
            is_new[1:] = s_group_key[1:] != s_group_key[:-1]
        del s_group_key

        ngp = is_new.nonzero(as_tuple=True)[0]
        gid = torch.cumsum(is_new.long(), dim=0) - 1
        rank = torch.arange(N, device=device) - ngp[gid]
        keep = rank < 3
        del is_new, ngp, gid, rank

        # 12. Compute weights and scatter
        kv = s_voxel[keep]
        kd = s_dist[keep]
        kp = s_local_pixel[keep]
        kav = s_actual_view[keep]
        del s_voxel, s_dist, s_view, s_local_pixel, s_actual_view, keep

        weights = (1.0 / (1.0 + kd / sr)) ** alpha
        pixel_vals = self.imgs_gpu[kav, kp] * 255.0
        colors = pixel_vals.unsqueeze(1).expand(-1, 3)
        wc = colors * weights.unsqueeze(1)

        self.fused_sum_gpu.scatter_add_(0, kv.unsqueeze(1).expand(-1, 3), wc)
        self.weight_sum_gpu.scatter_add_(0, kv, weights)

        del kv, kd, kp, kav, weights, pixel_vals, colors, wc, world_pts_flat

    @torch.no_grad()
    def process_all_views(self):
        """Process all views using vectorized chunk processing."""
        t0 = time.time()
        V = self.num_views
        chunk_size = self.view_batch_size

        logger.info(f"  Processing {V} views (chunk={chunk_size}, vectorized)...")

        view_indices_all = torch.arange(V, device=self.device, dtype=torch.int64)

        for start in range(0, V, chunk_size):
            end = min(start + chunk_size, V)
            chunk_indices = view_indices_all[start:end]

            self._process_chunk_vectorized(chunk_indices)

            if (start // chunk_size) % 2 == 0:
                logger.info(f"    Views {start}-{end}/{V} done")

        self.timings["fusion"] = time.time() - t0
        logger.info(f"  Fusion completed in {self.timings['fusion']:.2f}s")

    @torch.no_grad()
    def finalize(self):
        """Normalize accumulators and compute nearest cameras & view dirs."""
        t0 = time.time()
        device = self.device

        # Mask: voxels with weight > 0
        mask = self.weight_sum_gpu > 0
        n_voxels = mask.sum().item()
        logger.info(f"  Active voxels: {n_voxels} / {self.total_voxels}")

        if n_voxels == 0:
            logger.warning("  No voxels with contributions!")
            return None

        # Extract active voxel flat indices
        active_flat = mask.nonzero(as_tuple=True)[0]  # [N]

        # Recover (i, j, k) from flat index
        gs = self.grid_shape_gpu
        nz = gs[2]
        ny_nz = gs[1] * gs[2]
        vi = active_flat // ny_nz
        vj = (active_flat % ny_nz) // nz
        vk = active_flat % nz
        voxel_indices = torch.stack([vi, vj, vk], dim=1)  # [N, 3]

        # Compute world centers
        centers_gpu = self.world_min_gpu + (voxel_indices.float() + 0.5) * self.voxel_size  # [N, 3]

        # Normalize colors
        fused = self.fused_sum_gpu[active_flat]   # [N, 3]
        weights = self.weight_sum_gpu[active_flat] # [N]
        normalized_colors = fused / weights.unsqueeze(1)  # [N, 3] in 0-255
        # Match original: clamp to uint8 then convert to float 0-1
        colors_uint8 = torch.clamp(normalized_colors, 0, 255).to(torch.uint8)
        colors_float = colors_uint8.float() / 255.0  # [N, 3]

        # Compute nearest camera and view directions (GPU batched)
        cam_centers = self.C2W_gpu[:, :3, 3]  # [V, 3]
        raw_view_ids = torch.tensor(self.used_view_indices, device=device, dtype=torch.int64)
        centers_np = centers_gpu.cpu().numpy()
        V = len(cam_centers)

        # Batched nearest camera assignment (avoid OOM for large N)
        BATCH = min(20000, n_voxels)
        nearest_ids = torch.zeros(n_voxels, device=device, dtype=torch.int64)
        view_dirs_gpu = torch.zeros(n_voxels, 3, device=device, dtype=torch.float32)

        for bs in range(0, n_voxels, BATCH):
            be = min(bs + BATCH, n_voxels)
            batch_c = centers_gpu[bs:be]  # [B, 3]
            d = batch_c.unsqueeze(1) - cam_centers.unsqueeze(0)  # [B, V, 3]
            dist2 = (d * d).sum(dim=2)  # [B, V]
            nearest = torch.argmin(dist2, dim=1)  # [B]
            nearest_ids[bs:be] = raw_view_ids[nearest]

            nearest_cam = cam_centers[nearest]  # [B, 3]
            vdir = batch_c - nearest_cam
            vdir = vdir / (torch.norm(vdir, dim=1, keepdim=True) + 1e-12)
            view_dirs_gpu[bs:be] = vdir

        # Move results to CPU
        results = {
            "centers": centers_np.astype(np.float32),
            "colors": colors_float.cpu().numpy().astype(np.float32),
            "pose_ids": nearest_ids.cpu().numpy().astype(np.int32),
            "view_dirs": view_dirs_gpu.cpu().numpy().astype(np.float32),
            "num_voxels": n_voxels,
        }

        self.timings["finalize"] = time.time() - t0
        logger.info(f"  Finalized in {self.timings['finalize']:.2f}s")
        return results

    def save(self, results, suffix=None):
        """Save results in the same format as the original."""
        if results is None:
            return

        sfx = suffix or self.save_suffix
        urs_dir = self.urs_dir

        # Save bbox JSON
        bbox_info = {
            "world_min": self.world_min_np.tolist(),
            "world_max": (self.world_min_np +
                          self.grid_shape_np * self.voxel_size).tolist(),
            "voxel_size": float(self.voxel_size),
            "thickness": float(self.thickness),
            "grid_shape": self.grid_shape_np.tolist(),
            "target_res_hw": list(self.target_res),
            "fov_x": list(self.fov_x),
            "fov_z": list(self.fov_z),
            "num_views_used": int(self.num_views),
            "max_views": int(self.max_views) if self.max_views else -1,
            "view_step": int(self.view_step),
            "source_total_views": int(self.source_total_views),
            "used_view_indices": [int(i) for i in self.used_view_indices],
            "hole_view_indices": [int(i) for i in self.hole_view_indices],
            "fusion_method": "sdw_gpu_fast_scatter",
            "generation_kernel": "fast_scatter_simulation",
            "sdw_search_radius": float(self.search_radius),
            "sdw_decay_alpha": float(self.decay_alpha),
            "gpu_enabled": True,
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
        }

        json_path = urs_dir / f"voxel_bbox_sdw_gpu{sfx}.json"
        with open(json_path, "w") as f:
            json.dump(bbox_info, f, indent=2)

        np.save(urs_dir / f"voxel_centers_sdw_gpu{sfx}.npy", results["centers"])
        np.save(urs_dir / f"voxel_colors_sdw_gpu{sfx}.npy", results["colors"])
        np.save(urs_dir / f"voxel_pose_ids_sdw_gpu{sfx}.npy", results["pose_ids"])
        np.save(urs_dir / f"voxel_view_dirs_sdw_gpu{sfx}.npy", results["view_dirs"])

        logger.info(f"  Saved results with suffix '{sfx}': {results['num_voxels']} voxels")

    def run(self, save=True, suffix=None):
        """Complete pipeline: load → process → finalize → save."""
        t_total = time.time()

        self.load_data()
        self.process_all_views()
        results = self.finalize()

        if save and results is not None:
            self.save(results, suffix=suffix)

        self.timings["total"] = time.time() - t_total
        logger.info(f"  TOTAL: {self.timings['total']:.2f}s "
                     f"(load={self.timings.get('load', 0):.2f}, "
                     f"fusion={self.timings.get('fusion', 0):.2f}, "
                     f"finalize={self.timings.get('finalize', 0):.2f})")

        # Cleanup GPU
        del self.fused_sum_gpu, self.weight_sum_gpu
        del self.imgs_gpu, self.C2W_gpu, self.local_h_gpu, self.world_pts_gpu
        torch.cuda.empty_cache()

        return results


