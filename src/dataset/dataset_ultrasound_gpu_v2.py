"""
DatasetSlicePatch GPU版本 - 生产环境

强制使用GPU生成的数据（大规模使用）

基于以下脚本生成的数据：
  - sdw_trilinear_voxel_batch_gpu_stable.py (GPU加速体素融合)
  - build_blocks_intersection_method_batch_fast.py (GPU加速块生成)

关键特点：
  1. 仅支持GPU版本数据（_sdw_gpu后缀）
  2. 正确使用 num_views_used 而非 max_views
  3. 防御性处理缺失的 block_world_coords
  4. 完整的错误检查和日志

TODO (后续改进方向):
  - [ ] 添加数据预加载和缓存机制
  - [ ] 支持多数据集并行加载
  - [ ] 优化内存使用（动态加载大型块）
  - [ ] 添加数据增强选项
  - [ ] 支持分布式数据加载
"""

import json
import time
import os
import torch
import numpy as np
from pathlib import Path
from collections import OrderedDict
from torch.utils.data import IterableDataset
from PIL import Image
from scipy.spatial.transform import Rotation as R
import torch.nn.functional as F
import random
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
import logging

from .streaming_voxel import StreamingVoxelAccumulator
from .dataset import DatasetCfgCommon
from .pose_noise import (
    build_iid_source_pose_noise,
    transform_directions_by_pose_id,
    transform_points,
    transform_points_by_pose_id,
)
from .view_sampler import ViewSamplerCfg


# ============================================================
# 日志配置
# ============================================================
logger = logging.getLogger(__name__)


@dataclass
class DatasetUltrasoundCfg(DatasetCfgCommon):
    """超声体素数据集配置"""
    name: str
    root: Optional[Path] = None  # 单数据集模式
    roots: Optional[list] = None  # 多数据集模式：数据路径列表
    data_list_file: Optional[Path] = None  # 或从文件读取数据列表
    patch_dir: str = "blocks_sdw_intersection_gpu"
    max_views: Optional[int] = None
    evaluation_target_limit: int = -1
    view_step: Optional[int] = 25
    target_res: list = None
    fixed_view_id: Optional[int] = None
    blocks_method: Optional[str] = None
    mask_ratio: float = 0.0
    mask_type: str = 'random'
    num_views: int = 2  # 每个批次采样的视图数量（支持2,3,4,5等）
    split: str = "train"  # train/val/test
    global_volume_test: bool = False  # 全局体素测试模式（笛卡尔分块）
    view_aligned_volume_test: bool = False  # 视角对齐的全局体积测试模式
    view_aligned_novel_view_test: bool = False  # 仅评估被view_step跳过的新视角
    view_aligned_novel_view_modulo: Optional[int] = None  # 可选：只评估 raw view_id % modulo == remainder
    view_aligned_novel_view_remainder: Optional[int] = None
    multi_view_consistency: bool = False  # 多视角一致性训练模式（v1: 先合并体素再预测）
    multi_view_consistency_v2: bool = False  # 多视角一致性v2（先独立预测再合并高斯）
    consistency_n_views: int = 2  # 一致性训练取多少帧
    consistency_n_views_min: int = 2  # 随机连续帧数下界
    consistency_n_views_mode: str = "fixed"  # "fixed" or "random_range"
    consistency_view_sampling: str = "consecutive"  # MVC取帧策略: "consecutive" 或 "random"
    consistency_target_sampling: str = "sampled"
    gap_target_probability: float = 0.8
    gap_source_radius: int = 3
    gap_source_same_group: bool = False
    consistency_max_padded_blocks_budget: int = 3200  # MVC-v2: keep n_views * padded_blocks under this budget
    compare_single_view_timing: bool = False  # 普通test路径下输出单视角计时汇总（对比实验用）
    norm_key: str = "p95"  # 标准化除数的键名，支持 "p95", "max", "mean", "p50" 等
    dataset_cache_size: int = 2  # worker内最多缓存多少个数据集，避免persistent worker吃满内存
    cache_view_assets: bool = False  # cache deterministic per-view assets in worker memory
    preload_all_view_assets: bool = False  # prewarm all cached view assets for each dataset
    preload_all_datasets_on_worker_start: bool = False  # preload every dataset once per worker before yielding
    source_pose_noise_enable: bool = False
    source_pose_noise_translation_std_mm: float = 0.0
    source_pose_noise_rotation_std_deg: float = 0.0
    source_pose_noise_seed: int = 20260725
    streaming_local_update_test: bool = False
    streaming_window_size: int = 10
    streaming_source_modulo: int = 5
    streaming_source_remainder: int = 0
    streaming_target_modulo: int = 5
    streaming_target_remainder: int = 3
    streaming_max_windows: int = -1
    streaming_eval_targets_per_window: int = 1
    streaming_eval_all_final: bool = False
    streaming_final_target_limit: int = -1
    streaming_block_chunk_size: int = 512
    streaming_view_batch_size: int = 4
    streaming_block_expansion: float = 0.01
    streaming_generation_device: str = "cuda"
    streaming_update_mode: str = "local"
    streaming_source_image_order: str = "pose"
    streaming_source_resize: str = "bilinear"
    streaming_fusion_res: Optional[list] = None
    streaming_projection_mode: str = "runtime_f32"
    streaming_quantize_uint8: bool = False
    cartesian_novel_volume_test: bool = False  # 笛卡尔分块建全局场景，再评估跳过的新视角
    novel_view_modulo: Optional[int] = None  # 新视角抽样：view_id % modulo == remainder
    novel_view_remainder: Optional[int] = None
    test_max_novel_views: Optional[int] = None  # 测试时最多评估多少个novel views；None/<=0表示全量
    cartesian_chunk_size: int = 300  # 笛卡尔全局体素每次送入encoder的block数


@dataclass
class DatasetUltrasoundCfgWrapper:
    """统一数据集接口包装"""
    ultrasound: DatasetUltrasoundCfg


# ============================================================
# 主类：DatasetSlicePatch_GPU_v2
# ============================================================

class DatasetSlicePatch_GPU_v2(IterableDataset):
    """
    超声体素数据集 - GPU版本（生产环境）
    
    支持单数据集或多数据集模式：
    - 单数据集：cfg.root 指定单个数据目录
    - 多数据集：cfg.roots 指定数据列表，或 cfg.data_list_file 指定文件
    
    强制使用GPU生成的数据格式（_sdw_gpu后缀）
    
    属性:
        num_views_used (int): 实际保存的视图数量
        view_step (int): 视图采样步长
        voxel_grid (torch.Tensor): 稠密体素网格 [nx, ny, nz, 4]
    """

    def __init__(
        self,
        cfg: DatasetUltrasoundCfg,
        stage: str,
        view_sampler,
    ):
        super().__init__()
        self.cfg = cfg
        self.target_res = cfg.target_res
        self.stage = stage
        
        # MAE掩盖配置
        self.mask_ratio = cfg.mask_ratio
        self.mask_type = cfg.mask_type
        
        # 标准化配置
        self.norm_key = getattr(cfg, "norm_key", "p95")
        self.cache_view_assets = bool(getattr(cfg, "cache_view_assets", False))
        self.preload_all_view_assets = bool(getattr(cfg, "preload_all_view_assets", False))
        self.preload_all_datasets_on_worker_start = bool(
            getattr(cfg, "preload_all_datasets_on_worker_start", False)
        )
        self.streaming_local_update_test = bool(getattr(cfg, "streaming_local_update_test", False))
        target_sampling = str(cfg.consistency_target_sampling).lower()
        if target_sampling not in {"sampled", "raw_interval_random", "gap_aware_hole"}:
            raise ValueError(f"Unknown consistency_target_sampling: {target_sampling}")
        if target_sampling == "gap_aware_hole" and not cfg.multi_view_consistency_v2:
            raise ValueError("gap_aware_hole requires multi_view_consistency_v2")
        if not 0.0 <= cfg.gap_target_probability <= 1.0:
            raise ValueError("gap_target_probability must be in [0, 1]")
        self._all_datasets_preloaded = False
        
        logger.info(
            f"[Dataset-v2] Initializing: {cfg.name} "
            f"(stage={stage}, pid={os.getpid()}, obj_id={id(self)})"
        )
        logger.info(f"[Dataset-v2] Data version: GPU (forced GPU data only)")
        logger.info(f"[Dataset-v2] Normalization key: {self.norm_key}")
        logger.info(
            f"[Dataset-v2] View asset cache: enabled={self.cache_view_assets}, "
            f"preload_all_view_assets={self.preload_all_view_assets}, "
            f"preload_all_datasets_on_worker_start={self.preload_all_datasets_on_worker_start}"
        )
        
        # ==========================================
        # 第1步：确定数据模式（单数据集 vs 多数据集）
        # ==========================================
        self.data_roots = self._load_data_roots(cfg)
        self.is_multi_dataset = len(self.data_roots) > 1
        
        if self.is_multi_dataset:
            logger.info(f"[Dataset-v2] Multi-dataset mode: {len(self.data_roots)} datasets")
            for i, root in enumerate(self.data_roots):
                logger.info(f"  [{i}] {root}")
        else:
            logger.info(f"[Dataset-v2] Single dataset mode: {self.data_roots[0]}")
        
        # ==========================================
        # 第2步：设置GPU版本文件后缀和目录
        # ==========================================
        self.voxel_suffix = "_sdw_gpu"
        self.blocks_dir_name = "blocks_sdw_intersection_gpu"
        self.block_suffix = "_sdw_intersection_gpu"
        self.is_gpu_version = True
        
        # ==========================================
        # 第3步：缓存系统（延迟加载）
        # ==========================================
        self._dataset_cache = OrderedDict()  # {root: dataset_meta}
        self._normalization_cache = {}  # {parent_dir: json_dict or None}
        
        # ==========================================
        # 第4步：初始化第一个数据集以获取公共参数
        # ==========================================
        self._init_first_dataset()
        
        logger.info(f"[Dataset-v2] Initialization complete (GPU version, multi={self.is_multi_dataset})")
    
    def _load_data_roots(self, cfg) -> list:
        """加载数据根目录列表"""
        roots = []
        
        # 优先使用 roots 列表
        if cfg.roots is not None and len(cfg.roots) > 0:
            roots = [Path(r) for r in cfg.roots]
        # 其次从文件读取
        elif cfg.data_list_file is not None:
            list_file = Path(cfg.data_list_file)
            print(f"[Dataset-v2] Loading data roots from list file: {list_file}")
            split = getattr(cfg, "split", None)
            if split:
                split_file = list_file.parent / f"{split}.txt"
                if split_file.exists():
                    list_file = split_file
            if not list_file.exists():
                raise FileNotFoundError(f"Data list file not found: {list_file}")
            with open(list_file) as f:
                roots = [
                    Path(line.strip())
                    for line in f
                    if line.strip() and not line.lstrip().startswith("#")
                ]
            logger.info(f"[Dataset-v2] Loaded {len(roots)} datasets from {list_file}")
        # 最后使用单数据集 root
        elif cfg.root is not None:
            roots = [Path(cfg.root)]
        else:
            raise ValueError("Must specify cfg.root, cfg.roots, or cfg.data_list_file")
        
        return roots
    
    def _init_first_dataset(self):
        """初始化第一个数据集获取共享参数"""
        first_root = self.data_roots[0]
        logger.debug(f"[Dataset-v2] Initializing first dataset: {first_root}")
        
        # 加载 BBox（用于获取 voxel_size, world_min, grid_shape）
        bbox_file = first_root / "voxel_bbox_sdw_gpu.json"
        if not bbox_file.exists():
            raise FileNotFoundError(f"BBox file not found: {bbox_file}")
        
        with open(bbox_file) as f:
            self.bbox = json.load(f)
        
        # 相机内参（所有数据集共享，因为同一设备）
        self.K = self._load_intrinsics_from_root(first_root)
        self.near = torch.tensor([0.1], dtype=torch.float32)
        self.far = torch.tensor([100.0], dtype=torch.float32)
        
        logger.debug(f"[Dataset-v2] Shared camera parameters loaded from {first_root.name}")

    # =========================================================
    # 文件管理
    # =========================================================
    
    def _find_bbox_file(self, root: Path) -> Path:
        """查找BBox文件"""
        bbox_file = root / "voxel_bbox_sdw_gpu.json"
        if not bbox_file.exists():
            raise FileNotFoundError(f"BBox file not found: {bbox_file}")
        return bbox_file
    
    def _load_bbox(self, bbox_file: Path) -> Dict[str, Any]:
        """加载BBox JSON配置"""
        try:
            with open(bbox_file) as f:
                bbox = json.load(f)
            
            # 验证必需的字段
            required_fields = ["world_min", "voxel_size", "grid_shape"]
            missing = [f for f in required_fields if f not in bbox]
            if missing:
                raise ValueError(f"BBox missing required fields: {missing}")
            
            return bbox
        except json.JSONDecodeError as e:
            raise ValueError(f"BBox JSON parse error: {e}")
    
    def _verify_patch_dir(self, patch_dir: Path):
        """验证块目录是否存在"""
        if not patch_dir.exists():
            raise FileNotFoundError(f"Patch directory not found: {patch_dir}")
        
        # 检查是否有块文件
        json_files = list(patch_dir.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"Patch directory is empty: {patch_dir}")
        
        logger.debug(f"Found {len(json_files)} JSON files in {patch_dir.name}")
    
    def _load_dataset_meta(self, root: Path) -> Dict[str, Any]:
        """延迟加载单个数据集的元数据（仅在需要时调用）"""
        if root in self._dataset_cache:
            self._dataset_cache.move_to_end(root)
            return self._dataset_cache[root]
        
        logger.debug(f"[Dataset-v2] Loading dataset metadata: {root}")
        
        # 加载体素数据（NPY文件）
        voxel_centers = np.load(root / f"voxel_centers{self.voxel_suffix}.npy")
        voxel_colors = np.load(root / f"voxel_colors{self.voxel_suffix}.npy")
        voxel_pose_ids = np.load(root / f"voxel_pose_ids{self.voxel_suffix}.npy")
        voxel_dirs = np.load(root / f"voxel_view_dirs{self.voxel_suffix}.npy")
        
        # 加载所有姿态，并用 pose 文件里的 image name 对齐图片顺序。
        # 普通 sorted() 是字典序，会把 999.png 放到 3253.png 后面，导致
        # meta["images_all"][view_id] 与 meta["C2W_all"][view_id] 错配。
        C2W_all_f64, pose_image_names = self._load_poses_and_image_names_full(root, dtype=torch.float64)
        C2W_all = C2W_all_f64.float()
        images_all = self._load_images_aligned_to_poses(root, pose_image_names)
        
        # 加载 BBox
        bbox_file = self._find_bbox_file(root)
        bbox = self._load_bbox(bbox_file)
        
        # 提取视图参数
        num_views_used = bbox.get("num_views_used", None)
        view_step = bbox.get("view_step", None)
        
        # 防御性处理：如果num_views_used缺失，根据实际图片数量计算
        # if num_views_used is None or view_step is None:
        #     if view_step is None:
        #         view_step = self.cfg.view_step if self.cfg.view_step else 25
        #     num_views_used = len([i for i in range(0, len(images_all), view_step)])
        #     logger.warning(
        #         f"[Dataset-v2] {root.name}: num_views_used or view_step missing in bbox, "
        #         f"calculated num_views_used={num_views_used}, view_step={view_step}"
        #     )
        
        # Simulation hold-out scenes record the exact source subset.  Respect it
        # so cache replay does not mistake held-out novel targets for sources
        # and attempt to load patch files that intentionally do not exist.
        used_view_indices = bbox.get("used_view_indices")
        if isinstance(used_view_indices, list) and used_view_indices:
            view_ids = [
                int(i)
                for i in used_view_indices
                if 0 <= int(i) < len(images_all)
            ]
            num_views_used = len(view_ids)
        else:
            if num_views_used is None or view_step is None:
                if view_step is None:
                    view_step = self.cfg.view_step if self.cfg.view_step else 25
                num_views_used = len(range(0, len(images_all), view_step))
            view_ids = [
                i * view_step
                for i in range(num_views_used)
                if i * view_step < len(images_all)
            ]
        
        if not view_ids:
            raise ValueError(f"No valid view IDs found in {root}")

        pose_noise = build_iid_source_pose_noise(
            C2W_all,
            view_ids,
            translation_std_mm=float(
                getattr(self.cfg, "source_pose_noise_translation_std_mm", 0.0)
            ),
            rotation_std_deg=float(
                getattr(self.cfg, "source_pose_noise_rotation_std_deg", 0.0)
            ),
            seed=int(getattr(self.cfg, "source_pose_noise_seed", 20260725)),
            dataset_key=root.name,
        )
        pose_noise_enabled = bool(
            getattr(self.cfg, "source_pose_noise_enable", False)
            and pose_noise.metadata["enabled"]
        )
        if pose_noise_enabled:
            voxel_centers_for_grid = transform_points_by_pose_id(
                voxel_centers,
                voxel_pose_ids,
                pose_noise.world_deltas,
            )
            voxel_dirs_for_grid = transform_directions_by_pose_id(
                voxel_dirs,
                voxel_pose_ids,
                pose_noise.world_deltas,
            )
            logger.info(
                f"[POSE-NOISE] {root.name}: rebuilding source representation, "
                f"translation_std={pose_noise.metadata['translation_std_mm_per_axis']:.3f}mm, "
                f"rotation_std={pose_noise.metadata['rotation_std_deg_per_axis']:.3f}deg, "
                f"realized_translation_rms={pose_noise.metadata['realized_translation_rms_mm']:.3f}mm, "
                f"realized_rotation_rms={pose_noise.metadata['realized_rotation_rms_deg']:.3f}deg"
            )
        else:
            voxel_centers_for_grid = voxel_centers
            voxel_dirs_for_grid = voxel_dirs
        
        # 构建稠密体素网格
        voxel_grid = self._build_voxel_grid(
            voxel_centers_for_grid, voxel_colors, voxel_dirs_for_grid,
            bbox["voxel_size"], bbox["world_min"], bbox["grid_shape"]
        )
        del voxel_centers_for_grid
        del voxel_dirs_for_grid
        
        # 标准化（仅灰度通道，即 channel 0）
        norm_value = self._load_normalization_stats(root)
        if norm_value is not None:
            voxel_grid[..., 0] = voxel_grid[..., 0] / norm_value
            logger.info(f"[Dataset-v2] {root.name}: applied {self.norm_key}={norm_value:.4f} normalization to voxel_grid")
        
        # 加载该数据集的相机内参（每个数据集可能不同）
        K_dataset = self._load_intrinsics_from_root(root)
        
        # 块目录
        patch_dir = root / self.blocks_dir_name
        self._verify_patch_dir(patch_dir)
        
        # 缓存数据（包含bbox信息以供后续使用）
        meta = {
            "root": root,
            "voxel_centers": voxel_centers,
            "voxel_colors": voxel_colors,
            "voxel_pose_ids": voxel_pose_ids,
            "voxel_dirs": voxel_dirs,
            "images_all": images_all,
            "pose_image_names": pose_image_names,
            "view_ids": view_ids,
            "num_views_used": num_views_used,
            "view_step": view_step,
            "voxel_grid": voxel_grid,
            "C2W_all": C2W_all,
            "C2W_all_f64": C2W_all_f64,
            "C2W_noisy": pose_noise.noisy_c2w if pose_noise_enabled else C2W_all,
            "source_pose_world_deltas": (
                pose_noise.world_deltas
                if pose_noise_enabled
                else np.broadcast_to(
                    np.eye(4, dtype=np.float64),
                    (len(C2W_all), 4, 4),
                ).copy()
            ),
            "source_pose_noise": {
                **pose_noise.metadata,
                "enabled": pose_noise_enabled,
            },
            "patch_dir": patch_dir,
            "N": len(view_ids),  # 可用视图数
            # 数据集特定的bbox参数（重要！不同数据集可能不同）
            "bbox": bbox,
            "voxel_size": bbox["voxel_size"],
            "world_min": np.array(bbox["world_min"]),
            "grid_shape": bbox["grid_shape"],
            # 数据集特定的相机内参
            "K": K_dataset,
            # 预转换为Tensor以便输出时使用
            "world_min_t": torch.tensor(bbox["world_min"], dtype=torch.float32),
            "voxel_size_t": torch.tensor(bbox["voxel_size"], dtype=torch.float32),
            # 标准化系数
            "norm_value": norm_value,
            # per-view deterministic caches
            "view_block_cache": {},
            "target_image_cache": {},
            "context_image_cache": {},
            "_slice_local_homogeneous_points": None,
            "_gray_voxel_grid_np": voxel_grid[..., 0].numpy(),
            "_all_view_assets_preloaded": False,
        }
        
        self._dataset_cache[root] = meta
        self._dataset_cache.move_to_end(root)
        cache_limit = self._get_effective_dataset_cache_limit()
        while len(self._dataset_cache) > cache_limit:
            evicted_root, _ = self._dataset_cache.popitem(last=False)
            logger.info(
                f"[Dataset-v2] Evicted cached dataset to bound RAM: {evicted_root.name} "
                f"(cache_size={cache_limit})"
            )
        logger.debug(f"[Dataset-v2] Dataset cached: {root.name} (N={meta['N']} views)")

        if self.preload_all_view_assets:
            self._prewarm_dataset_view_assets(meta)
        
        return meta

    def _get_effective_dataset_cache_limit(self) -> int:
        cache_limit = max(1, int(getattr(self.cfg, "dataset_cache_size", 2)))
        if self.preload_all_datasets_on_worker_start:
            cache_limit = max(cache_limit, len(self.data_roots))
        return cache_limit

    def _get_target_image(self, meta: Dict[str, Any], view_id: int) -> torch.Tensor:
        if self.cache_view_assets and view_id in meta["target_image_cache"]:
            return meta["target_image_cache"][view_id]

        img = self._load_img(meta["images_all"][view_id])
        norm_value = meta.get("norm_value", None)
        if norm_value is not None:
            img = img / norm_value

        if self.cache_view_assets:
            meta["target_image_cache"][view_id] = img
        return img

    def _get_view_block_assets(self, meta: Dict[str, Any], view_id: int) -> Dict[str, torch.Tensor]:
        if self.cache_view_assets and view_id in meta["view_block_cache"]:
            return meta["view_block_cache"][view_id]

        centers, coords, patch_w = self._load_patch(
            view_id, meta["patch_dir"], meta["world_min"]
        )
        vox = self._gather_patch_voxels(
            centers, patch_w, meta["voxel_grid"],
            meta["voxel_size"], meta["world_min"]
        )
        block_indices = np.floor(
            (centers - meta["world_min"]) / meta["voxel_size"] / 8
        ).astype(np.int64)

        asset = {
            "centers_t": torch.tensor(centers, dtype=torch.float32),
            "coords_t": torch.tensor(coords, dtype=torch.float32),
            "voxels": vox,
            "block_keys_t": torch.tensor(block_indices, dtype=torch.long),
        }
        if self.cache_view_assets:
            meta["view_block_cache"][view_id] = asset
        return asset

    def _prewarm_dataset_view_assets(self, meta: Dict[str, Any]) -> None:
        if meta.get("_all_view_assets_preloaded", False):
            return

        root_name = meta["root"].name
        sampled_view_ids = list(meta["view_ids"])
        raw_total_views = min(len(meta["images_all"]), int(meta["C2W_all"].shape[0]))
        logger.info(
            f"[Dataset-v2] Prewarming view assets for {root_name}: "
            f"sampled_views={len(sampled_view_ids)}, raw_target_views={raw_total_views}"
        )

        for idx, view_id in enumerate(sampled_view_ids, start=1):
            self._get_view_block_assets(meta, view_id)
            self._get_context_image(meta, view_id)
            self._get_target_image(meta, view_id)
            if idx % 16 == 0 or idx == len(sampled_view_ids):
                logger.info(
                    f"[Dataset-v2] Prewarmed sampled view assets for {root_name}: "
                    f"{idx}/{len(sampled_view_ids)}"
                )

        if raw_total_views > 0:
            for idx, view_id in enumerate(range(raw_total_views), start=1):
                self._get_target_image(meta, view_id)
                if idx % 32 == 0 or idx == raw_total_views:
                    logger.info(
                        f"[Dataset-v2] Prewarmed target images for {root_name}: "
                        f"{idx}/{raw_total_views}"
                    )

        meta["_all_view_assets_preloaded"] = True

    def _preload_all_datasets_once(self) -> None:
        if self._all_datasets_preloaded:
            return

        self._all_datasets_preloaded = True
        total = len(self.data_roots)
        logger.info(
            f"[Dataset-v2] Preloading all datasets on worker start: "
            f"count={total}, stage={self.stage}, pid={os.getpid()}, obj_id={id(self)}"
        )
        for idx, root in enumerate(self.data_roots, start=1):
            self._load_dataset_meta(root)
            if idx % 8 == 0 or idx == total:
                logger.info(
                    f"[Dataset-v2] Preloaded datasets: {idx}/{total} "
                    f"(stage={self.stage}, pid={os.getpid()})"
                )
    
    def _load_normalization_stats(self, root: Path) -> Optional[float]:
        """加载标准化系数
        
        根据 self.norm_key 从对应 JSON 文件中读取该患者的标准化值。
        支持的 norm_key: "p95", "max", "mean", "p50" 等。
        
        查找顺序:
          1. normalization.json（包含 p50, p95, mean, max）
          2. normalization_max.json（仅包含 max，作为 max 的备选）
        
        缓存 JSON 以避免重复 IO。
        
        Returns:
            标准化值（float），若文件缺失或患者不存在则返回 None
        """
        norm_key = self.norm_key
        parent_key = str(root.parent)
        
        if parent_key not in self._normalization_cache:
            cache = {}
            logger.info(
                f"[Dataset-v2] Normalization cache miss: parent={root.parent} "
                f"(stage={self.stage}, pid={os.getpid()}, obj_id={id(self)})"
            )
            # 加载 normalization.json（p50, p95, mean, max）
            norm_file = root.parent / "normalization.json"
            if norm_file.exists():
                with open(norm_file) as f:
                    cache["normalization"] = json.load(f)
                logger.info(f"[Dataset-v2] Loaded normalization.json from {norm_file}")
            # 加载 normalization_max.json（max 的备选来源）
            norm_max_file = root.parent / "normalization_max.json"
            if norm_max_file.exists():
                with open(norm_max_file) as f:
                    cache["normalization_max"] = json.load(f)
                logger.info(f"[Dataset-v2] Loaded normalization_max.json from {norm_max_file}")
            
            self._normalization_cache[parent_key] = cache if cache else None
        
        cache = self._normalization_cache[parent_key]
        if cache is None:
            logger.warning(f"[Dataset-v2] No normalization JSON found under {root.parent}, skipping normalization")
            return None
        
        patient_key = root.name
        
        # 优先从 normalization.json 读取
        main_stats = cache.get("normalization", {})
        if patient_key in main_stats:
            value = main_stats[patient_key].get(norm_key, None)
            if value is not None and value > 0:
                return float(value)
        
        # norm_key=="max" 时，备选从 normalization_max.json 读取
        if norm_key == "max":
            max_stats = cache.get("normalization_max", {})
            if patient_key in max_stats:
                value = max_stats[patient_key].get("max", None)
                if value is not None and value > 0:
                    return float(value)
        
        logger.warning(
            f"[Dataset-v2] Patient '{patient_key}': norm_key='{norm_key}' not found or invalid, "
            f"skipping normalization"
        )
        return None

    def _load_intrinsics_from_root(self, root: Path) -> torch.Tensor:
        """从COLMAP加载相机内参"""
        cam_file = root / "sparse/0/cameras.txt"
        
        if not cam_file.exists():
            logger.warning(f"Camera intrinsics file not found in {root}, using default values")
            h, w = self.target_res
            fx = fy = max(h, w) * 1.2
            cx = w / 2.0
            cy = h / 2.0
        else:
            with cam_file.open("r") as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    elems = line.split()
                    fx, fy, cx, cy = map(float, elems[4:8])
                    break
        
        K = torch.tensor([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=torch.float32)
        
        return K

    # =========================================================
    # 数据加载
    # =========================================================
    
    def _load_voxel_data(self, root: Path):
        """加载体素数据（NPY文件）"""
        try:
            voxel_centers = np.load(root / f"voxel_centers{self.voxel_suffix}.npy")
            voxel_colors = np.load(root / f"voxel_colors{self.voxel_suffix}.npy")
            voxel_pose_ids = np.load(root / f"voxel_pose_ids{self.voxel_suffix}.npy")
            voxel_dirs = np.load(root / f"voxel_view_dirs{self.voxel_suffix}.npy")
            
            return voxel_centers, voxel_colors, voxel_pose_ids, voxel_dirs
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Voxel files not found in {root}. Suffix: {self.voxel_suffix}\n"
                f"Error: {e}"
            )
    
    def _build_voxel_grid(
        self, voxel_centers: np.ndarray, voxel_colors: np.ndarray,
        voxel_dirs: np.ndarray, voxel_size: float, world_min: np.ndarray,
        grid_shape: tuple
    ) -> torch.Tensor:
        """构建稠密体素网格（向量化版本）"""
        nx, ny, nz = grid_shape
        dim = 4  # [gray, dir_x, dir_y, dir_z]
        
        voxel_grid = torch.zeros(nx, ny, nz, dim, dtype=torch.float32)
        
        # 计算体素索引
        voxel_index = np.floor(
            (voxel_centers - world_min) / voxel_size
        ).astype(np.int64)
        
        # 向量化特征计算（一次性计算所有特征）
        voxel_feats = self._voxel_feat_batch(voxel_colors, voxel_dirs)  # [N, 4]
        
        # 边界检查 - 向量化
        x, y, z = voxel_index[:, 0], voxel_index[:, 1], voxel_index[:, 2]
        valid_mask = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
        
        # 只对有效体素赋值。stride=5 数据的稀疏体素数可到百万级，逐体素
        # Python for-loop 会把首个 batch 拖到分钟级；这里改成一次性索引写入。
        if np.any(valid_mask):
            voxel_grid[
                torch.from_numpy(x[valid_mask]).long(),
                torch.from_numpy(y[valid_mask]).long(),
                torch.from_numpy(z[valid_mask]).long(),
            ] = torch.from_numpy(voxel_feats[valid_mask]).to(dtype=torch.float32)
        
        return voxel_grid
    
    def _build_dense_voxel_grid(self):
        """（已弃用）使用 _build_voxel_grid 代替"""
        pass
    
    def _load_images_and_poses(self):
        """（已弃用）使用 _load_dataset_meta 代替（延迟加载）"""
        pass
    
    def _load_images_aligned_to_poses(self, root: Path, pose_image_names: list[str]) -> list[Path]:
        """Load images in the exact order used by the pose file."""
        image_dir = root / "images"
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")

        image_paths = list(image_dir.glob("*.png"))
        if not image_paths:
            raise FileNotFoundError(f"Image directory is empty: {image_dir}")

        image_by_name = {p.name: p for p in image_paths}
        missing = [name for name in pose_image_names if name not in image_by_name]
        if missing:
            preview = ", ".join(missing[:5])
            raise FileNotFoundError(
                f"Pose/image mismatch in {root}: missing images for pose entries "
                f"{preview}{'...' if len(missing) > 5 else ''}"
            )

        images_all = [image_by_name[name] for name in pose_image_names]
        if len(image_paths) != len(images_all):
            extras = sorted(
                set(image_by_name) - set(pose_image_names),
                key=self._image_name_sort_key,
            )
            preview = ", ".join(extras[:5])
            logger.warning(
                f"[Dataset-v2] {root.name}: {len(extras)} images are not referenced "
                f"by poses and will be ignored: {preview}"
                f"{'...' if len(extras) > 5 else ''}"
            )

        return images_all

    @staticmethod
    def _image_name_sort_key(name: str) -> Tuple[int, Any]:
        stem = Path(name).stem
        try:
            return 0, int(stem)
        except ValueError:
            return 1, name

    def _load_poses_full(self, root: Path) -> torch.Tensor:
        """加载所有相机姿态"""
        poses, _ = self._load_poses_and_image_names_full(root)
        return poses

    def _load_poses_and_image_names_full(
        self, root: Path, dtype: torch.dtype = torch.float32
    ) -> Tuple[torch.Tensor, list[str]]:
        """加载所有相机姿态及其对应图片名。"""
        pose_file = root / "sparse/0/images_p.txt"
        
        if not pose_file.exists():
            raise FileNotFoundError(f"Pose file not found: {pose_file}")
        
        C2W_list = []
        image_names = []
        
        with open(pose_file) as f:
            lines = [l.strip() for l in f.readlines()]
        
        i = 0
        while i < len(lines):
            if lines[i].startswith("#") or len(lines[i]) == 0:
                i += 1
                continue
            
            e = lines[i].split()
            qw, qx, qy, qz = map(float, e[1:5])
            tx, ty, tz = map(float, e[5:8])
            image_names.append(e[-1])
            
            Rw2c = R.from_quat([qx, qy, qz, qw]).as_matrix()
            W2C = np.eye(4)
            W2C[:3, :3] = Rw2c
            W2C[:3, 3] = [tx, ty, tz]
            
            C2W_list.append(np.linalg.inv(W2C))
            i += 2
        
        if not C2W_list:
            raise ValueError(f"No poses found in {pose_file}")

        return torch.tensor(np.stack(C2W_list), dtype=dtype), image_names
    
    def _load_intrinsics(self) -> torch.Tensor:
        """（已弃用）使用 _load_intrinsics_from_root 代替"""
        return self.K

    # =========================================================
    # 特征提取
    # =========================================================
    
    def _voxel_feat(self, col: np.ndarray, dr: np.ndarray) -> np.ndarray:
        """提取单个体素特征 [gray, dir_x, dir_y, dir_z]（RGB转灰度）"""
        col = np.asarray(col)
        dr = np.asarray(dr)
        
        # RGB转灰度 (生成脚本输出RGB，这里转为灰度以适配模型)
        if col.ndim == 0:
            gray = float(col)
        elif col.ndim == 1 and col.shape[0] >= 3:
            # 从RGB转灰度
            r, g, b = col[:3]
            # 标准BT.601灰度公式
            if (r + g + b) > 1.5:
                # 值范围[0, 255]
                gray = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
            else:
                # 值范围[0, 1]
                gray = 0.2126 * r + 0.7152 * g + 0.0722 * b
        else:
            # 其他格式 -> 取平均
            gray = float(col.mean())
        
        # 方向向量
        if dr.ndim == 1 and dr.shape[0] >= 3:
            v = dr[:3].astype(np.float32)
        else:
            v = np.zeros(3, dtype=np.float32)
        
        n = np.linalg.norm(v)
        if n > 1e-6:
            v = v / n
        
        return np.concatenate([[gray], v]).astype(np.float32)  # [4] = gray+方向
    
    def _voxel_feat_batch(self, voxel_colors: np.ndarray, voxel_dirs: np.ndarray) -> np.ndarray:
        """
        批量提取体素特征（向量化）[N, 4]
        生成脚本输出RGB颜色，这里转为灰度以适配模型:
        - 第1维: 灰度值 (RGB->灰度)
        - 后3维: 归一化方向向量
        """
        N = len(voxel_colors)
        feats = np.zeros((N, 4), dtype=np.float32)
        
        # 批量RGB转灰度
        colors = np.asarray(voxel_colors)
        if colors.ndim == 1:
            # 单个值
            gray = colors.astype(np.float32)
            if gray.max() > 1.5:
                gray = gray / 255.0
            feats[:, 0] = gray
        elif colors.ndim == 2 and colors.shape[1] >= 3:
            # RGB颜色 [N, 3] -> 灰度
            colors_norm = colors.astype(np.float32)
            if colors_norm.max() > 1.5:
                colors_norm = colors_norm / 255.0
            # 标准BT.601灰度公式
            feats[:, 0] = 0.2126 * colors_norm[:, 0] + 0.7152 * colors_norm[:, 1] + 0.0722 * colors_norm[:, 2]
        else:
            # 其他格式 -> 取平均值作为灰度
            gray = colors.mean(axis=1).astype(np.float32) if colors.ndim > 1 else colors.astype(np.float32)
            if gray.max() > 1.5:
                gray = gray / 255.0
            feats[:, 0] = gray
        
        # 批量处理方向向量
        dirs = np.asarray(voxel_dirs)
        if dirs.ndim == 2 and dirs.shape[1] >= 3:
            v = dirs[:, :3].astype(np.float32)  # [N, 3]
        else:
            v = np.zeros((N, 3), dtype=np.float32)
        
        # 批量归一化
        norms = np.linalg.norm(v, axis=1, keepdims=True)  # [N, 1]
        mask = norms[:, 0] > 1e-6
        v[mask] = v[mask] / norms[mask]
        v[~mask] = 0.0
        
        feats[:, 1:4] = v
        
        return feats
    
    def _load_img(self, path: Path) -> torch.Tensor:
        """加载并调整图像大小"""
        img = Image.open(path).convert("L")
        img = torch.from_numpy(np.array(img)).float() / 255.
        img = img.unsqueeze(0)
        img = F.interpolate(
            img.unsqueeze(0), self.target_res,
            mode="bilinear", align_corners=False
        )[0]
        return img

    # =========================================================
    # 块数据处理
    # =========================================================
    
    def _load_patch(self, view_id: int, patch_dir: Path, world_min: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        """加载块数据（需要world_min参数以正确重建坐标）"""
        patch_file = patch_dir / f"{view_id:06d}{self.block_suffix}.json"
        
        if not patch_file.exists():
            raise FileNotFoundError(
                f"Patch file not found: {patch_file}\n"
                f"view_id={view_id}, suffix={self.block_suffix}"
            )
        
        try:
            with open(patch_file) as f:
                rec = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Patch JSON parse error {patch_file}: {e}")
        
        # block centers
        patch_w = rec.get("block_size",None)
        if "block_centers_world" in rec:
            centers = np.array(rec["block_centers_world"], dtype=np.float32)
        elif "block_indices" in rec:
            block_indices = np.array(rec["block_indices"], dtype=np.int64)
            voxel_size = float(rec.get("voxel_size", None))
            block_size = float(rec.get("block_size",None))
            centers = self._centers_from_block_indices(block_indices, voxel_size, block_size, world_min)
        else:
            raise ValueError(f"Missing block_centers_world and block_indices in {patch_file}")
        
        # 处理可能缺失的block_world_coords（GPU版本优化）
        if "block_world_coords" in rec:
            coords = np.array(rec["block_world_coords"])  # [P, 8, 8, 8, 3]
        elif "block_indices" in rec:
            block_indices = np.array(rec["block_indices"], dtype=np.int64)
            voxel_size = float(rec.get("voxel_size", None))
            block_size = float(rec.get("block_size", None))
            coords = self._coords_from_block_indices(block_indices, voxel_size, block_size, world_min)
        elif "block_centers_world" in rec:
            centers_world = np.array(rec["block_centers_world"], dtype=np.float32)
            voxel_size = float(rec.get("voxel_size", None))
            block_size = float(rec.get("block_size", None))
            coords = self._coords_from_block_centers(centers_world, voxel_size, block_size)
        else:
            raise ValueError(f"Missing block_world_coords, block_indices, block_centers_world in {patch_file}")
        
        return centers, coords, patch_w

    def _coords_from_block_indices(
        self, block_indices: np.ndarray, voxel_size: float, block_size: float, world_min: np.ndarray
    ) -> np.ndarray:
        """Build block_world_coords using block_indices（使用数据集特定的world_min）"""
        block_voxel = int(round(block_size / voxel_size))
        if block_voxel <= 0:
            raise ValueError("block_size / voxel_size is invalid")

        offsets_1d = np.arange(block_voxel, dtype=np.float32) + 0.5
        offsets = np.stack(
            np.meshgrid(offsets_1d, offsets_1d, offsets_1d, indexing="ij"),
            axis=-1,
        )  # [B, B, B, 3]

        base = block_indices[:, None, None, None, :] * block_voxel
        coords_voxel = base + offsets[None, ...]
        coords_world = coords_voxel * voxel_size + world_min
        return coords_world.astype(np.float32)

    def _centers_from_block_indices(
        self, block_indices: np.ndarray, voxel_size: float, block_size: float, world_min: np.ndarray
    ) -> np.ndarray:
        """Build block_centers_world using block_indices（使用数据集特定的world_min）"""
        block_voxel = int(round(block_size / voxel_size))
        if block_voxel <= 0:
            raise ValueError("block_size / voxel_size is invalid")
        centers_voxel = block_indices * block_voxel + (block_voxel // 2)
        centers_world = centers_voxel * voxel_size + world_min
        return centers_world.astype(np.float32)

    def _coords_from_block_centers(
        self, centers_world: np.ndarray, voxel_size: float, block_size: float
    ) -> np.ndarray:
        """从block_centers_world恢复每个块的体素世界坐标"""
        block_voxel = int(round(block_size / voxel_size))
        if block_voxel <= 0:
            raise ValueError("block_size / voxel_size is invalid")

        half = block_size / 2.0
        offsets_1d = (np.arange(block_voxel, dtype=np.float32) + 0.5) * voxel_size - half
        offsets = np.stack(
            np.meshgrid(offsets_1d, offsets_1d, offsets_1d, indexing="ij"),
            axis=-1,
        )  # [B, B, B, 3]

        coords_world = centers_world[:, None, None, None, :] + offsets[None, ...]
        return coords_world.astype(np.float32)

    def _warp_source_patch_for_pose_noise(
        self,
        meta: Dict[str, Any],
        view_id: int,
        centers: np.ndarray,
        patch_w: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Move a precomputed source slab, then snap it back to the fusion grid.

        The raw ultrasound/voxel values stay unchanged.  Only the tracker-owned
        mapping from the local slab to world space is perturbed.
        """

        noise = meta.get("source_pose_noise", {})
        if not noise.get("enabled", False):
            return centers, self._coords_from_block_centers(
                centers,
                meta["voxel_size"],
                patch_w,
            )

        world_deltas = meta["source_pose_world_deltas"]
        if not (0 <= int(view_id) < len(world_deltas)):
            raise IndexError(
                f"Source view {view_id} has no pose-noise transform "
                f"(available={len(world_deltas)})"
            )
        transformed = transform_points(
            centers,
            world_deltas[int(view_id)],
        )
        world_min = np.asarray(meta["world_min"], dtype=np.float64)
        voxel_size = float(meta["voxel_size"])
        block_voxels = int(round(float(patch_w) / voxel_size))
        if block_voxels <= 0:
            raise ValueError(
                f"Invalid noisy block size patch_w={patch_w}, voxel_size={voxel_size}"
            )
        block_indices = np.floor(
            (transformed.astype(np.float64) - world_min)
            / voxel_size
            / block_voxels
        ).astype(np.int64)
        block_grid_shape = np.ceil(
            np.asarray(meta["grid_shape"], dtype=np.float64) / block_voxels
        ).astype(np.int64)
        valid = np.all(
            (block_indices >= 0) & (block_indices < block_grid_shape[None, :]),
            axis=1,
        )
        block_indices = block_indices[valid]
        if len(block_indices) == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, block_voxels, block_voxels, block_voxels, 3), dtype=np.float32),
            )
        block_indices = np.unique(block_indices, axis=0)
        noisy_centers = self._centers_from_block_indices(
            block_indices,
            voxel_size,
            float(patch_w),
            world_min,
        )
        noisy_coords = self._coords_from_block_indices(
            block_indices,
            voxel_size,
            float(patch_w),
            world_min,
        )
        return noisy_centers, noisy_coords
    
    def _gather_patch_voxels(
        self, centers: np.ndarray, patch_w: float, voxel_grid: torch.Tensor,
        voxel_size: float, world_min: np.ndarray
    ) -> torch.Tensor:
        """从稠密网格中收集块体素"""
        half = patch_w / 2
        nx, ny, nz, _ = voxel_grid.shape

        if centers is None or len(centers) == 0:
            return torch.zeros(0, 8, 8, 8, 4)

        centers_t = torch.as_tensor(centers, dtype=torch.float32)
        world_min_t = torch.as_tensor(world_min, dtype=torch.float32)
        voxel_size_t = torch.tensor(float(voxel_size), dtype=torch.float32)

        min_idx = torch.floor((centers_t - half - world_min_t) / voxel_size_t).to(torch.long)
        x0 = min_idx[:, 0].clamp(0, nx - 1)
        y0 = min_idx[:, 1].clamp(0, ny - 1)
        z0 = min_idx[:, 2].clamp(0, nz - 1)

        x1 = (x0 + 8).clamp(max=nx)
        y1 = (y0 + 8).clamp(max=ny)
        z1 = (z0 + 8).clamp(max=nz)

        sx = (x1 - x0).clamp(min=0)
        sy = (y1 - y0).clamp(min=0)
        sz = (z1 - z0).clamp(min=0)

        offsets = torch.arange(8, dtype=torch.long)
        ix = (x0[:, None] + offsets[None, :]).clamp(0, nx - 1)
        iy = (y0[:, None] + offsets[None, :]).clamp(0, ny - 1)
        iz = (z0[:, None] + offsets[None, :]).clamp(0, nz - 1)

        mask_x = offsets[None, :] < sx[:, None]
        mask_y = offsets[None, :] < sy[:, None]
        mask_z = offsets[None, :] < sz[:, None]

        ixg = ix[:, :, None, None]
        iyg = iy[:, None, :, None]
        izg = iz[:, None, None, :]

        gathered = voxel_grid[ixg, iyg, izg]
        mask = (mask_x[:, :, None, None] & mask_y[:, None, :, None] & mask_z[:, None, None, :]).unsqueeze(-1)
        voxels = gathered * mask

        return voxels
    
    def _deduplicate_patches(self, centers: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
        """根据块中心去重"""
        if len(centers) == 0:
            return torch.tensor([], dtype=torch.long)
        
        centers_rounded = torch.round(centers / tol) * tol
        
        unique_indices = []
        seen_centers = set()
        
        for i, center in enumerate(centers_rounded):
            center_tuple = tuple(center.tolist())
            if center_tuple not in seen_centers:
                seen_centers.add(center_tuple)
                unique_indices.append(i)
        
        return torch.tensor(unique_indices, dtype=torch.long)
    
    def _apply_voxel_mask(
        self, voxels: torch.Tensor, mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """应用MAE风格的随机掩盖"""
        P = voxels.shape[0]
        num_masked = int(P * mask_ratio + 0.5)
        
        mask_indices = torch.zeros(P, dtype=torch.bool)
        if num_masked > 0 and P > 0:
            masked_patch_ids = torch.randperm(P)[:num_masked]
            mask_indices[masked_patch_ids] = True
        
        voxels_masked = voxels.clone()
        voxels_masked[mask_indices] = 0.0
        
        return voxels_masked, mask_indices

    def _get_context_image(self, meta: Dict[str, Any], view_id: int) -> torch.Tensor:
        if self.cache_view_assets and view_id in meta["context_image_cache"]:
            return meta["context_image_cache"][view_id]

        ctx_img = self._render_voxel_slice(view_id, meta)
        if self.cache_view_assets:
            meta["context_image_cache"][view_id] = ctx_img
        return ctx_img
    
    def _render_voxel_slice(self, view_id: int, meta: Dict[str, Any], thickness=0.0075) -> torch.Tensor:
        """
        渲染体素切片 - 用于可视化
        
        使用像素查询方法，从稠密体素网格查询最近体素。
        
        Args:
            view_id: 相机视图索引
            meta: 数据集元数据字典（已加载的）
            thickness: 切片厚度（未使用，保留兼容性）
        
        Returns:
            [1, H, W] 灰度图像张量
        """
        try:
            # C2W_all is indexed by raw frame ID, including for sampled source views.
            if not 0 <= view_id < len(meta["C2W_all"]):
                logger.warning(f"View ID {view_id} not in dataset")
                return torch.zeros(1, *self.target_res, dtype=torch.float32)
            
            H, W = self.target_res
            C2W = meta["C2W_all"][view_id].numpy()
            
            # 从bbox获取FOV范围
            bbox = meta["bbox"]
            FOV_Z = tuple(bbox.get("fov_z", [-0.2, 0.2]))
            FOV_X = tuple(bbox.get("fov_x", [-0.1, 0.1]))

            local_points = meta.get("_slice_local_homogeneous_points")
            if local_points is None or local_points.shape[0] != H * W:
                xs = np.linspace(FOV_X[0], FOV_X[1], W, dtype=np.float32) if W > 1 else np.array([0.5 * (FOV_X[0] + FOV_X[1])], dtype=np.float32)
                zs = np.linspace(FOV_Z[0], FOV_Z[1], H, dtype=np.float32) if H > 1 else np.array([0.5 * (FOV_Z[0] + FOV_Z[1])], dtype=np.float32)
                grid_x, grid_z = np.meshgrid(xs, zs, indexing="xy")
                local_points = np.stack(
                    [
                        grid_x.reshape(-1),
                        np.zeros(H * W, dtype=np.float32),
                        grid_z.reshape(-1),
                        np.ones(H * W, dtype=np.float32),
                    ],
                    axis=-1,
                )
                meta["_slice_local_homogeneous_points"] = local_points

            world_points = local_points @ C2W.T
            voxel_coords = np.rint(
                (world_points[:, :3] - meta["world_min"]) / meta["voxel_size"]
            ).astype(np.int64)

            gray_grid = meta["_gray_voxel_grid_np"]
            nx, ny, nz = gray_grid.shape
            valid = (
                (voxel_coords[:, 0] >= 0) & (voxel_coords[:, 0] < nx) &
                (voxel_coords[:, 1] >= 0) & (voxel_coords[:, 1] < ny) &
                (voxel_coords[:, 2] >= 0) & (voxel_coords[:, 2] < nz)
            )

            img_data = np.zeros(H * W, dtype=np.float32)
            valid_coords = voxel_coords[valid]
            img_data[valid] = gray_grid[
                valid_coords[:, 0],
                valid_coords[:, 1],
                valid_coords[:, 2],
            ]

            return torch.from_numpy(img_data.reshape(H, W)).float().unsqueeze(0)
            
        except Exception as e:
            logger.warning(f"Failed to render voxel slice: {e}")
            return torch.zeros(1, *self.target_res, dtype=torch.float32)

    def _get_rank_world_size(self) -> tuple[int, int]:
        """Resolve distributed rank/world size for dataset sharding."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank(), torch.distributed.get_world_size()
        return 0, 1

    def _get_shard_layout(self, worker_info) -> tuple[int, int]:
        """Return (consumer_index, consumer_count) across ranks and workers."""
        rank, world_size = self._get_rank_world_size()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1
        consumer_index = rank * num_workers + worker_id
        consumer_count = world_size * num_workers
        return consumer_index, consumer_count

    # =========================================================
    # 迭代器
    # =========================================================
    
    def __iter__(self):
        """主数据加载循环 - 支持多数据集"""
        # 初始化多进程随机种子
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_seed = worker_info.seed % (2**32) + worker_info.id
            random.seed(worker_seed)
            np.random.seed(worker_seed)

        consumer_index, consumer_count = self._get_shard_layout(worker_info)
        rank, world_size = self._get_rank_world_size()
        if consumer_count > 1:
            logger.info(
                f"[Dataset-v2] Sharding stage={self.stage}: rank={rank}/{world_size}, "
                f"consumer={consumer_index}/{consumer_count}"
            )

        if self.preload_all_datasets_on_worker_start:
            if self.stage != "train":
                logger.info(
                    f"[Dataset-v2] Skipping full dataset preload for stage={self.stage}; "
                    "train-only optimization"
                )
            else:
                if worker_info is not None and worker_info.num_workers > 1:
                    logger.warning(
                        "[Dataset-v2] preload_all_datasets_on_worker_start=true with "
                        f"num_workers={worker_info.num_workers}; each worker will preload "
                        f"all {len(self.data_roots)} datasets independently"
                    )
                self._preload_all_datasets_once()
        
        # Test mode: sequential, finite iteration
        if self.stage == "test":
            if self.streaming_local_update_test:
                yield from self._iter_test_streaming_local_update()
            elif getattr(self.cfg, "cartesian_novel_volume_test", False):
                yield from self._iter_test_cartesian_novel_volume()
            elif getattr(self.cfg, 'view_aligned_novel_view_test', False):
                yield from self._iter_test_view_aligned_novel_view()
            elif getattr(self.cfg, 'view_aligned_volume_test', False):
                yield from self._iter_test_view_aligned_volume()
            elif getattr(self.cfg, 'global_volume_test', False):
                yield from self._iter_test_global_volume()
            else:
                yield from self._iter_test()
            return
        
        use_consistency_stage = self.stage in {"train", "val"}
        use_mvc = getattr(self.cfg, 'multi_view_consistency', False) and use_consistency_stage
        use_mvc_v2 = getattr(self.cfg, 'multi_view_consistency_v2', False) and use_consistency_stage
        # Offset each consumer so rank/worker sharding doesn't discard the
        # first (consumer_count - 1) locally generated samples before yield.
        sample_index = consumer_index

        while True:
            if use_mvc_v2:
                sample = self._sample_mvc_v2()
                if sample is not None:
                    if sample_index % consumer_count == consumer_index:
                        yield sample
                    sample_index += 1
                continue

            if use_mvc:
                sample = self._sample_multi_view_consistency()
                if sample is not None:
                    if sample_index % consumer_count == consumer_index:
                        yield sample
                    sample_index += 1
                continue

            # =====================================================
            # 第1步：随机选择一个数据集
            # =====================================================
            dataset_idx = random.randint(0, len(self.data_roots) - 1)



            root = self.data_roots[dataset_idx]
            
            # 延迟加载该数据集的元数据
            meta = self._load_dataset_meta(root)
            
            # =====================================================
            # 第2步：从该数据集中随机选择多个视图
            # =====================================================
            N = meta["N"]
            num_views = min(self.cfg.num_views, N)  # 限制不超过可用视图数

            # 随机采样视图索引
            if num_views >= N:
                [view_id_indices] = list(range(N))
            else:
                view_id_indices = random.sample(range(N), num_views)
            
            view_ids = [meta["view_ids"][idx] for idx in view_id_indices]
            
            try:
                # =====================================================
                # 第3步：加载所有视图的块数据（使用该数据集特定的world_min）
                # =====================================================
                centers_list = []
                coords_list = []
                vox_list = []
                
                for view_id in view_ids:
                    asset = self._get_view_block_assets(meta, view_id)
                    centers_list.append(asset["centers_t"])
                    coords_list.append(asset["coords_t"])
                    vox_list.append(asset["voxels"])
                
            except Exception as e:
                logger.error(
                    f"Failed to load patch data from {root.name}: view_ids={view_ids}\n"
                    f"Error: {e}"
                )
                continue
            
            # =====================================================
            # 第4步：应用体素掩盖（不合并，多视图独立）
            # =====================================================
            mask_ratio = self.mask_ratio if self.stage == "train" else 0.0
            vox_masked_list = []
            mask_indices_list = []
            
            for vox in vox_list:
                vox_masked, mask_indices = self._apply_voxel_mask(vox, mask_ratio)
                vox_masked_list.append(vox_masked)
                mask_indices_list.append(mask_indices)
            
            # 统一P维度（padding到最大P）
            P_values = [v.shape[0] for v in vox_masked_list]
            Pmax = max(P_values) if P_values else 1
            
            def _pad_voxels(x, P):
                if x.shape[0] == P:
                    return x
                pad = torch.zeros(P - x.shape[0], *x.shape[1:], dtype=x.dtype)
                return torch.cat([x, pad], dim=0)
            
            def _pad_coords(x, P):
                if x.shape[0] == P:
                    return x
                pad_shape = (P - x.shape[0], *x.shape[1:])
                pad = torch.randint(
                    low=100,
                    high=1000,
                    size=pad_shape,
                    device=x.device,
                    dtype=torch.int64,
                ).to(dtype=x.dtype)
                return torch.cat([x, pad], dim=0)
            
            def _pad_centers(x, P):
                if x.shape[0] == P:
                    return x
                pad_shape = (P - x.shape[0], *x.shape[1:])
                pad = torch.randint(
                    low=100,
                    high=1000,
                    size=pad_shape,
                    device=x.device,
                    dtype=torch.int64,
                ).to(dtype=x.dtype)
                return torch.cat([x, pad], dim=0)
            
            def _pad_mask(x, P):
                if x.shape[0] == P:
                    return x
                pad = torch.zeros(P - x.shape[0], dtype=x.dtype)
                return torch.cat([x, pad], dim=0)
            
            # 对所有视图进行padding
            vox_masked_list = [_pad_voxels(v, Pmax) for v in vox_masked_list]
            vox_list = [_pad_voxels(v, Pmax) for v in vox_list]
            centers_list = [_pad_centers(c, Pmax) for c in centers_list]
            coords_list = [_pad_coords(co, Pmax) for co in coords_list]
            mask_indices_list = [_pad_mask(m, Pmax) for m in mask_indices_list]
            
            # =====================================================
            # 第6步：加载目标图像
            # =====================================================
            tar_imgs_list = []
            c2w_list = []
            ctx_imgs_list = []
            
            for view_id in view_ids:
                tar_imgs_list.append(self._get_target_image(meta, view_id))
                
                c2w = meta["C2W_all"][view_id:view_id+1]
                c2w_list.append(c2w)
                
                ctx_imgs_list.append(self._get_context_image(meta, view_id))
            
            tar_imgs = torch.stack(tar_imgs_list, dim=0)
            c2w_all = torch.cat(c2w_list, dim=0)
            ctx_imgs = torch.stack(ctx_imgs_list, dim=0)
            
            # =====================================================
            # 第8步：输出批次
            # =====================================================
            sample = {
                "context": {
                    "image": ctx_imgs,    # [N, 1, H, W]
                    "index": torch.tensor(view_ids),         # [N]
                    "extrinsics": c2w_all,        # [N, 4, 4]
                    "intrinsics": meta["K"].unsqueeze(0).expand(num_views, -1, -1),  # [N, 3, 3]
                    "near": self.near.unsqueeze(0).expand(num_views, -1), # [N, 1]
                    "far": self.far.unsqueeze(0).expand(num_views, -1),   # [N, 1]
                    "voxels": torch.stack(vox_masked_list, dim=0),  # [N, P, 8, 8, 8, 4]
                    "coords": torch.stack(coords_list, dim=0),       # [N, P, 8, 8, 8, 3]
                    "coords_world": torch.stack(coords_list, dim=0), # [N, P, 8, 8, 8, 3]
                    "centers": torch.stack(centers_list, dim=0),    # [N, P, 3]
                    "world_min": meta["world_min_t"].unsqueeze(0).expand(num_views, -1),  # [N, 3]
                    "voxel_size": meta["voxel_size_t"].unsqueeze(0).expand(num_views, -1), # [N, 1]
                    "dataset_idx": torch.tensor([dataset_idx] * num_views),  # [N]
                },
                "target": {
                    "image": tar_imgs,  #TODO 2 修改                                 # [N, 1, H, W]
                    "index": torch.tensor(view_ids),         # [N]
                    "extrinsics": c2w_all,        # [N, 4, 4]
                    "intrinsics": meta["K"].unsqueeze(0).expand(num_views, -1, -1), # [N, 3, 3]
                    "near": self.near.unsqueeze(0).expand(num_views, -1),        # [N, 1]
                    "far": self.far.unsqueeze(0).expand(num_views, -1),          # [N, 1]
                },
                "voxels_target": torch.stack(vox_list, dim=0),        # [N, P, 8, 8, 8, 4]
                "mask_indices": torch.stack(mask_indices_list, dim=0),  # [N, P]
            }
            if sample_index % consumer_count == consumer_index:
                yield sample
            sample_index += 1


    def _get_occupied_block_indices(self, meta):
        """Find block indices that contain at least one non-zero voxel (vectorized)."""
        voxel_grid = meta["voxel_grid"]  # [nx, ny, nz, 4]
        nx, ny, nz, _ = voxel_grid.shape
        bv = 8  # block voxel size

        # Pad to be divisible by 8
        pad_nx = (bv - nx % bv) % bv
        pad_ny = (bv - ny % bv) % bv
        pad_nz = (bv - nz % bv) % bv

        if pad_nx > 0 or pad_ny > 0 or pad_nz > 0:
            padded = torch.zeros(nx + pad_nx, ny + pad_ny, nz + pad_nz, 4)
            padded[:nx, :ny, :nz, :] = voxel_grid
        else:
            padded = voxel_grid

        pnx, pny, pnz, _ = padded.shape
        nbx, nby, nbz = pnx // bv, pny // bv, pnz // bv

        # Reshape to [nbx, nby, nbz, 8, 8, 8, 4] and check occupancy
        blocks = padded.reshape(nbx, bv, nby, bv, nbz, bv, 4)
        blocks = blocks.permute(0, 2, 4, 1, 3, 5, 6)  # [nbx, nby, nbz, 8, 8, 8, 4]
        block_energy = blocks[..., 0].abs().reshape(nbx, nby, nbz, -1).sum(dim=-1)
        occupied_mask = block_energy > 1e-8
        indices = torch.nonzero(occupied_mask)  # [P_occ, 3]

        logger.info(f"[Dataset-v2] Occupied blocks: {indices.shape[0]} / {nbx*nby*nbz} total")
        return indices.numpy()

    def _iter_test_global_volume(self):
        """Global volume test: Cartesian blocks → full scene Gaussians → per-view rendering.

        Phase 1 (encode): iterate all occupied blocks in chunks → encoder → accumulate Gaussians
        Phase 2 (render): for each view, render with accumulated Gaussians
        """
        # Only worker 0 (or no-worker mode) produces data to avoid duplication
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.id != 0:
            return

        CHUNK_SIZE = 300  # blocks per encoder call (~matching per-view count)

        for di, root in enumerate(self.data_roots):
            meta = self._load_dataset_meta(root)
            block_indices = self._get_occupied_block_indices(meta)  # [P_occ, 3]
            P_occ = block_indices.shape[0]

            voxel_size = meta["voxel_size"]
            world_min = meta["world_min"]
            block_size = 8 * voxel_size  # world-space block edge length
            n_chunks = (P_occ + CHUNK_SIZE - 1) // CHUNK_SIZE

            H, W = self.target_res
            dummy_img = torch.zeros(1, 1, H, W)  # placeholder for shape

            # FOV & bbox info (used for OOM frustum fallback)
            bbox = meta["bbox"]
            gv_fov_x = torch.tensor(bbox.get("fov_x", [-0.02, 0.02]), dtype=torch.float32)
            gv_fov_z = torch.tensor(bbox.get("fov_z", [0.0, 0.077]), dtype=torch.float32)
            gv_grid_shape = torch.tensor(bbox["grid_shape"], dtype=torch.long)

            logger.info(f"[GV] Dataset {root.name}: {P_occ} occupied blocks, {n_chunks} chunks")

            # =============  Phase 1: ENCODE  =============
            for ci in range(n_chunks):
                start = ci * CHUNK_SIZE
                end = min(start + CHUNK_SIZE, P_occ)
                chunk_bi = block_indices[start:end]  # [P_chunk, 3]

                # Compute world centers
                centers_voxel = chunk_bi * 8 + 4
                centers_world = centers_voxel.astype(np.float64) * voxel_size + world_min
                centers_world = centers_world.astype(np.float32)

                # Compute world coords for each voxel in each block
                coords = self._coords_from_block_indices(
                    chunk_bi, voxel_size, block_size, world_min
                )  # [P_chunk, 8, 8, 8, 3]

                # Gather voxel data from dense grid
                vox = self._gather_patch_voxels(
                    centers_world, block_size, meta["voxel_grid"],
                    voxel_size, world_min,
                )  # [P_chunk, 8, 8, 8, 4]

                centers_t = torch.tensor(centers_world, dtype=torch.float32)
                coords_t = torch.tensor(coords, dtype=torch.float32)

                yield {
                    "context": {
                        "image": dummy_img,                                      # [1, 1, H, W]
                        "voxels": vox.unsqueeze(0),                              # [1, P, 8, 8, 8, 4]
                        "coords": coords_t.unsqueeze(0),                         # [1, P, 8, 8, 8, 3]
                        "coords_world": coords_t.unsqueeze(0),
                        "centers": centers_t.unsqueeze(0),                       # [1, P, 3]
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                        "world_min": meta["world_min_t"].unsqueeze(0),
                        "voxel_size": meta["voxel_size_t"].unsqueeze(0),
                        "dataset_idx": torch.tensor([di]),
                    },
                    "_gv_phase": torch.tensor(0),
                    "_gv_dataset_key": root.name,
                    "_gv_chunk_idx": torch.tensor(ci),
                    "_gv_total_chunks": torch.tensor(n_chunks),
                    "_gv_world_min": meta["world_min_t"],
                    "_gv_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_gv_grid_shape": gv_grid_shape,
                    "_gv_fov_x": gv_fov_x,
                    "_gv_fov_z": gv_fov_z,
                }

            # =============  Phase 2: RENDER  =============
            n_views = len(meta["view_ids"])
            for vi, view_id in enumerate(meta["view_ids"]):
                img = self._load_img(meta["images_all"][view_id])
                c2w = meta["C2W_all"][view_id:view_id + 1]  # [1, 4, 4]
                ctx_img = self._render_voxel_slice(view_id, meta)

                norm_value = meta.get("norm_value", None)
                if norm_value is not None:
                    img = img / norm_value

                yield {
                    "context": {
                        "image": ctx_img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "target": {
                        "image": img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "scene": f"{root.name}/view_{view_id:06d}",
                    "_gv_phase": torch.tensor(1),
                    "_gv_dataset_key": root.name,
                    "_gv_view_idx": torch.tensor(vi),
                    "_gv_total_views": torch.tensor(n_views),
                    "_gv_world_min": meta["world_min_t"],
                    "_gv_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_gv_grid_shape": gv_grid_shape,
                    "_gv_fov_x": gv_fov_x,
                    "_gv_fov_z": gv_fov_z,
                }

    # =================================================================
    # Multi-View Consistency v2: independent predict then merge Gaussians
    # =================================================================

    def _sample_mvc_v2(self):
        """Sample views for MVC v2 (predict-then-merge).

        Each view keeps its own blocks (no voxel merging). The encoder will
        process each view independently, producing separate Gaussians.
        Merging happens in training_step after prediction.

        Context (V=N): each view has its own blocks (padded to common P).
        Target  (V=M): sampled supervision views. For gap_aware_hole, M is
        usually 1 while context/source remains 2..3.

        Returns None on failure so the caller can retry.
        """
        import numpy as np

        # Pick a random dataset
        dataset_idx = random.randint(0, len(self.data_roots) - 1)
        root = self.data_roots[dataset_idx]
        meta = self._load_dataset_meta(root)
        N = meta["N"]
        n_cons = self._resolve_consistency_n_views(N)
        if N < n_cons:
            return None

        target_sampling_mode = str(
            getattr(self.cfg, "consistency_target_sampling", "sampled")
        ).lower()
        target_view_ids: Optional[list[int]] = None
        target_is_hole = False
        if target_sampling_mode == "gap_aware_hole":
            plan = self._sample_gap_aware_hole_source_target(meta, n_cons)
            if plan is None:
                return None
            source_view_ids, target_view_ids, target_is_hole = plan
        else:
            view_id_indices = self._sample_consistency_view_indices(N, n_cons)
            source_view_ids = [meta["view_ids"][idx] for idx in view_id_indices]

        # ---- Load blocks for every selected view (independently) ----
        try:
            centers_list = []
            coords_list = []
            vox_list = []
            block_keys_list = []

            voxel_size = meta["voxel_size"]
            w_min = meta["world_min"]

            for view_id in source_view_ids:
                asset = self._get_view_block_assets(meta, view_id)
                centers_list.append(asset["centers_t"])
                coords_list.append(asset["coords_t"])
                vox_list.append(asset["voxels"])
                block_keys_list.append(asset["block_keys_t"])
        except Exception as e:
            logger.error(f"[MVC-v2] block load failed {root.name}: {e}")
            return None

        source_view_ids, centers_list, coords_list, vox_list, block_keys_list = (
            self._apply_mvc_v2_block_budget(
                root,
                source_view_ids,
                centers_list,
                coords_list,
                vox_list,
                block_keys_list,
            )
        )
        if len(source_view_ids) < 2:
            logger.warning(f"[MVC-v2] insufficient views after budget control: {root.name}")
            return None

        if target_view_ids is None:
            target_view_ids = self._sample_consistency_target_view_ids(
                meta, source_view_ids, len(source_view_ids)
            )
        elif not target_is_hole:
            # Identity reconstruction should supervise exactly the source views
            # that survived block-budget trimming.
            target_view_ids = list(source_view_ids)

        if not target_is_hole and len(target_view_ids) != len(source_view_ids):
            logger.warning(
                f"[MVC-v2] target/source view count mismatch in {root.name}: "
                f"{len(target_view_ids)} vs {len(source_view_ids)}, fallback to sampled"
            )
            target_view_ids = list(source_view_ids)

        # ---- Pad all views to common P ----
        P_values = [v.shape[0] for v in vox_list]
        Pmax = max(P_values) if P_values else 1

        def _pad(t, P, fill=0):
            if t.shape[0] >= P:
                return t[:P]
            pad_shape = (P - t.shape[0], *t.shape[1:])
            return torch.cat([t, torch.full(pad_shape, fill, dtype=t.dtype)], dim=0)

        n_views = len(source_view_ids)
        for i in range(n_views):
            vox_list[i] = _pad(vox_list[i], Pmax)
            centers_list[i] = _pad(centers_list[i], Pmax)
            coords_list[i] = _pad(coords_list[i], Pmax)
            block_keys_list[i] = _pad(block_keys_list[i], Pmax, fill=-1)

        # Optional mask
        mask_ratio = self.mask_ratio if self.stage == "train" else 0.0
        vox_masked_list = []
        mask_indices_list = []
        for vox in vox_list:
            vox_masked, mask_indices = self._apply_voxel_mask(vox, mask_ratio)
            vox_masked_list.append(vox_masked)
            mask_indices_list.append(mask_indices)

        # ---- Build context (V=N): each view independently ----
        H, W = self.target_res
        ctx_imgs_list = []
        tar_imgs_list = []
        ctx_c2w_list = []
        tar_c2w_list = []
        for view_id in source_view_ids:
            ctx_imgs_list.append(self._get_context_image(meta, view_id))
            ctx_c2w_list.append(meta["C2W_all"][view_id:view_id + 1])
        for view_id in target_view_ids:
            tar_imgs_list.append(self._get_target_image(meta, view_id))
            tar_c2w_list.append(meta["C2W_all"][view_id:view_id + 1])

        ctx_imgs = torch.stack(ctx_imgs_list, dim=0)     # [N, 1, H, W]
        tar_imgs = torch.stack(tar_imgs_list, dim=0)     # [M, 1, H, W]
        ctx_c2w_all = torch.cat(ctx_c2w_list, dim=0)     # [N, 4, 4]
        tar_c2w_all = torch.cat(tar_c2w_list, dim=0)     # [M, 4, 4]
        n_targets = len(target_view_ids)
        target = {
            "image": tar_imgs,                                             # [M, 1, H, W]
            "index": torch.tensor(target_view_ids),                        # [M]
            "extrinsics": tar_c2w_all,                                     # [M, 4, 4]
            "intrinsics": meta["K"].unsqueeze(0).expand(n_targets, -1, -1),
            "near": self.near.unsqueeze(0).expand(n_targets, -1),
            "far": self.far.unsqueeze(0).expand(n_targets, -1),
        }
        return {
            "context": {
                "image": ctx_imgs,                                             # [N, 1, H, W]
                "index": torch.tensor(source_view_ids),                        # [N]
                "extrinsics": ctx_c2w_all,                                     # [N, 4, 4]
                "intrinsics": meta["K"].unsqueeze(0).expand(n_views, -1, -1),  # [N, 3, 3]
                "near": self.near.unsqueeze(0).expand(n_views, -1),            # [N, 1]
                "far": self.far.unsqueeze(0).expand(n_views, -1),              # [N, 1]
                "voxels": torch.stack(vox_masked_list, dim=0),                 # [N, P, 8,8,8,4]
                "coords": torch.stack(coords_list, dim=0),                     # [N, P, 8,8,8,3]
                "coords_world": torch.stack(coords_list, dim=0),               # [N, P, 8,8,8,3]
                "centers": torch.stack(centers_list, dim=0),                   # [N, P, 3]
                "world_min": meta["world_min_t"].unsqueeze(0).expand(n_views, -1),
                "voxel_size": meta["voxel_size_t"].unsqueeze(0).expand(n_views, -1),
                "dataset_idx": torch.tensor([dataset_idx] * n_views),
            },
            "target": target,
            "voxels_target": torch.stack(vox_list, dim=0),
            "mask_indices": torch.stack(mask_indices_list, dim=0),
            "_mvc_v2": True,
            "_mvc_v2_block_keys": torch.stack(block_keys_list, dim=0),         # [N, P, 3]
            "_mvc_v2_block_counts": torch.tensor(P_values, dtype=torch.long),  # [N] actual block counts
            "_mvc_v2_source_view_ids": torch.tensor(source_view_ids, dtype=torch.long),
            "_mvc_v2_target_view_ids": torch.tensor(target_view_ids, dtype=torch.long),
            "_mvc_v2_n_views": torch.tensor(n_views, dtype=torch.long),
            "_mvc_v2_n_target_views": torch.tensor(n_targets, dtype=torch.long),
            "_mvc_v2_target_is_hole": torch.tensor(target_is_hole, dtype=torch.bool),
        }

    def _apply_mvc_v2_block_budget(
        self,
        root: Path,
        source_view_ids: list[int],
        centers_list: list[torch.Tensor],
        coords_list: list[torch.Tensor],
        vox_list: list[torch.Tensor],
        block_keys_list: list[torch.Tensor],
    ) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Keep MVC-v2 batches under a safe padded-block budget.

        R2/R3 block counts are materially higher than R1. Since MVC-v2 pads every view
        to the max block count in the batch, a single dense view can blow up memory.
        We first shrink the consecutive view window, and only trim per-view blocks if
        the minimum number of views is still too large.
        """
        budget = int(getattr(self.cfg, "consistency_max_padded_blocks_budget", 0))
        if budget <= 0 or not source_view_ids:
            return source_view_ids, centers_list, coords_list, vox_list, block_keys_list

        min_views = max(1, int(getattr(self.cfg, "consistency_n_views_min", 2)))

        def score(length: int, counts: list[int]) -> int:
            return length * (max(counts) if counts else 0)

        trimmed_views = list(source_view_ids)
        trimmed_centers = list(centers_list)
        trimmed_coords = list(coords_list)
        trimmed_vox = list(vox_list)
        trimmed_keys = list(block_keys_list)
        counts = [int(v.shape[0]) for v in trimmed_vox]
        original_score = score(len(counts), counts)

        while len(trimmed_views) > min_views and score(len(counts), counts) > budget:
            left_counts = counts[1:]
            right_counts = counts[:-1]
            left_score = score(len(left_counts), left_counts)
            right_score = score(len(right_counts), right_counts)
            drop_left = left_score <= right_score
            if drop_left:
                trimmed_views = trimmed_views[1:]
                trimmed_centers = trimmed_centers[1:]
                trimmed_coords = trimmed_coords[1:]
                trimmed_vox = trimmed_vox[1:]
                trimmed_keys = trimmed_keys[1:]
                counts = left_counts
            else:
                trimmed_views = trimmed_views[:-1]
                trimmed_centers = trimmed_centers[:-1]
                trimmed_coords = trimmed_coords[:-1]
                trimmed_vox = trimmed_vox[:-1]
                trimmed_keys = trimmed_keys[:-1]
                counts = right_counts

        trimmed_any_blocks = False
        current_score = score(len(counts), counts)
        if counts and current_score > budget:
            per_view_cap = max(1, budget // len(counts))
            for i, cur_count in enumerate(counts):
                if cur_count <= per_view_cap:
                    continue
                keep_idx = torch.randperm(cur_count)[:per_view_cap]
                keep_idx, _ = torch.sort(keep_idx)
                trimmed_centers[i] = trimmed_centers[i][keep_idx]
                trimmed_coords[i] = trimmed_coords[i][keep_idx]
                trimmed_vox[i] = trimmed_vox[i][keep_idx]
                trimmed_keys[i] = trimmed_keys[i][keep_idx]
                counts[i] = per_view_cap
                trimmed_any_blocks = True

        final_score = score(len(counts), counts)
        if original_score > budget:
            logger.info(
                f"[MVC-v2] Applied block budget for {root.name}: "
                f"views {len(source_view_ids)}->{len(trimmed_views)}, "
                f"padded_block_score {original_score}->{final_score}, "
                f"trimmed_blocks={trimmed_any_blocks}"
            )

        return trimmed_views, trimmed_centers, trimmed_coords, trimmed_vox, trimmed_keys

    # =================================================================
    # Multi-View Consistency: consecutive views with merged blocks
    # =================================================================

    def _sample_consistency_view_indices(self, total_views: int, n_cons: int) -> list[int]:
        """Sample view indices for MVC according to cfg.consistency_view_sampling."""
        mode = str(getattr(self.cfg, "consistency_view_sampling", "consecutive")).lower()

        if n_cons <= 0 or total_views <= 0:
            return []

        n_cons = min(n_cons, total_views)

        if mode == "random":
            return sorted(random.sample(range(total_views), n_cons))

        if mode != "consecutive":
            logger.warning(
                f"[Dataset-v2] Unknown consistency_view_sampling='{mode}', "
                f"fallback to consecutive"
            )

        # Consecutive (boundary-aware)
        anchor = random.randint(0, total_views - 1)
        start = anchor - n_cons // 2
        end = start + n_cons
        if start < 0:
            start, end = 0, n_cons
        if end > total_views:
            end = total_views
            start = total_views - n_cons
        return list(range(start, end))

    def _resolve_consistency_n_views(self, total_views: int) -> int:
        """Resolve the number of consecutive MVC views for the current batch."""
        max_views = max(1, min(int(getattr(self.cfg, "consistency_n_views", 2)), total_views))
        mode = str(getattr(self.cfg, "consistency_n_views_mode", "fixed")).lower()

        if mode == "fixed":
            return max_views

        if mode != "random_range":
            logger.warning(
                f"[Dataset-v2] Unknown consistency_n_views_mode='{mode}', "
                "fallback to fixed"
            )
            return max_views

        min_views = int(getattr(self.cfg, "consistency_n_views_min", 2))
        min_views = max(1, min(min_views, max_views))
        return random.randint(min_views, max_views)

    def _sample_consistency_target_view_ids(
        self,
        meta: Dict[str, Any],
        source_view_ids: list[int],
        n_target: int,
    ) -> list[int]:
        """Sample MVC supervision views while keeping source views unchanged.

        - sampled: keep the same sampled views as supervision targets.
        - raw_interval_random: sample n_target raw views uniformly from the
          inclusive raw-id range bounded by the first/last sampled source view.
        """
        mode = str(getattr(self.cfg, "consistency_target_sampling", "sampled")).lower()
        if not source_view_ids:
            return []

        if mode == "sampled":
            return list(source_view_ids)

        if mode != "raw_interval_random":
            raise ValueError(f"Unsupported target sampling in interval sampler: {mode}")

        raw_total_views = min(len(meta["images_all"]), int(meta["C2W_all"].shape[0]))
        raw_start = max(0, min(source_view_ids))
        raw_end = min(raw_total_views - 1, max(source_view_ids))
        if raw_end < raw_start:
            return list(source_view_ids)

        candidates = list(range(raw_start, raw_end + 1))
        if len(candidates) <= n_target:
            return candidates
        return sorted(random.sample(candidates, n_target))

    def _get_hole_view_ids(self, meta: Dict[str, Any]) -> list[int]:
        """Return raw view ids intentionally held out from this episode."""
        bbox = meta.get("bbox", {})
        raw_total_views = min(len(meta["images_all"]), int(meta["C2W_all"].shape[0]))
        used = set(int(v) for v in meta["view_ids"])

        holes = bbox.get("hole_view_indices", None)
        if holes is None:
            holes = bbox.get("exclude_view_indices", None)

        if isinstance(holes, list) and holes:
            parsed = sorted(
                {
                    int(v)
                    for v in holes
                    if 0 <= int(v) < raw_total_views and int(v) not in used
                }
            )
            if parsed:
                return parsed

        return [idx for idx in range(raw_total_views) if idx not in used]

    def _sample_local_sources_for_hole(
        self,
        used_view_ids: list[int],
        hole_view_id: int,
        n_cons: int,
    ) -> list[int]:
        """Choose local non-hole source views around a held-out target frame."""
        if n_cons <= 0:
            return []

        radius = max(1, int(getattr(self.cfg, "gap_source_radius", 3)))
        used = sorted(set(int(v) for v in used_view_ids if int(v) != int(hole_view_id)))
        if len(used) < n_cons:
            return []

        left = [v for v in used if v < hole_view_id]
        right = [v for v in used if v > hole_view_id]
        selected: list[int] = []
        if left:
            selected.append(left[-1])
        if right and len(selected) < n_cons:
            selected.append(right[0])

        local_candidates = [
            v for v in used
            if v not in selected and abs(v - hole_view_id) <= radius
        ]
        fallback_candidates = [v for v in used if v not in selected]
        candidates = sorted(
            local_candidates + [v for v in fallback_candidates if v not in local_candidates],
            key=lambda v: (abs(v - hole_view_id), v),
        )
        for cand in candidates:
            if len(selected) >= n_cons:
                break
            selected.append(cand)

        if len(selected) < n_cons:
            return []
        return sorted(selected[:n_cons])

    def _get_frame_group_id(self, meta: Dict[str, Any], view_id: int):
        frame_groups = meta.get("bbox", {}).get("frame_groups")
        if not isinstance(frame_groups, list):
            return None
        if view_id < 0 or view_id >= len(frame_groups):
            return None
        entry = frame_groups[view_id]
        if isinstance(entry, dict):
            if "group_id" in entry:
                return entry["group_id"]
            if "group_name" in entry:
                return entry["group_name"]
        return entry

    def _same_group_used_view_ids(
        self,
        meta: Dict[str, Any],
        used_view_ids: list[int],
        target_view_id: int,
    ) -> list[int]:
        target_group = self._get_frame_group_id(meta, target_view_id)
        if target_group is None:
            return list(used_view_ids)
        return [
            view_id
            for view_id in used_view_ids
            if self._get_frame_group_id(meta, view_id) == target_group
        ]

    def _sample_same_group_identity_source_target(
        self,
        meta: Dict[str, Any],
        n_cons: int,
    ) -> Optional[list[int]]:
        groups: dict[Any, list[int]] = {}
        for view_id in meta["view_ids"]:
            group_id = self._get_frame_group_id(meta, int(view_id))
            if group_id is None:
                continue
            groups.setdefault(group_id, []).append(int(view_id))

        candidates = [sorted(ids) for ids in groups.values() if len(ids) >= n_cons]
        if not candidates:
            return None

        ids = random.choice(candidates)
        if len(ids) == n_cons:
            return ids
        start = random.randint(0, len(ids) - n_cons)
        return ids[start:start + n_cons]

    def _sample_gap_aware_hole_source_target(
        self,
        meta: Dict[str, Any],
        n_cons: int,
    ) -> Optional[tuple[list[int], list[int], bool]]:
        """Sample source/target for online random-hole training.

        80/20 by default:
        - hole interpolation: target is one missing raw frame, source is a
          local non-hole window around it.
        - identity reconstruction: source and target are the same sampled
          available views.
        """
        used_view_ids = list(meta["view_ids"])
        holes = self._get_hole_view_ids(meta)
        p_hole = float(getattr(self.cfg, "gap_target_probability", 0.8))
        p_hole = max(0.0, min(1.0, p_hole))
        want_hole = bool(holes) and random.random() < p_hole
        same_group = bool(getattr(self.cfg, "gap_source_same_group", False))

        if want_hole:
            hole_candidates = list(holes)
            random.shuffle(hole_candidates)
            for hole in hole_candidates:
                source_pool = used_view_ids
                if same_group:
                    source_pool = self._same_group_used_view_ids(
                        meta, used_view_ids, int(hole)
                    )
                source_ids = self._sample_local_sources_for_hole(
                    source_pool, hole, n_cons
                )
                if len(source_ids) >= 2:
                    return source_ids, [int(hole)], True

        # Identity reconstruction fallback keeps the previous source-window
        # semantics and supervises the selected available frames directly.
        N = len(used_view_ids)
        if N < n_cons:
            return None
        if same_group:
            source_ids = self._sample_same_group_identity_source_target(meta, n_cons)
            if source_ids is not None:
                return source_ids, list(source_ids), False
        view_id_indices = self._sample_consistency_view_indices(N, n_cons)
        source_ids = [used_view_ids[idx] for idx in view_id_indices]
        return source_ids, list(source_ids), False

    def _sample_multi_view_consistency(self):
        """Sample views, merge their blocks, return a single batch.

        Context (V=1): merged (deduplicated) blocks from all consecutive views.
        Target  (V=N): images and cameras for each selected view.

        Returns None on failure so the caller can retry.
        """
        import numpy as np

        # Pick a random dataset
        dataset_idx = random.randint(0, len(self.data_roots) - 1)
        root = self.data_roots[dataset_idx]
        meta = self._load_dataset_meta(root)
        N = meta["N"]
        n_cons = self._resolve_consistency_n_views(N)
        if N < n_cons:
            return None

        view_id_indices = self._sample_consistency_view_indices(N, n_cons)
        view_ids = [meta["view_ids"][idx] for idx in view_id_indices]

        # ---- Load blocks for every selected view & merge (deduplicate) ----
        try:
            merged_centers = {}   # key -> (center, coords, vox)
            voxel_size = meta["voxel_size"]
            w_min = meta["world_min"]

            for view_id in view_ids:
                asset = self._get_view_block_assets(meta, view_id)
                centers = asset["centers_t"].numpy()
                coords = asset["coords_t"].numpy()
                vox = asset["voxels"]
                # Quantize block centres to integer block-index keys
                block_indices = np.floor(
                    (centers - w_min) / voxel_size / 8
                ).astype(np.int64)
                for i in range(len(centers)):
                    key = tuple(block_indices[i].tolist())
                    if key not in merged_centers:
                        merged_centers[key] = (centers[i], coords[i], vox[i])
        except Exception as e:
            logger.error(f"[MVC] block merge failed {root.name}: {e}")
            return None

        if len(merged_centers) == 0:
            return None

        # Unpack merged blocks
        m_centers = np.stack([v[0] for v in merged_centers.values()])
        m_coords  = np.stack([v[1] for v in merged_centers.values()])
        m_vox     = torch.stack([v[2] for v in merged_centers.values()])

        centers_t = torch.tensor(m_centers, dtype=torch.float32)
        coords_t  = torch.tensor(m_coords,  dtype=torch.float32)

        # Optional mask (same ratio as normal training)
        mask_ratio = self.mask_ratio if self.stage == "train" else 0.0
        vox_masked, mask_indices = self._apply_voxel_mask(m_vox, mask_ratio)

        # ---- Build context (V=1): merged blocks ----
        H, W = self.target_res
        dummy_img = torch.zeros(1, 1, H, W)

        # ---- Build target (V=n_cons): images + cameras ----
        tar_imgs_list, c2w_list = [], []
        for view_id in view_ids:
            tar_imgs_list.append(self._get_target_image(meta, view_id))
            c2w_list.append(meta["C2W_all"][view_id:view_id + 1])

        tar_imgs = torch.stack(tar_imgs_list, dim=0)       # [N, 1, H, W]
        c2w_all  = torch.cat(c2w_list, dim=0)              # [N, 4, 4]
        n_views  = len(view_ids)

        return {
            "context": {
                "image": dummy_img,                                        # [1, 1, H, W]
                "index": torch.tensor(view_ids[:1]),                       # [1]
                "extrinsics": c2w_list[0],                                 # [1, 4, 4]
                "intrinsics": meta["K"].unsqueeze(0),                      # [1, 3, 3]
                "near": self.near.unsqueeze(0),                            # [1, 1]
                "far": self.far.unsqueeze(0),                              # [1, 1]
                "voxels": vox_masked.unsqueeze(0),                         # [1, P, 8,8,8,4]
                "coords": coords_t.unsqueeze(0),                          # [1, P, 8,8,8,3]
                "coords_world": coords_t.unsqueeze(0),                    # [1, P, 8,8,8,3]
                "centers": centers_t.unsqueeze(0),                         # [1, P, 3]
                "world_min": meta["world_min_t"].unsqueeze(0),             # [1, 3]
                "voxel_size": meta["voxel_size_t"].unsqueeze(0),           # [1, 1]
                "dataset_idx": torch.tensor([dataset_idx]),                # [1]
            },
            "target": {
                "image": tar_imgs,                                         # [N, 1, H, W]
                "index": torch.tensor(view_ids),                           # [N]
                "extrinsics": c2w_all,                                     # [N, 4, 4]
                "intrinsics": meta["K"].unsqueeze(0).expand(n_views, -1, -1),
                "near": self.near.unsqueeze(0).expand(n_views, -1),
                "far": self.far.unsqueeze(0).expand(n_views, -1),
            },
            "voxels_target": m_vox.unsqueeze(0),                          # [1, P, 8,8,8,4]
            "mask_indices": mask_indices.unsqueeze(0),                     # [1, P]
            "_mvc": True,                                                  # flag for training_step
        }

    def _iter_test_view_aligned_volume(self):
        """View-aligned volume test: use pre-computed view-dependent blocks,
        accumulate Gaussians with averaging, then render all views.

        Phase 0 (encode): for each view, yield its view-aligned blocks for encoding
        Phase 1 (render): for each view, yield render request using accumulated Gaussians
        """
        # Only worker 0 produces data to avoid duplication (ordered two-phase)
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.id != 0:
            return

        for di, root in enumerate(self.data_roots):
            meta = self._load_dataset_meta(root)
            n_views = len(meta["view_ids"])
            voxel_size = meta["voxel_size"]
            bbox = meta["bbox"]
            gv_fov_x = torch.tensor(bbox.get("fov_x", [-0.02, 0.02]), dtype=torch.float32)
            gv_fov_z = torch.tensor(bbox.get("fov_z", [0.0, 0.077]), dtype=torch.float32)
            gv_grid_shape = torch.tensor(bbox["grid_shape"], dtype=torch.long)

            logger.info(f"[VA] Dataset {root.name}: {n_views} views to encode")

            # =============  Phase 0: ENCODE (view-aligned blocks)  =============
            for vi, view_id in enumerate(meta["view_ids"]):
                try:
                    centers, coords, patch_w = self._load_patch(
                        view_id, meta["patch_dir"], meta["world_min"]
                    )
                    if meta["source_pose_noise"].get("enabled", False):
                        centers, coords = self._warp_source_patch_for_pose_noise(
                            meta,
                            view_id,
                            centers,
                            patch_w,
                        )
                    vox = self._gather_patch_voxels(
                        centers, patch_w, meta["voxel_grid"],
                        meta["voxel_size"], meta["world_min"]
                    )
                    centers_t = torch.tensor(centers, dtype=torch.float32)
                    coords_t = torch.tensor(coords, dtype=torch.float32)
                except Exception as e:
                    logger.error(f"[VA] Skip {root.name} view {view_id}: {e}")
                    continue

                H, W = self.target_res
                dummy_img = torch.zeros(1, 1, H, W)
                img = self._load_img(meta["images_all"][view_id])
                c2w_gt = meta["C2W_all"][view_id]
                c2w_noisy = meta["C2W_noisy"][view_id]
                norm_value = meta.get("norm_value", None)
                if norm_value is not None:
                    img = img / norm_value

                yield {
                    "context": {
                        "image": dummy_img,
                        "voxels": vox.unsqueeze(0),             # [1, P, 8, 8, 8, 4]
                        "coords": coords_t.unsqueeze(0),        # [1, P, 8, 8, 8, 3]
                        "coords_world": coords_t.unsqueeze(0),
                        "centers": centers_t.unsqueeze(0),      # [1, P, 3]
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                        "world_min": meta["world_min_t"].unsqueeze(0),
                        "voxel_size": meta["voxel_size_t"].unsqueeze(0),
                        "dataset_idx": torch.tensor([di]),
                    },
                    "_va_phase": torch.tensor(0),
                    "_va_dataset_key": root.name,
                    "_va_view_idx": torch.tensor(vi),
                    "_va_total_views": torch.tensor(n_views),
                    "_va_block_centers": centers_t,            # [P, 3] for block tracking
                    "_va_world_min": meta["world_min_t"],
                    "_va_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_va_grid_shape": gv_grid_shape,
                    "_va_fov_x": gv_fov_x,
                    "_va_fov_z": gv_fov_z,
                    "_va_supervision_view_id": torch.tensor(view_id),
                    "_va_supervision_image": img,
                    "_va_supervision_extrinsics": c2w_gt,
                    "_va_supervision_extrinsics_gt": c2w_gt,
                    "_va_supervision_extrinsics_noisy": c2w_noisy,
                    "_va_supervision_intrinsics": meta["K"],
                    "_va_supervision_near": self.near,
                    "_va_supervision_far": self.far,
                    "_va_source_pose_noise_enabled": torch.tensor(
                        bool(meta["source_pose_noise"]["enabled"])
                    ),
                    "_va_source_pose_noise_translation_std_mm": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "translation_std_mm_per_axis"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                    "_va_source_pose_noise_rotation_std_deg": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "rotation_std_deg_per_axis"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                    "_va_source_pose_noise_seed": torch.tensor(
                        int(meta["source_pose_noise"]["seed"]),
                        dtype=torch.long,
                    ),
                    "_va_source_pose_noise_realized_translation_rms_mm": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "realized_translation_rms_mm"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                    "_va_source_pose_noise_realized_rotation_rms_deg": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "realized_rotation_rms_deg"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                }

            # =============  Phase 1: RENDER  =============
            for vi, view_id in enumerate(meta["view_ids"]):
                img = self._load_img(meta["images_all"][view_id])
                c2w = meta["C2W_all"][view_id:view_id + 1]  # [1, 4, 4]
                ctx_img = self._render_voxel_slice(view_id, meta)

                norm_value = meta.get("norm_value", None)
                if norm_value is not None:
                    img = img / norm_value

                yield {
                    "context": {
                        "image": ctx_img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "target": {
                        "image": img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "scene": f"{root.name}/view_{view_id:06d}",
                    "_va_phase": torch.tensor(1),
                    "_va_dataset_key": root.name,
                    "_va_view_idx": torch.tensor(vi),
                    "_va_total_views": torch.tensor(n_views),
                    "_va_world_min": meta["world_min_t"],
                    "_va_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_va_grid_shape": gv_grid_shape,
                    "_va_fov_x": gv_fov_x,
                    "_va_fov_z": gv_fov_z,
                }

    def _iter_test_view_aligned_novel_view(self):
        """Build a fused scene from sampled views, then evaluate skipped raw views."""
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.id != 0:
            return

        for di, root in enumerate(self.data_roots):
            meta = self._load_dataset_meta(root)
            source_view_ids = list(meta["view_ids"])
            source_view_set = set(source_view_ids)
            raw_total_views = min(len(meta["images_all"]), int(meta["C2W_all"].shape[0]))
            novel_view_ids = [
                view_id for view_id in range(raw_total_views)
                if view_id not in source_view_set
            ]
            novel_modulo = getattr(self.cfg, "view_aligned_novel_view_modulo", None)
            novel_remainder = getattr(self.cfg, "view_aligned_novel_view_remainder", None)
            if novel_modulo is not None and novel_remainder is not None:
                novel_modulo = int(novel_modulo)
                novel_remainder = int(novel_remainder)
                if novel_modulo <= 0:
                    raise ValueError(
                        "view_aligned_novel_view_modulo must be positive, "
                        f"got {novel_modulo}"
                    )
                novel_view_ids = [
                    view_id for view_id in novel_view_ids
                    if view_id % novel_modulo == novel_remainder
                ]

            voxel_size = meta["voxel_size"]
            bbox = meta["bbox"]
            gv_fov_x = torch.tensor(bbox.get("fov_x", [-0.02, 0.02]), dtype=torch.float32)
            gv_fov_z = torch.tensor(bbox.get("fov_z", [0.0, 0.077]), dtype=torch.float32)
            gv_grid_shape = torch.tensor(bbox["grid_shape"], dtype=torch.long)

            if self.cfg.evaluation_target_limit > 0:
                novel_view_ids = novel_view_ids[:self.cfg.evaluation_target_limit]
            logger.info(
                f"[VA-NOVEL] Dataset {root.name}: "
                f"{len(source_view_ids)} source views, {len(novel_view_ids)} novel views"
            )

            if not novel_view_ids:
                logger.warning(f"[VA-NOVEL] Dataset {root.name}: no novel views found, skip")
                continue

            for vi, view_id in enumerate(source_view_ids):
                try:
                    centers, coords, patch_w = self._load_patch(
                        view_id, meta["patch_dir"], meta["world_min"]
                    )
                    if meta["source_pose_noise"].get("enabled", False):
                        centers, coords = self._warp_source_patch_for_pose_noise(
                            meta,
                            view_id,
                            centers,
                            patch_w,
                        )
                    vox = self._gather_patch_voxels(
                        centers, patch_w, meta["voxel_grid"],
                        meta["voxel_size"], meta["world_min"]
                    )
                    centers_t = torch.tensor(centers, dtype=torch.float32)
                    coords_t = torch.tensor(coords, dtype=torch.float32)
                except Exception as e:
                    logger.error(f"[VA-NOVEL] Skip {root.name} source view {view_id}: {e}")
                    continue

                H, W = self.target_res
                dummy_img = torch.zeros(1, 1, H, W)
                img = self._load_img(meta["images_all"][view_id])
                c2w_gt = meta["C2W_all"][view_id]
                c2w_noisy = meta["C2W_noisy"][view_id]
                norm_value = meta.get("norm_value", None)
                if norm_value is not None:
                    img = img / norm_value

                sample = {
                    "context": {
                        "image": dummy_img,
                        "voxels": vox.unsqueeze(0),
                        "coords": coords_t.unsqueeze(0),
                        "coords_world": coords_t.unsqueeze(0),
                        "centers": centers_t.unsqueeze(0),
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                        "world_min": meta["world_min_t"].unsqueeze(0),
                        "voxel_size": meta["voxel_size_t"].unsqueeze(0),
                        "dataset_idx": torch.tensor([di]),
                    },
                    "_va_phase": torch.tensor(0),
                    "_va_dataset_key": root.name,
                    "_va_view_idx": torch.tensor(vi),
                    "_va_total_views": torch.tensor(len(source_view_ids)),
                    "_va_source_total_views": torch.tensor(len(source_view_ids)),
                    "_va_novel_total_views": torch.tensor(len(novel_view_ids)),
                    "_va_novel_eval": torch.tensor(True),
                    "_va_block_centers": centers_t,
                    "_va_world_min": meta["world_min_t"],
                    "_va_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_va_grid_shape": gv_grid_shape,
                    "_va_fov_x": gv_fov_x,
                    "_va_fov_z": gv_fov_z,
                    "_va_supervision_view_id": torch.tensor(view_id),
                    "_va_supervision_image": img,
                    "_va_supervision_extrinsics": c2w_gt,
                    "_va_supervision_extrinsics_gt": c2w_gt,
                    "_va_supervision_extrinsics_noisy": c2w_noisy,
                    "_va_supervision_intrinsics": meta["K"],
                    "_va_supervision_near": self.near,
                    "_va_supervision_far": self.far,
                    "_va_source_pose_noise_enabled": torch.tensor(
                        bool(meta["source_pose_noise"]["enabled"])
                    ),
                    "_va_source_pose_noise_translation_std_mm": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "translation_std_mm_per_axis"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                    "_va_source_pose_noise_rotation_std_deg": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "rotation_std_deg_per_axis"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                    "_va_source_pose_noise_seed": torch.tensor(
                        int(meta["source_pose_noise"]["seed"]),
                        dtype=torch.long,
                    ),
                    "_va_source_pose_noise_realized_translation_rms_mm": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "realized_translation_rms_mm"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                    "_va_source_pose_noise_realized_rotation_rms_deg": torch.tensor(
                        float(
                            meta["source_pose_noise"][
                                "realized_rotation_rms_deg"
                            ]
                        ),
                        dtype=torch.float32,
                    ),
                }

                if vi + 1 == len(source_view_ids):
                    pseudo_extrinsics = torch.stack(
                        [meta["C2W_all"][pseudo_view_id] for pseudo_view_id in novel_view_ids],
                        dim=0,
                    )
                    sample["_va_pseudo_pose_view_ids"] = torch.tensor(novel_view_ids, dtype=torch.long)
                    sample["_va_pseudo_pose_extrinsics"] = pseudo_extrinsics
                    sample["_va_pseudo_pose_intrinsics"] = meta["K"].unsqueeze(0).expand(len(novel_view_ids), -1, -1)
                    sample["_va_pseudo_pose_near"] = self.near.unsqueeze(0).expand(len(novel_view_ids), -1)
                    sample["_va_pseudo_pose_far"] = self.far.unsqueeze(0).expand(len(novel_view_ids), -1)

                yield sample

            for novel_idx, view_id in enumerate(novel_view_ids):
                img = self._load_img(meta["images_all"][view_id])
                c2w = meta["C2W_all"][view_id:view_id + 1]
                ctx_img = self._render_voxel_slice(view_id, meta)

                norm_value = meta.get("norm_value", None)
                if norm_value is not None:
                    img = img / norm_value

                yield {
                    "context": {
                        "image": ctx_img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "target": {
                        "image": img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "scene": f"{root.name}/novel_view_{view_id:06d}",
                    "_va_phase": torch.tensor(1),
                    "_va_dataset_key": root.name,
                    "_va_view_idx": torch.tensor(novel_idx),
                    "_va_total_views": torch.tensor(len(novel_view_ids)),
                    "_va_source_total_views": torch.tensor(len(source_view_ids)),
                    "_va_novel_total_views": torch.tensor(len(novel_view_ids)),
                    "_va_novel_eval": torch.tensor(True),
                    "_va_raw_view_id": torch.tensor(view_id),
                    "_va_world_min": meta["world_min_t"],
                    "_va_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_va_grid_shape": gv_grid_shape,
                    "_va_fov_x": gv_fov_x,
                    "_va_fov_z": gv_fov_z,
                }

    def _iter_test(self):
        """Test mode: sequentially iterate through all datasets and all views (one view per sample)."""
        # Build complete sample list
        all_samples = []
        for di, root in enumerate(self.data_roots):
            meta = self._load_dataset_meta(root)
            total_views = len(meta["view_ids"])
            for local_view_idx, view_id in enumerate(meta["view_ids"]):
                all_samples.append((di, root, view_id, local_view_idx, total_views))
        
        logger.info(f"[Dataset-v2] Test mode: {len(all_samples)} total view samples")
        
        # Worker sharding for multi-process data loading
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            total = len(all_samples)
            per_worker = (total + worker_info.num_workers - 1) // worker_info.num_workers
            start = worker_info.id * per_worker
            end = min(start + per_worker, total)
            all_samples = all_samples[start:end]
            logger.info(f"[Dataset-v2] Worker {worker_info.id}: samples [{start}:{end})")
        
        for dataset_idx, root, view_id, local_view_idx, total_views in all_samples:
            meta = self._load_dataset_meta(root)
            
            try:
                centers, coords, patch_w = self._load_patch(
                    view_id, meta["patch_dir"], meta["world_min"]
                )
                vox = self._gather_patch_voxels(
                    centers, patch_w, meta["voxel_grid"],
                    meta["voxel_size"], meta["world_min"]
                )
                centers_t = torch.tensor(centers, dtype=torch.float32)
                coords_t = torch.tensor(coords, dtype=torch.float32)
            except Exception as e:
                logger.error(f"Test: skip {root.name} view {view_id}: {e}")
                continue
            
            # No masking in test
            vox_masked = vox.clone()
            mask_indices = torch.zeros(vox.shape[0], dtype=torch.bool)
            
            # Load image and pose
            img = self._load_img(meta["images_all"][view_id])
            c2w = meta["C2W_all"][view_id:view_id + 1]  # [1, 4, 4]
            ctx_img = self._render_voxel_slice(view_id, meta)
            
            # normalization
            norm_value = meta.get("norm_value", None)
            if norm_value is not None:
                img = img / norm_value
            
            scene_name = f"{root.name}/view_{view_id:06d}"
            
            yield {
                "context": {
                    "image": ctx_img.unsqueeze(0),                          # [1, 1, H, W]
                    "index": torch.tensor([view_id]),                       # [1]
                    "extrinsics": c2w,                                      # [1, 4, 4]
                    "intrinsics": meta["K"].unsqueeze(0),                   # [1, 3, 3]
                    "near": self.near.unsqueeze(0),                         # [1, 1]
                    "far": self.far.unsqueeze(0),                           # [1, 1]
                    "voxels": vox_masked.unsqueeze(0),                      # [1, P, 8, 8, 8, 4]
                    "coords": coords_t.unsqueeze(0),                        # [1, P, 8, 8, 8, 3]
                    "coords_world": coords_t.unsqueeze(0),                  # [1, P, 8, 8, 8, 3]
                    "centers": centers_t.unsqueeze(0),                      # [1, P, 3]
                    "world_min": meta["world_min_t"].unsqueeze(0),          # [1, 3]
                    "voxel_size": meta["voxel_size_t"].unsqueeze(0),        # [1, 1]
                    "dataset_idx": torch.tensor([dataset_idx]),             # [1]
                },
                "target": {
                    "image": img.unsqueeze(0),                              # [1, 1, H, W]
                    "index": torch.tensor([view_id]),                       # [1]
                    "extrinsics": c2w,                                      # [1, 4, 4]
                    "intrinsics": meta["K"].unsqueeze(0),                   # [1, 3, 3]
                    "near": self.near.unsqueeze(0),                         # [1, 1]
                    "far": self.far.unsqueeze(0),                           # [1, 1]
                },
                "voxels_target": vox.unsqueeze(0),                         # [1, P, 8, 8, 8, 4]
                "mask_indices": mask_indices.unsqueeze(0),                  # [1, P]
                "scene": scene_name,
                "_sv_dataset_key": root.name,
                "_sv_view_idx": torch.tensor(local_view_idx, dtype=torch.long),
                "_sv_total_views": torch.tensor(total_views, dtype=torch.long),
            }

    def _iter_test_streaming_local_update(self):
        """Causally fuse source windows and emit dirty-block V2G requests.

        Phase 0 samples contain only blocks touched by the latest source window
        (or all active blocks for the cumulative-full reference mode).  Phase 1
        samples render held-out targets from the persistent Gaussian block store.
        """
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.id != 0:
            return

        window_size = max(1, int(getattr(self.cfg, "streaming_window_size", 10)))
        source_modulo = max(1, int(getattr(self.cfg, "streaming_source_modulo", 5)))
        source_remainder = int(
            getattr(self.cfg, "streaming_source_remainder", 0)
        ) % source_modulo
        target_modulo = max(1, int(getattr(self.cfg, "streaming_target_modulo", 5)))
        target_remainder = int(
            getattr(self.cfg, "streaming_target_remainder", 3)
        ) % target_modulo
        max_windows = int(getattr(self.cfg, "streaming_max_windows", -1))
        eval_per_window = int(
            getattr(self.cfg, "streaming_eval_targets_per_window", 1)
        )
        eval_all_final = bool(
            getattr(self.cfg, "streaming_eval_all_final", False)
        )
        final_target_limit = int(
            getattr(self.cfg, "streaming_final_target_limit", -1)
        )
        chunk_size = max(
            1, int(getattr(self.cfg, "streaming_block_chunk_size", 512))
        )
        view_batch_size = max(
            1, int(getattr(self.cfg, "streaming_view_batch_size", 4))
        )
        update_mode = str(
            getattr(self.cfg, "streaming_update_mode", "local")
        ).strip().lower()
        if update_mode not in {"local", "full", "final_full", "final_va"}:
            raise ValueError(
                "streaming_update_mode must be local, full, final_full, or final_va, "
                f"got {update_mode}"
            )
        source_image_order = str(
            getattr(self.cfg, "streaming_source_image_order", "pose")
        ).strip().lower()
        if source_image_order not in {"pose", "lexicographic"}:
            raise ValueError(
                "streaming_source_image_order must be pose or lexicographic, "
                f"got {source_image_order}"
            )
        source_resize = str(
            getattr(self.cfg, "streaming_source_resize", "bilinear")
        ).strip().lower()
        if source_resize not in {"bilinear", "pil_default"}:
            raise ValueError(
                "streaming_source_resize must be bilinear or pil_default, "
                f"got {source_resize}"
            )
        configured_fusion_res = getattr(
            self.cfg, "streaming_fusion_res", None
        )
        fusion_res = (
            tuple(int(v) for v in configured_fusion_res)
            if configured_fusion_res is not None
            else tuple(int(v) for v in self.target_res)
        )
        if len(fusion_res) != 2 or min(fusion_res) <= 0:
            raise ValueError(
                "streaming_fusion_res must be [H, W] with positive entries"
            )
        projection_mode = str(
            getattr(self.cfg, "streaming_projection_mode", "runtime_f32")
        ).strip().lower()
        quantize_uint8 = bool(
            getattr(self.cfg, "streaming_quantize_uint8", False)
        )

        for di, root in enumerate(self.data_roots):
            meta = self._load_dataset_meta(root)
            source_image_paths = meta["images_all"]
            if source_image_order == "lexicographic":
                source_image_paths = sorted((root / "images").glob("*.png"))

            def load_stream_source_image(view_id: int) -> torch.Tensor:
                path = source_image_paths[view_id]
                fusion_h, fusion_w = fusion_res
                if source_resize == "bilinear":
                    image_np = np.asarray(
                        Image.open(path).convert("L"), dtype=np.float32
                    )
                    image = torch.from_numpy(image_np / 255.0)[None, None]
                    return F.interpolate(
                        image,
                        size=(fusion_h, fusion_w),
                        mode="bilinear",
                        align_corners=False,
                    )[0]
                image_np = np.asarray(
                    Image.open(path).convert("L").resize(
                        (fusion_w, fusion_h)
                    ),
                    dtype=np.float32,
                )
                return torch.from_numpy(image_np / 255.0).unsqueeze(0)

            raw_total = min(
                len(meta["images_all"]), int(meta["C2W_all"].shape[0])
            )
            source_ids = [
                view_id
                for view_id in range(raw_total)
                if view_id % source_modulo == source_remainder
            ]
            target_ids = [
                view_id
                for view_id in range(raw_total)
                if view_id % target_modulo == target_remainder
            ]
            windows = [
                source_ids[start : start + window_size]
                for start in range(0, len(source_ids), window_size)
            ]
            if max_windows > 0:
                windows = windows[:max_windows]
            if not windows:
                raise ValueError(f"No streaming source windows for {root}")

            bbox = meta["bbox"]
            generation_device = str(
                getattr(self.cfg, "streaming_generation_device", "cuda")
            )
            processed_source_ids = [view_id for window in windows for view_id in window]
            reaches_stream_end = bool(
                processed_source_ids
                and processed_source_ids[-1] == source_ids[-1]
            )
            stream_poses = meta.get("C2W_all_f64", meta["C2W_all"])
            stream_world_min, stream_world_max, stream_grid_shape = (
                StreamingVoxelAccumulator.bbox_from_poses(
                    stream_poses[processed_source_ids],
                    target_res=fusion_res,
                    fov_x=bbox.get("fov_x", [-0.02, 0.02]),
                    fov_z=bbox.get("fov_z", [0.0, 0.077]),
                    voxel_size=float(bbox["voxel_size"]),
                    device=generation_device,
                )
            )
            state = StreamingVoxelAccumulator(
                world_min=stream_world_min,
                grid_shape=stream_grid_shape,
                voxel_size=float(bbox["voxel_size"]),
                fov_x=bbox.get("fov_x", [-0.02, 0.02]),
                fov_z=bbox.get("fov_z", [0.0, 0.077]),
                target_res=fusion_res,
                thickness=float(
                    bbox.get("thickness", bbox["voxel_size"])
                    or bbox["voxel_size"]
                ),
                search_radius=float(
                    bbox.get("sdw_search_radius", bbox["voxel_size"])
                    or bbox["voxel_size"]
                ),
                decay_alpha=float(bbox.get("sdw_decay_alpha", 5.0) or 5.0),
                norm_value=meta.get("norm_value"),
                block_voxels=8,
                support_expansion=float(
                    getattr(self.cfg, "streaming_block_expansion", 0.01)
                ),
                projection_mode=projection_mode,
                quantize_uint8=quantize_uint8,
                device=generation_device,
            )
            cumulative_fusion_ms = 0.0
            logger.info(
                f"[STREAM] {root.name}: sources={len(source_ids)}, "
                f"targets={len(target_ids)}, windows={len(windows)}, "
                f"L={window_size}, update_mode={update_mode}, "
                f"source_image_order={source_image_order}, "
                f"source_resize={source_resize}, fusion_res={fusion_res}, "
                f"projection_mode={projection_mode}, "
                f"quantize_uint8={quantize_uint8}"
            )
            previous_end = -1
            previous_active_voxels = 0
            for window_index, window_ids in enumerate(windows):
                is_final_window = window_index + 1 == len(windows)
                fusion_t0 = time.perf_counter()
                update = state.add_window(
                    window_ids,
                    stream_poses,
                    load_stream_source_image,
                    view_batch_size=view_batch_size,
                )
                expected_observed_sources = min(
                    (window_index + 1) * window_size, len(processed_source_ids)
                )
                if len(state.observed_camera_centers) != expected_observed_sources:
                    raise RuntimeError(
                        "Streaming voxel accumulator lost or duplicated source "
                        f"history at window {window_index}: expected "
                        f"{expected_observed_sources}, got "
                        f"{len(state.observed_camera_centers)}"
                    )
                if update.active_voxels < previous_active_voxels:
                    raise RuntimeError(
                        "Persistent voxel support shrank between windows: "
                        f"{previous_active_voxels} -> {update.active_voxels}"
                    )
                previous_active_voxels = update.active_voxels
                fusion_ms = (time.perf_counter() - fusion_t0) * 1000.0
                cumulative_fusion_ms += fusion_ms

                # Fair final-state reference: keep the online-fused voxel state,
                # but recover the historical view-aligned (VA) V2G semantics.
                # Each source view predicts the blocks in its expanded FOV and
                # the regular VA handler averages repeated block predictions.
                if update_mode == "final_va":
                    if not is_final_window:
                        continue

                    norm_value = meta.get("norm_value")
                    gv_grid_shape = stream_grid_shape.clone().detach().long()
                    gv_fov_x = torch.tensor(
                        bbox.get("fov_x", [-0.02, 0.02]), dtype=torch.float32
                    )
                    gv_fov_z = torch.tensor(
                        bbox.get("fov_z", [0.0, 0.077]), dtype=torch.float32
                    )
                    logger.info(
                        f"[STREAM][FINAL-VA] {root.name}: online voxel finalised "
                        f"with {update.active_voxels} active voxels; encoding "
                        f"{len(processed_source_ids)} source-view FOVs"
                    )

                    for va_index, view_id in enumerate(processed_source_ids):
                        keys = state.support_blocks_for_poses(
                            stream_poses[view_id : view_id + 1]
                        ).cpu()
                        centers, coords, voxels = state.gather_blocks(keys)
                        h, w = self.target_res
                        source_image = self._load_img(meta["images_all"][view_id])
                        if norm_value is not None:
                            source_image = source_image / norm_value
                        yield {
                            "context": {
                                "image": torch.zeros(1, 1, h, w),
                                "voxels": voxels.unsqueeze(0),
                                "coords": coords.unsqueeze(0),
                                "coords_world": coords.unsqueeze(0),
                                "centers": centers.unsqueeze(0),
                                "intrinsics": meta["K"].unsqueeze(0),
                                "near": self.near.unsqueeze(0),
                                "far": self.far.unsqueeze(0),
                                "world_min": stream_world_min.float().unsqueeze(0),
                                "voxel_size": meta["voxel_size_t"].unsqueeze(0),
                                "dataset_idx": torch.tensor([di]),
                            },
                            "_va_phase": torch.tensor(0),
                            "_va_dataset_key": root.name,
                            "_va_view_idx": torch.tensor(va_index),
                            "_va_total_views": torch.tensor(len(processed_source_ids)),
                            "_va_block_centers": centers,
                            "_va_world_min": stream_world_min.float(),
                            "_va_voxel_size": meta["voxel_size_t"],
                            "_va_grid_shape": gv_grid_shape,
                            "_va_fov_x": gv_fov_x,
                            "_va_fov_z": gv_fov_z,
                            "_va_supervision_view_id": torch.tensor(view_id),
                            "_va_supervision_image": source_image,
                            "_va_supervision_extrinsics": meta["C2W_all"][view_id],
                            "_va_supervision_intrinsics": meta["K"],
                            "_va_supervision_near": self.near,
                            "_va_supervision_far": self.far,
                        }

                    final_targets = list(target_ids)
                    if final_target_limit > 0:
                        final_targets = final_targets[-final_target_limit:]
                    for va_index, view_id in enumerate(final_targets):
                        image = self._load_img(meta["images_all"][view_id])
                        if norm_value is not None:
                            image = image / norm_value
                        c2w = meta["C2W_all"][view_id : view_id + 1]
                        h, w = self.target_res
                        yield {
                            "context": {
                                "image": torch.zeros(1, 1, h, w),
                                "index": torch.tensor([view_id]),
                                "extrinsics": c2w,
                                "intrinsics": meta["K"].unsqueeze(0),
                                "near": self.near.unsqueeze(0),
                                "far": self.far.unsqueeze(0),
                            },
                            "target": {
                                "image": image.unsqueeze(0),
                                "index": torch.tensor([view_id]),
                                "extrinsics": c2w,
                                "intrinsics": meta["K"].unsqueeze(0),
                                "near": self.near.unsqueeze(0),
                                "far": self.far.unsqueeze(0),
                            },
                            "scene": f"{root.name}/stream_final_va_v{view_id:06d}",
                            "_va_phase": torch.tensor(1),
                            "_va_dataset_key": root.name,
                            "_va_view_idx": torch.tensor(va_index),
                            "_va_total_views": torch.tensor(len(final_targets)),
                            "_va_raw_view_id": torch.tensor(view_id),
                            "_va_world_min": stream_world_min.float(),
                            "_va_voxel_size": meta["voxel_size_t"],
                            "_va_grid_shape": gv_grid_shape,
                            "_va_fov_x": gv_fov_x,
                            "_va_fov_z": gv_fov_z,
                        }
                    continue

                if update_mode == "local":
                    supported_dirty_blocks = state.filter_supported_blocks(
                        update.dirty_block_keys
                    )
                    block_keys = torch.unique(
                        torch.cat(
                            [
                                supported_dirty_blocks,
                                update.new_support_block_keys,
                            ],
                            dim=0,
                        ),
                        dim=0,
                        sorted=True,
                    )
                else:
                    block_keys = state.support_block_keys()
                emit_v2g = update_mode != "final_full" or is_final_window
                if block_keys.numel() == 0:
                    raise RuntimeError(
                        f"Streaming window {window_index} produced no active blocks"
                    )
                norm_value = meta.get("norm_value")
                if emit_v2g:
                    chunk_count = (len(block_keys) + chunk_size - 1) // chunk_size
                    supervision_ids = (
                        source_ids[: (window_index + 1) * window_size]
                        if update_mode == "final_full"
                        else window_ids
                    )
                    source_images = torch.stack(
                        [
                            self._load_img(meta["images_all"][vid])
                            for vid in supervision_ids
                        ],
                        dim=0,
                    )
                    if norm_value is not None:
                        source_images = source_images / norm_value

                    for chunk_index, start in enumerate(
                        range(0, len(block_keys), chunk_size)
                    ):
                        keys = block_keys[start : start + chunk_size]
                        centers, coords, voxels = state.gather_blocks(keys)
                        last_chunk = chunk_index + 1 == chunk_count
                        h, w = self.target_res
                        sample = {
                            "context": {
                                "image": torch.zeros(1, 1, h, w),
                                "voxels": voxels.unsqueeze(0),
                                "coords": coords.unsqueeze(0),
                                "coords_world": coords.unsqueeze(0),
                                "centers": centers.unsqueeze(0),
                                "intrinsics": meta["K"].unsqueeze(0),
                                "near": self.near.unsqueeze(0),
                                "far": self.far.unsqueeze(0),
                                "world_min": stream_world_min.float().unsqueeze(0),
                                "voxel_size": meta["voxel_size_t"].unsqueeze(0),
                                "dataset_idx": torch.tensor([di]),
                            },
                            "_stream_phase": torch.tensor(0),
                            "_stream_dataset_key": root.name,
                            "_stream_window_index": torch.tensor(window_index),
                            "_stream_total_windows": torch.tensor(len(windows)),
                            "_stream_chunk_index": torch.tensor(chunk_index),
                            "_stream_total_chunks": torch.tensor(chunk_count),
                            "_stream_chunk_last": torch.tensor(last_chunk),
                            "_stream_reset_store": torch.tensor(
                                update_mode in {"full", "final_full"}
                                and chunk_index == 0
                            ),
                            "_stream_update_mode": update_mode,
                            "_stream_block_keys": keys,
                            "_stream_block_centers": centers,
                            "_stream_dirty_voxels": torch.tensor(
                                update.dirty_voxels
                            ),
                            "_stream_written_voxels": torch.tensor(
                                update.written_voxels
                            ),
                            "_stream_direction_dirty_voxels": torch.tensor(
                                update.direction_dirty_voxels
                            ),
                            "_stream_active_voxels": torch.tensor(
                                update.active_voxels
                            ),
                            "_stream_dirty_blocks": torch.tensor(
                                len(update.dirty_block_keys)
                            ),
                            "_stream_selected_blocks": torch.tensor(
                                len(block_keys)
                            ),
                            "_stream_support_blocks": torch.tensor(
                                update.support_blocks
                            ),
                            "_stream_new_support_blocks": torch.tensor(
                                len(update.new_support_block_keys)
                            ),
                            "_stream_fusion_ms": torch.tensor(
                                fusion_ms, dtype=torch.float64
                            ),
                            "_stream_fusion_ms_cumulative": torch.tensor(
                                cumulative_fusion_ms, dtype=torch.float64
                            ),
                            "_stream_world_min": stream_world_min.float(),
                            "_stream_world_max": stream_world_max.float(),
                            "_stream_voxel_size": meta["voxel_size_t"],
                            "_stream_grid_shape": stream_grid_shape.clone()
                            .detach()
                            .long(),
                            "_stream_fov_x": torch.tensor(
                                bbox.get("fov_x", [-0.02, 0.02]),
                                dtype=torch.float32,
                            ),
                            "_stream_fov_z": torch.tensor(
                                bbox.get("fov_z", [0.0, 0.077]),
                                dtype=torch.float32,
                            ),
                        }
                        if last_chunk:
                            sample.update(
                                {
                                    "_stream_new_source_view_ids": torch.tensor(
                                        supervision_ids, dtype=torch.long
                                    ),
                                    "_stream_new_source_images": source_images,
                                    "_stream_new_source_extrinsics": meta["C2W_all"][
                                        supervision_ids
                                    ],
                                    "_stream_new_source_intrinsics": meta["K"]
                                    .unsqueeze(0)
                                    .expand(len(supervision_ids), -1, -1),
                                }
                            )
                        yield sample

                current_end = int(window_ids[-1])
                # Window-delayed streaming evaluation: each held-out target is
                # assigned exactly once to the newly completed source window.
                # The final window also owns trailing targets after its last
                # source (e.g. URS18 raw target 2143 after source 2140); those
                # targets use no future source and must not be silently lost.
                if is_final_window and reaches_stream_end:
                    eligible = [
                        target_id for target_id in target_ids
                        if previous_end < target_id
                    ]
                else:
                    eligible = [
                        target_id
                        for target_id in target_ids
                        if previous_end < target_id <= current_end
                    ]
                if is_final_window and eval_all_final:
                    eligible = list(target_ids)
                    if final_target_limit > 0:
                        eligible = eligible[-final_target_limit:]
                elif eval_per_window >= 0:
                    eligible = eligible[-eval_per_window:] if eval_per_window else []
                previous_end = current_end
                for target_index, view_id in enumerate(eligible):
                    image = self._load_img(meta["images_all"][view_id])
                    if norm_value is not None:
                        image = image / norm_value
                    c2w = meta["C2W_all"][view_id : view_id + 1]
                    last_render = is_final_window and target_index + 1 == len(eligible)
                    h, w = self.target_res
                    yield {
                        "context": {
                            "image": torch.zeros(1, 1, h, w),
                            "index": torch.tensor([view_id]),
                            "extrinsics": c2w,
                            "intrinsics": meta["K"].unsqueeze(0),
                            "near": self.near.unsqueeze(0),
                            "far": self.far.unsqueeze(0),
                        },
                        "target": {
                            "image": image.unsqueeze(0),
                            "index": torch.tensor([view_id]),
                            "extrinsics": c2w,
                            "intrinsics": meta["K"].unsqueeze(0),
                            "near": self.near.unsqueeze(0),
                            "far": self.far.unsqueeze(0),
                        },
                        "scene": f"{root.name}/stream_w{window_index:04d}_v{view_id:06d}",
                        "_stream_phase": torch.tensor(1),
                        "_stream_dataset_key": root.name,
                        "_stream_window_index": torch.tensor(window_index),
                        "_stream_total_windows": torch.tensor(len(windows)),
                        "_stream_update_mode": update_mode,
                        "_stream_raw_view_id": torch.tensor(view_id),
                        "_stream_window_source_start": torch.tensor(
                            int(window_ids[0])
                        ),
                        "_stream_window_source_end": torch.tensor(current_end),
                        "_stream_cumulative_sources": torch.tensor(
                            min((window_index + 1) * window_size, len(source_ids))
                        ),
                        "_stream_total_sources": torch.tensor(len(source_ids)),
                        "_stream_window_target_count": torch.tensor(len(eligible)),
                        "_stream_last_sample": torch.tensor(last_render),
                    }

    def _select_novel_view_ids(
        self,
        source_view_ids: list[int],
        raw_total_views: int,
    ) -> list[int]:
        """Return skipped raw view ids, with optional deterministic sub-sampling."""
        source_view_set = set(int(v) for v in source_view_ids)
        novel_view_ids = [
            view_id for view_id in range(int(raw_total_views))
            if view_id not in source_view_set
        ]

        modulo = getattr(self.cfg, "novel_view_modulo", None)
        remainder = getattr(self.cfg, "novel_view_remainder", None)
        if modulo is None:
            modulo = getattr(self.cfg, "view_aligned_novel_view_modulo", None)
        if remainder is None:
            remainder = getattr(self.cfg, "view_aligned_novel_view_remainder", None)
        if modulo is not None and int(modulo) > 0:
            modulo = int(modulo)
            remainder = int(remainder) if remainder is not None else 0
            novel_view_ids = [
                view_id for view_id in novel_view_ids
                if view_id % modulo == remainder % modulo
            ]

        max_views = self.cfg.evaluation_target_limit
        if max_views is not None and int(max_views) > 0:
            novel_view_ids = novel_view_ids[:int(max_views)]

        return novel_view_ids

    def _iter_test_cartesian_novel_volume(self):
        """Cartesian block stitching: predict each occupied block once, then render novel views."""
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.id != 0:
            return

        chunk_size = int(getattr(self.cfg, "cartesian_chunk_size", 300) or 300)

        for di, root in enumerate(self.data_roots):
            meta = self._load_dataset_meta(root)
            source_view_ids = list(meta["view_ids"])
            raw_total_views = min(len(meta["images_all"]), int(meta["C2W_all"].shape[0]))
            novel_view_ids = self._select_novel_view_ids(source_view_ids, raw_total_views)

            if not novel_view_ids:
                logger.warning(f"[GV-NOVEL] Dataset {root.name}: no novel views found, skip")
                continue

            block_indices = self._get_occupied_block_indices(meta)  # [P_occ, 3]
            P_occ = block_indices.shape[0]

            voxel_size = meta["voxel_size"]
            world_min = meta["world_min"]
            block_size = 8 * voxel_size
            n_chunks = (P_occ + chunk_size - 1) // chunk_size

            H, W = self.target_res
            dummy_img = torch.zeros(1, 1, H, W)

            bbox = meta["bbox"]
            gv_fov_x = torch.tensor(bbox.get("fov_x", [-0.02, 0.02]), dtype=torch.float32)
            gv_fov_z = torch.tensor(bbox.get("fov_z", [0.0, 0.077]), dtype=torch.float32)
            gv_grid_shape = torch.tensor(bbox["grid_shape"], dtype=torch.long)

            logger.info(
                f"[GV-NOVEL] Dataset {root.name}: {P_occ} occupied Cartesian blocks, "
                f"{n_chunks} chunks, {len(source_view_ids)} source views, "
                f"{len(novel_view_ids)} novel views"
            )

            # Phase 0: encode every occupied Cartesian block exactly once.
            for ci in range(n_chunks):
                start = ci * chunk_size
                end = min(start + chunk_size, P_occ)
                chunk_bi = block_indices[start:end]

                centers_voxel = chunk_bi * 8 + 4
                centers_world = centers_voxel.astype(np.float64) * voxel_size + world_min
                centers_world = centers_world.astype(np.float32)

                coords = self._coords_from_block_indices(
                    chunk_bi, voxel_size, block_size, world_min
                )
                vox = self._gather_patch_voxels(
                    centers_world, block_size, meta["voxel_grid"],
                    voxel_size, world_min,
                )

                centers_t = torch.tensor(centers_world, dtype=torch.float32)
                coords_t = torch.tensor(coords, dtype=torch.float32)

                sample = {
                    "context": {
                        "image": dummy_img,
                        "voxels": vox.unsqueeze(0),
                        "coords": coords_t.unsqueeze(0),
                        "coords_world": coords_t.unsqueeze(0),
                        "centers": centers_t.unsqueeze(0),
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                        "world_min": meta["world_min_t"].unsqueeze(0),
                        "voxel_size": meta["voxel_size_t"].unsqueeze(0),
                        "dataset_idx": torch.tensor([di]),
                    },
                    "_gv_phase": torch.tensor(0),
                    "_gv_dataset_key": root.name,
                    "_gv_chunk_idx": torch.tensor(ci),
                    "_gv_total_chunks": torch.tensor(n_chunks),
                    "_gv_source_total_views": torch.tensor(len(source_view_ids)),
                    "_gv_novel_total_views": torch.tensor(len(novel_view_ids)),
                    "_gv_novel_eval": torch.tensor(True),
                    "_gv_world_min": meta["world_min_t"],
                    "_gv_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_gv_grid_shape": gv_grid_shape,
                    "_gv_fov_x": gv_fov_x,
                    "_gv_fov_z": gv_fov_z,
                }
                if ci + 1 == n_chunks:
                    source_images = []
                    source_extrinsics = []
                    source_intrinsics = []
                    source_near = []
                    source_far = []
                    for source_view_id in source_view_ids:
                        source_images.append(self._get_target_image(meta, source_view_id))
                        source_extrinsics.append(meta["C2W_all"][source_view_id])
                        source_intrinsics.append(meta["K"])
                        source_near.append(self.near)
                        source_far.append(self.far)

                    sample.update(
                        {
                            "_gv_supervision_view_ids": torch.tensor(source_view_ids, dtype=torch.long),
                            "_gv_supervision_images": torch.stack(source_images, dim=0),
                            "_gv_supervision_extrinsics": torch.stack(source_extrinsics, dim=0),
                            "_gv_supervision_intrinsics": torch.stack(source_intrinsics, dim=0),
                            "_gv_supervision_near": torch.stack(source_near, dim=0),
                            "_gv_supervision_far": torch.stack(source_far, dim=0),
                        }
                    )

                yield sample

            # Phase 1: evaluate the same skipped raw views used by VA-NOVEL.
            for novel_idx, view_id in enumerate(novel_view_ids):
                img = self._get_target_image(meta, view_id)
                c2w = meta["C2W_all"][view_id:view_id + 1]
                ctx_img = self._get_context_image(meta, view_id)

                yield {
                    "context": {
                        "image": ctx_img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "target": {
                        "image": img.unsqueeze(0),
                        "index": torch.tensor([view_id]),
                        "extrinsics": c2w,
                        "intrinsics": meta["K"].unsqueeze(0),
                        "near": self.near.unsqueeze(0),
                        "far": self.far.unsqueeze(0),
                    },
                    "scene": f"{root.name}/cartesian_novel_view_{view_id:06d}",
                    "_gv_phase": torch.tensor(1),
                    "_gv_dataset_key": root.name,
                    "_gv_view_idx": torch.tensor(novel_idx),
                    "_gv_total_views": torch.tensor(len(novel_view_ids)),
                    "_gv_source_total_views": torch.tensor(len(source_view_ids)),
                    "_gv_novel_total_views": torch.tensor(len(novel_view_ids)),
                    "_gv_novel_eval": torch.tensor(True),
                    "_gv_raw_view_id": torch.tensor(view_id),
                    "_gv_world_min": meta["world_min_t"],
                    "_gv_voxel_size": torch.tensor(voxel_size, dtype=torch.float32),
                    "_gv_grid_shape": gv_grid_shape,
                    "_gv_fov_x": gv_fov_x,
                    "_gv_fov_z": gv_fov_z,
                }





# ============================================================
# 别名：保持向后兼容性
# ============================================================

DatasetSlicePatch_GPU = DatasetSlicePatch_GPU_v2
