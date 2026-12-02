import random
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch import Generator, nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

from ..misc.step_tracker import StepTracker
from . import DatasetCfgWrapper, get_dataset
from .types import DataShim, Stage
from .validation_wrapper import ValidationWrapper

logger = logging.getLogger(__name__)


def get_data_shim(encoder: nn.Module) -> DataShim:
    """Get functions that modify the batch. It's sometimes necessary to modify batches
    outside the data loader because GPU computations are required to modify the batch or
    because the modification depends on something outside the data loader.
    """

    shims: list[DataShim] = []
    if hasattr(encoder, "get_data_shim"):
        shims.append(encoder.get_data_shim())

    def combined_shim(batch):
        for shim in shims:
            batch = shim(batch)
        return batch

    return combined_shim


@dataclass
class DataLoaderStageCfg:
    batch_size: int
    num_workers: int
    persistent_workers: bool
    seed: Optional[int]


@dataclass
class DataLoaderCfg:
    train: DataLoaderStageCfg
    test: DataLoaderStageCfg
    val: DataLoaderStageCfg


DatasetShim = Callable[[Dataset, Stage], Dataset]


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


def singleton_safe_collate(batch):
    """Collate function for batch_size=1 that avoids non-resizable storage errors.

    Some ultrasound samples contain tensors backed by storages that PyTorch's default
    worker-side collate path tries to resize when building a shared-memory batch. For
    singleton batches we can safely build the batch dimension explicitly with fresh
    tensors and preserve the original runtime semantics.
    """

    elem = batch[0]

    if isinstance(elem, torch.Tensor):
        return torch.stack([sample.clone() for sample in batch], dim=0)

    if isinstance(elem, np.ndarray):
        return torch.stack(
            [torch.as_tensor(np.array(sample, copy=True)) for sample in batch], dim=0
        )

    if isinstance(elem, Mapping):
        return {key: singleton_safe_collate([sample[key] for sample in batch]) for key in elem}

    if isinstance(elem, tuple) and hasattr(elem, "_fields"):
        return type(elem)(
            *(singleton_safe_collate(list(samples)) for samples in zip(*batch))
        )

    if isinstance(elem, Sequence) and not isinstance(elem, (str, bytes)):
        return [singleton_safe_collate(list(samples)) for samples in zip(*batch)]

    if isinstance(elem, float):
        return torch.tensor(batch, dtype=torch.float64)

    if isinstance(elem, int):
        return torch.tensor(batch)

    return batch


class DataModule(LightningDataModule):
    dataset_cfgs: list[DatasetCfgWrapper]
    data_loader_cfg: DataLoaderCfg
    step_tracker: Optional[StepTracker]
    dataset_shim: DatasetShim
    global_rank: int

    def __init__(
        self,
        dataset_cfgs: list[DatasetCfgWrapper],
        data_loader_cfg: DataLoaderCfg,
        step_tracker: Optional[StepTracker] = None,
        dataset_shim: DatasetShim = lambda dataset, _: dataset,
        global_rank: int = 0,
    ) -> None:
        super().__init__()
        self.dataset_cfgs = dataset_cfgs
        self.data_loader_cfg = data_loader_cfg
        self.step_tracker = step_tracker
        self.dataset_shim = dataset_shim
        self.global_rank = global_rank

    def get_persistent(self, loader_cfg: DataLoaderStageCfg) -> Optional[bool]:
        return None if loader_cfg.num_workers == 0 else loader_cfg.persistent_workers

    def get_generator(self, loader_cfg: DataLoaderStageCfg) -> Optional[torch.Generator]:
        if loader_cfg.seed is None:
            return None
        generator = Generator()
        generator.manual_seed(loader_cfg.seed + self.global_rank)
        return generator

    def get_collate_fn(self, loader_cfg: DataLoaderStageCfg):
        return singleton_safe_collate if loader_cfg.batch_size == 1 else None

    def train_dataloader(self):
        datasets = get_dataset(self.dataset_cfgs, "train", self.step_tracker)
        data_loaders = []
        for dataset in datasets:
            dataset = self.dataset_shim(dataset, "train")
            logger.info(
                "[DataModule] Building train DataLoader "
                f"(pid={os.getpid()}, "
                f"num_workers={self.data_loader_cfg.train.num_workers}, "
                f"persistent_workers={self.get_persistent(self.data_loader_cfg.train)}, "
                f"dataset_type={type(dataset).__name__})"
            )
            data_loaders.append(
                DataLoader(
                    dataset,
                    self.data_loader_cfg.train.batch_size,
                    shuffle=not isinstance(dataset, IterableDataset),
                    num_workers=self.data_loader_cfg.train.num_workers,
                    generator=self.get_generator(self.data_loader_cfg.train),
                    worker_init_fn=worker_init_fn,
                    persistent_workers=self.get_persistent(self.data_loader_cfg.train),
                    collate_fn=self.get_collate_fn(self.data_loader_cfg.train),
                )
            )
        return data_loaders if len(data_loaders) > 1 else data_loaders[0]

    def val_dataloader(self):
        if os.environ.get("NOPO_SPLAT_SKIP_VAL_DATALOADER", "0") == "1":
            logger.info(
                "[DataModule] Skipping val DataLoader because "
                "NOPO_SPLAT_SKIP_VAL_DATALOADER=1"
            )
            return []

        datasets = get_dataset(self.dataset_cfgs, "val", self.step_tracker)
        data_loaders = []
        for dataset in datasets:
            dataset = self.dataset_shim(dataset, "val")
            logger.info(
                "[DataModule] Building val DataLoader "
                f"(pid={os.getpid()}, "
                f"num_workers={self.data_loader_cfg.val.num_workers}, "
                f"persistent_workers={self.get_persistent(self.data_loader_cfg.val)}, "
                f"dataset_type={type(dataset).__name__})"
            )
            data_loaders.append(
                DataLoader(
                    ValidationWrapper(dataset, 1),
                    self.data_loader_cfg.val.batch_size,
                    num_workers=self.data_loader_cfg.val.num_workers,
                    generator=self.get_generator(self.data_loader_cfg.val),
                    worker_init_fn=worker_init_fn,
                    persistent_workers=self.get_persistent(self.data_loader_cfg.val),
                    collate_fn=self.get_collate_fn(self.data_loader_cfg.val),
                )
            )
        return data_loaders if len(data_loaders) > 1 else data_loaders[0]

    def test_dataloader(self):
        datasets = get_dataset(self.dataset_cfgs, "test", self.step_tracker)
        data_loaders = []
        for dataset in datasets:
            dataset = self.dataset_shim(dataset, "test")
            logger.info(
                "[DataModule] Building test DataLoader "
                f"(pid={os.getpid()}, "
                f"num_workers={self.data_loader_cfg.test.num_workers}, "
                f"persistent_workers={self.get_persistent(self.data_loader_cfg.test)}, "
                f"dataset_type={type(dataset).__name__})"
            )
            data_loaders.append(
                DataLoader(
                    dataset,
                    self.data_loader_cfg.test.batch_size,
                    num_workers=self.data_loader_cfg.test.num_workers,
                    generator=self.get_generator(self.data_loader_cfg.test),
                    worker_init_fn=worker_init_fn,
                    persistent_workers=self.get_persistent(self.data_loader_cfg.test),
                    collate_fn=self.get_collate_fn(self.data_loader_cfg.test),
                )
            )
        return data_loaders if len(data_loaders) > 1 else data_loaders[0]
