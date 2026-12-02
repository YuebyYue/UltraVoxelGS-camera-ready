from dataclasses import fields
from typing import Optional

from torch.utils.data import Dataset

from ..misc.step_tracker import StepTracker
from .types import Stage
from .view_sampler import get_view_sampler
from .dataset_ultrasound_gpu_v2 import DatasetSlicePatch_GPU_v2, DatasetUltrasoundCfg, DatasetUltrasoundCfgWrapper
DATASETS: dict[str, Dataset] = {
    "ultrasound": DatasetSlicePatch_GPU_v2,
}


DatasetCfgWrapper = DatasetUltrasoundCfgWrapper
DatasetCfg = DatasetUltrasoundCfg


def get_dataset(
    cfgs: list[DatasetCfgWrapper],
    stage: Stage,
    step_tracker: Optional[StepTracker],
) -> list[Dataset]:
    datasets = []
    for cfg in cfgs:
        (field,) = fields(type(cfg))
        cfg = getattr(cfg, field.name)

        view_sampler = get_view_sampler(
            cfg.view_sampler,
            stage,
            cfg.overfit_to_scene is not None,
            cfg.cameras_are_circular,
            step_tracker,
        )
        dataset = DATASETS[cfg.name](cfg, stage, view_sampler)
        datasets.append(dataset)

    return datasets
