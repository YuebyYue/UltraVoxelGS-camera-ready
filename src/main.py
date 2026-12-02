import os
from pathlib import Path
from weakref import proxy

import hydra
import torch
import wandb
from colorama import Fore
from jaxtyping import install_import_hook
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.plugins.environments import LightningEnvironment
from lightning.pytorch.plugins.environments import SLURMEnvironment
from omegaconf import DictConfig, OmegaConf

from src.misc.weight_modify import checkpoint_filter_fn
from src.model.distiller import get_distiller

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.misc.wandb_tools import update_checkpoint_path
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


class WeightsOnlyCheckpoint(ModelCheckpoint):
    """Save model parameters on rank zero without optimizer state."""

    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        if trainer.is_global_zero:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            state_dict = {
                k: v.detach().cpu()
                for k, v in trainer.lightning_module.state_dict().items()
            }
            torch.save(
                {
                    "state_dict": state_dict,
                    "global_step": int(trainer.global_step),
                    "epoch": int(trainer.current_epoch),
                },
                filepath,
            )
            for logger in trainer.loggers:
                logger.after_save_checkpoint(proxy(self))
        self._last_global_step_saved = trainer.global_step
        self._last_checkpoint_saved = filepath


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def train(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # Set up the output directory.
    output_dir = Path(
        hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
    )
    print(cyan(f"Saving outputs to {output_dir}."))

    # Set up logging with wandb.
    callbacks = []

    # Get the Slurm job ID from enviroment variable
    slurm_job_id = os.environ.get('SLURM_JOB_ID', 'unknown')
    tags = cfg_dict.wandb.get("tags", [])
    tags += [f"job_id={slurm_job_id}"] if slurm_job_id != "unknown" else []
    if cfg_dict.wandb.mode != "disabled":
        logger = WandbLogger(
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=f"{cfg_dict.wandb.name} ({output_dir.name})",
            tags=tags,
            log_model=False,
            save_dir=output_dir,
            notes=f"outputs/{output_dir.parent.name}/{output_dir.name}",
            config=OmegaConf.to_container(cfg_dict),
        )
        callbacks.append(LearningRateMonitor("step", True))

        # On rank != 0, wandb.run is None.
        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger(output_dir / "local")

    # Set up checkpointing.
    checkpoint_dir = output_dir / "checkpoints"
    if cfg.checkpointing.dir:
        checkpoint_dir = Path(
            os.path.expandvars(os.path.expanduser(cfg.checkpointing.dir))
        )
    checkpoint_callback_cls = (
        WeightsOnlyCheckpoint
        if cfg.checkpointing.lightweight_rank0_save
        else ModelCheckpoint
    )
    checkpoint_callback_kwargs = dict(
        every_n_train_steps=cfg.checkpointing.every_n_train_steps,
        save_top_k=cfg.checkpointing.save_top_k,
        save_weights_only=cfg.checkpointing.save_weights_only,
        monitor=cfg.checkpointing.monitor,
        mode="max",
    )
    callbacks.append(
        checkpoint_callback_cls(
            checkpoint_dir,
            **checkpoint_callback_kwargs,
        )
    )
    callbacks[-1].CHECKPOINT_EQUALS_CHAR = '_'

    # Prepare the checkpoint for loading.
    checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)

    checkpoint_state_dict = None
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if (cfg.checkpointing.load_weights_only or "optimizer_states" not in ckpt) and "state_dict" in ckpt:
            checkpoint_state_dict = ckpt["state_dict"]
            checkpoint_path = None
            if cfg.mode == "train":
                msg = (
                    "Loading checkpoint parameters for train mode; "
                    "loading model weights and starting a new training run."
                )
            else:
                msg = (
                    f"Detected weights-only checkpoint for {cfg.mode} mode; "
                    "loading model weights directly and skipping Lightning "
                    "checkpoint restore."
                )
            print(cyan(msg))

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()

    trainer_devices = cfg.trainer.devices
    if trainer_devices == "auto":
        visible_gpu_count = torch.cuda.device_count()
    elif isinstance(trainer_devices, int):
        visible_gpu_count = trainer_devices
    else:
        raise ValueError(f"Unsupported trainer.devices={trainer_devices!r}")

    slurm_ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    use_distributed = visible_gpu_count > 1 or slurm_ntasks > 1 or cfg.trainer.num_nodes > 1

    cluster_plugins = None
    running_under_slurm = os.environ.get("SLURM_JOB_ID") is not None
    ignore_slurm = os.environ.get("NOPO_SPLAT_IGNORE_SLURM", "0") == "1"
    if cfg.trainer.num_nodes > 1 and running_under_slurm:
        cluster_plugins = [SLURMEnvironment()]
    elif ignore_slurm:
        cluster_plugins = [LightningEnvironment()]

    trainer = Trainer(
        max_epochs=-1,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="gpu",
        logger=logger,
        devices=trainer_devices,
        strategy=(
            "ddp_find_unused_parameters_true"
            if use_distributed
            else "auto"
        ),
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        enable_progress_bar=False,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        plugins=cluster_plugins,
        inference_mode=False if (
            cfg.mode == "test" and (
                cfg.test.align_pose or cfg.test.post_optimization_enable
                or (cfg.test.post_optimization_mode == "test_time_harmonics_beta"
                    and cfg.test.test_time_steps > 0)
            )
        ) else True,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)

    distiller = None
    if cfg.train.distiller:
        distiller = get_distiller(cfg.train.distiller)
        distiller = distiller.eval()

    # Load the encoder weights.
    if cfg.model.encoder.pretrained_weights and cfg.mode == "train":
        weight_path = cfg.model.encoder.pretrained_weights
        ckpt_weights = torch.load(weight_path, map_location='cpu')
        if 'model' in ckpt_weights:
            ckpt_weights = ckpt_weights['model']
            ckpt_weights = checkpoint_filter_fn(ckpt_weights, encoder)
            missing_keys, unexpected_keys = encoder.load_state_dict(ckpt_weights, strict=False)
        elif 'state_dict' in ckpt_weights:
            ckpt_weights = ckpt_weights['state_dict']
            ckpt_weights = {k[8:]: v for k, v in ckpt_weights.items() if k.startswith('encoder.')}
            missing_keys, unexpected_keys = encoder.load_state_dict(ckpt_weights, strict=False)
        elif 'model_state_dict' in ckpt_weights:
            ckpt_weights = ckpt_weights['model_state_dict']
            ckpt_weights = checkpoint_filter_fn(ckpt_weights, encoder)
            missing_keys, unexpected_keys = encoder.load_state_dict(ckpt_weights, strict=False)
        else:
            raise ValueError(f"Invalid checkpoint format: {weight_path}")

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        get_decoder(cfg.model.decoder),
        get_losses(cfg.loss),
        step_tracker,
        distiller=distiller,
    )
    if checkpoint_state_dict is not None:
        missing_keys, unexpected_keys = model_wrapper.load_state_dict(
            checkpoint_state_dict,
            strict=True,
        )
        print(
            cyan(
                f"Loaded weights-only checkpoint into model_wrapper: "
                f"missing_keys={len(missing_keys)}, unexpected_keys={len(unexpected_keys)}"
            )
        )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )

    if cfg.mode == "train":
        if os.environ.get("NOPO_SPLAT_SKIP_VAL_DATALOADER", "0") == "1":
            print(cyan("Training with train_dataloaders only; validation dataloader is disabled."))
            trainer.fit(
                model_wrapper,
                train_dataloaders=data_module.train_dataloader(),
                ckpt_path=checkpoint_path,
            )
        else:
            trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
    else:
        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )


if __name__ == "__main__":
    train()
