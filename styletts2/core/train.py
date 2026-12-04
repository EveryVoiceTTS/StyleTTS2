import os
import shutil
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from everyvoice.exceptions import ConfigError, DependencyError, ModelError

if TYPE_CHECKING:
    from ..ev_config import StyleTTS2Config


class TrainingMode(str, Enum):
    first = "first"
    second = "second"
    finetune = "finetune"


def train(
    config: "StyleTTS2Config",
    config_file: str | Path | None,
    mode: TrainingMode,
    precision: str,
    accelerator: str,
    devices: str,
    nodes: int,
    strategy: str,
    auto_resume: bool,
):
    from everyvoice.utils import spinner

    with spinner():
        import torch

        if not torch.cuda.is_available():
            # device="cuda" is assumed in multiple places, so let's just tell the user up front
            # It's also pointless to try on CPU if it takes around a week on GPU...
            raise DependencyError(
                "ERROR: StyleTTS2 training requires a GPU with the cuda accellerator"
            )

        import lightning as L
        from everyvoice.base_cli.checkpoint_io import atomic_checkpoint_io
        from everyvoice.base_cli.checkpoint_resume import (
            check_training_left,
            resolve_resume_ckpt,
            save_requeue_ckpt_to_last,
        )
        from everyvoice.base_cli.helpers import save_configuration_to_log_dir
        from everyvoice.text.lookups import lookuptables_from_config
        from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
        from lightning.pytorch.loggers import TensorBoardLogger
        from lightning.pytorch.plugins.io import TorchCheckpointIO
        from lightning.pytorch.strategies import DDPStrategy

        from ..ev_config.translation import to_native_config
        from ..lightning import StyleTTS2, StyleTTS2DataModule

    ev_config = config
    native_config = to_native_config(ev_config)

    lang2id, _ = lookuptables_from_config(ev_config)
    if ev_config.model.multilingual and not lang2id:
        raise ConfigError(
            "ERROR: model.multilingual is true but no 'language' values were "
            "found in your training/validation filelists."
        )
    native_config["lang2id"] = lang2id

    tr = ev_config.training
    max_epochs = (
        tr.epochs_1st
        if mode == TrainingMode.first
        else tr.epochs_2nd if mode == TrainingMode.second else tr.max_epochs
    )

    log_dir = native_config["log_dir"]
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    # Stage 1 and stage 2 share the same checkpoints dir; name the "last"
    # checkpoint per-mode so stage 2 doesn't replace stage 1's checkpoint.
    mode_ckpt_names = {
        TrainingMode.first: "stage-1-last",
        TrainingMode.second: "stage-2-last",
        TrainingMode.finetune: "finetune-last",
    }
    resume_ckpt = resolve_resume_ckpt(
        auto_resume,
        os.path.join(ckpt_dir, mode_ckpt_names[mode] + ModelCheckpoint.FILE_EXTENSION),
        tr.finetune_checkpoint,
    )
    if (
        resume_ckpt is None
        and tr.finetune_checkpoint
        and not os.path.exists(tr.finetune_checkpoint)
    ):
        raise ModelError(
            f"ERROR: finetune_checkpoint '{tr.finetune_checkpoint}' does not exist."
        )

    os.makedirs(log_dir, exist_ok=True)
    if config_file is not None:
        shutil.copy(str(config_file), os.path.join(log_dir, Path(config_file).name))
    # Log the full in-memory config object as really used, including any
    # --config-args overrides on the CLI or programmatic changes to config
    save_configuration_to_log_dir(ev_config)

    # Stage 1 and stage 2 share the same log_dir; give each mode its own
    # tensorboard sub-run so stage 2's restarted step/epoch counters don't
    # get drawn as a continuation of stage 1's curve.
    mode_sub_dirs = {
        TrainingMode.first: "stage-1",
        TrainingMode.second: "stage-2",
        TrainingMode.finetune: "finetune",
    }
    tb_logger = TensorBoardLogger(
        save_dir=tr.logger.save_dir,
        name=tr.logger.name,
        version=tr.logger.version,
        sub_dir=mode_sub_dirs[mode],
    )

    # Include the step so a mid-epoch save (every_n_train_steps) never
    # overwrites the checkpoint saved at the end of the previous epoch.
    ckpt_filename = f"epoch_{mode.value}_" + "{epoch:05d}-{step}"
    # Always keep the last checkpoint regardless of performance.
    last_ckpt_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename=ckpt_filename,
        save_top_k=1,
        save_last=True,
        every_n_train_steps=tr.ckpt_steps,
        every_n_epochs=tr.ckpt_epochs,
        enable_version_counter=False,
        save_on_train_epoch_end=True,
    )
    last_ckpt_callback.CHECKPOINT_NAME_LAST = mode_ckpt_names[mode]
    # Keep only the top-k checkpoints ranked by val/mel (lower is better).
    monitored_ckpt_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename=ckpt_filename,
        monitor="val/mel",
        mode="min",
        save_top_k=tr.save_top_k_ckpts,
        every_n_train_steps=tr.ckpt_steps,
        every_n_epochs=tr.ckpt_epochs,
        enable_version_counter=False,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # GAN training uses separate discriminator/generator backward passes,
    # so find_unused_parameters=True is required for DDP correctness.
    try:
        n_devices = int(devices)
        multi_gpu = n_devices > 1
    except (TypeError, ValueError):
        multi_gpu = devices not in ("auto", "1", 1)

    if strategy == "ddp" or (multi_gpu and strategy == "auto"):
        resolved_strategy = DDPStrategy(find_unused_parameters=True)
    else:
        resolved_strategy = strategy

    trainer = L.Trainer(
        max_epochs=max_epochs,
        devices=devices,
        num_nodes=nodes,
        accelerator=accelerator,
        strategy=resolved_strategy,
        precision=precision,
        logger=tb_logger,
        callbacks=[monitored_ckpt_callback, last_ckpt_callback, lr_monitor],
        log_every_n_steps=native_config.get("log_interval", 10),
        enable_progress_bar=True,
        plugins=[atomic_checkpoint_io(TorchCheckpointIO)],
    )
    save_requeue_ckpt_to_last(trainer, last_ckpt_callback)

    finetune_ckpt = str(tr.finetune_checkpoint) if tr.finetune_checkpoint else None
    if resume_ckpt is not None:
        # Continue this experiment from its own last checkpoint
        full_state_ckpt: str | None = str(resume_ckpt)
    elif finetune_ckpt is not None and tr.finetune_mode == "full-state":
        # Start a new experiment continuing another run's full training state
        full_state_ckpt = finetune_ckpt
        ckpt = torch.load(
            finetune_ckpt, map_location="cpu", weights_only=True, mmap=True
        )
        max_epochs_setting = (
            "training.epochs_1st"
            if mode == TrainingMode.first
            else (
                "training.epochs_2nd"
                if mode == TrainingMode.second
                else "training.max_epochs"
            )
        )
        check_training_left(ckpt, finetune_ckpt, None, max_epochs, max_epochs_setting)
        del ckpt
    else:
        # From scratch, or weights only from finetune_checkpoint (loaded in
        # StyleTTS2.setup())
        full_state_ckpt = None

    datamodule = StyleTTS2DataModule(native_config, load_for_everyvoice=True)
    model = StyleTTS2(
        native_config, mode=mode.value, restore_full_state=full_state_ckpt is not None
    )
    trainer.fit(model, datamodule=datamodule, ckpt_path=full_state_ckpt)
