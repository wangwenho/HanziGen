"""Assemble the data, model and trainer of each stage."""

import functools
import shutil
from typing import cast

import lightning as L
import torch
from diffusers.models.unets.unet_2d import UNet2DModel
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger

from hanzigen.config import Config, TrainConfig
from hanzigen.data.datamodule import GlyphDataModule
from hanzigen.data.dataset import GlyphPairDataset
from hanzigen.fonts.coverage import drawable_han, training_codepoints
from hanzigen.fonts.jigmo import check_reference
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.models.factory import (
    build_scheduler,
    build_unet,
    build_vqvae,
    load_vqvae,
)
from hanzigen.models.latent import measure_stats
from hanzigen.paths import RunPaths, StagePaths
from hanzigen.training.callbacks import ExportBest, SampleImages, StopOnDivergence
from hanzigen.training.ldm import LDMModule, ema_name
from hanzigen.training.record import SHARED, check_record, save_record
from hanzigen.training.splits import load_or_create_splits
from hanzigen.training.vqvae import VQVAEModule

TRACKING_URI = "sqlite:///mlruns.db"
SAMPLE_GLYPHS = 8
EVAL_GLYPHS = 64


def train_vqvae(config: Config) -> None:
    paths = RunPaths(config.name)
    stage = paths.stage("vqvae")
    _check_can_start(config, config.vqvae, stage, SHARED)
    data = _load_data(config, config.vqvae, paths)

    L.seed_everything(config.vqvae.seed, workers=True)
    module = VQVAEModule(
        build_vqvae(config.vqvae.architecture),
        lr=config.vqvae.lr,
        epochs=config.vqvae.epochs,
    )
    preview = data.preview(SAMPLE_GLYPHS)
    _fit(config, config.vqvae, stage, module, data, "val/loss", preview)


def train_ldm(config: Config) -> None:
    paths = RunPaths(config.name)
    vqvae_stage = paths.stage("vqvae")
    if not vqvae_stage.model.is_dir():
        raise FileNotFoundError(
            f"no trained VQ-VAE in {vqvae_stage.model}. Run train-vqvae first."
        )
    check_record(
        config, vqvae_stage.record, "the VQ-VAE", (*SHARED, "vqvae.architecture")
    )
    stage = paths.stage("ldm")
    _check_can_start(config, config.ldm, stage, SHARED)
    data = _load_data(config, config.ldm, paths)

    L.seed_everything(config.ldm.seed, workers=True)
    vqvae = load_vqvae(vqvae_stage.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Measuring the spread of the latent space ...")
    stats = measure_stats(
        vqvae.to(device).eval(),
        (batch["target"] for batch in data.train_dataloader()),
    )
    print(f"Latent shift {stats.shift:.4f}, scale {stats.scale:.4f}")

    module = LDMModule(
        vqvae,
        build_unet(config.ldm.architecture, vqvae.config["latent_channels"]),
        build_scheduler(),
        stats,
        eval_glyphs=data.preview(EVAL_GLYPHS),
        lr=config.ldm.lr,
        epochs=config.ldm.epochs,
        ema_decays=config.ldm.ema_decays,
    )
    preview = data.preview(SAMPLE_GLYPHS)
    _fit(config, config.ldm, stage, module, data, "val/lpips", preview)


def _check_can_start(
    config: Config, train: TrainConfig, stage: StagePaths, fields: tuple[str, ...]
) -> None:
    """Never overwrite a trained model by accident."""
    name = stage.directory.name
    if train.resume:
        if not stage.checkpoint.is_file():
            raise FileNotFoundError(f"nothing to resume: {stage.checkpoint} is missing")
        # The learning rate schedule in the checkpoint spans the original epochs.
        check_record(config, stage.record, name, (*fields, f"{name}.epochs"))
    elif stage.checkpoint.is_file():
        raise FileExistsError(
            f"{stage.directory} already holds a trained model. Set "
            f"{name}.resume to true to continue it, or delete the folder."
        )


def _load_data(config: Config, train: TrainConfig, paths: RunPaths) -> GlyphDataModule:
    check_reference(config.font.reference)
    data = config.data
    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    codepoints = training_codepoints(drawable_han(target), reference)
    train_set, val_set = load_or_create_splits(
        paths.splits_dir, codepoints, data.split_ratios, data.split_seed
    )
    print(f"{len(train_set):,} characters to train on, {len(val_set):,} to validate")

    target_renderer = GlyphRenderer(
        target, data.img_size, data.padding, data.vertical_center
    )
    reference_renderer = GlyphRenderer(reference, data.img_size, data.padding)
    clipped, needed = target_renderer.find_clipped(codepoints)
    if clipped:
        examples = "".join(chr(c) for c in clipped[:10])
        print(
            f"Warning: {len(clipped)} glyphs do not fit in the image ({examples}). "
            f"Set data.padding to {needed:.2f} or more."
        )

    return GlyphDataModule(
        GlyphPairDataset(train_set, target_renderer, reference_renderer),
        GlyphPairDataset(val_set, target_renderer, reference_renderer),
        batch_size=train.batch_size,
        num_workers=train.num_workers,
    )


def _fit(
    config: Config,
    train: TrainConfig,
    stage: StagePaths,
    module: VQVAEModule | LDMModule,
    data: GlyphDataModule,
    metric: str,
    preview,
) -> None:
    if not train.resume:
        # Left over from a run that stopped before its first checkpoint.
        shutil.rmtree(stage.samples, ignore_errors=True)
    save_record(config, stage.record)
    logger = MLFlowLogger(
        experiment_name="hanzigen",
        run_name=f"{config.name}-{stage.directory.name}",
        tracking_uri=TRACKING_URI,
    )
    logger.log_hyperparams(config.model_dump(mode="json"))
    exports = [ExportBest(metric, module.export, stage.model)]
    if isinstance(module, LDMModule):
        for decay, ema in zip(module.ema_decays, module.ema_unets, strict=True):
            exports.append(
                ExportBest(
                    f"val/lpips_{ema_name(decay)}",
                    functools.partial(module.export, unet=cast("UNet2DModel", ema)),
                    stage.ema_model(decay),
                )
            )
    torch.set_float32_matmul_precision("high")
    trainer = L.Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=train.epochs,
        precision=train.precision,
        gradient_clip_val=1.0,
        logger=logger,
        default_root_dir=stage.directory,
        num_sanity_val_steps=0,
        log_every_n_steps=10,
        callbacks=[
            StopOnDivergence(),
            *exports,
            SampleImages(lambda: module.preview(preview), stage.samples),
            # Keeps one file, `last.ckpt`, with everything needed to resume.
            ModelCheckpoint(
                dirpath=stage.directory,
                filename=stage.checkpoint.stem,
                enable_version_counter=False,
            ),
        ],
    )
    trainer.fit(
        module,
        datamodule=data,
        ckpt_path=stage.checkpoint if train.resume else None,
    )
    if not stage.model.is_dir():
        raise RuntimeError(f"training finished but {metric} never gave a usable value")
    print(f"Best model saved to {stage.model}")
