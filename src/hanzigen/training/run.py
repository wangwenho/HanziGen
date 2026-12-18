"""Assemble the data, model and trainer of each stage."""

import functools
from pathlib import Path
from typing import Any, cast

import lightning as L
import torch
from diffusers.models.unets.unet_2d import UNet2DModel
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from torch.utils.data import DataLoader, default_collate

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
from hanzigen.models.latent import LatentStats, measure_stats
from hanzigen.paths import RunPaths, StagePaths
from hanzigen.training.callbacks import ExportBest, SampleImages, StopOnDivergence
from hanzigen.training.ldm import LDMModule, ema_name
from hanzigen.training.record import (
    SHARED,
    check_record,
    make_record,
    save_record,
    stage_fields,
    vqvae_fingerprint,
)
from hanzigen.training.splits import load_or_create_splits
from hanzigen.training.vqvae import VQVAEModule

MLFLOW_DIR = Path("outputs/_mlflow")
TRACKING_URI = f"sqlite:///{MLFLOW_DIR}/mlflow.db"
SAMPLE_GLYPHS = 8
EVAL_BATCH = 16
LATENT_FILE = "latent.json"


def train_vqvae(config: Config) -> None:
    paths = RunPaths(config.name)
    stage = paths.stage("vqvae")
    check_reference(config.font.reference)
    record = make_record(config, "vqvae")
    if _already_trained(record, stage, "vqvae"):
        return
    select_gpu(config)
    data = _load_data(config, config.vqvae, paths)

    L.seed_everything(config.vqvae.seed, workers=True)
    module = VQVAEModule(
        build_vqvae(config.vqvae.architecture),
        lr=config.vqvae.lr,
        epochs=config.vqvae.epochs,
    )
    preview = data.preview(SAMPLE_GLYPHS)
    _fit(config, config.vqvae, record, stage, module, data, "val/loss", preview)

    # The spread of the latent space belongs to the VQ-VAE and its training
    # glyphs, so it is measured here, on the best model, and stored with it.
    print("Measuring the spread of the latent space ...")
    vqvae = load_vqvae(stage.model).to(_device()).eval()
    stats = measure_stats(vqvae, (batch["target"] for batch in data.train_dataloader()))
    stats.save(stage.model / LATENT_FILE)
    print(f"Latent shift {stats.shift:.4f}, scale {stats.scale:.4f}")
    _finish(record, stage)


def train_ldm(config: Config) -> None:
    paths = RunPaths(config.name)
    vqvae_stage = paths.stage("vqvae")
    if not vqvae_stage.finished.is_file():
        raise FileNotFoundError(
            f"no trained VQ-VAE in {vqvae_stage.model}. Run train-vqvae first."
        )
    check_reference(config.font.reference)
    check_record(
        make_record(config, "vqvae"),
        vqvae_stage.finished,
        "the VQ-VAE",
        (*SHARED, "architecture", "font_files"),
        "Change them back, or use another name.",
    )
    latent_file = vqvae_stage.model / LATENT_FILE
    stage = paths.stage("ldm")
    record = make_record(
        config, "ldm", vqvae_sha256=vqvae_fingerprint(vqvae_stage.model)
    )
    if _already_trained(record, stage, "ldm"):
        return
    select_gpu(config)
    data = _load_data(config, config.ldm, paths)

    L.seed_everything(config.ldm.seed, workers=True)
    vqvae = load_vqvae(vqvae_stage.model)
    module = LDMModule(
        vqvae,
        build_unet(config.ldm.architecture, vqvae.config["latent_channels"]),
        build_scheduler(),
        LatentStats.load(latent_file),
        # Every validation glyph, rendered again at each evaluation.
        eval_batches=DataLoader(
            data.val, batch_size=EVAL_BATCH, collate_fn=default_collate
        ),
        lr=config.ldm.lr,
        epochs=config.ldm.epochs,
        ema_decays=config.ldm.ema_decays,
        score_every=config.ldm.score_every,
    )
    if config.hardware.compile:
        module.unet.compile()  # in place, so the names of the weights stay
    preview = data.preview(SAMPLE_GLYPHS)
    _fit(config, config.ldm, record, stage, module, data, "val/lpips", preview)
    _finish(record, stage)


def _already_trained(record: dict[str, Any], stage: StagePaths, name: str) -> bool:
    """True if there is nothing left to do. Raises if the folder holds a training
    with other settings, so nothing is ever overwritten."""
    for path in (stage.finished, stage.checkpoint):
        if not path.is_file():
            continue
        check_record(
            record,
            path if path == stage.finished else stage.started,
            name,
            stage_fields(record, name),
            f"Change them back, use another name, or delete {stage.model} and "
            f"{stage.work} to train again.",
        )
        if path == stage.finished:
            print(f"{stage.model} is already trained with these settings.")
            return True
        print(f"Continuing the training in {stage.work}")
    return False


def _finish(record: dict[str, Any], stage: StagePaths) -> None:
    save_record(record, stage.finished)
    print(f"Best model saved to {stage.model}")


def select_gpu(config: Config) -> None:
    if not torch.cuda.is_available():
        return
    count = torch.cuda.device_count()
    if config.hardware.gpu >= count:
        raise ValueError(
            f"hardware.gpu is {config.hardware.gpu}, but there are {count} GPUs "
            f"(0 to {count - 1})"
        )
    torch.cuda.set_device(config.hardware.gpu)


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_data(config: Config, train: TrainConfig, paths: RunPaths) -> GlyphDataModule:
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
    record: dict[str, Any],
    stage: StagePaths,
    module: VQVAEModule | LDMModule,
    data: GlyphDataModule,
    metric: str,
    preview,
) -> None:
    resume = stage.checkpoint.is_file()
    save_record(record, stage.started)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    logger = MLFlowLogger(
        experiment_name="hanzigen",
        run_name=f"{config.name}-{stage.work.name}",
        tracking_uri=TRACKING_URI,
        artifact_location=(MLFLOW_DIR / "artifacts").resolve().as_uri(),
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
        devices=[config.hardware.gpu] if torch.cuda.is_available() else 1,
        max_epochs=train.epochs,
        precision=train.precision,
        gradient_clip_val=1.0,
        logger=logger,
        default_root_dir=stage.work,
        num_sanity_val_steps=0,
        log_every_n_steps=10,
        callbacks=[
            StopOnDivergence(),
            *exports,
            SampleImages(
                lambda: module.preview(preview), stage.samples, train.sample_every
            ),
            # Keeps one file, `last.ckpt`, with everything needed to resume.
            ModelCheckpoint(
                dirpath=stage.work,
                filename=stage.checkpoint.stem,
                enable_version_counter=False,
            ),
        ],
    )
    trainer.fit(
        module,
        datamodule=data,
        ckpt_path=stage.checkpoint if resume else None,
    )
    if trainer.current_epoch < train.epochs:
        raise RuntimeError("training stopped early. Run it again to continue.")
    if resume and not stage.model.is_dir():
        # Every epoch had already run, so only the last weights are left.
        print(
            f"Warning: {stage.model} was deleted after training. The best weights "
            "are lost, so the weights of the last epoch are saved instead."
        )
        for export in exports:
            export.export(export.directory)
    if not stage.model.is_dir():
        raise RuntimeError(f"training finished but {metric} never gave a usable value")
