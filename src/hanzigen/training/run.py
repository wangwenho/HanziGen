"""Assemble the data, model and trainer of each stage."""

from typing import Any

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from lightning.pytorch.trainer.states import TrainerStatus
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from torch.utils.data import DataLoader, default_collate

from hanzigen import hardware
from hanzigen.config import Config, TrainConfig
from hanzigen.dataset.datamodule import GlyphDataModule
from hanzigen.dataset.pairs import GlyphPairDataset
from hanzigen.dataset.split import load_or_create_splits
from hanzigen.files import read_json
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
from hanzigen.paths import MLFLOW_ARTIFACTS, MLFLOW_URI, RunPaths, StagePaths
from hanzigen.training.callbacks import (
    ExportBest,
    FastMatmul,
    PreviewImages,
    SeedEachEpoch,
    StopOnDivergence,
)
from hanzigen.training.ldm import LDMModule
from hanzigen.training.record import (
    SHARED,
    check_record,
    make_record,
    save_record,
    stage_fields,
    vqvae_fingerprint,
)
from hanzigen.training.vqvae import VQVAEModule


def train_vqvae(config: Config) -> None:
    paths = RunPaths(config.name)
    stage = paths.stage("vqvae")
    check_reference(config.font.reference)
    record = make_record(config, "vqvae")
    if _already_trained(record, stage, "vqvae"):
        return
    hardware.select_gpu(config.hardware)
    data = _load_data(config, config.vqvae, paths)

    L.seed_everything(config.vqvae.seed, workers=True)
    module = VQVAEModule(
        build_vqvae(config.vqvae.commitment_cost),
        lr=config.vqvae.lr,
        min_lr=config.vqvae.min_lr,
        epochs=config.vqvae.epochs,
        save_memory=config.hardware.save_memory,
    )
    _fit(config, config.vqvae, record, stage, module, data, "val/loss")

    # The spread of the latent space belongs to the VQ-VAE and its training
    # glyphs, so it is measured here, on the best model, and stored with it.
    print("Measuring the spread of the latent space ...")
    vqvae = load_vqvae(stage.model).to(hardware.device()).eval()
    stats = measure_stats(vqvae, (batch["target"] for batch in data.train_dataloader()))
    stats.save(stage.latent)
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
    stage = paths.stage("ldm")
    record = make_record(config, "ldm", vqvae_sha256=vqvae_fingerprint(vqvae_stage))
    if _already_trained(record, stage, "ldm"):
        return
    hardware.select_gpu(config.hardware)
    data = _load_data(config, config.ldm, paths)

    ldm = config.ldm
    L.seed_everything(ldm.seed, workers=True)
    vqvae = load_vqvae(vqvae_stage.model)
    module = LDMModule(
        vqvae,
        build_unet(vqvae.config["latent_channels"]),
        build_scheduler(ldm.timesteps, ldm.beta_start, ldm.beta_end),
        LatentStats.load(vqvae_stage.latent),
        # Every validation glyph, rendered again at each score.
        eval_batches=DataLoader(
            data.val, batch_size=ldm.score_batch_size, collate_fn=default_collate
        ),
        lr=ldm.lr,
        min_lr=ldm.min_lr,
        epochs=ldm.epochs,
        score_every=ldm.score_every,
        sample_steps=ldm.sample_steps,
        compile_unet=config.hardware.compile,
    )
    _fit(config, ldm, record, stage, module, data, "val/lpips")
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


def _load_data(config: Config, train: TrainConfig, paths: RunPaths) -> GlyphDataModule:
    data = config.data
    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    codepoints = training_codepoints(drawable_han(target), reference)
    train_set, val_set = load_or_create_splits(
        paths, codepoints, data.split_ratios, data.split_seed
    )
    print(f"{len(train_set):,} characters to train on, {len(val_set):,} to validate")

    target_renderer = GlyphRenderer(target, data.img_size, data.padding)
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
        batch_size=hardware.batch_per_process(train.batch_size, config.hardware),
        num_workers=config.hardware.num_workers,
        seed=train.seed,
    )


def _fit(
    config: Config,
    train: TrainConfig,
    record: dict[str, Any],
    stage: StagePaths,
    module: VQVAEModule | LDMModule,
    data: GlyphDataModule,
    metric: str,
) -> None:
    resume = stage.checkpoint.is_file()
    logger = _start_logging(config.name, record, stage, resume)
    export = ExportBest(metric, module.export, stage.model)
    trainer = L.Trainer(
        **hardware.trainer_options(config.hardware),
        max_epochs=train.epochs,
        precision=train.precision,
        gradient_clip_val=train.grad_clip,
        logger=logger,
        default_root_dir=stage.work,
        num_sanity_val_steps=0,
        log_every_n_steps=10,
        callbacks=[
            FastMatmul(),
            SeedEachEpoch(train.seed),
            StopOnDivergence(),
            export,
            PreviewImages(
                data.preview(train.batch_size), stage.previews, train.preview_every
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
    # Not `current_epoch`: with several GPUs only the state and the weights come
    # back from the training processes.
    if trainer.state.status is not TrainerStatus.FINISHED:
        raise RuntimeError("training stopped early. Run it again to continue.")
    if resume and not stage.model.is_dir():
        # Every epoch had already run, so only the last weights are left.
        print(
            f"Warning: {stage.model} was deleted after training. The best weights "
            "are lost, so the weights of the last epoch are saved instead."
        )
        export.export(export.directory)
    if not stage.model.is_dir():
        raise RuntimeError(f"training finished but {metric} never gave a usable value")


def _start_logging(
    name: str, record: dict[str, Any], stage: StagePaths, resume: bool
) -> MLFlowLogger:
    """Log to the experiment `name`, in a run named after the stage, and save the
    record of the training that starts. A training that continues keeps its run."""
    MLFLOW_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    run_id = read_json(stage.started).get("mlflow_run_id") if resume else None
    if run_id is not None:
        try:
            MlflowClient(MLFLOW_URI).get_run(run_id)
        except MlflowException:  # the tracking folder was deleted
            run_id = None
    logger = MLFlowLogger(
        experiment_name=name,
        run_name=stage.work.name,
        run_id=run_id,
        tracking_uri=MLFLOW_URI,
        artifact_location=MLFLOW_ARTIFACTS.resolve().as_uri(),
    )
    # A run that continues has them already, and MLflow refuses to change one.
    if run_id is None:
        logger.log_hyperparams(record)
    save_record(record | {"mlflow_run_id": logger.run_id}, stage.started)
    print(f"Curves: mlflow ui --backend-store-uri {MLFLOW_URI}")
    return logger
