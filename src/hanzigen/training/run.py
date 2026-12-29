"""Assemble the data, model and trainer of each stage."""

import math
from typing import Any

import lightning as L
import torch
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
from hanzigen.fonts.jigmo import ensure_reference
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack, open_target
from hanzigen.models.factory import (
    build_scheduler,
    build_unet,
    build_vqvae,
    load_vqvae,
)
from hanzigen.models.latent import LatentStats, measure_stats
from hanzigen.paths import MLFLOW_ARTIFACTS, MLFLOW_URI, RunPaths, StagePaths
from hanzigen.records import (
    SHARED,
    check_record,
    make_record,
    save_record,
    stage_fields,
    vqvae_fingerprint,
)
from hanzigen.terminal import done, say, track, warn
from hanzigen.training.callbacks import (
    BestCheckpoint,
    EpochReport,
    FastMatmul,
    PreviewImages,
    SeedEachEpoch,
    StopOnDivergence,
)
from hanzigen.training.ldm import LDMModule
from hanzigen.training.vqvae import VQVAEModule


def train_vqvae(config: Config) -> None:
    paths = RunPaths(config.name)
    stage = paths.stage("vqvae")
    ensure_reference(config.font.reference)
    record = make_record(config, "vqvae")
    if _already_trained(record, stage, "vqvae"):
        return
    hardware.check_devices(config.hardware)
    data = _load_data(config, config.vqvae, paths, "vqvae")

    L.seed_everything(config.vqvae.seed, workers=True)
    module = VQVAEModule(
        build_vqvae(config.vqvae.commitment_cost),
        lr=config.vqvae.lr,
        min_lr=config.vqvae.min_lr,
        epochs=config.vqvae.epochs,
        save_memory=config.hardware.save_memory,
    )
    report = EpochReport("vqvae")
    best = _fit(config, config.vqvae, record, stage, module, data, "val/loss", report)

    # The spread of the latent space belongs to the VQ-VAE and its training
    # glyphs, so it is measured here, on the best model, and stored with it.
    vqvae = load_vqvae(stage.model).to(hardware.device(config.hardware)).eval()
    loader = data.train_dataloader()
    batches = track("vqvae", loader, len(loader), "measuring latents")
    stats = measure_stats(vqvae, (batch["target"] for batch in batches))
    stats.save(stage.latent)
    _finish(record, stage, "vqvae", best)


def train_ldm(config: Config) -> None:
    paths = RunPaths(config.name)
    vqvae_stage = paths.stage("vqvae")
    if not vqvae_stage.finished.is_file():
        raise FileNotFoundError(
            f"no trained VQ-VAE in {vqvae_stage.model}. Run train-vqvae first."
        )
    ensure_reference(config.font.reference)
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
    hardware.check_devices(config.hardware)
    data = _load_data(config, config.ldm, paths, "ldm")

    ldm = config.ldm
    L.seed_everything(ldm.seed, workers=True)
    vqvae = load_vqvae(vqvae_stage.model)
    module = LDMModule(
        vqvae,
        build_unet(vqvae.config["latent_channels"]),
        build_scheduler(ldm.train_timesteps, ldm.beta_start, ldm.beta_end),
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
        save_memory=config.hardware.save_memory,
    )
    report = EpochReport("ldm", score_every=ldm.score_every)
    best = _fit(config, ldm, record, stage, module, data, "val/lpips", report)
    _finish(record, stage, "ldm", best)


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
            f"Change them back, use another name, or delete {stage.folder} to train "
            "again.",
        )
        if path == stage.finished:
            say(name, f"already trained with these settings -> {stage.model}")
            return True
        say(name, f"continuing the training in {stage.folder}")
    return False


def _finish(record: dict[str, Any], stage: StagePaths, step: str, best: str) -> None:
    save_record(record, stage.finished)
    done(step, stage.model, best)


def _load_data(
    config: Config, train: TrainConfig, paths: RunPaths, step: str
) -> GlyphDataModule:
    data = config.data
    target = open_target(config.font.target)
    reference = FontStack(config.font.reference)
    codepoints = training_codepoints(drawable_han(target), reference)
    train_set, val_set = load_or_create_splits(
        paths, codepoints, data.split_ratios, data.split_seed
    )
    say(
        step,
        f"{hardware.describe(config.hardware)}: {len(train_set):,} characters to "
        f"train on, {len(val_set):,} to validate",
    )

    target_renderer = GlyphRenderer(target, data.image_size, data.padding)
    reference_renderer = GlyphRenderer(reference, data.image_size, data.padding)
    clipped, needed = target_renderer.find_clipped(codepoints)
    if clipped:
        examples = "".join(chr(c) for c in clipped[:10])
        warn(
            step,
            f"{len(clipped)} glyphs do not fit in the image ({examples}). "
            f"Set data.padding to {needed:.2f} or more.",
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
    report: EpochReport,
) -> str:
    """Train, make `model/` from the best epoch, and say which one that was."""
    resume = stage.checkpoint.is_file()
    logger = _start_logging(config.name, record, stage, resume)
    say(report.step, f"previews in {stage.previews}, curves: uv run hanzigen ui")
    trainer = L.Trainer(
        **hardware.trainer_options(config.hardware),
        max_epochs=train.epochs,
        precision=train.precision,
        gradient_clip_val=train.grad_clip,
        logger=logger,
        default_root_dir=stage.folder,
        num_sanity_val_steps=0,
        enable_model_summary=False,
        enable_progress_bar=False,  # `EpochReport` says how it goes
        log_every_n_steps=10,
        callbacks=[
            FastMatmul(),
            report,
            SeedEachEpoch(train.seed),
            StopOnDivergence(),
            PreviewImages(
                data.preview(train.batch_size), stage.previews, train.preview_every
            ),
            # Before the one of `last.ckpt`, which so holds the best score so far.
            BestCheckpoint(metric, stage.checkpoints),
            # Keeps one file, `last.ckpt`, with everything needed to resume.
            ModelCheckpoint(
                dirpath=stage.checkpoints,
                filename=stage.checkpoint.stem,
                enable_version_counter=False,
            ),
        ],
    )
    try:
        trainer.fit(
            module,
            datamodule=data,
            ckpt_path=stage.checkpoint if resume else None,
        )
    except SystemExit:
        # Lightning turns Ctrl+C into an exit, after a message that is not shown.
        if trainer.state.status is TrainerStatus.INTERRUPTED:
            raise KeyboardInterrupt from None
        raise
    # Not `current_epoch`: with several GPUs only the state and the weights come
    # back from the training processes.
    if trainer.state.status is not TrainerStatus.FINISHED:
        raise RuntimeError("training stopped early. Run it again to continue.")
    return _export_best(module, metric, stage, train.epochs)


def _export_best(
    module: VQVAEModule | LDMModule, metric: str, stage: StagePaths, epochs: int
) -> str:
    """Make the model in `model/` from the weights of `best.ckpt`."""
    unusable = (
        f"{metric} never gave a usable value, or {stage.best} was deleted. Delete "
        f"{stage.folder} to train again."
    )
    if not stage.best.is_file():
        raise RuntimeError(unusable)
    checkpoint = torch.load(stage.best, map_location="cpu", weights_only=True)
    score = next(
        state["best_model_score"].item()
        for state in checkpoint["callbacks"].values()
        if state.get("monitor") == metric
    )
    if not math.isfinite(score):
        raise RuntimeError(unusable)
    module.load_state_dict(checkpoint["state_dict"])
    module.export(stage.model)
    # safetensors lets only the owner read what it writes: give the weights the
    # permissions of the other files.
    stage.weights.chmod((stage.model / "config.json").stat().st_mode)
    epoch = checkpoint["epoch"] + 1
    name = metric.replace("/", " ")
    return f"best {name} {score:.4f} at epoch {epoch} of {epochs}"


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
        run_name=stage.folder.name,
        run_id=run_id,
        tracking_uri=MLFLOW_URI,
        artifact_location=MLFLOW_ARTIFACTS.resolve().as_uri(),
    )
    # A run that continues has them already, and MLflow refuses to change one.
    if run_id is None:
        logger.log_hyperparams(record)
    save_record(record | {"mlflow_run_id": logger.run_id}, stage.started)
    return logger
