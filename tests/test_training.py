"""Both stages end to end, with tiny models and fonts."""

import json
import shutil
import signal
from pathlib import Path

import pytest
import torch
import yaml
from conftest import TINY_VQVAE, MakeFont
from fakes import FakeFid, FakeLpips
from mlflow import MlflowClient
from PIL import Image

from hanzigen import metrics
from hanzigen.cli import main
from hanzigen.dataset.datamodule import GlyphDataModule
from hanzigen.dataset.split import load_or_create_splits
from hanzigen.models.factory import load_vqvae
from hanzigen.paths import MLFLOW_URI, RunPaths
from hanzigen.training import ldm as ldm_module
from hanzigen.training import vqvae as vqvae_module
from hanzigen.training.grid import CELL, HEADER
from hanzigen.training.ldm import LDMModule
from hanzigen.training.vqvae import VQVAEModule

CHARACTERS = [ord(c) for c in "一二三四五六七八九十"]


@pytest.fixture
def config(
    make_font: MakeFont,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    charsets: None,
    tiny_models: Path,
    outlines_of_target: str,
    volumes_of_target: int,
) -> Path:
    glyphs = {c: (100 + 20 * i, 0, 900, 800) for i, c in enumerate(CHARACTERS)}
    first = dict(list(glyphs.items())[: 6 if volumes_of_target == 2 else None])
    target = make_font(first, name="target", kind=outlines_of_target)
    if volumes_of_target == 2:
        rest = {c: box for c, box in glyphs.items() if c not in first}
        make_font(rest, name="target-2", folder="target")
    stage = {"batch_size": 4, "epochs": 1, "precision": "32-true"}
    settings = {
        "font": {
            "target": str(target.parent),
            "reference": str(make_font(glyphs, name="reference").parent),
        },
        "data": {"img_size": 32},
        "hardware": {"num_workers": 0, "compile": False},  # no compiling in tests
        "vqvae": stage,
        "ldm": {"sample_steps": 2, **stage},
    }
    path = tmp_path / "demo.yaml"
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.chdir(tmp_path)
    # The real metrics download pretrained networks.
    monkeypatch.setattr(metrics, "LearnedPerceptualImagePatchSimilarity", FakeLpips)
    monkeypatch.setattr(metrics, "FrechetInceptionDistance", FakeFid)
    return path


def run(command: str, config: Path, *flags: str) -> int:
    return main([command, "--config", str(config), *flags])


def named(config: Path, name: str) -> Path:
    """A copy of `config` for another run."""
    return Path(shutil.copy(config, config.with_name(f"{name}.yaml")))


def test_both_stages(config: Path) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0

    output = Path("outputs/demo")
    assert len((output / "splits" / "val.txt").read_text().split()) == 2
    for stage in ("vqvae", "ldm"):
        assert (output / stage / "checkpoints" / "last.ckpt").is_file()
        assert (output / stage / "checkpoints" / "best.ckpt").is_file()
        assert (output / stage / "checkpoints" / "training.json").is_file()
        assert (output / stage / "previews" / "epoch_0001.png").is_file()
    for name in ("vqvae", "ldm"):
        model = output / name / "model"
        config_file = model / "config.json"
        weights = model / "diffusion_pytorch_model.safetensors"
        assert weights.stat().st_mode == config_file.stat().st_mode
        record = json.loads((model / "training.json").read_text())
        assert name in record and "package" not in record
    latent = output / "vqvae" / "model" / "latent.json"
    assert json.loads(latent.read_text())["scale"] > 0


def test_previews_have_labelled_columns_and_a_row_per_glyph(config: Path) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0

    # Two validation glyphs: for the VQ-VAE the target ones, then the reference.
    for stage, columns, rows in (("vqvae", 2, 4), ("ldm", 3, 2)):
        preview = Path(f"outputs/demo/{stage}/previews/epoch_0001.png")
        with Image.open(preview) as image:
            assert image.size == (columns * CELL, HEADER + rows * CELL)


def test_each_epoch_and_the_best_one_are_said(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    output = capsys.readouterr().out
    assert "vqvae      1/1  loss" in output
    model = Path("outputs/demo/vqvae/model")  # printed as the system writes it
    assert f"done -> {model}  (best val loss" in output
    assert run("train-ldm", config) == 0
    output = capsys.readouterr().out
    assert "lpips" in output
    assert "at epoch 1 of 1" in output


@pytest.mark.parametrize("stage", ["vqvae", "ldm"])
def test_ctrl_c_in_a_training_says_so(
    config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stage: str,
) -> None:
    module = {"vqvae": VQVAEModule, "ldm": LDMModule}[stage]

    def interrupt(self) -> None:
        raise KeyboardInterrupt

    if stage == "ldm":
        assert run("train-vqvae", config) == 0
    monkeypatch.setattr(module, "on_train_epoch_start", interrupt, raising=False)
    handler = signal.getsignal(signal.SIGINT)
    try:
        assert run(f"train-{stage}", config) == 130
    finally:
        signal.signal(signal.SIGINT, handler)  # Lightning ignores it from then on
    assert "interrupted" in capsys.readouterr().err


def test_samples_show_as_many_glyphs_as_a_batch(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts: list[int] = []
    preview = GlyphDataModule.preview

    def spy(self: GlyphDataModule, count: int):
        counts.append(count)
        return preview(self, count)

    monkeypatch.setattr(GlyphDataModule, "preview", spy)

    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config, "--ldm.batch-size", "3") == 0

    assert counts == [4, 3]


def test_interrupted_training_continues_by_itself(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(self: VQVAEModule) -> None:
        if self.current_epoch == 1:
            raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(VQVAEModule, "on_train_epoch_start", interrupt)
        assert run("train-vqvae", config, "--vqvae.epochs", "2") == 1
    assert not Path("outputs/demo/vqvae/model/training.json").exists()

    assert run("train-vqvae", config, "--vqvae.epochs", "2", "--vqvae.lr", "1") == 1
    assert "vqvae.lr is 1.0" in capsys.readouterr().err

    assert run("train-vqvae", config, "--vqvae.epochs", "2") == 0
    assert "continuing" in capsys.readouterr().out
    checkpoint = torch.load(
        "outputs/demo/vqvae/checkpoints/last.ckpt", weights_only=False
    )
    assert checkpoint["epoch"] == 1  # the second epoch, counting from 0


def test_a_trained_model_is_skipped_and_never_overwritten(
    config: Path, tiny_models: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    weights = Path("outputs/demo/vqvae/model/diffusion_pytorch_model.safetensors")
    before = weights.read_bytes()

    assert run("train-vqvae", config, "--hardware.num-workers", "1") == 0
    assert "already trained" in capsys.readouterr().out

    assert run("train-vqvae", config, "--vqvae.epochs", "2") == 1
    assert "vqvae.epochs is 2" in capsys.readouterr().err
    other = TINY_VQVAE | {"num_vq_embeddings": 4}
    (tiny_models / "vqvae.json").write_text(json.dumps(other))
    assert run("train-vqvae", config) == 1
    assert "architecture is" in capsys.readouterr().err
    assert weights.read_bytes() == before


def test_a_unet_is_not_reused_with_another_vqvae(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0
    latent_file = Path("outputs/demo/vqvae/model/latent.json")
    latent_file.write_text(json.dumps({"shift": 0.5, "scale": 2.0}))

    assert run("train-ldm", config) == 1
    assert "vqvae_sha256" in capsys.readouterr().err


def test_a_gpu_that_is_not_there_is_refused(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    assert run("train-vqvae", config, "--hardware.devices", "0", "3") == 1
    assert "there are 1 GPUs" in capsys.readouterr().err


def test_both_stages_save_memory_only_when_asked(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    for module in (vqvae_module, ldm_module):
        monkeypatch.setattr(
            module,
            "save_memory_in_training",
            lambda model: asked.append(type(model).__name__),
        )

    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0
    assert asked == []

    other = named(config, "other")
    assert run("train-vqvae", other, "--hardware.save-memory") == 0
    assert run("train-ldm", other, "--hardware.save-memory") == 0
    assert asked == ["VQModel", "UNet2DModel"]


def test_the_unet_is_compiled_by_the_training_itself(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compiled: list[str] = []
    monkeypatch.setattr(
        torch.nn.Module, "compile", lambda self: compiled.append(type(self).__name__)
    )

    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config, "--hardware.compile") == 0

    assert compiled == ["UNet2DModel"]


def test_ldm_needs_the_vqvae_first(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-ldm", config) == 1
    assert "Run train-vqvae first" in capsys.readouterr().err


def test_changed_settings_are_refused(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0

    assert run("train-ldm", config, "--data.img-size", "64") == 1

    error = capsys.readouterr().err
    assert "data.img_size is 64, but the VQ-VAE was trained with 32" in error


def test_divergence_stops_training(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config, "--vqvae.lr", "1e30") == 1

    assert "no longer a number" in capsys.readouterr().err


def test_a_hand_written_split_is_respected(tmp_path: Path) -> None:
    splits = tmp_path / "demo" / "splits"
    splits.mkdir(parents=True)
    (splits / "train.txt").write_text("一\n二\n", encoding="utf-8")
    (splits / "val.txt").write_text("三\n", encoding="utf-8")

    split = load_or_create_splits(
        RunPaths("demo", tmp_path), CHARACTERS, (0.5, 0.5), seed=9
    )

    assert split == ([ord("一"), ord("二")], [ord("三")])


def test_the_model_is_exported_from_the_best_checkpoint(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def worse_every_epoch(self: VQVAEModule, batch, batch_idx: int) -> None:
        self.log("val/loss", float(self.current_epoch), batch_size=1)

    monkeypatch.setattr(VQVAEModule, "validation_step", worse_every_epoch)

    assert run("train-vqvae", config, "--vqvae.epochs", "2") == 0

    assert "best val loss 0.0000 at epoch 1 of 2" in capsys.readouterr().out
    work = Path("outputs/demo/vqvae/checkpoints")
    best, last = (
        torch.load(work / f"{name}.ckpt", map_location="cpu", weights_only=True)
        for name in ("best", "last")
    )
    assert (best["epoch"], last["epoch"]) == (0, 1)
    model = load_vqvae(Path("outputs/demo/vqvae/model")).state_dict()
    for name, exported in model.items():
        assert torch.equal(exported.cpu(), best["state_dict"][f"model.{name}"])
    assert any(
        not torch.equal(value, last["state_dict"][key])
        for key, value in best["state_dict"].items()
    )


def test_a_deleted_model_is_exported_again(config: Path) -> None:
    assert run("train-vqvae", config, "--vqvae.epochs", "2") == 0
    model = Path("outputs/demo/vqvae/model")
    before = load_vqvae(model).state_dict()
    shutil.rmtree(model)

    assert run("train-vqvae", config, "--vqvae.epochs", "2") == 0
    after = load_vqvae(model).state_dict()
    assert all(torch.equal(before[key], after[key]) for key in before)


def test_without_the_best_checkpoint_there_is_no_model(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    shutil.rmtree("outputs/demo/vqvae/model")
    Path("outputs/demo/vqvae/checkpoints/best.ckpt").unlink()

    assert run("train-vqvae", config) == 1
    assert "train again" in capsys.readouterr().err


def test_epochs_between_scores_keep_no_best_model(config: Path) -> None:
    assert run("train-vqvae", config) == 0

    assert run("train-ldm", config, "--ldm.epochs", "3", "--ldm.score-every", "2") == 0

    best = torch.load(
        "outputs/demo/ldm/checkpoints/best.ckpt", map_location="cpu", weights_only=True
    )
    assert best["epoch"] in (1, 2)  # the second and third epoch are scored


def test_a_replaced_font_file_is_noticed(
    config: Path, make_font: MakeFont, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    make_font(dict.fromkeys(CHARACTERS, (0, 0, 500, 500)), name="target")

    assert run("train-vqvae", config) == 1
    assert "font_files" in capsys.readouterr().err


def test_a_setting_missing_from_an_old_record_is_not_compared(config: Path) -> None:
    assert run("train-vqvae", config) == 0
    path = Path("outputs/demo/vqvae/model/training.json")
    record = json.loads(path.read_text("utf-8"))
    del record["vqvae"]["precision"], record["font_files"]
    path.write_text(json.dumps(record))

    assert run("train-vqvae", config) == 0


def test_every_validation_glyph_is_scored(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored: list[int] = []

    class Spy(FakeLpips):
        def update(self, a: torch.Tensor, b: torch.Tensor) -> None:
            scored.append(len(a))
            super().update(a, b)

    monkeypatch.setattr(metrics, "LearnedPerceptualImagePatchSimilarity", Spy)
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config, "--ldm.score-batch-size", "1") == 0

    validation = Path("outputs/demo/splits/val.txt").read_text("utf-8").split()
    assert scored == [1] * len(validation)


def test_existing_split_is_kept(tmp_path: Path) -> None:
    first = load_or_create_splits(
        RunPaths("demo", tmp_path), CHARACTERS, (0.8, 0.2), seed=1
    )

    assert (
        load_or_create_splits(
            RunPaths("demo", tmp_path), CHARACTERS, (0.8, 0.2), seed=1
        )
        == first
    )
    with pytest.raises(ValueError, match="other settings"):
        load_or_create_splits(
            RunPaths("demo", tmp_path), CHARACTERS, (0.8, 0.2), seed=2
        )
    with pytest.raises(ValueError, match="Delete the folder"):
        load_or_create_splits(
            RunPaths("demo", tmp_path), CHARACTERS[:3], (0.8, 0.2), seed=1
        )


def test_the_seed_fixes_the_trained_weights(config: Path) -> None:
    def trained(name: str, seed: str) -> dict[str, torch.Tensor]:
        assert run("train-vqvae", named(config, name), "--vqvae.seed", seed) == 0
        return load_vqvae(Path("outputs") / name / "vqvae" / "model").state_dict()

    def distance(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
        return max((a[key] - b[key]).abs().max().item() for key in a)

    first, same, other = trained("a", "1"), trained("b", "1"), trained("c", "2")

    # Parallel floating point sums are not bit-for-bit repeatable, so allow a
    # small difference between the two runs with the same seed.
    assert distance(first, same) < distance(first, other) / 5


def test_one_experiment_per_name_and_a_resumed_stage_keeps_its_run(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(self: VQVAEModule) -> None:
        if self.current_epoch == 1:
            raise RuntimeError("interrupted")

    # MLflow keeps one connection per tracking URI, so tests share a database:
    # an experiment of its own keeps the runs of other tests out.
    flags = ("--vqvae.epochs", "2")
    config = named(config, "resumed")
    with monkeypatch.context() as patch:
        patch.setattr(VQVAEModule, "on_train_epoch_start", interrupt)
        assert run("train-vqvae", config, *flags) == 1
    # A setting that does not change the result may differ when it continues.
    assert run("train-vqvae", config, *flags, "--vqvae.preview-every", "1") == 0

    client = MlflowClient(MLFLOW_URI)
    experiment = client.get_experiment_by_name("resumed")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert [r.info.run_name for r in runs] == ["vqvae"]


def test_changing_the_noising_process_needs_another_model(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0

    assert run("generate", config, "--ldm.beta-end", "0.02") == 1
    assert "ldm.beta_end is 0.02" in capsys.readouterr().err


@pytest.mark.parametrize("stage", ["vqvae", "ldm"])
def test_a_resumed_training_draws_what_an_uninterrupted_one_would(
    config: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """The order of the glyphs and the noise of every epoch."""
    module = {"vqvae": VQVAEModule, "ldm": LDMModule}[stage]
    step = module.training_step
    seen: list[tuple[int, list[int], list[float]]] = []

    def spy(self, batch, batch_idx):
        noise = torch.rand(3, device=batch["target"].device).tolist()
        seen.append((self.current_epoch, batch["codepoint"].tolist(), noise))
        return step(self, batch, batch_idx)

    def interrupt(self) -> None:
        if self.current_epoch == 1:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(module, "training_step", spy)
    # Workers, because starting them draws from a generator too.
    flags = (f"--{stage}.epochs", "3", "--hardware.num-workers", "1")

    def train(name: str) -> int:
        if stage == "ldm":
            assert run("train-vqvae", named(config, name)) == 0
            seen.clear()  # only the stage under test
        return run(f"train-{stage}", named(config, name), *flags)

    assert train("whole") == 0
    whole, seen[:] = list(seen), []
    with monkeypatch.context() as patch:
        patch.setattr(module, "on_train_epoch_start", interrupt, raising=False)
        assert train("resumed") == 1
    assert run(f"train-{stage}", named(config, "resumed"), *flags) == 0

    assert seen == whole
    orders = [codepoints for _, codepoints, _ in whole]
    assert orders[:2] != orders[2:4]  # still a new order each epoch
