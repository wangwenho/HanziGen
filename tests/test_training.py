"""Both stages end to end, with tiny models and fonts."""

import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from conftest import MakeFont
from diffusers.models.unets.unet_2d import UNet2DModel

from hanzigen.cli import main
from hanzigen.models.factory import load_vqvae
from hanzigen.training import ldm
from hanzigen.training import run as run_module
from hanzigen.training.splits import load_or_create_splits
from hanzigen.training.vqvae import VQVAEModule

CHARACTERS = [ord(c) for c in "一二三四五六七八九十"]
TINY_VQVAE = {
    "in_channels": 1,
    "out_channels": 1,
    "down_block_types": ["DownEncoderBlock2D"] * 2,
    "up_block_types": ["UpDecoderBlock2D"] * 2,
    "block_out_channels": [8, 16],
    "norm_num_groups": 8,
    "latent_channels": 2,
    "num_vq_embeddings": 8,
    "mid_block_add_attention": False,
}
TINY_UNET = {
    "down_block_types": ["DownBlock2D"] * 2,
    "up_block_types": ["UpBlock2D"] * 2,
    "block_out_channels": [8, 16],
    "norm_num_groups": 8,
    "layers_per_block": 1,
    "add_attention": False,
}


@pytest.fixture
def config(
    make_font: MakeFont, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    glyphs = {c: (100 + 20 * i, 0, 900, 800) for i, c in enumerate(CHARACTERS)}
    (tmp_path / "vqvae.json").write_text(json.dumps(TINY_VQVAE))
    (tmp_path / "unet.json").write_text(json.dumps(TINY_UNET))
    stage = {"batch_size": 4, "epochs": 1, "precision": "32-true", "num_workers": 0}
    settings = {
        "name": "demo",
        "font": {
            "target": str(make_font(glyphs, name="target")),
            "reference": str(make_font(glyphs, name="reference")),
        },
        "data": {"img_size": 32},
        "vqvae": {"architecture": "vqvae.json", **stage},
        "ldm": {"architecture": "unet.json", **stage},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.chdir(tmp_path)
    # The real metric downloads a pretrained network.
    monkeypatch.setattr(ldm, "perceptual_distance", lambda a, b: (a - b).abs().mean())
    monkeypatch.setattr(ldm, "SAMPLE_STEPS", 2)
    return path


def run(command: str, config: Path, *flags: str) -> int:
    return main([command, "--config", str(config), *flags])


def test_both_stages(config: Path) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0

    output = Path("outputs/demo")
    assert len((output / "splits" / "val.txt").read_text().split()) == 2
    for stage in ("vqvae", "ldm"):
        assert (output / "train" / stage / "last.ckpt").is_file()
        assert (output / "train" / stage / "training.yaml").is_file()
        assert (output / "train" / stage / "samples" / "epoch_0001.png").is_file()
    model = output / "model"
    for name in ("vqvae", "unet"):
        assert (model / name / "config.json").is_file()
        assert (model / name / "training.yaml").is_file()
    assert (model / "scheduler" / "scheduler_config.json").is_file()
    assert json.loads((model / "vqvae" / "latent.json").read_text())["scale"] > 0


def test_interrupted_training_continues_by_itself(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(self: VQVAEModule) -> None:
        if self.current_epoch == 1:
            raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(VQVAEModule, "on_train_epoch_start", interrupt)
        assert run("train-vqvae", config, "--vqvae.epochs", "2") == 1
    assert not Path("outputs/demo/model/vqvae/training.yaml").exists()

    assert run("train-vqvae", config, "--vqvae.epochs", "2", "--vqvae.lr", "1") == 1
    assert "vqvae.lr is 1.0" in capsys.readouterr().err

    assert run("train-vqvae", config, "--vqvae.epochs", "2") == 0
    assert "Continuing" in capsys.readouterr().out
    checkpoint = torch.load("outputs/demo/train/vqvae/last.ckpt", weights_only=False)
    assert checkpoint["epoch"] == 1  # the second epoch, counting from 0


def test_a_trained_model_is_skipped_and_never_overwritten(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    weights = Path("outputs/demo/model/vqvae/diffusion_pytorch_model.safetensors")
    before = weights.read_bytes()

    assert run("train-vqvae", config, "--vqvae.num-workers", "1") == 0
    assert "already trained" in capsys.readouterr().out

    assert run("train-vqvae", config, "--vqvae.epochs", "2") == 1
    assert "vqvae.epochs is 2" in capsys.readouterr().err
    Path("vqvae.json").write_text(json.dumps(TINY_VQVAE | {"num_vq_embeddings": 4}))
    assert run("train-vqvae", config) == 1
    assert "architecture is" in capsys.readouterr().err
    assert weights.read_bytes() == before


def test_a_unet_is_not_reused_with_another_vqvae(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0
    latent_file = Path("outputs/demo/model/vqvae/latent.json")
    latent_file.write_text(json.dumps({"shift": 0.5, "scale": 2.0}))

    assert run("train-ldm", config) == 1
    assert "vqvae_sha256" in capsys.readouterr().err


def test_a_gpu_that_is_not_there_is_refused(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    assert run("train-vqvae", config, "--hardware.gpu", "3") == 1
    assert "there are 1 GPUs" in capsys.readouterr().err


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
    (tmp_path / "train.txt").write_text("一\n二\n", encoding="utf-8")
    (tmp_path / "val.txt").write_text("三\n", encoding="utf-8")

    split = load_or_create_splits(tmp_path, CHARACTERS, (0.5, 0.5), seed=9)

    assert split == ([ord("一"), ord("二")], [ord("三")])


@pytest.mark.parametrize("epochs", ["1", "2"])
def test_a_deleted_model_is_saved_again(
    config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    epochs: str,
) -> None:
    """With every epoch done ("1"), or interrupted before the last one ("2")."""

    def interrupt(self: VQVAEModule) -> None:
        if self.current_epoch == 1:
            raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(VQVAEModule, "on_train_epoch_start", interrupt)
        code = run("train-vqvae", config, "--vqvae.epochs", epochs)
    assert code == (0 if epochs == "1" else 1)
    model = Path("outputs/demo/model/vqvae")
    before = load_vqvae(model).state_dict()
    shutil.rmtree(model)

    assert run("train-vqvae", config, "--vqvae.epochs", epochs) == 0
    assert (model / "training.yaml").is_file()
    if epochs == "1":
        assert "weights of the last epoch" in capsys.readouterr().out
        after = load_vqvae(model).state_dict()
        assert all(torch.equal(before[key], after[key]) for key in before)


def test_a_replaced_font_file_is_noticed(
    config: Path, make_font: MakeFont, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("train-vqvae", config) == 0
    make_font({c: (0, 0, 500, 500) for c in CHARACTERS}, name="target")

    assert run("train-vqvae", config) == 1
    assert "font_files" in capsys.readouterr().err


def test_a_setting_missing_from_an_old_record_is_not_compared(config: Path) -> None:
    assert run("train-vqvae", config) == 0
    path = Path("outputs/demo/model/vqvae/training.yaml")
    record = yaml.safe_load(path.read_text("utf-8"))
    del record["vqvae"]["precision"], record["font_files"]
    path.write_text(yaml.safe_dump(record))

    assert run("train-vqvae", config) == 0


def test_every_validation_glyph_is_scored(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored: list[int] = []

    def distance(generated: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        scored.append(len(truth))
        return (generated - truth).abs().mean()

    monkeypatch.setattr(ldm, "perceptual_distance", distance)
    monkeypatch.setattr(run_module, "EVAL_BATCH", 1)
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0

    validation = Path("outputs/demo/splits/val.txt").read_text("utf-8").split()
    assert scored == [1] * len(validation)


def test_existing_split_is_kept(tmp_path: Path) -> None:
    first = load_or_create_splits(tmp_path, CHARACTERS, (0.8, 0.2), seed=1)

    assert load_or_create_splits(tmp_path, CHARACTERS, (0.8, 0.2), seed=1) == first
    with pytest.raises(ValueError, match="other settings"):
        load_or_create_splits(tmp_path, CHARACTERS, (0.8, 0.2), seed=2)
    with pytest.raises(ValueError, match="Delete the folder"):
        load_or_create_splits(tmp_path, CHARACTERS[:3], (0.8, 0.2), seed=1)


def test_the_seed_fixes_the_trained_weights(config: Path) -> None:
    def trained(name: str, seed: str) -> dict[str, torch.Tensor]:
        flags = ("--name", name, "--vqvae.seed", seed)
        assert run("train-vqvae", config, *flags) == 0
        return load_vqvae(Path("outputs") / name / "model" / "vqvae").state_dict()

    def distance(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
        return max((a[key] - b[key]).abs().max().item() for key in a)

    first, same, other = trained("a", "1"), trained("b", "1"), trained("c", "2")

    # Parallel floating point sums are not bit-for-bit repeatable, so allow a
    # small difference between the two runs with the same seed.
    assert distance(first, same) < distance(first, other) / 5


def test_moving_averages_are_saved_next_to_the_best_model(config: Path) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config, "--ldm.ema-decays", "0.5", "0.9") == 0

    model = Path("outputs/demo/model")
    for name in ("unet", "unet_ema0.5", "unet_ema0.9"):
        assert (model / name / "config.json").is_file()
    raw = UNet2DModel.from_pretrained(model / "unet")
    averaged = UNet2DModel.from_pretrained(model / "unet_ema0.5")
    gap = max(
        (a - b).abs().max().item()
        for a, b in zip(raw.parameters(), averaged.parameters(), strict=True)
    )
    assert gap > 0  # an average of the training path is not the last weights


def test_no_average_by_default(config: Path) -> None:
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0

    assert [p.name for p in Path("outputs/demo/model").glob("unet_ema*")] == []


def test_lpips_in_chunks_is_the_mean_over_all_glyphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def distance(a: torch.Tensor, b: torch.Tensor, net_type: str) -> torch.Tensor:
        return (a - b).abs().mean()

    monkeypatch.setattr(ldm, "learned_perceptual_image_patch_similarity", distance)
    monkeypatch.setattr(ldm, "LPIPS_CHUNK", 16)
    generator = torch.Generator().manual_seed(0)
    images = torch.rand(40, 1, 8, 8, generator=generator) * 2 - 1
    truth = torch.rand(40, 1, 8, 8, generator=generator) * 2 - 1

    chunked = ldm.perceptual_distance(images, truth)

    expected = (images.repeat(1, 3, 1, 1) - truth.repeat(1, 3, 1, 1)).abs().mean()
    assert torch.allclose(chunked, expected, atol=1e-6)
