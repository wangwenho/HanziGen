"""`generate` with the tiny models of the training tests."""

import json
from pathlib import Path
from typing import cast

import pytest
import torch
import yaml
from conftest import MakeFont
from fakes import FakeFid, FakeLpips
from test_training import CHARACTERS, config, run  # noqa: F401  (fixture)
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity

from hanzigen import metrics
from hanzigen.inference import evaluate

MISSING = "百千"  # the reference font below has the first one only


@pytest.fixture
def trained(
    config: Path,  # noqa: F811
    make_font: MakeFont,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    glyphs = dict.fromkeys(
        [*CHARACTERS, ord(MISSING[0])], (100, 0, 900, 800)
    )  # before training: a font replaced afterwards is refused
    make_font(glyphs, name="reference")
    Path("chars.txt").write_text(
        "".join(f"{chr(c)}\n" for c in CHARACTERS) + "百\n千\n", encoding="utf-8"
    )
    settings = yaml.safe_load(config.read_text())
    settings["generate"] = {"charset": "chars.txt", "sample_steps": 2}
    config.write_text(yaml.safe_dump(settings))
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0
    return config


def drawn() -> list[str]:
    return sorted(p.name for p in Path("outputs/demo/glyphs/png").iterdir())


def test_the_missing_glyphs_are_drawn_once(
    trained: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("generate", trained) == 0
    assert drawn() == ["U+767E.png"]
    assert "cannot draw (千)" in capsys.readouterr().out
    before = Path("outputs/demo/glyphs/png/U+767E.png").stat().st_mtime_ns

    assert run("generate", trained) == 0
    assert "0 glyphs to draw" in capsys.readouterr().out
    assert Path("outputs/demo/glyphs/png/U+767E.png").stat().st_mtime_ns == before


def test_a_charset_given_as_a_flag_replaces_the_one_in_the_file(
    trained: Path,
) -> None:
    Path("other.txt").write_text("一\n百\n", encoding="utf-8")  # 一 is in the font

    assert run("generate", trained, "--generate.charset", "other.txt") == 0

    assert drawn() == ["U+767E.png"]


def test_only_the_model_folder_is_needed(trained: Path) -> None:
    Path("outputs/demo/train").rename("moved-away")

    assert run("generate", trained) == 0


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (("--data.padding", "0.2"), "data.padding is 0.2"),
    ],
)
def test_changed_settings_are_refused(
    trained: Path,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    message: str,
) -> None:
    assert run("generate", trained) == 0

    assert run("generate", trained, *flags) == 1
    assert message in capsys.readouterr().err


def test_a_deleted_glyph_is_drawn_again_with_another_seed(
    trained: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("generate", trained) == 0
    png = Path("outputs/demo/glyphs/png/U+767E.png")
    before = png.read_bytes()
    assert run("generate", trained) == 0
    assert "another seed" not in capsys.readouterr().out

    assert run("generate", trained, "--generate.seed", "1") == 0
    assert png.read_bytes() == before  # drawn glyphs are kept
    assert "1 of those were drawn with another seed" in capsys.readouterr().out

    png.unlink()
    assert run("generate", trained, "--generate.seed", "1") == 0
    assert png.is_file()
    assert run("generate", trained, "--generate.seed", "1") == 0
    assert "another seed" not in capsys.readouterr().out


def test_another_vqvae_is_refused(
    trained: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    latent = Path("outputs/demo/model/vqvae/latent.json")
    latent.write_text(json.dumps({"shift": 0.5, "scale": 2.0}))

    assert run("generate", trained) == 1
    assert "is not the VQ-VAE" in capsys.readouterr().err


def test_generating_needs_a_trained_model(
    config: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run("generate", config) == 1
    assert "no finished model" in capsys.readouterr().err


def test_the_validation_glyphs_are_scored(
    trained: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    FakeLpips.built = FakeFid.built = 0
    monkeypatch.setattr(metrics, "LearnedPerceptualImagePatchSimilarity", FakeLpips)
    monkeypatch.setattr(metrics, "FrechetInceptionDistance", FakeFid)

    assert run("evaluate", trained, "--evaluate.sample-steps", "2") == 0
    assert "fewer glyphs than the 2048 features" in capsys.readouterr().out

    output = Path("outputs/demo/evaluate")
    report = json.loads((output / "metrics.json").read_text())
    glyphs = Path("outputs/demo/splits/val.txt").read_text("utf-8").split()
    assert report["glyphs"] == len(glyphs)
    assert set(report["scores"]) == {"lpips", "psnr", "ssim", "fid"}
    assert report["scores"]["fid"] > 0
    for folder in ("gen", "gt"):
        assert len(list((output / folder).iterdir())) == len(glyphs)
    # Each is made once, not once per batch.
    assert FakeLpips.built == FakeFid.built == 1


def test_the_metrics_of_a_batch_are_those_of_each_glyph_alone() -> None:
    generator = torch.Generator().manual_seed(0)
    drawn = torch.rand(5, 1, 32, 32, generator=generator) * 2 - 1
    truth = torch.rand(5, 1, 32, 32, generator=generator) * 2 - 1

    batch = evaluate._metrics(
        drawn,
        truth,
        cast("LearnedPerceptualImagePatchSimilarity", FakeLpips(reduction="none")),
    )

    for i in range(5):
        alone = (drawn[i : i + 1], truth[i : i + 1])
        assert batch["psnr"][i] == pytest.approx(
            peak_signal_noise_ratio(*alone, data_range=2.0).item(), abs=1e-4
        )
        assert batch["ssim"][i] == pytest.approx(
            cast(
                "torch.Tensor",
                structural_similarity_index_measure(*alone, data_range=2.0),
            ).item(),
            abs=1e-5,
        )
