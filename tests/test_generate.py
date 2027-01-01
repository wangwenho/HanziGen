"""`generate` with the tiny models of the training tests."""

import json
from pathlib import Path
from typing import cast

import pytest
import torch
from fakes import FakeFid, FakeLpips
from helpers import CHARACTERS, drawn, run
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity

from hanzigen import metrics
from hanzigen.inference import evaluate


def test_the_missing_glyphs_are_drawn_once(
    trained: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("generate", trained) == 0
    assert drawn() == ["U+767E.png"]
    assert "cannot draw (千)" in capsys.readouterr().out
    before = Path("outputs/demo/generate/U+767E.png").stat().st_mtime_ns

    assert run("generate", trained) == 0
    output = capsys.readouterr().out
    assert "0 to draw, 1 already there" in output
    assert "change generate.seed and delete its PNG" in output
    assert Path("outputs/demo/generate/U+767E.png").stat().st_mtime_ns == before


def test_a_charset_given_as_a_flag_replaces_the_one_in_the_file(
    trained: Path,
) -> None:
    Path("other.txt").write_text("一\n百\n", encoding="utf-8")  # 一 is in the font

    assert run("generate", trained, "--generate.charsets", "other.txt") == 0

    assert drawn() == ["U+767E.png"]


def test_without_missing_only_every_character_is_drawn(
    trained: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flag = "--generate.no-missing-only"
    assert run("analyze", trained, flag) == 0
    assert "12 characters, 11 to draw" in capsys.readouterr().out

    assert run("generate", trained, flag) == 0

    assert drawn() == sorted(f"U+{c:04X}.png" for c in [*CHARACTERS, ord("百")])


def test_only_the_model_folder_is_needed(trained: Path) -> None:
    for stage in ("vqvae", "ldm"):
        Path(f"outputs/demo/{stage}/checkpoints").rename(f"moved-{stage}")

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


def test_drawn_glyphs_are_kept_until_deleted(trained: Path) -> None:
    assert run("generate", trained) == 0
    png = Path("outputs/demo/generate/U+767E.png")
    before = png.read_bytes()

    assert run("generate", trained, "--generate.seed", "1") == 0
    assert png.read_bytes() == before

    png.unlink()
    assert run("generate", trained, "--generate.seed", "1") == 0
    assert png.read_bytes() != before


def test_another_vqvae_is_refused(
    trained: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    latent = Path("outputs/demo/vqvae/model/latent.json")
    latent.write_text(json.dumps({"shift": 0.5, "scale": 2.0}))

    assert run("generate", trained) == 1
    assert "is not the VQ-VAE" in capsys.readouterr().err


def test_generating_needs_a_trained_model(
    config: Path,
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
    printed = capsys.readouterr().out
    assert "fewer glyphs than the 2048 features" in printed

    output = Path("outputs/demo/evaluate")
    report = json.loads((output / "metrics.json").read_text())
    splits = {
        name: Path(f"outputs/demo/splits/{name}.txt").read_text("utf-8").split()
        for name in ("val", "train")
    }
    for split, characters in splits.items():
        assert report[split]["glyphs"] == len(splits["val"])
        assert set(report[split]["scores"]) == {"lpips", "psnr", "ssim", "fid"}
        assert report[split]["scores"]["fid"] > 0
        scored = {f"U+{ord(c):04X}" for c in characters}
        assert set(report[split]["per_glyph"]) <= scored
        for folder in ("generated", "target"):
            images = {p.stem for p in (output / split / folder).iterdir()}
            assert images == set(report[split]["per_glyph"])
    assert "val    LPIPS" in printed
    assert "train  LPIPS" in printed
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
