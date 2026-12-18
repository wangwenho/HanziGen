"""`generate` with the tiny models of the training tests."""

import json
from pathlib import Path

import pytest
import yaml
from conftest import MakeFont
from test_training import CHARACTERS, config, run  # noqa: F401  (fixture)

from hanzigen.inference import evaluate

MISSING = "百千"  # the reference font below has the first one only


@pytest.fixture
def trained(
    config: Path,  # noqa: F811
    make_font: MakeFont,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    glyphs = {
        c: (100, 0, 900, 800) for c in [*CHARACTERS, ord(MISSING[0])]
    }  # before training: a font replaced afterwards is refused
    make_font(glyphs, name="reference")
    Path("chars.txt").write_text(
        "".join(f"{chr(c)}\n" for c in CHARACTERS) + "百\n千\n", encoding="utf-8"
    )
    settings = yaml.safe_load(config.read_text())
    settings["inference"] = {"charset": "chars.txt", "sample_steps": 2}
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


def test_chosen_characters_are_drawn_even_if_the_font_has_them(trained: Path) -> None:
    assert run("generate", trained, "--inference.chars", "一二") == 0

    assert drawn() == ["U+4E00.png", "U+4E8C.png"]


def test_only_the_model_folder_is_needed(trained: Path) -> None:
    Path("outputs/demo/train").rename("moved-away")

    assert run("generate", trained) == 0


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (("--inference.sample-steps", "3"), "sample_steps is 3"),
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
    trained: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real metric downloads a pretrained network.
    monkeypatch.setattr(
        evaluate,
        "learned_perceptual_image_patch_similarity",
        lambda a, b, reduction: (a - b).abs().mean(dim=(1, 2, 3)),
    )

    assert run("evaluate", trained, "--evaluate.sample-steps", "2") == 0

    output = Path("outputs/demo/eval")
    report = json.loads((output / "metrics.json").read_text())
    for split in ("train", "val"):
        glyphs = Path(f"outputs/demo/splits/{split}.txt").read_text("utf-8").split()
        assert report[split]["glyphs"] == len(glyphs)
        assert set(report[split]["mean"]) == {"lpips", "psnr", "ssim"}
        for folder in ("gen", "gt"):
            assert len(list((output / split / folder).iterdir())) == len(glyphs)
        assert (output / split / "worst.png").is_file()
