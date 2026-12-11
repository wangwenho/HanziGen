from pathlib import Path

import pytest
from pydantic import ValidationError

from hanzigen.config import load_config

MINIMAL = """
name: my-font
font:
  target: data/fonts/my-font
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_yaml_uses_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, MINIMAL))

    assert config.font.target == Path("data/fonts/my-font")
    assert config.charset == "core2020"
    assert config.data.img_size == 512
    assert config.ldm.batch_size == 16
    assert config.inference.batch_size == 16


def test_partial_section_keeps_its_own_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, MINIMAL + "vqvae:\n  epochs: 5\n"))

    assert config.vqvae.epochs == 5
    assert config.vqvae.batch_size == 8
    assert config.ldm.batch_size == 16


def test_scientific_notation_without_dot(tmp_path: Path) -> None:
    # PyYAML reads 5e-4 as a string; pydantic converts it.
    config = load_config(write(tmp_path, MINIMAL + "ldm:\n  lr: 5e-4\n"))

    assert config.ldm.lr == pytest.approx(5e-4)


def test_charset_accepts_a_custom_file(tmp_path: Path) -> None:
    charset = tmp_path / "chars.txt"
    charset.write_text("a\n", encoding="utf-8")

    config = load_config(write(tmp_path, MINIMAL + f"charset: {charset}\n"))

    assert config.charset == charset


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("font:\n  target: a\n", "name"),
        ("name: a\nfont: {}\n", "font.target"),
        ("name: a/b\nfont:\n  target: a\n", "name"),
        (MINIMAL + "ldm:\n  batchsize: 8\n", "ldm.batchsize"),
        (MINIMAL + "ldm:\n  batch_size: -5\n", "ldm.batch_size"),
        (MINIMAL + "ldm:\n  lr: 0\n", "ldm.lr"),
        (MINIMAL + "data:\n  split_ratios: [0.9, 0.9]\n", "data.split_ratios"),
        (MINIMAL + "charset: nope\n", "charset"),
    ],
)
def test_invalid_value_names_the_field(tmp_path: Path, text: str, field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        load_config(write(tmp_path, text))
