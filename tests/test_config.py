from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hanzigen.config import Config, FontConfig, load_config

TEMPLATE = Path(__file__).parent.parent / "configs" / "template.yaml"
MINIMAL = """
name: my-font
font:
  target: data/fonts/my-font
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_template_shows_the_defaults() -> None:
    expected = Config(
        name="my-font", font=FontConfig(target=Path("data/fonts/my-font"))
    )

    assert load_config(TEMPLATE) == expected


def test_template_lists_every_setting() -> None:
    written = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))

    def keys(mapping: dict) -> set[str]:
        return {
            f"{key}.{inner}" if inner else key
            for key, value in mapping.items()
            for inner in (keys(value) if isinstance(value, dict) else {""})
        }

    assert keys(written) == keys(load_config(TEMPLATE).model_dump())


def test_minimal_yaml_uses_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, MINIMAL))

    assert config.font.target == Path("data/fonts/my-font")
    assert config.inference.charset == ["unicode/core2020"]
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

    config = load_config(
        write(tmp_path, MINIMAL + f"inference:\n  charset: {charset}\n")
    )

    assert config.inference.charset == [str(charset)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("jp", ["jp"]),
        ("[jp/jis/l1, jp/joyo]", ["jp/jis/l1", "jp/joyo"]),
    ],
)
def test_charset_takes_one_name_or_a_list(
    tmp_path: Path, text: str, expected: list[str]
) -> None:
    yaml_text = MINIMAL + f"inference:\n  charset: {text}\n"

    assert load_config(write(tmp_path, yaml_text)).inference.charset == expected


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
        (MINIMAL + "inference:\n  charset: nope\n", "inference.charset"),
        (MINIMAL + "inference:\n  charset: [jp, nope]\n", "inference.charset"),
        (MINIMAL + "inference:\n  charset: []\n", "inference.charset"),
    ],
)
def test_invalid_value_names_the_field(tmp_path: Path, text: str, field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        load_config(write(tmp_path, text))
