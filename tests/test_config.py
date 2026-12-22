from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hanzigen.cli.template import render_template
from hanzigen.config import Config, FontConfig, Section, load_config

MINIMAL = """
name: my-font
font:
  target: data/fonts/my-font
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def written_template(tmp_path: Path) -> Path:
    return write(tmp_path, render_template("my-font", "data/fonts/my-font"))


def test_template_shows_the_defaults(tmp_path: Path) -> None:
    expected = Config(
        name="my-font", font=FontConfig(target=Path("data/fonts/my-font"))
    )

    assert load_config(written_template(tmp_path)) == expected


def test_template_lists_every_setting(tmp_path: Path) -> None:
    written = yaml.safe_load(written_template(tmp_path).read_text(encoding="utf-8"))

    def keys(mapping: dict) -> set[str]:
        return {
            f"{key}.{inner}" if inner else key
            for key, value in mapping.items()
            for inner in (keys(value) if isinstance(value, dict) else {""})
        }

    assert keys(written) == keys(load_config(written_template(tmp_path)).model_dump())


def test_the_template_in_configs_is_what_the_code_writes() -> None:
    template = Path(__file__).parent.parent / "configs" / "template.yaml"

    assert template.read_text(encoding="utf-8") == render_template(
        "my-font", "data/fonts/my-font"
    ), "refresh it with: python -m hanzigen.cli.template"


def test_template_names_the_font_in_its_commands() -> None:
    text = render_template("my-font", "data/fonts/my-font")

    assert "--config configs/my-font.yaml" in text
    assert "outputs/my-font/" in text


def test_every_setting_is_documented() -> None:
    """The docstrings are the only documentation: `--help` and the template both
    read them."""

    def sections(model: type[Section]) -> list[type[Section]]:
        found = [model]
        for field in model.model_fields.values():
            if isinstance(field.annotation, type) and issubclass(
                field.annotation, Section
            ):
                found += sections(field.annotation)
        return found

    undocumented = [
        f"{model.__name__}.{name}"
        for model in sections(Config)
        for name, field in model.model_fields.items()
        if not field.description
    ]

    assert undocumented == []


def test_minimal_yaml_uses_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, MINIMAL))

    assert config.font.target == Path("data/fonts/my-font")
    assert config.generate.charset == ["data/charsets/unicode/core2020"]
    assert config.data.img_size == 512
    assert config.ldm.batch_size == 16
    assert config.generate.batch_size == 16
    assert config.hardware.num_workers == 4
    assert config.hardware.compile is True  # the U-Net is compiled
    assert config.hardware.save_memory is False  # and stage 1 keeps its activations


def test_partial_section_keeps_its_own_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, MINIMAL + "vqvae:\n  epochs: 5\n"))

    assert config.vqvae.epochs == 5
    assert config.vqvae.batch_size == 8
    assert config.ldm.batch_size == 16


def test_scientific_notation_without_dot(tmp_path: Path) -> None:
    # PyYAML reads 5e-4 as a string; pydantic converts it.
    config = load_config(write(tmp_path, MINIMAL + "ldm:\n  lr: 5e-4\n"))

    assert config.ldm.lr == pytest.approx(5e-4)


def test_gpus_take_one_number_or_a_list(tmp_path: Path) -> None:
    one = load_config(write(tmp_path, MINIMAL + "hardware:\n  gpus: 1\n"))
    two = load_config(write(tmp_path, MINIMAL + "hardware:\n  gpus: [1, 3]\n"))

    assert one.hardware.gpus == [1]
    assert two.hardware.gpus == [1, 3]


def test_charset_accepts_a_custom_file(tmp_path: Path) -> None:
    charset = tmp_path / "chars.txt"
    charset.write_text("a\n", encoding="utf-8")

    config = load_config(
        write(tmp_path, MINIMAL + f"generate:\n  charset: {charset}\n")
    )

    assert config.generate.charset == [str(charset)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("data/charsets/jp", ["data/charsets/jp"]),
        (
            "[data/charsets/jp/joyo, data/charsets/kr]",
            ["data/charsets/jp/joyo", "data/charsets/kr"],
        ),
    ],
)
def test_charset_takes_one_path_or_a_list(
    tmp_path: Path, text: str, expected: list[str]
) -> None:
    yaml_text = MINIMAL + f"generate:\n  charset: {text}\n"

    assert load_config(write(tmp_path, yaml_text)).generate.charset == expected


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
        (MINIMAL + "generate:\n  charset: jp\n", "generate.charset"),
        (MINIMAL + "generate:\n  charset: []\n", "generate.charset"),
        (MINIMAL + "generate:\n  charset: nope.txt\n", "generate.charset"),
        (MINIMAL + "generate:\n  charset: README.md\n", "not a .txt list"),
        (MINIMAL + "charset: data/charsets/jp\n", "charset"),
        (MINIMAL + "evaluate:\n  splits: [val]\n", "evaluate.splits"),
        (MINIMAL + "seed: 1\n", "seed"),
        (MINIMAL + "data:\n  vertical_center: 0\n", "data.vertical_center"),
        (MINIMAL + "hardware:\n  gpus: [0, 0]\n", "hardware.gpus"),
        (MINIMAL + "hardware:\n  gpus: []\n", "hardware.gpus"),
        (MINIMAL + "hardware:\n  gpus: [0, 1, 2]\n", "vqvae.batch_size"),
        (MINIMAL + "vectorize:\n  num_workers: 2\n", "vectorize.num_workers"),
        (MINIMAL + "vectorize:\n  corner_angle: 30\n", "vectorize.corner_angle"),
        (MINIMAL + "ldm:\n  beta_start: 0.02\n", "beta_start"),
        (MINIMAL + "ldm:\n  timesteps: 20\n", "ldm.sample_steps"),
        (MINIMAL + "ldm:\n  min_lr: 0\n", "ldm.min_lr"),
        (MINIMAL + "vqvae:\n  grad_clip: -1\n", "vqvae.grad_clip"),
    ],
)
def test_invalid_value_names_the_field(tmp_path: Path, text: str, field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        load_config(write(tmp_path, text))
