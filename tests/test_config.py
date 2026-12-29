from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hanzigen.cli.template import render_template
from hanzigen.config import Config, Section, load_config

MINIMAL = """
font:
  target: data/fonts/my-font
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def written_template(tmp_path: Path) -> Path:
    return write(tmp_path, render_template())


def test_template_shows_the_defaults(tmp_path: Path) -> None:
    assert load_config(written_template(tmp_path)) == Config(name="config")


def test_only_the_font_of_the_template_has_to_be_changed(tmp_path: Path) -> None:
    config = load_config(written_template(tmp_path))

    assert config.font.target == Path("data/fonts/<target-font>")


def test_the_file_name_names_the_run(tmp_path: Path) -> None:
    path = tmp_path / "my-project.yaml"
    path.write_text(MINIMAL, encoding="utf-8")

    assert load_config(path).name == "my-project"
    path.write_text(MINIMAL + "name: other\n", encoding="utf-8")
    with pytest.raises(ValueError, match="file name names the outputs"):
        load_config(path)


@pytest.mark.parametrize("name", ["", "..", "a/b"])
def test_a_name_has_to_be_a_file_name(name: str) -> None:
    with pytest.raises(ValidationError, match="name"):
        Config(name=name)


def test_template_lists_every_setting(tmp_path: Path) -> None:
    written = yaml.safe_load(written_template(tmp_path).read_text(encoding="utf-8"))
    loaded = load_config(written_template(tmp_path)).model_dump(exclude={"name"})

    def keys(mapping: dict) -> set[str]:
        return {
            f"{key}.{inner}" if inner else key
            for key, value in mapping.items()
            for inner in (keys(value) if isinstance(value, dict) else {""})
        }

    assert keys(written) == keys(loaded)


def test_the_template_in_configs_is_what_the_code_writes() -> None:
    path = Path(__file__).parent.parent / "configs" / "template.yaml"

    assert path.read_text(encoding="utf-8") == render_template(), (
        "refresh it with: uv run python -m hanzigen.cli.template"
    )


def test_the_readme_lists_every_setting() -> None:
    """A row of a table for each, with its default."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    missing = []
    for section, values in yaml.safe_load(render_template()).items():
        for key, value in values.items():
            row = f"| `{section}.{key}` | `{yaml_value(value)}` |"
            if row not in readme:
                missing.append(row)

    assert missing == []


def yaml_value(value: object) -> str:
    """A default as the config file writes it."""
    if isinstance(value, list) and isinstance(value[0], str):
        return f"[{', '.join(value)}]"
    return (
        yaml.safe_dump(value, default_flow_style=True).removesuffix("\n...\n").strip()
    )


def test_the_template_has_no_comments() -> None:
    assert "#" not in render_template()


def test_every_setting_is_documented() -> None:
    """The docstrings are the only documentation, shown by `--help`: one line for
    each section and for each setting."""

    def sections(model: type[Section]) -> dict[type[Section], list[str]]:
        found: dict[type[Section], list[str]] = {model: []}
        for name, field in model.model_fields.items():
            if isinstance(field.annotation, type) and issubclass(
                field.annotation, Section
            ):
                found |= sections(field.annotation)
            else:
                found[model].append(name)
        return found

    wrong = []
    for model, settings in sections(Config).items():
        docs = {model.__name__: model.__doc__} | {
            f"{model.__name__}.{name}": model.model_fields[name].description
            for name in settings
        }
        wrong += [name for name, doc in docs.items() if not doc or "\n" in doc]

    assert wrong == []


def test_minimal_yaml_uses_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, MINIMAL))

    assert config.font.target == Path("data/fonts/my-font")
    assert config.generate.charsets == [Path("data/charsets/unicode/core2020/all.txt")]
    assert config.data.image_size == 512
    assert config.ldm.batch_size == 16
    assert config.generate.batch_size == 16
    assert config.hardware.num_workers == 4
    assert config.hardware.compile is False  # a compiler is not there everywhere
    assert config.hardware.save_memory is False  # both stages keep their activations


@pytest.mark.parametrize("setting", ["target", "reference"])
def test_a_font_is_named_by_its_folder(tmp_path: Path, setting: str) -> None:
    font = tmp_path / "a.ttf"
    font.touch()

    with pytest.raises(ValidationError, match="name the folder that holds the font"):
        load_config(write(tmp_path, f"font:\n  {setting}: {font}\n"))


def test_partial_section_keeps_its_own_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, MINIMAL + "vqvae:\n  epochs: 5\n"))

    assert config.vqvae.epochs == 5
    assert config.vqvae.batch_size == 8
    assert config.ldm.batch_size == 16


def test_scientific_notation_without_dot(tmp_path: Path) -> None:
    # PyYAML reads 5e-4 as a string; pydantic converts it.
    config = load_config(write(tmp_path, MINIMAL + "ldm:\n  lr: 5e-4\n"))

    assert config.ldm.lr == pytest.approx(5e-4)


def test_devices_take_one_number_or_a_list(tmp_path: Path) -> None:
    one = load_config(write(tmp_path, MINIMAL + "hardware:\n  devices: 1\n"))
    two = load_config(write(tmp_path, MINIMAL + "hardware:\n  devices: [1, 3]\n"))

    assert one.hardware.devices == [1]
    assert two.hardware.devices == [1, 3]


def test_charsets_are_lists_of_your_choice(tmp_path: Path) -> None:
    charset = tmp_path / "chars.txt"
    charset.write_text("a\n", encoding="utf-8")
    yaml_text = MINIMAL + f"generate:\n  charsets: [{charset}, {charset}]\n"

    loaded = load_config(write(tmp_path, yaml_text))

    assert loaded.generate.charsets == [charset, charset]


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (MINIMAL + "ldm:\n  batchsize: 8\n", "ldm.batchsize"),
        (MINIMAL + "ldm:\n  batch_size: -5\n", "ldm.batch_size"),
        (MINIMAL + "ldm:\n  lr: 0\n", "ldm.lr"),
        (MINIMAL + "data:\n  split_ratios: [0.9, 0.9]\n", "data.split_ratios"),
        (MINIMAL + "package:\n  family_name: a/b\n", "package.family_name"),
        (MINIMAL + "package:\n  family_name: ' '\n", "package.family_name"),
        (MINIMAL + "generate:\n  charsets: []\n", "generate.charsets"),
        (MINIMAL + "generate:\n  charsets: nope.txt\n", "generate.charsets"),
        (MINIMAL + "generate:\n  charsets: [nope.txt]\n", "not a .txt list"),
        (MINIMAL + "generate:\n  charsets: [README.md]\n", "not a .txt list"),
        (MINIMAL + "generate:\n  charsets: [data/charsets/jp]\n", "is a folder"),
        (MINIMAL + "generate:\n  charset: a.txt\n", "generate.charset"),
        (MINIMAL + "charset: data/charsets/jp\n", "charset"),
        (MINIMAL + "evaluate:\n  splits: [val]\n", "evaluate.splits"),
        (MINIMAL + "seed: 1\n", "seed"),
        (MINIMAL + "data:\n  vertical_center: 0\n", "data.vertical_center"),
        (MINIMAL + "hardware:\n  devices: [0, 0]\n", "hardware.devices"),
        (MINIMAL + "hardware:\n  devices: []\n", "hardware.devices"),
        (MINIMAL + "hardware:\n  devices: [0, 1, 2]\n", "vqvae.batch_size"),
        (MINIMAL + "vectorize:\n  num_workers: 2\n", "vectorize.num_workers"),
        (MINIMAL + "vectorize:\n  corner_angle: 30\n", "vectorize.corner_angle"),
        (MINIMAL + "ldm:\n  beta_start: 0.02\n", "beta_start"),
        (MINIMAL + "ldm:\n  train_timesteps: 20\n", "ldm.sample_steps"),
        (MINIMAL + "ldm:\n  min_lr: 0\n", "ldm.min_lr"),
        (MINIMAL + "vqvae:\n  grad_clip: -1\n", "vqvae.grad_clip"),
    ],
)
def test_invalid_value_names_the_field(tmp_path: Path, text: str, field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("accelerator", ["mps", "cpu"])
def test_devices_do_not_split_the_batch_without_cuda(
    tmp_path: Path, accelerator: str
) -> None:
    hardware = f"hardware:\n  accelerator: {accelerator}\n  devices: [0, 1, 2]\n"

    assert load_config(write(tmp_path, MINIMAL + hardware)).vqvae.batch_size == 8
