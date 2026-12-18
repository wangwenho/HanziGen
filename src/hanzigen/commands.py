"""What each command does.

Heavy modules are imported inside the functions so that `--help` stays fast.
"""

import re
from pathlib import Path

import yaml

from hanzigen.config import Config


def fetch() -> None:
    from hanzigen.fonts.jigmo import ensure_jigmo

    print(f"Jigmo is ready in {ensure_jigmo()}")


def init(font: Path, name: str | None) -> None:
    """Write a short config for `font` in `configs/`."""
    from hanzigen.fonts.stack import FontStack
    from hanzigen.inference.package import packageable_font

    fonts = FontStack(font)
    name = name or re.sub(r"\s+", "-", font.stem if font.is_file() else font.name)
    settings = {"name": name, "font": {"target": str(font)}}
    Config.model_validate(settings)
    path = Path("configs") / f"{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    text = yaml.safe_dump(settings, sort_keys=False, allow_unicode=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(
                "# Every setting and its default: configs/template.yaml\n" + text
            )
    except FileExistsError:
        raise FileExistsError(
            f"{path} already exists. Edit it, or choose another --name."
        ) from None
    print(f"Wrote {path}")
    try:
        packageable_font(fonts)
    except ValueError as error:
        print(f"Warning: {error}")
    print(f"Next: uv run hanzigen run --config {path}")


def run(config: Config) -> None:
    """Every step from training to the new font. Finished steps are skipped."""
    from hanzigen.fonts.jigmo import DEFAULT_DIR, ensure_jigmo
    from hanzigen.fonts.stack import FontStack
    from hanzigen.inference.package import packageable_font
    from hanzigen.paths import RunPaths

    # Found out now rather than after hours of training.
    packageable_font(FontStack(config.font.target))
    if config.font.reference == DEFAULT_DIR:
        ensure_jigmo()

    for title, step in (
        ("Stage 1: VQ-VAE", train_vqvae),
        ("Stage 2: U-Net", train_ldm),
        ("Drawing the missing glyphs", generate),
    ):
        print(f"\n== {title}")
        step(config)
    if not any((RunPaths(config.name).glyphs_dir / "png").glob("U+*.png")):
        print("The font is missing nothing from the charset: no new font needed.")
        return
    for title, step in (("Tracing outlines", vectorize), ("Writing the font", package)):
        print(f"\n== {title}")
        step(config)


def train_vqvae(config: Config) -> None:
    from hanzigen.training import run

    run.train_vqvae(config)


def train_ldm(config: Config) -> None:
    from hanzigen.training import run

    run.train_ldm(config)


def generate(config: Config) -> None:
    from hanzigen.inference import generate as inference

    inference.generate(config)


def evaluate(config: Config) -> None:
    from hanzigen.inference import evaluate as inference

    inference.evaluate(config)


def vectorize(config: Config) -> None:
    from hanzigen.inference import vectorize as inference

    inference.vectorize(config)


def package(config: Config) -> None:
    from hanzigen.inference import package as inference

    inference.package(config)


def analyze(config: Config) -> None:
    from hanzigen.fonts.coverage import analyze_coverage
    from hanzigen.fonts.jigmo import check_reference
    from hanzigen.fonts.stack import FontStack
    from hanzigen.paths import RunPaths
    from hanzigen.tables import print_coverage

    check_reference(config.font.reference)
    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    report = analyze_coverage(target, reference)
    output_dir = RunPaths(config.name).coverage_dir
    report.save(output_dir)

    for label, fonts, coverage in (
        ("Target:", target, report.target),
        ("Reference:", reference, report.reference),
    ):
        files = ", ".join(path.name for path in fonts.paths)
        print(f"{label:<11}{files} ({coverage.han:,} Chinese characters)")
    if report.trainable:
        print(f"Ready for training: {report.trainable:,} Chinese characters.")
    else:
        print(
            "Not usable: there is no Chinese character that both this font and "
            "the reference font have, so there is nothing to learn from."
        )
    print()
    print_coverage(report.target.charsets, report.reference.charsets)
    print()
    if report.trainable:
        print(
            "To choose which characters to generate, set `inference.charset` in "
            "your config to a name from the first column."
        )
    print(f"Character lists: {output_dir / 'target'}, {output_dir / 'reference'}")
