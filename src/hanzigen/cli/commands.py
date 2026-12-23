"""What each command does.

Heavy modules are imported inside the functions so that `--help` stays fast.
"""

import re
from pathlib import Path
from typing import TYPE_CHECKING

from hanzigen.config import Config

if TYPE_CHECKING:
    from hanzigen.fonts.stack import FontStack


def fetch() -> None:
    from hanzigen.fonts.jigmo import ensure_jigmo

    print(f"Jigmo is ready in {ensure_jigmo()}")


def init(font: Path, name: str | None) -> None:
    """Write `configs/<name>.yaml` for `font`: every setting with its default."""
    from hanzigen.cli.template import render_template
    from hanzigen.fonts.package import packageable_font
    from hanzigen.fonts.stack import FontStack

    fonts = FontStack(font)
    name = name or re.sub(r"\s+", "-", font.stem if font.is_file() else font.name)
    Config.model_validate({"name": name, "font": {"target": str(font)}})
    path = Path("configs") / f"{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(render_template(name, str(font)))
    except FileExistsError:
        raise FileExistsError(
            f"{path} already exists. Edit it, or choose another --name."
        ) from None
    print(f"Wrote {path}")
    try:
        packageable_font(fonts)
    except ValueError as error:
        print(f"Warning: {error}")
    print(f"Next: hanzigen analyze --config {path}   (what is missing)")
    print(f"      hanzigen run --config {path}       (everything)")
    print("      hanzigen run --help                 (what each setting does)")


def run(config: Config) -> None:
    """Every step from training to the new font. Finished steps are skipped."""
    from hanzigen.fonts.jigmo import DEFAULT_DIR, ensure_jigmo
    from hanzigen.fonts.license import check_family_name
    from hanzigen.fonts.package import packageable_font
    from hanzigen.fonts.stack import FontStack
    from hanzigen.paths import RunPaths

    # Found out now rather than after hours of training.
    base = packageable_font(FontStack(config.font.target))
    check_family_name(base, config.package.family_name)
    if config.font.reference == DEFAULT_DIR:
        ensure_jigmo()

    print("== The fonts")
    if not _analyze(config, full=False):
        raise ValueError("no Chinese character is in both fonts: nothing to learn from")
    for title, step in (
        ("Stage 1: VQ-VAE", train_vqvae),
        ("Stage 2: U-Net", train_ldm),
    ):
        print(f"\n== {title}")
        step(config)
    print("\n== Drawing the missing glyphs")
    generate(config)
    if not any(RunPaths(config.name).png_dir.glob("U+*.png")):
        print("The charset has nothing to add to the font: no new font needed.")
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
    from hanzigen.fonts import package as fonts

    fonts.package(config)


def _print_generation_plan(
    config: Config, target: FontStack, reference: FontStack, advice: bool
) -> None:
    """What `generate` would do with the charset of the config; with `advice`,
    also how to change it."""
    from hanzigen.charsets import load_charset
    from hanzigen.fonts.coverage import plan_generation

    charset = config.generate.charset
    plan = plan_generation(load_charset(charset), target, reference)
    print(
        f"generate.charset {charset}: {plan.wanted:,} characters, "
        f"{plan.missing:,} missing from the font, {plan.drawable:,} of them can "
        f"be drawn ({plan.missing - plan.drawable:,} not in the reference font)."
    )
    if advice:
        print(
            "To draw others, name another list or folder in your config, or a .txt "
            "of your own (one character per line):\n\n"
            "  generate:\n"
            "    charset: data/charsets/tw/moe/l1.txt\n"
        )


def analyze(config: Config) -> None:
    _analyze(config, full=True)


def _analyze(config: Config, full: bool) -> bool:
    """Write the coverage report and say what it means for this config. `full`
    adds the table of every charset. Returns whether there is anything to learn
    from."""
    from hanzigen.cli.tables import print_coverage
    from hanzigen.fonts.coverage import analyze_coverage
    from hanzigen.fonts.jigmo import check_reference
    from hanzigen.fonts.stack import FontStack
    from hanzigen.paths import RunPaths

    check_reference(config.font.reference)
    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    report = analyze_coverage(target, reference, [str(config.generate.charset)])
    output_dir = RunPaths(config.name).analyze_dir
    report.save(output_dir)

    for label, fonts, coverage in (
        ("Target:", target, report.target),
        ("Reference:", reference, report.reference),
    ):
        files = ", ".join(path.name for path in fonts.paths)
        print(f"{label:<11}{files} ({coverage.han:,} Chinese characters)")
    if not report.trainable:
        print(
            "Not usable: there is no Chinese character that both this font and "
            "the reference font have, so there is nothing to learn from."
        )
        return False
    print(f"Ready for training: {report.trainable:,} Chinese characters.")
    if full:
        print()
        print_coverage(report.target.charsets, report.reference.charsets)
        print()
    _print_generation_plan(config, target, reference, advice=full)
    if full:
        print(f"Character lists: {output_dir / 'target'}, {output_dir / 'reference'}")
    return True
