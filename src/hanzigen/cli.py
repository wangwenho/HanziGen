"""Entry point of the `hanzigen` command.

Usage: hanzigen <command> [--config FILE] [--ldm.batch-size 4 ...]

Precedence: command-line flags > YAML file > defaults in `config.py`.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import tyro
import yaml
from pydantic import ValidationError

from hanzigen.config import Config, load_config

if TYPE_CHECKING:
    from hanzigen.fonts.coverage import CharsetCoverage

COMMANDS = {
    "init": "Create a YAML config for a target font",
    "fetch": "Download the Jigmo reference font",
    "analyze": "Find the characters the font is missing",
    "train-vqvae": "Train the VQ-VAE (stage 1)",
    "train-ldm": "Train the latent diffusion model (stage 2)",
    "evaluate": "Generate validation glyphs and compute metrics",
    "generate": "Generate the missing glyphs",
    "vectorize": "Convert PNG glyphs to SVG",
    "package": "Merge the new glyphs into the target font",
    "run": "Run every step in order",
}
# Commands that take no config
NO_CONFIG = {"fetch"}


def parse_args(argv: Sequence[str] | None = None) -> tuple[str, Config | None]:
    """Return the command and its config. Exits with a message if either is invalid."""
    # argparse picks the command and --config; every other flag is left for tyro.
    parser = argparse.ArgumentParser(prog="hanzigen", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, summary in COMMANDS.items():
        takes_config = name not in NO_CONFIG
        command = commands.add_parser(
            name,
            help=summary,
            description=summary,
            # tyro prints the help of commands that take a config.
            add_help=not takes_config,
            allow_abbrev=False,
        )
        if takes_config:
            command.add_argument("--config", type=Path)
    args, flags = parser.parse_known_args(argv)

    if args.command in NO_CONFIG:
        if flags:
            parser.error(f"unrecognized arguments: {' '.join(flags)}")
        return args.command, None

    try:
        base = load_config(args.config) if args.config else None
    except (OSError, yaml.YAMLError, ValidationError) as error:
        parser.error(f"cannot load {args.config}\n{error}")

    config = tyro.cli(
        Config,
        args=flags,
        default=base,
        prog=f"hanzigen {args.command} [--config FILE]",
        description=f"{COMMANDS[args.command]}. Flags override the values in FILE.",
    )
    assert isinstance(config, Config)  # narrows the type: `base` may be None
    return args.command, config


def fetch() -> None:
    from hanzigen.fonts.jigmo import ensure_jigmo

    print(f"Jigmo is ready in {ensure_jigmo()}")


def analyze(config: Config) -> None:
    # Imported here so that `--help` stays fast.
    from hanzigen.fonts.coverage import analyze_coverage
    from hanzigen.fonts.jigmo import DEFAULT_DIR
    from hanzigen.fonts.render import GlyphRenderer
    from hanzigen.fonts.stack import FontStack
    from hanzigen.paths import RunPaths

    reference = config.font.reference
    if reference == DEFAULT_DIR and not reference.exists():
        raise FileNotFoundError(
            f"Jigmo is not in {reference}. Download it with: uv run hanzigen fetch"
        )
    renderer = GlyphRenderer(
        FontStack(config.font.target),
        img_size=config.data.img_size,
        padding=config.data.padding,
        vertical_center=config.font.vertical_center,
    )
    reference_fonts = FontStack(reference)
    report = analyze_coverage(renderer, reference_fonts)
    output_dir = RunPaths(config.name).coverage_dir
    report.save(output_dir)

    for label, fonts, coverage in (
        ("Target", renderer.fonts, report.target),
        ("Reference", reference_fonts, report.reference),
    ):
        files = ", ".join(path.name for path in fonts.paths)
        print(f"{label + ':':<11}{files} ({coverage.han:,} Chinese characters)")
    if report.trainable:
        print(f"Ready for training: {report.trainable:,} Chinese characters.")
    else:
        print(
            "Not usable: there is no Chinese character that both this font and "
            "the reference font have, so there is nothing to learn from."
        )
    if report.clipped:
        examples = "".join(chr(c) for c in report.clipped[:10])
        print(
            f"Warning: {len(report.clipped)} glyphs do not fit in the image "
            f"({examples}). Set data.padding to {report.required_padding:.2f} or more."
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


def print_coverage(
    target: list["CharsetCoverage"], reference: list["CharsetCoverage"]
) -> None:
    """One row per charset, with the two fonts side by side."""
    from rich import box
    from rich.console import Console
    from rich.table import Table

    table = Table(box=box.ROUNDED)
    table.add_column("charset", no_wrap=True)
    for font in ("target", "reference"):
        for column in ("covered", "missing", "%"):
            table.add_column(f"{font}\n{column}", justify="right", no_wrap=True)

    for row, other in zip(target, reference, strict=True):
        # An "all" row would only repeat the numbers of the standard above it.
        if row.name.endswith("/all"):
            continue
        # A line before each region.
        if row.depth == 0:
            table.add_section()
        cells = []
        for coverage in (row, other):
            color = coverage_color(coverage.percent)
            cells += [
                f"{len(coverage.covered):,}",
                f"{len(coverage.missing):,}",
                f"[{color}]{coverage.percent}%[/]",
            ]
        # Standards are indented below their region, levels below their standard.
        name = "  " * row.depth + row.name
        table.add_row(name, *cells, style="bold" if row.depth == 0 else None)

    # In a narrow terminal, let lines wrap instead of cutting off numbers.
    console = Console()
    width = console.measure(table, options=console.options.update(max_width=200))
    Console(width=max(console.width, width.maximum)).print(table)


def coverage_color(percent: int) -> str:
    if percent == 100:
        return "green"
    return "yellow" if percent >= 50 else "red"


def main(argv: Sequence[str] | None = None) -> int:
    command, config = parse_args(argv)
    try:
        if command == "fetch":
            fetch()
        elif command == "analyze":
            assert config is not None
            analyze(config)
        else:
            print(f"{command} is not implemented yet", file=sys.stderr)
            return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
