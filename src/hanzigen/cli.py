"""Entry point of the `hanzigen` command.

Usage: hanzigen <command> [--config FILE] [--ldm.batch-size 4 ...]

Precedence: command-line flags > YAML file > defaults in `config.py`.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import tyro
import yaml
from pydantic import ValidationError

from hanzigen.config import Config, load_config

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


def parse_args(argv: Sequence[str] | None = None) -> tuple[str, Config]:
    """Return the command and its config. Exits with a message if either is invalid."""
    # argparse picks the command and --config; every other flag is left for tyro.
    parser = argparse.ArgumentParser(prog="hanzigen", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, summary in COMMANDS.items():
        command = commands.add_parser(
            name, help=summary, add_help=False, allow_abbrev=False
        )
        command.add_argument("--config", type=Path)
    args, flags = parser.parse_known_args(argv)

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


def main(argv: Sequence[str] | None = None) -> int:
    command, _config = parse_args(argv)
    print(f"{command} is not implemented yet", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
