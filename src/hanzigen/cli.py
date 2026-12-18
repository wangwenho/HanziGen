"""The `hanzigen` command.

Precedence: command-line flags > YAML file > defaults in `config.py`.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import tyro
import yaml
from pydantic import ValidationError

from hanzigen import commands
from hanzigen.config import Config, load_config


@dataclass(frozen=True)
class Command:
    help: str
    run: Callable[..., None] | None = None
    """None until the command is implemented."""
    needs_config: bool = True


COMMANDS = {
    "init": Command("Create a YAML config for a target font"),
    "fetch": Command(
        "Download the Jigmo reference font", commands.fetch, needs_config=False
    ),
    "analyze": Command("Find the characters the font is missing", commands.analyze),
    "train-vqvae": Command("Train the VQ-VAE (stage 1)", commands.train_vqvae),
    "train-ldm": Command(
        "Train the latent diffusion model (stage 2)", commands.train_ldm
    ),
    "evaluate": Command("Generate validation glyphs and compute metrics"),
    "generate": Command("Generate the missing glyphs", commands.generate),
    "vectorize": Command("Convert PNG glyphs to SVG"),
    "package": Command("Merge the new glyphs into the target font"),
    "run": Command("Run every step in order"),
}


def parse_args(argv: Sequence[str] | None = None) -> tuple[str, Config | None]:
    """Return the command and its config. Exits with a message if either is invalid."""
    # argparse reads the command and --config; the other flags are left for tyro.
    parser = argparse.ArgumentParser(prog="hanzigen", allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, command in COMMANDS.items():
        subparser = subparsers.add_parser(
            name,
            help=command.help,
            description=command.help,
            # For commands with a config, --help is handled by tyro.
            add_help=not command.needs_config,
            allow_abbrev=False,
        )
        if command.needs_config:
            subparser.add_argument("--config", type=Path)
    args, flags = parser.parse_known_args(argv)

    if not COMMANDS[args.command].needs_config:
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
        description=f"{COMMANDS[args.command].help}. Flags override values in FILE.",
    )
    assert isinstance(config, Config)  # `default=base` widens the type to Optional
    return args.command, config


def main(argv: Sequence[str] | None = None) -> int:
    name, config = parse_args(argv)
    run = COMMANDS[name].run
    if run is None:
        print(f"{name} is not implemented yet", file=sys.stderr)
        return 1
    try:
        run() if config is None else run(config)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
