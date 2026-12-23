"""The `hanzigen` command.

Precedence: command-line flags > YAML file > defaults in `config.py`.

Every command runs in the HanziGen folder: the paths in a config, `data/`,
`configs/`, `outputs/` and `mlflow/` are all relative to it.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import tyro
import yaml
from pydantic import ValidationError

from hanzigen.cli import commands
from hanzigen.config import Config, load_config

# The checkout that holds this source file (src/hanzigen/cli/app.py).
PROJECT_DIR = Path(__file__).resolve().parents[3]


def in_project_dir() -> bool:
    return Path.cwd() == PROJECT_DIR


@dataclass(frozen=True)
class Command:
    help: str
    run: Callable[..., object]
    reads: str = ""
    """The settings the command uses. Every command takes the whole config."""

    @property
    def needs_config(self) -> bool:
        return bool(self.reads)


COMMANDS = {
    "init": Command("Create a YAML config for a target font", commands.init),
    "fetch": Command("Download the Jigmo reference font", commands.fetch),
    "analyze": Command(
        "Find the characters the font is missing",
        commands.analyze,
        reads="name, font, generate.charset",
    ),
    "train-vqvae": Command(
        "Train the VQ-VAE (stage 1)",
        commands.train_vqvae,
        reads="name, font, data, hardware, vqvae",
    ),
    "train-ldm": Command(
        "Train the latent diffusion model (stage 2)",
        commands.train_ldm,
        reads="name, font, data, hardware, ldm",
    ),
    "evaluate": Command(
        "Score the model on the validation glyphs",
        commands.evaluate,
        reads="name, font, data, hardware, ldm, evaluate",
    ),
    "generate": Command(
        "Generate the missing glyphs",
        commands.generate,
        reads="name, font, data, hardware, ldm, generate",
    ),
    "vectorize": Command(
        "Trace the generated glyphs into SVG outlines",
        commands.vectorize,
        reads="name, hardware, vectorize",
    ),
    "package": Command(
        "Merge the new glyphs into the target font",
        commands.package,
        reads="name, font, data, package",
    ),
    "run": Command(
        "Run every step in order", commands.run, reads="everything but evaluate"
    ),
}


@dataclass(frozen=True)
class InitArgs:
    font: Path
    name: str | None


def parse_args(
    argv: Sequence[str] | None = None,
) -> tuple[str, Config | InitArgs | None]:
    """Return the command and its config. Exits with a message if either is invalid."""
    # argparse reads the command and --config; the other flags are left for tyro.
    parser = argparse.ArgumentParser(prog="hanzigen", allow_abbrev=False)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('hanzigen')}"
    )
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
        if name == "init":
            subparser.add_argument("font", type=Path, help="font file or folder")
            subparser.add_argument("--name", help="name of the config and output")
    args, flags = parser.parse_known_args(argv)

    # Before the config is read: the paths in it start in the project folder.
    if not (in_project_dir() or {"-h", "--help"} & set(flags)):
        parser.error(f"run hanzigen in its folder:\n  cd {PROJECT_DIR}")

    if not COMMANDS[args.command].needs_config:
        if flags:
            parser.error(f"unrecognized arguments: {' '.join(flags)}")
        if args.command == "init":
            return args.command, InitArgs(args.font, args.name)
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
        description=(
            f"{COMMANDS[args.command].help}. Flags override values in FILE. "
            f"This command reads: {COMMANDS[args.command].reads}."
        ),
    )
    assert isinstance(config, Config)  # `default=base` widens the type to Optional
    return args.command, config


def main(argv: Sequence[str] | None = None) -> int:
    name, config = parse_args(argv)
    action = COMMANDS[name].run
    try:
        if isinstance(config, InitArgs):
            action(config.font, config.name)
        elif config is None:
            action()
        else:
            action(config)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. The same command continues it.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
