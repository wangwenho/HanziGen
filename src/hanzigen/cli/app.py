"""The `hanzigen` command.

Every step takes `--config FILE`, and the file name is the name of its outputs.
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
from typing import NoReturn

import tyro
import yaml

from hanzigen.cli import commands
from hanzigen.config import Config, load_config
from hanzigen.terminal import fail

# The checkout that holds this source file (src/hanzigen/cli/app.py).
PROJECT_DIR = Path(__file__).resolve().parents[3]


def in_project_dir() -> bool:
    return Path.cwd() == PROJECT_DIR


@dataclass(frozen=True)
class Command:
    help: str
    run: Callable[..., object]
    reads: str = ""
    """The settings the command uses; empty for `init` and `ui`, which read none."""


COMMANDS = {
    "init": Command("Write a config file and download Jigmo", commands.init),
    "analyze": Command(
        "Find the characters the font is missing",
        commands.analyze,
        reads="font, generate.charsets, generate.missing_only",
    ),
    "train-vqvae": Command(
        "Train the VQ-VAE (stage 1)",
        commands.train_vqvae,
        reads="font, data, hardware, vqvae",
    ),
    "train-ldm": Command(
        "Train the latent diffusion model (stage 2)",
        commands.train_ldm,
        reads="font, data, hardware, ldm",
    ),
    "evaluate": Command(
        "Score the model on validation and training glyphs",
        commands.evaluate,
        reads="font, data, hardware, ldm, evaluate",
    ),
    "generate": Command(
        "Generate the glyphs of the charsets",
        commands.generate,
        reads="font, data, hardware, ldm, generate",
    ),
    "vectorize": Command(
        "Trace the generated glyphs into SVG outlines",
        commands.vectorize,
        reads="hardware, vectorize",
    ),
    "package": Command(
        "Merge the new glyphs into the target font",
        commands.package,
        reads="font, data, ldm, package",
    ),
    "run": Command("Run every step in order", commands.run, reads="everything"),
    "ui": Command("Open the training curves in a browser", commands.ui),
}


class _Parser(argparse.ArgumentParser):
    """Its errors look like the rest of the program's."""

    def error(self, message: str) -> NoReturn:
        fail(message)
        self.exit(2)


def parse_args(argv: Sequence[str] | None = None) -> tuple[str, Config | Path | int]:
    """Return the command and its argument: the config of a step, the file `init`
    writes, or the port of `ui`. Exits with a message if something is invalid."""
    # argparse reads the command and --config; the other flags are left for tyro.
    parser = _Parser(prog="hanzigen", allow_abbrev=False, suggest_on_error=True)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('hanzigen')}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, command in COMMANDS.items():
        subparser = subparsers.add_parser(
            name,
            help=command.help,
            description=command.help,
            # For commands that read a config, --help is handled by tyro.
            add_help=not command.reads,
            allow_abbrev=False,
        )
        if name == "ui":
            subparser.add_argument("--port", type=int, default=5000, help="(5000)")
        else:
            subparser.add_argument(
                "--config",
                type=Path,
                required=name == "init",
                help="such as configs/my-project.yaml",
            )
    args, flags = parser.parse_known_args(argv)

    # Before the config is read: the paths in it start in the project folder.
    asks_help = bool({"-h", "--help"} & set(flags))
    if not (in_project_dir() or asks_help):
        parser.error(f"run hanzigen in its folder:\n  cd {PROJECT_DIR}")

    if not COMMANDS[args.command].reads:
        if flags:
            parser.error(f"unrecognized arguments: {' '.join(flags)}")
        return args.command, args.port if args.command == "ui" else args.config

    if args.config is None and not asks_help:
        parser.error(
            "--config is required. To write one:\n"
            "  uv run hanzigen init --config configs/my-project.yaml"
        )
    try:
        base = load_config(args.config) if args.config else Config()
    except (OSError, yaml.YAMLError, ValueError) as error:
        parser.error(f"cannot load {args.config}\n{error}")

    config = tyro.cli(
        Config,
        args=flags,
        default=base,
        prog=f"hanzigen {args.command} --config FILE",
        description=(
            f"{COMMANDS[args.command].help}. Flags override values in FILE. "
            f"This command reads: {COMMANDS[args.command].reads}."
        ),
    )
    assert isinstance(config, Config)  # `default=base` widens the type to Optional
    if "<" in str(config.font.target):
        parser.error(
            f"set font.target in {args.config}: it is still {config.font.target}"
        )
    return args.command, config


def main(argv: Sequence[str] | None = None) -> int:
    name, argument = parse_args(argv)
    try:
        COMMANDS[name].run(argument)
    except (OSError, ValueError, RuntimeError) as error:
        fail(str(error))
        return 1
    except KeyboardInterrupt:
        fail("interrupted: the same command continues it")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
