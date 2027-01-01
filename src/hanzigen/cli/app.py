"""The `hanzigen` command line.

Precedence: flags > YAML file > defaults in `config.py`. Every command runs in
the HanziGen folder, which the paths of a config are relative to.
"""

import argparse
import contextlib
import io
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, NoReturn

import tyro
import yaml
from pydantic import create_model

from hanzigen.cli import commands
from hanzigen.cli.report import config_problem, failure, flag_problem
from hanzigen.config import Config, Section, load_config
from hanzigen.terminal import fail

# The checkout that holds this source file (src/hanzigen/cli/app.py).
PROJECT_DIR = Path(__file__).resolve().parents[3]


def in_project_dir() -> bool:
    return Path.cwd() == PROJECT_DIR


@dataclass(frozen=True)
class Command:
    help: str
    run: Callable[..., object]
    reads: tuple[str, ...] = ()
    """The sections of the config the command uses, which are its flags."""


SECTIONS = tuple(name for name in Config.model_fields if name != "name")


@dataclass(frozen=True)
class _InitArgs:
    config: Path
    """The file to write, such as configs/my-project.yaml."""


@dataclass(frozen=True)
class _MLflowArgs:
    port: int = 5000
    """The port to serve on."""


COMMANDS = {
    "init": Command("Write a config file and download Jigmo", commands.init),
    "analyze": Command(
        "Find the characters the font is missing",
        commands.analyze,
        reads=("font", "generate"),
    ),
    "train-vqvae": Command(
        "Train the VQ-VAE (stage 1)",
        commands.train_vqvae,
        reads=("font", "data", "hardware", "vqvae"),
    ),
    "train-ldm": Command(
        "Train the latent diffusion model (stage 2)",
        commands.train_ldm,
        reads=("font", "data", "hardware", "ldm"),
    ),
    "evaluate": Command(
        "Score the model on validation and training glyphs",
        commands.evaluate,
        reads=("font", "data", "hardware", "ldm", "evaluate"),
    ),
    "generate": Command(
        "Generate the glyphs of the charsets",
        commands.generate,
        reads=("font", "data", "hardware", "ldm", "generate"),
    ),
    "vectorize": Command(
        "Trace the generated glyphs into SVG outlines",
        commands.vectorize,
        reads=("hardware", "vectorize"),
    ),
    "package": Command(
        "Merge the new glyphs into the target font",
        commands.package,
        reads=("font", "data", "ldm", "package"),
    ),
    "build": Command(
        "Run every step, from training to the new font",
        commands.build,
        reads=SECTIONS,
    ),
    "mlflow": Command(
        "Open the MLflow UI: training curves and previews", commands.mlflow
    ),
}


class _Parser(argparse.ArgumentParser):
    """Its errors look like the rest of the program's."""

    def error(self, message: str) -> NoReturn:
        fail(message)
        self.exit(2)


def parse_args(argv: Sequence[str] | None = None) -> tuple[str, Config | Path | int]:
    """Return the command and its argument, or exit with a message.

    The argument is the config of a step, the file `init` writes, or the port of
    `mlflow`.
    """
    # argparse reads the command and --config; tyro reads the rest and shows help.
    parser = _Parser(
        prog="hanzigen",
        description="Chinese font generation and completion system.",
        allow_abbrev=False,
        suggest_on_error=True,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('hanzigen')}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, command in COMMANDS.items():
        subparser = subparsers.add_parser(
            name, help=command.help, add_help=False, allow_abbrev=False
        )
        if command.reads:
            subparser.add_argument("--config", type=Path)
    args, flags = parser.parse_known_args(argv)
    command = COMMANDS[args.command]

    # Before the config is read: the paths in it start in the project folder.
    asks_help = bool({"-h", "--help"} & set(flags))
    if not (in_project_dir() or asks_help):
        parser.error(f"run hanzigen from its folder\nnext: cd {PROJECT_DIR}")

    if not command.reads:
        kind = _InitArgs if args.command == "init" else _MLflowArgs
        options = _read_flags(
            kind, flags, args.command, f"hanzigen {args.command}", command.help
        )
        if isinstance(options, _InitArgs):
            return args.command, options.config
        return args.command, options.port

    if args.config is None and not asks_help:
        parser.error(
            "--config is required\n"
            "next: uv run hanzigen init --config configs/my-project.yaml"
        )
    try:
        base = load_config(args.config) if args.config else Config()
    except (OSError, yaml.YAMLError, ValueError) as error:
        message = f"cannot load {args.config}\n{config_problem(error)}"
        if isinstance(error, FileNotFoundError):
            message += f"\nnext: uv run hanzigen init --config {args.config}"
        parser.error(message)

    chosen = _read_flags(
        _settings(base, command.reads),
        flags,
        args.command,
        f"hanzigen {args.command} --config FILE",
        f"{command.help}. Flags override values in FILE.",
    )
    try:
        # Validated again as a whole: some rules span several sections.
        config = Config.model_validate(base.model_dump() | chosen.model_dump())
    except ValueError as error:
        parser.error(config_problem(error))
    if "<" in str(config.font.target):
        parser.error(
            f"set font.target in {args.config}: it is still {config.font.target}"
        )
    return args.command, config


def _read_flags[T](
    kind: type[T], flags: list[str], command: str, prog: str, description: str
) -> T:
    """`tyro.cli`, with its errors in the style of the program's."""
    printed = io.StringIO()
    try:
        with contextlib.redirect_stderr(printed):
            return tyro.cli(kind, args=flags, prog=prog, description=description)
    except SystemExit as stop:
        if not stop.code:  # --help
            raise
        problem = flag_problem(printed.getvalue())
        fail(f"{problem}\nnext: uv run hanzigen {command} --help")
        raise SystemExit(2) from None


def _config_flag(argv: Sequence[str] | None) -> str | None:
    """The value of --config, to repeat in the command to run next."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config")
    return parser.parse_known_args(argv)[0].config


def _settings(base: Config, sections: tuple[str, ...]) -> type[Section]:
    """A model of `sections` alone, with the values of `base` as its defaults."""
    fields: dict[str, Any] = {
        name: (type(getattr(base, name)), getattr(base, name)) for name in sections
    }
    return create_model("Settings", __base__=Section, **fields)


def main(argv: Sequence[str] | None = None) -> int:
    name, argument = parse_args(argv)
    try:
        COMMANDS[name].run(argument)
    except (OSError, ValueError, RuntimeError) as error:
        if os.environ.get("HANZIGEN_DEBUG"):  # for development: where it came from
            raise
        fail(failure(error, name, _config_flag(argv)))
        return 1
    except KeyboardInterrupt:
        fail("interrupted: the same command continues it")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
