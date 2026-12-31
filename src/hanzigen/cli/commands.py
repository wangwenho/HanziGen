"""What each command does.

Heavy modules are imported inside the functions so that `--help` stays fast.
"""

from pathlib import Path

from hanzigen.config import Config, file_name
from hanzigen.terminal import done, hint, say


def init(path: Path) -> None:
    """Write `path` with every default, and download Jigmo.

    A file that is there is kept, so this is safe to run again.
    """
    from hanzigen.cli.template import render_template
    from hanzigen.fonts.jigmo import DEFAULT_DIR, ensure_jigmo

    if path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"--config takes a .yaml file, got {path}")
    file_name(path.stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(render_template())
        written = True
        done("init", path)
    except FileExistsError:
        written = False
        say("init", f"kept {path}, which is already there")
    ensure_jigmo()
    done("jigmo", DEFAULT_DIR)
    analyze = f"uv run hanzigen analyze --config {path}"
    if written:
        hint("init", f"set font.target in {path}, then {analyze}")
    else:
        hint("init", analyze)


def build(config: Config) -> None:
    """Every step from training to the new font. Finished steps are skipped."""
    from hanzigen.fonts import analyze as fonts
    from hanzigen.fonts.stack import open_target
    from hanzigen.package.license import check_family_name
    from hanzigen.package.volumes import packageable_fonts
    from hanzigen.paths import RunPaths

    # Found out now rather than after hours of training.
    for source in packageable_fonts(open_target(config.font.target)):
        check_family_name(source, config.package.family_name)

    if not fonts.analyze(config, full=False):
        raise ValueError("no Chinese character is in both fonts: nothing to learn from")
    train_vqvae(config)
    train_ldm(config)
    _evaluate_once(config)
    generate(config)
    if not any(RunPaths(config.name).generate_dir.glob("U+*.png")):
        say("package", "the charsets have nothing to add: no new font needed")
        return
    vectorize(config)
    package(config)


def train_vqvae(config: Config) -> None:
    from hanzigen.training import stages

    stages.train_vqvae(config)


def train_ldm(config: Config) -> None:
    from hanzigen.training import stages

    stages.train_ldm(config)


def generate(config: Config) -> None:
    from hanzigen.inference import generate as inference

    inference.generate(config)


def evaluate(config: Config) -> None:
    from hanzigen.inference import evaluate as inference

    inference.evaluate(config)


def _evaluate_once(config: Config) -> None:
    """`evaluate`, unless this model already has its scores."""
    from hanzigen.inference import evaluate as inference
    from hanzigen.paths import RunPaths

    if inference.is_current(config):
        say("evaluate", f"already scored -> {RunPaths(config.name).evaluate_dir}")
    else:
        inference.evaluate(config)


def vectorize(config: Config) -> None:
    from hanzigen.vectorize import run

    run.vectorize(config)


def package(config: Config) -> None:
    from hanzigen.package import run

    run.package(config)


def analyze(config: Config) -> None:
    from hanzigen.fonts import analyze as fonts

    fonts.analyze(config)


def mlflow(port: int) -> None:
    from hanzigen import tracking

    tracking.serve(port)
