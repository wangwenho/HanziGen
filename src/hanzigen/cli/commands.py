"""What each command does.

Heavy modules are imported inside the functions so that `--help` stays fast.
"""

import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from hanzigen.config import Config, file_name
from hanzigen.terminal import done, hint, say, warn

if TYPE_CHECKING:
    from hanzigen.fonts.stack import FontStack


def init(path: Path) -> None:
    """Write `path`, every setting with its default, and download Jigmo. A file
    that is there is kept, so this is safe to run again."""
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
        say("init", f"wrote {path}")
    except FileExistsError:
        written = False
        say("init", f"kept {path}, which is already there")
    ensure_jigmo()
    say("jigmo", f"ready in {DEFAULT_DIR}")
    analyze = f"uv run hanzigen analyze --config {path}"
    if written:
        hint("init", f"set font.target in {path}, then {analyze}")
    else:
        hint("init", analyze)


def run(config: Config) -> None:
    """Every step from training to the new font. Finished steps are skipped."""
    from hanzigen.fonts.license import check_family_name
    from hanzigen.fonts.package import packageable_fonts
    from hanzigen.fonts.stack import open_target
    from hanzigen.paths import RunPaths

    # Found out now rather than after hours of training.
    for source in packageable_fonts(open_target(config.font.target)):
        check_family_name(source, config.package.family_name)

    if not _analyze(config, full=False):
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


def _evaluate_once(config: Config) -> None:
    """`evaluate`, unless this model already has its scores."""
    from hanzigen.inference import evaluate as inference
    from hanzigen.paths import RunPaths

    if inference.is_current(config):
        say("evaluate", f"already scored -> {RunPaths(config.name).evaluate_dir}")
    else:
        inference.evaluate(config)


def vectorize(config: Config) -> None:
    from hanzigen.inference import vectorize as inference

    inference.vectorize(config)


def package(config: Config) -> None:
    from hanzigen.fonts import package as fonts

    fonts.package(config)


def analyze(config: Config) -> None:
    _analyze(config, full=True)


def _analyze(config: Config, full: bool) -> bool:
    """Write the coverage report and say what it means for this config. `full`
    adds the table of every charset. Returns whether there is anything to learn
    from."""
    from hanzigen.cli.tables import print_coverage
    from hanzigen.fonts.coverage import analyze_coverage
    from hanzigen.fonts.jigmo import ensure_reference
    from hanzigen.fonts.package import packageable_fonts
    from hanzigen.fonts.stack import FontStack, open_target
    from hanzigen.paths import RunPaths

    ensure_reference(config.font.reference)
    target = open_target(config.font.target)
    reference = FontStack(config.font.reference)
    configured = [path.as_posix() for path in config.generate.charsets]
    report = analyze_coverage(target, reference, configured)
    output_dir = RunPaths(config.name).analyze_dir
    report.save(output_dir, keep=configured)

    say(
        "analyze",
        f"{_names(target)}: {report.target.han:,} Chinese characters, "
        f"{report.trainable:,} to learn from",
    )
    say(
        "analyze",
        f"reference {_names(reference)}: {report.reference.han:,} Chinese characters",
    )
    if not report.trainable:
        warn(
            "analyze",
            "not usable: no Chinese character is in both fonts, so there is "
            "nothing to learn from",
        )
        return False
    if full:
        try:
            packageable_fonts(target)
        except ValueError as error:
            warn("analyze", str(error))
        print_coverage(report.target.charsets, report.reference.charsets)
    _print_generation_plan(config, target, reference)
    if full:
        hint(
            "analyze",
            "to draw others, put data/charsets/<charset> in generate.charsets",
        )
        done("analyze", output_dir)
    return True


def _names(fonts: FontStack) -> str:
    return ", ".join(path.name for path in fonts.paths)


def _print_generation_plan(
    config: Config, target: FontStack, reference: FontStack
) -> None:
    """What `generate` would do with the charsets of the config."""
    from hanzigen.charsets import load_charset
    from hanzigen.fonts.coverage import plan_generation

    charsets = config.generate.charsets
    plan = plan_generation(
        load_charset(*charsets), target, reference, config.generate.missing_only
    )
    lists = charsets[0] if len(charsets) == 1 else f"{len(charsets)} lists"
    unknown = plan.asked - plan.drawable
    say(
        "analyze",
        f"generate.charsets ({lists}): {plan.wanted:,} characters, "
        f"{plan.drawable:,} to draw"
        + (f", {unknown:,} not in the reference font" if unknown else ""),
    )


def ui(port: int) -> None:
    """Serve the MLflow UI until Ctrl+C."""
    from hanzigen.paths import MLFLOW_DIR, MLFLOW_URI

    if _answers(port):
        raise RuntimeError(f"port {port} is in use: choose another with --port")
    MLFLOW_DIR.mkdir(exist_ok=True)
    log = MLFLOW_DIR / "ui.log"
    say("ui", "starting ...")
    command = [sys.executable, "-m", "mlflow", "server", "--port", str(port)]
    with log.open("w", encoding="utf-8") as output:
        server = subprocess.Popen(
            [*command, "--backend-store-uri", MLFLOW_URI],
            stdout=output,
            stderr=output,
        )
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        while server.poll() is None and not _answers(port):
            time.sleep(0.2)
        if server.poll() is None:
            say("ui", f"http://127.0.0.1:{port}  (Ctrl+C stops it)")
        server.wait()
        raise RuntimeError(f"the MLflow server stopped: see {log}")
    except KeyboardInterrupt:
        say("ui", "stopped")
    finally:
        signal.signal(signal.SIGTERM, previous)
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=30)


def _answers(port: int) -> bool:
    """Whether something listens on `port` of this machine."""
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0
