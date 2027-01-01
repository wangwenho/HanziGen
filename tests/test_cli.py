"""The command line."""

import socket
from pathlib import Path

import pytest

from hanzigen.cli import COMMANDS, app, main, parse_args
from hanzigen.cli.report import flag_problem
from hanzigen.config import Config, load_config
from hanzigen.fonts import jigmo


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "my-font.yaml"
    path.write_text(
        "font:\n  target: fonts/my-font\nldm:\n  batch_size: 8\n", encoding="utf-8"
    )
    return path


def run_and_exit(argv: list[str]) -> int | str | None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    return exit_info.value.code


def test_priority_flag_over_yaml_over_default(config_path: Path) -> None:
    command, config = parse_args(
        ["train-ldm", "--config", str(config_path), "--ldm.batch-size", "4"]
    )

    assert command == "train-ldm"
    assert isinstance(config, Config)
    assert config.ldm.batch_size == 4  # flag
    assert config.font.target == Path("fonts/my-font")  # YAML
    assert config.ldm.epochs == 200  # default
    assert config.name == "my-font"  # the name of the file


def test_yaml_kept_without_flags(config_path: Path) -> None:
    _, config = parse_args(["train-ldm", "--config", str(config_path)])

    assert isinstance(config, Config)
    assert config.ldm.batch_size == 8


def test_a_bad_flag_reads_like_other_errors(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["train-ldm", "--config", str(config_path), "--ldm.batch-size", "-5"]

    assert run_and_exit(argv) == 2

    assert capsys.readouterr().err == (
        "error      --ldm.batch-size: Input should be greater than 0, got -5\n"
        "           next: uv run hanzigen train-ldm --help\n"
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("ldm:\n  batchsize: 8\n", "ldm.batchsize: there is no such setting"),
        ("ldm:\n  batch_size: -5\n", "ldm.batch_size: Input should be greater than 0"),
        ("ldm:\n  beta_start: 0.5\n", "ldm: beta_start must be smaller"),
        ("ldm:\n lr: 1\n  x: 2\n", "line 3, column 4: mapping values are not"),
    ],
)
def test_a_bad_config_names_what_is_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")

    assert run_and_exit(["train-ldm", "--config", str(path)]) == 2

    error = capsys.readouterr().err
    assert message in error
    assert "pydantic" not in error


@pytest.mark.parametrize("rule", ["─", "-"])
def test_a_box_of_tyro_is_read_in_both_alphabets(rule: str) -> None:
    title = " Value error" if rule == "-" else "╭─ Value error ─╮"
    box = [title, rule * 8, "  Missing value", rule * 8, "  For full helptext"]
    if rule == "─":
        box.pop(1)

    assert flag_problem("\n".join(box)) == "Missing value"


def test_a_missing_config_says_how_to_write_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_and_exit(["analyze", "--config", "nope.yaml"]) == 2

    assert "next: uv run hanzigen init --config nope.yaml" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "setting"),
    [("train-vqvae", "vqvae.batch_size"), ("generate", "generate.batch_size")],
)
def test_running_out_of_memory_says_what_to_lower(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    setting: str,
) -> None:
    def full(_: object) -> None:
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB.")

    monkeypatch.setitem(COMMANDS, command, app.Command("", full, reads=("font",)))

    assert main([command, "--config", str(config_path)]) == 1

    error = capsys.readouterr().err
    assert f"out of GPU memory\n           next: lower {setting}" in error


def test_commands_without_a_config() -> None:
    assert parse_args(["mlflow"]) == ("mlflow", 5000)
    assert parse_args(["mlflow", "--port", "8000"]) == ("mlflow", 8000)
    assert parse_args(["init", "--config", "a.yaml"]) == ("init", Path("a.yaml"))


def test_version_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_and_exit(["--version"]) == 0
    assert capsys.readouterr().out.startswith("hanzigen 2.0.0")


def test_ctrl_c_ends_quietly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(COMMANDS, "mlflow", app.Command("", interrupted))

    assert main(["mlflow"]) == 130
    assert "interrupted" in capsys.readouterr().err


def test_debugging_keeps_the_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_: object) -> None:
        raise RuntimeError("broken")

    monkeypatch.setitem(COMMANDS, "mlflow", app.Command("", broken))
    monkeypatch.setenv("HANZIGEN_DEBUG", "1")

    with pytest.raises(RuntimeError, match="broken"):
        main(["mlflow"])


def test_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_and_exit(["--help"]) == 0

    output = capsys.readouterr().out
    assert all(command in output for command in COMMANDS)


def test_commands_run_in_the_project_folder_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The real check, which the other tests replace.
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)

    assert run_and_exit(["mlflow"]) == 2
    assert f"cd {app.PROJECT_DIR}" in capsys.readouterr().err
    assert run_and_exit(["train-ldm", "--help"]) == 0

    monkeypatch.chdir(app.PROJECT_DIR)
    assert parse_args(["mlflow"]) == ("mlflow", 5000)


def test_command_help_lists_flags(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_and_exit(["train-ldm", "--help"]) == 0

    output = capsys.readouterr().out
    assert "--ldm.batch-size" in output
    assert "--name" not in output  # the file name is the name


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["nope"], "invalid choice"),
        (["analyse"], "maybe you meant 'analyze'"),
        (["analyze"], "--config is required"),
        (["init"], "--config"),
        (["analyze", "--config", "nope.yaml"], "cannot load nope.yaml"),
        (["mlflow", "--nope"], "Unrecognized options"),
    ],
)
def test_bad_command_line(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_and_exit(argv) == 2

    output = capsys.readouterr()
    assert message in output.err + output.out


def test_invalid_flag_value_is_rejected(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["train-ldm", "--config", str(config_path), "--ldm.batch-size", "-5"]

    assert run_and_exit(argv) == 2
    assert "greater than 0" in capsys.readouterr().err


@pytest.fixture
def downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, charsets: None
) -> list[bool]:
    """Work in `tmp_path`, and note each time Jigmo is asked for."""
    monkeypatch.chdir(tmp_path)
    asked: list[bool] = []
    monkeypatch.setattr(jigmo, "ensure_jigmo", lambda: asked.append(True))
    return asked


def test_init_writes_a_config_and_downloads_jigmo(
    downloads: list[bool], capsys: pytest.CaptureFixture[str]
) -> None:
    path = Path("configs/my-project.yaml")

    assert main(["init", "--config", str(path)]) == 0

    assert load_config(path) == Config()
    assert downloads == [True]
    assert f"set font.target in {path}" in capsys.readouterr().out


def test_init_again_keeps_the_config(
    downloads: list[bool], capsys: pytest.CaptureFixture[str]
) -> None:
    path = Path("mine.yaml")
    path.write_text("font:\n  target: mine\n", encoding="utf-8")

    assert main(["init", "--config", str(path)]) == 0

    assert path.read_text(encoding="utf-8") == "font:\n  target: mine\n"
    assert downloads == [True]
    assert "kept mine.yaml" in capsys.readouterr().out


def test_init_takes_a_yaml_file(
    downloads: list[bool], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["init", "--config", "my-project"]) == 1
    assert ".yaml" in capsys.readouterr().err
    assert not Path("my-project").exists()


def test_the_font_of_the_template_has_to_be_set(
    downloads: list[bool], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["init", "--config", "my-project.yaml"]) == 0

    assert run_and_exit(["analyze", "--config", "my-project.yaml"]) == 2
    assert "set font.target in my-project.yaml" in capsys.readouterr().err


def test_mlflow_refuses_a_port_in_use(capsys: pytest.CaptureFixture[str]) -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]

        assert main(["mlflow", "--port", str(port)]) == 1

    assert "in use" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "shown", "hidden"),
    [
        ("analyze", "--generate.seed", "--ldm."),
        ("vectorize", "--vectorize.", "--font."),
    ],
)
def test_help_lists_only_what_a_command_reads(
    command: str, shown: str, hidden: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_and_exit([command, "--help"]) == 0

    output = capsys.readouterr().out
    assert shown in output
    assert hidden not in output


def test_a_rule_across_sections_holds_for_flags(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["train-ldm", "--config", str(config_path), "--ldm.train-timesteps", "20"]

    assert run_and_exit(argv) == 2
    assert "ldm.sample_steps is 50" in capsys.readouterr().err
