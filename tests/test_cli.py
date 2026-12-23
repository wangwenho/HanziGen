from pathlib import Path

import pytest

from hanzigen.cli import COMMANDS, app, main, parse_args
from hanzigen.config import Config


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        "name: my-font\nfont:\n  target: fonts/my-font\nldm:\n  batch_size: 8\n",
        encoding="utf-8",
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
    assert config.name == "my-font"  # YAML
    assert config.ldm.epochs == 200  # default


def test_yaml_kept_without_flags(config_path: Path) -> None:
    _, config = parse_args(["train-ldm", "--config", str(config_path)])

    assert isinstance(config, Config)
    assert config.ldm.batch_size == 8


def test_flags_alone_are_enough() -> None:
    _, config = parse_args(["analyze", "--name", "a", "--font.target", "fonts/a"])

    assert isinstance(config, Config)
    assert config.font.target == Path("fonts/a")


def test_version_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_and_exit(["--version"]) == 0
    assert capsys.readouterr().out.startswith("hanzigen 2.0.0")


def test_ctrl_c_ends_quietly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(COMMANDS, "fetch", app.Command("", interrupted))

    assert main(["fetch"]) == 130
    assert "Interrupted" in capsys.readouterr().err


def test_fetch_needs_no_config() -> None:
    assert parse_args(["fetch"]) == ("fetch", None)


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

    assert run_and_exit(["fetch"]) == 2
    assert f"cd {app.PROJECT_DIR}" in capsys.readouterr().err
    assert run_and_exit(["train-ldm", "--help"]) == 0

    monkeypatch.chdir(app.PROJECT_DIR)
    assert parse_args(["fetch"]) == ("fetch", None)


def test_command_help_lists_flags(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_and_exit(["train-ldm", "--help"]) == 0
    assert "--ldm.batch-size" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["nope"], "invalid choice"),
        (["analyze"], "--font.target"),
        (["analyze", "--config", "nope.yaml"], "cannot load nope.yaml"),
        (["fetch", "--nope"], "unrecognized arguments"),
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
