"""What the program prints without a terminal."""

import io
from pathlib import Path

import pytest
from rich.console import Console

from hanzigen import terminal


def test_a_line_starts_with_its_step(capsys: pytest.CaptureFixture[str]) -> None:
    terminal.say("generate", "done: [out] :smile:")

    assert capsys.readouterr().out == "generate   done: [out] :smile:\n"


def test_each_kind_of_line_has_its_word(capsys: pytest.CaptureFixture[str]) -> None:
    terminal.warn("package", "stale")
    terminal.hint("init", "analyze")
    terminal.done("package", Path("my-font.ttf"), "76 characters added")
    terminal.fail("cannot load:\n  a reason")

    output = capsys.readouterr()
    assert output.out == (
        "package    warning: stale\n"
        "init       next: analyze\n"
        "package    done: my-font.ttf  (76 characters added)\n"
    )
    assert output.err == "error      cannot load:\n             a reason\n"


def test_short_work_prints_no_progress(capsys: pytest.CaptureFixture[str]) -> None:
    assert list(terminal.track("vectorize", range(5), 5)) == list(range(5))

    assert capsys.readouterr().out == ""


def test_long_work_prints_a_line_now_and_then(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(terminal, "HEARTBEAT", 0)

    with terminal.Bar("generate", 4000) as bar:
        bar.advance(1000)
    with terminal.Bar("jigmo", 4000, counts=False) as bar:
        bar.advance(1000)
    with terminal.Bar("vqvae", 4000, heartbeat=False) as bar:
        bar.advance(1000)

    assert capsys.readouterr().out == (
        "generate   25%  1,000/4,000  0:00:00 left\njigmo      25%  0:00:00 left\n"
    )


@pytest.mark.parametrize(
    ("count", "text"), [(0, "0 glyphs"), (1, "1 glyph"), (2000, "2,000 glyphs")]
)
def test_a_count_agrees_with_its_noun(count: int, text: str) -> None:
    assert terminal.plural(count, "glyph") == text


def test_a_terminal_gets_a_bar_that_goes_when_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = io.StringIO()
    screen = Console(file=output, force_terminal=True, width=80, _environ={})
    monkeypatch.setattr(terminal, "console", screen)

    with terminal.Bar("generate", 4, "drawing") as bar:
        bar.advance(2)
        bar.describe("still drawing")
        bar.restart(2, "scoring")
        bar.advance()

    assert "generate" in output.getvalue()
    assert "scoring" in output.getvalue()


def test_each_word_has_its_colour_in_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = io.StringIO()
    screen = Console(
        file=output, force_terminal=True, color_system="standard", _environ={}
    )
    monkeypatch.setattr(terminal, "console", screen)
    monkeypatch.setattr(terminal, "error_console", screen)

    terminal.warn("package", "stale")
    terminal.done("package", Path("my-font.ttf"))
    terminal.hint("init", "analyze")
    terminal.fail("no model\nnext: train")

    yellow, green, magenta = "\x1b[33m", "\x1b[32m", "\x1b[35m"
    for word, colour in (("warning:", yellow), ("done:", green), ("next:", magenta)):
        assert f"{colour}{word}\x1b[0m" in output.getvalue()
    assert output.getvalue().count(f"{magenta}next:") == 2
