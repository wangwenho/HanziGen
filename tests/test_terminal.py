"""What the program prints without a terminal."""

import pytest

from hanzigen import terminal


def test_a_line_starts_with_its_step(capsys: pytest.CaptureFixture[str]) -> None:
    terminal.say("generate", "done -> [out] :smile:")

    assert capsys.readouterr().out == "generate   done -> [out] :smile:\n"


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

    assert capsys.readouterr().out == ("generate   25%  1,000/4,000\njigmo      25%\n")
