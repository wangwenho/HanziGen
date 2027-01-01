"""Serving the MLflow UI, without starting a server."""

import subprocess
from pathlib import Path

import pytest

from hanzigen import tracking


class Server:
    """A server process that stops when it is waited for."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.terminated = False

    def poll(self) -> int | None:
        return 0 if self.terminated else None

    def wait(self, timeout: float | None = None) -> int:
        if self.error and not self.terminated:
            raise self.error
        return 0

    def terminate(self) -> None:
        self.terminated = True


def serve(monkeypatch: pytest.MonkeyPatch, server: Server) -> None:
    """Run `tracking.serve` against `server`, which answers once it is started."""
    answers = iter([False])
    monkeypatch.setattr(tracking, "_answers", lambda port: next(answers, True))
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: server)
    tracking.serve(5000)


def test_ctrl_c_stops_the_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    server = Server(KeyboardInterrupt())

    serve(monkeypatch, server)

    assert server.terminated
    output = capsys.readouterr().out
    assert "http://127.0.0.1:5000" in output
    assert "stopped" in output


def test_a_server_that_dies_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="server stopped: see"):
        serve(monkeypatch, Server())
