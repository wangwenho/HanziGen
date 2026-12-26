"""Downloading the reference font, without the network."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pytest

from hanzigen.fonts import jigmo


def archive(*names: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name in names:
            zipped.writestr(name, name)
    return buffer.getvalue()


class Response(io.BytesIO):
    headers: dict[str, str]


def serve(monkeypatch: pytest.MonkeyPatch, content: bytes, sha256: str) -> list[str]:
    """Answer the download with `content`, and note what was asked for."""
    asked: list[str] = []

    def urlopen(url: str, timeout: float) -> Response:
        asked.append(url)
        response = Response(content)
        response.headers = {"Content-Length": str(len(content))}
        return response

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(jigmo, "SHA256", sha256)
    return asked


def test_the_fonts_are_downloaded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = archive(*(f"Jigmo-1/{name}" for name in jigmo.FONT_FILES), "a/read.me")
    asked = serve(monkeypatch, content, hashlib.sha256(content).hexdigest())

    jigmo.ensure_jigmo(tmp_path / "jigmo")
    jigmo.ensure_jigmo(tmp_path / "jigmo")

    assert asked == [jigmo.URL]
    # Without the folders of the archive, and only fonts and texts.
    names = sorted(path.name for path in (tmp_path / "jigmo").iterdir())
    assert names == sorted(jigmo.FONT_FILES)


def test_a_damaged_download_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, archive("Jigmo.ttf"), "0" * 64)

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        jigmo.ensure_jigmo(tmp_path / "jigmo")

    assert not (tmp_path / "jigmo").exists()
