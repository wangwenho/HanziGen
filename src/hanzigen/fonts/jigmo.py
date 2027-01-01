"""The Jigmo reference font (CC0 1.0).

https://kamichikoichi.github.io/jigmo/
"""

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from hanzigen.files import written_whole
from hanzigen.terminal import Bar, say

URL = "https://kamichikoichi.github.io/jigmo/Jigmo-20250912.zip"
SHA256 = "5744c7386d129475d87607ca66d043c8793c65448adeaedc921b6931890e5d0b"
FONT_FILES = ("Jigmo.ttf", "Jigmo2.ttf", "Jigmo3.ttf")
DEFAULT_DIR = Path("data/fonts/jigmo")


def ensure_reference(path: Path) -> None:
    """Download Jigmo if it is the configured reference and not there yet."""
    if path == DEFAULT_DIR:
        ensure_jigmo()


def ensure_jigmo(directory: Path = DEFAULT_DIR) -> Path:
    """Return the Jigmo directory, downloading it first if needed."""
    if all((directory / name).is_file() for name in FONT_FILES):
        return directory

    say("jigmo", f"downloading to {directory}")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "jigmo.zip"
        with (
            urllib.request.urlopen(URL, timeout=60) as response,
            archive.open("wb") as file,
        ):
            size = int(response.headers.get("Content-Length") or 0) or None
            with Bar("jigmo", size, "downloading", counts=False) as bar:
                while chunk := response.read(1 << 20):
                    file.write(chunk)
                    bar.advance(len(chunk))
        verify(archive, SHA256)
        extract(archive, directory)
    return directory


def verify(path: Path, sha256: str) -> None:
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != sha256:
        raise RuntimeError(
            f"checksum mismatch for {path.name}: expected {sha256}, got {actual}. "
            "Run the command again to download it anew."
        )


def extract(archive: Path, directory: Path) -> None:
    """Extract the fonts and text files, ignoring any folder structure."""
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            name = Path(info.filename).name
            if info.is_dir() or Path(name).suffix not in {".ttf", ".txt"}:
                continue
            with (
                written_whole(directory / name) as partial,
                zipped.open(info) as source,
                partial.open("wb") as target,
            ):
                shutil.copyfileobj(source, target)
