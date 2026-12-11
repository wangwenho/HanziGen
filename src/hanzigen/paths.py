"""Where outputs go. No other module builds output paths."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunPaths:
    name: str
    root: Path = Path("outputs")

    @property
    def run_dir(self) -> Path:
        return self.root / self.name

    @property
    def coverage_dir(self) -> Path:
        return self.run_dir / "coverage"
