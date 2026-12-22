"""Terminal tables."""

from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table

from hanzigen.charsets import CHARSETS_DIR
from hanzigen.fonts.coverage import CharsetCoverage

# Narrower than this, rich would cut off numbers; let the terminal wrap instead.
MIN_WIDTH = 100


def coverage_color(percent: int) -> str:
    if percent == 100:
        return "green"
    return "yellow" if percent >= 50 else "red"


def print_coverage(
    target: list[CharsetCoverage], reference: list[CharsetCoverage]
) -> None:
    """One row per charset, with the two fonts side by side."""
    table = Table(box=box.ROUNDED, caption=f"Names are paths in {CHARSETS_DIR}/")
    table.add_column("charset", no_wrap=True)
    for font in ("target", "reference"):
        for column in ("covered", "missing", "%"):
            table.add_column(f"{font}\n{column}", justify="right", no_wrap=True)

    for rows in zip(target, reference, strict=True):
        name, depth = rows[0].name, rows[0].depth
        if depth == 0:
            table.add_section()
        cells = []
        for row in rows:
            cells += [
                f"{len(row.covered):,}",
                f"{len(row.missing):,}",
                f"[{coverage_color(row.percent)}]{row.percent}%[/]",
            ]
        # The whole path of a list from elsewhere would push the numbers out.
        label = Path(name).name if name.endswith(".txt") else name
        table.add_row(
            "  " * depth + label, *cells, style="bold" if depth == 0 else None
        )

    console = Console()
    console.width = max(console.width, MIN_WIDTH)
    console.print(table)
