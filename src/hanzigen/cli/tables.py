"""Terminal tables."""

from rich import box
from rich.console import Console
from rich.table import Table

from hanzigen.charsets import CHARSETS_DIR
from hanzigen.fonts.coverage import CharsetCoverage
from hanzigen.terminal import console


def coverage_color(percent: int) -> str:
    if percent == 100:
        return "green"
    return "yellow" if percent >= 50 else "red"


def print_coverage(
    target: list[CharsetCoverage], reference: list[CharsetCoverage]
) -> None:
    """One row per charset, with the two fonts side by side."""
    table = Table(box=box.ROUNDED)
    table.add_column(f"charset ({CHARSETS_DIR.as_posix()}/)", no_wrap=True)
    for font in ("target", "reference"):
        for column in ("covered", "missing", "%"):
            table.add_column(f"{font}\n{column}", justify="right", no_wrap=True)

    region = None
    for rows in zip(target, reference, strict=True):
        name = rows[0].name
        first = name.split("/")[0]
        if first != region:
            table.add_section()
            region = first
        cells = []
        for row in rows:
            cells += [
                f"{len(row.covered):,}",
                f"{len(row.missing):,}",
                f"[{coverage_color(row.percent)}]{row.percent}%[/]",
            ]
        table.add_row(name, *cells, style="bold" if name.endswith("/") else None)

    # Narrower than the table, rich would cut off numbers; let the terminal wrap.
    width = console.measure(table, options=console.options.update_width(1000)).maximum
    Console(width=max(console.width, width)).print(table)
