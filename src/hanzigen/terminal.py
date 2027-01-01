"""Terminal output: a line per event, and one style of progress bar.

Without a terminal there is no bar: long work prints a line every half minute.
Colours go without a terminal or with NO_COLOR.
"""

import io
import sys
import time
from collections.abc import Iterable, Iterator
from datetime import timedelta
from pathlib import Path
from types import TracebackType
from typing import Self

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text

HEARTBEAT = 30  # seconds between progress lines without a terminal
STEP_WIDTH = 10
STEP_STYLE = "cyan"
# The words that tell the kinds of line apart, each in its colour.
WARNING = ("warning:", "yellow")
DONE = ("done:", "green")
NEXT = ("next:", "magenta")

# Redirected on Windows, Python would write in the code page of the system, which
# cannot hold most Chinese characters.
for _stream in (sys.stdout, sys.stderr):
    if isinstance(_stream, io.TextIOWrapper) and not _stream.isatty():
        _stream.reconfigure(encoding="utf-8")

console = Console(highlight=False, emoji=False)
error_console = Console(stderr=True, highlight=False, emoji=False)


def say(step: str, message: str) -> None:
    _print(step, message)


def warn(step: str, message: str) -> None:
    _print(step, WARNING, f" {message}")


def hint(step: str, message: str) -> None:
    """What the user may do next."""
    _print(step, NEXT, f" {message}")


def plural(count: int, noun: str) -> str:
    """`1 glyph`, `2,000 glyphs`."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def done(step: str, output: Path, detail: str = "") -> None:
    """The step has written `output`."""
    note = f"  ({detail})" if detail else ""
    _print(step, DONE, f" {output}{note}")


def fail(message: str) -> None:
    """Why the command stops, on stderr. Further lines line up with the first."""
    indented = message.replace("\n", "\n" + " " * (STEP_WIDTH + 1))
    _print("error", indented, style="bold red", to=error_console)


def _print(
    step: str,
    *parts: str | tuple[str, str],
    style: str = STEP_STYLE,
    to: Console | None = None,
) -> None:
    text = Text.assemble((f"{step:<{STEP_WIDTH}}", style), " ", *parts)
    # The `next:` that an error ends with, on a line of its own.
    indent = " " * (STEP_WIDTH + 1)
    text.highlight_regex(f"(?<=\n{indent}){NEXT[0]}", NEXT[1])
    (to or console).print(text, soft_wrap=True)


class Bar:
    """The progress of `total` things, or of an unknown number.

    `counts` shows how many in the lines of a log, and `heartbeat` whether there
    are any.
    """

    def __init__(
        self,
        step: str,
        total: int | None,
        note: str = "",
        counts: bool = True,
        heartbeat: bool = True,
    ) -> None:
        self.step = step
        self.total = total
        self.counts = counts
        self.heartbeat = heartbeat
        self.done = 0
        self._started = self._said = time.monotonic()
        self._bar = None
        if console.is_terminal and not console.is_dumb_terminal:
            columns = [
                TextColumn(f"{step:<{STEP_WIDTH}}", style=STEP_STYLE, markup=False),
                TextColumn("{task.description}", markup=False),
                BarColumn(),
                TaskProgressColumn(),
            ]
            if counts and total is not None:
                count = "{task.completed:,.0f}/{task.total:,.0f}"
                columns.append(TextColumn(count, markup=False))
            columns.append(TimeRemainingColumn())
            self._bar = Progress(*columns, console=console, transient=True)
            self._task = self._bar.add_task(note, total=total)
            self._bar.start()

    def advance(self, amount: int = 1) -> None:
        self.done += amount
        if self._bar:
            self._bar.advance(self._task, amount)
        elif self.heartbeat and time.monotonic() - self._said >= HEARTBEAT:
            say(self.step, self._progress())
            self._said = time.monotonic()

    def _progress(self) -> str:
        """The line of a log: share, count and time left."""
        if not self.total:
            return f"{self.done:,}"
        parts = [f"{self.done * 100 // self.total}%"]
        if self.counts:
            parts.append(f"{self.done:,}/{self.total:,}")
        if self.done:
            spent = time.monotonic() - self._started
            left = spent * (self.total - self.done) / self.done
            parts.append(f"{timedelta(seconds=round(left))} left")
        return "  ".join(parts)

    def restart(self, total: int, note: str) -> None:
        """Count again from zero, for the next part of the same work."""
        self.total, self.done = total, 0
        self._started = time.monotonic()
        if self._bar:
            self._bar.reset(self._task, total=total, description=note)

    def describe(self, note: str) -> None:
        if self._bar:
            self._bar.update(self._task, description=note)

    def close(self) -> None:
        if self._bar:
            self._bar.stop()
            self._bar = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def track[T](step: str, items: Iterable[T], total: int, note: str = "") -> Iterator[T]:
    """`items`, one step of a bar each."""
    with Bar(step, total, note) as bar:
        for item in items:
            yield item
            bar.advance()
