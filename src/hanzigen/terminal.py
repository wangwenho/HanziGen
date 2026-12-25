"""What the program prints: a line per event, which starts with its step, and one
style of progress bar. A bar can only redraw itself in a terminal: in a pipe or
a log file, long work prints a line every half minute instead.
"""

import io
import sys
import time
from collections.abc import Iterable, Iterator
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

HEARTBEAT = 30  # seconds between progress lines without a terminal

# Redirected on Windows, Python would write in the code page of the system, which
# cannot hold most Chinese characters.
for _stream in (sys.stdout, sys.stderr):
    if isinstance(_stream, io.TextIOWrapper) and not _stream.isatty():
        _stream.reconfigure(encoding="utf-8")

console = Console(highlight=False, emoji=False)


def say(step: str, message: str) -> None:
    console.print(f"{step:<10} {message}", markup=False, soft_wrap=True)


class Bar:
    """The progress of `total` things, or of an unknown number. `counts` shows how
    many in the lines of a log, and `heartbeat` whether there are any."""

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
        self._said = time.monotonic()
        self._bar = None
        if console.is_terminal and not console.is_dumb_terminal:
            self._bar = Progress(
                TextColumn("{task.description}", markup=False),
                BarColumn(),
                TaskProgressColumn(),
                TimeRemainingColumn(),
                console=console,
                transient=True,
            )
            self._task = self._bar.add_task(f"{step:<10} {note}", total=total)
            self._bar.start()

    def advance(self, amount: int = 1) -> None:
        self.done += amount
        if self._bar:
            self._bar.advance(self._task, amount)
        elif self.heartbeat and time.monotonic() - self._said >= HEARTBEAT:
            share = f"{self.done * 100 // self.total}%" if self.total else ""
            count = f"  {self.done:,}/{self.total:,}" if self.counts else ""
            say(self.step, f"{share}{count}".strip() or f"{self.done:,}")
            self._said = time.monotonic()

    def describe(self, note: str) -> None:
        if self._bar:
            self._bar.update(self._task, description=f"{self.step:<10} {note}")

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
