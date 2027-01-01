"""Errors whose remedy is another step."""


class StepNeeded(RuntimeError):
    """Something an earlier step makes is missing or out of date."""

    def __init__(self, problem: str, step: str) -> None:
        super().__init__(problem)
        self.step = step
        """The command that makes it."""
