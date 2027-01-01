"""How a failure reads: what is wrong, then what to do next."""

import re

import yaml
from pydantic import ValidationError

from hanzigen.errors import StepNeeded

# What uses the most GPU memory in each command.
_MEMORY = {
    "train-vqvae": "lower vqvae.batch_size or turn on hardware.save_memory",
    "train-ldm": "lower ldm.batch_size (ldm.score_batch_size while scoring) or turn "
    "on hardware.save_memory",
    "evaluate": "lower evaluate.batch_size",
    "generate": "lower generate.batch_size",
    "build": "lower the batch_size of the step it stopped at",
}


def failure(error: Exception, command: str, config: str | None) -> str:
    """Why a command stopped."""
    if isinstance(error, StepNeeded):
        return f"{error}\nnext: uv run hanzigen {error.step} --config {config}"
    # CUDA and MPS say so in the message, as does a training on several GPUs.
    if command in _MEMORY and "out of memory" in str(error).lower():
        return f"out of GPU memory\nnext: {_MEMORY[command]}, then run it again"
    return str(error)


def config_problem(error: Exception) -> str:
    """What is wrong with a config file, a line per setting."""
    match error:
        case ValidationError():
            return "\n".join(map(_setting, error.errors()))
        case yaml.MarkedYAMLError(problem_mark=yaml.Mark() as mark):
            return f"line {mark.line + 1}, column {mark.column + 1}: {error.problem}"
        case FileNotFoundError():
            return "no such file"
        case OSError(strerror=str(reason)):
            return reason
        case _:
            return str(error)


def _setting(error) -> str:
    name = ".".join(map(str, error["loc"]))
    if error["type"] == "extra_forbidden":
        return f"{name}: there is no such setting"
    message = error["msg"].removeprefix("Value error, ")
    # Our own messages say what they got.
    if error["type"] != "value_error":
        message += f", got {error['input']!r}"
    return f"{name}: {message}" if name else message


def flag_problem(printed: str) -> str:
    """The reason in the box tyro prints for a flag it refuses."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", printed)
    texts = [line.strip(" │╭╰╮╯") for line in plain.splitlines()]
    reason = []
    # The first text is the title. The box is drawn in ASCII where the output
    # cannot hold the lines, with one rule more.
    for text in [text for text in texts if text][1:]:
        if text.strip("─-"):
            reason.append(text)
        elif reason:
            break
    text = " ".join(" ".join(reason).split()).removeprefix("Error parsing ")
    # A value that pydantic refuses arrives with its report on the whole section.
    report = re.match(
        r"(\S+): 1 validation error for \w+ (\S+) (.*?) \[type=.*?input_value=(.*?), ",
        text,
    )
    if report:
        section, field, message, value = report.groups()
        return f"--{section}.{field.replace('_', '-')}: {message}, got {value}"
    return text or printed.strip()
