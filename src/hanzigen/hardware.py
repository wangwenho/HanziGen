"""Which devices the steps run on."""

from typing import Any, Literal

import torch

from hanzigen.config import HardwareConfig
from hanzigen.terminal import plural

# `ddp` would run the whole command again in every process, and the code around
# `fit` (writing records, measuring the latent space, then drawing glyphs in
# `build`) is meant to run once. `ddp_spawn` starts its processes inside `fit`, so
# only the training is shared.
MULTI_GPU_STRATEGY = "ddp_spawn"


def accelerator(hardware: HardwareConfig) -> Literal["cuda", "mps", "cpu"]:
    """What `hardware.accelerator` stands for on this machine.

    Raises if it names one that is not there, rather than falling back to the CPU.
    """
    wanted = hardware.accelerator
    if wanted == "cpu":
        return "cpu"
    if wanted in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if wanted in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps"
    if wanted == "auto":
        return "cpu"
    raise ValueError(
        f"hardware.accelerator is {wanted}, which PyTorch cannot use on this "
        "machine. Set it to auto, or check the driver and the installed build."
    )


def check_devices(hardware: HardwareConfig) -> None:
    """Raise if the accelerator, or a GPU of `hardware.devices`, does not exist."""
    if accelerator(hardware) != "cuda":
        return
    count = torch.cuda.device_count()
    missing = [gpu for gpu in hardware.devices if gpu >= count]
    if missing:
        raise ValueError(
            f"hardware.devices lists {missing}, but there {'is' if count == 1 else 'are'} "
            f"{plural(count, 'GPU')}, numbered from 0"
        )


def device(hardware: HardwareConfig) -> torch.device:
    """Where everything but the training itself runs.

    On CUDA, the first of `hardware.devices`.
    """
    check_devices(hardware)
    kind = accelerator(hardware)
    if kind == "cuda":
        return torch.device("cuda", hardware.devices[0])
    return torch.device(kind)


def describe(hardware: HardwareConfig, training: bool = False) -> str:
    """The devices a step runs on, by name.

    Only training uses more than the first of `hardware.devices`.
    """
    match accelerator(hardware):
        case "cuda":
            gpus = hardware.devices if training else hardware.devices[:1]
            return ", ".join(map(torch.cuda.get_device_name, gpus))
        case "mps":
            return "Apple GPU (MPS)"
        case "cpu":
            return "CPU (very slow)"


def trainer_options(hardware: HardwareConfig) -> dict[str, Any]:
    """The devices of the Trainer. Only CUDA uses `hardware.devices`."""
    kind = accelerator(hardware)
    if kind != "cuda":
        return {"accelerator": kind, "devices": 1}
    options: dict[str, Any] = {"accelerator": kind, "devices": hardware.devices}
    if len(hardware.devices) > 1:
        options["strategy"] = MULTI_GPU_STRATEGY
    return options


def processes(hardware: HardwareConfig) -> int:
    """How many processes train together."""
    devices = trainer_options(hardware)["devices"]
    return len(devices) if isinstance(devices, list) else devices


def batch_per_process(batch_size: int, hardware: HardwareConfig) -> int:
    """`batch_size` counts the glyphs of all processes together."""
    return batch_size // processes(hardware)
