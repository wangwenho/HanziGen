"""Which devices the steps run on."""

from typing import Any

import torch

from hanzigen.config import HardwareConfig

# `ddp` would run the whole command again in every process, and the code around
# `fit` (writing records, measuring the latent space, then drawing glyphs in
# `run`) is meant to run once. `ddp_spawn` starts its processes inside `fit`, so
# only the training is shared.
MULTI_GPU_STRATEGY = "ddp_spawn"


def check_gpus(hardware: HardwareConfig) -> None:
    """Raise if a GPU of `hardware.gpus` does not exist. Without CUDA they are
    ignored."""
    if not torch.cuda.is_available():
        return
    count = torch.cuda.device_count()
    missing = [gpu for gpu in hardware.gpus if gpu >= count]
    if missing:
        raise ValueError(
            f"hardware.gpus lists {missing}, but there are {count} GPUs "
            f"(0 to {count - 1})"
        )


def device(hardware: HardwareConfig) -> torch.device:
    """Where everything but the training itself runs: the first of
    `hardware.gpus`, or the CPU without CUDA."""
    check_gpus(hardware)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda", hardware.gpus[0])


def describe(hardware: HardwareConfig) -> str:
    """The devices a training runs on, by name."""
    if not torch.cuda.is_available():
        return "the CPU, as there is no NVIDIA GPU: this is very slow"
    return ", ".join(torch.cuda.get_device_name(gpu) for gpu in hardware.gpus)


def trainer_options(hardware: HardwareConfig) -> dict[str, Any]:
    """The devices of the Trainer. Without CUDA, `hardware.gpus` is ignored."""
    if not torch.cuda.is_available():
        return {"accelerator": "auto", "devices": 1}
    if len(hardware.gpus) == 1:
        return {"accelerator": "auto", "devices": hardware.gpus}
    return {
        "accelerator": "gpu",
        "devices": hardware.gpus,
        "strategy": MULTI_GPU_STRATEGY,
    }


def processes(hardware: HardwareConfig) -> int:
    """How many processes train together."""
    devices = trainer_options(hardware)["devices"]
    return len(devices) if isinstance(devices, list) else devices


def batch_per_process(batch_size: int, hardware: HardwareConfig) -> int:
    """`batch_size` counts the glyphs of all processes together."""
    return batch_size // processes(hardware)
