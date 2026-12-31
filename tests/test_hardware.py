"""Which devices training uses."""

import pytest
import torch

from hanzigen import hardware
from hanzigen.config import HardwareConfig


def machine(monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool = False) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "chosen"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_takes_the_best_there_is(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, chosen: str
) -> None:
    machine(monkeypatch, cuda, mps)

    assert hardware.accelerator(HardwareConfig()) == chosen


@pytest.mark.parametrize("wanted", ["cuda", "mps"])
def test_a_missing_accelerator_is_an_error(
    monkeypatch: pytest.MonkeyPatch, wanted: str
) -> None:
    machine(monkeypatch, cuda=False)
    config = HardwareConfig.model_validate({"accelerator": wanted})

    with pytest.raises(ValueError, match=f"hardware.accelerator is {wanted}"):
        hardware.device(config)


def test_only_training_names_every_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    machine(monkeypatch, cuda=True)
    monkeypatch.setattr(torch.cuda, "get_device_name", "GPU {}".format)
    several = HardwareConfig(devices=[0, 1])

    assert hardware.describe(several, training=True) == "GPU 0, GPU 1"
    assert hardware.describe(several) == "GPU 0"


@pytest.mark.parametrize("wanted", ["mps", "cpu"])
def test_without_cuda_there_is_one_process(
    monkeypatch: pytest.MonkeyPatch, wanted: str
) -> None:
    machine(monkeypatch, cuda=False, mps=True)
    several = HardwareConfig.model_validate({"accelerator": wanted, "devices": [0, 1]})

    assert hardware.trainer_options(several) == {"accelerator": wanted, "devices": 1}
    assert hardware.device(several) == torch.device(wanted)
    assert hardware.batch_per_process(16, several) == 16


@pytest.mark.parametrize(
    ("devices", "batch", "strategy"),
    [([1], 16, None), ([0, 1], 8, "ddp_spawn"), ([0, 1, 2, 3], 4, "ddp_spawn")],
)
def test_the_batch_is_shared_between_the_gpus(
    monkeypatch: pytest.MonkeyPatch,
    devices: list[int],
    batch: int,
    strategy: str | None,
) -> None:
    machine(monkeypatch, cuda=True)
    options = hardware.trainer_options(HardwareConfig(devices=devices))

    assert options["accelerator"] == "cuda"
    assert options["devices"] == devices
    assert options.get("strategy") == strategy
    assert hardware.batch_per_process(16, HardwareConfig(devices=devices)) == batch
