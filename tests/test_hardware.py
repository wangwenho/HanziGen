"""Which devices training uses."""

import pytest
import torch

from hanzigen import hardware
from hanzigen.config import HardwareConfig


def test_without_cuda_there_is_one_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    several = HardwareConfig(gpus=[0, 1])

    assert hardware.processes(several) == 1
    assert hardware.batch_per_process(16, several) == 16


@pytest.mark.parametrize(
    ("gpus", "batch", "strategy"),
    [([1], 16, None), ([0, 1], 8, "ddp_spawn"), ([0, 1, 2, 3], 4, "ddp_spawn")],
)
def test_the_batch_is_shared_between_the_gpus(
    monkeypatch: pytest.MonkeyPatch,
    gpus: list[int],
    batch: int,
    strategy: str | None,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    options = hardware.trainer_options(HardwareConfig(gpus=gpus))

    assert options["devices"] == gpus
    assert options.get("strategy") == strategy
    assert hardware.batch_per_process(16, HardwareConfig(gpus=gpus)) == batch
