"""The optimizer and schedule of both stages."""

from collections.abc import Iterable

import torch
from lightning.pytorch.utilities.types import OptimizerLRScheduler


def adam_with_cosine_decay(
    parameters: Iterable[torch.nn.Parameter], lr: float, min_lr: float, epochs: int
) -> OptimizerLRScheduler:
    optimizer = torch.optim.Adam(parameters, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=min_lr
    )
    return {"optimizer": optimizer, "lr_scheduler": scheduler}
