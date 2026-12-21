"""Stand-ins for what the tests cannot afford."""

import torch
import torch.distributed as dist


class FakeLpips(torch.nn.Module):
    """The real LPIPS loads a pretrained network, which a test cannot download.
    This one has the same calls: `update`, `compute` and `reset` for a mean over
    batches, and `forward` for the value of each glyph or their mean."""

    built = 0
    """How many have been made."""
    total: torch.Tensor
    count: torch.Tensor

    def __init__(self, net_type: str = "alex", reduction: str = "mean") -> None:
        super().__init__()
        type(self).built += 1
        self.reduction = reduction
        self.register_buffer("total", torch.zeros(()))
        self.register_buffer("count", torch.zeros(()))

    @staticmethod
    def distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a - b).abs().mean(dim=(1, 2, 3))

    def update(self, a: torch.Tensor, b: torch.Tensor) -> None:
        self.total += self.distance(a, b).sum()
        self.count += len(a)

    def compute(self) -> torch.Tensor:
        total, count = self.total.clone(), self.count.clone()
        if dist.is_available() and dist.is_initialized():  # as the real one does
            dist.all_reduce(total)
            dist.all_reduce(count)
        return total / count

    def reset(self) -> None:
        self.total.zero_()
        self.count.zero_()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        distance = self.distance(a, b)
        return distance if self.reduction == "none" else distance.mean()


class FakeFid(torch.nn.Module):
    """The real FID loads the Inception network. This one compares the mean of the
    real images with the mean of the drawn ones, and needs both."""

    built = 0
    """How many have been made."""

    def __init__(self, feature: int = 2048, normalize: bool = False) -> None:
        super().__init__()
        type(self).built += 1
        self.sums = {True: 0.0, False: 0.0}
        self.counts = {True: 0, False: 0}

    def update(self, images: torch.Tensor, real: bool) -> None:
        assert 0 <= images.min() and images.max() <= 1, "FID takes images in [0, 1]"
        assert images.shape[1] == 3, "FID takes RGB images"
        self.sums[real] += images.sum().item()
        self.counts[real] += images.numel()

    def compute(self) -> torch.Tensor:
        real, fake = (self.sums[k] / self.counts[k] for k in (True, False))
        return torch.tensor(abs(real - fake))

    def reset(self) -> None:
        self.sums = {True: 0.0, False: 0.0}
        self.counts = {True: 0, False: 0}
