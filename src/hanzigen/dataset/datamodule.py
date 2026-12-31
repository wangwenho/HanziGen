"""The data loaders of a training."""

from collections.abc import Callable, Iterator

import lightning as L
import torch
from lightning.pytorch.accelerators import CUDAAccelerator
from torch.utils.data import DataLoader, Sampler, default_collate

from hanzigen.dataset.pairs import GlyphBatch, GlyphPair, GlyphPairDataset
from hanzigen.seeds import derived_seed


class EpochShuffle(Sampler[int]):
    """A new order each epoch that depends only on the seed and the epoch."""

    def __init__(self, size: int, seed: int, epoch: Callable[[], int]) -> None:
        self.size = size
        self.seed = seed
        self.epoch = epoch

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[int]:
        seed = derived_seed(self.seed, "order", self.epoch())
        generator = torch.Generator().manual_seed(seed)
        yield from torch.randperm(self.size, generator=generator).tolist()


class GlyphDataModule(L.LightningDataModule):
    def __init__(
        self,
        train: GlyphPairDataset,
        val: GlyphPairDataset,
        batch_size: int,
        num_workers: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.train = train
        self.val = val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

    def train_dataloader(self) -> DataLoader[GlyphPair]:
        shuffle = EpochShuffle(len(self.train), self.seed, self._epoch)
        return self._loader(self.train, shuffle)

    def val_dataloader(self) -> DataLoader[GlyphPair]:
        return self._loader(self.val)

    def preview(self, count: int) -> GlyphBatch:
        """The same few validation glyphs every time, to compare across epochs."""
        return default_collate([self.val[i] for i in range(min(count, len(self.val)))])

    def _epoch(self) -> int:
        """The epoch whose order is drawn.

        Not `current_epoch`: a training that continues fetches its first batch before
        that is restored.
        """
        trainer = getattr(self, "trainer", None)
        return (
            0 if trainer is None else trainer.fit_loop.epoch_progress.current.processed
        )

    def _trains_on_cuda(self) -> bool:
        trainer = getattr(self, "trainer", None)
        return trainer is not None and isinstance(trainer.accelerator, CUDAAccelerator)

    def _loader(
        self, dataset: GlyphPairDataset, sampler: Sampler[int] | None = None
    ) -> DataLoader[GlyphPair]:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            # A loader draws a seed for its workers when it starts them; from a
            # generator of its own, that does not move the global one.
            generator=torch.Generator().manual_seed(self.seed),
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            # Only a GPU reads pinned memory; a process that trains on the CPU
            # must not start CUDA.
            pin_memory=self._trains_on_cuda(),
        )
