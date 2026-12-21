import lightning as L
from lightning.pytorch.accelerators import CUDAAccelerator
from torch.utils.data import DataLoader, default_collate

from hanzigen.dataset.pairs import GlyphBatch, GlyphPair, GlyphPairDataset


class GlyphDataModule(L.LightningDataModule):
    def __init__(
        self,
        train: GlyphPairDataset,
        val: GlyphPairDataset,
        batch_size: int,
        num_workers: int,
    ) -> None:
        super().__init__()
        self.train = train
        self.val = val
        self.batch_size = batch_size
        self.num_workers = num_workers

    def train_dataloader(self) -> DataLoader[GlyphPair]:
        return self._loader(self.train, shuffle=True)

    def val_dataloader(self) -> DataLoader[GlyphPair]:
        return self._loader(self.val, shuffle=False)

    def preview(self, count: int) -> GlyphBatch:
        """The same few validation glyphs every time, to compare across epochs."""
        return default_collate([self.val[i] for i in range(min(count, len(self.val)))])

    def _trains_on_cuda(self) -> bool:
        trainer = getattr(self, "trainer", None)
        return trainer is not None and isinstance(trainer.accelerator, CUDAAccelerator)

    def _loader(
        self, dataset: GlyphPairDataset, shuffle: bool
    ) -> DataLoader[GlyphPair]:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            # Only a GPU reads pinned memory; a process that trains on the CPU
            # must not start CUDA.
            pin_memory=self._trains_on_cuda(),
        )
