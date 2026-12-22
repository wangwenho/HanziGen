"""Train both stages on two CPU processes, as two GPUs would.

Started by `test_multi_process.py` in an interpreter of its own that has no CUDA:
the processes are forked, which a process that has used CUDA cannot do, and
which needs `OMP_NUM_THREADS=1`: a forked process that computes with the
threads of its parent's thread pool hangs. A fork
keeps what is patched here, so the training sees the same stand-ins as in the
other tests. Each process notes its world size, and the data module notes the
batch size it was given.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import lightning as L
from fakes import FakeLpips

from hanzigen import hardware, metrics
from hanzigen.cli import app, main
from hanzigen.dataset.datamodule import GlyphDataModule
from hanzigen.models import architecture
from hanzigen.training import ldm
from hanzigen.training.vqvae import VQVAEModule

NOTES = Path("notes.jsonl")


def note(**fields: object) -> None:
    with NOTES.open("a") as file:
        file.write(json.dumps(fields) + "\n")


def on_train_start(self: L.LightningModule) -> None:
    note(world_size=self.trainer.world_size)


def two_cpus(strategy: str):
    def options(_: object) -> dict[str, object]:
        return {"accelerator": "cpu", "devices": 2, "strategy": strategy}

    return options


original_init = GlyphDataModule.__init__


def noting_init(self: GlyphDataModule, *args: object, **kwargs: object) -> None:
    note(batch_size=kwargs["batch_size"])
    original_init(self, *args, **kwargs)  # ty: ignore[invalid-argument-type]


def tiny_models():
    """The architectures the test wrote next to the config."""
    return patch.object(architecture, "ARCHITECTURES", Path.cwd() / "architectures")


def train_with_fork(config: str) -> int:
    with (
        patch.object(app, "in_project_dir", lambda: True),
        tiny_models(),
        patch.object(hardware, "trainer_options", two_cpus("ddp_fork")),
        patch.object(VQVAEModule, "on_train_start", on_train_start, create=True),
        patch.object(ldm.LDMModule, "on_train_start", on_train_start, create=True),
        patch.object(GlyphDataModule, "__init__", noting_init),
        # The real metric downloads a pretrained network.
        patch.object(metrics, "LearnedPerceptualImagePatchSimilarity", FakeLpips),
    ):
        return max(main([stage, "--config", config]) for stage in STAGES)


def train_with_spawn(config: str) -> int:
    """The strategy for GPUs. Its processes start from scratch, so nothing can be
    patched in them: only the first stage, which needs no pretrained network."""
    with (
        patch.object(app, "in_project_dir", lambda: True),
        tiny_models(),
        patch.object(hardware, "trainer_options", two_cpus("ddp_spawn")),
    ):
        return main(["train-vqvae", "--config", config])


STAGES = ("train-vqvae", "train-ldm")

if __name__ == "__main__":
    config, strategy = sys.argv[1:]
    sys.exit(
        train_with_fork(config) if strategy == "fork" else train_with_spawn(config)
    )
