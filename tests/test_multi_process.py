"""Training on several processes, tried on two CPU processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from diffusers.models.unets.unet_2d import UNet2DModel
from test_training import config  # noqa: F401  (fixture)

from hanzigen.models.factory import load_vqvae

SCRIPT = Path(__file__).with_name("two_processes.py")


def train(config: Path, strategy: str) -> None:  # noqa: F811
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(config), strategy],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def trained_on_two_processes(config: Path) -> list[dict[str, int]]:  # noqa: F811
    train(config, "fork")
    return [
        json.loads(line) for line in Path("notes.jsonl").read_text().split("\n") if line
    ]


# Windows cannot fork, and on macOS a forked process can crash once Apple's
# frameworks, such as Metal, are loaded. The spawned one below runs everywhere.
fork_only = pytest.mark.skipif(sys.platform != "linux", reason="needs a safe fork")


@fork_only
def test_both_stages_train_on_two_processes(
    trained_on_two_processes: list[dict[str, int]],
) -> None:
    world_sizes = [
        n["world_size"] for n in trained_on_two_processes if "world_size" in n
    ]
    assert world_sizes == [2] * 4  # two stages, two processes each

    output = Path("outputs/demo")
    for stage in ("vqvae", "ldm"):
        assert (output / stage / "checkpoints" / "last.ckpt").is_file()
        assert (output / stage / "checkpoints" / "best.ckpt").is_file()
        assert (output / stage / "previews" / "epoch_0001.png").is_file()
        assert not list((output / stage / "checkpoints").glob("*.ckpt.part"))
    assert isinstance(
        UNet2DModel.from_pretrained(output / "ldm" / "model"), UNet2DModel
    )
    assert load_vqvae(output / "vqvae" / "model") is not None


@fork_only
def test_a_batch_is_shared_between_the_processes(
    trained_on_two_processes: list[dict[str, int]],
) -> None:
    sizes = [n["batch_size"] for n in trained_on_two_processes if "batch_size" in n]

    assert sizes == [2, 2]  # a batch of 4 glyphs in each stage, 2 per process


def test_spawned_processes_train_the_first_stage(config: Path) -> None:  # noqa: F811
    train(config, "spawn")

    output = Path("outputs/demo")
    assert (output / "vqvae" / "checkpoints" / "last.ckpt").is_file()
    assert (output / "vqvae" / "model" / "latent.json").is_file()
    assert (output / "vqvae" / "model" / "training.json").is_file()
