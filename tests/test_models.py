import json
from pathlib import Path

import pytest
import torch

from hanzigen.models.diffusion import initial_noise
from hanzigen.models.factory import (
    build_scheduler,
    build_unet,
    build_vqvae,
    load_vqvae,
)
from hanzigen.models.latent import decode, encode, measure_stats

CONFIGS = Path(__file__).parent.parent / "configs" / "models"


def test_default_architectures_have_the_planned_size() -> None:
    def millions(model: torch.nn.Module) -> float:
        return sum(p.numel() for p in model.parameters()) / 1e6

    assert millions(build_vqvae(CONFIGS / "vqvae.json")) == pytest.approx(
        0.65, abs=0.02
    )
    unet = build_unet(CONFIGS / "unet.json", latent_channels=2)
    assert millions(unet) == pytest.approx(55.5, abs=0.1)


def test_commitment_loss_has_the_smaller_weight(tmp_path: Path) -> None:
    architecture = tmp_path / "vqvae.json"
    architecture.write_text(json.dumps({"latent_channels": 2, "num_vq_embeddings": 4}))
    model = build_vqvae(architecture)

    assert model.quantize.legacy is False
    # The fix survives saving and loading, and keeps the codebook.
    model.save_pretrained(tmp_path / "model")
    loaded = load_vqvae(tmp_path / "model")
    assert loaded.quantize.legacy is False
    assert torch.equal(
        loaded.quantize.embedding.weight, model.quantize.embedding.weight
    )


def test_latents_are_normalized(tmp_path: Path) -> None:
    architecture = tmp_path / "vqvae.json"
    architecture.write_text(json.dumps({"latent_channels": 2, "num_vq_embeddings": 4}))
    model = build_vqvae(architecture).eval()
    batches = [torch.rand(4, 3, 32, 32), torch.rand(2, 3, 32, 32)]

    stats = measure_stats(model, batches)

    latents = torch.cat([encode(model, b) for b in batches])
    normalized = (latents - stats.shift) * stats.scale
    assert normalized.mean().item() == pytest.approx(0, abs=1e-4)
    assert normalized.std(correction=0).item() == pytest.approx(1, abs=1e-4)
    assert decode(model, latents).shape[0] == 6


def test_noise_depends_only_on_seed_and_character() -> None:
    alone = initial_noise([0x4E00], (2, 4, 4), seed=1)
    batched = initial_noise([0x4E8C, 0x4E00], (2, 4, 4), seed=1)

    assert torch.equal(alone[0], batched[1])
    assert not torch.equal(batched[0], batched[1])
    assert not torch.equal(alone, initial_noise([0x4E00], (2, 4, 4), seed=2))


def test_scheduler_uses_the_sigmoid_schedule() -> None:
    betas = build_scheduler().betas

    assert len(betas) == 1000
    assert betas[0].item() == pytest.approx(0.00085, abs=5e-5)
    assert betas[-1].item() == pytest.approx(0.012, abs=5e-5)
    assert betas[500].item() == pytest.approx((0.00085 + 0.012) / 2, abs=1e-4)
