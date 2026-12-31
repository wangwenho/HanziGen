"""Model construction, latents and noise."""

from pathlib import Path

import pytest
import torch

from hanzigen.config import DataConfig
from hanzigen.models.diffusion import initial_noise
from hanzigen.models.factory import (
    build_scheduler,
    build_unet,
    build_vqvae,
    load_vqvae,
    save_memory_in_training,
)
from hanzigen.models.latent import decode, encode, measure_stats


def test_default_architectures_have_the_planned_size() -> None:
    def millions(model: torch.nn.Module) -> float:
        return sum(p.numel() for p in model.parameters()) / 1e6

    assert millions(build_vqvae(0.25)) == pytest.approx(0.65, abs=0.02)
    unet = build_unet(latent_channels=2)
    assert millions(unet) == pytest.approx(55.5, abs=0.1)


def test_commitment_loss_has_the_smaller_weight(
    tmp_path: Path, tiny_models: Path
) -> None:
    model = build_vqvae(0.25)

    assert model.quantize.legacy is False
    # The fix survives saving and loading, and keeps the codebook.
    model.save_pretrained(tmp_path / "model")
    loaded = load_vqvae(tmp_path / "model")
    assert loaded.quantize.legacy is False
    assert torch.equal(
        loaded.quantize.embedding.weight, model.quantize.embedding.weight
    )


def test_the_vqvae_can_recompute_activations(tiny_models: Path) -> None:
    """diffusers does not declare this on VQModel, so an upgrade could break it."""
    model = build_vqvae(0.25).train()

    save_memory_in_training(model)
    model(torch.rand(2, 1, 32, 32)).sample.mean().backward()

    assert model.is_gradient_checkpointing
    assert all(p.grad is not None for p in model.encoder.parameters())


def test_the_unet_has_the_same_gradients_when_it_saves_memory(
    tiny_models: Path,
) -> None:
    unet = build_unet(latent_channels=2).train()
    inputs, timesteps = torch.rand(2, 4, 16, 16), torch.tensor([1, 2])

    def gradients() -> list[torch.Tensor]:
        unet.zero_grad()
        unet(inputs, timesteps).sample.square().mean().backward()
        return [p.grad.clone() for p in unet.parameters() if p.grad is not None]

    kept = gradients()
    save_memory_in_training(unet)
    recomputed = gradients()

    assert unet.is_gradient_checkpointing
    assert len(recomputed) == len(kept)
    for one, other in zip(kept, recomputed, strict=True):
        torch.testing.assert_close(one, other)


def test_latents_are_normalized(tiny_models: Path) -> None:
    model = build_vqvae(0.25).eval()
    batches = [torch.rand(4, 1, 32, 32), torch.rand(2, 1, 32, 32)]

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
    betas = build_scheduler(1000, 0.00085, 0.012).betas

    assert len(betas) == 1000
    assert betas[0].item() == pytest.approx(0.00085, abs=5e-5)
    assert betas[-1].item() == pytest.approx(0.012, abs=5e-5)
    assert betas[500].item() == pytest.approx((0.00085 + 0.012) / 2, abs=1e-4)


def test_a_broken_architecture_file_is_named(tiny_models: Path) -> None:
    (tiny_models / "vqvae.json").write_text("{")

    with pytest.raises(ValueError, match=r"vqvae\.json is not valid JSON"):
        build_vqvae(0.25)


@pytest.mark.parametrize(
    ("image_size", "fits"), [(320, True), (288, False), (100, False)]
)
def test_the_image_size_has_to_fit_the_models(image_size: int, fits: bool) -> None:
    if fits:
        assert DataConfig(image_size=image_size).image_size == image_size
    else:
        with pytest.raises(ValueError, match="multiple of 64"):
            DataConfig(image_size=image_size)
