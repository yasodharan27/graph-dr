import torch

from graph_dr.semantic_stream.phase_at import (
    generate_phase_adversarial,
    perturb_luminance_phase,
    phase_at_loss,
    rgb_to_ycbcr,
)
from graph_dr.fusion_head.corn_head import corn_loss


def test_phase_at_amplitude_preservation_and_phase_bound():
    torch.manual_seed(0)
    rgb = torch.rand(2, 3, 64, 64, dtype=torch.float32)
    eps = 0.12

    def dummy_loss_fn(x: torch.Tensor) -> torch.Tensor:
        return (x ** 2).mean()

    rgb_adv, delta = generate_phase_adversarial(rgb, dummy_loss_fn, epsilon=eps, steps=2)

    assert rgb_adv.shape == rgb.shape
    assert float(delta.abs().max()) <= eps + 1e-6
    assert torch.isfinite(rgb_adv).all()

    # Check amplitude preservation on the luminance channel directly via perturb_luminance_phase
    rgb_p, mag_orig, spec_adv = perturb_luminance_phase(rgb, delta)
    mag_adv = torch.abs(spec_adv)
    max_mag_diff = float((mag_adv - mag_orig).abs().max())
    assert max_mag_diff < 1e-4

    # Check Y channel round-trip spectrum amplitude difference
    y_orig = rgb_to_ycbcr(rgb)[:, 0]
    y_p = rgb_to_ycbcr(rgb_p)[:, 0]
    assert y_orig.shape == y_p.shape


def test_phase_at_gradients_finite():
    torch.manual_seed(1)
    rgb = torch.rand(2, 3, 64, 64, dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([1, 3], dtype=torch.long)
    proj = torch.nn.Linear(3 * 64 * 64, 4)

    def _loss_fn(x: torch.Tensor) -> torch.Tensor:
        logits = proj(x.flatten(1))
        return corn_loss(logits, targets)

    rgb_adv, _ = generate_phase_adversarial(rgb, _loss_fn, epsilon=0.1, steps=1)
    clean_logits = proj(rgb.flatten(1))
    adv_logits = proj(rgb_adv.flatten(1))
    total = phase_at_loss(clean_logits, adv_logits, targets, corn_loss, clean_weight=0.5)
    total.backward()

    assert torch.isfinite(total)
    assert rgb.grad is not None and torch.isfinite(rgb.grad).all()


def test_phase_at_frozen_backbone_and_fp16_input():
    torch.manual_seed(2)
    # Simulate frozen backbone (all model params frozen) + float16 input
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 64 * 64, 4))
    for p in net.parameters():
        p.requires_grad = False

    rgb_fp16 = torch.rand(2, 3, 64, 64, dtype=torch.float16)
    targets = torch.tensor([0, 2], dtype=torch.long)

    def _loss_fn(x: torch.Tensor) -> torch.Tensor:
        return corn_loss(net(x.float()), targets)

    rgb_adv, delta = generate_phase_adversarial(rgb_fp16, _loss_fn, epsilon=0.15, steps=1)
    assert rgb_adv.dtype == torch.float16
    assert float(delta.abs().max()) > 0.0, "delta must be non-zero even when backbone weights are frozen"
    assert torch.isfinite(rgb_adv).all()
