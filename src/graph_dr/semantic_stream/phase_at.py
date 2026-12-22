"""PhaseAT: Phase-Space Adversarial Training (MICCAI 2026 / arXiv:2610.01807).

Algorithm:
  1. Convert RGB [0, 1] -> YCbCr; compute 2D FFT of luminance channel x_Y:
     X = FFT2(x_Y) = |X| * exp(j * angle(X)).
  2. Perturb ONLY phase with bounded delta in [-epsilon, epsilon]^{H x W} while holding
     amplitude |X| strictly fixed: X' = |X| * exp(j * (angle(X) + delta)), IFFT2 to x'_Y,
     recombine with (x_Cb, x_Cr), convert back to RGB.
  3. Compute phase-direction proxy gradient via Wirtinger calculus:
     G_delta = -2 * Im(G_X * X)
     where G_X is the gradient w.r.t. the complex spectrum X (equivalently dL/ddelta).
  4. Apply min-max phase-saliency mask W_delta = minmax(|G_delta|), run K-step projected
     ascent (default K=1 or 2 for T4 speed), and optimize convex CORN loss:
     lambda * L_CORN(x, y) + (1 - lambda) * L_CORN(x', y).
"""

from __future__ import annotations

from typing import Callable

import torch


def rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    """Convert `(B, 3, H, W)` RGB in `[0, 1]` to YCbCr (BT.601 full-range)."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    """Convert `(B, 3, H, W)` YCbCr back to RGB clamped to `[0, 1]`."""
    y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2] - 0.5, ycbcr[:, 2:3] - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def perturb_luminance_phase(rgb: torch.Tensor, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perturb only the FFT phase of the Y channel by `delta` while preserving amplitude |X|.

    Returns `(rgb_adv, mag_orig, spectrum_adv)`.
    """
    ycbcr = rgb_to_ycbcr(rgb)
    y_ch = ycbcr[:, 0]  # (B, H, W)
    cb_cr = ycbcr[:, 1:]

    spectrum = torch.fft.fft2(y_ch.float())
    mag = torch.abs(spectrum)
    phase = torch.angle(spectrum)

    phase_adv = phase + delta.float()
    spectrum_adv = torch.polar(mag, phase_adv)
    y_adv = torch.fft.ifft2(spectrum_adv).real.to(rgb.dtype).unsqueeze(1)

    ycbcr_adv = torch.cat([y_adv, cb_cr], dim=1)
    rgb_adv = ycbcr_to_rgb(ycbcr_adv)
    return rgb_adv, mag, spectrum_adv


def minmax_saliency_mask(g_delta: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample min-max normalization of |G_delta| into [0, 1]."""
    abs_g = g_delta.abs()
    b = abs_g.size(0)
    flat = abs_g.view(b, -1)
    lo = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1)
    hi = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1)
    return (abs_g - lo) / (hi - lo + eps)


def generate_phase_adversarial(
    rgb: torch.Tensor,
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    epsilon: float = 0.15,
    steps: int = 1,
    step_size: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run K-step projected ascent in luminance phase space using Wirtinger saliency weighting.

    Returns `(rgb_adv_detached, delta_detached)`.
    """
    if step_size is None:
        step_size = epsilon / max(1, steps)

    b, _, h, w = rgb.shape
    delta = torch.zeros((b, h, w), device=rgb.device, dtype=torch.float32)

    for _ in range(steps):
        ycbcr = rgb_to_ycbcr(rgb.detach())
        y_ch = ycbcr[:, 0]
        cb_cr = ycbcr[:, 1:]

        with torch.enable_grad():
            spectrum_base = torch.fft.fft2(y_ch.float())
            mag = torch.abs(spectrum_base)
            phase = torch.angle(spectrum_base)
            # Treat complex spectrum X' as leaf to compute Wirtinger gradient G_X
            spectrum_leaf = torch.polar(mag, phase + delta).detach().requires_grad_(True)
            y_adv = torch.fft.ifft2(spectrum_leaf).real.to(rgb.dtype).unsqueeze(1)
            rgb_adv = ycbcr_to_rgb(torch.cat([y_adv, cb_cr], dim=1))
            loss = loss_fn(rgb_adv)
            (g_x,) = torch.autograd.grad(loss, spectrum_leaf, only_inputs=True)

            # Wirtinger calculus phase-direction proxy gradient: G_delta = -2 * Im(G_X * X)
            g_delta = -2.0 * torch.imag(g_x * spectrum_leaf)

        w_delta = minmax_saliency_mask(g_delta.detach())
        step = step_size * w_delta * torch.sign(g_delta.detach())
        delta = torch.clamp(delta + step, -epsilon, epsilon).detach()

    rgb_final, _, _ = perturb_luminance_phase(rgb.detach(), delta)
    return rgb_final.detach(), delta


def phase_at_loss(
    clean_logits: torch.Tensor,
    adv_logits: torch.Tensor,
    targets: torch.Tensor,
    corn_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    clean_weight: float = 0.5,
) -> torch.Tensor:
    """Convex combination: lambda * L_CORN(x, y) + (1 - lambda) * L_CORN(x', y)."""
    l_clean = corn_loss_fn(clean_logits, targets)
    l_adv = corn_loss_fn(adv_logits, targets)
    return clean_weight * l_clean + (1.0 - clean_weight) * l_adv
