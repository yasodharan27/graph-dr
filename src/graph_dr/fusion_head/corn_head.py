"""CORN ordinal classification head and inverse-sqrt class-weighted loss.

Ported from DiabeticRetinopathy (`corn.py` and `weighted_corn.py`) to PyTorch.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_GRADES = 5
NUM_THRESHOLDS = NUM_GRADES - 1  # 4 conditional thresholds

# Pre-registered APTOS2019 training inverse-sqrt class weights (normalized sum p_c * w_c = 1)
PREREGISTERED_CLASS_WEIGHTS = (0.6929, 1.5304, 0.9315, 2.1217, 1.7139)


class CORNHead(nn.Module):
    """Linear CORN head outputting K-1 = 4 ordered conditional logits."""

    def __init__(self, in_dim: int = 256, num_thresholds: int = NUM_THRESHOLDS):
        super().__init__()
        self.num_thresholds = num_thresholds
        self.fc = nn.Linear(in_dim, num_thresholds)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def corn_loss(
    logits: torch.Tensor,
    grades: torch.Tensor,
    class_weights: Sequence[float] | torch.Tensor | None = PREREGISTERED_CLASS_WEIGHTS,
    num_thresholds: int = NUM_THRESHOLDS,
) -> torch.Tensor:
    """Weighted CORN loss: class-weighted numerator over unweighted included-pair count."""
    logits_f = logits.float()
    grades_l = grades.long()
    device = logits_f.device

    thresholds = torch.arange(num_thresholds, device=device, dtype=torch.long).unsqueeze(0)  # (1, K-1)
    grades_col = grades_l.unsqueeze(1)  # (B, 1)

    mask = (grades_col >= thresholds).float()
    target = (grades_col > thresholds).float()
    per_elem_loss = F.binary_cross_entropy_with_logits(logits_f, target, reduction="none")
    masked_loss = per_elem_loss * mask

    if class_weights is not None:
        w_tensor = torch.as_tensor(class_weights, device=device, dtype=torch.float32)
        idx = grades_l.clamp(0, w_tensor.numel() - 1)
        sample_w = w_tensor[idx].unsqueeze(1)
        numerator = (masked_loss * sample_w).sum()
    else:
        numerator = masked_loss.sum()

    denominator = mask.sum().clamp(min=1.0)
    return numerator / denominator


def decode_corn_logits(logits: torch.Tensor | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode `(B, K-1)` CORN logits into `(probs: (B, K), pred_grades: (B,))`."""
    if isinstance(logits, torch.Tensor):
        logits_np = logits.detach().float().cpu().numpy()
    else:
        logits_np = np.asarray(logits, dtype=np.float64)

    cond_probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -40.0, 40.0)))
    cum_probs = np.cumprod(cond_probs, axis=1)  # P(y > k) for k = 0..K-2

    b, k_minus_1 = cum_probs.shape
    num_classes = k_minus_1 + 1
    probs = np.zeros((b, num_classes), dtype=np.float64)
    probs[:, 0] = 1.0 - cum_probs[:, 0]
    for k in range(1, k_minus_1):
        probs[:, k] = cum_probs[:, k - 1] - cum_probs[:, k]
    probs[:, -1] = cum_probs[:, -1]
    probs = np.clip(probs, 0.0, 1.0)
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.where(row_sums > 0, probs / row_sums, 1.0 / num_classes)

    pred_grades = (cum_probs > 0.5).sum(axis=1).astype(np.int64)
    return probs, pred_grades
