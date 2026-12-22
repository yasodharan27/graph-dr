"""2,000-draw image/patient-level paired bootstrap statistics ported from MedGate."""

from __future__ import annotations

from typing import Callable

import numpy as np


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    groups: np.ndarray | None = None,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """2,000-draw paired bootstrap for `(A - B)` with 95% CI and two-sided p-value."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    if groups is None:
        groups = np.arange(len(a))
    else:
        groups = np.asarray(groups)

    uniq, inv = np.unique(groups, return_inverse=True)
    n_g = len(uniq)
    group_indices = [np.flatnonzero(inv == i) for i in range(n_g)]

    point_diff = float(stat_fn(a) - stat_fn(b))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([group_indices[g] for g in pick])
        diffs[i] = stat_fn(a[idx]) - stat_fn(b[idx])

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_val = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "diff": point_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": min(1.0, p_val),
    }
