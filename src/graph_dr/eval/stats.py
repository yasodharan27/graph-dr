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


def paired_cluster_metric_bootstrap(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    preds_a: np.ndarray,
    probs_b: np.ndarray,
    preds_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, float]:
    """Patient/image-clustered paired bootstrap comparing `(A - B)` on dataset-level metrics (QWK, AUROC, ECE)."""
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(probs_a, dtype=np.float64)
    pda = np.asarray(preds_a, dtype=np.int64)
    pb = np.asarray(probs_b, dtype=np.float64)
    pdb = np.asarray(preds_b, dtype=np.int64)
    if len(yt) == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    if groups is None:
        groups_arr = np.arange(len(yt))
    else:
        groups_arr = np.asarray(groups)

    uniq, inv = np.unique(groups_arr, return_inverse=True)
    n_g = len(uniq)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    split_pts = np.flatnonzero(np.diff(sorted_inv)) + 1
    group_indices = np.split(order, split_pts)

    point_a = float(metric_fn(yt, pa, pda))
    point_b = float(metric_fn(yt, pb, pdb))
    point_diff = point_a - point_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([group_indices[g] for g in pick])
        diffs[i] = float(metric_fn(yt[idx], pa[idx], pda[idx])) - float(metric_fn(yt[idx], pb[idx], pdb[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_val = float(2.0 * min((diffs <= 0.0).mean(), (diffs >= 0.0).mean()))
    return {
        "metric_a": point_a,
        "metric_b": point_b,
        "diff": point_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": min(1.0, p_val),
    }
