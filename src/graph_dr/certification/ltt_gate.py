"""Learn-then-Test (LTT) selective risk gate ported from MedGate `conformal.py`.

Controls selective risk (e.g., referable-DR error or >1-grade severe ordinal error)
at level `alpha` with confidence `1 - delta` using exact one-sided binomial testing
(or image/patient-clustered CLT testing) and fixed-sequence threshold selection.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom, norm


class ScoreScaler:
    """Maps raw uncertainty scores to [0, 1] using the empirical CDF of a reference set."""

    def __init__(self, ref_scores: np.ndarray):
        self.ref = np.sort(np.asarray(ref_scores, dtype=float))
        if self.ref.size == 0:
            raise ValueError("ScoreScaler requires a non-empty reference array.")

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ref, np.asarray(scores, dtype=float), side="right") / float(len(self.ref))


def threshold_grid(start: float = 0.05, step: float = 0.005) -> np.ndarray:
    """Fixed candidate threshold grid from strict (few answered) to lenient (many answered)."""
    return np.round(np.arange(start, 1.0 + 1e-9, step), 6)


def exact_binomial_pvalue(answered: np.ndarray, err: np.ndarray, alpha: float) -> float:
    """Exact one-sided binomial p-value P(Bin(n, alpha) <= k) for H0: risk > alpha."""
    n = int(answered.sum())
    if n == 0:
        return 1.0
    k = int(err[answered].sum())
    return float(binom.cdf(k, n, alpha))


def cluster_clt_pvalue(
    answered: np.ndarray,
    err: np.ndarray,
    alpha: float,
    group_idx: np.ndarray,
    n_groups: int,
) -> float:
    """One-sided CLT p-value over independent clusters (e.g. patients with 2 eyes)."""
    a = answered.astype(float)
    z = (
        np.bincount(group_idx, weights=err * a, minlength=n_groups)
        - alpha * np.bincount(group_idx, weights=a, minlength=n_groups)
    )
    mean = float(z.mean())
    sd = float(z.std(ddof=1)) if n_groups > 1 else 0.0
    if sd == 0.0:
        return 0.0 if mean < 0.0 else 1.0
    return float(norm.cdf(mean / (sd / np.sqrt(n_groups))))


def select_threshold(
    cal_scores: np.ndarray,
    cal_err: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> float | None:
    """Fixed-sequence LTT: return the most lenient threshold passing at level `delta`, or None."""
    if grid is None:
        grid = threshold_grid()
    s = np.asarray(cal_scores, dtype=float)
    e = np.asarray(cal_err, dtype=float)

    if groups is not None:
        _, group_idx = np.unique(np.asarray(groups), return_inverse=True)
        n_groups = int(group_idx.max()) + 1
    else:
        group_idx, n_groups = None, 0

    chosen: float | None = None
    for t in grid:
        answered = s <= t
        if not answered.any():
            continue
        if group_idx is None:
            p_val = exact_binomial_pvalue(answered, e, alpha)
        else:
            p_val = cluster_clt_pvalue(answered, e, alpha, group_idx, n_groups)
        if p_val > delta:
            break
        chosen = float(t)
    return chosen


def select_weighted_ltt_threshold(
    cal_scores: np.ndarray,
    cal_err: np.ndarray,
    cal_weights: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray | None = None,
) -> tuple[float | None, float]:
    """Importance-weighted fixed-sequence LTT using Kish effective sample size `n_eff`.

    Returns `(threshold, n_eff_at_chosen)`.
    """
    if grid is None:
        grid = threshold_grid()
    s = np.asarray(cal_scores, dtype=np.float64)
    e = np.asarray(cal_err, dtype=np.float64)
    w = np.asarray(cal_weights, dtype=np.float64)

    chosen: float | None = None
    chosen_neff = 0.0
    for t in grid:
        a = s <= t
        if not a.any():
            continue
        wa = w[a]
        sum_w = float(wa.sum())
        sum_w2 = float((wa ** 2).sum())
        if sum_w <= 0.0 or sum_w2 <= 0.0:
            continue
        neff_exact = (sum_w ** 2) / sum_w2
        n_eff = max(1, int(round(neff_exact)))
        r_w = float((wa * e[a]).sum() / sum_w)
        k_eff = min(n_eff, int(round(r_w * n_eff)))
        p_val = float(binom.cdf(k_eff, n_eff, alpha))
        if p_val > delta:
            break
        chosen = float(t)
        chosen_neff = float(neff_exact)
    return chosen, chosen_neff


def calibrate_mapls_weighted_ltt(
    cal_scores: np.ndarray,
    cal_err: np.ndarray,
    cal_grades: np.ndarray,
    w_hat: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray | None = None,
    w_clip: tuple[float, float] = (0.05, 25.0),
) -> tuple[float | None, np.ndarray, float]:
    """Compute clipped MAPLS importance weights on `cal_grades` and run weighted LTT."""
    y_c = np.asarray(cal_grades, dtype=np.int64)
    w_cal = np.clip(np.asarray(w_hat, dtype=np.float64)[y_c], float(w_clip[0]), float(w_clip[1]))
    t_w, _ = select_weighted_ltt_threshold(cal_scores, cal_err, w_cal, alpha, delta, grid=grid)
    n_eff_total = float((w_cal.sum() ** 2) / np.clip((w_cal ** 2).sum(), 1e-12, None))
    return t_w, w_cal, n_eff_total


def apply_gate(scores: np.ndarray, err: np.ndarray, threshold: float | None) -> dict[str, float | int | None]:
    """Evaluate coverage and selective risk at a calibrated threshold."""
    s = np.asarray(scores, dtype=float)
    e = np.asarray(err, dtype=float)
    if threshold is None:
        return {"threshold": None, "coverage": 0.0, "risk": float("nan"), "n_answered": 0}
    answered = s <= threshold
    n = int(answered.sum())
    return {
        "threshold": float(threshold),
        "coverage": float(answered.mean()),
        "risk": float(e[answered].mean()) if n > 0 else float("nan"),
        "n_answered": n,
    }


def validity_check(
    scores: np.ndarray,
    err: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    n_resplits: int = 200,
    cal_frac: float = 0.5,
    seed: int = 42,
) -> dict[str, float | int]:
    """200-resplit validity check verifying empirical violation rate <= delta."""
    if grid is None:
        grid = threshold_grid()
    s = np.asarray(scores, dtype=float)
    e = np.asarray(err, dtype=int)
    if groups is None:
        groups_arr = np.arange(len(s))
    else:
        groups_arr = np.asarray(groups)

    uniq = np.unique(groups_arr)
    rng = np.random.default_rng(seed)

    risks, covs = [], []
    violations, significant = 0, 0
    for _ in range(n_resplits):
        cal_g = set(rng.choice(uniq, size=max(1, int(len(uniq) * cal_frac)), replace=False))
        is_cal = np.array([g in cal_g for g in groups_arr])
        t = select_threshold(
            s[is_cal],
            e[is_cal],
            alpha,
            delta,
            grid,
            groups=groups_arr[is_cal] if groups is not None else None,
        )
        res = apply_gate(s[~is_cal], e[~is_cal], t)
        if res["n_answered"] == 0:
            continue
        risks.append(res["risk"])
        covs.append(res["coverage"])
        if res["risk"] > alpha:
            violations += 1
        k = int(round(float(res["risk"]) * int(res["n_answered"])))
        if binom.sf(k - 1, int(res["n_answered"]), alpha) < 0.05:
            significant += 1

    n_ok = len(risks)
    return {
        "alpha": alpha,
        "delta": delta,
        "resplits": n_resplits,
        "mean_test_risk": float(np.mean(risks)) if n_ok else float("nan"),
        "mean_coverage": float(np.sum(covs)) / n_resplits,
        "violation_rate": violations / n_resplits,
        "significant_violation_rate": significant / n_resplits,
        "answered_fraction": n_ok / n_resplits,
    }
