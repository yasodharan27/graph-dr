"""Mondrian subgroup LTT calibration stratified by IQA tier x dataset/camera family."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binom

from graph_dr.certification.ltt_gate import apply_gate, select_threshold, threshold_grid


def make_subgroup_keys(quality_tiers: np.ndarray, datasets: np.ndarray) -> np.ndarray:
    """Combine `quality_tier` (Good/Usable) and `dataset` into Mondrian cell labels."""
    return np.array([f"{q}|{d}" for q, d in zip(quality_tiers, datasets)])


def calibrate_mondrian_gate(
    cal_scores: np.ndarray,
    cal_err: np.ndarray,
    cal_subgroups: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray | None = None,
    min_cal_per_group: int = 20,
) -> dict[str, float | None]:
    """Calibrate one LTT threshold per subgroup cell (Mondrian)."""
    if grid is None:
        grid = threshold_grid()
    thresholds: dict[str, float | None] = {}
    for g in np.unique(cal_subgroups):
        mask = cal_subgroups == g
        if int(mask.sum()) < min_cal_per_group:
            thresholds[str(g)] = None
            continue
        thresholds[str(g)] = select_threshold(cal_scores[mask], cal_err[mask], alpha, delta, grid)
    return thresholds


def evaluate_marginal_vs_mondrian(
    cal_scores: np.ndarray,
    cal_err: np.ndarray,
    cal_subgroups: np.ndarray,
    test_scores: np.ndarray,
    test_err: np.ndarray,
    test_subgroups: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray | None = None,
    min_cal_per_group: int = 20,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compare a single marginal LTT threshold against Mondrian per-subgroup thresholds."""
    if grid is None:
        grid = threshold_grid()

    t_marginal = select_threshold(cal_scores, cal_err, alpha, delta, grid)
    t_mondrian = calibrate_mondrian_gate(
        cal_scores, cal_err, cal_subgroups, alpha, delta, grid, min_cal_per_group=min_cal_per_group
    )

    rows = []
    marginal_unsafe_cells = 0
    mondrian_unsafe_cells = 0

    for g in sorted(np.unique(test_subgroups)):
        mask = test_subgroups == g
        for mode, t in (("marginal", t_marginal), ("mondrian", t_mondrian.get(str(g)))):
            res = apply_gate(test_scores[mask], test_err[mask], t)
            n_ans = int(res["n_answered"])
            risk = float(res["risk"]) if n_ans > 0 else float("nan")
            exceeds = bool(n_ans > 0 and risk > alpha)
            sig_unsafe = False
            if exceeds:
                k = int(round(risk * n_ans))
                sig_unsafe = bool(binom.sf(k - 1, n_ans, alpha) < 0.05)
            if sig_unsafe:
                if mode == "marginal":
                    marginal_unsafe_cells += 1
                else:
                    mondrian_unsafe_cells += 1
            rows.append({
                "subgroup": str(g),
                "mode": mode,
                "alpha": alpha,
                "delta": delta,
                "n_test": int(mask.sum()),
                "threshold": res["threshold"],
                "coverage": res["coverage"],
                "risk": risk,
                "n_answered": n_ans,
                "exceeds_alpha": exceeds,
                "significantly_unsafe": sig_unsafe,
            })

    summary = {
        "marginal_unsafe_cells": marginal_unsafe_cells,
        "mondrian_unsafe_cells": mondrian_unsafe_cells,
    }
    return pd.DataFrame(rows), summary
