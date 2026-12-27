"""Ordinal Conformal Prediction (OCP) producing contiguous grade intervals [l(x), u(x)].

Given 5-class CORN probabilities p(x) in Delta^4:
  - Builds a nested sequence of contiguous intervals around argmax(p(x)) by greedily
    expanding left or right to the higher-probability neighbor.
  - The nonconformity score s(x, y) is the cumulative probability mass of the smallest
    contiguous interval in this sequence that contains y (so s(x, y) in [0, 1]).
  - Finite-sample split conformal quantile q_hat guarantees P(y in [l(x), u(x)]) >= 1 - alpha
    both marginally and per-subgroup (Mondrian OCP).
"""

from __future__ import annotations

import numpy as np


def _greedy_contiguous_sequence(probs_row: np.ndarray) -> list[tuple[int, int, float]]:
    """Return nested contiguous intervals `(l, u, cum_mass)` from smallest to `[0, K-1]`."""
    k = len(probs_row)
    center = int(np.argmax(probs_row))
    l, u = center, center
    cum = float(probs_row[center])
    seq = [(l, u, cum)]
    while l > 0 or u < k - 1:
        p_left = float(probs_row[l - 1]) if l > 0 else -1.0
        p_right = float(probs_row[u + 1]) if u < k - 1 else -1.0
        if p_left >= p_right:
            l -= 1
            cum += p_left
        else:
            u += 1
            cum += p_right
        seq.append((l, u, min(1.0, cum)))
    return seq


def ocp_nonconformity_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute nested contiguous cumulative-mass nonconformity scores for `(probs, y)`."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    scores = np.ones(len(y), dtype=np.float64)
    for i, (p_row, yi) in enumerate(zip(probs, y)):
        for l, u, cum in _greedy_contiguous_sequence(p_row):
            if l <= yi <= u:
                scores[i] = cum
                break
    return scores


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile at level 1 - alpha."""
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def predict_contiguous_sets(probs: np.ndarray, q_hat: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(lower: (N,), upper: (N,))` contiguous grade intervals `[l(x), u(x)]`."""
    probs = np.asarray(probs, dtype=np.float64)
    n = probs.shape[0]
    lower = np.zeros(n, dtype=np.int64)
    upper = np.zeros(n, dtype=np.int64)
    for i, p_row in enumerate(probs):
        seq = _greedy_contiguous_sequence(p_row)
        chosen_l, chosen_u = seq[-1][0], seq[-1][1]
        for l, u, cum in seq:
            chosen_l, chosen_u = l, u
            if cum >= q_hat - 1e-12:
                break
        lower[i] = chosen_l
        upper[i] = chosen_u
    return lower, upper


def evaluate_ocp(
    probs_test: np.ndarray,
    y_test: np.ndarray,
    q_hat: float,
) -> dict[str, float]:
    """Compute empirical coverage, average set size, and certified referral triage rates."""
    lower, upper = predict_contiguous_sets(probs_test, q_hat)
    y_test = np.asarray(y_test, dtype=np.int64)
    covered = (y_test >= lower) & (y_test <= upper)
    sizes = upper - lower + 1

    # Certified triage rules:
    # - safe_no_refer: entire interval <= 1 (non-referable)
    # - refer_urgent: entire interval >= 2 (referable DR)
    # - uncertain_review: interval straddles the referable boundary (l <= 1 and u >= 2)
    safe_no_refer = upper <= 1
    refer_urgent = lower >= 2
    uncertain_review = (lower <= 1) & (upper >= 2)

    return {
        "q_hat": float(q_hat),
        "coverage": float(covered.mean()),
        "avg_set_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "safe_no_refer_rate": float(safe_no_refer.mean()),
        "refer_urgent_rate": float(refer_urgent.mean()),
        "uncertain_review_rate": float(uncertain_review.mean()),
    }


def mondrian_ocp(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    groups_test: np.ndarray,
    alpha: float,
) -> dict[str, dict[str, float]]:
    """Calibrate and evaluate Mondrian OCP per subgroup."""
    scores_cal = ocp_nonconformity_scores(probs_cal, y_cal)
    out: dict[str, dict[str, float]] = {}
    for g in sorted(np.unique(groups_test)):
        m_cal = groups_cal == g
        m_test = groups_test == g
        q_g = conformal_quantile(scores_cal[m_cal], alpha) if m_cal.any() else 1.0
        out[str(g)] = evaluate_ocp(probs_test[m_test], y_test[m_test], q_g)
    return out


def rps_scores_all_classes(probs: np.ndarray) -> np.ndarray:
    """Compute Ranked Probability Score matrix `(N, K)` for every candidate grade."""
    p = np.asarray(probs, dtype=np.float64)
    k_num = p.shape[1]
    cdf = np.cumsum(p[:, :-1], axis=1)
    scores = np.zeros((p.shape[0], k_num), dtype=np.float64)
    cuts = np.arange(k_num - 1)[None, :]
    for c in range(k_num):
        ind = (c <= cuts).astype(np.float64)
        scores[:, c] = np.mean((cdf - ind) ** 2, axis=1)
    return scores


def predict_rps_sets(probs: np.ndarray, q_hat: float) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous RPS conformal sets `{y : RPS(p, y) <= q_hat}`."""
    mat = rps_scores_all_classes(probs)
    n = mat.shape[0]
    lower = np.zeros(n, dtype=np.int64)
    upper = np.zeros(n, dtype=np.int64)
    for i in range(n):
        idx = np.where(mat[i] <= q_hat + 1e-12)[0]
        if idx.size == 0:
            c = int(np.argmin(mat[i]))
            lower[i], upper[i] = c, c
        else:
            lower[i], upper[i] = int(idx.min()), int(idx.max())
    return lower, upper


def baseline_scores_all_classes(probs: np.ndarray) -> np.ndarray:
    """Baseline `ocp_nonconformity_scores(p, c)` across every candidate grade `c in 0..K-1`."""
    p = np.asarray(probs, dtype=np.float64)
    out = np.zeros_like(p)
    for c in range(p.shape[1]):
        out[:, c] = ocp_nonconformity_scores(p, np.full(p.shape[0], c, dtype=np.int64))
    return out


def predict_label_conditional_sets(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    alpha: float,
    score_fn=baseline_scores_all_classes,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Label-Conditional (class-wise Mondrian) OCP producing contiguous hulls invariant to label shift."""
    p_cal = np.asarray(probs_cal, dtype=np.float64)
    y_cal_arr = np.asarray(y_cal, dtype=np.int64)
    sc_cal_mat = score_fn(p_cal)
    sc_cal = sc_cal_mat[np.arange(len(y_cal_arr)), y_cal_arr]
    q_by_c = np.array([
        conformal_quantile(sc_cal[y_cal_arr == c], alpha) if (y_cal_arr == c).any() else 1.0
        for c in range(p_cal.shape[1])
    ])
    sc_test_mat = score_fn(probs_test)
    n = sc_test_mat.shape[0]
    lower = np.zeros(n, dtype=np.int64)
    upper = np.zeros(n, dtype=np.int64)
    for i in range(n):
        idx = np.where(sc_test_mat[i] <= q_by_c + 1e-12)[0]
        if idx.size == 0:
            c = int(np.argmin(sc_test_mat[i]))
            lower[i], upper[i] = c, c
        else:
            lower[i], upper[i] = int(idx.min()), int(idx.max())
    return lower, upper, float(np.mean(q_by_c))


def evaluate_label_conditional_ocp(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.10,
    variant: str = "label_cond_baseline",
) -> dict[str, float]:
    """Evaluate `label_cond_baseline` or `label_cond_rps` (label-shift-invariant contiguous OCP)."""
    if variant == "label_cond_baseline":
        score_fn = baseline_scores_all_classes
    elif variant == "label_cond_rps":
        score_fn = rps_scores_all_classes
    else:
        raise ValueError(f"Unknown label-conditional OCP variant={variant!r}")

    lower, upper, q_mean = predict_label_conditional_sets(
        probs_cal, y_cal, probs_test, alpha=alpha, score_fn=score_fn
    )
    y_arr = np.asarray(y_test, dtype=np.int64)
    covered = (y_arr >= lower) & (y_arr <= upper)
    sizes = upper - lower + 1
    class_covs = [
        float(((y_arr[y_arr == c] >= lower[y_arr == c]) & (y_arr[y_arr == c] <= upper[y_arr == c])).mean())
        for c in range(np.asarray(probs_cal).shape[1])
        if (y_arr == c).any()
    ]
    return {
        "q_hat": float(q_mean),
        "coverage": float(covered.mean()),
        "avg_set_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "safe_no_refer_rate": float((upper <= 1).mean()),
        "refer_urgent_rate": float((lower >= 2).mean()),
        "uncertain_review_rate": float(((lower <= 1) & (upper >= 2)).mean()),
        "worst_class_coverage": float(min(class_covs)) if class_covs else float("nan"),
    }
