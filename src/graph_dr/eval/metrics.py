"""Evaluation metrics for DR grading and selective screening."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error over top-class predicted probabilities."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if len(y_true) == 0:
        return float("nan")
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_dr_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    pred_grades: np.ndarray | None = None,
    logits: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute QWK, MAE, ECE, macro-F1, per-cut AUROCs (>=1..>=4), referable/severe AUROC, and 5x5 confusion."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if pred_grades is None:
        pred_grades = np.argmax(probs, axis=1)
    else:
        pred_grades = np.asarray(pred_grades, dtype=np.int64)

    qwk_raw = cohen_kappa_score(y_true, pred_grades, weights="quadratic", labels=[0, 1, 2, 3, 4])
    qwk = 0.0 if np.isnan(qwk_raw) else float(qwk_raw)
    mae = float(np.abs(pred_grades - y_true).mean()) if len(y_true) > 0 else float("nan")
    ece = compute_ece(probs, y_true)
    macro_f1 = float(f1_score(y_true, pred_grades, average="macro", zero_division=0))
    severe_err = float((np.abs(pred_grades - y_true) > 1).mean()) if len(y_true) > 0 else float("nan")

    if logits is not None:
        lg = np.asarray(logits, dtype=np.float64)
        cond_p = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
        cum_p = np.cumprod(cond_p, axis=1)
    else:
        cum_p = np.column_stack([probs[:, k:].sum(axis=1) for k in range(1, 5)])

    cut_aurocs: list[float] = []
    for k in range(4):
        yk = (y_true >= k + 1).astype(int)
        pk = cum_p[:, k]
        auc_k = float(roc_auc_score(yk, pk)) if len(yk) > 0 and yk.min() != yk.max() else float("nan")
        cut_aurocs.append(auc_k)
    valid_cuts = [a for a in cut_aurocs if not np.isnan(a)]
    mean_auroc = float(np.mean(valid_cuts)) if valid_cuts else float("nan")

    y_ref = (y_true >= 2).astype(int)
    p_ref = probs[:, 2:].sum(axis=1)
    ref_err = float(((p_ref >= 0.5).astype(int) != y_ref).mean()) if len(y_true) > 0 else float("nan")
    ref_auroc = float(roc_auc_score(y_ref, p_ref)) if len(y_ref) > 0 and y_ref.min() != y_ref.max() else float("nan")
    ref_auprc = float(average_precision_score(y_ref, p_ref)) if len(y_ref) > 0 and y_ref.min() != y_ref.max() else float("nan")

    y_sev = (y_true >= 3).astype(int)
    p_sev = probs[:, 3:].sum(axis=1)
    sev_auroc = float(roc_auc_score(y_sev, p_sev)) if len(y_sev) > 0 and y_sev.min() != y_sev.max() else float("nan")

    cm = confusion_matrix(y_true, pred_grades, labels=[0, 1, 2, 3, 4])

    return {
        "qwk": qwk,
        "mae": mae,
        "ece": ece,
        "macro_f1": macro_f1,
        "mean_auroc": mean_auroc,
        "cut_aurocs": cut_aurocs,
        "referable_auroc": ref_auroc,
        "referable_auprc": ref_auprc,
        "referable_error": ref_err,
        "severe_auroc": sev_auroc,
        "severe_ordinal_error": severe_err,
        "pred_counts": np.bincount(pred_grades, minlength=5).tolist(),
        "true_counts": np.bincount(y_true, minlength=5).tolist(),
        "confusion_matrix": cm.tolist(),
    }
