"""Evaluation metrics for DR grading and selective screening."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score


def compute_dr_metrics(probs: np.ndarray, y_true: np.ndarray, pred_grades: np.ndarray | None = None) -> dict[str, float]:
    """Compute QWK, macro-F1, referable (>=2) AUROC/AUPRC, severe (>=3) AUROC, and >1-grade error."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if pred_grades is None:
        pred_grades = np.argmax(probs, axis=1)
    else:
        pred_grades = np.asarray(pred_grades, dtype=np.int64)

    qwk_raw = cohen_kappa_score(y_true, pred_grades, weights="quadratic", labels=[0, 1, 2, 3, 4])
    qwk = 0.0 if np.isnan(qwk_raw) else float(qwk_raw)
    macro_f1 = float(f1_score(y_true, pred_grades, average="macro", zero_division=0))
    severe_err = float((np.abs(pred_grades - y_true) > 1).mean())

    y_ref = (y_true >= 2).astype(int)
    p_ref = probs[:, 2:].sum(axis=1)
    ref_err = float(((p_ref >= 0.5).astype(int) != y_ref).mean())
    ref_auroc = float(roc_auc_score(y_ref, p_ref)) if y_ref.min() != y_ref.max() else float("nan")
    ref_auprc = float(average_precision_score(y_ref, p_ref)) if y_ref.min() != y_ref.max() else float("nan")

    y_sev = (y_true >= 3).astype(int)
    p_sev = probs[:, 3:].sum(axis=1)
    sev_auroc = float(roc_auc_score(y_sev, p_sev)) if y_sev.min() != y_sev.max() else float("nan")

    return {
        "qwk": qwk,
        "macro_f1": macro_f1,
        "referable_auroc": ref_auroc,
        "referable_auprc": ref_auprc,
        "referable_error": ref_err,
        "severe_auroc": sev_auroc,
        "severe_ordinal_error": severe_err,
    }
