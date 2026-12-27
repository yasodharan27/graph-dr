"""100% local CPU experiment: Unsupervised MLLS Label-Shift Adaptation, 5 OCP variants, and Shift-Weighted LTT.

Strictly zero target labels used during adaptation or calibration:
  - Source / Calibration: `val` split (`aptos2019` + `eyepacs`, n=4,242)
  - Targets: `ddr_primary` (n=3,540), `ddr_broader` (n=3,725), `idrid_primary_n100` (n=100), `idrid_all_n103` (n=103)
  - Strictly NEVER accesses Messidor-2 or modifies training code / checkpoints / eval_runner.py.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graph_dr.certification.label_shift import apply_importance_weights, mapls_label_shift
from graph_dr.certification.ltt_gate import (
    ScoreScaler,
    apply_gate,
    select_threshold,
    select_weighted_ltt_threshold as _cert_select_weighted_ltt_threshold,
    threshold_grid,
)
from graph_dr.certification.ordinal_cp import (
    baseline_scores_all_classes,
    conformal_quantile,
    evaluate_ocp,
    ocp_nonconformity_scores,
    predict_contiguous_sets,
    predict_label_conditional_sets,
    predict_rps_sets,
    rps_scores_all_classes,
)
from graph_dr.ensemble_eval import (
    IDRID_EXCLUSIONS,
    JCROP_BENCHMARKS,
    apply_ey_thresholds,
    decode_probs_raw05,
    expected_grade,
    fast_qwk,
    fit_ey_thresholds_qwk,
    fit_temperature_on_logits,
    probs_to_cum_probs,
)
from graph_dr.eval.metrics import compute_dr_metrics
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.ops.manifests import assert_no_quarantined


ENSEMBLE_NAMES = (
    "C1_ens3_eval",
    "C3_ens3_eval",
    "C1_C3_ens6_50_50_eval",
    "C1_ens3_tta4",
    "C3_ens3_tta4",
    "C1_C3_ens6_50_50_tta4",
)


def _softmax(x: np.ndarray) -> np.ndarray:
    x_s = x - x.max(axis=1, keepdims=True)
    e = np.exp(np.clip(x_s, -40.0, 40.0))
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)


def fit_bcts_on_probs(probs_val: np.ndarray, y_val: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit Alexandari et al. (ICML 2020) Bias-Corrected Temperature Scaling on `val` log-probs."""
    log_p = np.log(np.clip(probs_val, 1e-7, 1.0))

    def _loss(params: np.ndarray) -> float:
        temp = float(np.exp(np.clip(params[0], -1.5, 1.8)))
        b = np.concatenate([params[1:], [-np.sum(params[1:])]])
        scaled = _softmax(log_p / temp + b[None, :])
        p_t = np.clip(scaled[np.arange(len(y_val)), y_val], 1e-7, 1.0)
        return float(-np.log(p_t).mean() + 1e-4 * float(np.sum(b ** 2)))

    res = minimize(_loss, np.zeros(5, dtype=np.float64), method="BFGS")
    temp = float(np.exp(np.clip(res.x[0], -1.5, 1.8)))
    b = np.concatenate([res.x[1:], [-np.sum(res.x[1:])]])
    return round(temp, 4), b


def apply_bcts(probs: np.ndarray, temp: float, bias: np.ndarray) -> np.ndarray:
    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    return _softmax(log_p / float(temp) + bias[None, :])


def em_mlls_label_shift(
    probs_target: np.ndarray,
    p_src: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
    tau: float = 0.0,
    pi0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Delegate to promoted `graph_dr.certification.label_shift.mapls_label_shift`."""
    return mapls_label_shift(
        probs_target=probs_target,
        p_src=p_src,
        tau=tau,
        pi0=pi0,
        max_iter=max_iter,
        tol=tol,
    )


def _round_ey(probs: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(expected_grade(probs)), 0, 4).astype(np.int64)


def _worst_class_coverage(lower: np.ndarray, upper: np.ndarray, y: np.ndarray, num_classes: int = 5) -> float:
    covs = []
    for c in range(num_classes):
        m = y == c
        if m.any():
            covs.append(float(((y[m] >= lower[m]) & (y[m] <= upper[m])).mean()))
    return round(float(min(covs)), 4) if covs else float("nan")


def _summarize_interval_metrics(lower: np.ndarray, upper: np.ndarray, y: np.ndarray, q_hat: float) -> dict[str, float]:
    covered = (y >= lower) & (y <= upper)
    sizes = upper - lower + 1
    return {
        "q_hat": round(float(q_hat), 4),
        "coverage": round(float(covered.mean()), 4),
        "avg_set_size": round(float(sizes.mean()), 4),
        "singleton_pct": round(100.0 * float((sizes == 1).mean()), 2),
        "safe_no_refer_pct": round(100.0 * float((upper <= 1).mean()), 2),
        "refer_urgent_pct": round(100.0 * float((lower >= 2).mean()), 2),
        "uncertain_review_pct": round(100.0 * float(((lower <= 1) & (upper >= 2)).mean()), 2),
        "worst_class_cov": _worst_class_coverage(lower, upper, y),
    }


def cdf_quantile_scores_all_classes(probs: np.ndarray) -> np.ndarray:
    """Symmetric equal-tailed CDF-quantile score `max(F(y-1), 1 - F(y))` for each y in 0..4."""
    p = np.asarray(probs, dtype=np.float64)
    n, k_num = p.shape
    cdf = np.cumsum(p, axis=1)
    cdf_prev = np.hstack([np.zeros((n, 1), dtype=np.float64), cdf[:, :-1]])
    return np.maximum(cdf_prev, 1.0 - cdf)


def predict_cdf_quantile_sets(probs: np.ndarray, q_hat: float) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous CDF-quantile sets `{y : max(F(y-1), 1 - F(y)) <= q_hat}`."""
    mat = cdf_quantile_scores_all_classes(probs)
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


def weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """Exact weighted split conformal quantile under covariate/label shift (Tibshirani et al. / Podkopaev & Ramdas)."""
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if s.size == 0:
        return 1.0
    w_max = float(np.max(w))
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted = w[order]
    denom = float(w_sorted.sum()) + w_max
    cum_w = np.cumsum(w_sorted) / denom
    idx = int(np.searchsorted(cum_w, 1.0 - float(alpha), side="left"))
    if idx >= len(s_sorted):
        return float("inf")
    return float(s_sorted[idx])


def select_weighted_ltt_threshold(
    cal_scores: np.ndarray,
    cal_err: np.ndarray,
    cal_weights: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray,
) -> float | None:
    """Delegate to promoted `graph_dr.certification.ltt_gate.select_weighted_ltt_threshold`."""
    t, _ = _cert_select_weighted_ltt_threshold(cal_scores, cal_err, cal_weights, alpha, delta, grid=grid)
    return t


def _compute_uncertainty_signals(
    probs: np.ndarray,
    c1_probs: np.ndarray | None = None,
    c3_probs: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    p = np.clip(probs, 1e-7, 1.0)
    u_maxprob = 1.0 - p.max(axis=1)
    u_entropy = -np.sum(p * np.log(p), axis=1)
    cum_p = probs_to_cum_probs(p)
    u_boundary = 1.0 - 2.0 * np.min(np.abs(cum_p - 0.5), axis=1)
    signals = {
        "u_maxprob": u_maxprob,
        "u_entropy": u_entropy,
        "u_boundary_prox": u_boundary,
    }
    if c1_probs is not None and c3_probs is not None:
        ey1, ey3 = expected_grade(c1_probs), expected_grade(c3_probs)
        signals["u_ey_std_interstream"] = np.abs(ey1 - ey3) * 0.5
        m_p = 0.5 * (np.clip(c1_probs, 1e-7, 1.0) + np.clip(c3_probs, 1e-7, 1.0))
        kl1 = np.sum(np.clip(c1_probs, 1e-7, 1.0) * (np.log(np.clip(c1_probs, 1e-7, 1.0)) - np.log(m_p)), axis=1)
        kl3 = np.sum(np.clip(c3_probs, 1e-7, 1.0) * (np.log(np.clip(c3_probs, 1e-7, 1.0)) - np.log(m_p)), axis=1)
        signals["u_jsd_interstream"] = 0.5 * (kl1 + kl3)
    return signals


def _fit_medgate_probe(signals: dict[str, np.ndarray], err_vec: np.ndarray, val_mask: np.ndarray) -> np.ndarray:
    names = list(signals.keys())
    x_mat = np.column_stack([signals[k] for k in names])
    y_cal = err_vec[val_mask].astype(int)
    scores = np.copy(signals["u_maxprob"])
    if y_cal.min() == y_cal.max():
        return scores

    x_cal = x_mat[val_mask]
    oof = np.zeros(len(y_cal), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in skf.split(x_cal, y_cal):
        sc = StandardScaler().fit(x_cal[tr])
        clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(sc.transform(x_cal[tr]), y_cal[tr])
        oof[va] = clf.predict_proba(sc.transform(x_cal[va]))[:, 1]
    scores[val_mask] = oof

    sc_full = StandardScaler().fit(x_cal)
    clf_full = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(sc_full.transform(x_cal), y_cal)
    scores[~val_mask] = clf_full.predict_proba(sc_full.transform(x_mat[~val_mask]))[:, 1]
    return scores


def evaluate_one_ensemble(
    name: str,
    z: dict[str, np.ndarray],
    c1_z: dict[str, np.ndarray] | None = None,
    c3_z: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    datasets = z["datasets"].astype(str)
    assert_no_quarantined(pd.DataFrame({"dataset": datasets}), context=f"label_shift_cp:{name}")

    probs_raw = np.asarray(z["probs"], dtype=np.float64)
    logits_raw = np.asarray(z["logits"], dtype=np.float64)
    grades = np.asarray(z["grades"], dtype=np.int64)
    iids = z["image_ids"].astype(str)
    ddr_prim = z["ddr_is_primary"].astype(bool) if "ddr_is_primary" in z else np.ones(len(grades), dtype=bool)
    splits = z["splits"].astype(str)

    val_mask = (splits == "val") | (datasets == "aptos2019") | (datasets == "eyepacs")
    targets = {
        "ddr_primary": (datasets == "ddr") & ddr_prim,
        "ddr_broader": datasets == "ddr",
        "idrid_primary_n100": (datasets == "idrid") & np.array([iid not in IDRID_EXCLUSIONS for iid in iids]),
        "idrid_all_n103": datasets == "idrid",
    }

    # Source calibrations fitted strictly on val ONLY
    t_bcts, b_bcts = fit_bcts_on_probs(probs_raw[val_mask], grades[val_mask])
    probs_bcts = apply_bcts(probs_raw, t_bcts, b_bcts)
    t_val_logit = fit_temperature_on_logits(logits_raw[val_mask], grades[val_mask])
    probs_ts, _ = decode_corn_logits(logits_raw / t_val_logit)

    p_src_emp = np.bincount(grades[val_mask], minlength=5).astype(np.float64) / float(val_mask.sum())

    # 1. Part 1: MLLS Label-Shift Adaptation across calibration modes & lam in {0.5, 1.0}
    mlls_res: dict[str, Any] = {
        "val_bcts_temp": t_bcts,
        "val_bcts_bias": [round(float(x), 4) for x in b_bcts],
        "val_logit_temp": t_val_logit,
        "val_emp_prior": [round(float(x), 4) for x in p_src_emp],
        "calibrations": {},
    }

    for cal_mode, p_cal in (("raw", probs_raw), ("val_ts", probs_ts), ("val_bcts", probs_bcts)):
        p_src_model = np.clip(p_cal[val_mask].mean(axis=0), 1e-6, 1.0)
        p_src_model = p_src_model / p_src_model.sum()
        val_ey_cuts = fit_ey_thresholds_qwk(expected_grade(p_cal[val_mask]), grades[val_mask])
        cal_dict: dict[str, Any] = {
            "p_src_model": [round(float(x), 4) for x in p_src_model],
            "src_prior_l1": round(float(np.abs(p_src_model - p_src_emp).sum()), 4),
            "val_ey_cuts": val_ey_cuts,
            "targets": {},
        }

        for t_name, t_mask in targets.items():
            y_t = grades[t_mask]
            q_true = np.bincount(y_t, minlength=5).astype(np.float64) / float(t_mask.sum())
            q_hat, w_hat = em_mlls_label_shift(p_cal[t_mask], p_src_model)

            # Unadapted baselines
            m_raw05 = compute_dr_metrics(p_cal[t_mask], y_t, decode_probs_raw05(p_cal[t_mask]))
            q_val_opt = fast_qwk(y_t, apply_ey_thresholds(expected_grade(p_cal[t_mask]), val_ey_cuts))

            # Oracle 5-fold CV ceiling inside target (explicit diagnostic reference ONLY)
            ey_t = expected_grade(p_cal[t_mask])
            skf_o = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof_o = np.zeros_like(y_t)
            for tr, te in skf_o.split(ey_t, y_t):
                c_o = fit_ey_thresholds_qwk(ey_t[tr], y_t[tr])
                oof_o[te] = apply_ey_thresholds(ey_t[te], c_o)
            oracle_cv5_qwk = round(fast_qwk(y_t, oof_o), 4)

            t_entry: dict[str, Any] = {
                "n": int(t_mask.sum()),
                "true_prior": [round(float(x), 4) for x in q_true],
                "q_hat_em": [round(float(x), 4) for x in q_hat],
                "w_hat_em": [round(float(x), 4) for x in w_hat],
                "prior_l1_err": round(float(np.abs(q_hat - q_true).sum()), 4),
                "prior_mse_err": round(float(np.mean((q_hat - q_true) ** 2)), 6),
                "unadapted_raw05_qwk": round(float(m_raw05["qwk"]), 4),
                "unadapted_val_ey_qwk": round(float(q_val_opt), 4),
                "unadapted_mae": round(float(m_raw05["mae"]), 4),
                "unadapted_ece": round(float(m_raw05["ece"]), 4),
                "unadapted_mean_auroc": round(float(m_raw05["mean_auroc"]), 4),
                "oracle_cv5_qwk": oracle_cv5_qwk,
                "lam_runs": {},
            }

            ref = JCROP_BENCHMARKS[t_name]
            for lam in (1.0, 0.5):
                q_post, _ = apply_importance_weights(p_cal[t_mask], w_hat, lam=lam)
                pred_round = _round_ey(q_post)
                pred_valcuts = apply_ey_thresholds(expected_grade(q_post), val_ey_cuts)
                m_post_round = compute_dr_metrics(q_post, y_t, pred_round)
                qwk_post_valcuts = fast_qwk(y_t, pred_valcuts)
                t_entry["lam_runs"][f"lam_{lam}"] = {
                    "mlls_round_ey_qwk": round(float(m_post_round["qwk"]), 4),
                    "delta_jcrop_round_ey": round(float(m_post_round["qwk"]) - ref["qwk"], 4),
                    "mlls_valcuts_qwk": round(float(qwk_post_valcuts), 4),
                    "delta_jcrop_valcuts": round(float(qwk_post_valcuts) - ref["qwk"], 4),
                    "mlls_mae": round(float(m_post_round["mae"]), 4),
                    "mlls_ece": round(float(m_post_round["ece"]), 4),
                    "delta_ece_jcrop": round(float(m_post_round["ece"]) - ref["ece"], 4),
                    "mlls_mean_auroc": round(float(m_post_round["mean_auroc"]), 4),
                    "delta_auroc_jcrop": round(float(m_post_round["mean_auroc"]) - ref["mean_auroc"], 4),
                }
            cal_dict["targets"][t_name] = t_entry
        mlls_res["calibrations"][cal_mode] = cal_dict

    # 2. Part 2: 5 Zero-Target-Label OCP Variants (`target_coverage = 0.90` & `0.85`)
    ocp_res: dict[str, Any] = {}
    p_bcts_src = np.clip(probs_bcts[val_mask].mean(axis=0), 1e-6, 1.0)
    p_bcts_src /= p_bcts_src.sum()
    p_raw_src = np.clip(probs_raw[val_mask].mean(axis=0), 1e-6, 1.0)
    p_raw_src /= p_raw_src.sum()

    for t_name in ("ddr_primary", "idrid_primary_n100"):
        t_mask = targets[t_name]
        y_cal = grades[val_mask]
        y_t = grades[t_mask]
        _, w_hat_raw = em_mlls_label_shift(probs_raw[t_mask], p_raw_src)
        _, w_hat_bcts = em_mlls_label_shift(probs_bcts[t_mask], p_bcts_src)

        ocp_res[t_name] = {}
        for prob_tag, p_use, w_use in (("raw", probs_raw, w_hat_raw), ("val_bcts", probs_bcts, w_hat_bcts)):
            q_adapted_t, _ = apply_importance_weights(p_use[t_mask], w_use, lam=1.0)
            cal_sc_base = ocp_nonconformity_scores(p_use[val_mask], y_cal)
            cal_sc_rps = rps_scores_all_classes(p_use[val_mask])[np.arange(len(y_cal)), y_cal]
            cal_sc_cdf = cdf_quantile_scores_all_classes(p_use[val_mask])[np.arange(len(y_cal)), y_cal]
            w_cal_vec = np.clip(w_use[y_cal], 0.05, 25.0)

            ocp_res[t_name][prob_tag] = {}
            for target_cov in (0.90, 0.85):
                alpha = round(1.0 - target_cov, 6)
                variants = {}

                # (a) baseline ordinal_cp
                q_a = conformal_quantile(cal_sc_base, alpha)
                la, ua = predict_contiguous_sets(p_use[t_mask], q_a)
                variants["a_baseline_ordinal_cp"] = _summarize_interval_metrics(la, ua, y_t, q_a)

                # (b) RPS-OCP (median-centered CDF distance)
                q_b = conformal_quantile(cal_sc_rps, alpha)
                lb, ub = predict_rps_sets(p_use[t_mask], q_b)
                variants["b_rps_ocp"] = _summarize_interval_metrics(lb, ub, y_t, q_b)

                # (c) Contiguous Cumulative / CDF-Quantile Ordinal-APS
                q_c = conformal_quantile(cal_sc_cdf, alpha)
                lc, uc = predict_cdf_quantile_sets(p_use[t_mask], q_c)
                variants["c_cdf_quantile_aps"] = _summarize_interval_metrics(lc, uc, y_t, q_c)

                # (d) Label-Conditional (Class-wise Mondrian) OCP (using baseline & RPS)
                ld, ud, q_d = predict_label_conditional_sets(p_use[val_mask], y_cal, p_use[t_mask], alpha, baseline_scores_all_classes)
                variants["d_label_cond_baseline"] = _summarize_interval_metrics(ld, ud, y_t, q_d)
                ldr, udr, q_dr = predict_label_conditional_sets(p_use[val_mask], y_cal, p_use[t_mask], alpha, rps_scores_all_classes)
                variants["d2_label_cond_rps"] = _summarize_interval_metrics(ldr, udr, y_t, q_dr)

                # (e) MLLS-Weighted OCP (with raw p(y|x) AND MLLS-adapted q_hat(y|x))
                q_ew = weighted_conformal_quantile(cal_sc_base, w_cal_vec, alpha)
                if np.isfinite(q_ew):
                    le1, ue1 = predict_contiguous_sets(p_use[t_mask], q_ew)
                    le2, ue2 = predict_contiguous_sets(q_adapted_t, q_ew)
                else:
                    le1, ue1 = np.zeros_like(y_t), np.full_like(y_t, 4)
                    le2, ue2 = le1, ue1
                variants["e1_mlls_weighted_raw_p"] = _summarize_interval_metrics(le1, ue1, y_t, min(1.0, q_ew))
                variants["e2_mlls_weighted_adapted_q"] = _summarize_interval_metrics(le2, ue2, y_t, min(1.0, q_ew))

                # Also weighted RPS-OCP!
                q_ew_rps = weighted_conformal_quantile(cal_sc_rps, w_cal_vec, alpha)
                if np.isfinite(q_ew_rps):
                    ler1, uer1 = predict_rps_sets(p_use[t_mask], q_ew_rps)
                    ler2, uer2 = predict_rps_sets(q_adapted_t, q_ew_rps)
                else:
                    ler1, uer1 = np.zeros_like(y_t), np.full_like(y_t, 4)
                    ler2, uer2 = ler1, uer1
                variants["e3_mlls_weighted_rps_raw_p"] = _summarize_interval_metrics(ler1, uer1, y_t, min(1.0, q_ew_rps))
                variants["e4_mlls_weighted_rps_adapted_q"] = _summarize_interval_metrics(ler2, uer2, y_t, min(1.0, q_ew_rps))

                ocp_res[t_name][prob_tag][f"cov_{int(round(target_cov*100))}"] = variants

    # 3. Part 3: Uncertainty Signals + Shift-Weighted LTT (`val -> DDR / IDRiD`, zero target labels)
    c1_p = np.asarray(c1_z["probs"], dtype=np.float64) if c1_z is not None else None
    c3_p = np.asarray(c3_z["probs"], dtype=np.float64) if c3_z is not None else None
    signals = _compute_uncertainty_signals(probs_raw, c1_p, c3_p)

    preds_raw = decode_probs_raw05(probs_raw)
    err_defs = {
        "referable_error": ((probs_raw[:, 2:].sum(axis=1) >= 0.5).astype(int) != (grades >= 2).astype(int)).astype(int),
        "severe_ordinal_error": (np.abs(preds_raw - grades) > 1).astype(int),
    }

    grid = threshold_grid(0.05, 0.005)
    ltt_res: dict[str, Any] = {"signal_aurocs": {}, "gates": {}}
    probe_scores: dict[str, np.ndarray] = {}
    for err_name, err_vec in err_defs.items():
        probe_sc = _fit_medgate_probe(signals, err_vec, val_mask)
        probe_scores[err_name] = probe_sc
        all_sigs = {**signals, "medgate_probe": probe_sc}
        ltt_res["signal_aurocs"][err_name] = {}
        for t_name in ("ddr_primary", "idrid_primary_n100"):
            tm = targets[t_name]
            ltt_res["signal_aurocs"][err_name][t_name] = {
                k: (round(float(roc_auc_score(err_vec[tm], v[tm])), 4) if err_vec[tm].min() != err_vec[tm].max() else None)
                for k, v in all_sigs.items()
            }

    for t_name in ("ddr_primary", "idrid_primary_n100"):
        tm = targets[t_name]
        _, w_hat_ltt = em_mlls_label_shift(probs_raw[tm], p_raw_src)
        w_cal_ltt = np.clip(w_hat_ltt[grades[val_mask]], 0.05, 25.0)
        ltt_res["gates"][t_name] = {}
        for err_name, err_vec in err_defs.items():
            ltt_res["gates"][t_name][err_name] = {}
            for sig_key in ("u_maxprob", "medgate_probe"):
                sc_vec = signals["u_maxprob"] if sig_key == "u_maxprob" else probe_scores[err_name]
                scaler = ScoreScaler(sc_vec[val_mask])
                s_cal, s_tgt = scaler(sc_vec[val_mask]), scaler(sc_vec[tm])
                ltt_res["gates"][t_name][err_name][sig_key] = {}
                for alpha in (0.10, 0.05):
                    t_unw = select_threshold(s_cal, err_vec[val_mask], alpha, 0.10, grid)
                    t_w = select_weighted_ltt_threshold(s_cal, err_vec[val_mask], w_cal_ltt, alpha, 0.10, grid)
                    res_unw = apply_gate(s_tgt, err_vec[tm], t_unw)
                    res_w = apply_gate(s_tgt, err_vec[tm], t_w)
                    ltt_res["gates"][t_name][err_name][sig_key][f"alpha_{alpha:.2f}"] = {
                        "unweighted": {k: (round(float(v), 4) if isinstance(v, float) and not np.isnan(v) else v) for k, v in res_unw.items()},
                        "mlls_weighted": {k: (round(float(v), 4) if isinstance(v, float) and not np.isnan(v) else v) for k, v in res_w.items()},
                    }

    return {"mlls": mlls_res, "ocp": ocp_res, "ltt": ltt_res}


def _ensure_rclone_exe() -> str | None:
    found = shutil.which("rclone")
    if found:
        return found
    win_link = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "rclone.exe"
    return str(win_link) if win_link.exists() else None


def _round_fmt(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "nan"
    return f"{float(v):.{digits}f}"


def run_mapls_sweep(
    res_dir: Path,
    upload: bool = False,
    taus: Sequence[float] = (0.0, 50.0, 100.0, 200.0),
) -> None:
    """Fast local CPU sweep for Ye et al. (WACV 2024) MAPLS Dirichlet MAP-EM across `tau` and `pi_0`."""
    pair_specs = (
        ("C1_C3_ens6_50_50_eval", "C1_ens3_eval", "C3_ens3_eval"),
        ("C1_C3_ens6_50_50_tta4", "C1_ens3_tta4", "C3_ens3_tta4"),
    )
    loaded: dict[str, dict[str, np.ndarray]] = {}
    for ens_name, c1_name, c3_name in pair_specs:
        for req in (ens_name, c1_name, c3_name):
            if req not in loaded:
                p = res_dir / f"{req}.npz"
                if not p.exists():
                    raise FileNotFoundError(f"Missing {p}")
                raw = np.load(p, allow_pickle=True)
                loaded[req] = {k: raw[k] for k in raw.files}

    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    all_out: dict[str, Any] = {
        "timestamp": ts,
        "taus": [float(t) for t in taus],
        "pi0_modes": ["p_src", "uniform"],
        "ltt_alpha": 0.05,
        "ltt_delta": 0.10,
        "ensembles": {},
    }

    target_order = ("ddr_primary", "ddr_broader", "idrid_primary_n100", "idrid_all_n103")
    grid = threshold_grid(0.05, 0.005)

    for ens_name, c1_name, c3_name in pair_specs:
        z = loaded[ens_name]
        c1_z = loaded[c1_name]
        c3_z = loaded[c3_name]
        datasets = z["datasets"].astype(str)
        assert_no_quarantined(pd.DataFrame({"dataset": datasets}), context=f"mapls_sweep:{ens_name}")

        probs_raw = np.asarray(z["probs"], dtype=np.float64)
        grades = np.asarray(z["grades"], dtype=np.int64)
        iids = z["image_ids"].astype(str)
        ddr_prim = z["ddr_is_primary"].astype(bool) if "ddr_is_primary" in z else np.ones(len(grades), dtype=bool)
        splits = z["splits"].astype(str)

        val_mask = (splits == "val") | (datasets == "aptos2019") | (datasets == "eyepacs")
        targets = {
            "ddr_primary": (datasets == "ddr") & ddr_prim,
            "ddr_broader": datasets == "ddr",
            "idrid_primary_n100": (datasets == "idrid") & np.array([iid not in IDRID_EXCLUSIONS for iid in iids]),
            "idrid_all_n103": datasets == "idrid",
        }

        p_src = probs_raw[val_mask].mean(axis=0)
        p_src = p_src / p_src.sum()
        p_uniform = np.full(5, 0.2, dtype=np.float64)
        pi0_map = {"p_src": p_src, "uniform": p_uniform}

        cuts_val = fit_ey_thresholds_qwk(expected_grade(probs_raw[val_mask]), grades[val_mask])
        c1_p = np.asarray(c1_z["probs"], dtype=np.float64)
        c3_p = np.asarray(c3_z["probs"], dtype=np.float64)
        signals = _compute_uncertainty_signals(probs_raw, c1_p, c3_p)
        preds_raw_all = decode_probs_raw05(probs_raw)
        err_defs = {
            "referable_error": ((probs_raw[:, 2:].sum(axis=1) >= 0.5).astype(int) != (grades >= 2).astype(int)).astype(int),
            "severe_ordinal_error": (np.abs(preds_raw_all - grades) > 1).astype(int),
        }
        probe_scores = {err_n: _fit_medgate_probe(signals, err_v, val_mask) for err_n, err_v in err_defs.items()}

        unw_thresh: dict[str, dict[str, float | None]] = {}
        scalers: dict[str, ScoreScaler] = {}
        for err_n, err_v in err_defs.items():
            unw_thresh[err_n] = {}
            for sig_k in ("u_maxprob", "medgate_probe"):
                sc_vec = signals["u_maxprob"] if sig_k == "u_maxprob" else probe_scores[err_n]
                sc_obj = ScoreScaler(sc_vec[val_mask])
                scalers[f"{err_n}:{sig_k}"] = sc_obj
                unw_thresh[err_n][sig_k] = select_threshold(sc_obj(sc_vec[val_mask]), err_v[val_mask], 0.05, 0.10, grid)

        baselines: dict[str, Any] = {}
        for t_name in target_order:
            tm = targets[t_name]
            y_t = grades[tm]
            m_raw = compute_dr_metrics(probs_raw[tm], y_t, pred_grades=decode_probs_raw05(probs_raw[tm]))
            ey_raw = expected_grade(probs_raw[tm])
            qwk_ey_val = fast_qwk(y_t, apply_ey_thresholds(ey_raw, cuts_val))
            q_true = np.bincount(y_t, minlength=5).astype(np.float64) / float(len(y_t))
            baselines[t_name] = {
                "n": int(tm.sum()),
                "q_true": [round(float(x), 4) for x in q_true],
                "unadapted_raw05_qwk": round(float(m_raw["qwk"]), 4),
                "unadapted_valcuts_qwk": round(float(qwk_ey_val), 4),
                "unadapted_ece": round(float(m_raw["ece"]), 4),
                "unadapted_mean_auroc": round(float(m_raw["mean_auroc"]), 4),
                "unweighted_ltt_alpha05": {
                    err_n: {
                        sig_k: apply_gate(
                            scalers[f"{err_n}:{sig_k}"](
                                (signals["u_maxprob"] if sig_k == "u_maxprob" else probe_scores[err_n])[tm]
                            ),
                            err_defs[err_n][tm],
                            unw_thresh[err_n][sig_k],
                        )
                        for sig_k in ("u_maxprob", "medgate_probe")
                    }
                    for err_n in err_defs
                },
            }

        runs: dict[str, Any] = {}
        for pi0_name, pi0_vec in pi0_map.items():
            runs[pi0_name] = {}
            for tau in taus:
                tau_key = f"tau_{int(tau)}" if float(tau).is_integer() else f"tau_{tau}"
                runs[pi0_name][tau_key] = {}
                for t_name in target_order:
                    tm = targets[t_name]
                    y_t = grades[tm]
                    q_true = np.bincount(y_t, minlength=5).astype(np.float64) / float(len(y_t))
                    q_hat, w_hat = em_mlls_label_shift(probs_raw[tm], p_src, tau=float(tau), pi0=pi0_vec)
                    prior_l1 = float(np.sum(np.abs(q_hat - q_true)))
                    q_post, _ = apply_importance_weights(probs_raw[tm], w_hat, lam=1.0)
                    pred_round = _round_ey(q_post)
                    m_round = compute_dr_metrics(q_post, y_t, pred_grades=pred_round)
                    pred_valcuts = apply_ey_thresholds(expected_grade(q_post), cuts_val)
                    qwk_valcuts = fast_qwk(y_t, pred_valcuts)
                    jcrop = JCROP_BENCHMARKS[t_name]

                    w_cal_ltt = np.clip(w_hat[grades[val_mask]], 0.05, 25.0)
                    n_eff_val = float((w_cal_ltt.sum() ** 2) / np.clip((w_cal_ltt ** 2).sum(), 1e-12, None))
                    ltt_out: dict[str, Any] = {}
                    for err_n, err_v in err_defs.items():
                        ltt_out[err_n] = {}
                        for sig_k in ("u_maxprob", "medgate_probe"):
                            sc_vec = signals["u_maxprob"] if sig_k == "u_maxprob" else probe_scores[err_n]
                            sc_obj = scalers[f"{err_n}:{sig_k}"]
                            s_cal, s_tgt = sc_obj(sc_vec[val_mask]), sc_obj(sc_vec[tm])
                            t_w = select_weighted_ltt_threshold(s_cal, err_v[val_mask], w_cal_ltt, 0.05, 0.10, grid)
                            res_w = apply_gate(s_tgt, err_v[tm], t_w)
                            ltt_out[err_n][sig_k] = {
                                k: (round(float(v), 4) if isinstance(v, float) and not np.isnan(v) else v)
                                for k, v in res_w.items()
                            }

                    runs[pi0_name][tau_key][t_name] = {
                        "n": int(tm.sum()),
                        "q_hat": [round(float(x), 4) for x in q_hat],
                        "max_w": round(float(w_hat.max()), 3),
                        "n_eff_val": round(n_eff_val, 1),
                        "prior_l1_err": round(prior_l1, 4),
                        "qwk_round_eq": round(float(m_round["qwk"]), 4),
                        "delta_jcrop_qwk": round(float(m_round["qwk"] - jcrop["qwk"]), 4),
                        "qwk_valcuts": round(float(qwk_valcuts), 4),
                        "ece": round(float(m_round["ece"]), 4),
                        "delta_jcrop_ece": round(float(m_round["ece"] - jcrop["ece"]), 4),
                        "mean_auroc": round(float(m_round["mean_auroc"]), 4),
                        "ltt_alpha05": ltt_out,
                    }

        all_out["ensembles"][ens_name] = {
            "p_src": [round(float(x), 4) for x in p_src],
            "baselines": baselines,
            "runs": runs,
        }

    diag_dir = res_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    json_p = diag_dir / f"mapls_sweep_{ts}.json"
    md_p = diag_dir / f"mapls_sweep_{ts}.md"
    json_p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")

    md: list[str] = [
        "# MAPLS (Dirichlet MAP-EM, Ye et al. WACV 2024) Sweep — Zero Target Labels",
        f"Generated: {ts} UTC | Source: `val` (n=4,242) | LTT: `alpha=0.05, delta=0.10`",
        "",
    ]
    for ens_name, _, _ in pair_specs:
        ed = all_out["ensembles"][ens_name]
        md.append(f"## {ens_name}")
        md.append(f"- Source prior `p_src`: `{ed['p_src']}`")
        for t_name in target_order:
            b = ed["baselines"][t_name]
            u_mp = b["unweighted_ltt_alpha05"]["referable_error"]["u_maxprob"]
            u_mg = b["unweighted_ltt_alpha05"]["referable_error"]["medgate_probe"]
            md.append(
                f"- Baseline `{t_name}` (`n={b['n']}`): raw05 QWK={b['unadapted_raw05_qwk']:.4f}, "
                f"valcuts QWK={b['unadapted_valcuts_qwk']:.4f}, ECE={b['unadapted_ece']:.4f}, "
                f"unweighted LTT(a=0.05) cov/risk `u_maxprob`={u_mp['coverage']:.3f}/{_round_fmt(u_mp['risk'], 3)}, "
                f"`medgate`={u_mg['coverage']:.3f}/{_round_fmt(u_mg['risk'], 3)}"
            )
        md.extend([
            "",
            "| pi_0 | tau | Target (`n`) | Prior L1 | round(`E_q`) QWK (Δ J-crop) | Val-cuts QWK | ECE | MeanAUROC | `n_eff` | W-LTT `u_maxprob` Cov/Risk | W-LTT `medgate` Cov/Risk |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for pi0_name in ("p_src", "uniform"):
            for tau in taus:
                tau_key = f"tau_{int(tau)}" if float(tau).is_integer() else f"tau_{tau}"
                for t_name in target_order:
                    r = ed["runs"][pi0_name][tau_key][t_name]
                    l_mp = r["ltt_alpha05"]["referable_error"]["u_maxprob"]
                    l_mg = r["ltt_alpha05"]["referable_error"]["medgate_probe"]
                    md.append(
                        f"| {pi0_name} | {int(tau)} | {t_name} ({r['n']}) | {r['prior_l1_err']:.4f} | "
                        f"{r['qwk_round_eq']:.4f} ({r['delta_jcrop_qwk']:+.4f}) | {r['qwk_valcuts']:.4f} | "
                        f"{r['ece']:.4f} | {r['mean_auroc']:.4f} | {r['n_eff_val']:.0f} | "
                        f"{l_mp['coverage']:.3f} / {_round_fmt(l_mp['risk'], 4)} | "
                        f"{l_mg['coverage']:.3f} / {_round_fmt(l_mg['risk'], 4)} |"
                    )
        md.append("")

    md_text = "\n".join(md) + "\n"
    md_p.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    print(f"[saved] {md_p}\n[saved] {json_p}", flush=True)

    if upload:
        rclone_exe = _ensure_rclone_exe()
        if not rclone_exe:
            raise FileNotFoundError("rclone not found for upload")
        dst = "gdrive2:GraphDR/results/diagnostics"
        for p in (md_p, json_p):
            subprocess.run([rclone_exe, "copy", str(p), dst], check=True)
        print(f"[rclone] Uploaded {md_p.name} & {json_p.name} -> {dst}/", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CPU MLLS + OCP + Shift-Weighted LTT Evaluation")
    parser.add_argument("--results-dir", type=Path, default=_REPO_ROOT / "results")
    parser.add_argument("--upload", action="store_true", help="Upload reports to gdrive2:GraphDR/results/diagnostics/")
    parser.add_argument("--mapls", action="store_true", help="Run fast MAPLS (Dirichlet MAP-EM) sweep only")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    if args.mapls:
        run_mapls_sweep(res_dir=res_dir, upload=args.upload)
        return
    loaded: dict[str, dict[str, np.ndarray]] = {}
    for name in ENSEMBLE_NAMES:
        p = res_dir / f"{name}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        raw = np.load(p, allow_pickle=True)
        loaded[name] = {k: raw[k] for k in raw.files}

    all_out: dict[str, Any] = {
        "timestamp": time.strftime("%Y%m%d_%H%M%S", time.gmtime()),
        "jcrop_benchmarks": JCROP_BENCHMARKS,
        "ensembles": {},
    }
    for name in ENSEMBLE_NAMES:
        suffix = "tta4" if name.endswith("_tta4") else "eval"
        c1_z = loaded.get(f"C1_ens3_{suffix}")
        c3_z = loaded.get(f"C3_ens3_{suffix}")
        print(f"[eval] Processing {name}...", flush=True)
        all_out["ensembles"][name] = evaluate_one_ensemble(
            name,
            loaded[name],
            c1_z=c1_z if "C1_C3" in name else None,
            c3_z=c3_z if "C1_C3" in name else None,
        )

    diag_dir = res_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = all_out["timestamp"]
    json_p = diag_dir / f"label_shift_cp_{ts}.json"
    md_p = diag_dir / f"label_shift_cp_{ts}.md"
    json_p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")

    # Build clean Markdown summary answering all 3 questions directly
    md: list[str] = [
        f"# Unsupervised Label-Shift (MLLS), OCP & Shift-Weighted LTT Evaluation",
        f"Generated: {ts} UTC | Strictly zero target labels used (`val`: APTOS+EyePACS, n=4,242)",
        "",
        "## 1. MLLS Label-Shift Adaptation on `ddr_primary` (`n=3540`) & `idrid_primary_n100` (`n=100`)",
        "| Ensemble | CalMode | Target (`n`) | Prior L1 | Raw 0.5 QWK | Val-Opt `E[y]` | MLLS `lam=1` round(`E_q`) (Δ J-crop) | MLLS + val-cuts | MLLS `lam=0.5` | `[ORACLE]` 5-Fold CV | MLLS ECE (Δ) | MeanAUROC (Δ) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ENSEMBLE_NAMES:
        mres = all_out["ensembles"][name]["mlls"]
        for cal_m in ("raw", "val_ts", "val_bcts"):
            cdict = mres["calibrations"][cal_m]
            for t_name in ("ddr_primary", "idrid_primary_n100"):
                td = cdict["targets"][t_name]
                l1 = td["lam_runs"]["lam_1.0"]
                l05 = td["lam_runs"]["lam_0.5"]
                md.append(
                    f"| {name} | {cal_m} | {t_name} ({td['n']}) | {td['prior_l1_err']:.4f} | "
                    f"{td['unadapted_raw05_qwk']:.4f} | {td['unadapted_val_ey_qwk']:.4f} | "
                    f"{l1['mlls_round_ey_qwk']:.4f} ({l1['delta_jcrop_round_ey']:+.4f}) | "
                    f"{l1['mlls_valcuts_qwk']:.4f} | {l05['mlls_round_ey_qwk']:.4f} | {td['oracle_cv5_qwk']:.4f} | "
                    f"{l1['mlls_ece']:.4f} ({l1['delta_ece_jcrop']:+.4f}) | {l1['mlls_mean_auroc']:.4f} ({l1['delta_auroc_jcrop']:+.4f}) |"
                )

    md.extend([
        "",
        "## 2. OCP Variants Comparison (`target = 90%` & `85%`, `C1_C3_ens6_50_50_eval` & `C1_C3_ens6_50_50_tta4`)",
        "| Ensemble | TargetCov | ProbMode | Target | OCP Method | Coverage | Avg Set Size | Singleton % | Safe / Urgent / Uncertain % | Worst-Class Cov |",
        "|---|---|---|---|---|---:|---:|---:|---|---:|",
    ])
    for name in ("C1_C3_ens6_50_50_eval", "C1_C3_ens6_50_50_tta4"):
        ores = all_out["ensembles"][name]["ocp"]
        for cov_tag in ("cov_90", "cov_85"):
            for t_name in ("ddr_primary", "idrid_primary_n100"):
                for p_tag in ("raw", "val_bcts"):
                    vdict = ores[t_name][p_tag][cov_tag]
                    for m_name, mv in vdict.items():
                        triage = f"{mv['safe_no_refer_pct']:.1f} / {mv['refer_urgent_pct']:.1f} / {mv['uncertain_review_pct']:.1f}"
                        md.append(
                            f"| {name} | {cov_tag} | {p_tag} | {t_name} | {m_name} | {mv['coverage']:.4f} | "
                            f"{mv['avg_set_size']:.3f} | {mv['singleton_pct']:.1f}% | {triage} | {mv['worst_class_cov']:.4f} |"
                        )

    md.extend([
        "",
        "## 3. Uncertainty Error-Detection AUROCs & Shift-Weighted LTT (`val -> DDR / IDRiD`, Zero Target Labels, `delta = 0.10`)",
    ])
    for name in ("C1_C3_ens6_50_50_eval", "C1_C3_ens6_50_50_tta4"):
        lres = all_out["ensembles"][name]["ltt"]
        for err_n in ("referable_error", "severe_ordinal_error"):
            for t_n in ("ddr_primary", "idrid_primary_n100"):
                aucs = lres["signal_aurocs"][err_n][t_n]
                md.append(f"- `{name}` `{t_n}` `{err_n}` signal AUROCs: `{aucs}`")
    md.extend([
        "",
        "| Ensemble | Target | Risk Type | Signal | Target Alpha | Unweighted Cov / Risk | MLLS-Weighted Cov / Risk |",
        "|---|---|---|---|---:|---|---|",
    ])
    for name in ("C1_C3_ens6_50_50_eval", "C1_C3_ens6_50_50_tta4"):
        lres = all_out["ensembles"][name]["ltt"]
        for t_name in ("ddr_primary", "idrid_primary_n100"):
            for err_name in ("referable_error", "severe_ordinal_error"):
                for sig_k in ("u_maxprob", "medgate_probe"):
                    for a_tag in ("alpha_0.10", "alpha_0.05"):
                        g = lres["gates"][t_name][err_name][sig_k][a_tag]
                        u, w = g["unweighted"], g["mlls_weighted"]
                        md.append(
                            f"| {name} | {t_name} | {err_name} | {sig_k} | {a_tag} | "
                            f"{u['coverage']:.3f} / {u['risk']} (t={u['threshold']}) | "
                            f"{w['coverage']:.3f} / {w['risk']} (t={w['threshold']}) |"
                        )

    md_text = "\n".join(md) + "\n"
    md_p.write_text(md_text, encoding="utf-8")
    print(f"[saved] {md_p}\n[saved] {json_p}", flush=True)

    if args.upload:
        rclone_exe = _ensure_rclone_exe()
        if not rclone_exe:
            raise FileNotFoundError("rclone not found for upload")
        dst = "gdrive2:GraphDR/results/diagnostics"
        for p in (md_p, json_p):
            subprocess.run([rclone_exe, "copy", str(p), dst], check=True)
        print(f"[rclone] Uploaded {md_p.name} & {json_p.name} -> {dst}/", flush=True)


if __name__ == "__main__":
    main()
