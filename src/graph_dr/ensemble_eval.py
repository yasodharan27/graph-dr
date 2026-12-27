"""Multi-seed ensemble evaluation, MedGate disagreement risk probe, 3-regime certification, and OCP audit."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from graph_dr.certification.label_shift import adapt_mapls, mapls_label_shift
from graph_dr.certification.ltt_gate import (
    ScoreScaler,
    apply_gate,
    calibrate_mapls_weighted_ltt,
    select_threshold,
    threshold_grid,
    validity_check,
)
from graph_dr.certification.mondrian import evaluate_marginal_vs_mondrian, filter_allowed_quality_tiers, make_subgroup_keys
from graph_dr.certification.ordinal_cp import (
    conformal_quantile,
    evaluate_label_conditional_ocp,
    evaluate_ocp,
    ocp_nonconformity_scores,
)
from graph_dr.eval.metrics import compute_dr_metrics
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.ops.manifests import assert_no_quarantined


JCROP_BENCHMARKS: dict[str, dict[str, float]] = {
    "aptos2019": {"qwk": 0.916},
    "eyepacs": {"qwk": 0.827},
    "ddr_primary": {"qwk": 0.811, "mean_auroc": 0.947, "ece": 0.060},
    "ddr_broader": {"qwk": 0.811, "mean_auroc": 0.947, "ece": 0.060},
    "idrid_primary_n100": {"qwk": 0.788, "mean_auroc": 0.947, "ece": 0.274},
    "idrid_all_n103": {"qwk": 0.788, "mean_auroc": 0.947, "ece": 0.274},
}
IDRID_EXCLUSIONS = frozenset({
    "idrid_IDRiD_088",
    "idrid_IDRiD_089",
    "idrid_IDRiD_091",
    "IDRiD_088",
    "IDRiD_089",
    "IDRiD_091",
})


def fast_qwk(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    """Exact quadratic weighted kappa in O(N) numpy."""
    if len(y_true) == 0:
        return 0.0
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    ht = np.bincount(yt, minlength=num_classes).astype(np.float64)
    hp = np.bincount(yp, minlength=num_classes).astype(np.float64)
    conf = np.bincount(yt * num_classes + yp, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    ).astype(np.float64)
    expected = np.outer(ht, hp) / float(len(yt))
    idx = np.arange(num_classes, dtype=np.float64)
    w = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2)
    denom = float((w * expected).sum())
    return 0.0 if denom <= 0.0 else float(1.0 - (w * conf).sum() / denom)


def expected_grade(probs: np.ndarray) -> np.ndarray:
    return np.asarray(probs, dtype=np.float64) @ np.arange(probs.shape[1], dtype=np.float64)


def apply_ey_thresholds(ey: np.ndarray, cuts: Sequence[float]) -> np.ndarray:
    return np.digitize(ey, [float(c) for c in cuts]).astype(np.int64)


def fit_ey_thresholds_qwk(ey: np.ndarray, y_true: np.ndarray, n_restarts: int = 2) -> list[float]:
    """Coordinate-grid search for monotonic [t0 < t1 < t2 < t3] maximizing QWK on E[y]."""
    cuts = [0.5, 1.5, 2.5, 3.5]
    best_q = fast_qwk(y_true, apply_ey_thresholds(ey, cuts))
    coarse = [
        np.linspace(0.10, 1.40, 53),
        np.linspace(0.80, 2.40, 65),
        np.linspace(1.60, 3.30, 69),
        np.linspace(2.40, 3.90, 61),
    ]
    for _ in range(max(1, n_restarts + 1)):
        for k in range(4):
            lo = (cuts[k - 1] + 0.05) if k > 0 else 0.05
            hi = (cuts[k + 1] - 0.05) if k < 3 else 3.95
            grid = coarse[k]
            valid = grid[(grid >= lo) & (grid <= hi)]
            if valid.size == 0:
                valid = np.linspace(lo, hi, 21)
            best_t = cuts[k]
            for t in valid:
                cand = list(cuts)
                cand[k] = float(t)
                q = fast_qwk(y_true, apply_ey_thresholds(ey, cand))
                if q > best_q:
                    best_q, best_t = q, float(t)
            fine = np.linspace(max(lo, best_t - 0.06), min(hi, best_t + 0.06), 25)
            for t in fine:
                cand = list(cuts)
                cand[k] = float(t)
                q = fast_qwk(y_true, apply_ey_thresholds(ey, cand))
                if q > best_q:
                    best_q, best_t = q, float(t)
            cuts[k] = best_t
    return [round(float(c), 4) for c in cuts]


def probs_to_cum_probs(probs: np.ndarray) -> np.ndarray:
    return np.column_stack([probs[:, k:].sum(axis=1) for k in range(1, probs.shape[1])])


def decode_probs_raw05(probs: np.ndarray) -> np.ndarray:
    cum_p = probs_to_cum_probs(probs)
    return (cum_p > 0.5).sum(axis=1).astype(np.int64)


def fit_temperature_on_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on CORN logits minimizing NLL on calibration split."""
    def _nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        probs, _ = decode_corn_logits(logits / temp)
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
        return float(-np.log(p_true).mean())

    res = minimize_scalar(_nll, bounds=(-1.5, 1.8), method="bounded")
    return round(float(np.exp(res.x)), 4)


def load_aligned_npz_group(npz_paths: Sequence[Path]) -> list[dict[str, np.ndarray]]:
    """Load multiple `.npz` prediction files, assert no Messidor-2, and align by `image_ids`."""
    loaded = []
    for p in npz_paths:
        raw = np.load(p, allow_pickle=True)
        d = {k: raw[k] for k in raw.files}
        assert_no_quarantined(pd.DataFrame({"dataset": d["datasets"].astype(str)}), context=f"ensemble_eval:{p.name}")
        loaded.append(d)

    base_ids = loaded[0]["image_ids"].astype(str)
    aligned = [loaded[0]]
    for d in loaded[1:]:
        ids = d["image_ids"].astype(str)
        if not np.array_equal(base_ids, ids):
            idx_map = {iid: i for i, iid in enumerate(ids)}
            order = np.array([idx_map[iid] for iid in base_ids], dtype=np.int64)
            d = {k: (v[order] if isinstance(v, np.ndarray) and v.shape[0] == len(ids) else v) for k, v in d.items()}
        aligned.append(d)
    return aligned


def compute_ensemble_uncertainty_features(
    member_probs: np.ndarray,
    member_logits: np.ndarray,
    member_emb_groups: Sequence[np.ndarray] = (),
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
    """Compute cross-member disagreement, predictive entropy, variance, and embedding spread for MedGate."""
    mp = np.clip(np.asarray(member_probs, dtype=np.float64), 1e-7, 1.0)  # (M, N, 5)
    p_bar = mp.mean(axis=0)  # (N, 5)
    p_bar = p_bar / np.clip(p_bar.sum(axis=1, keepdims=True), 1e-9, None)

    u_maxprob = 1.0 - p_bar.max(axis=1)
    h_bar = -np.sum(p_bar * np.log(p_bar + 1e-9), axis=1)
    h_members = -np.sum(mp * np.log(mp + 1e-9), axis=2).mean(axis=0)
    u_mi = np.maximum(0.0, h_bar - h_members)

    grades_vec = np.arange(mp.shape[2], dtype=np.float64)[None, None, :]
    ey_members = np.sum(mp * grades_vec, axis=2)  # (M, N)
    u_ey_std = ey_members.std(axis=0) if mp.shape[0] > 1 else np.zeros(mp.shape[1], dtype=np.float64)
    u_prob_var = mp.var(axis=0).sum(axis=1) if mp.shape[0] > 1 else np.zeros(mp.shape[1], dtype=np.float64)

    cum_p = probs_to_cum_probs(p_bar)
    u_boundary_prox = 1.0 - 2.0 * np.min(np.abs(cum_p - 0.5), axis=1)

    feat_dict: dict[str, np.ndarray] = {
        "u_maxprob": u_maxprob,
        "u_entropy": h_bar,
        "u_mi": u_mi,
        "u_ey_std": u_ey_std,
        "u_prob_var": u_prob_var,
        "u_boundary_prox": u_boundary_prox,
    }

    if member_emb_groups:
        spreads = []
        for emb_grp in member_emb_groups:
            if emb_grp.shape[0] > 1:
                en = emb_grp / np.clip(np.linalg.norm(emb_grp, axis=-1, keepdims=True), 1e-6, None)
                spreads.append(en.var(axis=0).mean(axis=1))
        if spreads:
            feat_dict["u_emb_var"] = np.mean(spreads, axis=0)

    names = list(feat_dict.keys())
    mat = np.column_stack([feat_dict[k] for k in names])
    return feat_dict, mat, names


def _safe_binary_auroc(err_vec: np.ndarray, score_vec: np.ndarray) -> float:
    e = np.asarray(err_vec, dtype=int)
    if len(e) == 0 or e.min() == e.max():
        return float("nan")
    return float(roc_auc_score(e, np.asarray(score_vec, dtype=float)))


def fit_medgate_probe(
    feat_dict: dict[str, np.ndarray],
    feat_mat: np.ndarray,
    err_vec: np.ndarray,
    cal_mask: np.ndarray,
    test_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train leakage-free MedGate risk probe on `cal_mask` (with OOF on cal) -> score `cal` & `test`."""
    n = len(err_vec)
    scores_all = np.copy(feat_dict["u_maxprob"])
    y_cal = err_vec[cal_mask].astype(int)

    if cal_mask.sum() >= 30 and y_cal.min() != y_cal.max():
        x_cal = feat_mat[cal_mask]
        # Out-of-fold risk scores on cal_mask so ScoreScaler/LTT calibration on cal is unbiased
        n_splits = min(5, int((y_cal == 1).sum()), int((y_cal == 0).sum()))
        if n_splits >= 2:
            oof = np.zeros(len(y_cal), dtype=np.float64)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            for tr, va in skf.split(x_cal, y_cal):
                sc = StandardScaler().fit(x_cal[tr])
                clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
                clf.fit(sc.transform(x_cal[tr]), y_cal[tr])
                oof[va] = clf.predict_proba(sc.transform(x_cal[va]))[:, 1]
            scores_all[cal_mask] = oof

        sc_full = StandardScaler().fit(x_cal)
        clf_full = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
        clf_full.fit(sc_full.transform(x_cal), y_cal)
        if test_mask.any():
            scores_all[test_mask] = clf_full.predict_proba(sc_full.transform(feat_mat[test_mask]))[:, 1]

    feature_aurocs = {
        k: {
            "cal": round(_safe_binary_auroc(err_vec[cal_mask], v[cal_mask]), 4),
            "test": round(_safe_binary_auroc(err_vec[test_mask], v[test_mask]), 4),
        }
        for k, v in feat_dict.items()
    }
    feature_aurocs["medgate_probe"] = {
        "cal_oof": round(_safe_binary_auroc(err_vec[cal_mask], scores_all[cal_mask]), 4),
        "test": round(_safe_binary_auroc(err_vec[test_mask], scores_all[test_mask]), 4),
    }
    return scores_all, feature_aurocs


def _round_metrics(m: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in m.items():
        if isinstance(v, float):
            out[k] = None if np.isnan(v) else round(v, 4)
        elif isinstance(v, list):
            out[k] = [None if (isinstance(x, float) and np.isnan(x)) else (round(x, 4) if isinstance(x, float) else x) for x in v]
        else:
            out[k] = v
    return out


def _compute_dataset_table(
    probs: np.ndarray,
    logits: np.ndarray,
    grades: np.ndarray,
    datasets: np.ndarray,
    image_ids: np.ndarray,
    ddr_is_primary: np.ndarray,
    val_cuts: Sequence[float],
    val_p_src: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    raw_preds = decode_probs_raw05(probs)
    ey_preds = apply_ey_thresholds(expected_grade(probs), val_cuts)

    masks: dict[str, np.ndarray] = {}
    if (datasets == "aptos2019").any():
        masks["aptos2019"] = datasets == "aptos2019"
    if (datasets == "eyepacs").any():
        masks["eyepacs"] = datasets == "eyepacs"
    if (datasets == "ddr").any():
        masks["ddr_primary"] = (datasets == "ddr") & ddr_is_primary
        masks["ddr_broader"] = datasets == "ddr"
    if (datasets == "idrid").any():
        masks["idrid_primary_n100"] = (datasets == "idrid") & np.array([iid not in IDRID_EXCLUSIONS for iid in image_ids])
        masks["idrid_all_n103"] = datasets == "idrid"

    table: dict[str, dict[str, Any]] = {}
    for name, m in masks.items():
        if not m.any():
            continue
        m_raw = _round_metrics(compute_dr_metrics(probs[m], grades[m], raw_preds[m], logits=logits[m]))
        q_ey = round(fast_qwk(grades[m], ey_preds[m]), 4)
        ref = JCROP_BENCHMARKS.get(name, {})
        deltas = {
            "delta_qwk_raw05_vs_jcrop": round(float(m_raw["qwk"]) - ref["qwk"], 4) if "qwk" in ref and m_raw["qwk"] is not None else None,
            "delta_qwk_val_ey_vs_jcrop": round(q_ey - ref["qwk"], 4) if "qwk" in ref else None,
            "delta_auroc_vs_jcrop": round(float(m_raw["mean_auroc"]) - ref["mean_auroc"], 4) if "mean_auroc" in ref and m_raw["mean_auroc"] is not None else None,
            "delta_ece_vs_jcrop": round(float(m_raw["ece"]) - ref["ece"], 4) if "ece" in ref and m_raw["ece"] is not None else None,
        }
        mapls_fields: dict[str, Any] = {}
        if val_p_src is not None and name in ("ddr_primary", "ddr_broader", "idrid_primary_n100", "idrid_all_n103"):
            q_post, q_hat, _ = adapt_mapls(probs[m], val_p_src, tau=200.0, pi0=None)
            pred_mapls = np.clip(np.rint(expected_grade(q_post)), 0, 4).astype(np.int64)
            m_mapls = _round_metrics(compute_dr_metrics(q_post, grades[m], pred_mapls))
            mapls_fields = {
                "mapls_tau200_qwk": m_mapls["qwk"],
                "mapls_tau200_ece": m_mapls["ece"],
                "mapls_tau200_mean_auroc": m_mapls["mean_auroc"],
                "delta_mapls_qwk_vs_jcrop": round(float(m_mapls["qwk"]) - ref["qwk"], 4) if "qwk" in ref and m_mapls["qwk"] is not None else None,
                "mapls_tau200_q_hat": [round(float(x), 4) for x in q_hat],
            }
        table[name] = {"n": int(m.sum()), "qwk_val_ey_opt": q_ey, **m_raw, **deltas, **mapls_fields}
    return table


def _run_ocp_audit(
    probs_raw: np.ndarray,
    logits_raw: np.ndarray,
    grades: np.ndarray,
    cal_mask: np.ndarray,
    test_mask: np.ndarray,
    target_cov: float = 0.90,
) -> dict[str, Any]:
    """Audit raw, temperature-scaled, and label-conditional OCP set size & coverage."""
    alpha = round(1.0 - target_cov, 6)
    cal_sc_raw = ocp_nonconformity_scores(probs_raw[cal_mask], grades[cal_mask])
    q_raw = conformal_quantile(cal_sc_raw, alpha)
    res_raw = evaluate_ocp(probs_raw[test_mask], grades[test_mask], q_raw)

    temp = fit_temperature_on_logits(logits_raw[cal_mask], grades[cal_mask])
    probs_ts, _ = decode_corn_logits(logits_raw / temp)
    cal_sc_ts = ocp_nonconformity_scores(probs_ts[cal_mask], grades[cal_mask])
    q_ts = conformal_quantile(cal_sc_ts, alpha)
    res_ts = evaluate_ocp(probs_ts[test_mask], grades[test_mask], q_ts)

    lc_base = evaluate_label_conditional_ocp(
        probs_raw[cal_mask], grades[cal_mask], probs_raw[test_mask], grades[test_mask],
        alpha=alpha, variant="label_cond_baseline",
    )
    lc_rps = evaluate_label_conditional_ocp(
        probs_raw[cal_mask], grades[cal_mask], probs_raw[test_mask], grades[test_mask],
        alpha=alpha, variant="label_cond_rps",
    )

    test_sc_raw = ocp_nonconformity_scores(probs_raw[test_mask], grades[test_mask])
    return {
        "target_coverage": target_cov,
        "val_temperature": temp,
        "cal_score_p85_p90_p95": [round(float(x), 4) for x in np.quantile(cal_sc_raw, [0.85, 0.90, 0.95])],
        "test_score_p85_p90_p95": [round(float(x), 4) for x in np.quantile(test_sc_raw, [0.85, 0.90, 0.95])],
        "raw_probs_ocp": {k: round(float(v), 4) for k, v in res_raw.items()},
        "temp_scaled_ocp": {k: round(float(v), 4) for k, v in res_ts.items()},
        "label_cond_baseline": {k: (None if np.isnan(v) else round(float(v), 4)) for k, v in lc_base.items()},
        "label_cond_rps": {k: (None if np.isnan(v) else round(float(v), 4)) for k, v in lc_rps.items()},
    }


def _run_three_regime_certification(
    ens_name: str,
    probs: np.ndarray,
    logits: np.ndarray,
    grades: np.ndarray,
    tiers: np.ndarray,
    datasets: np.ndarray,
    splits: np.ndarray,
    camera_family: np.ndarray,
    feat_dict: dict[str, np.ndarray],
    feat_mat: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate (a) zero-shot val->external, (b) pooled IID resplits, and (c) simulated local DDR recalibration."""
    cal_cfg = cfg["calibration"]
    grid = threshold_grid(float(cal_cfg["ltt"]["grid_start"]), float(cal_cfg["ltt"]["grid_step"]))
    preds = decode_probs_raw05(probs)
    err_defs = {
        "referable_error": ((probs[:, 2:].sum(axis=1) >= 0.5).astype(int) != (grades >= 2).astype(int)).astype(int),
        "severe_ordinal_error": (np.abs(preds - grades) > 1).astype(int),
    }

    val_mask = splits == "val"
    ext_mask = splits == "test"
    if not val_mask.any() or not ext_mask.any():
        rng = np.random.default_rng(int(cal_cfg["ltt"]["seed"]))
        perm = rng.permutation(len(grades))
        val_mask = np.zeros(len(grades), dtype=bool)
        val_mask[perm[: len(grades) // 2]] = True
        ext_mask = ~val_mask

    keep_m, excl_counts = filter_allowed_quality_tiers(tiers, tuple(cal_cfg["mondrian"]["allowed_tiers"]))

    # MedGate ensemble probe (trained strictly on val_mask for val->external; also OOF on val)
    medgate_reports: dict[str, Any] = {}
    probe_scores_by_err: dict[str, np.ndarray] = {}
    for err_name, err_vec in err_defs.items():
        sc_probe, feat_aucs = fit_medgate_probe(feat_dict, feat_mat, err_vec, val_mask, ext_mask)
        probe_scores_by_err[err_name] = sc_probe
        medgate_reports[err_name] = feat_aucs

    # --- Regime (a): Zero-shot val -> external transfer ---
    regime_a: dict[str, Any] = {"ltt": [], "mondrian_tier_transfer": []}
    for err_name, err_vec in err_defs.items():
        raw_sc = probe_scores_by_err[err_name]
        scaler_a = ScoreScaler(raw_sc[val_mask])
        s_cal_a, s_ext_a = scaler_a(raw_sc[val_mask]), scaler_a(raw_sc[ext_mask])
        for alpha in cal_cfg["ltt"]["alphas"]:
            for delta in cal_cfg["ltt"]["deltas"]:
                t_a = select_threshold(s_cal_a, err_vec[val_mask], float(alpha), float(delta), grid)
                res_a = apply_gate(s_ext_a, err_vec[ext_mask], t_a)
                regime_a["ltt"].append({"risk_type": err_name, "alpha": alpha, "delta": delta, **res_a})
                if float(alpha) == 0.10 and float(delta) == 0.10:
                    m_cal = val_mask & keep_m
                    m_ext = ext_mask & keep_m
                    if m_cal.any() and m_ext.any():
                        df_ma, sum_a = evaluate_marginal_vs_mondrian(
                            scaler_a(raw_sc[m_cal]), err_vec[m_cal], tiers[m_cal],
                            scaler_a(raw_sc[m_ext]), err_vec[m_ext], tiers[m_ext],
                            alpha=0.10, delta=0.10, grid=grid,
                            min_cal_per_group=int(cal_cfg["mondrian"]["min_cal_per_group"]),
                        )
                        regime_a["mondrian_tier_transfer"].append({
                            "risk_type": err_name,
                            **sum_a,
                            "excluded": excl_counts,
                            "cells": df_ma.to_dict(orient="records"),
                        })
    regime_a["ocp_audit_090"] = _run_ocp_audit(probs, logits, grades, val_mask, ext_mask, target_cov=0.90)

    # Shift-aware Certification: MAPLS (tau=200, pi_0=p_src) Weighted LTT (alpha=0.05 & 0.10) + Label-Conditional OCP@90
    p_src = np.clip(probs[val_mask].mean(axis=0), 1e-6, 1.0)
    p_src /= p_src.sum()
    ext_targets: dict[str, np.ndarray] = {"external_all": ext_mask}
    if (datasets == "ddr").any():
        ext_targets["ddr"] = datasets == "ddr"
    if (datasets == "idrid").any():
        ext_targets["idrid"] = datasets == "idrid"

    mapls_ltt_rows: list[dict[str, Any]] = []
    ocp_lc_by_target: dict[str, Any] = {}
    for t_key, tm in ext_targets.items():
        if not tm.any():
            continue
        ocp_lc_by_target[t_key] = {
            "label_cond_baseline": evaluate_label_conditional_ocp(probs[val_mask], grades[val_mask], probs[tm], grades[tm], alpha=0.10, variant="label_cond_baseline"),
            "label_cond_rps": evaluate_label_conditional_ocp(probs[val_mask], grades[val_mask], probs[tm], grades[tm], alpha=0.10, variant="label_cond_rps"),
        }
        _, w_hat_t = mapls_label_shift(probs[tm], p_src, tau=200.0, pi0=None)
        for err_name, err_vec in err_defs.items():
            for sig_k, sc_vec in (("u_maxprob", feat_dict["u_maxprob"]), ("medgate_probe", probe_scores_by_err[err_name])):
                sc_obj = ScoreScaler(sc_vec[val_mask])
                s_cal_t, s_tgt_t = sc_obj(sc_vec[val_mask]), sc_obj(sc_vec[tm])
                for alpha_w in (0.05, 0.10):
                    t_w, _, n_eff_w = calibrate_mapls_weighted_ltt(
                        s_cal_t, err_vec[val_mask], grades[val_mask], w_hat_t, alpha=alpha_w, delta=0.10, grid=grid
                    )
                    res_w = apply_gate(s_tgt_t, err_vec[tm], t_w)
                    mapls_ltt_rows.append({
                        "target": t_key,
                        "risk_type": err_name,
                        "signal": sig_k,
                        "alpha": alpha_w,
                        "delta": 0.10,
                        "n_eff_val": round(n_eff_w, 1),
                        **{k: (round(float(v), 4) if isinstance(v, float) and not np.isnan(v) else v) for k, v in res_w.items()},
                    })
    regime_a["mapls_tau200_weighted_ltt"] = mapls_ltt_rows
    regime_a["ocp_label_cond_090"] = ocp_lc_by_target

    # --- Regime (b): Pooled IID 200-resplit validity check ---
    regime_b: dict[str, Any] = {"ltt_validity": []}
    for err_name, err_vec in err_defs.items():
        sc_all = ScoreScaler(probe_scores_by_err[err_name])(probe_scores_by_err[err_name])
        for alpha in cal_cfg["ltt"]["alphas"]:
            for delta in cal_cfg["ltt"]["deltas"]:
                val_b = validity_check(
                    sc_all,
                    err_vec,
                    float(alpha),
                    float(delta),
                    grid,
                    n_resplits=int(cal_cfg["ltt"]["n_resplits"]),
                    seed=int(cal_cfg["ltt"]["seed"]),
                )
                regime_b["ltt_validity"].append({"risk_type": err_name, "alpha": alpha, "delta": delta, **val_b})

    # --- Regime (c): Simulated local-site recalibration inside DDR (50/50 split and n=200 split) ---
    regime_c: dict[str, Any] = {}
    ddr_mask = datasets == "ddr"
    if ddr_mask.sum() >= 60:
        ddr_idx = np.where(ddr_mask)[0]
        rng_c = np.random.default_rng(int(cal_cfg["ltt"]["seed"]))
        perm_c = rng_c.permutation(ddr_idx)
        for label, cal_n in (("ddr_split_50_50", len(perm_c) // 2), ("ddr_site_cal_200", min(200, len(perm_c) // 2))):
            c_idx, t_idx = perm_c[:cal_n], perm_c[cal_n:]
            c_mask_loc = np.zeros(len(grades), dtype=bool)
            t_mask_loc = np.zeros(len(grades), dtype=bool)
            c_mask_loc[c_idx] = True
            t_mask_loc[t_idx] = True

            loc_entry: dict[str, Any] = {"n_cal": int(len(c_idx)), "n_test": int(len(t_idx)), "ltt_alpha010": [], "mondrian_alpha010": []}
            for err_name, err_vec in err_defs.items():
                sc_loc, _ = fit_medgate_probe(feat_dict, feat_mat, err_vec, c_mask_loc, t_mask_loc)
                scaler_c = ScoreScaler(sc_loc[c_mask_loc])
                t_c = select_threshold(scaler_c(sc_loc[c_mask_loc]), err_vec[c_mask_loc], 0.10, 0.10, grid)
                res_c = apply_gate(scaler_c(sc_loc[t_mask_loc]), err_vec[t_mask_loc], t_c)
                loc_entry["ltt_alpha010"].append({"risk_type": err_name, **res_c})

                mc_loc = c_mask_loc & keep_m
                mt_loc = t_mask_loc & keep_m
                if mc_loc.any() and mt_loc.any():
                    cam_g = make_subgroup_keys(tiers, camera_family)
                    df_mc, sum_mc = evaluate_marginal_vs_mondrian(
                        scaler_c(sc_loc[mc_loc]), err_vec[mc_loc], cam_g[mc_loc],
                        scaler_c(sc_loc[mt_loc]), err_vec[mt_loc], cam_g[mt_loc],
                        alpha=0.10, delta=0.10, grid=grid,
                        min_cal_per_group=int(cal_cfg["mondrian"]["min_cal_per_group"]),
                    )
                    loc_entry["mondrian_alpha010"].append({"risk_type": err_name, **sum_mc, "n_cells": int(len(df_mc))})
            loc_entry["ocp_audit_090"] = _run_ocp_audit(probs, logits, grades, c_mask_loc, t_mask_loc, target_cov=0.90)
            regime_c[label] = loc_entry

    return {
        "ensemble": ens_name,
        "medgate_detection_auroc": medgate_reports,
        "regime_a_zeroshot_val_to_external": regime_a,
        "regime_b_pooled_iid_validity": regime_b,
        "regime_c_local_ddr_recalibration": regime_c,
    }


def evaluate_ensemble_and_certify(
    results_dir: str | Path,
    cfg: dict[str, Any],
    ablations: Sequence[str] = ("C1_convnext", "C3_convnext_gat"),
    seeds: Sequence[int] = (42, 123, 2026),
    suffixes: Sequence[str] = ("eval", "tta4"),
) -> dict[str, Path]:
    """Run 3-seed ensemble (`C1_ens3`, `C3_ens3`, `C5_ens3`/`C5_s42`) + blends + shift-aware certification."""
    res_dir = Path(results_dir)
    diag_dir = res_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())

    all_reports: dict[str, Any] = {"timestamp": ts, "jcrop_benchmarks": JCROP_BENCHMARKS, "views": {}}
    md_lines = ["# Multi-Seed Ensemble & Shift-Aware Certification Report", f"Generated: {ts} UTC", ""]

    def _find_available(ab_name: str, suffix: str) -> tuple[list[Path], list[int]]:
        found_p, found_s = [], []
        for sd in seeds:
            p = res_dir / f"{ab_name}_seed{sd}_{suffix}.npz"
            if p.exists():
                found_p.append(p)
                found_s.append(int(sd))
        return found_p, found_s

    def _stack_group(grp: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        probs_m = np.stack([d["probs"] for d in grp], axis=0)
        logits_m = np.stack([d["logits"] for d in grp], axis=0)
        embs_m = np.stack([d["embeddings"] for d in grp], axis=0) if all("embeddings" in d for d in grp) else None
        return probs_m, logits_m, embs_m

    for suffix in suffixes:
        # Check which individual ablations have full-seed results, plus optional partial/full C5
        full_groups: dict[str, list[dict[str, np.ndarray]]] = {}
        ref_candidate: dict[str, np.ndarray] | None = None
        for ab in dict.fromkeys([*ablations, "C1_convnext", "C3_convnext_gat"]):
            plist, slist = _find_available(ab, suffix)
            if len(plist) == len(seeds) and plist:
                grp = load_aligned_npz_group(plist)
                full_groups[ab] = grp
                if ref_candidate is None:
                    ref_candidate = grp[0]

        c5_ab = "C5_dinov2_coupled_gat"
        c5_paths, c5_seeds = _find_available(c5_ab, suffix)
        c5_grp: list[dict[str, np.ndarray]] | None = None
        if c5_paths:
            c5_grp = load_aligned_npz_group(c5_paths)
            if ref_candidate is None:
                ref_candidate = c5_grp[0]

        if ref_candidate is None:
            print(f"[ensemble] Skipping suffix={suffix!r} (no complete ablation or C5 .npz files)", flush=True)
            continue

        # Ensure cross-architecture alignment against first reference image_ids
        base_ids = ref_candidate["image_ids"].astype(str)

        def _align_to_base(grp: list[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
            aligned = []
            for d in grp:
                ids = d["image_ids"].astype(str)
                if not np.array_equal(base_ids, ids):
                    idx_map = {iid: i for i, iid in enumerate(ids)}
                    order = np.array([idx_map[iid] for iid in base_ids], dtype=np.int64)
                    d = {k: (v[order] if isinstance(v, np.ndarray) and v.shape[0] == len(ids) else v) for k, v in d.items()}
                aligned.append(d)
            return aligned

        for k in list(full_groups.keys()):
            full_groups[k] = _align_to_base(full_groups[k])
        if c5_grp is not None:
            c5_grp = _align_to_base(c5_grp)

        image_ids = ref_candidate["image_ids"].astype(str)
        grades = ref_candidate["grades"].astype(np.int64)
        tiers = ref_candidate["quality_tiers"].astype(str)
        datasets = ref_candidate["datasets"].astype(str)
        splits = ref_candidate["splits"].astype(str)
        ddr_is_primary = ref_candidate["ddr_is_primary"].astype(bool) if "ddr_is_primary" in ref_candidate else np.ones(len(grades), dtype=bool)
        camera_family = ref_candidate["camera_family"].astype(str) if "camera_family" in ref_candidate else np.array(["unknown"] * len(grades))
        val_mask = splits == "val"
        if not val_mask.any():
            val_mask = (datasets == "aptos2019") | (datasets == "eyepacs")

        # (name, m_probs, m_logits, m_embs, override_p_mean, override_l_mean)
        ens_specs: list[tuple[str, np.ndarray, np.ndarray, tuple[np.ndarray, ...], np.ndarray | None, np.ndarray | None]] = []

        stacked: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {
            ab: _stack_group(grp) for ab, grp in full_groups.items()
        }
        if "C1_convnext" in stacked:
            p, l, e = stacked["C1_convnext"]
            ens_specs.append(("C1_ens3", p, l, (e,) if e is not None else (), None, None))
        if "C3_convnext_gat" in stacked:
            p, l, e = stacked["C3_convnext_gat"]
            ens_specs.append(("C3_ens3", p, l, (e,) if e is not None else (), None, None))
        if "C1_convnext" in stacked and "C3_convnext_gat" in stacked:
            c1_p, c1_l, c1_e = stacked["C1_convnext"]
            c3_p, c3_l, c3_e = stacked["C3_convnext_gat"]
            ens_specs.append((
                "C1_C3_ens6_50_50",
                np.concatenate([c1_p, c3_p], axis=0),
                np.concatenate([c1_l, c3_l], axis=0),
                tuple(e for e in (c1_e, c3_e) if e is not None),
                None,
                None,
            ))

        if c5_grp is not None:
            c5_p, c5_l, c5_e = _stack_group(c5_grp)
            c5_label = f"C5_ens{len(c5_seeds)}" if len(c5_seeds) > 1 else f"C5_s{c5_seeds[0]}"
            ens_specs.append((c5_label, c5_p, c5_l, (c5_e,) if c5_e is not None else (), None, None))
            c5_p_mean = c5_p.mean(axis=0)
            c5_l_mean = c5_l.mean(axis=0)
            if "C3_convnext_gat" in stacked:
                c3_p, c3_l, c3_e = stacked["C3_convnext_gat"]
                ens_specs.append((
                    "C3_ens3_C5_50_50",
                    np.concatenate([c3_p, c5_p], axis=0),
                    np.concatenate([c3_l, c5_l], axis=0),
                    tuple(e for e in (c3_e, c5_e) if e is not None),
                    0.5 * c3_p.mean(axis=0) + 0.5 * c5_p_mean,
                    0.5 * c3_l.mean(axis=0) + 0.5 * c5_l_mean,
                ))
            if "C1_convnext" in stacked and "C3_convnext_gat" in stacked:
                c1_p, c1_l, c1_e = stacked["C1_convnext"]
                c3_p, c3_l, c3_e = stacked["C3_convnext_gat"]
                c13_p_mean = 0.5 * c1_p.mean(axis=0) + 0.5 * c3_p.mean(axis=0)
                c13_l_mean = 0.5 * c1_l.mean(axis=0) + 0.5 * c3_l.mean(axis=0)
                ens_specs.append((
                    "C1_C3_ens6_C5_50_50",
                    np.concatenate([c1_p, c3_p, c5_p], axis=0),
                    np.concatenate([c1_l, c3_l, c5_l], axis=0),
                    tuple(e for e in (c1_e, c3_e, c5_e) if e is not None),
                    0.5 * c13_p_mean + 0.5 * c5_p_mean,
                    0.5 * c13_l_mean + 0.5 * c5_l_mean,
                ))

        if not ens_specs:
            continue

        view_report: dict[str, Any] = {"models": {}}
        md_lines.append(f"## View Mode: `{suffix}`")
        md_lines.append("| Ensemble | Dataset | N | Raw 0.5 QWK (Δ) | Val-Opt E[y] (Δ) | MAPLS τ=200 QWK (Δ) | MeanAUROC (Δ) | ECE (Δ) |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

        for ens_name, m_probs, m_logits, m_embs, ov_p, ov_l in ens_specs:
            p_mean = ov_p.copy() if ov_p is not None else m_probs.mean(axis=0)
            p_mean = p_mean / np.clip(p_mean.sum(axis=1, keepdims=True), 1e-9, None)
            l_mean = ov_l.copy() if ov_l is not None else m_logits.mean(axis=0)
            preds_raw = decode_probs_raw05(p_mean)
            val_cuts = fit_ey_thresholds_qwk(expected_grade(p_mean)[val_mask], grades[val_mask])
            val_p_src = np.clip(p_mean[val_mask].mean(axis=0), 1e-6, 1.0)
            val_p_src = val_p_src / val_p_src.sum()

            # Save ensemble .npz
            ens_npz = res_dir / f"{ens_name}_{suffix}.npz"
            np.savez(
                ens_npz,
                image_ids=image_ids,
                logits=l_mean,
                probs=p_mean,
                preds=preds_raw,
                grades=grades,
                quality_tiers=tiers,
                datasets=datasets,
                splits=splits,
                ddr_is_primary=ddr_is_primary,
                camera_family=camera_family,
            )

            ds_tbl = _compute_dataset_table(p_mean, l_mean, grades, datasets, image_ids, ddr_is_primary, val_cuts, val_p_src=val_p_src)
            f_dict, f_mat, _ = compute_ensemble_uncertainty_features(m_probs, m_logits, m_embs)
            cert_res = _run_three_regime_certification(
                ens_name, p_mean, l_mean, grades, tiers, datasets, splits, camera_family, f_dict, f_mat, cfg
            )

            view_report["models"][ens_name] = {
                "val_cuts": val_cuts,
                "datasets": ds_tbl,
                "certification": cert_res,
            }

            for ds_k, dv in ds_tbl.items():
                dq_raw = f"{dv['delta_qwk_raw05_vs_jcrop']:+.4f}" if dv["delta_qwk_raw05_vs_jcrop"] is not None else "—"
                dq_ey = f"{dv['delta_qwk_val_ey_vs_jcrop']:+.4f}" if dv["delta_qwk_val_ey_vs_jcrop"] is not None else "—"
                mp_q = f"{dv['mapls_tau200_qwk']} ({dv['delta_mapls_qwk_vs_jcrop']:+.4f})" if "mapls_tau200_qwk" in dv and dv["delta_mapls_qwk_vs_jcrop"] is not None else "—"
                da = f"{dv['delta_auroc_vs_jcrop']:+.4f}" if dv["delta_auroc_vs_jcrop"] is not None else "—"
                de = f"{dv['delta_ece_vs_jcrop']:+.4f}" if dv["delta_ece_vs_jcrop"] is not None else "—"
                md_lines.append(
                    f"| {ens_name} | {ds_k} | {dv['n']} | {dv['qwk']} ({dq_raw}) | {dv['qwk_val_ey_opt']} ({dq_ey}) | {mp_q} | {dv['mean_auroc']} ({da}) | {dv['ece']} ({de}) |"
                )

        md_lines.append("")
        md_lines.append(f"### MedGate, Shift-Aware LTT & OCP Certification (`{suffix}`)")
        for ens_name, m_res in view_report["models"].items():
            c = m_res["certification"]
            mg_ref = c["medgate_detection_auroc"]["referable_error"]
            reg_a = c["regime_a_zeroshot_val_to_external"]
            ocp_a = reg_a["ocp_audit_090"]
            lc_b = ocp_a["label_cond_baseline"]
            lc_r = ocp_a["label_cond_rps"]
            md_lines.append(
                f"- **{ens_name}** | MedGate Referable-Err Test AUROC: probe=`{mg_ref['medgate_probe']['test']}`, "
                f"maxprob=`{mg_ref['u_maxprob']['test']}`, MI=`{mg_ref['u_mi']['test']}`, E[y]_std=`{mg_ref['u_ey_std']['test']}`"
            )
            md_lines.append(
                f"  - Regime (a) Val->Ext OCP@90%: raw cov=`{ocp_a['raw_probs_ocp']['coverage']}` size=`{ocp_a['raw_probs_ocp']['avg_set_size']}` | "
                f"LabelCond-Base cov=`{lc_b['coverage']}` size=`{lc_b['avg_set_size']}` (worst={lc_b['worst_class_coverage']}) | "
                f"LabelCond-RPS cov=`{lc_r['coverage']}` size=`{lc_r['avg_set_size']}` (worst={lc_r['worst_class_coverage']})"
            )
            for wl in reg_a.get("mapls_tau200_weighted_ltt", []):
                if wl["signal"] == "medgate_probe" and wl["risk_type"] == "referable_error" and wl["target"] in ("ddr", "idrid", "external_all"):
                    md_lines.append(
                        f"  - MAPLS(τ=200)-LTT (`{wl['target']}`, α={wl['alpha']:.2f}, medgate): cov=`{wl['coverage']}` risk=`{wl['risk']}` (n_eff={wl['n_eff_val']})"
                    )
            if "ddr_split_50_50" in c["regime_c_local_ddr_recalibration"]:
                rc = c["regime_c_local_ddr_recalibration"]["ddr_split_50_50"]
                ocp_c = rc["ocp_audit_090"]
                ltt_c0 = rc["ltt_alpha010"][0]
                md_lines.append(
                    f"  - Regime (c) Local DDR 50/50 LTT(ref, α=0.10): cov=`{ltt_c0['coverage']:.3f}` risk=`{ltt_c0['risk']:.3f}` | "
                    f"OCP@90%: raw cov=`{ocp_c['raw_probs_ocp']['coverage']}` size=`{ocp_c['raw_probs_ocp']['avg_set_size']}` | "
                    f"T-scaled cov=`{ocp_c['temp_scaled_ocp']['coverage']}` size=`{ocp_c['temp_scaled_ocp']['avg_set_size']}`"
                )
        md_lines.append("")
        all_reports["views"][suffix] = view_report

    md_p = diag_dir / f"ensemble_report_{ts}.md"
    json_p = diag_dir / f"ensemble_report_{ts}.json"
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    json_p.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print(f"[ensemble] Saved report -> {md_p} & {json_p}", flush=True)
    return {"ensemble_md": md_p, "ensemble_json": json_p}
