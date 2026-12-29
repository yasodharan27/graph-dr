"""5-Fold CV OOF aggregation, external ensemble certification, frozen Messidor-2 bundle, and paired significance."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t, ttest_rel, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from graph_dr.certification.label_shift import adapt_mapls, mapls_label_shift
from graph_dr.certification.ltt_gate import (
    ScoreScaler,
    apply_gate,
    calibrate_mapls_weighted_ltt,
    threshold_grid,
)
from graph_dr.certification.ordinal_cp import (
    baseline_scores_all_classes,
    conformal_quantile,
    evaluate_label_conditional_ocp,
    rps_scores_all_classes,
)
from graph_dr.data.kfold import build_kfold5_splits
from graph_dr.ensemble_eval import (
    IDRID_EXCLUSIONS,
    JCROP_BENCHMARKS,
    apply_ey_thresholds,
    compute_ensemble_uncertainty_features,
    decode_probs_raw05,
    expected_grade,
    fast_qwk,
    fit_ey_thresholds_qwk,
    probs_to_cum_probs,
)
from graph_dr.eval.metrics import compute_dr_metrics
from graph_dr.eval.stats import paired_cluster_metric_bootstrap
from graph_dr.eval_runner import infer_and_save_npz
from graph_dr.frontend.preprocess import ShardFrameReader
from graph_dr.ops.colab_runner import GraphDRPaths, get_paths, load_configs
from graph_dr.ops.manifests import assert_no_quarantined
from graph_dr.train import build_kfold_jobs, load_graph_lookup, run_kfold_train_queue


def _fast_binary_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    return float((ranks[y_bin == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fast_mean_cut_auroc(y_true: np.ndarray, probs: np.ndarray, _preds: np.ndarray) -> float:
    aucs = []
    for k in range(1, probs.shape[1]):
        yb = (y_true >= k).astype(np.int64)
        p_ge = probs[:, k:].sum(axis=1)
        val = _fast_binary_auroc(yb, p_ge)
        if not np.isnan(val):
            aucs.append(val)
    return float(np.mean(aucs)) if aucs else float("nan")


def _fast_qwk_metric(y_true: np.ndarray, _probs: np.ndarray, preds: np.ndarray) -> float:
    return fast_qwk(y_true, preds)


def _fast_ece_metric(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    corr = (preds == y_true).astype(np.float64)
    bins = np.clip((conf * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
    conf_sum = np.bincount(bins, weights=conf, minlength=n_bins)
    corr_sum = np.bincount(bins, weights=corr, minlength=n_bins)
    n = float(len(y_true))
    if n == 0.0:
        return 0.0
    nz = counts > 0
    return float(np.sum(np.abs(corr_sum[nz] - conf_sum[nz])) / n)


def _load_npz(p: Path) -> dict[str, np.ndarray]:
    raw = np.load(p, allow_pickle=True)
    d = {k: raw[k] for k in raw.files}
    assert_no_quarantined(pd.DataFrame({"dataset": d["datasets"].astype(str)}), context=f"kfold_eval:{p.name}")
    return d


def _align_to_ids(d: dict[str, np.ndarray], base_ids: np.ndarray) -> dict[str, np.ndarray]:
    ids = d["image_ids"].astype(str)
    if np.array_equal(base_ids, ids):
        return d
    idx_map = {iid: i for i, iid in enumerate(ids)}
    order = np.array([idx_map[iid] for iid in base_ids], dtype=np.int64)
    n = len(ids)
    return {k: (v[order] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n else v) for k, v in d.items()}


def _fold_summary_stats(vals: list[float]) -> dict[str, float | None]:
    clean = [float(v) for v in vals if v is not None and not np.isnan(v)]
    if not clean:
        return {"mean": None, "std": None, "ci95_low": None, "ci95_high": None, "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) >= 2:
        sd = float(arr.std(ddof=1))
        half = float(student_t.ppf(0.975, df=len(arr) - 1) * sd / np.sqrt(len(arr)))
        return {
            "mean": round(mean, 4),
            "std": round(sd, 4),
            "ci95_low": round(mean - half, 4),
            "ci95_high": round(mean + half, 4),
            "n": len(clean),
        }
    return {"mean": round(mean, 4), "std": 0.0, "ci95_low": round(mean, 4), "ci95_high": round(mean, 4), "n": 1}


def _round_dict(m: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in m.items():
        if isinstance(v, float):
            out[k] = None if np.isnan(v) else round(v, 4)
        elif isinstance(v, list):
            out[k] = [None if (isinstance(x, float) and np.isnan(x)) else (round(x, 4) if isinstance(x, float) else x) for x in v]
        else:
            out[k] = v
    return out


def _single_model_signals(probs: np.ndarray, alt_probs_b: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], list[str]]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    u_maxprob = 1.0 - p.max(axis=1)
    u_entropy = -np.sum(p * np.log(p), axis=1)
    cum_p = probs_to_cum_probs(p)
    u_boundary = 1.0 - 2.0 * np.min(np.abs(cum_p - 0.5), axis=1)
    sigs: dict[str, np.ndarray] = {
        "u_maxprob": u_maxprob,
        "u_entropy": u_entropy,
        "u_boundary_prox": u_boundary,
    }
    if alt_probs_b is not None:
        pb = np.clip(np.asarray(alt_probs_b, dtype=np.float64), 1e-7, 1.0)
        ey_a, ey_b = expected_grade(p), expected_grade(pb)
        sigs["u_ey_std_inter"] = np.abs(ey_a - ey_b) * 0.5
        m_p = 0.5 * (p + pb)
        sigs["u_jsd_inter"] = 0.5 * (
            np.sum(p * (np.log(p) - np.log(m_p)), axis=1) + np.sum(pb * (np.log(pb) - np.log(m_p)), axis=1)
        )
    return sigs, list(sigs.keys())


def _fit_oof_medgate_probe(
    oof_sigs: dict[str, np.ndarray],
    ext_sigs: dict[str, np.ndarray],
    feat_names: list[str],
    err_oof: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    x_oof = np.column_stack([oof_sigs[k] for k in feat_names])
    x_ext = np.column_stack([ext_sigs[k] for k in feat_names])
    y_cal = np.asarray(err_oof, dtype=np.int64)

    s_oof = np.copy(oof_sigs["u_maxprob"])
    s_ext = np.copy(ext_sigs["u_maxprob"])
    meta: dict[str, Any] = {"feature_names": feat_names, "fitted": False}

    if len(y_cal) >= 20 and y_cal.min() != y_cal.max():
        n_splits = min(5, int((y_cal == 1).sum()), int((y_cal == 0).sum()))
        if n_splits >= 2:
            oof_scores = np.zeros(len(y_cal), dtype=np.float64)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            for tr, va in skf.split(x_oof, y_cal):
                sc = StandardScaler().fit(x_oof[tr])
                clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(sc.transform(x_oof[tr]), y_cal[tr])
                oof_scores[va] = clf.predict_proba(sc.transform(x_oof[va]))[:, 1]
            s_oof = oof_scores

        sc_full = StandardScaler().fit(x_oof)
        clf_full = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(sc_full.transform(x_oof), y_cal)
        s_ext = clf_full.predict_proba(sc_full.transform(x_ext))[:, 1]
        meta = {
            "feature_names": feat_names,
            "fitted": True,
            "scaler_mean": [float(x) for x in sc_full.mean_],
            "scaler_scale": [float(x) for x in sc_full.scale_],
            "coef": [float(x) for x in clf_full.coef_.ravel()],
            "intercept": float(clf_full.intercept_.ravel()[0]),
        }

    return s_oof, s_ext, meta


def _compute_dataset_metrics_with_ref_auroc(probs: np.ndarray, grades: np.ndarray, preds: np.ndarray, logits: np.ndarray | None = None) -> dict[str, Any]:
    m = _round_dict(compute_dr_metrics(probs, grades, preds, logits=logits))
    y_ref = (grades >= 2).astype(np.int64)
    p_ref = probs[:, 2:].sum(axis=1)
    ref_auc = _fast_binary_auroc(y_ref, p_ref)
    m["referable_auroc"] = None if np.isnan(ref_auc) else round(ref_auc, 4)
    return m


def evaluate_kfold_inference(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    ablations: Sequence[str] | None = None,
    folds: Sequence[int] | None = None,
    run_tta: bool = True,
    kfold_splits_path: str | Path | None = None,
    use_stub: bool = False,
) -> list[Path]:
    """Run frozen `infer_and_save_npz` for completed K-fold checkpoints missing `.npz` files."""
    exp = cfg["experiments"]
    jobs = build_kfold_jobs(cfg, ablation_allowlist=list(ablations) if ablations else None, fold_allowlist=list(folds) if folds else None)
    preds_dir = Path(paths.results) / "kfold5" / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    splits_p = Path(kfold_splits_path) if kfold_splits_path else (Path(paths.manifests) / exp.get("kfold_splits_filename", "kfold5_splits.parquet"))

    need_graphs = any(exp["ablations"][j["ablation"]]["use_graph"] for j in jobs)
    shared_graphs = load_graph_lookup(paths.graph_cache, local_graph_dir=str(Path(paths.local_root) / "local_graphs")) if need_graphs else {}
    shared_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2)
    saved: list[Path] = []
    try:
        for j in jobs:
            ab, k, sd = j["ablation"], int(j["fold_id"]), int(j["seed"])
            ckpt_p = Path(paths.drive_root) / "checkpoints_kfold5" / ab / f"fold_{k}" / "best.pt"
            if not ckpt_p.exists():
                print(f"[kfold_eval] Skipping {ab} fold={k} (no best.pt yet)", flush=True)
                continue

            eval_p = preds_dir / f"{ab}_fold{k}_eval.npz"
            if not eval_p.exists():
                eval_p = infer_and_save_npz(
                    cfg, paths, ab, sd,
                    use_stub=use_stub,
                    graph_lookup=shared_graphs,
                    shard_reader=shared_reader,
                    graph_norm_stats=None,  # computed per-fold from fold train != k
                    tta_views=1,
                    fold_id=k,
                    kfold_splits_path=splits_p,
                )
            saved.append(eval_p)

            if run_tta and exp["ablations"][ab]["use_semantic"]:
                tta_p = preds_dir / f"{ab}_fold{k}_tta4.npz"
                if not tta_p.exists():
                    tta_p = infer_and_save_npz(
                        cfg, paths, ab, sd,
                        use_stub=use_stub,
                        graph_lookup=shared_graphs,
                        shard_reader=shared_reader,
                        graph_norm_stats=None,
                        tta_views=4,
                        fold_id=k,
                        kfold_splits_path=splits_p,
                    )
                saved.append(tta_p)
    finally:
        shared_reader.close()
    return saved


def evaluate_kfold5_and_certify(
    paths: GraphDRPaths,
    cfg: dict[str, Any],
    ablations: Sequence[str] = ("C5_dinov2_coupled_gat", "C1_convnext"),
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    suffixes: Sequence[str] = ("eval", "tta4"),
    n_boot: int = 1000,
    kfold_splits_path: str | Path | None = None,
) -> dict[str, Path]:
    """Aggregate 5-fold CV OOF & external ensembles, fit zero-label certification bundle, and run paired tests."""
    exp = cfg["experiments"]
    cal_cfg = cfg["calibration"]
    kfold_res_dir = Path(paths.results) / "kfold5"
    preds_dir = kfold_res_dir / "preds"
    kfold_res_dir.mkdir(parents=True, exist_ok=True)
    splits_p = Path(kfold_splits_path) if kfold_splits_path else (Path(paths.manifests) / exp.get("kfold_splits_filename", "kfold5_splits.parquet"))
    splits_df = pd.read_parquet(splits_p) if splits_p.exists() else None

    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    report: dict[str, Any] = {
        "timestamp": ts,
        "folds_requested": list(folds),
        "jcrop_benchmarks": JCROP_BENCHMARKS,
        "views": {},
    }
    bundle_json: dict[str, Any] = {
        "timestamp": ts,
        "source_splits_path": str(splits_p),
        "mapls_tau": 200.0,
        "mapls_pi0": "p_src",
        "models": {},
    }
    bundle_npz: dict[str, np.ndarray] = {}
    md_lines = [
        "# 5-Fold Patient-Grouped CV Report (`APTOS2019 + EyePACS OOF` & External `DDR / IDRiD`)",
        f"Generated: {ts} UTC | Bootstrap draws: `n={n_boot}` (patient-clustered on OOF)",
        "",
    ]

    for suffix in suffixes:
        loaded_by_ab: dict[str, dict[int, dict[str, np.ndarray]]] = {}
        for ab in ablations:
            fmap: dict[int, dict[str, np.ndarray]] = {}
            for k in folds:
                p = preds_dir / f"{ab}_fold{int(k)}_{suffix}.npz"
                if p.exists():
                    fmap[int(k)] = _load_npz(p)
            if fmap:
                loaded_by_ab[ab] = fmap

        if not loaded_by_ab:
            print(f"[kfold_eval] Skipping suffix={suffix!r} (no fold .npz files found)", flush=True)
            continue

        view_out: dict[str, Any] = {"models": {}, "paired_significance": {}}
        md_lines.append(f"## View Mode: `{suffix}`")

        oof_store: dict[str, dict[str, np.ndarray]] = {}
        ext_store: dict[str, dict[str, Any]] = {}
        fold_metrics_store: dict[str, list[dict[str, Any]]] = {}

        # Process each individual ablation (C5, C1, ...)
        for ab, fmap in loaded_by_ab.items():
            ens_name = f"{ab.split('_')[0]}_kfold5"  # C5_kfold5, C1_kfold5
            per_fold_rows: list[dict[str, Any]] = []
            oof_parts: dict[str, list[np.ndarray]] = {
                "image_ids": [], "probs": [], "logits": [], "grades": [], "datasets": [], "patient_groups": [], "folds": []
            }

            ext_base_ids: np.ndarray | None = None
            ext_ref: dict[str, np.ndarray] | None = None
            ext_m_probs: list[np.ndarray] = []
            ext_m_logits: list[np.ndarray] = []
            ext_m_embs: list[np.ndarray] = []

            for k in sorted(fmap.keys()):
                d = fmap[k]
                ds_arr = d["datasets"].astype(str)
                sp_arr = d["splits"].astype(str)
                iids = d["image_ids"].astype(str)
                probs = np.asarray(d["probs"], dtype=np.float64)
                logits = np.asarray(d["logits"], dtype=np.float64)
                preds = np.asarray(d["preds"], dtype=np.int64)
                grades = np.asarray(d["grades"], dtype=np.int64)
                ddr_prim = d["ddr_is_primary"].astype(bool) if "ddr_is_primary" in d else np.ones(len(grades), dtype=bool)
                pgs = d["patient_groups"].astype(str) if "patient_groups" in d else iids

                # Val slice for fold k
                val_m = sp_arr == "val"
                ap_m = val_m & (ds_arr == "aptos2019")
                ep_m = val_m & (ds_arr == "eyepacs")
                ap_qwk = fast_qwk(grades[ap_m], preds[ap_m]) if ap_m.any() else float("nan")
                ep_qwk = fast_qwk(grades[ep_m], preds[ep_m]) if ep_m.any() else float("nan")
                valid_vals = [q for q in (ap_qwk, ep_qwk) if not np.isnan(q)]
                mean_val_qwk = float(np.mean(valid_vals)) if valid_vals else float("nan")

                oof_parts["image_ids"].append(iids[val_m])
                oof_parts["probs"].append(probs[val_m])
                oof_parts["logits"].append(logits[val_m])
                oof_parts["grades"].append(grades[val_m])
                oof_parts["datasets"].append(ds_arr[val_m])
                oof_parts["patient_groups"].append(pgs[val_m])
                oof_parts["folds"].append(np.full(int(val_m.sum()), k, dtype=np.int64))

                # External slice metrics for fold k
                ext_m = sp_arr == "test"
                ddr_pm = ext_m & (ds_arr == "ddr") & ddr_prim
                id_pm = ext_m & (ds_arr == "idrid") & np.array([iid not in IDRID_EXCLUSIONS for iid in iids])
                ddr_m = _round_dict(compute_dr_metrics(probs[ddr_pm], grades[ddr_pm], preds[ddr_pm])) if ddr_pm.any() else {}
                id_m = _round_dict(compute_dr_metrics(probs[id_pm], grades[id_pm], preds[id_pm])) if id_pm.any() else {}

                per_fold_rows.append({
                    "fold": k,
                    "n_val": int(val_m.sum()),
                    "aptos_val_qwk": None if np.isnan(ap_qwk) else round(ap_qwk, 4),
                    "eyepacs_val_qwk": None if np.isnan(ep_qwk) else round(ep_qwk, 4),
                    "mean_val_qwk": None if np.isnan(mean_val_qwk) else round(mean_val_qwk, 4),
                    "ddr_primary_qwk": ddr_m.get("qwk"),
                    "ddr_primary_auroc": ddr_m.get("mean_auroc"),
                    "ddr_primary_ece": ddr_m.get("ece"),
                    "idrid_primary_qwk": id_m.get("qwk"),
                    "idrid_primary_auroc": id_m.get("mean_auroc"),
                    "idrid_primary_ece": id_m.get("ece"),
                })

                # Collect external predictions aligned across folds
                if ext_m.any():
                    ext_sub = {kk: (vv[ext_m] if isinstance(vv, np.ndarray) and vv.ndim >= 1 and vv.shape[0] == len(iids) else vv) for kk, vv in d.items()}
                    if ext_base_ids is None:
                        ext_base_ids = ext_sub["image_ids"].astype(str)
                        ext_ref = ext_sub
                    else:
                        ext_sub = _align_to_ids(ext_sub, ext_base_ids)
                    ext_m_probs.append(np.asarray(ext_sub["probs"], dtype=np.float64))
                    ext_m_logits.append(np.asarray(ext_sub["logits"], dtype=np.float64))
                    if "embeddings" in ext_sub:
                        ext_m_embs.append(np.asarray(ext_sub["embeddings"], dtype=np.float64))

            # Stitch OOF and assert 0 duplicate IDs (+ 100% coverage when all n_folds are present)
            n_total_folds = int(exp.get("n_folds", 5))
            oof_ids = np.concatenate(oof_parts["image_ids"])
            if len(oof_ids) != len(set(oof_ids.tolist())):
                raise AssertionError(f"Duplicate OOF image_ids stitched for {ab}!")
            if splits_df is not None and len(fmap) == n_total_folds:
                exp_ids = set(splits_df["image_id"].astype(str))
                got_ids = set(oof_ids.tolist())
                if got_ids != exp_ids:
                    raise AssertionError(
                        f"OOF coverage mismatch for {ab}: missing={len(exp_ids - got_ids)}, extra={len(got_ids - exp_ids)}"
                    )

            # Deterministic sort by image_id for OOF alignment across ablations
            order_oof = np.argsort(oof_ids, kind="mergesort")
            oof_dict = {
                "image_ids": oof_ids[order_oof],
                "probs": np.concatenate(oof_parts["probs"], axis=0)[order_oof],
                "logits": np.concatenate(oof_parts["logits"], axis=0)[order_oof],
                "grades": np.concatenate(oof_parts["grades"], axis=0)[order_oof],
                "datasets": np.concatenate(oof_parts["datasets"], axis=0)[order_oof],
                "patient_groups": np.concatenate(oof_parts["patient_groups"], axis=0)[order_oof],
                "folds": np.concatenate(oof_parts["folds"], axis=0)[order_oof],
            }
            oof_store[ens_name] = oof_dict
            fold_metrics_store[ens_name] = per_fold_rows

            if ext_ref is not None:
                m_p = np.stack(ext_m_probs, axis=0)
                m_l = np.stack(ext_m_logits, axis=0)
                m_e = np.stack(ext_m_embs, axis=0) if len(ext_m_embs) == len(ext_m_probs) else None
                ext_store[ens_name] = {
                    "ref": ext_ref,
                    "member_probs": m_p,
                    "member_logits": m_l,
                    "member_embs": m_e,
                    "p_mean": m_p.mean(axis=0) / np.clip(m_p.mean(axis=0).sum(axis=1, keepdims=True), 1e-9, None),
                    "l_mean": m_l.mean(axis=0),
                }

        # Paired 50/50 blend (C1_C5_kfold5) when both C5_kfold5 and C1_kfold5 exist
        if "C5_kfold5" in oof_store and "C1_kfold5" in oof_store:
            c5_o = oof_store["C5_kfold5"]
            c1_o = oof_store["C1_kfold5"]
            if np.array_equal(c5_o["image_ids"], c1_o["image_ids"]):
                p_blend_oof = 0.5 * (c5_o["probs"] + c1_o["probs"])
                p_blend_oof /= np.clip(p_blend_oof.sum(axis=1, keepdims=True), 1e-9, None)
                oof_store["C1_C5_kfold5"] = {
                    **c5_o,
                    "probs": p_blend_oof,
                    "logits": 0.5 * (c5_o["logits"] + c1_o["logits"]),
                    "alt_c1_probs": c1_o["probs"],
                    "alt_c5_probs": c5_o["probs"],
                }
            if "C5_kfold5" in ext_store and "C1_kfold5" in ext_store:
                c5_e, c1_e = ext_store["C5_kfold5"], ext_store["C1_kfold5"]
                ref5 = c5_e["ref"]
                p_blend_ext = 0.5 * (c5_e["p_mean"] + c1_e["p_mean"])
                p_blend_ext /= np.clip(p_blend_ext.sum(axis=1, keepdims=True), 1e-9, None)
                ext_store["C1_C5_kfold5"] = {
                    "ref": ref5,
                    "member_probs": np.concatenate([c5_e["member_probs"], c1_e["member_probs"]], axis=0),
                    "member_logits": np.concatenate([c5_e["member_logits"], c1_e["member_logits"]], axis=0),
                    "member_embs": None,
                    "p_mean": p_blend_ext,
                    "l_mean": 0.5 * (c5_e["l_mean"] + c1_e["l_mean"]),
                    "alt_c1_probs": c1_e["p_mean"],
                    "alt_c5_probs": c5_e["p_mean"],
                }

        # Summarize each ensemble (OOF + external + zero-label OOF certification)
        grid = threshold_grid(float(cal_cfg["ltt"]["grid_start"]), float(cal_cfg["ltt"]["grid_step"]))
        for ens_name, oof_d in oof_store.items():
            p_oof, l_oof, y_oof = oof_d["probs"], oof_d["logits"], oof_d["grades"]
            ds_oof = oof_d["datasets"]
            preds_oof = decode_probs_raw05(p_oof)

            # Full OOF metrics
            oof_metrics: dict[str, Any] = {}
            for tag, m in (
                ("aptos2019", ds_oof == "aptos2019"),
                ("eyepacs", ds_oof == "eyepacs"),
                ("combined_oof", np.ones(len(y_oof), dtype=bool)),
            ):
                if m.any():
                    oof_metrics[tag] = {"n": int(m.sum()), **_compute_dataset_metrics_with_ref_auroc(p_oof[m], y_oof[m], preds_oof[m], l_oof[m])}

            # Fit calibration parameters STRICTLY on OOF pool (zero target labels)
            oof_cuts = fit_ey_thresholds_qwk(expected_grade(p_oof), y_oof)
            p_src = np.clip(p_oof.mean(axis=0), 1e-6, 1.0)
            p_src /= p_src.sum()

            # Fold summary stats
            fold_rows = fold_metrics_store.get(ens_name, [])
            fold_summary = {}
            if fold_rows:
                for col in ("aptos_val_qwk", "eyepacs_val_qwk", "mean_val_qwk", "ddr_primary_qwk", "ddr_primary_auroc", "ddr_primary_ece", "idrid_primary_qwk", "idrid_primary_auroc", "idrid_primary_ece"):
                    fold_summary[col] = _fold_summary_stats([r[col] for r in fold_rows if r.get(col) is not None])

            # External metrics & Certification
            ext_summary: dict[str, Any] = {}
            cert_summary: dict[str, Any] = {}
            b_entry: dict[str, Any] = {
                "val_cuts": oof_cuts,
                "p_src": [float(x) for x in p_src],
                "ocp_label_cond_q_by_c": {},
                "medgate": {},
            }

            # Precompute Label-Conditional OCP per-class quantiles strictly on OOF for alpha in {0.10, 0.05}
            for var_tag, sfn in (("label_cond_baseline", baseline_scores_all_classes), ("label_cond_rps", rps_scores_all_classes)):
                sc_oof_mat = sfn(p_oof)
                sc_oof_true = sc_oof_mat[np.arange(len(y_oof)), y_oof]
                b_entry["ocp_label_cond_q_by_c"][var_tag] = {
                    f"alpha_{a:.2f}": [
                        float(conformal_quantile(sc_oof_true[y_oof == c], a)) if (y_oof == c).any() else 1.0
                        for c in range(5)
                    ]
                    for a in (0.10, 0.05)
                }

            if ens_name in ext_store:
                ed = ext_store[ens_name]
                ref = ed["ref"]
                p_ext, l_ext = ed["p_mean"], ed["l_mean"]
                y_ext = np.asarray(ref["grades"], dtype=np.int64)
                ds_ext = ref["datasets"].astype(str)
                iids_ext = ref["image_ids"].astype(str)
                ddr_prim_ext = ref["ddr_is_primary"].astype(bool) if "ddr_is_primary" in ref else np.ones(len(y_ext), dtype=bool)

                ext_masks = {
                    "ddr_primary": (ds_ext == "ddr") & ddr_prim_ext,
                    "ddr_broader": ds_ext == "ddr",
                    "idrid_primary_n100": (ds_ext == "idrid") & np.array([iid not in IDRID_EXCLUSIONS for iid in iids_ext]),
                    "idrid_all_n103": ds_ext == "idrid",
                }
                preds_ext_raw = decode_probs_raw05(p_ext)
                preds_ext_ey = apply_ey_thresholds(expected_grade(p_ext), oof_cuts)

                for t_name, tm in ext_masks.items():
                    if not tm.any():
                        continue
                    m_raw = _compute_dataset_metrics_with_ref_auroc(p_ext[tm], y_ext[tm], preds_ext_raw[tm], l_ext[tm])
                    q_ey = round(fast_qwk(y_ext[tm], preds_ext_ey[tm]), 4)
                    q_post, _, _ = adapt_mapls(p_ext[tm], p_src, tau=200.0, pi0=None)
                    pred_mapls = np.clip(np.rint(expected_grade(q_post)), 0, 4).astype(np.int64)
                    m_mapls = _compute_dataset_metrics_with_ref_auroc(q_post, y_ext[tm], pred_mapls)
                    jref = JCROP_BENCHMARKS.get(t_name, {})
                    ext_summary[t_name] = {
                        "n": int(tm.sum()),
                        **m_raw,
                        "qwk_oof_ey_cuts": q_ey,
                        "mapls_tau200_qwk": m_mapls["qwk"],
                        "mapls_tau200_ece": m_mapls["ece"],
                        "mapls_tau200_mean_auroc": m_mapls["mean_auroc"],
                        "delta_mapls_qwk_vs_jcrop": round(float(m_mapls["qwk"]) - jref["qwk"], 4) if "qwk" in jref and m_mapls["qwk"] is not None else None,
                    }

                # MedGate & Shift-Aware Certification (OOF -> DDR & IDRiD)
                alt_oof = oof_d.get("alt_c5_probs") if "alt_c5_probs" in oof_d else None
                alt_ext = ed.get("alt_c5_probs") if "alt_c5_probs" in ed else None
                oof_sigs, sig_names = _single_model_signals(p_oof, alt_probs_b=alt_oof)
                ext_sigs, _ = _single_model_signals(p_ext, alt_probs_b=alt_ext)

                # Cross-fold disagreement signals on external images
                xfold_dict, _, _ = compute_ensemble_uncertainty_features(
                    ed["member_probs"], ed["member_logits"], (ed["member_embs"],) if ed["member_embs"] is not None else ()
                )

                err_oof_defs = {
                    "referable_error": ((p_oof[:, 2:].sum(axis=1) >= 0.5).astype(int) != (y_oof >= 2).astype(int)).astype(int),
                    "severe_ordinal_error": (np.abs(preds_oof - y_oof) > 1).astype(int),
                }
                err_ext_defs = {
                    "referable_error": ((p_ext[:, 2:].sum(axis=1) >= 0.5).astype(int) != (y_ext >= 2).astype(int)).astype(int),
                    "severe_ordinal_error": (np.abs(preds_ext_raw - y_ext) > 1).astype(int),
                }

                probe_oof_map: dict[str, np.ndarray] = {}
                probe_ext_map: dict[str, np.ndarray] = {}
                medgate_aurocs: dict[str, Any] = {}
                for err_n in ("referable_error", "severe_ordinal_error"):
                    sc_oof, sc_ext, p_meta = _fit_oof_medgate_probe(oof_sigs, ext_sigs, sig_names, err_oof_defs[err_n])
                    probe_oof_map[err_n] = sc_oof
                    probe_ext_map[err_n] = sc_ext
                    b_entry["medgate"][err_n] = p_meta
                    medgate_aurocs[err_n] = {}
                    for t_name in ("ddr_primary", "idrid_primary_n100"):
                        tm = ext_masks[t_name]
                        if not tm.any():
                            continue
                        medgate_aurocs[err_n][t_name] = {
                            "medgate_probe": round(_fast_binary_auroc(err_ext_defs[err_n][tm], sc_ext[tm]), 4),
                            "u_maxprob": round(_fast_binary_auroc(err_ext_defs[err_n][tm], ext_sigs["u_maxprob"][tm]), 4),
                            "u_mi": round(_fast_binary_auroc(err_ext_defs[err_n][tm], xfold_dict["u_mi"][tm]), 4),
                            "u_ey_std": round(_fast_binary_auroc(err_ext_defs[err_n][tm], xfold_dict["u_ey_std"][tm]), 4),
                        }

                # Label-Conditional OCP @ 90% & MAPLS-Weighted LTT (alpha=0.05 & 0.10)
                ocp_lc_res: dict[str, Any] = {}
                mapls_ltt_rows: list[dict[str, Any]] = []
                for t_name in ("ddr_primary", "idrid_primary_n100"):
                    tm = ext_masks[t_name]
                    if not tm.any():
                        continue
                    ocp_lc_res[t_name] = {
                        "label_cond_baseline": _round_dict(evaluate_label_conditional_ocp(p_oof, y_oof, p_ext[tm], y_ext[tm], alpha=0.10, variant="label_cond_baseline")),
                        "label_cond_rps": _round_dict(evaluate_label_conditional_ocp(p_oof, y_oof, p_ext[tm], y_ext[tm], alpha=0.10, variant="label_cond_rps")),
                    }
                    _, w_hat_t = mapls_label_shift(p_ext[tm], p_src, tau=200.0, pi0=None)
                    for err_n in ("referable_error", "severe_ordinal_error"):
                        for sig_k, (sc_o, sc_e) in (
                            ("u_maxprob", (oof_sigs["u_maxprob"], ext_sigs["u_maxprob"])),
                            ("medgate_probe", (probe_oof_map[err_n], probe_ext_map[err_n])),
                        ):
                            sc_obj = ScoreScaler(sc_o)
                            s_cal, s_tgt = sc_obj(sc_o), sc_obj(sc_e[tm])
                            for alpha_w in (0.05, 0.10):
                                t_w, _, n_eff_w = calibrate_mapls_weighted_ltt(
                                    s_cal, err_oof_defs[err_n], y_oof, w_hat_t, alpha=alpha_w, delta=0.10, grid=grid
                                )
                                res_w = apply_gate(s_tgt, err_ext_defs[err_n][tm], t_w)
                                mapls_ltt_rows.append({
                                    "target": t_name,
                                    "risk_type": err_n,
                                    "signal": sig_k,
                                    "alpha": alpha_w,
                                    "delta": 0.10,
                                    "n_eff": round(n_eff_w, 1),
                                    **_round_dict(res_w),
                                })

                cert_summary = {
                    "medgate_aurocs": medgate_aurocs,
                    "ocp_label_cond_090": ocp_lc_res,
                    "mapls_tau200_weighted_ltt": mapls_ltt_rows,
                }

                # Store calibration arrays in frozen .npz bundle for Messidor-2 final once
                bkey = f"{ens_name}_{suffix}"
                bundle_npz[f"{bkey}__p_oof"] = p_oof.astype(np.float32)
                bundle_npz[f"{bkey}__y_oof"] = y_oof.astype(np.int64)
                bundle_npz[f"{bkey}__err_ref_oof"] = err_oof_defs["referable_error"].astype(np.int64)
                bundle_npz[f"{bkey}__err_sev_oof"] = err_oof_defs["severe_ordinal_error"].astype(np.int64)
                bundle_npz[f"{bkey}__u_maxprob_oof"] = oof_sigs["u_maxprob"].astype(np.float32)
                bundle_npz[f"{bkey}__medgate_ref_oof"] = probe_oof_map["referable_error"].astype(np.float32)
                bundle_npz[f"{bkey}__medgate_sev_oof"] = probe_oof_map["severe_ordinal_error"].astype(np.float32)

            view_out["models"][ens_name] = {
                "n_folds_done": len(fold_rows),
                "per_fold": fold_rows,
                "fold_summary": fold_summary,
                "oof_metrics": oof_metrics,
                "external_metrics": ext_summary,
                "certification": cert_summary,
            }
            bundle_json["models"][f"{ens_name}_{suffix}"] = b_entry

        # Paired Statistical Significance (C5_kfold5 vs C1_kfold5) when both exist
        if "C5_kfold5" in oof_store and "C1_kfold5" in oof_store:
            sig_res: dict[str, Any] = {"fold_level_tests": {}, "clustered_bootstrap": {}}
            rows_c5 = {r["fold"]: r for r in fold_metrics_store["C5_kfold5"]}
            rows_c1 = {r["fold"]: r for r in fold_metrics_store["C1_kfold5"]}
            common_folds = sorted(set(rows_c5) & set(rows_c1))
            if len(common_folds) >= 2:
                for col in ("aptos_val_qwk", "eyepacs_val_qwk", "mean_val_qwk", "ddr_primary_qwk", "ddr_primary_auroc", "idrid_primary_qwk", "idrid_primary_auroc"):
                    v5 = [rows_c5[k][col] for k in common_folds]
                    v1 = [rows_c1[k][col] for k in common_folds]
                    if all(x is not None for x in v5) and all(x is not None for x in v1):
                        a5, a1 = np.asarray(v5, dtype=np.float64), np.asarray(v1, dtype=np.float64)
                        diffs = a5 - a1
                        t_stat, p_tt = ttest_rel(a5, a1)
                        try:
                            w_stat, p_wx = (0.0, 1.0) if np.allclose(diffs, 0.0) else wilcoxon(diffs, zero_method="wilcox")
                        except ValueError:
                            w_stat, p_wx = float("nan"), float("nan")
                        sig_res["fold_level_tests"][col] = {
                            "n_folds": len(common_folds),
                            "c5_mean": round(float(a5.mean()), 4),
                            "c1_mean": round(float(a1.mean()), 4),
                            "mean_diff": round(float(diffs.mean()), 4),
                            "t_stat": None if np.isnan(t_stat) else round(float(t_stat), 4),
                            "p_ttest": None if np.isnan(p_tt) else round(float(p_tt), 4),
                            "wilcoxon_stat": None if np.isnan(w_stat) else round(float(w_stat), 4),
                            "p_wilcoxon": None if np.isnan(p_wx) else round(float(p_wx), 4),
                        }

            # Patient-clustered paired bootstrap on OOF (aptos2019, eyepacs, combined_oof)
            o5, o1 = oof_store["C5_kfold5"], oof_store["C1_kfold5"]
            if np.array_equal(o5["image_ids"], o1["image_ids"]):
                preds5_o = decode_probs_raw05(o5["probs"])
                preds1_o = decode_probs_raw05(o1["probs"])
                for tag, mask in (
                    ("oof_aptos2019", o5["datasets"] == "aptos2019"),
                    ("oof_eyepacs", o5["datasets"] == "eyepacs"),
                    ("oof_combined", np.ones(len(o5["grades"]), dtype=bool)),
                ):
                    if not mask.any():
                        continue
                    grps = o5["patient_groups"][mask]
                    sig_res["clustered_bootstrap"][tag] = {
                        "n": int(mask.sum()),
                        "n_clusters": int(len(np.unique(grps))),
                        "delta_qwk": _round_dict(paired_cluster_metric_bootstrap(o5["grades"][mask], o5["probs"][mask], preds5_o[mask], o1["probs"][mask], preds1_o[mask], _fast_qwk_metric, groups=grps, n_boot=n_boot, seed=2026)),
                        "delta_mean_auroc": _round_dict(paired_cluster_metric_bootstrap(o5["grades"][mask], o5["probs"][mask], preds5_o[mask], o1["probs"][mask], preds1_o[mask], _fast_mean_cut_auroc, groups=grps, n_boot=n_boot, seed=2026)),
                        "delta_ece": _round_dict(paired_cluster_metric_bootstrap(o5["grades"][mask], o5["probs"][mask], preds5_o[mask], o1["probs"][mask], preds1_o[mask], _fast_ece_metric, groups=grps, n_boot=n_boot, seed=2026)),
                    }

            if "C5_kfold5" in ext_store and "C1_kfold5" in ext_store:
                e5, e1 = ext_store["C5_kfold5"], ext_store["C1_kfold5"]
                r5, r1 = e5["ref"], e1["ref"]
                if np.array_equal(r5["image_ids"].astype(str), r1["image_ids"].astype(str)):
                    y_e = r5["grades"].astype(np.int64)
                    ds_e = r5["datasets"].astype(str)
                    iids_e = r5["image_ids"].astype(str)
                    ddr_p_e = r5["ddr_is_primary"].astype(bool) if "ddr_is_primary" in r5 else np.ones(len(y_e), dtype=bool)
                    grps_e = r5["patient_groups"].astype(str) if "patient_groups" in r5 else iids_e
                    preds5_e = decode_probs_raw05(e5["p_mean"])
                    preds1_e = decode_probs_raw05(e1["p_mean"])
                    for tag, mask in (
                        ("ddr_primary", (ds_e == "ddr") & ddr_p_e),
                        ("idrid_primary_n100", (ds_e == "idrid") & np.array([iid not in IDRID_EXCLUSIONS for iid in iids_e])),
                    ):
                        if not mask.any():
                            continue
                        sig_res["clustered_bootstrap"][tag] = {
                            "n": int(mask.sum()),
                            "n_clusters": int(len(np.unique(grps_e[mask]))),
                            "delta_qwk": _round_dict(paired_cluster_metric_bootstrap(y_e[mask], e5["p_mean"][mask], preds5_e[mask], e1["p_mean"][mask], preds1_e[mask], _fast_qwk_metric, groups=grps_e[mask], n_boot=n_boot, seed=2026)),
                            "delta_mean_auroc": _round_dict(paired_cluster_metric_bootstrap(y_e[mask], e5["p_mean"][mask], preds5_e[mask], e1["p_mean"][mask], preds1_e[mask], _fast_mean_cut_auroc, groups=grps_e[mask], n_boot=n_boot, seed=2026)),
                            "delta_ece": _round_dict(paired_cluster_metric_bootstrap(y_e[mask], e5["p_mean"][mask], preds5_e[mask], e1["p_mean"][mask], preds1_e[mask], _fast_ece_metric, groups=grps_e[mask], n_boot=n_boot, seed=2026)),
                        }
            view_out["paired_significance"] = sig_res

        report["views"][suffix] = view_out

        # Format Markdown tables for this view
        md_lines.append("### Per-Fold & Mean ± Std Grading Summary")
        md_lines.append("| Model | Fold | APTOS QWK | EyePACS QWK | Mean Val QWK | DDR QWK | DDR AUROC | DDR ECE | IDRiD100 QWK | IDRiD100 AUROC |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ens_name, m_out in view_out["models"].items():
            for fr in m_out["per_fold"]:
                md_lines.append(
                    f"| {ens_name} | {fr['fold']} | {fr['aptos_val_qwk']} | {fr['eyepacs_val_qwk']} | "
                    f"{fr['mean_val_qwk']} | {fr['ddr_primary_qwk']} | {fr['ddr_primary_auroc']} | "
                    f"{fr['ddr_primary_ece']} | {fr['idrid_primary_qwk']} | {fr['idrid_primary_auroc']} |"
                )
            fs = m_out["fold_summary"]
            if fs:
                def _fmt_ms(col: str) -> str:
                    c = fs.get(col, {})
                    return f"{c.get('mean')}±{c.get('std')}" if c.get("mean") is not None else "—"
                md_lines.append(
                    f"| **{ens_name}** | **mean±std** | {_fmt_ms('aptos_val_qwk')} | {_fmt_ms('eyepacs_val_qwk')} | "
                    f"{_fmt_ms('mean_val_qwk')} | {_fmt_ms('ddr_primary_qwk')} | {_fmt_ms('ddr_primary_auroc')} | "
                    f"{_fmt_ms('ddr_primary_ece')} | {_fmt_ms('idrid_primary_qwk')} | {_fmt_ms('idrid_primary_auroc')} |"
                )
        md_lines.append("")

        md_lines.append("### Full OOF Pool & 5-Fold External Ensemble + OOF Certification")
        for ens_name, m_out in view_out["models"].items():
            md_lines.append(f"- **{ens_name}** OOF: `{m_out['oof_metrics']}`")
            if m_out["external_metrics"]:
                md_lines.append(f"  - External (raw05 / OOF-cuts / MAPLS τ=200): `{m_out['external_metrics']}`")
            if m_out["certification"]:
                md_lines.append(f"  - Certification (MedGate / LabelCond-OCP@90 / MAPLS-W-LTT): `{m_out['certification']}`")

        if view_out["paired_significance"]:
            md_lines.append("")
            md_lines.append("### Paired Significance (`C5_kfold5` vs `C1_kfold5`)")
            md_lines.append(f"- Fold-level paired t / Wilcoxon: `{view_out['paired_significance']['fold_level_tests']}`")
            md_lines.append(f"- Clustered Paired Bootstrap (`n={n_boot}`): `{view_out['paired_significance']['clustered_bootstrap']}`")
        md_lines.append("")

    md_p = kfold_res_dir / f"kfold5_report_{ts}.md"
    json_p = kfold_res_dir / f"kfold5_report_{ts}.json"
    b_json_p = kfold_res_dir / "kfold5_calibration_bundle.json"
    b_npz_p = kfold_res_dir / "kfold5_calibration_bundle.npz"

    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    b_json_p.write_text(json.dumps(bundle_json, indent=2), encoding="utf-8")
    np.savez(b_npz_p, **bundle_npz)
    print(f"[kfold_eval] Saved report -> {md_p} & {json_p}", flush=True)
    print(f"[kfold_eval] Saved calibration bundle -> {b_npz_p} & {b_json_p}", flush=True)
    return {
        "report_md": md_p,
        "report_json": json_p,
        "calibration_bundle_npz": b_npz_p,
        "calibration_bundle_json": b_json_p,
    }


def run_kfold_stage(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    run_mode: str = "status",
    ablation_allowlist: Sequence[str] | None = ("C5_dinov2_coupled_gat",),
    fold_allowlist: Sequence[int] | None = (0, 1, 2, 3, 4),
    run_tta: bool = True,
    use_stub: bool = False,
) -> dict[str, Any]:
    """Notebook / CLI entry point for `03b_kfold5_train_and_eval.ipynb`."""
    exp = cfg["experiments"]
    splits_p = Path(paths.manifests) / exp.get("kfold_splits_filename", "kfold5_splits.parquet")
    summary_p = splits_p.with_name("kfold5_split_summary.md")
    jobs = build_kfold_jobs(cfg, ablation_allowlist=list(ablation_allowlist) if ablation_allowlist else None, fold_allowlist=list(fold_allowlist) if fold_allowlist else None)
    preds_dir = Path(paths.results) / "kfold5" / "preds"

    if run_mode == "status":
        print(f"[kfold5_status] splits={splits_p} (exists={splits_p.exists()})")
        run_kfold_train_queue(
            cfg,
            paths,
            run_action="status",
            ablation_allowlist=list(ablation_allowlist) if ablation_allowlist else None,
            fold_allowlist=list(fold_allowlist) if fold_allowlist else None,
            kfold_splits_path=splits_p,
        )
        for j in jobs:
            ab, k = j["ablation"], int(j["fold_id"])
            ev_ok = (preds_dir / f"{ab}_fold{k}_eval.npz").exists()
            tt_ok = (preds_dir / f"{ab}_fold{k}_tta4.npz").exists()
            print(f"  [eval_npz] {ab} fold={k}: eval={ev_ok} tta4={tt_ok}")
        return {"run_mode": "status", "splits_exists": splits_p.exists()}

    if run_mode == "build_splits":
        df_sp = build_kfold5_splits(
            paths.master_manifest_path,
            output_parquet_path=splits_p,
            summary_md_path=summary_p,
            n_splits=int(exp.get("n_folds", 5)),
            random_state=int(exp.get("seed", 42)),
            force=False,
        )
        return {"run_mode": "build_splits", "n_rows": len(df_sp), "splits_path": str(splits_p)}

    if run_mode == "train":
        if not splits_p.exists():
            build_kfold5_splits(
                paths.master_manifest_path,
                output_parquet_path=splits_p,
                summary_md_path=summary_p,
                n_splits=int(exp.get("n_folds", 5)),
                random_state=int(exp.get("seed", 42)),
                force=False,
            )
        statuses = run_kfold_train_queue(
            cfg,
            paths,
            run_action="continue_next",
            ablation_allowlist=list(ablation_allowlist) if ablation_allowlist else None,
            fold_allowlist=list(fold_allowlist) if fold_allowlist else None,
            kfold_splits_path=splits_p,
            use_stub=use_stub,
        )
        done_cnt = sum(
            1
            for j in jobs
            if (Path(paths.drive_root) / "checkpoints_kfold5" / j["ablation"] / f"fold_{j['fold_id']}" / "DONE.json").exists()
        )
        return {
            "_stage_status": "passed" if done_cnt == len(jobs) else "running",
            "done_count": done_cnt,
            "total_jobs": len(jobs),
            "statuses": statuses,
        }

    if run_mode == "eval":
        saved = evaluate_kfold_inference(
            cfg,
            paths,
            ablations=ablation_allowlist,
            folds=fold_allowlist,
            run_tta=run_tta,
            kfold_splits_path=splits_p,
            use_stub=use_stub,
        )
        rep = evaluate_kfold5_and_certify(
            paths,
            cfg,
            ablations=tuple(ablation_allowlist) if ablation_allowlist else tuple(exp["ablations"].keys()),
            folds=tuple(int(f) for f in fold_allowlist) if fold_allowlist else tuple(range(int(exp.get("n_folds", 5)))),
            suffixes=("eval", "tta4") if run_tta else ("eval",),
            kfold_splits_path=splits_p,
        )
        return {"run_mode": "eval", "n_npz": len(saved), "outputs": {k: str(v) for k, v in rep.items()}}

    raise ValueError(f"Unknown RUN_MODE={run_mode!r}; expected 'status' | 'build_splits' | 'train' | 'eval'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Fold CV OOF Aggregation & Statistical Certification")
    parser.add_argument("--config", default="configs/experiments_kfold5.yaml")
    parser.add_argument("--drive-root", type=Path, default=None)
    parser.add_argument("--mode", default="eval", choices=["status", "build_splits", "train", "eval"])
    parser.add_argument("--ablations", nargs="+", default=["C5_dinov2_coupled_gat", "C1_convnext"])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()

    cfg = load_configs(experiments_config_path=args.config)
    if args.drive_root is not None:
        cfg["paths"]["paths"]["drive_root"] = str(args.drive_root)
    paths = get_paths(cfg).ensure()
    run_kfold_stage(
        cfg,
        paths,
        run_mode=args.mode,
        ablation_allowlist=args.ablations,
        fold_allowlist=args.folds,
        run_tta=not args.no_tta,
    )


if __name__ == "__main__":
    main()
