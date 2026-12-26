"""Read-only QWK gap diagnostic for C1_convnext and C3_convnext_gat (seed 42).

Tests on `aptos2019`, `eyepacs`, `ddr_primary` (n=3540), and `idrid_primary_n100` (n=100):
  1. Baseline (`0.5` CORN cutoff) vs QWK-optimized thresholds on E[y] = sum_k P(>=k):
     (a) Strict no-leakage: thresholds fitted on val (aptos2019 + eyepacs) only -> applied to DDR/IDRiD.
     (b) Diagnostic oracle ceiling only: 5-fold CV and 200-sample refit inside ddr_primary.
  2. Simple C1 + C3 probability blend (50/50 and val-tuned weight).
  3. Optional 4-view flip TTA (`--run-tta`) on C1 & C3 best.pt when image shards are available on Colab T4.

Strictly NEVER accesses Messidor-2, NEVER modifies checkpoints/configs/training code.
Saves Markdown + JSON reports under `results/diagnostics/` (or `paths.results/diagnostics`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

from graph_dr.eval_runner import cache_external_images_locally
from graph_dr.frontend.preprocess import ShardFrameReader
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.ops.colab_runner import get_paths, load_configs
from graph_dr.ops.manifests import assert_no_quarantined, load_manifest
from graph_dr.train import (
    GraphDRDataset,
    build_model_from_config,
    collate_graph_dr_batch,
    compute_train_graph_norm_stats,
    load_graph_lookup,
)


JCROP_REF = {
    "aptos2019": 0.916,
    "eyepacs": 0.827,
    "ddr_primary": 0.811,
    "idrid_primary_n100": 0.788,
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
    """Exact quadratic weighted kappa in O(N) using numpy."""
    if len(y_true) == 0:
        return 0.0
    y_true = y_true.astype(np.int64, copy=False)
    y_pred = y_pred.astype(np.int64, copy=False)
    hist_t = np.bincount(y_true, minlength=num_classes).astype(np.float64)
    hist_p = np.bincount(y_pred, minlength=num_classes).astype(np.float64)
    conf = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    ).astype(np.float64)
    expected = np.outer(hist_t, hist_p) / float(len(y_true))
    idx = np.arange(num_classes, dtype=np.float64)
    w = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2)
    denom = float((w * expected).sum())
    if denom <= 0.0:
        return 0.0
    return float(1.0 - (w * conf).sum() / denom)


def expected_grade(probs: np.ndarray) -> np.ndarray:
    """Continuous expected ordinal severity E[y] = sum_{k=1..4} P(y >= k) = sum_c c * p_c."""
    grades = np.arange(probs.shape[1], dtype=np.float64)
    return probs @ grades


def cut_aurocs_from_probs(probs: np.ndarray, y_true: np.ndarray) -> tuple[list[float], float]:
    cum_p = np.column_stack([probs[:, k:].sum(axis=1) for k in range(1, 5)])
    cuts = []
    for k in range(4):
        yk = (y_true >= k + 1).astype(int)
        auc_k = float(roc_auc_score(yk, cum_p[:, k])) if yk.min() != yk.max() else float("nan")
        cuts.append(round(auc_k, 4))
    mean_auc = round(float(np.nanmean(cuts)), 4)
    return cuts, mean_auc


def apply_ey_thresholds(ey: np.ndarray, cuts: list[float] | np.ndarray) -> np.ndarray:
    """Map continuous expected grade E[y] -> integer {0,1,2,3,4} via sorted cutoffs."""
    t0, t1, t2, t3 = [float(x) for x in cuts]
    return np.digitize(ey, [t0, t1, t2, t3]).astype(np.int64)


def fit_ey_thresholds_qwk(ey: np.ndarray, y_true: np.ndarray, n_restarts: int = 2) -> list[float]:
    """Coordinate-grid search for monotonic [t0 < t1 < t2 < t3] maximizing QWK on E[y]."""
    cuts = [0.5, 1.5, 2.5, 3.5]
    best_q = fast_qwk(y_true, apply_ey_thresholds(ey, cuts))

    coarse_grids = [
        np.linspace(0.10, 1.40, 53),
        np.linspace(0.80, 2.40, 65),
        np.linspace(1.60, 3.30, 69),
        np.linspace(2.40, 3.90, 61),
    ]
    for _ in range(max(1, n_restarts + 1)):
        for k in range(4):
            lo = (cuts[k - 1] + 0.05) if k > 0 else 0.05
            hi = (cuts[k + 1] - 0.05) if k < 3 else 3.95
            grid = coarse_grids[k]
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
            # Fine local refinement around best_t
            fine = np.linspace(max(lo, best_t - 0.06), min(hi, best_t + 0.06), 25)
            for t in fine:
                cand = list(cuts)
                cand[k] = float(t)
                q = fast_qwk(y_true, apply_ey_thresholds(ey, cand))
                if q > best_q:
                    best_q, best_t = q, float(t)
            cuts[k] = best_t
    return [round(float(x), 4) for x in cuts]


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 on CORN logits minimizing ordinal NLL on val."""
    from scipy.optimize import minimize_scalar

    def _nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        probs, _ = decode_corn_logits(logits / temp)
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
        return float(-np.log(p_true).mean())

    res = minimize_scalar(_nll, bounds=(-1.5, 1.5), method="bounded")
    return round(float(np.exp(res.x)), 4)


def _load_and_align(npz_dir: Path, seed: int = 42, suffix: str = "eval") -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    p1 = npz_dir / f"C1_convnext_seed{seed}_{suffix}.npz"
    p3 = npz_dir / f"C3_convnext_gat_seed{seed}_{suffix}.npz"
    if not p1.exists() or not p3.exists():
        raise FileNotFoundError(f"Missing required .npz files in {npz_dir}: {p1.name}, {p3.name}")

    z1_raw = np.load(p1, allow_pickle=True)
    z3_raw = np.load(p3, allow_pickle=True)
    z1 = {k: z1_raw[k] for k in z1_raw.files}
    z3 = {k: z3_raw[k] for k in z3_raw.files}

    import pandas as pd
    assert_no_quarantined(pd.DataFrame({"dataset": z1["datasets"].astype(str)}), context="diag_qwk_gap_c1")
    assert_no_quarantined(pd.DataFrame({"dataset": z3["datasets"].astype(str)}), context="diag_qwk_gap_c3")

    ids1 = z1["image_ids"].astype(str)
    ids3 = z3["image_ids"].astype(str)
    if not np.array_equal(ids1, ids3):
        idx3 = {iid: i for i, iid in enumerate(ids3)}
        order = np.array([idx3[iid] for iid in ids1], dtype=np.int64)
        for k in z3:
            if isinstance(z3[k], np.ndarray) and z3[k].shape[0] == len(ids3):
                z3[k] = z3[k][order]

    return z1, z3


def _dataset_masks(z: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ds = z["datasets"].astype(str)
    iids = z["image_ids"].astype(str)
    ddr_prim = z["ddr_is_primary"].astype(bool) if "ddr_is_primary" in z else np.ones(len(ds), dtype=bool)
    return {
        "aptos2019": ds == "aptos2019",
        "eyepacs": ds == "eyepacs",
        "ddr_primary": (ds == "ddr") & ddr_prim,
        "idrid_primary_n100": (ds == "idrid") & np.array([iid not in IDRID_EXCLUSIONS for iid in iids]),
    }


def _evaluate_model_view(
    name: str,
    probs: np.ndarray,
    preds_05: np.ndarray,
    grades: np.ndarray,
    masks: dict[str, np.ndarray],
    val_cuts: list[float],
    temp_probs: np.ndarray | None = None,
    temp_val_cuts: list[float] | None = None,
) -> dict[str, Any]:
    ey = expected_grade(probs)
    ey_cuts = apply_ey_thresholds(ey, val_cuts)

    out: dict[str, Any] = {"name": name, "val_cuts": val_cuts, "datasets": {}}
    for ds_name, m in masks.items():
        y = grades[m]
        q_base = fast_qwk(y, preds_05[m])
        q_val_opt = fast_qwk(y, ey_cuts[m])
        cuts_auc, mean_auc = cut_aurocs_from_probs(probs[m], y)
        row: dict[str, Any] = {
            "n": int(m.sum()),
            "qwk_baseline_05": round(q_base, 4),
            "delta_jcrop_base": round(q_base - JCROP_REF[ds_name], 4),
            "qwk_val_ey_opt": round(q_val_opt, 4),
            "delta_jcrop_val_opt": round(q_val_opt - JCROP_REF[ds_name], 4),
            "mean_auroc": mean_auc,
            "cut_aurocs": cuts_auc,
        }
        if temp_probs is not None and temp_val_cuts is not None:
            ey_t = expected_grade(temp_probs)
            q_t = fast_qwk(y, apply_ey_thresholds(ey_t[m], temp_val_cuts))
            row["qwk_temp_val_opt"] = round(q_t, 4)
            row["delta_jcrop_temp_opt"] = round(q_t - JCROP_REF[ds_name], 4)
        out["datasets"][ds_name] = row

    # Diagnostic oracle ceiling ONLY inside ddr_primary (5-fold CV + 200-sample refit + in-sample)
    m_ddr = masks["ddr_primary"]
    ey_ddr, y_ddr = ey[m_ddr], grades[m_ddr]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros_like(y_ddr)
    fold_cuts = []
    for tr_idx, te_idx in skf.split(ey_ddr, y_ddr):
        c_f = fit_ey_thresholds_qwk(ey_ddr[tr_idx], y_ddr[tr_idx])
        fold_cuts.append(c_f)
        oof_preds[te_idx] = apply_ey_thresholds(ey_ddr[te_idx], c_f)
    q_cv5 = fast_qwk(y_ddr, oof_preds)

    sss = StratifiedShuffleSplit(n_splits=10, train_size=min(200, len(y_ddr) - 100), random_state=42)
    refit200_qwks = []
    for tr_idx, te_idx in sss.split(ey_ddr, y_ddr):
        c_200 = fit_ey_thresholds_qwk(ey_ddr[tr_idx], y_ddr[tr_idx])
        refit200_qwks.append(fast_qwk(y_ddr[te_idx], apply_ey_thresholds(ey_ddr[te_idx], c_200)))

    oracle_cuts = fit_ey_thresholds_qwk(ey_ddr, y_ddr)
    q_insample = fast_qwk(y_ddr, apply_ey_thresholds(ey_ddr, oracle_cuts))
    out["ddr_oracle_ceiling"] = {
        "cv5_qwk": round(q_cv5, 4),
        "delta_jcrop_cv5": round(q_cv5 - JCROP_REF["ddr_primary"], 4),
        "refit200_mean_qwk": round(float(np.mean(refit200_qwks)), 4),
        "refit200_std_qwk": round(float(np.std(refit200_qwks)), 4),
        "delta_jcrop_refit200": round(float(np.mean(refit200_qwks)) - JCROP_REF["ddr_primary"], 4),
        "insample_oracle_qwk": round(q_insample, 4),
        "oracle_cuts": oracle_cuts,
    }
    return out


@torch.no_grad()
def run_flip_tta_on_checkpoints(
    cfg: dict[str, Any],
    paths,
    ablations: tuple[str, ...] = ("C1_convnext", "C3_convnext_gat"),
    seed: int = 42,
) -> Path:
    """Optional 4-view flip TTA (orig, hflip, vflip, hflip+vflip) on Colab T4 using saved best.pt."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    exp = cfg["experiments"]

    df = load_manifest(
        paths.master_manifest_path,
        datasets=["aptos2019", "eyepacs", "ddr", "idrid"],
        splits=["val", "test"],
        allow_quarantined=False,
        caller_context="diag_tta4",
    )
    need_graphs = any(exp["ablations"][ab]["use_graph"] for ab in ablations)
    graph_lookup = load_graph_lookup(paths.graph_cache, local_graph_dir=str(Path(paths.local_root) / "local_graphs")) if need_graphs else {}
    shared_norm = None
    if graph_lookup:
        train_df = load_manifest(paths.master_manifest_path, datasets=exp["datasets"]["train_sources"], splits=["train"], caller_context="diag_tta4_norm")
        shared_norm = compute_train_graph_norm_stats(graph_lookup, train_df["image_id"].astype(str).tolist())

    local_ext_dir = cache_external_images_locally(
        df,
        paths.preprocessed_cache,
        Path(paths.local_root) / "local_ext_images",
        ddr_tar_path=paths.ddr_tar_path,
        local_ddr_raw=paths.local_ddr_raw,
    )
    shard_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2)
    # Pre-warm all val .npy shards on local SSD in main process before DataLoader(num_workers=2)
    if "source_kind" in df.columns and "shard_path" in df.columns:
        val_shards = sorted(df[df["source_kind"].astype(str) == "crop_npy_shard"]["shard_path"].dropna().unique())
        for sp in val_shards:
            shard_reader._get_shard_array(str(sp), pin=True)

    img_size = int(exp["semantic_stream"].get("img_size", 512))
    ds = GraphDRDataset(df, local_ext_dir, graph_lookup, img_size=img_size, shard_reader=shard_reader, use_images=True, pin_shards=True)
    loader = DataLoader(ds, batch_size=int(exp["training"]["batch_size"]), shuffle=False, num_workers=2, collate_fn=collate_graph_dr_batch)

    ddr_is_primary = df["ddr_is_primary"].fillna(True).astype(bool).to_numpy() if "ddr_is_primary" in df.columns else np.ones(len(df), dtype=bool)
    out_dir = Path(paths.results)
    n_batches = max(1, len(loader))

    try:
        for ab in ablations:
            ckpt_p = Path(paths.checkpoints) / ab / f"seed_{seed}" / "best.pt"
            model = build_model_from_config(cfg, ab, use_stub=False).to(device)
            state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            if model.graph_encoder is not None and shared_norm is not None:
                model.graph_encoder.set_norm_stats(*shared_norm)
            model.eval()

            all_probs, all_logits = [], []
            for b_idx, batch in enumerate(loader):
                imgs = batch["images"].to(device, non_blocking=True)
                gx = batch["graph_x"].to(device, non_blocking=True)
                gei = batch["graph_edge_index"].to(device, non_blocking=True)
                gea = batch["graph_edge_attr"].to(device, non_blocking=True)
                gb = batch["graph_batch"].to(device, non_blocking=True)

                views = [
                    imgs,
                    torch.flip(imgs, dims=[3]),
                    torch.flip(imgs, dims=[2]),
                    torch.flip(imgs, dims=[2, 3]),
                ]
                view_probs = []
                view_logits = []
                for v in views:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        lg = model(images=v, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
                    lg_np = lg.float().cpu().numpy()
                    pr_np, _ = decode_corn_logits(lg_np)
                    view_probs.append(pr_np)
                    view_logits.append(lg_np)

                avg_p = np.mean(view_probs, axis=0)
                avg_l = np.mean(view_logits, axis=0)
                all_probs.append(avg_p)
                all_logits.append(avg_l)
                if (b_idx + 1) % 200 == 0 or (b_idx + 1) == n_batches:
                    print(f"[diag_tta4] {ab} seed={seed}: batch {b_idx+1}/{n_batches}", flush=True)

            probs = np.concatenate(all_probs, axis=0)
            logits = np.concatenate(all_logits, axis=0)
            cum_p = np.column_stack([probs[:, k:].sum(axis=1) for k in range(1, 5)])
            preds = (cum_p > 0.5).sum(axis=1).astype(np.int64)

            np.savez(
                out_dir / f"{ab}_seed{seed}_tta4.npz",
                image_ids=df["image_id"].to_numpy(),
                logits=logits,
                probs=probs,
                preds=preds,
                grades=df["grade"].to_numpy(dtype=np.int64),
                quality_tiers=df["quality_tier"].fillna("Good").to_numpy(),
                datasets=df["dataset"].to_numpy(),
                splits=df["split"].to_numpy(),
                ddr_is_primary=ddr_is_primary,
            )
            print(f"[diag_tta4] Saved {out_dir / f'{ab}_seed{seed}_tta4.npz'}", flush=True)
    finally:
        shard_reader.close()
    return out_dir


def run_qwk_gap_diagnostic(
    results_dir: Path,
    seed: int = 42,
    suffix: str = "eval",
    run_tta: bool = False,
    cfg_path: str = "configs/experiments_v2.yaml",
) -> tuple[Path, Path, dict[str, Any]]:
    if run_tta:
        cfg = load_configs(experiments_config_path=cfg_path)
        paths = get_paths(cfg)
        results_dir = run_flip_tta_on_checkpoints(cfg, paths, seed=seed)
        suffix = "tta4"

    z1, z3 = _load_and_align(results_dir, seed=seed, suffix=suffix)
    masks = _dataset_masks(z1)
    grades = z1["grades"].astype(np.int64)
    val_mask = masks["aptos2019"] | masks["eyepacs"]

    # Strict no-leakage E[y] thresholds + optional temperature scaling fitted on val ONLY
    results: dict[str, Any] = {
        "seed": seed,
        "source_suffix": suffix,
        "jcrop_reference": JCROP_REF,
        "models": {},
    }

    p1, lg1, pred1_05 = z1["probs"], z1["logits"], z1["preds"].astype(np.int64)
    p3, lg3, pred3_05 = z3["probs"], z3["logits"], z3["preds"].astype(np.int64)

    for label, probs, logits, pred_05 in (
        ("C1_convnext", p1, lg1, pred1_05),
        ("C3_convnext_gat", p3, lg3, pred3_05),
    ):
        ey = expected_grade(probs)
        val_cuts = fit_ey_thresholds_qwk(ey[val_mask], grades[val_mask])
        temp = fit_temperature(logits[val_mask], grades[val_mask])
        temp_probs, _ = decode_corn_logits(logits / temp)
        temp_cuts = fit_ey_thresholds_qwk(expected_grade(temp_probs)[val_mask], grades[val_mask])
        entry = _evaluate_model_view(label, probs, pred_05, grades, masks, val_cuts, temp_probs, temp_cuts)
        entry["val_temperature"] = temp
        entry["temp_val_cuts"] = temp_cuts
        results["models"][label] = entry

    # Blend C1 + C3: 50/50 and val-tuned weight
    def _blend_eval(w3: float, tag: str) -> dict[str, Any]:
        p_b = (1.0 - w3) * p1 + w3 * p3
        cum_b = np.column_stack([p_b[:, k:].sum(axis=1) for k in range(1, 5)])
        pred_b05 = (cum_b > 0.5).sum(axis=1).astype(np.int64)
        cuts_b = fit_ey_thresholds_qwk(expected_grade(p_b)[val_mask], grades[val_mask])
        e = _evaluate_model_view(tag, p_b, pred_b05, grades, masks, cuts_b)
        e["weight_c3"] = round(float(w3), 2)
        return e

    results["models"]["Blend_C1_C3_50_50"] = _blend_eval(0.5, "Blend_C1_C3_50_50")

    # Val-tuned blend weight maximizing mean(APTOS val QWK, EyePACS val QWK)
    best_w, best_val_score = 0.5, -1.0
    m_ap, m_ep = masks["aptos2019"], masks["eyepacs"]
    for w in np.linspace(0.0, 1.0, 21):
        p_cand = (1.0 - w) * p1 + w * p3
        cum_c = np.column_stack([p_cand[:, k:].sum(axis=1) for k in range(1, 5)])
        pr_c = (cum_c > 0.5).sum(axis=1).astype(np.int64)
        sc = 0.5 * (fast_qwk(grades[m_ap], pr_c[m_ap]) + fast_qwk(grades[m_ep], pr_c[m_ep]))
        if sc > best_val_score:
            best_val_score, best_w = sc, float(w)
    results["models"]["Blend_C1_C3_val_tuned"] = _blend_eval(best_w, f"Blend_C1_C3_val_w{best_w:.2f}")

    diag_dir = results_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    json_p = diag_dir / f"diag_qwk_gap_seed{seed}_{suffix}_{ts}.json"
    md_p = diag_dir / f"diag_qwk_gap_seed{seed}_{suffix}_{ts}.md"
    json_p.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md = [
        f"# QWK Gap & Threshold Diagnostic (seed={seed}, source={suffix})",
        f"Generated: {ts} UTC | Reference J-crop QWKs: `{JCROP_REF}`",
        "",
        "## 1. Strict No-Leakage Results (Baseline 0.5 Cutoff vs Val-Fitted E[y] Thresholds)",
        "| Model | Dataset | N | Base 0.5 QWK (Δ J-crop) | Val-Opt E[y] QWK (Δ J-crop) | MeanAUROC | Cuts (>=1..>=4) |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for m_key, m_val in results["models"].items():
        for ds_k in ("aptos2019", "eyepacs", "ddr_primary", "idrid_primary_n100"):
            d = m_val["datasets"][ds_k]
            md.append(
                f"| {m_key} | {ds_k} | {d['n']} | {d['qwk_baseline_05']:.4f} ({d['delta_jcrop_base']:+.4f}) | "
                f"{d['qwk_val_ey_opt']:.4f} ({d['delta_jcrop_val_opt']:+.4f}) | {d['mean_auroc']:.4f} | `{d['cut_aurocs']}` |"
            )

    md.append("")
    md.append("## 2. Diagnostic Ceiling ONLY Inside `ddr_primary` (`n=3540`, Labeled Oracle — Do Not Report as Test)")
    md.append("| Model | 5-Fold CV QWK (Δ J-crop 0.811) | 200-Sample Refit Mean±Std (Δ J-crop) | Full In-Sample Oracle | Fitted DDR Cuts |")
    md.append("|---|---:|---:|---:|---|")
    for m_key, m_val in results["models"].items():
        o = m_val["ddr_oracle_ceiling"]
        md.append(
            f"| {m_key} | {o['cv5_qwk']:.4f} ({o['delta_jcrop_cv5']:+.4f}) | "
            f"{o['refit200_mean_qwk']:.4f}±{o['refit200_std_qwk']:.4f} ({o['delta_jcrop_refit200']:+.4f}) | "
            f"{o['insample_oracle_qwk']:.4f} | `{o['oracle_cuts']}` |"
        )

    md_text = "\n".join(md) + "\n"
    md_p.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"[saved] {md_p}\n[saved] {json_p}")
    return md_p, json_p, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only QWK gap diagnostic for C1 + C3 seed 42")
    parser.add_argument("--results-dir", type=Path, default=None, help="Directory holding *_eval.npz (auto-detects local results/ or Drive)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suffix", default="eval")
    parser.add_argument("--run-tta", action="store_true", help="Run 4-view flip TTA on C1 & C3 best.pt (requires Colab/local shards)")
    parser.add_argument("--config", default="configs/experiments_v2.yaml")
    args = parser.parse_args()

    res_dir = args.results_dir
    if res_dir is None:
        local_res = Path(__file__).resolve().parents[1] / "results"
        if (local_res / f"C1_convnext_seed{args.seed}_{args.suffix}.npz").exists():
            res_dir = local_res
        else:
            cfg = load_configs(experiments_config_path=args.config)
            res_dir = Path(get_paths(cfg).results)

    run_qwk_gap_diagnostic(res_dir, seed=args.seed, suffix=args.suffix, run_tta=args.run_tta, cfg_path=args.config)


if __name__ == "__main__":
    main()
