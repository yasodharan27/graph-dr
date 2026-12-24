"""Evaluation & statistical certification runner (GPU inference -> `.npz` -> CPU LTT/Mondrian/OCP)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from graph_dr.certification.ltt_gate import ScoreScaler, apply_gate, select_threshold, threshold_grid, validity_check
from graph_dr.certification.mondrian import evaluate_marginal_vs_mondrian, filter_allowed_quality_tiers, make_subgroup_keys
from graph_dr.certification.ordinal_cp import conformal_quantile, evaluate_ocp, mondrian_ocp, ocp_nonconformity_scores
from graph_dr.eval.metrics import compute_dr_metrics
from graph_dr.eval.stats import paired_bootstrap_ci
from graph_dr.frontend.preprocess import ShardFrameReader
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.ops.colab_runner import GraphDRPaths, get_paths, load_configs
from graph_dr.ops.manifests import QuarantineViolationError, assert_no_quarantined, load_manifest
from graph_dr.train import (
    GraphDRDataset,
    build_model_from_config,
    collate_graph_dr_batch,
    compute_train_graph_norm_stats,
    load_graph_lookup,
)


@torch.no_grad()
def infer_and_save_npz(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    ablation: str,
    seed: int,
    allow_messidor2_final_once: bool = False,
    use_stub: bool = False,
) -> Path:
    """Run frozen inference on val/external sets and save logits/probs to `GraphDR/results/`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    ckpt_path = Path(paths.checkpoints) / ablation / f"seed_{seed}" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing best checkpoint: {ckpt_path}")

    exp = cfg["experiments"]
    ab_cfg = exp["ablations"][ablation]
    local_g_dir = str(Path(paths.local_root) / "local_graphs")
    graph_lookup = load_graph_lookup(paths.graph_cache, local_graph_dir=local_g_dir) if ab_cfg["use_graph"] else {}

    model = build_model_from_config(cfg, ablation, use_stub=use_stub).to(device)
    if model.graph_encoder is not None and graph_lookup:
        train_df = load_manifest(
            paths.master_manifest_path,
            datasets=exp["datasets"]["train_sources"],
            splits=["train"],
            caller_context="eval_graph_norm",
        )
        nm, ns, em, es = compute_train_graph_norm_stats(graph_lookup, train_df["image_id"].astype(str).tolist())
        model.graph_encoder.set_norm_stats(nm, ns, em, es)

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    datasets_to_eval = ["aptos2019", "eyepacs", "ddr", "idrid"]
    splits_to_eval = ["val", "test"]
    caller_ctx = "eval"

    if allow_messidor2_final_once:
        datasets_to_eval = ["messidor2"]
        splits_to_eval = ["quarantined_test"]
        caller_ctx = "messidor2_final_once"

    df = load_manifest(
        paths.master_manifest_path,
        datasets=datasets_to_eval,
        splits=splits_to_eval,
        allow_quarantined=allow_messidor2_final_once,
        caller_context=caller_ctx,
    )
    if allow_messidor2_final_once and "adjudicated_gradable" in df.columns:
        df = df[df["adjudicated_gradable"] != 0].reset_index(drop=True)

    img_size = int(exp["semantic_stream"].get("img_size", 224))
    use_images = bool(ab_cfg["use_semantic"])
    shard_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2) if use_images else None
    ds = GraphDRDataset(df, paths.preprocessed_cache, graph_lookup, img_size=img_size, shard_reader=shard_reader, use_images=use_images, pin_shards=True)
    loader = DataLoader(ds, batch_size=int(exp["training"]["batch_size"]), shuffle=False, collate_fn=collate_graph_dr_batch)

    logits_list, emb_list = [], []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model.forward_with_features(
                images=batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None,
                graph_x=batch["graph_x"].to(device, non_blocking=True),
                graph_edge_index=batch["graph_edge_index"].to(device, non_blocking=True),
                graph_edge_attr=batch["graph_edge_attr"].to(device, non_blocking=True),
                graph_batch=batch["graph_batch"].to(device, non_blocking=True),
            )
        logits_list.append(out["logits"].float().cpu().numpy())
        emb_list.append(out["embedding"].float().cpu().numpy())

    logits = np.concatenate(logits_list, axis=0)
    embeddings = np.concatenate(emb_list, axis=0)
    probs, preds = decode_corn_logits(logits)

    suffix = "messidor2_final_once" if allow_messidor2_final_once else "eval"
    out_path = Path(paths.results) / f"{ablation}_seed{seed}_{suffix}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        image_ids=df["image_id"].to_numpy(),
        logits=logits,
        embeddings=embeddings,
        probs=probs,
        preds=preds,
        grades=df["grade"].to_numpy(dtype=np.int64),
        quality_tiers=df["quality_tier"].fillna("Good").to_numpy(),
        datasets=df["dataset"].to_numpy(),
        splits=df["split"].to_numpy(),
    )
    print(f"[eval_runner] Saved {len(df)} predictions -> {out_path}")
    return out_path


def run_certification_from_npz(
    npz_path: str | Path,
    out_dir: str | Path,
    cfg: dict[str, Any],
    allow_messidor2_final_once: bool = False,
) -> dict[str, Path]:
    """CPU-fast LTT, Mondrian, OCP, and paired-bootstrap certification from saved `.npz`."""
    z = np.load(npz_path, allow_pickle=True)
    datasets = z["datasets"].astype(str)
    if not allow_messidor2_final_once:
        df_chk = pd.DataFrame({"dataset": datasets})
        assert_no_quarantined(df_chk, context="certification")

    probs = z["probs"]
    preds = z["preds"]
    grades = z["grades"]
    tiers = z["quality_tiers"].astype(str)
    splits = z["splits"].astype(str)

    # Split into calibration and test halves if not explicitly split
    n = len(grades)
    cal_mask = (splits == "val")
    if cal_mask.all() or not cal_mask.any():
        rng = np.random.default_rng(int(cfg["calibration"]["ltt"]["seed"]))
        perm = rng.permutation(n)
        cal_mask = np.zeros(n, dtype=bool)
        cal_mask[perm[: n // 2]] = True
    test_mask = ~cal_mask

    scores_raw = 1.0 - probs.max(axis=1)
    scaler = ScoreScaler(scores_raw[cal_mask])
    s_cal, s_test = scaler(scores_raw[cal_mask]), scaler(scores_raw[test_mask])

    cal_cfg = cfg["calibration"]
    grid = threshold_grid(float(cal_cfg["ltt"]["grid_start"]), float(cal_cfg["ltt"]["grid_step"]))

    err_defs = {
        "referable_error": ((probs[:, 2:].sum(axis=1) >= 0.5).astype(int) != (grades >= 2).astype(int)).astype(int),
        "severe_ordinal_error": (np.abs(preds - grades) > 1).astype(int),
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(npz_path).stem

    # 1. LTT & Mondrian (exclude Reject / pending_raw_iqa from Mondrian subgroup calibration)
    ltt_rows, mondrian_frames = [], []
    keep_m, excl_counts = filter_allowed_quality_tiers(tiers, tuple(cal_cfg["mondrian"]["allowed_tiers"]))
    groups = make_subgroup_keys(tiers, datasets)
    for err_name, err_vec in err_defs.items():
        for alpha in cal_cfg["ltt"]["alphas"]:
            for delta in cal_cfg["ltt"]["deltas"]:
                t = select_threshold(s_cal, err_vec[cal_mask], float(alpha), float(delta), grid)
                res = apply_gate(s_test, err_vec[test_mask], t)
                val = validity_check(
                    scaler(scores_raw),
                    err_vec,
                    float(alpha),
                    float(delta),
                    grid,
                    n_resplits=int(cal_cfg["ltt"]["n_resplits"]),
                    seed=int(cal_cfg["ltt"]["seed"]),
                )
                ltt_rows.append({"risk_type": err_name, "alpha": alpha, "delta": delta, **res, **val})

                m_cal = cal_mask & keep_m
                m_test = test_mask & keep_m
                if m_cal.any() and m_test.any():
                    df_m, summary = evaluate_marginal_vs_mondrian(
                        scaler(scores_raw[m_cal]), err_vec[m_cal], groups[m_cal],
                        scaler(scores_raw[m_test]), err_vec[m_test], groups[m_test],
                        alpha=float(alpha), delta=float(delta), grid=grid,
                        min_cal_per_group=int(cal_cfg["mondrian"]["min_cal_per_group"]),
                    )
                    df_m["risk_type"] = err_name
                    df_m["marginal_unsafe_cells"] = summary["marginal_unsafe_cells"]
                    df_m["mondrian_unsafe_cells"] = summary["mondrian_unsafe_cells"]
                    df_m["excluded_reject"] = excl_counts["Reject"]
                    df_m["excluded_pending_raw_iqa"] = excl_counts["pending_raw_iqa"]
                    mondrian_frames.append(df_m)

    ltt_csv = out_dir / f"{stem}_ltt.csv"
    pd.DataFrame(ltt_rows).to_csv(ltt_csv, index=False)

    mondrian_csv = out_dir / f"{stem}_mondrian.csv"
    df_mondrian = pd.concat(mondrian_frames, ignore_index=True) if mondrian_frames else pd.DataFrame()
    df_mondrian.to_csv(mondrian_csv, index=False)

    # 2. Ordinal Conformal Prediction (OCP)
    ocp_rows = []
    cal_ocp = ocp_nonconformity_scores(probs[cal_mask], grades[cal_mask])
    for target_cov in cal_cfg["ordinal_cp"]["coverage_targets"]:
        alpha = round(1.0 - float(target_cov), 6)
        q_hat = conformal_quantile(cal_ocp, alpha)
        res = evaluate_ocp(probs[test_mask], grades[test_mask], q_hat)
        ocp_rows.append({"target_coverage": target_cov, "subgroup": "marginal", **res})
        m_ocp = mondrian_ocp(
            probs[cal_mask], grades[cal_mask], groups[cal_mask],
            probs[test_mask], grades[test_mask], groups[test_mask],
            alpha=alpha,
        )
        for g_name, g_res in m_ocp.items():
            ocp_rows.append({"target_coverage": target_cov, "subgroup": g_name, **g_res})

    ocp_csv = out_dir / f"{stem}_ocp.csv"
    pd.DataFrame(ocp_rows).to_csv(ocp_csv, index=False)

    # 3. Overall DR Metrics + Per-Dataset Breakdown (including IDRiD n=100 primary vs n=103 all)
    dr_m = compute_dr_metrics(probs[test_mask], grades[test_mask], preds[test_mask])
    boot = paired_bootstrap_ci(
        err_defs["referable_error"][test_mask],
        np.zeros_like(err_defs["referable_error"][test_mask]),
        n_boot=int(cal_cfg["ordinal_cp"]["n_bootstrap"]),
        seed=int(cal_cfg["ordinal_cp"]["bootstrap_seed"]),
    )
    metrics_csv = out_dir / f"{stem}_metrics.csv"
    pd.DataFrame([{**dr_m, "ref_err_ci_low": boot["ci_low"], "ref_err_ci_high": boot["ci_high"]}]).to_csv(metrics_csv, index=False)

    per_ds_summary: dict[str, dict[str, Any]] = {}
    image_ids = z["image_ids"].astype(str) if "image_ids" in z else np.array([f"img_{i}" for i in range(n)])
    idrid_exclusions = frozenset({"idrid_IDRiD_088", "idrid_IDRiD_089", "idrid_IDRiD_091", "IDRiD_088", "IDRiD_089", "IDRiD_091"})
    for ds_name in sorted(set(datasets)):
        ds_mask = (datasets == ds_name) & (test_mask if (datasets == ds_name).sum() > 0 else True)
        if not ds_mask.any():
            ds_mask = datasets == ds_name
        if ds_name.lower() == "idrid":
            all_m = compute_dr_metrics(probs[ds_mask], grades[ds_mask], preds[ds_mask])
            per_ds_summary["idrid_all_n103"] = {"n": int(ds_mask.sum()), **all_m}
            prim_mask = ds_mask & np.array([iid not in idrid_exclusions for iid in image_ids])
            if prim_mask.any():
                prim_m = compute_dr_metrics(probs[prim_mask], grades[prim_mask], preds[prim_mask])
                per_ds_summary["idrid_primary_n100"] = {"n": int(prim_mask.sum()), **prim_m}
        else:
            per_ds_summary[ds_name] = {"n": int(ds_mask.sum()), **compute_dr_metrics(probs[ds_mask], grades[ds_mask], preds[ds_mask])}

    # 4. Auto-save timestamped Markdown + JSON summary under results/diagnostics/
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    summary_payload = {
        "stem": stem,
        "timestamp": ts,
        "overall_test": {**dr_m, "ref_err_ci_low": boot["ci_low"], "ref_err_ci_high": boot["ci_high"]},
        "per_dataset": per_ds_summary,
    }
    summary_json = diag_dir / f"eval_summary_{stem}_{ts}.json"
    summary_md = diag_dir / f"eval_summary_{stem}_{ts}.md"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    md_lines = [f"# Eval Summary: `{stem}`", f"Generated: {ts} UTC", ""]
    md_lines.append(f"- Overall test: QWK=`{dr_m['qwk']:.4f}`, MacroF1=`{dr_m['macro_f1']:.4f}`, RefAUROC=`{dr_m['referable_auroc']:.4f}`")
    for ds_k, ds_v in per_ds_summary.items():
        md_lines.append(f"- **{ds_k}** (`n={ds_v['n']}`): QWK=`{ds_v['qwk']:.4f}`, RefAUROC=`{ds_v['referable_auroc']:.4f}`, SevAUROC=`{ds_v['severe_auroc']:.4f}`")
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "ltt": ltt_csv,
        "mondrian": mondrian_csv,
        "ocp": ocp_csv,
        "metrics": metrics_csv,
        "summary_md": summary_md,
        "summary_json": summary_json,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphDR Evaluation & Certification Runner")
    parser.add_argument("--ablation", default="A4_full_dual_stream")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=None)
    parser.add_argument("--allow-messidor2-final-once", action="store_true")
    args = parser.parse_args()

    cfg = load_configs(experiments_config_path=args.config)
    paths = get_paths(cfg)
    if args.allow_messidor2_final_once:
        print("[eval_runner] Running QUARANTINED Messidor-2 final once-only inference...")
    npz_path = infer_and_save_npz(cfg, paths, args.ablation, args.seed, allow_messidor2_final_once=args.allow_messidor2_final_once)
    run_certification_from_npz(npz_path, paths.results, cfg, allow_messidor2_final_once=args.allow_messidor2_final_once)


if __name__ == "__main__":
    main()
