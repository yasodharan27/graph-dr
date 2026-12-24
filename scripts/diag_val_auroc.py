"""Read-only dev-val diagnostic for seed-42 runs (APTOS val & EyePACS val ONLY).

Compares thresholded QWK (fixed 0.5) vs threshold-free CORN cut AUROCs,
calibration (ECE, mean P(>=k) vs prevalence), confusion matrices, and a
read-only cumulative-cutoff search on EyePACS val to separate calibration vs
representation gaps. Saves timestamped MD + JSON summaries under
`GraphDR/results/diagnostics/`. Does NOT modify checkpoints, configs, or touch
DDR/IDRiD/Messidor-2.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from graph_dr.frontend.preprocess import ShardFrameReader
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.ops.colab_runner import get_paths, load_configs
from graph_dr.ops.manifests import load_manifest
from graph_dr.train import (
    GraphDRDataset,
    build_model_from_config,
    collate_graph_dr_batch,
    compute_train_graph_norm_stats,
    load_graph_lookup,
)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return ece


def best_cutoff_qwk_diagnostic(cum_probs: np.ndarray, y_true: np.ndarray) -> tuple[float, list[float]]:
    """Read-only coordinate ascent over 4 CORN cumulative cutoffs to test calibration vs representation."""
    cuts = [0.5, 0.5, 0.5, 0.5]
    best_qwk = float(cohen_kappa_score(y_true, (cum_probs > 0.5).sum(axis=1), weights="quadratic", labels=[0, 1, 2, 3, 4]))
    grid = np.linspace(0.05, 0.95, 37)
    for _ in range(3):
        for k in range(4):
            best_t, best_k_qwk = cuts[k], best_qwk
            for t in grid:
                cand = list(cuts)
                cand[k] = float(t)
                preds = np.sum([cum_probs[:, j] > cand[j] for j in range(4)], axis=0)
                q = float(cohen_kappa_score(y_true, preds, weights="quadratic", labels=[0, 1, 2, 3, 4]))
                if q > best_k_qwk:
                    best_k_qwk, best_t = q, float(t)
            cuts[k] = best_t
            best_qwk = best_k_qwk
    return best_qwk, cuts


@torch.no_grad()
def run_val_diagnostics(
    ablations: tuple[str, ...] = ("A1_retfound_lora", "A2_retfound_phaseat", "A4_full_dual_stream"),
    seed: int = 42,
) -> dict:
    cfg = load_configs()
    paths = get_paths(cfg)
    exp = cfg["experiments"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_df = load_manifest(paths.master_manifest_path, datasets=["aptos2019", "eyepacs"], splits=["train"], caller_context="diag_train_norm")
    val_df = load_manifest(paths.master_manifest_path, datasets=["aptos2019", "eyepacs"], splits=["val"], caller_context="diag_val")

    any_graph = any(exp["ablations"][ab]["use_graph"] for ab in ablations)
    local_g_dir = str(Path(paths.local_root) / "local_graphs")
    graph_lookup = load_graph_lookup(paths.graph_cache, local_graph_dir=local_g_dir) if any_graph else {}

    img_size = int(exp["semantic_stream"].get("img_size", 224))
    shard_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2)
    bs = int(exp["training"]["batch_size"])

    val_loaders = {}
    for ds_name in ("aptos2019", "eyepacs"):
        sub = val_df[val_df["dataset"].str.lower() == ds_name].reset_index(drop=True)
        ds = GraphDRDataset(sub, paths.preprocessed_cache, graph_lookup, img_size=img_size, shard_reader=shard_reader, use_images=True, pin_shards=True)
        val_loaders[ds_name] = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate_graph_dr_batch)

    report: dict = {"seed": seed, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}
    md_lines = [f"# Dev-Val Diagnostics (seed={seed})", f"Generated: {report['timestamp']}", ""]

    for ablation in ablations:
        ckpt_p = Path(paths.checkpoints) / ablation / f"seed_{seed}" / "best.pt"
        if not ckpt_p.exists():
            print(f"[skip] Missing {ckpt_p}")
            continue

        model = build_model_from_config(cfg, ablation, use_stub=False).to(device)
        if model.graph_encoder is not None and graph_lookup:
            nm, ns, em, es = compute_train_graph_norm_stats(graph_lookup, train_df["image_id"].astype(str).tolist())
            model.graph_encoder.set_norm_stats(nm, ns, em, es)

        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        best_ep = ckpt.get("epoch", "?")
        print(f"\n==================== {ablation} (seed={seed}, best_ep={best_ep}) ====================")
        md_lines.append(f"## {ablation} (best_ep={best_ep})")
        report["models"][ablation] = {"best_epoch": best_ep, "datasets": {}}

        for ds_name, loader in val_loaders.items():
            all_logits, all_grades = [], []
            for batch in loader:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(
                        images=batch["images"].to(device, non_blocking=True),
                        graph_x=batch["graph_x"].to(device, non_blocking=True),
                        graph_edge_index=batch["graph_edge_index"].to(device, non_blocking=True),
                        graph_edge_attr=batch["graph_edge_attr"].to(device, non_blocking=True),
                        graph_batch=batch["graph_batch"].to(device, non_blocking=True),
                    )
                all_logits.append(lg.float().cpu().numpy())
                all_grades.append(batch["grades"].numpy())

            logits = np.concatenate(all_logits, axis=0)
            y_true = np.concatenate(all_grades, axis=0)
            probs, preds = decode_corn_logits(logits)
            cond_p = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
            cum_p = np.cumprod(cond_p, axis=1)

            qwk = float(cohen_kappa_score(y_true, preds, weights="quadratic", labels=[0, 1, 2, 3, 4]))
            mae = float(np.abs(preds - y_true).mean())
            ece = compute_ece(probs, y_true)
            aurocs = [round(float(roc_auc_score((y_true >= k + 1).astype(int), cum_p[:, k])), 4) for k in range(4)]
            mean_auroc = float(np.mean(aurocs))
            cm = confusion_matrix(y_true, preds, labels=[0, 1, 2, 3, 4])

            ds_entry = {
                "n": int(len(y_true)),
                "qwk": round(qwk, 4),
                "mae": round(mae, 4),
                "ece": round(ece, 4),
                "mean_auroc": round(mean_auroc, 4),
                "cut_aurocs": aurocs,
                "mean_p_ge": [round(float(cum_p[:, k].mean()), 4) for k in range(4)],
                "true_prev_ge": [round(float((y_true >= k + 1).mean()), 4) for k in range(4)],
                "pred_counts": np.bincount(preds, minlength=5).tolist(),
                "true_counts": np.bincount(y_true, minlength=5).tolist(),
                "confusion_matrix": cm.tolist(),
            }

            print(f"[{ds_name}] n={len(y_true)} | QWK={qwk:.4f} | MAE={mae:.4f} | ECE={ece:.4f} | MeanAUROC={mean_auroc:.4f}")
            print("  Cut AUROCs (>=1..>=4):", aurocs)
            print("  Mean P(>=k):", ds_entry["mean_p_ge"], "| True prev:", ds_entry["true_prev_ge"])
            print("  Pred counts:", ds_entry["pred_counts"], "| True counts:", ds_entry["true_counts"])
            print("  Confusion (rows=true 0..4, cols=pred 0..4):\n", cm)

            md_lines.append(f"- **{ds_name}** (`n={len(y_true)}`): QWK=`{qwk:.4f}`, MAE=`{mae:.4f}`, ECE=`{ece:.4f}`, MeanAUROC=`{mean_auroc:.4f}`, Cuts=`{aurocs}`")

            if ds_name == "eyepacs":
                opt_qwk, opt_cuts = best_cutoff_qwk_diagnostic(cum_p, y_true)
                ds_entry["tuned_qwk_diag"] = round(opt_qwk, 4)
                ds_entry["tuned_cuts_diag"] = [round(c, 3) for c in opt_cuts]
                print(f"  [Diag] EyePACS cutoff-tuned QWK={opt_qwk:.4f} (vs fixed 0.5={qwk:.4f}) at cuts={ds_entry['tuned_cuts_diag']}")
                md_lines.append(f"  - EyePACS cutoff-tuned QWK=`{opt_qwk:.4f}` at cuts=`{ds_entry['tuned_cuts_diag']}`")

            report["models"][ablation]["datasets"][ds_name] = ds_entry
        md_lines.append("")

    diag_dir = Path(paths.results) / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    json_p = diag_dir / f"diag_val_auroc_seed{seed}_{ts}.json"
    md_p = diag_dir / f"diag_val_auroc_seed{seed}_{ts}.md"
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {md_p}\n[saved] {json_p}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_val_diagnostics(seed=args.seed)
