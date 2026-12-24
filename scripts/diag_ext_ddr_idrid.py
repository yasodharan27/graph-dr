"""Read-only external diagnostic for seed-42 runs on DDR and IDRiD ONLY.

Strictly read-only:
  - Loads `best.pt` for A1_retfound_lora, A2_retfound_phaseat, A4_full_dual_stream (seed 42)
  - Restores train-split graph normalization stats before inference
  - Evaluates ONLY DDR (primary 3,540 & broader 3,725) and IDRiD (103)
  - NEVER touches Messidor-2, configs, checkpoints, or training files
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from graph_dr.frontend.preprocess import extract_ddr_tar, preprocess_array, retry_io
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.graph_stream.vessel_to_graph import dummy_graph
from graph_dr.ops.colab_runner import get_paths, load_configs
from graph_dr.ops.manifests import load_manifest
from graph_dr.train import (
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


class _ExternalEvalDataset(Dataset):
    """Reads preprocessed Drive PNGs or local tar/raw images (applying deterministic Stage-2 once if raw)."""

    def __init__(self, df, preprocessed_dir: str | Path, graph_lookup: dict, local_ddr_dir: Path | None, img_size: int = 224):
        self.df = df.reset_index(drop=True)
        self.prep_dir = Path(preprocessed_dir)
        self.graph_lookup = graph_lookup
        self.local_ddr_dir = local_ddr_dir
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        iid = str(row["image_id"])
        grade = int(row["grade"])
        ds_name = str(row["dataset"]).lower()

        bgr = None
        if ds_name == "ddr" and self.local_ddr_dir is not None and row.get("source_kind") == "tar_member":
            raw_name = str(row["raw_path"])
            cand = self.local_ddr_dir / "DR_grading" / "test" / raw_name
            if not cand.exists():
                cand = self.local_ddr_dir / raw_name
            raw_bgr = cv2.imread(str(cand))
            if raw_bgr is not None:
                bgr = preprocess_array(raw_bgr, is_preprocessed=False)
        if bgr is None:
            prep_p = self.prep_dir / f"{iid}.png"
            if prep_p.exists():
                bgr = retry_io(lambda: cv2.imread(str(prep_p)))
            elif pd_notna(row.get("raw_path")):
                raw_bgr = retry_io(lambda: cv2.imread(str(row["raw_path"])))
                if raw_bgr is not None:
                    bgr = preprocess_array(raw_bgr, is_preprocessed=False)

        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        else:
            img_t = torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32)

        g = self.graph_lookup.get(iid) or dummy_graph(image_id=iid)
        return img_t, g, grade, iid


def pd_notna(val) -> bool:
    return val is not None and not (isinstance(val, float) and np.isnan(val))


def _print_metrics(tag: str, logits: np.ndarray, y_true: np.ndarray) -> None:
    probs, preds = decode_corn_logits(logits)
    cond_p = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    cum_p = np.cumprod(cond_p, axis=1)

    qwk = float(cohen_kappa_score(y_true, preds, weights="quadratic", labels=[0, 1, 2, 3, 4]))
    mae = float(np.abs(preds - y_true).mean())
    ece = compute_ece(probs, y_true)
    aurocs = [float(roc_auc_score((y_true >= k + 1).astype(int), cum_p[:, k])) for k in range(4)]

    print(f"[{tag}] n={len(y_true)} | QWK={qwk:.4f} | MAE={mae:.4f} | ECE={ece:.4f} | MeanAUROC={np.mean(aurocs):.4f}")
    print("  Cut AUROCs (>=1..>=4):", [round(a, 4) for a in aurocs])
    print("  Mean P(>=k):", [round(float(cum_p[:, k].mean()), 4) for k in range(4)], "| True prev:", [round(float((y_true >= k + 1).mean()), 4) for k in range(4)])
    print("  Pred counts:", np.bincount(preds, minlength=5).tolist(), "| True counts:", np.bincount(y_true, minlength=5).tolist())
    print("  Confusion (rows=true 0..4, cols=pred 0..4):\n", confusion_matrix(y_true, preds, labels=[0, 1, 2, 3, 4]))


@torch.no_grad()
def run_ext_diagnostics(ablations: tuple[str, ...] = ("A1_retfound_lora", "A2_retfound_phaseat", "A4_full_dual_stream"), seed: int = 42) -> None:
    cfg = load_configs()
    paths = get_paths(cfg)
    exp = cfg["experiments"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_df = load_manifest(paths.master_manifest_path, datasets=["aptos2019", "eyepacs"], splits=["train"], caller_context="diag_ext_norm")
    ext_df = load_manifest(paths.master_manifest_path, datasets=["ddr", "idrid"], splits=["test"], caller_context="diag_ext_ddr_idrid")

    local_ddr_dir = None
    ddr_rows = ext_df[ext_df["dataset"].str.lower() == "ddr"]
    if not ddr_rows.empty and (ddr_rows["source_kind"] == "tar_member").any() and Path(paths.ddr_tar_path).exists():
        local_ddr_dir = extract_ddr_tar(paths.ddr_tar_path, paths.local_ddr_raw)

    any_graph = any(exp["ablations"][ab]["use_graph"] for ab in ablations)
    local_g_dir = str(Path(paths.local_root) / "local_graphs")
    graph_lookup = load_graph_lookup(paths.graph_cache, local_graph_dir=local_g_dir) if any_graph else {}

    img_size = int(exp["semantic_stream"].get("img_size", 224))
    bs = int(exp["training"]["batch_size"])

    datasets = {}
    for ds_name in ("ddr", "idrid"):
        sub = ext_df[ext_df["dataset"].str.lower() == ds_name].reset_index(drop=True)
        ds = _ExternalEvalDataset(sub, paths.preprocessed_cache, graph_lookup, local_ddr_dir, img_size=img_size)
        datasets[ds_name] = (sub, DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate_graph_dr_batch))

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
        print(f"\n==================== {ablation} (seed={seed}, best_ep={ckpt.get('epoch', '?')}) ====================")

        for ds_name, (sub_df, loader) in datasets.items():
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
            if ds_name == "ddr" and "ddr_is_primary" in sub_df.columns:
                prim_mask = sub_df["ddr_is_primary"].astype(bool).to_numpy()
                _print_metrics("ddr_primary", logits[prim_mask], y_true[prim_mask])
                _print_metrics("ddr_broader", logits, y_true)
            else:
                _print_metrics(ds_name, logits, y_true)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_ext_diagnostics(seed=args.seed)
