"""Read-only C5 explainability renderer: Vessel graph + Top-K lesions + Top cross-attention edges.

Mirrors `scripts/render_vessel_graphs.py` on the same 6 Grade 0-4 IDRiD/APTOS samples:
  - Panel 1: Preprocessed 512x512 fundus image + C5 predicted grade / referable DR probability
  - Panel 2: Vessel graph + Top-K (K=32) discovered lesion circles sized & colored by confidence
  - Panel 3: Top highest-attention Vessel-Lesion cross-attention edges overlaid on fundus image
Saves 300-DPI PNGs under `results/diagnostics/c5_explanations/` and uploads via `rclone`
to `GraphDR/results/diagnostics/c5_explanations/` unless `--skip-upload` is set.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.models.dinov2_coupled_gat import DINOv2CoupledGATModel
from graph_dr.ops.colab_runner import load_configs
from graph_dr.ops.manifests import assert_no_quarantined

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from render_vessel_graphs import GRADE_NAMES, _ensure_rclone_exe, _fetch_assets_locally, _pick_samples, _rclone_copy


def render_c5_three_panel(
    sample: dict,
    rgb: np.ndarray,
    graph_data: Any,
    model: DINOv2CoupledGATModel,
    out_png: Path,
    device: torch.device,
    top_edges: int = 20,
) -> None:
    """Run C5 inference with `return_explain=True` and save 300-DPI 3-panel explainability PNG."""
    h, w = rgb.shape[:2]
    img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    gx = graph_data.x.float().to(device)
    gei = graph_data.edge_index.long().to(device)
    gea = graph_data.edge_attr.float().to(device) if graph_data.edge_attr is not None else torch.zeros((0, 5), device=device)
    gb = torch.zeros(gx.size(0), dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        out = model.forward_with_features(
            images=img_t,
            graph_x=gx,
            graph_edge_index=gei,
            graph_edge_attr=gea,
            graph_batch=gb,
            return_explain=True,
        )

    probs, preds = decode_corn_logits(out["logits"])
    pred_grade = int(preds[0])
    ref_prob = float(probs[0, 2:].sum())
    explain = out["explain"]
    l_coords = explain["lesion_coords"][0].numpy()  # (K, 2) in [0, 1]
    l_conf = explain["lesion_confidence"][0].numpy()  # (K,)
    cross_edges = explain["top_cross_edges"][0][:top_edges]

    x_feat = graph_data.x.detach().cpu().numpy()
    ei = graph_data.edge_index.detach().cpu().numpy()
    xs_px = x_feat[:, 0] * max(1.0, float(w - 1))
    ys_px = x_feat[:, 1] * max(1.0, float(h - 1))

    v_segments = []
    if ei.shape[1] > 0:
        for idx_e in range(ei.shape[1]):
            u, v = int(ei[0, idx_e]), int(ei[1, idx_e])
            if u < v:
                v_segments.append([(xs_px[u], ys_px[u]), (xs_px[v], ys_px[v])])

    lx_px = l_coords[:, 0] * max(1.0, float(w - 1))
    ly_px = l_coords[:, 1] * max(1.0, float(h - 1))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Input Fundus + Prediction
    axes[0].imshow(rgb)
    axes[0].set_title(
        f"Fundus (512×512) · True G{sample['grade']}\n"
        f"Pred: G{pred_grade} ({GRADE_NAMES.get(pred_grade, str(pred_grade))}) · P(ref)={ref_prob:.2f}",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    axes[0].axis("off")

    # Panel 2: Vessel Graph + Top-K Discovered Lesion Nodes
    axes[1].imshow(rgb)
    if v_segments:
        axes[1].add_collection(LineCollection(v_segments, colors="#00E5FF", linewidths=0.75, alpha=0.55))
    sc_l = axes[1].scatter(
        lx_px,
        ly_px,
        c=l_conf,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=max(0.5, float(l_conf.max())),
        s=30.0 + 180.0 * (l_conf ** 2),
        edgecolors="#FFFFFF",
        linewidths=0.7,
        alpha=0.90,
        zorder=4,
    )
    cbar2 = fig.colorbar(sc_l, ax=axes[1], fraction=0.042, pad=0.03)
    cbar2.set_label("Lesion Conf", fontsize=8.0)
    cbar2.ax.tick_params(labelsize=7.5)
    axes[1].set_title(
        f"Vessel Graph + Top-{len(l_conf)} Lesion Tokens\n(Cyan Vessels · Scaled Lesion Evidence)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    axes[1].axis("off")

    # Panel 3: Top Cross-Attention Vessel <-> Lesion Edges on Fundus
    axes[2].imshow(rgb)
    if v_segments:
        axes[2].add_collection(LineCollection(v_segments, colors="#00E5FF", linewidths=0.5, alpha=0.30))

    cross_segs, cross_atts = [], []
    for ce in cross_edges:
        sx, sy = ce["src_coord"][0] * max(1.0, float(w - 1)), ce["src_coord"][1] * max(1.0, float(h - 1))
        dx, dy = ce["dst_coord"][0] * max(1.0, float(w - 1)), ce["dst_coord"][1] * max(1.0, float(h - 1))
        cross_segs.append([(sx, sy), (dx, dy)])
        cross_atts.append(float(ce["attention"]))

    if cross_segs:
        att_arr = np.asarray(cross_atts, dtype=np.float32)
        vmax_a = max(1e-3, float(att_arr.max()))
        lc_c = LineCollection(
            cross_segs,
            cmap="plasma",
            array=att_arr,
            linewidths=1.2 + 2.8 * (att_arr / vmax_a),
            alpha=0.90,
            zorder=4,
        )
        lc_c.set_clim(0.0, vmax_a)
        axes[2].add_collection(lc_c)
        cbar3 = fig.colorbar(lc_c, ax=axes[2], fraction=0.042, pad=0.03)
        cbar3.set_label("GATv2 Cross-Attn", fontsize=8.0)
        cbar3.ax.tick_params(labelsize=7.5)

    axes[2].scatter(lx_px, ly_px, s=22, c="#FFEB3B", edgecolors="#111827", linewidths=0.5, alpha=0.85, zorder=5)
    axes[2].set_title(
        f"Top-{len(cross_segs)} Vessel–Lesion Cross-Edges\n(Highest GATv2 Attention Links)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    axes[2].axis("off")

    fig.suptitle(
        f"C5 Coupled VFM-GAT Explainability · {sample['dataset'].upper()} · {sample['image_id']} (Grade {sample['grade']})",
        fontsize=13.0,
        fontweight="bold",
        color="#1F3864",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[c5_explain] Rendered {out_png.name} (pred=G{pred_grade}, cross_edges={len(cross_segs)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3-panel C5 explainability visualizations.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Local best.pt path (pulls from Drive if omitted)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remote", default="gdrive2")
    parser.add_argument("--config", default="configs/experiments_v2.yaml")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "results" / "diagnostics" / "c5_explanations")
    parser.add_argument("--work-dir", type=Path, default=_REPO_ROOT / "results" / "tmp_graph_preview")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    rclone_exe = _ensure_rclone_exe() if (not args.skip_upload or args.ckpt is None or not (args.work_dir / "master_manifest.parquet").exists()) else None
    args.work_dir.mkdir(parents=True, exist_ok=True)

    manifest_p = args.work_dir / "master_manifest.parquet"
    if not manifest_p.exists():
        print(f"[rclone] Pulling master_manifest.parquet from {args.remote}:GraphDR/manifests/...")
        _rclone_copy(rclone_exe, f"{args.remote}:GraphDR/manifests/master_manifest.parquet", str(args.work_dir))

    ckpt_p = args.ckpt
    if ckpt_p is None:
        ckpt_dir = args.work_dir / f"c5_seed{args.seed}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = ckpt_dir / "best.pt"
        if not ckpt_p.exists():
            drive_ckpt = f"{args.remote}:GraphDR/checkpoints/C5_dinov2_coupled_gat/seed_{args.seed}/best.pt"
            print(f"[rclone] Pulling {drive_ckpt}...")
            _rclone_copy(rclone_exe, drive_ckpt, str(ckpt_dir))

    df = pd.read_parquet(manifest_p)
    assert_no_quarantined(df, context="render_c5_explanations")
    samples = _pick_samples(df)
    graph_lookup, images = _fetch_assets_locally(samples, args.work_dir, args.remote, rclone_exe)

    cfg = load_configs(experiments_config_path=args.config)
    ab_cfg = cfg["experiments"]["ablations"]["C5_dinov2_coupled_gat"]
    sem_cfg = {**cfg["experiments"]["semantic_stream"], **ab_cfg.get("semantic_overrides", {})}
    vg_cfg = cfg["experiments"]["vessel_graph"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DINOv2CoupledGATModel(
        backbone_name=str(sem_cfg.get("backbone", "vit_small_patch14_reg4_dinov2.lvd142m")),
        pretrained=not args.no_pretrained,
        backbone_img_size=int(sem_cfg.get("backbone_img_size", 518)),
        lora_r=int(sem_cfg.get("lora_r", 8)),
        lora_alpha=int(sem_cfg.get("lora_alpha", 16)),
        lora_dropout=float(sem_cfg.get("lora_dropout", 0.05)),
        unfreeze_last_blocks=int(sem_cfg.get("unfreeze_last_blocks", 4)),
        grad_checkpointing=False,
        vessel_in_dim=int(vg_cfg["node_in_dim"]),
        edge_in_dim=int(vg_cfg["edge_in_dim"]),
        node_hidden_dim=int(sem_cfg.get("node_hidden_dim", 192)),
        gat_heads=int(sem_cfg.get("gat_heads", 4)),
        gat_layers=int(sem_cfg.get("gat_layers", 2)),
        top_k_lesions=int(sem_cfg.get("top_k_lesions", 32)),
        knn_vessel=int(sem_cfg.get("knn_vessel", 4)),
        embed_dim=int(sem_cfg.get("embed_dim", 256)),
    ).to(device)

    state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])

    saved_pngs: list[Path] = []
    for s in samples:
        iid = s["image_id"]
        out_png = args.out_dir / f"c5_explain_grade{s['grade']}_{iid}.png"
        render_c5_three_panel(s, images[iid], graph_lookup[iid], model, out_png, device)
        saved_pngs.append(out_png)

    if not args.skip_upload:
        drive_dst = f"{args.remote}:GraphDR/results/diagnostics/c5_explanations"
        print(f"[rclone] Uploading {len(saved_pngs)} PNGs -> {drive_dst}/")
        for p in saved_pngs:
            _rclone_copy(rclone_exe, str(p), drive_dst)
        chk = subprocess.run([rclone_exe, "lsl", drive_dst], capture_output=True, text=True, check=True)
        print(chk.stdout)


if __name__ == "__main__":
    main()
