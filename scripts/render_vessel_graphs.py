"""Read-only vessel graph visualization script (does NOT touch training code, checkpoints, or Messidor-2).

Selects 6 representative retinal samples (IDRiD Grades 0-4 + 1 APTOS Grade 4 sample),
loads their cached PyG `.pt` graphs (`GraphDR/cache/graphs/`) and 512x512 fundus images,
renders 300-DPI 3-panel figures:
  - Panel 1: Preprocessed 512x512 fundus image
  - Panel 2: Vessel graph edges + nodes (endpoints vs bifurcations) overlaid on fundus image
  - Panel 3: Standalone vascular topology graph with node count, edge count, and grade title
Saves PNGs under `results/diagnostics/vessel_graph_previews/` and uploads via `rclone`
to `GraphDR/results/diagnostics/vessel_graph_previews/`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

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

from graph_dr.frontend.preprocess import preprocess_array
from graph_dr.ops.manifests import assert_no_quarantined

GRADE_NAMES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}


def _ensure_rclone_exe() -> str:
    found = shutil.which("rclone")
    if found:
        return found
    win_link = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "rclone.exe"
    if win_link.exists():
        return str(win_link)
    raise FileNotFoundError("rclone binary not found on PATH or WinGet Links.")


def _rclone_copy(rclone_exe: str, src: str, dst_dir: str) -> None:
    cmd = [rclone_exe, "copy", src, dst_dir]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"rclone copy failed ({src} -> {dst_dir}): {r.stderr[-400:]}")


def _pick_samples(df: pd.DataFrame) -> list[dict]:
    assert_no_quarantined(df, context="render_vessel_graphs")
    samples: list[dict] = []

    # 1. Pick one Good-tier sample per Grade 0..4 from IDRiD
    id_df = df[df["dataset"].str.lower() == "idrid"]
    for g in range(5):
        sub = id_df[(id_df["grade"] == g) & (id_df["quality_tier"] == "Good")]
        if sub.empty:
            sub = id_df[id_df["grade"] == g]
        if not sub.empty:
            idx = int(sub.index[0])
            row = sub.iloc[0]
            samples.append({
                "row_idx": idx,
                "chunk_id": idx // 1000,
                "image_id": str(row["image_id"]),
                "dataset": "idrid",
                "grade": int(row["grade"]),
                "quality_tier": str(row.get("quality_tier", "Good")),
                "raw_path": str(row.get("raw_path", "")),
            })

    # 2. Add 1 APTOS Grade-4 sample (with raw image available) for cross-dataset visual comparison
    ap_df = df[df["dataset"].str.lower() == "aptos2019"]
    ap_sub = ap_df[(ap_df["grade"] == 4) & (ap_df["quality_tier"] == "Good")]
    if ap_sub.empty:
        ap_sub = ap_df[ap_df["grade"] == 4]
    if not ap_sub.empty:
        idx = int(ap_sub.index[0])
        row = ap_sub.iloc[0]
        samples.append({
            "row_idx": idx,
            "chunk_id": idx // 1000,
            "image_id": str(row["image_id"]),
            "dataset": "aptos2019",
            "grade": int(row["grade"]),
            "quality_tier": str(row.get("quality_tier", "Good")),
            "raw_path": str(row.get("raw_path", "")),
        })

    return samples


def _load_graph_chunk(pt_path: Path) -> dict:
    """Load cached PyG `graphs_chunk_*.pt` even if `torch_geometric` is not installed locally."""
    class _FlexStub:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, st):
            if isinstance(st, dict):
                self.__dict__.update(st)

    class _FlexMod(types.ModuleType):
        def __getattr__(self, name: str):
            cls = type(name, (_FlexStub,), {})
            setattr(self, name, cls)
            return cls

    try:
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:
        if "torch_geometric" not in str(exc):
            raise
        for mod_name in (
            "torch_geometric",
            "torch_geometric.data",
            "torch_geometric.data.data",
            "torch_geometric.data.storage",
        ):
            sys.modules.setdefault(mod_name, _FlexMod(mod_name))
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)

    out = {}
    for k, g in raw.items():
        if hasattr(g, "_store") and hasattr(g._store, "_mapping"):
            m = g._store._mapping
            out[k] = SimpleNamespace(
                x=m.get("x"),
                edge_index=m.get("edge_index"),
                edge_attr=m.get("edge_attr"),
                image_id=m.get("image_id", k),
            )
        else:
            out[k] = g
    return out


def _fetch_assets_locally(samples: list[dict], work_dir: Path, remote: str, rclone_exe: str) -> tuple[dict, dict[str, np.ndarray]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    img_dir = work_dir / "images"
    pt_dir = work_dir / "graphs"
    img_dir.mkdir(exist_ok=True)
    pt_dir.mkdir(exist_ok=True)

    # Pull required graph chunks only (~35MB each)
    chunks_needed = sorted({s["chunk_id"] for s in samples})
    graph_lookup: dict = {}
    for cid in chunks_needed:
        cname = f"graphs_chunk_{cid:04d}.pt"
        local_pt = pt_dir / cname
        if not local_pt.exists():
            print(f"[rclone] Pulling {cname}...")
            _rclone_copy(rclone_exe, f"{remote}:GraphDR/cache/graphs/{cname}", str(pt_dir))
        chunk = _load_graph_chunk(local_pt)
        graph_lookup.update(chunk)

    # Pull preprocessed PNGs (or raw APTOS photo and preprocess deterministically)
    images: dict[str, np.ndarray] = {}
    for s in samples:
        iid = s["image_id"]
        cached_rgb = img_dir / f"{iid}_512.png"
        if cached_rgb.exists():
            bgr = cv2.imread(str(cached_rgb))
            images[iid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            continue

        if s["dataset"] == "idrid":
            fname = f"{iid}.png"
            _rclone_copy(rclone_exe, f"{remote}:GraphDR/cache/preprocessed/{fname}", str(img_dir))
            raw_bgr = cv2.imread(str(img_dir / fname))
            rgb = cv2.cvtColor(cv2.resize(raw_bgr, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            cv2.imwrite(str(cached_rgb), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            images[iid] = rgb
        else:
            # Read-only fetch of single APTOS raw image -> deterministic preprocess_array (512x512 RGB)
            drive_rel = s["raw_path"].replace("/content/drive/MyDrive/", "")
            fname = Path(drive_rel).name
            _rclone_copy(rclone_exe, f"{remote}:{drive_rel}", str(img_dir))
            raw_bgr = cv2.imread(str(img_dir / fname))
            prep_bgr = preprocess_array(raw_bgr, is_preprocessed=False, image_size=512)
            cv2.imwrite(str(cached_rgb), prep_bgr)
            images[iid] = cv2.cvtColor(prep_bgr, cv2.COLOR_BGR2RGB)

    return graph_lookup, images


def render_three_panel(sample: dict, rgb: np.ndarray, graph_data, out_png: Path) -> None:
    """Render a 300-DPI 3-panel figure: Fundus | Graph Overlay | Standalone Topology."""
    h, w = rgb.shape[:2]
    x_feat = graph_data.x.detach().cpu().numpy()  # [x_norm, y_norm, deg, caliber, mean_prob, branch_dens]
    ei = graph_data.edge_index.detach().cpu().numpy()
    ea = graph_data.edge_attr.detach().cpu().numpy() if graph_data.edge_attr is not None else np.zeros((0, 5))

    xs_px = x_feat[:, 0] * max(1.0, float(w - 1))
    ys_px = x_feat[:, 1] * max(1.0, float(h - 1))
    degs = x_feat[:, 2]
    calibers = x_feat[:, 3]

    # Deduplicate undirected edges (u < v)
    segments = []
    edge_calibers = []
    edge_tort = []
    if ei.shape[1] > 0:
        for idx_e in range(ei.shape[1]):
            u, v = int(ei[0, idx_e]), int(ei[1, idx_e])
            if u < v:
                segments.append([(xs_px[u], ys_px[u]), (xs_px[v], ys_px[v])])
                if ea.shape[0] > idx_e:
                    edge_tort.append(float(np.clip(ea[idx_e, 2], 1.0, 3.0)))
                    edge_calibers.append(float(ea[idx_e, 3]))
                else:
                    edge_tort.append(1.0)
                    edge_calibers.append(1.0)

    n_nodes = int(x_feat.shape[0])
    n_edges = len(segments)
    is_bif = degs >= 3.0
    n_bif = int(is_bif.sum())
    n_end = int((~is_bif).sum())

    grade = sample["grade"]
    g_label = f"Grade {grade} ({GRADE_NAMES.get(grade, str(grade))})"

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Preprocessed 512x512 fundus image
    axes[0].imshow(rgb)
    axes[0].set_title(f"Preprocessed Fundus (512×512)\nIQA Tier: {sample['quality_tier']}", fontsize=11.5, fontweight="bold", pad=8)
    axes[0].axis("off")

    # Panel 2: Graph edges + nodes overlaid directly on fundus image
    axes[1].imshow(rgb)
    if segments:
        lc_overlay = LineCollection(segments, colors="#00E5FF", linewidths=0.85, alpha=0.72)
        axes[1].add_collection(lc_overlay)
    if n_end > 0:
        axes[1].scatter(xs_px[~is_bif], ys_px[~is_bif], s=8, c="#64B5F6", edgecolors="none", alpha=0.85, zorder=3)
    if n_bif > 0:
        axes[1].scatter(xs_px[is_bif], ys_px[is_bif], s=14 + 3.0 * np.clip(calibers[is_bif], 0, 5), c="#FF5252", edgecolors="#FFFFFF", linewidths=0.35, alpha=0.92, zorder=4)
    axes[1].set_title("Vessel Graph Overlay\n(Cyan Edges · Blue Endpoints · Red Bifurcations)", fontsize=11.0, fontweight="bold", pad=8)
    axes[1].axis("off")

    # Panel 3: Standalone vascular topology graph (colored by lumen caliber)
    ax3 = axes[2]
    ax3.set_facecolor("#0B1220")
    if segments:
        tort_arr = np.asarray(edge_tort, dtype=np.float32)
        lc_top = LineCollection(segments, cmap="cool", array=tort_arr, linewidths=1.05, alpha=0.85)
        lc_top.set_clim(1.0, 2.0)
        ax3.add_collection(lc_top)
    sc = ax3.scatter(
        xs_px,
        ys_px,
        c=np.clip(calibers, 0.0, 6.0),
        cmap="YlOrRd",
        vmin=0.0,
        vmax=5.0,
        s=np.where(is_bif, 18.0, 8.0),
        edgecolors="#E2E8F0",
        linewidths=0.25,
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax3, fraction=0.042, pad=0.03)
    cbar.set_label("Lumen Caliber (px)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)

    ax3.set_xlim(0, w)
    ax3.set_ylim(h, 0)  # match image y-down orientation
    ax3.set_aspect("equal")
    ax3.set_xticks([])
    ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.0)
    ax3.set_title(f"Standalone Topology | {g_label}\nNodes: {n_nodes} (Bif: {n_bif}) | Edges: {n_edges}", fontsize=11.0, fontweight="bold", pad=8)

    legend_handles = [
        Line2D([0], [0], color="#00E5FF", lw=1.5, label="Vessel Segment"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#64B5F6", markersize=5.5, label=f"Endpoint ({n_end})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FF5252", markeredgecolor="w", markersize=6.5, label=f"Bifurcation ({n_bif})"),
    ]
    axes[1].legend(handles=legend_handles, loc="lower left", fontsize=7.8, framealpha=0.78, facecolor="#0B1220", labelcolor="white", edgecolor="none")

    fig.suptitle(
        f"{sample['dataset'].upper()} · {sample['image_id']} · {g_label}",
        fontsize=13.5,
        fontweight="bold",
        color="#1F3864",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[rendered] {out_png.name} (nodes={n_nodes}, edges={n_edges}, bif={n_bif})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3-panel vessel graph previews and upload to Drive.")
    parser.add_argument("--remote", default="gdrive2", help="Configured rclone remote name")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "results" / "diagnostics" / "vessel_graph_previews")
    parser.add_argument("--work-dir", type=Path, default=_REPO_ROOT / "results" / "tmp_graph_preview")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    rclone_exe = _ensure_rclone_exe()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = args.work_dir / "master_manifest.parquet"
    if not manifest_p.exists():
        print(f"[rclone] Pulling master_manifest.parquet from {args.remote}:GraphDR/manifests/...")
        _rclone_copy(rclone_exe, f"{args.remote}:GraphDR/manifests/master_manifest.parquet", str(args.work_dir))

    df = pd.read_parquet(manifest_p)
    samples = _pick_samples(df)
    graph_lookup, images = _fetch_assets_locally(samples, args.work_dir, args.remote, rclone_exe)

    saved_pngs: list[Path] = []
    for s in samples:
        iid = s["image_id"]
        out_png = args.out_dir / f"vessel_graph_grade{s['grade']}_{iid}.png"
        render_three_panel(s, images[iid], graph_lookup[iid], out_png)
        saved_pngs.append(out_png)

    if not args.skip_upload:
        drive_dst = f"{args.remote}:GraphDR/results/diagnostics/vessel_graph_previews"
        print(f"[rclone] Uploading {len(saved_pngs)} PNGs -> {drive_dst}/")
        for p in saved_pngs:
            _rclone_copy(rclone_exe, str(p), drive_dst)
        chk = subprocess.run([rclone_exe, "lsl", drive_dst], capture_output=True, text=True, check=True)
        print(chk.stdout)


if __name__ == "__main__":
    main()
