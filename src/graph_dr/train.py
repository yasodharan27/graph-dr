"""Resumable training loop for GraphDR ablations (A1-A4) across seeds [42, 123, 2026].

Features:
  - Joint 1:2 APTOS:EyePACS epoch sampling (`manifests.build_joint_epoch_indices`)
  - FP16 AMP + gradient accumulation (T4 16GB VRAM safe)
  - AdamW with differential LRs + ReduceLROnPlateau
  - Early stopping on mean(APTOS val QWK, EyePACS val QWK)
  - Per-epoch checkpointing (`last.pt` + `best.pt`) and resume from `last.pt`
  - Multi-account lock/heartbeat integration via `colab_runner.py`
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from graph_dr.data.kfold import load_fold_manifests
from graph_dr.data.transforms import augment_rgb_and_graph
from graph_dr.eval.metrics import compute_dr_metrics
from graph_dr.frontend.preprocess import ShardFrameReader, retry_io
from graph_dr.fusion_head.corn_head import (
    PREREGISTERED_CLASS_WEIGHTS,
    corn_loss,
    decode_corn_logits,
)
from graph_dr.fusion_head.cross_modal import CrossModalFusion, GraphDRModel
from graph_dr.graph_stream.gat_encoder import VascularGATEncoder
from graph_dr.graph_stream.vessel_to_graph import dummy_graph
from graph_dr.ops.colab_runner import (
    GraphDRPaths,
    classify_error,
    load_runtime_overrides,
    record_oom_override,
    run_job_queue,
    write_status_files,
)
from graph_dr.ops.manifests import (
    assert_no_quarantined,
    build_shard_grouped_epoch_indices,
    load_manifest,
)
from graph_dr.models.dinov2_coupled_gat import DINOv2CoupledGATModel
from graph_dr.semantic_stream.convnext_encoder import ConvNeXtSemanticEncoder
from graph_dr.semantic_stream.phase_at import generate_phase_adversarial, phase_at_loss
from graph_dr.semantic_stream.retfound_peft import RETFoundLoRAEncoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_graph_lookup(
    graph_cache_dir: str | Path,
    local_graph_dir: str | Path | None = "/content/local_graphs",
) -> dict[str, Any]:
    """Copy `graphs_chunk_*.pt` once to local disk (if writable) and load with `weights_only=False`."""
    cache_dir = Path(graph_cache_dir)
    lookup: dict[str, Any] = {}
    if not cache_dir.exists():
        return lookup

    src_files = sorted(cache_dir.glob("graphs_chunk_*.pt"))
    read_files = src_files
    if local_graph_dir is not None and src_files:
        try:
            l_dir = Path(local_graph_dir)
            l_dir.mkdir(parents=True, exist_ok=True)
            copied = []
            for src in src_files:
                dst = l_dir / src.name
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    retry_io(lambda s=src, d=dst: shutil.copy2(str(s), str(d)))
                copied.append(dst)
            read_files = copied
        except OSError:
            read_files = src_files

    for pt_file in read_files:
        chunk = torch.load(pt_file, map_location="cpu", weights_only=False)
        if isinstance(chunk, dict):
            lookup.update(chunk)
    return lookup


def compute_train_graph_norm_stats(
    graph_lookup: dict[str, Any],
    train_image_ids: list[str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute train-split-only node & edge standardization stats (with tortuosity/length clipping)."""
    xs, eas = [], []
    for iid in train_image_ids:
        g = graph_lookup.get(iid)
        if g is None:
            continue
        if g.x.numel() > 0:
            xs.append(g.x.float())
        if g.edge_attr is not None and g.edge_attr.numel() > 0:
            ea = g.edge_attr.float().clone()
            ea[:, 0:2] = ea[:, 0:2].clamp(max=1024.0)
            ea[:, 2] = ea[:, 2].clamp(max=10.0)
            eas.append(ea)

    if xs:
        x_all = torch.cat(xs, dim=0)
        n_mean, n_std = x_all.mean(dim=0), x_all.std(dim=0).clamp(min=1e-6)
    else:
        n_mean, n_std = torch.zeros(6), torch.ones(6)

    if eas:
        e_all = torch.cat(eas, dim=0)
        e_mean, e_std = e_all.mean(dim=0), e_all.std(dim=0).clamp(min=1e-6)
    else:
        e_mean, e_std = torch.zeros(5), torch.ones(5)

    return n_mean, n_std, e_mean, e_std


def _augment_rgb_tensor(img_t: torch.Tensor) -> torch.Tensor:
    """Train-only J-crop style augmentation: random flip, rot90, and mild brightness/contrast."""
    aug_img, _ = augment_rgb_and_graph(img_t, None, sync_graph_coords=False, apply_color_jitter=True)
    return aug_img


def _resolve_ablation_cfg(cfg: dict[str, Any], ablation: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve `(ab_cfg, sem_cfg, tr_cfg)` merging optional per-ablation overrides without mutating C1-C4."""
    exp = cfg["experiments"]
    ab_cfg = exp["ablations"][ablation]
    sem_cfg = {**exp["semantic_stream"], **ab_cfg.get("semantic_overrides", {})}
    tr_cfg = {**exp["training"], **ab_cfg.get("training_overrides", {})}
    return ab_cfg, sem_cfg, tr_cfg


class GraphDRDataset(Dataset):
    """Dataset returning `(rgb_float_tensor, graph_data, grade, image_id)`."""

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessed_dir: str | Path | None = None,
        graph_lookup: dict[str, Any] | None = None,
        img_size: int = 224,
        shard_reader: ShardFrameReader | None = None,
        use_images: bool = True,
        pin_shards: bool = False,
        pin_datasets: tuple[str, ...] = (),
        augment: bool = False,
        sync_graph_coords: bool = False,
    ):
        assert_no_quarantined(df, context="GraphDRDataset")
        self.df = df.reset_index(drop=True)
        self.preprocessed_dir = Path(preprocessed_dir) if preprocessed_dir else None
        self.graph_lookup = graph_lookup or {}
        self.img_size = img_size
        self.shard_reader = shard_reader
        self.use_images = use_images
        self.pin_shards = pin_shards
        self.pin_datasets = {d.strip().lower() for d in pin_datasets}
        self.augment = augment
        self.sync_graph_coords = bool(sync_graph_coords)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, Any, int, str]:
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        grade = int(row["grade"])

        if not self.use_images:
            img_t = torch.empty((0,), dtype=torch.float32)
        elif (
            self.shard_reader is not None
            and row.get("source_kind") == "crop_npy_shard"
            and pd.notna(row.get("shard_path"))
        ):
            should_pin = self.pin_shards or (str(row.get("dataset", "")).strip().lower() in self.pin_datasets)
            rgb_f = self.shard_reader.read_frame_rgb01(str(row["shard_path"]), int(row["shard_index"]), pin=should_pin)
            if rgb_f.shape[:2] != (self.img_size, self.img_size):
                rgb_f = cv2.resize(rgb_f, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            img_t = torch.from_numpy(rgb_f).permute(2, 0, 1).float()
        else:
            img_path = None
            if self.preprocessed_dir is not None:
                cand = self.preprocessed_dir / f"{img_id}.png"
                if cand.exists():
                    img_path = cand
            if img_path is None and "raw_path" in row and pd.notna(row["raw_path"]):
                p = Path(str(row["raw_path"]))
                if p.exists():
                    img_path = p

            if img_path is not None:
                bgr = cv2.imread(str(img_path))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            else:
                img_t = torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32)

        g = self.graph_lookup.get(img_id) or dummy_graph(image_id=img_id)
        if self.use_images and self.augment:
            img_t, g = augment_rgb_and_graph(
                img_t,
                g,
                sync_graph_coords=self.sync_graph_coords,
                apply_color_jitter=True,
            )
        return img_t, g, grade, img_id


def collate_graph_dr_batch(items: list[tuple[torch.Tensor, Any, int, str]]) -> dict[str, Any]:
    """Collate `(img, graph, grade, image_id)` tuples into a batched dict."""
    imgs = torch.stack([it[0] for it in items], dim=0) if items[0][0].numel() > 0 else None
    grades = torch.tensor([it[2] for it in items], dtype=torch.long)
    image_ids = [it[3] for it in items]

    xs, edge_indices, edge_attrs, batches = [], [], [], []
    node_offset = 0
    for b_idx, (_, g, _, _) in enumerate(items):
        n = int(g.x.size(0))
        xs.append(g.x.float())
        if g.edge_index.numel() > 0:
            edge_indices.append(g.edge_index.long() + node_offset)
            edge_attrs.append(g.edge_attr.float())
        batches.append(torch.full((n,), b_idx, dtype=torch.long))
        node_offset += n

    graph_x = torch.cat(xs, dim=0)
    graph_batch = torch.cat(batches, dim=0)
    if edge_indices:
        graph_edge_index = torch.cat(edge_indices, dim=1)
        graph_edge_attr = torch.cat(edge_attrs, dim=0)
    else:
        graph_edge_index = torch.zeros((2, 0), dtype=torch.long)
        graph_edge_attr = torch.zeros((0, 5), dtype=torch.float32)

    return {
        "images": imgs,
        "graph_x": graph_x,
        "graph_edge_index": graph_edge_index,
        "graph_edge_attr": graph_edge_attr,
        "graph_batch": graph_batch,
        "grades": grades,
        "image_ids": image_ids,
    }


def build_model_from_config(cfg: dict[str, Any], ablation: str, use_stub: bool = False) -> GraphDRModel | DINOv2CoupledGATModel:
    """Construct model for any ablation (`A1`-`A4`, `C1`-`C4`, `C5_dinov2_coupled_gat`)."""
    exp = cfg["experiments"]
    ab_cfg, sem_cfg, tr_cfg = _resolve_ablation_cfg(cfg, ablation)
    vg_cfg = exp["vessel_graph"]

    arch = str(ab_cfg.get("arch", sem_cfg.get("arch", "retfound_lora"))).lower()
    if arch == "dinov2_coupled_gat":
        return DINOv2CoupledGATModel(
            ablation=ablation,
            backbone_name=str(sem_cfg.get("backbone", "vit_small_patch14_reg4_dinov2.lvd142m")),
            pretrained=False if use_stub else bool(sem_cfg.get("pretrained", True)),
            backbone_img_size=int(sem_cfg.get("backbone_img_size", 518)),
            lora_r=int(sem_cfg.get("lora_r", 8)),
            lora_alpha=int(sem_cfg.get("lora_alpha", 16)),
            lora_dropout=float(sem_cfg.get("lora_dropout", 0.05)),
            unfreeze_last_blocks=int(sem_cfg.get("unfreeze_last_blocks", 4)),
            grad_checkpointing=bool(sem_cfg.get("grad_checkpointing", True)),
            vessel_in_dim=int(vg_cfg["node_in_dim"]),
            edge_in_dim=int(vg_cfg["edge_in_dim"]),
            node_hidden_dim=int(sem_cfg.get("node_hidden_dim", 192)),
            gat_heads=int(sem_cfg.get("gat_heads", 4)),
            gat_layers=int(sem_cfg.get("gat_layers", 2)),
            top_k_lesions=int(sem_cfg.get("top_k_lesions", 32)),
            knn_vessel=int(sem_cfg.get("knn_vessel", 4)),
            embed_dim=int(sem_cfg.get("embed_dim", 256)),
            num_thresholds=int(tr_cfg["num_thresholds"]),
        )

    sem_enc = None
    if ab_cfg["use_semantic"]:
        if arch == "convnext_tiny":
            sem_enc = ConvNeXtSemanticEncoder(
                backbone_name=sem_cfg.get("backbone", "convnext_tiny"),
                pretrained=False if use_stub else bool(sem_cfg.get("pretrained", True)),
                img_size=int(sem_cfg.get("img_size", 512)),
                out_dim=int(sem_cfg["embed_dim"]),
                grad_checkpointing=bool(sem_cfg.get("grad_checkpointing", False)),
                use_stub=use_stub,
            )
        else:
            sem_enc = RETFoundLoRAEncoder(
                backbone_name=sem_cfg["backbone"],
                pretrained_hf_repo=None if use_stub else sem_cfg["retfound_hf_repo"],
                img_size=int(sem_cfg.get("img_size", 224)),
                out_dim=int(sem_cfg["embed_dim"]),
                lora_r=int(sem_cfg["lora_r"]),
                lora_alpha=int(sem_cfg["lora_alpha"]),
                lora_dropout=float(sem_cfg["lora_dropout"]),
                target_modules=tuple(sem_cfg["lora_target_modules"]),
                grad_checkpointing=bool(sem_cfg["grad_checkpointing"]),
                use_stub=use_stub,
            )

    graph_enc = None
    if ab_cfg["use_graph"]:
        graph_enc = VascularGATEncoder(
            in_dim=int(vg_cfg["node_in_dim"]),
            edge_dim=int(vg_cfg["edge_in_dim"]),
            hidden_dim=128,
            out_dim=int(vg_cfg["graph_embed_dim"]),
            heads=4,
        )

    fusion = None
    if ab_cfg["use_semantic"] and ab_cfg["use_graph"]:
        fusion = CrossModalFusion(embed_dim=int(sem_cfg["embed_dim"]), graph_node_dim=128, num_heads=4)

    return GraphDRModel(
        ablation=ablation,
        semantic_encoder=sem_enc,
        graph_encoder=graph_enc,
        fusion=fusion,
        embed_dim=int(sem_cfg["embed_dim"]),
        num_thresholds=int(exp["training"]["num_thresholds"]),
    )


@torch.no_grad()
def evaluate_loader(model: GraphDRModel, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    all_logits, all_grades = [], []
    use_amp = device.type == "cuda"
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(
                images=batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None,
                graph_x=batch["graph_x"].to(device, non_blocking=True),
                graph_edge_index=batch["graph_edge_index"].to(device, non_blocking=True),
                graph_edge_attr=batch["graph_edge_attr"].to(device, non_blocking=True),
                graph_batch=batch["graph_batch"].to(device, non_blocking=True),
            )
        all_logits.append(logits.float().cpu())
        all_grades.append(batch["grades"])

    if not all_logits:
        return {"qwk": 0.0}
    logits_cat = torch.cat(all_logits, dim=0)
    grades_np = torch.cat(all_grades, dim=0).numpy()
    probs, preds = decode_corn_logits(logits_cat)
    return compute_dr_metrics(probs, grades_np, preds)


def train_one_run(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    ablation: str,
    seed: int,
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
    heartbeat_fn: Callable[[], None] | None = None,
    use_stub: bool = False,
    max_epochs: int | None = None,
    max_steps_per_epoch: int | None = None,
    fold_id: int | None = None,
    kfold_splits_path: str | Path | None = None,
) -> dict[str, Any]:
    """Full resumable training run for one `(ablation, seed)` or K-fold `(ablation, fold_id)` pair."""
    set_seed(seed)
    exp = cfg["experiments"]
    ab_cfg, sem_cfg, tr_cfg = _resolve_ablation_cfg(cfg, ablation)
    pat_cfg = exp["phase_at"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if train_df is None or val_df is None:
        m_path = paths.master_manifest_path
        if fold_id is not None:
            splits_p = Path(kfold_splits_path) if kfold_splits_path else (Path(paths.manifests) / exp.get("kfold_splits_filename", "kfold5_splits.parquet"))
            train_df, val_df = load_fold_manifests(
                m_path, splits_p, fold_id=int(fold_id), n_splits=int(exp.get("n_folds", 5))
            )
        else:
            train_df = load_manifest(m_path, datasets=exp["datasets"]["train_sources"], splits=["train"], caller_context="train")
            val_df = load_manifest(m_path, datasets=exp["datasets"]["train_sources"], splits=["val"], caller_context="val")

    assert_no_quarantined(train_df, context="train")
    assert_no_quarantined(val_df, context="val")

    if "quality_tier" in train_df.columns:
        print(f"[train] Train quality_tier counts: {train_df['quality_tier'].value_counts(dropna=False).to_dict()}")
    if "quality_tier" in val_df.columns:
        print(f"[train] Val quality_tier counts: {val_df['quality_tier'].value_counts(dropna=False).to_dict()}")

    use_images = bool(ab_cfg["use_semantic"])
    local_g_dir = str(Path(paths.local_root) / "local_graphs")
    graph_lookup = load_graph_lookup(paths.graph_cache, local_graph_dir=local_g_dir) if ab_cfg["use_graph"] else {}
    img_size = int(sem_cfg.get("img_size", 224))
    sync_coords = bool(ab_cfg.get("uses_spatial_coords", False))
    shard_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2, on_copy_fn=heartbeat_fn) if use_images else None

    pin_train_datasets: tuple[str, ...] = ()
    if use_images:
        free_gb = shutil.disk_usage(paths.local_tmp_shards).free / (1024.0 ** 3)
        if free_gb >= 15.0:
            pin_train_datasets = ("aptos2019",)
            print(f"[train] Local disk free={free_gb:.1f}GB >= 15.0GB: pinning APTOS2019 train shards.", flush=True)
        else:
            print(f"[train] warn: Local disk free={free_gb:.1f}GB < 15.0GB; rotating APTOS2019 train shards.", flush=True)

    train_ds = GraphDRDataset(
        train_df,
        paths.preprocessed_cache,
        graph_lookup,
        img_size=img_size,
        shard_reader=shard_reader,
        use_images=use_images,
        pin_shards=False,
        pin_datasets=pin_train_datasets,
        augment=bool(tr_cfg.get("augment", False)),
        sync_graph_coords=sync_coords,
    )

    aptos_val_df = val_df[val_df["dataset"].str.lower() == "aptos2019"].reset_index(drop=True)
    eyepacs_val_df = val_df[val_df["dataset"].str.lower() == "eyepacs"].reset_index(drop=True)

    overrides = load_runtime_overrides(paths.logs)
    bs = int(overrides.get("batch_size", tr_cfg["batch_size"]))
    accum = int(overrides.get("grad_accum_steps", tr_cfg["grad_accum_steps"]))
    nw = 0  # ShardFrameReader manages bounded local shard cache safely in-process
    val_loaders = {}
    for name, df_sub in (("aptos2019", aptos_val_df), ("eyepacs", eyepacs_val_df)):
        if not df_sub.empty:
            # In K-fold mode, EyePACS val rows span all 36 shards; pin only APTOS (~4 shards) so disk stays bounded
            pin_val = True if fold_id is None else (name == "aptos2019")
            ds_sub = GraphDRDataset(df_sub, paths.preprocessed_cache, graph_lookup, img_size=img_size, shard_reader=shard_reader, use_images=use_images, pin_shards=pin_val)
            val_loaders[name] = DataLoader(ds_sub, batch_size=bs, shuffle=False, num_workers=nw, collate_fn=collate_graph_dr_batch)

    model = build_model_from_config(cfg, ablation, use_stub=use_stub).to(device)
    if model.graph_encoder is not None and graph_lookup:
        nm, ns, em, es = compute_train_graph_norm_stats(graph_lookup, train_df["image_id"].astype(str).tolist())
        model.graph_encoder.set_norm_stats(nm, ns, em, es)

    wd = float(tr_cfg["weight_decay"])
    exempt_1d = bool(tr_cfg.get("exempt_1d_decay", False))

    def _add_param_groups(groups: list[dict[str, Any]], params, lr: float) -> None:
        p_list = [p for p in params if p.requires_grad]
        if not p_list:
            return
        if exempt_1d:
            decay_p = [p for p in p_list if p.ndim >= 2]
            no_decay_p = [p for p in p_list if p.ndim < 2]
            if decay_p:
                groups.append({"params": decay_p, "lr": lr, "weight_decay": wd})
            if no_decay_p:
                groups.append({"params": no_decay_p, "lr": lr, "weight_decay": 0.0})
        else:
            groups.append({"params": p_list, "lr": lr, "weight_decay": wd})

    param_groups: list[dict[str, Any]] = []
    if model.semantic_encoder is not None:
        lr_sem = float(tr_cfg.get("lr_backbone", tr_cfg.get("lr_backbone_lora", 1.0e-4)))
        _add_param_groups(param_groups, model.semantic_encoder.parameters(), lr_sem)
    head_params = list(model.corn_head.parameters())
    if model.graph_encoder is not None:
        head_params += list(model.graph_encoder.parameters())
    if model.fusion is not None:
        head_params += list(model.fusion.parameters())
    _add_param_groups(param_groups, head_params, float(tr_cfg["lr_head_and_graph"]))

    optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)
    total_epochs = max_epochs if max_epochs is not None else int(tr_cfg["epochs"])
    sched_kind = str(tr_cfg.get("lr_scheduler", "plateau")).lower()
    warmup_ep = int(tr_cfg.get("warmup_epochs", 0))
    if sched_kind == "cosine":
        def _lr_lambda(ep: int) -> float:
            if warmup_ep > 0 and ep < warmup_ep:
                return float(ep + 1) / float(warmup_ep)
            denom = max(1, total_epochs - warmup_ep)
            prog = min(1.0, float(ep - warmup_ep) / float(denom))
            return 0.5 * (1.0 + float(np.cos(np.pi * prog)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if fold_id is not None:
        ckpt_dir = Path(paths.drive_root) / "checkpoints_kfold5" / ablation / f"fold_{int(fold_id)}"
        metrics_csv = ckpt_dir / f"metrics_{ablation}_fold{int(fold_id)}.csv"
        run_tag = f"{ablation} fold={int(fold_id)} seed={seed}"
        stage_label = "03b_kfold5"
    else:
        ckpt_dir = Path(paths.checkpoints) / ablation / f"seed_{seed}"
        metrics_csv = Path(paths.logs) / f"metrics_{ablation}_seed{seed}.csv"
        run_tag = f"{ablation} seed={seed}"
        stage_label = "03_train_A1_to_A4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    done_marker = ckpt_dir / "DONE.json"

    start_epoch = 0
    best_qwk = -1.0
    no_improve = 0
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state and use_amp:
            scaler.load_state_dict(state["scaler"])
        if "rng_state" in state:
            rng_s = state["rng_state"]
            if "torch" in rng_s and rng_s["torch"] is not None:
                torch.set_rng_state(rng_s["torch"].cpu().to(torch.uint8))
            if use_amp and "cuda" in rng_s and rng_s["cuda"] is not None:
                torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in rng_s["cuda"]])
            if "numpy" in rng_s:
                np.random.set_state(rng_s["numpy"])
            if "python" in rng_s:
                random.setstate(rng_s["python"])
        start_epoch = int(state["epoch"]) + 1
        best_qwk = float(state.get("best_qwk", -1.0))
        no_improve = int(state.get("no_improve", 0))
        print(f"[train] Resumed {ablation} seed={seed} from epoch {start_epoch} (best_qwk={best_qwk:.4f})")

    class_weights = tuple(tr_cfg.get("corn_class_weights", PREREGISTERED_CLASS_WEIGHTS))
    use_phase_at = bool(ab_cfg["use_phase_at"])
    ratio_a = int(exp["datasets"]["joint_sampling_ratio"]["aptos2019"])
    ratio_e = int(exp["datasets"]["joint_sampling_ratio"]["eyepacs"])
    patience = int(tr_cfg["early_stopping_patience"])

    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    if not metrics_csv.exists():
        with open(metrics_csv, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(["epoch", "train_loss", "aptos_val_qwk", "eyepacs_val_qwk", "mean_val_qwk", "epoch_sec", "data_wait_s", "fwd_bwd_s", "val_s", "shard_copies", "peak_vram_gb"])

    if heartbeat_fn is not None:
        heartbeat_fn()

    for epoch in range(start_epoch, total_epochs):
        ep_t0 = time.time()
        if shard_reader is not None:
            shard_reader.reset_copy_count()
        if use_amp:
            torch.cuda.reset_peak_memory_stats(device)
        has_both = (
            (train_df["dataset"].str.lower() == "aptos2019").any()
            and (train_df["dataset"].str.lower() == "eyepacs").any()
        )
        if has_both:
            ep_indices = build_shard_grouped_epoch_indices(train_df, seed=seed, epoch=epoch, ratio_aptos=ratio_a, ratio_eyepacs=ratio_e)
            ep_ds: Dataset = Subset(train_ds, ep_indices.tolist())
        else:
            ep_ds = train_ds

        train_loader = DataLoader(ep_ds, batch_size=bs, shuffle=not has_both, num_workers=nw, collate_fn=collate_graph_dr_batch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_done = 0
        data_wait_s = 0.0
        fwd_bwd_s = 0.0
        t_iter = time.time()

        try:
            for step, batch in enumerate(train_loader):
                data_wait_s += time.time() - t_iter
                if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                    break

                t_comp = time.time()
                imgs = batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None
                gx = batch["graph_x"].to(device, non_blocking=True)
                gei = batch["graph_edge_index"].to(device, non_blocking=True)
                gea = batch["graph_edge_attr"].to(device, non_blocking=True)
                gb = batch["graph_batch"].to(device, non_blocking=True)
                grades = batch["grades"].to(device, non_blocking=True)

                if use_phase_at:
                    def _adv_loss_fn(x_adv: torch.Tensor) -> torch.Tensor:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            lg = model(images=x_adv, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
                        return corn_loss(lg, grades, class_weights=class_weights)

                    imgs_adv, _ = generate_phase_adversarial(
                        imgs,
                        _adv_loss_fn,
                        epsilon=float(pat_cfg["epsilon"]),
                        steps=int(pat_cfg["steps"]),
                        step_size=float(pat_cfg["step_size"]),
                    )

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits_clean = model(images=imgs, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
                    if use_phase_at:
                        logits_adv = model(images=imgs_adv, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
                        loss = phase_at_loss(
                            logits_clean,
                            logits_adv,
                            grades,
                            lambda lg, y: corn_loss(lg, y, class_weights=class_weights),
                            clean_weight=float(pat_cfg["clean_loss_weight"]),
                        )
                    else:
                        loss = corn_loss(logits_clean, grades, class_weights=class_weights)

                scaler.scale(loss / accum).backward()
                running_loss += float(loss.item())
                steps_done += 1

                if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                if heartbeat_fn is not None and (step + 1) % 50 == 0:
                    heartbeat_fn()
                fwd_bwd_s += time.time() - t_comp
                t_iter = time.time()
        except RuntimeError as exc:
            if classify_error(exc) == "cuda_oom":
                record_oom_override(paths.logs, bs, accum)
                if use_amp:
                    torch.cuda.empty_cache()
            raise

        if heartbeat_fn is not None:
            heartbeat_fn()
        t_val = time.time()
        val_by_ds: dict[str, float] = {}
        for ds_name, v_loader in val_loaders.items():
            m = evaluate_loader(model, v_loader, device)
            val_by_ds[ds_name] = float(m["qwk"])
        val_s = time.time() - t_val
        if heartbeat_fn is not None:
            heartbeat_fn()
        shard_copies = shard_reader.reset_copy_count() if shard_reader is not None else 0
        mean_val_qwk = float(np.mean(list(val_by_ds.values()))) if val_by_ds else 0.0
        if sched_kind == "cosine":
            scheduler.step()
        else:
            scheduler.step(mean_val_qwk)

        if mean_val_qwk > best_qwk:
            best_qwk = mean_val_qwk
            no_improve = 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "best_qwk": best_qwk}, best_ckpt)
        else:
            no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_state": {
                    "torch": torch.get_rng_state().cpu().to(torch.uint8),
                    "cuda": [t.cpu().to(torch.uint8) for t in torch.cuda.get_rng_state_all()] if use_amp else None,
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
                "best_qwk": best_qwk,
                "no_improve": no_improve,
            },
            last_ckpt,
        )
        avg_loss = running_loss / max(1, steps_done)
        ep_sec = time.time() - ep_t0
        peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if use_amp else 0.0
        ap_qwk = val_by_ds.get("aptos2019", float("nan"))
        ep_qwk = val_by_ds.get("eyepacs", float("nan"))
        with open(metrics_csv, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([epoch + 1, f"{avg_loss:.4f}", f"{ap_qwk:.4f}", f"{ep_qwk:.4f}", f"{mean_val_qwk:.4f}", f"{ep_sec:.1f}", f"{data_wait_s:.1f}", f"{fwd_bwd_s:.1f}", f"{val_s:.1f}", shard_copies, f"{peak_vram:.2f}"])

        print(f"[train] {run_tag} epoch={epoch+1}/{total_epochs} loss={avg_loss:.4f} val_qwk={mean_val_qwk:.4f} best={best_qwk:.4f} | {ep_sec:.1f}s (data={data_wait_s:.1f}s fwd={fwd_bwd_s:.1f}s val={val_s:.1f}s copies={shard_copies})", flush=True)
        write_status_files(
            paths.logs,
            stage_label,
            locks_dir=paths.locks,
            extra_lines=[f"- Job `{run_tag}` epoch={epoch+1}/{total_epochs} val_qwk={mean_val_qwk:.4f} best={best_qwk:.4f}"],
        )

        if heartbeat_fn is not None:
            heartbeat_fn()

        if no_improve >= patience:
            print(f"[train] Early stopping at epoch {epoch+1}.")
            break

    done_payload = {"ablation": ablation, "seed": seed, "best_qwk": round(best_qwk, 6)}
    if fold_id is not None:
        done_payload["fold_id"] = int(fold_id)
    done_marker.write_text(json.dumps(done_payload), encoding="utf-8")
    return {"ablation": ablation, "fold_id": fold_id, "seed": seed, "best_qwk": best_qwk, "best_ckpt": str(best_ckpt)}


def build_ablation_jobs(
    cfg: dict[str, Any],
    seed_stage: str = "all",
    ablation_allowlist: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Order jobs seed-major (`[42 for ablations], [123 ...], [2026 ...]`), optionally filtered by allowlist."""
    if seed_stage not in ("first_seed", "all"):
        raise ValueError(f"Unknown seed_stage={seed_stage!r}; expected 'first_seed' | 'all'.")
    available = list(cfg["experiments"]["ablations"].keys())
    if ablation_allowlist is not None:
        allow_set = {str(a) for a in ablation_allowlist}
        unknown = sorted(allow_set - set(available))
        if unknown:
            raise ValueError(f"Unknown ablations in allowlist {unknown}; available={available}")
        ablations = [ab for ab in available if ab in allow_set]
        if not ablations:
            raise ValueError("ablation_allowlist produced an empty job list.")
    else:
        ablations = available
    all_seeds = [int(s) for s in cfg["experiments"]["seeds"]]
    seeds = [all_seeds[0]] if seed_stage == "first_seed" else all_seeds
    return [{"id": f"train_{ab}_s{s}", "ablation": ab, "seed": s} for s in seeds for ab in ablations]


def run_ablation_queue(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    run_action: str = "status",
    target_ablation: str | None = None,
    target_seed: int | None = None,
    seed_stage: str = "all",
    ablation_allowlist: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Run or inspect seed-major `(ablation, seed)` training jobs via `colab_runner.run_job_queue`."""
    effective_stage = "all" if run_action == "continue_run" else seed_stage
    jobs = build_ablation_jobs(cfg, seed_stage=effective_stage, ablation_allowlist=ablation_allowlist)
    if run_action == "continue_run" and target_ablation and ablation_allowlist is not None:
        if target_ablation not in set(ablation_allowlist):
            raise ValueError(f"target_ablation={target_ablation!r} is excluded by ablation_allowlist={list(ablation_allowlist)}")
    target_id = f"train_{target_ablation}_s{target_seed}" if target_ablation and target_seed else None

    stale_min = float(cfg["paths"].get("ops", {}).get("stale_lock_minutes", 15))
    return run_job_queue(
        jobs=jobs,
        locks_dir=paths.locks,
        run_action=run_action,
        worker_fn=lambda j, hb: train_one_run(cfg, paths, j["ablation"], int(j["seed"]), heartbeat_fn=hb),
        is_done_fn=lambda j: (Path(paths.checkpoints) / j["ablation"] / f"seed_{j['seed']}" / "DONE.json").exists(),
        target_job_id=target_id,
        stale_minutes=stale_min,
    )


def run_ablation_stage(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    run_action: str = "status",
    target_ablation: str | None = None,
    target_seed: int | None = None,
    seed_stage: str = "first_seed",
    ablation_allowlist: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run ablation queue with `seed_stage` & `ablation_allowlist`, keeping status 'running' until queue is complete."""
    run_ablation_queue(
        cfg,
        paths,
        run_action=run_action,
        target_ablation=target_ablation,
        target_seed=target_seed,
        seed_stage=seed_stage,
        ablation_allowlist=ablation_allowlist,
    )
    all_jobs = build_ablation_jobs(cfg, seed_stage="all", ablation_allowlist=ablation_allowlist)
    done_jobs = [
        f"{j['ablation']}/seed_{j['seed']}"
        for j in all_jobs
        if (Path(paths.checkpoints) / j["ablation"] / f"seed_{j['seed']}" / "DONE.json").exists()
    ]
    if seed_stage == "first_seed":
        first_seed = int(cfg["experiments"]["seeds"][0])
        seed_done = [j for j in done_jobs if j.endswith(f"seed_{first_seed}")]
        n_ab = len({j["ablation"] for j in all_jobs})
        if len(seed_done) == n_ab and len(done_jobs) < len(all_jobs):
            print(
                f"[gate] All seed-{first_seed} jobs complete ({len(done_jobs)}/{len(all_jobs)} total). "
                "Inspect seed-42 diagnostics before setting SEED_STAGE = 'all' for seeds 123 & 2026.",
                flush=True,
            )

    return {
        "_stage_status": "passed" if len(done_jobs) == len(all_jobs) else "running",
        "done_count": len(done_jobs),
        "total_jobs": len(all_jobs),
        "completed_jobs": done_jobs,
        "seed_stage": seed_stage,
        "ablation_allowlist": list(ablation_allowlist) if ablation_allowlist is not None else None,
    }


def build_kfold_jobs(
    cfg: dict[str, Any],
    ablation_allowlist: list[str] | tuple[str, ...] | None = None,
    fold_allowlist: list[int] | tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build isolated K-fold jobs (`kfold5_<ablation>_f<k>`) across allowed ablations and folds."""
    exp = cfg["experiments"]
    available = list(exp["ablations"].keys())
    if ablation_allowlist is not None:
        allow_set = {str(a) for a in ablation_allowlist}
        unknown = sorted(allow_set - set(available))
        if unknown:
            raise ValueError(f"Unknown ablations in allowlist {unknown}; available={available}")
        ablations = [ab for ab in available if ab in allow_set]
    else:
        ablations = available

    n_folds = int(exp.get("n_folds", 5))
    if fold_allowlist is not None:
        folds = [int(k) for k in fold_allowlist]
        for k in folds:
            if k < 0 or k >= n_folds:
                raise ValueError(f"Invalid fold_id={k}; expected 0..{n_folds-1}")
    else:
        folds = list(range(n_folds))

    seed = int(exp.get("seed", exp.get("seeds", [42])[0]))
    return [
        {"id": f"kfold5_{ab}_f{k}", "ablation": ab, "fold_id": k, "seed": seed}
        for ab in ablations
        for k in folds
    ]


def run_kfold_train_queue(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    run_action: str = "continue_next",
    ablation_allowlist: list[str] | tuple[str, ...] | None = None,
    fold_allowlist: list[int] | tuple[int, ...] | None = None,
    kfold_splits_path: str | Path | None = None,
    use_stub: bool = False,
) -> list[dict[str, Any]]:
    """Run or inspect parallel 5-fold CV jobs with isolated `locks/kfold5_*` & `checkpoints_kfold5/`."""
    jobs = build_kfold_jobs(cfg, ablation_allowlist=ablation_allowlist, fold_allowlist=fold_allowlist)
    stale_min = float(cfg["paths"].get("ops", {}).get("stale_lock_minutes", 15))
    return run_job_queue(
        jobs=jobs,
        locks_dir=paths.locks,
        run_action=run_action,
        worker_fn=lambda j, hb: train_one_run(
            cfg,
            paths,
            j["ablation"],
            int(j["seed"]),
            heartbeat_fn=hb,
            use_stub=use_stub,
            fold_id=int(j["fold_id"]),
            kfold_splits_path=kfold_splits_path,
        ),
        is_done_fn=lambda j: (
            Path(paths.drive_root) / "checkpoints_kfold5" / j["ablation"] / f"fold_{j['fold_id']}" / "DONE.json"
        ).exists(),
        stale_minutes=stale_min,
    )
