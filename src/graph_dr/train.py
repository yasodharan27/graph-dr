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

import os
import random
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from graph_dr.eval.metrics import compute_dr_metrics
from graph_dr.frontend.preprocess import ShardFrameReader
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
)
from graph_dr.ops.manifests import (
    assert_no_quarantined,
    build_joint_epoch_indices,
    load_manifest,
)
from graph_dr.semantic_stream.phase_at import generate_phase_adversarial, phase_at_loss
from graph_dr.semantic_stream.retfound_peft import RETFoundLoRAEncoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_graph_lookup(graph_cache_dir: str | Path) -> dict[str, Any]:
    """Load all cached `graphs_chunk_*.pt` files into an `{image_id: Data}` dict."""
    cache_dir = Path(graph_cache_dir)
    lookup: dict[str, Any] = {}
    if not cache_dir.exists():
        return lookup
    for pt_file in sorted(cache_dir.glob("graphs_chunk_*.pt")):
        chunk = torch.load(pt_file, map_location="cpu", weights_only=False)
        if isinstance(chunk, dict):
            lookup.update(chunk)
    return lookup


class GraphDRDataset(Dataset):
    """Dataset returning `(rgb_float_tensor, graph_data, grade, image_id)`."""

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessed_dir: str | Path | None = None,
        graph_lookup: dict[str, Any] | None = None,
        img_size: int = 224,
        shard_reader: ShardFrameReader | None = None,
    ):
        assert_no_quarantined(df, context="GraphDRDataset")
        self.df = df.reset_index(drop=True)
        self.preprocessed_dir = Path(preprocessed_dir) if preprocessed_dir else None
        self.graph_lookup = graph_lookup or {}
        self.img_size = img_size
        self.shard_reader = shard_reader

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, Any, int, str]:
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        grade = int(row["grade"])

        if (
            self.shard_reader is not None
            and row.get("source_kind") == "crop_npy_shard"
            and pd.notna(row.get("shard_path"))
        ):
            rgb_f = self.shard_reader.read_frame_rgb01(str(row["shard_path"]), int(row["shard_index"]))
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
        return img_t, g, grade, img_id


def collate_graph_dr_batch(items: list[tuple[torch.Tensor, Any, int, str]]) -> dict[str, Any]:
    """Collate `(img, graph, grade, image_id)` tuples into a batched dict."""
    imgs = torch.stack([it[0] for it in items], dim=0)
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


def build_model_from_config(cfg: dict[str, Any], ablation: str, use_stub: bool = False) -> GraphDRModel:
    """Construct `GraphDRModel` for any ablation A1-A4 from `experiments.yaml`."""
    exp = cfg["experiments"]
    ab_cfg = exp["ablations"][ablation]
    sem_cfg = exp["semantic_stream"]
    vg_cfg = exp["vessel_graph"]

    sem_enc = None
    if ab_cfg["use_semantic"]:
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
                images=batch["images"].to(device, non_blocking=True),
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
) -> dict[str, Any]:
    """Full resumable training run for one `(ablation, seed)` pair."""
    set_seed(seed)
    exp = cfg["experiments"]
    tr_cfg = exp["training"]
    pat_cfg = exp["phase_at"]
    ab_cfg = exp["ablations"][ablation]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if train_df is None or val_df is None:
        m_path = paths.master_manifest_path
        train_df = load_manifest(m_path, datasets=exp["datasets"]["train_sources"], splits=["train"], caller_context="train")
        val_df = load_manifest(m_path, datasets=exp["datasets"]["train_sources"], splits=["val"], caller_context="val")

    assert_no_quarantined(train_df, context="train")
    assert_no_quarantined(val_df, context="val")

    graph_lookup = load_graph_lookup(paths.graph_cache) if ab_cfg["use_graph"] else {}
    img_size = int(exp["semantic_stream"].get("img_size", 224))
    shard_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2)
    train_ds = GraphDRDataset(train_df, paths.preprocessed_cache, graph_lookup, img_size=img_size, shard_reader=shard_reader)

    aptos_val_df = val_df[val_df["dataset"].str.lower() == "aptos2019"].reset_index(drop=True)
    eyepacs_val_df = val_df[val_df["dataset"].str.lower() == "eyepacs"].reset_index(drop=True)

    overrides = load_runtime_overrides(paths.logs)
    bs = int(overrides.get("batch_size", tr_cfg["batch_size"]))
    accum = int(overrides.get("grad_accum_steps", tr_cfg["grad_accum_steps"]))
    nw = 0  # ShardFrameReader manages bounded local shard cache safely in-process
    val_loaders = {}
    for name, df_sub in (("aptos2019", aptos_val_df), ("eyepacs", eyepacs_val_df)):
        if not df_sub.empty:
            ds_sub = GraphDRDataset(df_sub, paths.preprocessed_cache, graph_lookup, img_size=img_size, shard_reader=shard_reader)
            val_loaders[name] = DataLoader(ds_sub, batch_size=bs, shuffle=False, num_workers=nw, collate_fn=collate_graph_dr_batch)

    model = build_model_from_config(cfg, ablation, use_stub=use_stub).to(device)
    param_groups = []
    if model.semantic_encoder is not None:
        param_groups.append({"params": [p for p in model.semantic_encoder.parameters() if p.requires_grad], "lr": float(tr_cfg["lr_backbone_lora"])})
    head_params = list(model.corn_head.parameters())
    if model.graph_encoder is not None:
        head_params += list(model.graph_encoder.parameters())
    if model.fusion is not None:
        head_params += list(model.fusion.parameters())
    param_groups.append({"params": head_params, "lr": float(tr_cfg["lr_head_and_graph"])})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(tr_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(paths.checkpoints) / ablation / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    done_marker = ckpt_dir / "DONE.json"

    start_epoch = 0
    best_qwk = -1.0
    no_improve = 0
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_qwk = float(state.get("best_qwk", -1.0))
        no_improve = int(state.get("no_improve", 0))
        print(f"[train] Resumed {ablation} seed={seed} from epoch {start_epoch} (best_qwk={best_qwk:.4f})")

    total_epochs = max_epochs if max_epochs is not None else int(tr_cfg["epochs"])
    class_weights = tuple(tr_cfg.get("corn_class_weights", PREREGISTERED_CLASS_WEIGHTS))
    use_phase_at = bool(ab_cfg["use_phase_at"])
    ratio_a = int(exp["datasets"]["joint_sampling_ratio"]["aptos2019"])
    ratio_e = int(exp["datasets"]["joint_sampling_ratio"]["eyepacs"])
    patience = int(tr_cfg["early_stopping_patience"])

    for epoch in range(start_epoch, total_epochs):
        has_both = (
            (train_df["dataset"].str.lower() == "aptos2019").any()
            and (train_df["dataset"].str.lower() == "eyepacs").any()
        )
        if has_both:
            ep_indices = build_joint_epoch_indices(train_df, seed=seed, epoch=epoch, ratio_aptos=ratio_a, ratio_eyepacs=ratio_e)
            ep_ds: Dataset = Subset(train_ds, ep_indices.tolist())
        else:
            ep_ds = train_ds

        train_loader = DataLoader(ep_ds, batch_size=bs, shuffle=not has_both, num_workers=nw, collate_fn=collate_graph_dr_batch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_done = 0

        for step, batch in enumerate(train_loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break

            imgs = batch["images"].to(device, non_blocking=True)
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

        val_qwks = []
        for ds_name, v_loader in val_loaders.items():
            m = evaluate_loader(model, v_loader, device)
            val_qwks.append(m["qwk"])
        mean_val_qwk = float(np.mean(val_qwks)) if val_qwks else 0.0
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
                "best_qwk": best_qwk,
                "no_improve": no_improve,
            },
            last_ckpt,
        )
        avg_loss = running_loss / max(1, steps_done)
        print(f"[train] {ablation} seed={seed} epoch={epoch+1}/{total_epochs} loss={avg_loss:.4f} val_qwk={mean_val_qwk:.4f} best={best_qwk:.4f}")

        if heartbeat_fn is not None:
            heartbeat_fn()

        if no_improve >= patience:
            print(f"[train] Early stopping at epoch {epoch+1}.")
            break

    done_marker.write_text(f'{{"ablation": "{ablation}", "seed": {seed}, "best_qwk": {best_qwk:.6f}}}', encoding="utf-8")
    return {"ablation": ablation, "seed": seed, "best_qwk": best_qwk, "best_ckpt": str(best_ckpt)}


def run_ablation_queue(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    run_action: str = "status",
    target_ablation: str | None = None,
    target_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Run or inspect all `(ablation, seed)` training jobs via `colab_runner.run_job_queue`."""
    ablations = list(cfg["experiments"]["ablations"].keys())
    seeds = list(cfg["experiments"]["seeds"])
    jobs = [{"id": f"train_{ab}_s{s}", "ablation": ab, "seed": s} for ab in ablations for s in seeds]
    target_id = f"train_{target_ablation}_s{target_seed}" if target_ablation and target_seed else None

    return run_job_queue(
        jobs=jobs,
        locks_dir=paths.locks,
        run_action=run_action,
        worker_fn=lambda j, hb: train_one_run(cfg, paths, j["ablation"], int(j["seed"]), heartbeat_fn=hb),
        is_done_fn=lambda j: (Path(paths.checkpoints) / j["ablation"] / f"seed_{j['seed']}" / "DONE.json").exists(),
        target_job_id=target_id,
    )
