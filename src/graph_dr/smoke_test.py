"""End-to-end T4 VRAM & numerical sanity smoke test (real shards/weights when present, zero production writes)."""

from __future__ import annotations

import os

import numpy as np
import torch

from graph_dr.frontend.preprocess import ShardFrameReader, preprocess_array
from graph_dr.frontend.vessel_lwnet import WNet, build_lwnet, predict_vessel_prob_map
from graph_dr.fusion_head.corn_head import PREREGISTERED_CLASS_WEIGHTS, corn_loss
from graph_dr.graph_stream.vessel_to_graph import vessel_prob_to_graph
from graph_dr.ops.colab_runner import get_paths, load_configs
from graph_dr.ops.manifests import load_manifest
from graph_dr.semantic_stream.phase_at import generate_phase_adversarial, phase_at_loss
from graph_dr.train import build_model_from_config, collate_graph_dr_batch


def run_smoke_test(n_images: int = 20, batch_size: int | None = None, use_stub: bool = False) -> dict[str, float]:
    """Run 20 real (via ShardFrameReader) or synthetic images through LW-Net -> graph -> A4 + PhaseAT."""
    cfg = load_configs()
    paths = get_paths(cfg)
    tr_cfg = cfg["experiments"]["training"]
    pat_cfg = cfg["experiments"]["phase_at"]
    bs = int(batch_size or tr_cfg["batch_size"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    if os.path.exists(paths.vessel_model_path):
        lwnet = build_lwnet(paths.vessel_model_path, device=device)
        print(f"[smoke_test] Loaded real LW-Net from {paths.vessel_model_path}")
    else:
        lwnet = WNet(mode="eval").to(device)
        lwnet.eval()
        print("[smoke_test] LW-Net checkpoint not found locally; using uninitialized WNet.")

    real_rows = None
    shard_reader = None
    if os.path.exists(paths.master_manifest_path):
        df = load_manifest(paths.master_manifest_path, datasets=["aptos2019", "eyepacs"], caller_context="smoke_test")
        if not df.empty:
            real_rows = df.head(n_images)
            shard_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2)
            print(f"[smoke_test] Using {len(real_rows)} real shard frames from master_manifest.parquet")

    rng = np.random.default_rng(42)
    items = []
    for i in range(n_images):
        if real_rows is not None and i < len(real_rows) and shard_reader is not None:
            row = real_rows.iloc[i]
            rgb_f = shard_reader.read_frame_rgb01(str(row["shard_path"]), int(row["shard_index"]))
            rgb_u8 = (rgb_f * 255.0).clip(0, 255).astype(np.uint8)
            grade = int(row["grade"])
            img_id = str(row["image_id"])
            img_t = torch.from_numpy(rgb_f).permute(2, 0, 1).float()
        else:
            raw_bgr = rng.integers(20, 220, size=(512, 512, 3), dtype=np.uint8)
            proc_bgr = preprocess_array(raw_bgr)
            rgb_u8 = proc_bgr[:, :, ::-1].copy()
            grade = int(i % 5)
            img_id = f"smoke_{i}"
            img_t = torch.from_numpy(rgb_u8).permute(2, 0, 1).float() / 255.0

        prob_map = predict_vessel_prob_map(lwnet, rgb_u8, device=device)
        graph = vessel_prob_to_graph(prob_map, image_id=img_id)
        items.append((img_t, graph, grade, img_id))

    del lwnet
    if use_amp:
        torch.cuda.empty_cache()

    model = build_model_from_config(cfg, "A4_full_dual_stream", use_stub=use_stub).to(device)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    for start in range(0, n_images, bs):
        batch = collate_graph_dr_batch(items[start : start + bs])
        imgs = batch["images"].to(device)
        gx = batch["graph_x"].to(device)
        gei = batch["graph_edge_index"].to(device)
        gea = batch["graph_edge_attr"].to(device)
        gb = batch["graph_batch"].to(device)
        grades = batch["grades"].to(device)

        def _adv_fn(x_adv: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = model(images=x_adv, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
            return corn_loss(lg, grades, class_weights=PREREGISTERED_CLASS_WEIGHTS)

        imgs_adv, _ = generate_phase_adversarial(
            imgs, _adv_fn, epsilon=float(pat_cfg["epsilon"]), steps=int(pat_cfg["steps"]), step_size=float(pat_cfg["step_size"])
        )

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg_clean = model(images=imgs, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
            lg_adv = model(images=imgs_adv, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
            loss = phase_at_loss(
                lg_clean,
                lg_adv,
                grades,
                lambda lg, y: corn_loss(lg, y, class_weights=PREREGISTERED_CLASS_WEIGHTS),
                clean_weight=float(pat_cfg["clean_loss_weight"]),
            )

        assert torch.isfinite(lg_clean).all(), "NaN/Inf in clean logits"
        assert torch.isfinite(loss), "NaN/Inf in PhaseAT loss"

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "NaN/Inf in parameter gradients"
        optimizer.step()

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if use_amp else 0.0
    print(f"[smoke_test] Passed {n_images} images (batch_size={bs}) | Peak GPU VRAM: {peak_vram_gb:.2f} GB | Zero NaNs.")
    if use_amp:
        assert peak_vram_gb < 12.5, f"Peak VRAM {peak_vram_gb:.2f} GB exceeded 12.5 GB T4 limit!"

    return {"n_images": n_images, "batch_size": bs, "peak_vram_gb": peak_vram_gb}


if __name__ == "__main__":
    run_smoke_test()
