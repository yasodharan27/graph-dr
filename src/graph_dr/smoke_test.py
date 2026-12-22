"""End-to-end T4 VRAM & numerical sanity smoke test (20 images, zero production writes)."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from graph_dr.frontend.preprocess import assert_raw_input_path, preprocess_array
from graph_dr.frontend.vessel_lwnet import WNet, build_lwnet, predict_vessel_prob_map
from graph_dr.fusion_head.corn_head import PREREGISTERED_CLASS_WEIGHTS, corn_loss
from graph_dr.graph_stream.vessel_to_graph import vessel_prob_to_graph
from graph_dr.ops.colab_runner import get_paths, load_configs
from graph_dr.ops.manifests import load_manifest
from graph_dr.semantic_stream.phase_at import generate_phase_adversarial, phase_at_loss
from graph_dr.train import build_model_from_config, collate_graph_dr_batch


def run_smoke_test(n_images: int = 20, batch_size: int = 4, use_stub: bool = False) -> dict[str, float]:
    """Run 20 real (if Drive/manifest present) or synthetic images through preprocess -> LW-Net -> graph -> A4 + PhaseAT."""
    cfg = load_configs()
    paths = get_paths(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    has_real_lwnet = os.path.exists(paths.vessel_model_path)
    if has_real_lwnet:
        lwnet = build_lwnet(paths.vessel_model_path, device=device)
        print(f"[smoke_test] Loaded real LW-Net from {paths.vessel_model_path}")
    else:
        lwnet = WNet(mode="eval").to(device)
        lwnet.eval()
        print("[smoke_test] LW-Net checkpoint not found locally; using uninitialized WNet.")

    real_rows = None
    if os.path.exists(paths.master_manifest_path):
        df = load_manifest(paths.master_manifest_path, datasets=["aptos2019", "eyepacs"], caller_context="smoke_test")
        if not df.empty:
            real_rows = df.head(n_images)
            print(f"[smoke_test] Using {len(real_rows)} real images from master_manifest.parquet")

    rng = np.random.default_rng(42)
    items = []
    for i in range(n_images):
        if real_rows is not None and i < len(real_rows):
            row = real_rows.iloc[i]
            raw_p = assert_raw_input_path(row["raw_path"])
            raw_bgr = cv2.imread(str(raw_p))
            grade = int(row["grade"])
            img_id = str(row["image_id"])
        else:
            raw_bgr = rng.integers(20, 220, size=(512, 512, 3), dtype=np.uint8)
            grade = int(i % 5)
            img_id = f"smoke_{i}"

        proc_bgr = preprocess_array(raw_bgr)
        proc_rgb = proc_bgr[:, :, ::-1].copy()

        prob_map = predict_vessel_prob_map(lwnet, proc_rgb, device=device)
        graph = vessel_prob_to_graph(prob_map, image_id=img_id)

        img_t = torch.from_numpy(proc_rgb).permute(2, 0, 1).float() / 255.0
        items.append((img_t, graph, grade, img_id))

    del lwnet
    if use_amp:
        torch.cuda.empty_cache()

    model = build_model_from_config(cfg, "A4_full_dual_stream", use_stub=use_stub).to(device)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    for start in range(0, n_images, batch_size):
        batch = collate_graph_dr_batch(items[start : start + batch_size])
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

        imgs_adv, _ = generate_phase_adversarial(imgs, _adv_fn, epsilon=0.15, steps=1)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg_clean = model(images=imgs, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
            lg_adv = model(images=imgs_adv, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
            loss = phase_at_loss(
                lg_clean,
                lg_adv,
                grades,
                lambda lg, y: corn_loss(lg, y, class_weights=PREREGISTERED_CLASS_WEIGHTS),
                clean_weight=0.5,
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
    print(f"[smoke_test] Passed {n_images} images | Peak GPU VRAM: {peak_vram_gb:.2f} GB | Zero NaNs.")
    if use_amp:
        assert peak_vram_gb < 12.5, f"Peak VRAM {peak_vram_gb:.2f} GB exceeded 12.5 GB T4 limit!"

    return {"n_images": n_images, "peak_vram_gb": peak_vram_gb}


if __name__ == "__main__":
    run_smoke_test()
