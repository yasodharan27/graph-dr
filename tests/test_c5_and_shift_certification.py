"""CPU unit & integration tests for promoted shift-aware certification and C5_dinov2_coupled_gat."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from graph_dr.certification.label_shift import adapt_mapls, mapls_label_shift
from graph_dr.certification.ltt_gate import (
    ScoreScaler,
    calibrate_mapls_weighted_ltt,
    select_weighted_ltt_threshold,
    threshold_grid,
)
from graph_dr.certification.ordinal_cp import (
    baseline_scores_all_classes,
    evaluate_label_conditional_ocp,
    predict_label_conditional_sets,
    rps_scores_all_classes,
)
from graph_dr.data.transforms import (
    augment_rgb_and_graph,
    transform_graph_coords,
    transform_graph_coords_tensor,
)
from graph_dr.ensemble_eval import evaluate_ensemble_and_certify
from graph_dr.eval_runner import run_eval_stage
from graph_dr.fusion_head.corn_head import corn_loss, decode_corn_logits
from graph_dr.graph_stream.vessel_to_graph import dummy_graph, make_graph_data
from graph_dr.models.dinov2_coupled_gat import DINOv2CoupledGATModel, LoRALinear, SpatialVesselNodeAligner
from graph_dr.ops.colab_runner import get_paths, load_configs, run_stage_with_logging
from graph_dr.ops.manifests import QuarantineViolationError, save_manifest
from graph_dr.train import build_ablation_jobs, build_model_from_config, train_one_run


def test_certification_parity_with_eval_script():
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import eval_label_shift_and_cp as scr

    rng = np.random.default_rng(123)
    lg_cal = rng.normal(0.0, 1.5, size=(200, 4))
    lg_tgt = rng.normal(0.3, 1.5, size=(120, 4))
    p_cal, _ = decode_corn_logits(lg_cal)
    p_tgt, _ = decode_corn_logits(lg_tgt)
    y_cal = np.array([rng.choice(5, p=r) for r in p_cal], dtype=np.int64)
    y_tgt = np.array([rng.choice(5, p=r) for r in p_tgt], dtype=np.int64)

    p_src = np.clip(p_cal.mean(axis=0), 1e-6, 1.0)
    p_src /= p_src.sum()

    # 1. MAPLS (tau=200, pi_0=p_src) parity
    q_post_mod, q_hat_mod, w_hat_mod = adapt_mapls(p_tgt, p_src, tau=200.0, pi0=None)
    q_hat_scr, w_hat_scr = scr.em_mlls_label_shift(p_tgt, p_src, tau=200.0, pi0=None)
    q_post_scr, _ = scr.apply_importance_weights(p_tgt, w_hat_scr, lam=1.0)
    assert np.allclose(q_hat_mod, q_hat_scr, atol=1e-6)
    assert np.allclose(w_hat_mod, w_hat_scr, atol=1e-6)
    assert np.allclose(q_post_mod, q_post_scr, atol=1e-6)

    # 2. Label-conditional OCP parity (baseline & RPS)
    for var_name, fn_mod, fn_scr in (
        ("label_cond_baseline", baseline_scores_all_classes, scr.baseline_scores_all_classes),
        ("label_cond_rps", rps_scores_all_classes, scr.rps_scores_all_classes),
    ):
        l_m, u_m, q_m = predict_label_conditional_sets(p_cal, y_cal, p_tgt, alpha=0.10, score_fn=fn_mod)
        l_s, u_s, q_s = scr.predict_label_conditional_sets(p_cal, y_cal, p_tgt, alpha=0.10, score_fn=fn_scr)
        assert np.array_equal(l_m, l_s) and np.array_equal(u_m, u_s)
        assert abs(q_m - q_s) < 1e-6
        ev = evaluate_label_conditional_ocp(p_cal, y_cal, p_tgt, y_tgt, alpha=0.10, variant=var_name)
        assert (l_m <= u_m).all()
        assert 0.0 <= ev["coverage"] <= 1.0

    # 3. MAPLS-weighted LTT parity
    scores_cal = 1.0 - p_cal.max(axis=1)
    scaler = ScoreScaler(scores_cal)
    s_cal = scaler(scores_cal)
    err_cal = (np.argmax(p_cal, axis=1) != y_cal).astype(int)
    w_cal = np.clip(w_hat_mod[y_cal], 0.05, 25.0)
    grid = threshold_grid(0.05, 0.005)
    t_mod, _ = select_weighted_ltt_threshold(s_cal, err_cal, w_cal, alpha=0.10, delta=0.10, grid=grid)
    t_mod2, _, n_eff = calibrate_mapls_weighted_ltt(s_cal, err_cal, y_cal, w_hat_mod, alpha=0.10, delta=0.10, grid=grid)
    t_scr = scr.select_weighted_ltt_threshold(s_cal, err_cal, w_cal, alpha=0.10, delta=0.10, grid=grid)
    assert t_mod == t_scr and t_mod2 == t_scr
    assert n_eff > 0.0


def test_c5_forward_backward_empty_graph_and_grad_flow():
    torch.manual_seed(42)
    model = DINOv2CoupledGATModel(
        backbone_name="vit_small_patch14_reg4_dinov2.lvd142m",
        pretrained=False,
        backbone_img_size=518,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        unfreeze_last_blocks=4,
        grad_checkpointing=False,
    )
    model.train()

    # Mixed batch: image 0 has 6 vessel nodes + edges, image 1 has 1 dummy node + 0 edges
    images = torch.rand(2, 3, 512, 512)
    grades = torch.tensor([0, 3], dtype=torch.long)
    gx = torch.cat([torch.rand(6, 6), torch.zeros(1, 6)], dim=0)
    gx[:6, :2] = gx[:6, :2].clamp(0.05, 0.95)
    gei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    gea = torch.rand(6, 5)
    gb = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.long)

    out = model.forward_with_features(
        images=images,
        graph_x=gx,
        graph_edge_index=gei,
        graph_edge_attr=gea,
        graph_batch=gb,
    )
    assert out["logits"].shape == (2, 4)
    assert out["embedding"].shape == (2, 256)

    # Normal forward() matches GraphDRModel Tensor contract
    lg_direct = model(images=images, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
    assert isinstance(lg_direct, torch.Tensor) and lg_direct.shape == (2, 4)

    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    loss = corn_loss(out["logits"], grades)
    assert torch.isfinite(loss)
    loss.backward()

    # Frozen early ViT blocks must have grad is None
    early_blk = model.semantic_encoder.backbone.blocks[0]
    assert early_blk.mlp.fc1.weight.grad is None
    assert early_blk.attn.qkv.base.weight.grad is None
    assert model.semantic_encoder.backbone.patch_embed.proj.weight.grad is None

    # Early-block LoRA_B, unfrozen last-4 blocks, final norm, LesionScorer, GATv2, CORN must get non-zero grad
    assert early_blk.attn.qkv.lora_B.grad is not None and early_blk.attn.qkv.lora_B.grad.abs().sum() > 0
    last_blk = model.semantic_encoder.backbone.blocks[-1]
    assert last_blk.mlp.fc1.weight.grad is not None and last_blk.mlp.fc1.weight.grad.abs().sum() > 0
    assert model.semantic_encoder.backbone.norm.weight.grad is not None
    assert model.fusion.lesion_scorer.scorer[0].weight.grad.abs().sum() > 0
    assert model.fusion.convs[0].lin_l.weight.grad.abs().sum() > 0
    assert model.corn_head.fc.weight.grad.abs().sum() > 0

    # After 1 step (B != 0), LoRA_A also receives non-zero gradient on next backward
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss2 = corn_loss(model(images=images, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb), grades)
    loss2.backward()
    assert early_blk.attn.qkv.lora_A.grad is not None and early_blk.attn.qkv.lora_A.grad.abs().sum() > 0

    # Literal 0-vessel-node empty graph edge case (both images have 0 vessel nodes)
    out_empty = model.forward_with_features(
        images=images,
        graph_x=torch.zeros((0, 6)),
        graph_edge_index=torch.zeros((2, 0), dtype=torch.long),
        graph_edge_attr=torch.zeros((0, 5)),
        graph_batch=torch.zeros((0,), dtype=torch.long),
    )
    assert out_empty["logits"].shape == (2, 4)
    assert out_empty["embedding"].shape == (2, 256)
    assert torch.isfinite(out_empty["logits"]).all()


def test_c5_spatial_alignment_invariance_and_explain():
    torch.manual_seed(7)
    # Construct strongly asymmetric 512x512 RGB spatial pattern and random vessel coords
    yy = torch.linspace(0.0, 1.0, 512).view(1, 512, 1).expand(1, 512, 512)
    xx = torch.linspace(0.0, 1.0, 512).view(1, 1, 512).expand(1, 512, 512)
    img0 = torch.cat([xx, yy, (xx * 2.0 - yy).sin()], dim=0)  # (3, 512, 512)

    coords = torch.tensor([[0.15, 0.25], [0.72, 0.18], [0.41, 0.83], [0.90, 0.62]], dtype=torch.float32)
    gx0 = torch.cat([coords, torch.rand(4, 4)], dim=-1)
    g0 = make_graph_data(gx0, torch.tensor([[0, 1], [1, 0]], dtype=torch.long), torch.rand(2, 5))
    gb = torch.zeros(4, dtype=torch.long)

    # Sample baseline visual pattern after 512->518 resize + 37x37 adaptive map (exact spatial grid inside C5)
    fmap0 = F.interpolate(img0.unsqueeze(0), size=(518, 518), mode="bilinear", align_corners=False)
    ref_feats = SpatialVesselNodeAligner.sample_visual_at_coords(fmap0, gx0[:, :2], gb)

    # Check exact alignment across every combination of hflip, vflip, rot90 (training transforms + TTA)
    for hflip in (False, True):
        for vflip in (False, True):
            for rot_k in (0, 1, 2, 3):
                im_t = img0.clone()
                if hflip:
                    im_t = torch.flip(im_t, dims=[-1])
                if vflip:
                    im_t = torch.flip(im_t, dims=[-2])
                if rot_k > 0:
                    im_t = torch.rot90(im_t, k=rot_k, dims=[-2, -1])

                g_t = transform_graph_coords(g0, hflip=hflip, vflip=vflip, rot90_k=rot_k)
                gx_tensor_t = transform_graph_coords_tensor(gx0, hflip=hflip, vflip=vflip, rot90_k=rot_k)
                assert torch.allclose(g_t.x, gx_tensor_t, atol=1e-6)

                fmap_t = F.interpolate(im_t.unsqueeze(0), size=(518, 518), mode="bilinear", align_corners=False)
                sampled_t = SpatialVesselNodeAligner.sample_visual_at_coords(fmap_t, g_t.x[:, :2], gb)
                max_diff = float((sampled_t - ref_feats).abs().max().item())
                assert max_diff < 1e-5, f"Mismatch for hflip={hflip}, vflip={vflip}, rot_k={rot_k}: {max_diff}"

    # Also verify augment_rgb_and_graph keeps sync_graph_coords=True consistent and does not mutate input graph
    orig_clone = g0.x.clone()
    aug_img, aug_g = augment_rgb_and_graph(img0, g0, sync_graph_coords=True, apply_color_jitter=False)
    assert torch.allclose(g0.x, orig_clone)
    assert aug_img.shape == img0.shape and aug_g.x.shape == g0.x.shape

    # Explainability check on C5 model
    model = DINOv2CoupledGATModel(pretrained=False, grad_checkpointing=False)
    model.eval()
    exp_out = model(
        images=img0.unsqueeze(0),
        graph_x=gx0,
        graph_edge_index=g0.edge_index,
        graph_edge_attr=g0.edge_attr,
        graph_batch=gb,
        return_explain=True,
    )
    assert isinstance(exp_out, dict)
    assert exp_out["logits"].shape == (1, 4) and exp_out["embedding"].shape == (1, 256)
    ex = exp_out["explain"]
    assert ex["lesion_coords"].shape == (1, 32, 2)
    assert (ex["lesion_coords"] >= 0.0).all() and (ex["lesion_coords"] <= 1.0).all()
    assert ex["lesion_confidence"].shape == (1, 32)
    assert (ex["lesion_confidence"] >= 0.0).all() and (ex["lesion_confidence"] <= 1.0).all()
    assert len(ex["top_cross_edges"][0]) > 0
    edge0 = ex["top_cross_edges"][0][0]
    assert edge0["src_type"] in ("lesion", "vessel") and edge0["dst_type"] in ("lesion", "vessel")
    assert edge0["attention"] >= 0.0


def test_c5_queue_isolation_and_stage04_cross_arch_ensemble(tmp_path):
    cfg = load_configs(experiments_config_path="configs/experiments_v2.yaml")
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    cfg["calibration"]["ltt"]["n_resplits"] = 10
    cfg["calibration"]["ordinal_cp"]["n_bootstrap"] = 50
    cfg["experiments"]["ablations"]["C5_dinov2_coupled_gat"]["semantic_overrides"]["pretrained"] = False
    cfg["experiments"]["ablations"]["C5_dinov2_coupled_gat"]["semantic_overrides"]["grad_checkpointing"] = False
    cfg["experiments"]["ablations"]["C5_dinov2_coupled_gat"]["training_overrides"]["batch_size"] = 2
    paths = get_paths(cfg).ensure()

    # 1. Queue strictly schedules 1 canary job for C5_dinov2_coupled_gat seed=42
    allow = ["C5_dinov2_coupled_gat"]
    jobs = build_ablation_jobs(cfg, seed_stage="first_seed", ablation_allowlist=allow)
    assert len(jobs) == 1 and jobs[0]["id"] == "train_C5_dinov2_coupled_gat_s42"

    # Verify build_model_from_config builds C5 cleanly
    c5_model = build_model_from_config(cfg, "C5_dinov2_coupled_gat", use_stub=True)
    assert isinstance(c5_model, DINOv2CoupledGATModel)
    assert c5_model.uses_spatial_coords is True

    # 2. Train 1-step dummy canary + Stage 04 evaluation without touching C1-C4 or Messidor-2
    rows = []
    for i in range(4):
        rows.append({"image_id": f"ap_tr_{i}", "dataset": "aptos2019", "split": "train", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good", "ddr_is_primary": True, "camera_family": "topcon"})
    for i in range(4):
        rows.append({"image_id": f"ep_tr_{i}", "dataset": "eyepacs", "split": "train", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good", "ddr_is_primary": True, "camera_family": "unknown"})
    for i in range(25):
        rows.append({"image_id": f"apv_{i}", "dataset": "aptos2019", "split": "val", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 2 == 0 else "Usable", "ddr_is_primary": True, "camera_family": "unknown"})
    for i in range(30):
        iid = f"ddr_{i}"
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 120, dtype=np.uint8))
        rows.append({"image_id": iid, "dataset": "ddr", "split": "test", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 3 != 0 else "Usable", "ddr_is_primary": i < 25, "camera_family": "topcon"})
    df_m = pd.DataFrame(rows)
    save_manifest(df_m, paths.master_manifest_path)

    g_sample = make_graph_data(
        x=torch.tensor([[0.25, 0.35, 3.0, 2.0, 0.8, 1.0], [0.75, 0.65, 1.0, 1.5, 0.7, 0.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[5.0, 8.0, 1.6, 2.0, 0.8], [5.0, 8.0, 1.6, 2.0, 0.8]]),
    )
    torch.save({iid: g_sample for iid in df_m["image_id"]}, Path(paths.graph_cache) / "graphs_chunk_0000.pt")

    train_df = df_m[df_m["split"] == "train"].reset_index(drop=True)
    val_df = df_m[df_m["split"] == "val"].reset_index(drop=True)
    res_tr = train_one_run(
        cfg, paths, "C5_dinov2_coupled_gat", seed=42,
        train_df=train_df, val_df=val_df, use_stub=True,
        max_epochs=1, max_steps_per_epoch=1,
    )
    assert Path(res_tr["best_ckpt"]).exists()

    # Stage 04 evaluation for C5 only (C1/C3 absent -> skips C1/C3 blends gracefully, certifies C5_s42)
    st_ev = run_stage_with_logging(
        "04_certify_eval",
        lambda: run_eval_stage(
            cfg, paths, run_action="continue_run", target_ablation="all",
            seed_stage="first_seed", allow_messidor2_final_once=False,
            use_stub=True, ablation_allowlist=allow, run_tta=True, run_ensemble=True,
        ),
        paths,
    )
    assert st_ev["done_count"] == 1 and st_ev["total_jobs"] == 3
    res_dir = Path(paths.results)
    assert (res_dir / "C5_dinov2_coupled_gat_seed42_eval.npz").exists()
    assert (res_dir / "C5_dinov2_coupled_gat_seed42_tta4.npz").exists()
    assert (res_dir / "C5_s42_eval.npz").exists()

    # 3. Create synthetic C1 & C3 full-seed .npz files and verify cross-arch blends (C3+C5 and C1_C3+C5)
    c5_z = np.load(res_dir / "C5_dinov2_coupled_gat_seed42_eval.npz", allow_pickle=True)
    for ab in ("C1_convnext", "C3_convnext_gat"):
        for sd in (42, 123, 2026):
            np.savez(res_dir / f"{ab}_seed{sd}_eval.npz", **{k: c5_z[k] for k in c5_z.files})
    rep_paths = evaluate_ensemble_and_certify(res_dir, cfg, ablations=("C1_convnext", "C3_convnext_gat"), seeds=(42, 123, 2026), suffixes=("eval",))
    rep = json.loads(rep_paths["ensemble_json"].read_text(encoding="utf-8"))
    models_out = rep["views"]["eval"]["models"]
    for k in ("C1_ens3", "C3_ens3", "C1_C3_ens6_50_50", "C5_s42", "C3_ens3_C5_50_50", "C1_C3_ens6_C5_50_50"):
        assert k in models_out
    assert "mapls_tau200_qwk" in models_out["C1_C3_ens6_C5_50_50"]["datasets"]["ddr_primary"]
    reg_a = models_out["C1_C3_ens6_C5_50_50"]["certification"]["regime_a_zeroshot_val_to_external"]
    assert "label_cond_baseline" in reg_a["ocp_audit_090"]
    assert len(reg_a["mapls_tau200_weighted_ltt"]) > 0
