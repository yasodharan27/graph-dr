"""Evaluation & statistical certification runner (GPU inference -> `.npz` -> CPU LTT/Mondrian/OCP)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from graph_dr.certification.ltt_gate import ScoreScaler, apply_gate, select_threshold, threshold_grid, validity_check
from graph_dr.certification.mondrian import evaluate_marginal_vs_mondrian, filter_allowed_quality_tiers, make_subgroup_keys
from graph_dr.certification.ordinal_cp import conformal_quantile, evaluate_ocp, mondrian_ocp, ocp_nonconformity_scores
from graph_dr.data.kfold import load_kfold_eval_manifest
from graph_dr.data.transforms import transform_graph_coords_tensor
from graph_dr.ensemble_eval import decode_probs_raw05, evaluate_ensemble_and_certify
from graph_dr.eval.metrics import compute_dr_metrics
from graph_dr.eval.stats import paired_bootstrap_ci
from graph_dr.frontend.preprocess import ShardFrameReader, extract_ddr_tar, preprocess_file, retry_io
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.ops.colab_runner import GraphDRPaths, get_paths, load_configs, run_job_queue
from graph_dr.ops.manifests import QuarantineViolationError, assert_no_quarantined, load_manifest
from graph_dr.train import (
    GraphDRDataset,
    _resolve_ablation_cfg,
    build_ablation_jobs,
    build_model_from_config,
    collate_graph_dr_batch,
    compute_train_graph_norm_stats,
    load_graph_lookup,
)


def cache_external_images_locally(
    df: pd.DataFrame,
    preprocessed_dir: str | Path,
    local_ext_dir: str | Path,
    ddr_tar_path: str | Path | None = None,
    local_ddr_raw: str | Path | None = None,
    max_workers: int = 8,
) -> Path:
    """Copy or preprocess non-shard evaluation PNGs once into local disk to avoid Drive FUSE thrashing."""
    ext_dir = Path(local_ext_dir)
    ext_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = Path(preprocessed_dir)

    if "source_kind" in df.columns:
        non_shard = df[df["source_kind"].astype(str) != "crop_npy_shard"]
    else:
        non_shard = df

    if non_shard.empty:
        return ext_dir

    missing_rows = []
    reused = 0
    for _, row in non_shard.iterrows():
        iid = str(row["image_id"])
        dst = ext_dir / f"{iid}.png"
        if dst.exists() and dst.stat().st_size > 0:
            reused += 1
        elif (prep_dir / f"{iid}.png").exists() or (row.get("raw_path") is not None and pd.notna(row.get("raw_path"))):
            missing_rows.append(row)

    if not missing_rows:
        print(f"[eval_cache] Reusing {reused} cached local external images in {ext_dir}", flush=True)
        return ext_dir

    # Extract DDR tar locally only if preprocessed PNGs are missing for tar_member rows
    ddr_root = None
    need_ddr_tar = any(
        str(r.get("dataset", "")).lower() == "ddr"
        and str(r.get("source_kind", "")) == "tar_member"
        and not (prep_dir / f"{r['image_id']}.png").exists()
        for r in missing_rows
    )
    if need_ddr_tar and ddr_tar_path and Path(ddr_tar_path).exists() and local_ddr_raw:
        ddr_root = extract_ddr_tar(ddr_tar_path, local_ddr_raw)

    total = len(missing_rows)
    print(f"[eval_cache] Caching {total} external images to {ext_dir} ({reused} already cached)...", flush=True)

    def _fetch_one(row) -> str:
        iid = str(row["image_id"])
        dst = ext_dir / f"{iid}.png"
        src_prep = prep_dir / f"{iid}.png"
        if src_prep.exists():
            retry_io(lambda: shutil.copy2(str(src_prep), str(dst)))
            return iid
        raw_val = row.get("raw_path")
        if raw_val is not None and not (isinstance(raw_val, float) and np.isnan(raw_val)):
            raw_str = str(raw_val)
            src_raw = None
            if ddr_root is not None and str(row.get("dataset", "")).lower() == "ddr":
                cand = ddr_root / "DR_grading" / "test" / raw_str
                src_raw = cand if cand.exists() else (ddr_root / raw_str)
            else:
                src_raw = Path(raw_str)
            if src_raw.exists():
                preprocess_file(src_raw, dst, is_preprocessed=bool(row.get("is_preprocessed", False)))
        return iid

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = [pool.submit(_fetch_one, row) for row in missing_rows]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 500 == 0 or done == total:
                print(f"[eval_cache] Cached {done}/{total} external images", flush=True)

    return ext_dir


@torch.no_grad()
def infer_and_save_npz(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    ablation: str,
    seed: int,
    allow_messidor2_final_once: bool = False,
    use_stub: bool = False,
    graph_lookup: dict[str, Any] | None = None,
    shard_reader: ShardFrameReader | None = None,
    graph_norm_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    tta_views: int = 1,
    fold_id: int | None = None,
    kfold_splits_path: str | Path | None = None,
) -> Path:
    """Run frozen inference (`tta_views` 1 or 4) on val/external sets and save logits/probs/embeddings."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if allow_messidor2_final_once and fold_id is not None:
        raise ValueError("fold_id cannot be combined with allow_messidor2_final_once.")

    exp = cfg["experiments"]
    if fold_id is not None:
        ckpt_path = Path(paths.drive_root) / "checkpoints_kfold5" / ablation / f"fold_{int(fold_id)}" / "best.pt"
    else:
        ckpt_path = Path(paths.checkpoints) / ablation / f"seed_{seed}" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing best checkpoint: {ckpt_path}")

    ab_cfg, sem_cfg, tr_cfg = _resolve_ablation_cfg(cfg, ablation)
    if ab_cfg["use_graph"] and graph_lookup is None:
        local_g_dir = str(Path(paths.local_root) / "local_graphs")
        graph_lookup = load_graph_lookup(paths.graph_cache, local_graph_dir=local_g_dir)
    elif graph_lookup is None:
        graph_lookup = {}

    model = build_model_from_config(cfg, ablation, use_stub=use_stub).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])

    if fold_id is not None:
        splits_p = Path(kfold_splits_path) if kfold_splits_path else (Path(paths.manifests) / exp.get("kfold_splits_filename", "kfold5_splits.parquet"))
        fold_train_df, df = load_kfold_eval_manifest(
            paths.master_manifest_path,
            splits_p,
            fold_id=int(fold_id),
            n_splits=int(exp.get("n_folds", 5)),
        )
    else:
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
        fold_train_df = None

    if model.graph_encoder is not None and graph_lookup:
        if graph_norm_stats is None:
            if fold_train_df is None:
                fold_train_df = load_manifest(
                    paths.master_manifest_path,
                    datasets=exp["datasets"]["train_sources"],
                    splits=["train"],
                    caller_context="eval_graph_norm",
                )
            graph_norm_stats = compute_train_graph_norm_stats(
                graph_lookup, fold_train_df["image_id"].astype(str).tolist()
            )
        nm, ns, em, es = graph_norm_stats
        model.graph_encoder.set_norm_stats(nm, ns, em, es)

    model.eval()

    img_size = int(sem_cfg.get("img_size", 224))
    use_images = bool(ab_cfg["use_semantic"])
    sync_coords = bool(getattr(model, "uses_spatial_coords", False) or ab_cfg.get("uses_spatial_coords", False))
    owns_reader = False
    if use_images and shard_reader is None:
        shard_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2)
        owns_reader = True

    local_ext_dir = paths.preprocessed_cache
    if use_images:
        local_ext_dir = cache_external_images_locally(
            df,
            paths.preprocessed_cache,
            Path(paths.local_root) / "local_ext_images",
            ddr_tar_path=paths.ddr_tar_path,
            local_ddr_raw=paths.local_ddr_raw,
        )
        if fold_id is None and shard_reader is not None and "source_kind" in df.columns and "shard_path" in df.columns:
            for sp in sorted(df[df["source_kind"].astype(str) == "crop_npy_shard"]["shard_path"].dropna().unique()):
                shard_reader._get_shard_array(str(sp), pin=True)

    ds = GraphDRDataset(
        df,
        local_ext_dir,
        graph_lookup,
        img_size=img_size,
        shard_reader=shard_reader,
        use_images=use_images,
        pin_shards=(fold_id is None),
        pin_datasets=("aptos2019",) if fold_id is not None else (),
    )
    nw = 0 if len(df) < 256 else min(2, int(exp["training"].get("num_workers", 2)))
    loader = DataLoader(
        ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=nw,
        collate_fn=collate_graph_dr_batch,
    )

    n_views = 4 if (int(tta_views) == 4 and use_images) else 1
    tta_specs = [(False, False), (True, False), (False, True), (True, True)] if n_views == 4 else [(False, False)]
    logits_list, probs_list, emb_list = [], [], []
    n_batches = max(1, len(loader))
    for b_idx, batch in enumerate(loader):
        imgs = batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None
        gx = batch["graph_x"].to(device, non_blocking=True)
        gei = batch["graph_edge_index"].to(device, non_blocking=True)
        gea = batch["graph_edge_attr"].to(device, non_blocking=True)
        gb = batch["graph_batch"].to(device, non_blocking=True)

        v_lg, v_pr, v_em = [], [], []
        for do_hf, do_vf in tta_specs:
            if imgs is not None and (do_hf or do_vf):
                v_img = imgs
                if do_hf:
                    v_img = torch.flip(v_img, dims=[3])
                if do_vf:
                    v_img = torch.flip(v_img, dims=[2])
                v_gx = transform_graph_coords_tensor(gx, hflip=do_hf, vflip=do_vf) if sync_coords else gx
            else:
                v_img = imgs
                v_gx = gx
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model.forward_with_features(
                    images=v_img,
                    graph_x=v_gx,
                    graph_edge_index=gei,
                    graph_edge_attr=gea,
                    graph_batch=gb,
                )
            lg_np = out["logits"].float().cpu().numpy()
            pr_np, _ = decode_corn_logits(lg_np)
            v_lg.append(lg_np)
            v_pr.append(pr_np)
            v_em.append(out["embedding"].float().cpu().numpy())

        logits_list.append(np.mean(v_lg, axis=0))
        probs_list.append(np.mean(v_pr, axis=0))
        emb_list.append(np.mean(v_em, axis=0))
        if (b_idx + 1) % 250 == 0 or (b_idx + 1) == n_batches:
            print(f"[eval_runner] {ablation} seed={seed} (tta={n_views}): batch {b_idx+1}/{n_batches}", flush=True)

    if owns_reader and shard_reader is not None:
        shard_reader.close()

    logits = np.concatenate(logits_list, axis=0)
    embeddings = np.concatenate(emb_list, axis=0)
    if n_views == 4:
        probs = np.concatenate(probs_list, axis=0)
        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-9, None)
        preds = decode_probs_raw05(probs)
    else:
        probs, preds = decode_corn_logits(logits)

    ddr_is_primary = (
        df["ddr_is_primary"].fillna(True).astype(bool).to_numpy()
        if "ddr_is_primary" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    camera_family = (
        df["camera_family"].fillna("unknown").astype(str).to_numpy()
        if "camera_family" in df.columns
        else np.array(["unknown"] * len(df))
    )

    if allow_messidor2_final_once:
        suffix = "messidor2_final_once_tta4" if n_views == 4 else "messidor2_final_once"
        out_path = Path(paths.results) / f"{ablation}_seed{seed}_{suffix}.npz"
    elif fold_id is not None:
        suffix = "tta4" if n_views == 4 else "eval"
        out_path = Path(paths.results) / "kfold5" / "preds" / f"{ablation}_fold{int(fold_id)}_{suffix}.npz"
    else:
        suffix = "tta4" if n_views == 4 else "eval"
        out_path = Path(paths.results) / f"{ablation}_seed{seed}_{suffix}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra_fields: dict[str, Any] = {}
    if "patient_group" in df.columns:
        extra_fields["patient_groups"] = df["patient_group"].fillna("unknown").astype(str).to_numpy()
    elif "patient_id" in df.columns:
        extra_fields["patient_groups"] = df["patient_id"].fillna("unknown").astype(str).to_numpy()
    if fold_id is not None:
        extra_fields["fold_id"] = np.int64(fold_id)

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
        ddr_is_primary=ddr_is_primary,
        camera_family=camera_family,
        **extra_fields,
    )
    print(f"[eval_runner] Saved {len(df)} predictions in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return out_path


def _safe_binary_auroc(err_vec: np.ndarray, score_vec: np.ndarray) -> float:
    if len(err_vec) == 0 or err_vec.min() == err_vec.max():
        return float("nan")
    return float(roc_auc_score(err_vec.astype(int), score_vec.astype(float)))


def _round_metrics_dict(m: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in m.items():
        if isinstance(v, float):
            out[k] = None if np.isnan(v) else round(v, 4)
        elif isinstance(v, list):
            out[k] = [None if (isinstance(x, float) and np.isnan(x)) else (round(x, 4) if isinstance(x, float) else x) for x in v]
        else:
            out[k] = v
    return out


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
        assert_no_quarantined(pd.DataFrame({"dataset": datasets}), context="certification")

    logits = z["logits"]
    probs = z["probs"]
    preds = z["preds"]
    grades = z["grades"]
    tiers = z["quality_tiers"].astype(str)
    splits = z["splits"].astype(str)
    n = len(grades)
    image_ids = z["image_ids"].astype(str) if "image_ids" in z else np.array([f"img_{i}" for i in range(n)])
    ddr_is_primary = z["ddr_is_primary"].astype(bool) if "ddr_is_primary" in z else np.ones(n, dtype=bool)
    camera_family = z["camera_family"].astype(str) if "camera_family" in z else np.array(["unknown"] * n)

    cal_mask = splits == "val"
    if cal_mask.all() or not cal_mask.any():
        rng = np.random.default_rng(int(cfg["calibration"]["ltt"]["seed"]))
        perm = rng.permutation(n)
        cal_mask = np.zeros(n, dtype=bool)
        cal_mask[perm[: n // 2]] = True
    test_mask = ~cal_mask

    # MedGate-style normalized risk score: 1 - max(prob)
    scores_raw = 1.0 - probs.max(axis=1)
    scaler = ScoreScaler(scores_raw[cal_mask])
    s_cal, s_test = scaler(scores_raw[cal_mask]), scaler(scores_raw[test_mask])

    cal_cfg = cfg["calibration"]
    grid = threshold_grid(float(cal_cfg["ltt"]["grid_start"]), float(cal_cfg["ltt"]["grid_step"]))

    err_defs = {
        "referable_error": ((probs[:, 2:].sum(axis=1) >= 0.5).astype(int) != (grades >= 2).astype(int)).astype(int),
        "severe_ordinal_error": (np.abs(preds - grades) > 1).astype(int),
    }

    medgate_detection = {
        "cal_score_auroc": {k: _safe_binary_auroc(v[cal_mask], scores_raw[cal_mask]) for k, v in err_defs.items()},
        "test_score_auroc": {k: _safe_binary_auroc(v[test_mask], scores_raw[test_mask]) for k, v in err_defs.items()},
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(npz_path).stem

    # 1. LTT & Mondrian (exclude Reject / pending_raw_iqa from Mondrian subgroup calibration)
    ltt_rows, mondrian_frames = [], []
    keep_m, excl_counts = filter_allowed_quality_tiers(tiers, tuple(cal_cfg["mondrian"]["allowed_tiers"]))
    groups_ds = make_subgroup_keys(tiers, datasets)
    has_ds_overlap = bool(set(groups_ds[cal_mask & keep_m]) & set(groups_ds[test_mask & keep_m]))
    # If val and external test come from disjoint datasets (e.g. val=APTOS/EyePACS, test=DDR/IDRiD),
    # cross-domain Mondrian must stratify by the shared domain-invariant subgroup (`quality_tier`: Good vs Usable).
    groups_transfer = tiers if not has_ds_overlap else groups_ds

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
                        scaler(scores_raw[m_cal]), err_vec[m_cal], groups_transfer[m_cal],
                        scaler(scores_raw[m_test]), err_vec[m_test], groups_transfer[m_test],
                        alpha=float(alpha), delta=float(delta), grid=grid,
                        min_cal_per_group=int(cal_cfg["mondrian"]["min_cal_per_group"]),
                    )
                    df_m["risk_type"] = err_name
                    df_m["strata_mode"] = "quality_tier_transfer" if not has_ds_overlap else "quality_tier_x_dataset"
                    df_m["marginal_unsafe_cells"] = summary["marginal_unsafe_cells"]
                    df_m["mondrian_unsafe_cells"] = summary["mondrian_unsafe_cells"]
                    df_m["excluded_reject"] = excl_counts["Reject"]
                    df_m["excluded_pending_raw_iqa"] = excl_counts["pending_raw_iqa"]
                    mondrian_frames.append(df_m)

                    # Also evaluate within-external-test 50/50 split on (quality_tier | camera_family) for DDR/IDRiD
                    if not has_ds_overlap and int(m_test.sum()) >= 40:
                        rng_m = np.random.default_rng(int(cal_cfg["ltt"]["seed"]))
                        ext_idx = np.where(m_test)[0]
                        perm_m = rng_m.permutation(ext_idx)
                        c_idx, t_idx = perm_m[: len(perm_m) // 2], perm_m[len(perm_m) // 2 :]
                        cam_groups = make_subgroup_keys(tiers, np.char.add(datasets, np.char.add(":", camera_family)))
                        df_cam, cam_sum = evaluate_marginal_vs_mondrian(
                            scaler(scores_raw[c_idx]), err_vec[c_idx], cam_groups[c_idx],
                            scaler(scores_raw[t_idx]), err_vec[t_idx], cam_groups[t_idx],
                            alpha=float(alpha), delta=float(delta), grid=grid,
                            min_cal_per_group=int(cal_cfg["mondrian"]["min_cal_per_group"]),
                        )
                        df_cam["risk_type"] = err_name
                        df_cam["strata_mode"] = "external_quality_x_camera_split"
                        df_cam["marginal_unsafe_cells"] = cam_sum["marginal_unsafe_cells"]
                        df_cam["mondrian_unsafe_cells"] = cam_sum["mondrian_unsafe_cells"]
                        df_cam["excluded_reject"] = excl_counts["Reject"]
                        df_cam["excluded_pending_raw_iqa"] = excl_counts["pending_raw_iqa"]
                        mondrian_frames.append(df_cam)

    ltt_csv = out_dir / f"{stem}_ltt.csv"
    df_ltt = pd.DataFrame(ltt_rows)
    df_ltt.to_csv(ltt_csv, index=False)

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
            probs[cal_mask], grades[cal_mask], groups_transfer[cal_mask],
            probs[test_mask], grades[test_mask], groups_transfer[test_mask],
            alpha=alpha,
        )
        for g_name, g_res in m_ocp.items():
            ocp_rows.append({"target_coverage": target_cov, "subgroup": g_name, **g_res})

    ocp_csv = out_dir / f"{stem}_ocp.csv"
    df_ocp = pd.DataFrame(ocp_rows)
    df_ocp.to_csv(ocp_csv, index=False)

    # 3. Overall DR Metrics + Full Per-Dataset Breakdown (including DDR primary/broader & IDRiD n=100/n=103)
    dr_m = compute_dr_metrics(probs[test_mask], grades[test_mask], preds[test_mask], logits=logits[test_mask])
    boot = paired_bootstrap_ci(
        err_defs["referable_error"][test_mask],
        np.zeros_like(err_defs["referable_error"][test_mask]),
        n_boot=int(cal_cfg["ordinal_cp"]["n_bootstrap"]),
        seed=int(cal_cfg["ordinal_cp"]["bootstrap_seed"]),
    )
    metrics_csv = out_dir / f"{stem}_metrics.csv"
    flat_metrics = {
        k: v for k, v in dr_m.items() if k not in ("confusion_matrix", "cut_aurocs", "pred_counts", "true_counts")
    }
    for idx_c, auc_v in enumerate(dr_m["cut_aurocs"], start=1):
        flat_metrics[f"auroc_ge{idx_c}"] = auc_v
    pd.DataFrame([{**flat_metrics, "ref_err_ci_low": boot["ci_low"], "ref_err_ci_high": boot["ci_high"]}]).to_csv(
        metrics_csv, index=False
    )

    per_ds_summary: dict[str, dict[str, Any]] = {}
    idrid_exclusions = frozenset({"idrid_IDRiD_088", "idrid_IDRiD_089", "idrid_IDRiD_091", "IDRiD_088", "IDRiD_089", "IDRiD_091"})
    for ds_name in sorted(set(datasets)):
        ds_mask = datasets == ds_name
        if ds_name.lower() == "ddr":
            prim_mask = ds_mask & ddr_is_primary
            if prim_mask.any() and int(prim_mask.sum()) != int(ds_mask.sum()):
                m_prim = _round_metrics_dict(
                    compute_dr_metrics(probs[prim_mask], grades[prim_mask], preds[prim_mask], logits=logits[prim_mask])
                )
                per_ds_summary["ddr_primary"] = {"n": int(prim_mask.sum()), **m_prim}
            m_broad = _round_metrics_dict(
                compute_dr_metrics(probs[ds_mask], grades[ds_mask], preds[ds_mask], logits=logits[ds_mask])
            )
            per_ds_summary["ddr_broader"] = {"n": int(ds_mask.sum()), **m_broad}
        elif ds_name.lower() == "idrid":
            all_m = _round_metrics_dict(
                compute_dr_metrics(probs[ds_mask], grades[ds_mask], preds[ds_mask], logits=logits[ds_mask])
            )
            per_ds_summary["idrid_all_n103"] = {"n": int(ds_mask.sum()), **all_m}
            prim_mask = ds_mask & np.array([iid not in idrid_exclusions for iid in image_ids])
            if prim_mask.any():
                prim_m = _round_metrics_dict(
                    compute_dr_metrics(probs[prim_mask], grades[prim_mask], preds[prim_mask], logits=logits[prim_mask])
                )
                per_ds_summary["idrid_primary_n100"] = {"n": int(prim_mask.sum()), **prim_m}
        else:
            m_ds = _round_metrics_dict(
                compute_dr_metrics(probs[ds_mask], grades[ds_mask], preds[ds_mask], logits=logits[ds_mask])
            )
            per_ds_summary[ds_name] = {"n": int(ds_mask.sum()), **m_ds}

    ltt_snap = df_ltt[(df_ltt["alpha"] == 0.10) & (df_ltt["delta"] == 0.10)].to_dict(orient="records") if not df_ltt.empty else []
    ocp_snap = df_ocp[df_ocp["target_coverage"] == 0.90].to_dict(orient="records") if not df_ocp.empty else []
    mond_snap = []
    if not df_mondrian.empty:
        sub_m = df_mondrian[(df_mondrian["alpha"] == 0.10) & (df_mondrian["delta"] == 0.10)]
        mond_snap = sub_m.to_dict(orient="records")

    # 4. Auto-save timestamped Markdown + JSON summary under results/diagnostics/
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    summary_payload = {
        "stem": stem,
        "timestamp": ts,
        "overall_test": {**_round_metrics_dict(dr_m), "ref_err_ci_low": boot["ci_low"], "ref_err_ci_high": boot["ci_high"]},
        "medgate_score": _round_metrics_dict({
            "cal_referable_err_auroc": medgate_detection["cal_score_auroc"]["referable_error"],
            "test_referable_err_auroc": medgate_detection["test_score_auroc"]["referable_error"],
            "cal_severe_err_auroc": medgate_detection["cal_score_auroc"]["severe_ordinal_error"],
            "test_severe_err_auroc": medgate_detection["test_score_auroc"]["severe_ordinal_error"],
        }),
        "ltt_alpha010_delta010": ltt_snap,
        "mondrian_alpha010_delta010": mond_snap,
        "ocp_target090": ocp_snap,
        "per_dataset": per_ds_summary,
    }
    summary_json = diag_dir / f"eval_summary_{stem}_{ts}.json"
    summary_md = diag_dir / f"eval_summary_{stem}_{ts}.md"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    md_lines = [f"# Eval & Certification Summary: `{stem}`", f"Generated: {ts} UTC", ""]
    md_lines.append("## Per-Dataset Grading Metrics")
    md_lines.append("| Dataset | N | QWK | MAE | ECE | MeanAUROC | Cuts (>=1..>=4) |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---|")
    for ds_k, ds_v in per_ds_summary.items():
        md_lines.append(
            f"| {ds_k} | {ds_v['n']} | {ds_v['qwk']} | {ds_v['mae']} | {ds_v['ece']} | {ds_v['mean_auroc']} | `{ds_v['cut_aurocs']}` |"
        )
    md_lines.append("")
    md_lines.append("## MedGate Score & Statistical Certification (`alpha=0.10, delta=0.10`)")
    md_lines.append(f"- MedGate score error-detection AUROC (test referable / severe): `{summary_payload['medgate_score']['test_referable_err_auroc']}` / `{summary_payload['medgate_score']['test_severe_err_auroc']}`")
    for r in ltt_snap:
        md_lines.append(f"- LTT `{r['risk_type']}`: coverage=`{r['coverage']:.3f}`, risk=`{r['risk']}`, resplit_viol=`{r['violation_rate']:.3f}`")
    for r in ocp_snap:
        md_lines.append(f"- OCP 90% (`{r['subgroup']}`): cov=`{r['coverage']:.3f}`, avg_size=`{r['avg_set_size']:.2f}`, singleton=`{r['singleton_rate']:.3f}`, refer=`{r['refer_urgent_rate']:.3f}`, uncertain=`{r['uncertain_review_rate']:.3f}`")
    md_lines.append("")
    md_lines.append("## Confusion Matrices (rows=true 0..4, cols=pred 0..4)")
    for ds_k, ds_v in per_ds_summary.items():
        md_lines.append(f"- **{ds_k}**: `{ds_v['confusion_matrix']}`")
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "ltt": ltt_csv,
        "mondrian": mondrian_csv,
        "ocp": ocp_csv,
        "metrics": metrics_csv,
        "summary_md": summary_md,
        "summary_json": summary_json,
    }


def _eval_is_done(results_dir: Path, ablation: str, seed: int, suffix: str = "eval", require_tta4: bool = False) -> bool:
    stem = f"{ablation}_seed{seed}_{suffix}"
    ok_base = (
        (results_dir / f"{stem}.npz").exists()
        and (results_dir / f"{stem}_ltt.csv").exists()
        and (results_dir / f"{stem}_mondrian.csv").exists()
        and (results_dir / f"{stem}_ocp.csv").exists()
        and (results_dir / f"{stem}_metrics.csv").exists()
    )
    if not ok_base:
        return False
    if require_tta4:
        tta_stem = f"{ablation}_seed{seed}_tta4"
        return (
            (results_dir / f"{tta_stem}.npz").exists()
            and (results_dir / f"{tta_stem}_metrics.csv").exists()
        )
    return True


def run_eval_stage(
    cfg: dict[str, Any],
    paths: GraphDRPaths,
    run_action: str = "status",
    target_ablation: str = "all",
    target_seed: int = 42,
    seed_stage: str = "first_seed",
    allow_messidor2_final_once: bool = False,
    use_stub: bool = False,
    ablation_allowlist: list[str] | tuple[str, ...] | None = None,
    run_tta: bool = False,
    run_ensemble: bool = True,
) -> dict[str, Any]:
    """Run Stage 04 evaluation/certification (optional 4-view TTA + multi-seed ensemble certification)."""
    if allow_messidor2_final_once:
        ablation = next(iter(cfg["experiments"]["ablations"])) if target_ablation == "all" else target_ablation
        npz_path = infer_and_save_npz(cfg, paths, ablation, target_seed, allow_messidor2_final_once=True, use_stub=use_stub)
        out = run_certification_from_npz(npz_path, paths.results, cfg, allow_messidor2_final_once=True)
        return {"npz": str(npz_path), "outputs": {k: str(v) for k, v in out.items()}}

    all_jobs = build_ablation_jobs(cfg, seed_stage="all", ablation_allowlist=ablation_allowlist)
    results_dir = Path(paths.results)
    if target_ablation != "all" and run_action == "continue_run":
        if ablation_allowlist is not None and target_ablation not in set(ablation_allowlist):
            raise ValueError(f"target_ablation={target_ablation!r} is excluded by ablation_allowlist={list(ablation_allowlist)}")
        jobs = [{"id": f"eval_{target_ablation}_s{target_seed}", "ablation": target_ablation, "seed": int(target_seed)}]
    else:
        effective_stage = seed_stage if seed_stage in ("first_seed", "all") else "first_seed"
        jobs = [
            {"id": f"eval_{j['ablation']}_s{j['seed']}", "ablation": j["ablation"], "seed": int(j["seed"])}
            for j in build_ablation_jobs(cfg, seed_stage=effective_stage, ablation_allowlist=ablation_allowlist)
        ]

    if run_action == "status":
        for j in jobs:
            ckpt_ok = (Path(paths.checkpoints) / j["ablation"] / f"seed_{j['seed']}" / "best.pt").exists()
            done_ok = _eval_is_done(results_dir, j["ablation"], j["seed"], require_tta4=run_tta)
            print(f"[eval_status] {j['ablation']} seed={j['seed']}: ckpt={ckpt_ok} eval_done={done_ok}")
        done_jobs = [f"{j['ablation']}/seed_{j['seed']}" for j in all_jobs if _eval_is_done(results_dir, j["ablation"], j["seed"], require_tta4=run_tta)]
        return {"_stage_status": "passed" if len(done_jobs) == len(all_jobs) else "running", "done_count": len(done_jobs), "total_jobs": len(all_jobs)}

    exp = cfg["experiments"]
    need_graphs = any(exp["ablations"][j["ablation"]]["use_graph"] for j in jobs)
    shared_graphs = load_graph_lookup(paths.graph_cache, local_graph_dir=str(Path(paths.local_root) / "local_graphs")) if need_graphs else {}
    shared_norm = None
    if shared_graphs:
        train_df = load_manifest(
            paths.master_manifest_path,
            datasets=exp["datasets"]["train_sources"],
            splits=["train"],
            caller_context="eval_shared_norm",
        )
        shared_norm = compute_train_graph_norm_stats(shared_graphs, train_df["image_id"].astype(str).tolist())

    shared_reader = ShardFrameReader(paths.local_tmp_shards, max_cached_shards=2)
    run_outputs: list[dict[str, Any]] = []
    try:
        def _worker(job, hb):
            ab, sd = job["ablation"], int(job["seed"])
            eval_npz = results_dir / f"{ab}_seed{sd}_eval.npz"
            if not eval_npz.exists():
                eval_npz = infer_and_save_npz(
                    cfg,
                    paths,
                    ab,
                    sd,
                    allow_messidor2_final_once=False,
                    use_stub=use_stub,
                    graph_lookup=shared_graphs,
                    shard_reader=shared_reader,
                    graph_norm_stats=shared_norm,
                    tta_views=1,
                )
            else:
                print(f"[eval_stage] Reusing cached {eval_npz.name}", flush=True)
            hb()
            if not _eval_is_done(results_dir, ab, sd, suffix="eval"):
                out = run_certification_from_npz(eval_npz, paths.results, cfg, allow_messidor2_final_once=False)
                run_outputs.append({"ablation": ab, "seed": sd, "summary_json": str(out["summary_json"])})
            hb()

            if run_tta and exp["ablations"][ab]["use_semantic"]:
                tta_npz = results_dir / f"{ab}_seed{sd}_tta4.npz"
                if not tta_npz.exists():
                    tta_npz = infer_and_save_npz(
                        cfg,
                        paths,
                        ab,
                        sd,
                        allow_messidor2_final_once=False,
                        use_stub=use_stub,
                        graph_lookup=shared_graphs,
                        shard_reader=shared_reader,
                        graph_norm_stats=shared_norm,
                        tta_views=4,
                    )
                else:
                    print(f"[eval_stage] Reusing cached {tta_npz.name}", flush=True)
                hb()
                if not _eval_is_done(results_dir, ab, sd, suffix="tta4"):
                    run_certification_from_npz(tta_npz, paths.results, cfg, allow_messidor2_final_once=False)
                hb()

        stale_min = float(cfg["paths"].get("ops", {}).get("stale_lock_minutes", 15))
        if run_action == "continue_next":
            run_job_queue(
                jobs=jobs,
                locks_dir=paths.locks,
                run_action="continue_next",
                worker_fn=_worker,
                is_done_fn=lambda j: _eval_is_done(results_dir, j["ablation"], j["seed"], require_tta4=run_tta),
                stale_minutes=stale_min,
            )
        else:
            for j in jobs:
                if _eval_is_done(results_dir, j["ablation"], j["seed"], require_tta4=run_tta):
                    print(f"[eval_stage] Skipping already certified {j['ablation']} seed={j['seed']}")
                    continue
                _worker(j, lambda: None)
    finally:
        shared_reader.close()

    ens_outputs: dict[str, str] = {}
    if run_ensemble:
        active_abs = list(dict.fromkeys(j["ablation"] for j in all_jobs))
        active_seeds = [int(s) for s in exp["seeds"]]
        if len(active_abs) >= 2 or "C5_dinov2_coupled_gat" in active_abs:
            ens_res = evaluate_ensemble_and_certify(
                results_dir,
                cfg,
                ablations=active_abs[:2],
                seeds=active_seeds,
                suffixes=("eval", "tta4") if run_tta else ("eval",),
            )
            ens_outputs = {k: str(v) for k, v in ens_res.items()}

    if run_outputs:
        diag_dir = results_dir / "diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        comp_md = diag_dir / f"eval_compare_seed{target_seed}_{ts}.md"
        lines = [f"# Seed-{target_seed} Stage 04 Comparison", f"Generated: {ts} UTC", ""]
        for item in run_outputs:
            data = json.loads(Path(item["summary_json"]).read_text(encoding="utf-8"))
            lines.append(f"## {item['ablation']} (seed={item['seed']})")
            for ds_k, ds_v in data.get("per_dataset", {}).items():
                lines.append(f"- **{ds_k}** (`n={ds_v['n']}`): QWK=`{ds_v['qwk']}`, MeanAUROC=`{ds_v['mean_auroc']}`, Cuts=`{ds_v['cut_aurocs']}`")
            lines.append("")
        comp_md.write_text("\n".join(lines), encoding="utf-8")
        print(f"[eval_stage] Saved combined comparison -> {comp_md}", flush=True)

    done_jobs = [f"{j['ablation']}/seed_{j['seed']}" for j in all_jobs if _eval_is_done(results_dir, j["ablation"], j["seed"], require_tta4=run_tta)]
    return {
        "_stage_status": "passed" if len(done_jobs) == len(all_jobs) else "running",
        "done_count": len(done_jobs),
        "total_jobs": len(all_jobs),
        "completed_jobs": done_jobs,
        "seed_stage": seed_stage,
        "ensemble_reports": ens_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphDR Evaluation & Certification Runner")
    parser.add_argument("--ablation", default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-stage", default="first_seed")
    parser.add_argument("--action", default="continue_run")
    parser.add_argument("--config", default=None)
    parser.add_argument("--allow-messidor2-final-once", action="store_true")
    args = parser.parse_args()

    cfg = load_configs(experiments_config_path=args.config)
    paths = get_paths(cfg)
    if args.allow_messidor2_final_once:
        print("[eval_runner] Running QUARANTINED Messidor-2 final once-only inference...")
    run_eval_stage(
        cfg,
        paths,
        run_action=args.action,
        target_ablation=args.ablation,
        target_seed=args.seed,
        seed_stage=args.seed_stage,
        allow_messidor2_final_once=args.allow_messidor2_final_once,
    )


if __name__ == "__main__":
    main()
