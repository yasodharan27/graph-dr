"""Offline CPU verification suite for 5-fold patient-grouped CV (`Option A`) pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from graph_dr.data.kfold import (
    build_kfold5_splits,
    load_fold_manifests,
    load_kfold_eval_manifest,
    validate_kfold_splits,
)
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.graph_stream.vessel_to_graph import make_graph_data
from graph_dr.kfold_eval import evaluate_kfold5_and_certify, run_kfold_stage
from graph_dr.ops.colab_runner import GraphDRPaths, get_paths, load_configs, run_stage_with_logging
from graph_dr.ops.manifests import QuarantineViolationError, save_manifest
from graph_dr.train import build_kfold_jobs, train_one_run


def _setup_synthetic_workspace(tmp_path: Path) -> tuple[dict, GraphDRPaths, pd.DataFrame]:
    cfg = load_configs(experiments_config_path="configs/experiments_kfold5.yaml")
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    cfg["calibration"]["ltt"]["n_resplits"] = 10
    cfg["calibration"]["ordinal_cp"]["n_bootstrap"] = 50
    cfg["experiments"]["ablations"]["C5_dinov2_coupled_gat"]["semantic_overrides"]["pretrained"] = False
    cfg["experiments"]["ablations"]["C5_dinov2_coupled_gat"]["semantic_overrides"]["grad_checkpointing"] = False
    cfg["experiments"]["ablations"]["C5_dinov2_coupled_gat"]["training_overrides"]["batch_size"] = 2
    cfg["experiments"]["training"]["batch_size"] = 2
    paths = get_paths(cfg).ensure()

    rows = []
    # 25 APTOS images across train + val spanning grades 0..4
    for i in range(25):
        iid = f"aptos_a{i:03d}"
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 100 + i, dtype=np.uint8))
        rows.append({
            "image_id": iid,
            "dataset": "aptos2019",
            "split": "train" if i < 20 else "val",
            "source_kind": "raw_file",
            "raw_path": None,
            "shard_path": None,
            "shard_index": -1,
            "is_preprocessed": False,
            "grade": i % 5,
            "patient_id": iid,
            "camera_family": "aptos2019",
            "ddr_is_primary": False,
            "quality_tier": "Good",
        })

    # 30 EyePACS patients x 2 eyes (_left and _right) = 60 images across grades 0..4
    for p_idx in range(30):
        g = p_idx % 5
        sp = "train" if p_idx < 24 else "val"
        for side in ("left", "right"):
            iid = f"eyepacs_{100 + p_idx}_{side}"
            cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 80 + p_idx, dtype=np.uint8))
            rows.append({
                "image_id": iid,
                "dataset": "eyepacs",
                "split": sp,
                "source_kind": "raw_file",
                "raw_path": None,
                "shard_path": None,
                "shard_index": -1,
                "is_preprocessed": False,
                "grade": g,
                "patient_id": None if p_idx % 2 == 0 else f"eyepacs_{100 + p_idx}",  # tests fallback & explicit
                "camera_family": "eyepacs",
                "ddr_is_primary": False,
                "quality_tier": "Good" if p_idx % 3 != 0 else "Usable",
            })

    # External DDR (15 rows) + IDRiD (8 rows, including IDRiD_088) + quarantined Messidor-2 (5 rows)
    for i in range(15):
        iid = f"ddr_{i}"
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 120, dtype=np.uint8))
        rows.append({
            "image_id": iid,
            "dataset": "ddr",
            "split": "test",
            "source_kind": "raw_file",
            "raw_path": None,
            "shard_path": None,
            "shard_index": -1,
            "is_preprocessed": False,
            "grade": i % 5,
            "patient_id": iid,
            "camera_family": "topcon",
            "ddr_is_primary": i < 12,
            "quality_tier": "Good" if i % 2 == 0 else "Usable",
        })
    for iid in ["idrid_IDRiD_001", "idrid_IDRiD_002", "idrid_IDRiD_003", "idrid_IDRiD_004", "idrid_IDRiD_005", "idrid_IDRiD_088"]:
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 130, dtype=np.uint8))
        rows.append({
            "image_id": iid,
            "dataset": "idrid",
            "split": "test",
            "source_kind": "raw_file",
            "raw_path": None,
            "shard_path": None,
            "shard_index": -1,
            "is_preprocessed": False,
            "grade": 2,
            "patient_id": iid,
            "camera_family": "kowa",
            "ddr_is_primary": False,
            "quality_tier": "Good",
        })
    for i in range(5):
        rows.append({
            "image_id": f"messidor2_m{i}",
            "dataset": "messidor2",
            "split": "quarantined_test",
            "source_kind": "raw_file",
            "raw_path": None,
            "shard_path": None,
            "shard_index": -1,
            "is_preprocessed": False,
            "grade": i % 5,
            "patient_id": f"m2_{i}",
            "camera_family": "topcon",
            "ddr_is_primary": False,
            "quality_tier": "Good",
        })

    df_m = pd.DataFrame(rows)
    save_manifest(df_m, paths.master_manifest_path)

    g_sample = make_graph_data(
        x=torch.tensor([[0.22, 0.31, 3.0, 2.0, 0.8, 1.0], [0.78, 0.69, 1.0, 1.5, 0.7, 0.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[5.0, 8.0, 1.6, 2.0, 0.8], [5.0, 8.0, 1.6, 2.0, 0.8]]),
    )
    torch.save({iid: g_sample for iid in df_m["image_id"] if not iid.startswith("messidor2")}, Path(paths.graph_cache) / "graphs_chunk_0000.pt")
    return cfg, paths, df_m


def test_kfold5_splitter_zero_leakage_and_stratification(tmp_path):
    cfg, paths, _ = _setup_synthetic_workspace(tmp_path)
    splits_p = Path(paths.manifests) / "kfold5_splits.parquet"
    summary_p = Path(paths.manifests) / "kfold5_split_summary.md"

    df_sp = build_kfold5_splits(paths.master_manifest_path, splits_p, summary_p, n_splits=5, random_state=42)
    assert splits_p.exists() and summary_p.exists()
    # 25 aptos + 60 eyepacs = 85 in-distribution rows (no DDR/IDRiD/Messidor-2)
    assert len(df_sp) == 85
    assert set(df_sp["dataset"].unique()) == {"aptos2019", "eyepacs"}
    validate_kfold_splits(df_sp, expected_ids=set(df_sp["image_id"]), n_splits=5, require_all_grades_per_dataset=True)

    # Confirm left & right EyePACS eyes ALWAYS land in the exact same fold
    ep = df_sp[df_sp["dataset"] == "eyepacs"]
    assert ep.groupby("patient_group")["fold_id"].nunique().max() == 1

    # Idempotent rerun returns identical dataframe
    df_sp2 = build_kfold5_splits(paths.master_manifest_path, splits_p, summary_p, n_splits=5, random_state=42)
    assert df_sp.equals(df_sp2)

    # Injecting patient overlap or Messidor-2 fails loudly
    bad_leak = df_sp.copy()
    first_ep_pid = ep["patient_group"].iloc[0]
    idxs = bad_leak[bad_leak["patient_group"] == first_ep_pid].index
    bad_leak.loc[idxs[0], "fold_id"] = (int(bad_leak.loc[idxs[0], "fold_id"]) + 1) % 5
    with pytest.raises(AssertionError):
        validate_kfold_splits(bad_leak, n_splits=5, require_all_grades_per_dataset=False)

    bad_m2 = pd.concat([df_sp, pd.DataFrame([{"image_id": "m2_0", "dataset": "messidor2", "patient_group": "m2_0", "grade": 1, "fold_id": 0}])], ignore_index=True)
    with pytest.raises(QuarantineViolationError):
        validate_kfold_splits(bad_m2, n_splits=5, require_all_grades_per_dataset=False)

    # Check load_fold_manifests + load_kfold_eval_manifest isolation
    tr_df, va_df = load_fold_manifests(paths.master_manifest_path, splits_p, fold_id=0)
    assert len(tr_df) + len(va_df) == 85
    assert set(tr_df["patient_group"]).isdisjoint(set(va_df["patient_group"]))
    _, ev_df = load_kfold_eval_manifest(paths.master_manifest_path, splits_p, fold_id=0)
    assert set(ev_df["dataset"].unique()) == {"aptos2019", "eyepacs", "ddr", "idrid"}
    assert "messidor2" not in set(ev_df["dataset"].str.lower())


def test_kfold5_fold0_train_resume_eval_isolation(tmp_path):
    cfg, paths, df_orig = _setup_synthetic_workspace(tmp_path)
    manifest_bytes_before = Path(paths.master_manifest_path).read_bytes()
    run_kfold_stage(cfg, paths, run_mode="build_splits")

    # Train + resume C1_convnext on Fold 0
    splits_p = Path(paths.manifests) / "kfold5_splits.parquet"
    res1 = train_one_run(
        cfg, paths, "C1_convnext", seed=42, fold_id=0, kfold_splits_path=splits_p,
        use_stub=True, max_epochs=1, max_steps_per_epoch=1,
    )
    fold0_c1_dir = Path(paths.drive_root) / "checkpoints_kfold5" / "C1_convnext" / "fold_0"
    assert (fold0_c1_dir / "last.pt").exists()
    assert (fold0_c1_dir / "best.pt").exists()
    assert (fold0_c1_dir / "metrics_C1_convnext_fold0.csv").exists()
    res2 = train_one_run(
        cfg, paths, "C1_convnext", seed=42, fold_id=0, kfold_splits_path=splits_p,
        use_stub=True, max_epochs=2, max_steps_per_epoch=1,
    )
    assert (fold0_c1_dir / "DONE.json").exists()
    assert res2["fold_id"] == 0

    # Train C5_dinov2_coupled_gat on Fold 0 via isolated queue (locks/kfold5_*)
    jobs = build_kfold_jobs(cfg, ablation_allowlist=["C5_dinov2_coupled_gat"], fold_allowlist=[0, 1, 2, 3, 4])
    assert [j["id"] for j in jobs] == [f"kfold5_C5_dinov2_coupled_gat_f{k}" for k in range(5)]

    train_one_run(
        cfg, paths, "C5_dinov2_coupled_gat", seed=42, fold_id=0, kfold_splits_path=splits_p,
        use_stub=True, max_epochs=1, max_steps_per_epoch=1,
    )
    fold0_c5_dir = Path(paths.drive_root) / "checkpoints_kfold5" / "C5_dinov2_coupled_gat" / "fold_0"
    assert (fold0_c5_dir / "DONE.json").exists()

    # Standard checkpoints/ & master_manifest.parquet untouched
    assert not (Path(paths.checkpoints) / "C5_dinov2_coupled_gat").exists()
    assert not (Path(paths.checkpoints) / "C1_convnext").exists()
    assert Path(paths.master_manifest_path).read_bytes() == manifest_bytes_before

    # Run fold 0 eval (standard + synchronized 4-view TTA)
    out = run_stage_with_logging(
        "03b_kfold5",
        lambda: run_kfold_stage(
            cfg, paths, run_mode="eval",
            ablation_allowlist=["C5_dinov2_coupled_gat", "C1_convnext"],
            fold_allowlist=[0],
            run_tta=True,
            use_stub=True,
        ),
        paths,
    )
    preds_dir = Path(paths.results) / "kfold5" / "preds"
    for ab in ("C5_dinov2_coupled_gat", "C1_convnext"):
        for sfx in ("eval", "tta4"):
            p_npz = preds_dir / f"{ab}_fold0_{sfx}.npz"
            assert p_npz.exists()
            z = np.load(p_npz, allow_pickle=True)
            assert "messidor2" not in set(z["datasets"].astype(str))
    assert Path(out["outputs"]["report_md"]).exists()
    assert Path(out["outputs"]["calibration_bundle_npz"]).exists()


def test_kfold5_oof_stitching_certification_and_paired_significance(tmp_path):
    cfg, paths, df_m = _setup_synthetic_workspace(tmp_path)
    splits_p = Path(paths.manifests) / "kfold5_splits.parquet"
    df_sp = build_kfold5_splits(paths.master_manifest_path, splits_p, n_splits=5, random_state=42)

    preds_dir = Path(paths.results) / "kfold5" / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ext_df = df_m[df_m["dataset"].isin(["ddr", "idrid"])].reset_index(drop=True)

    rng = np.random.default_rng(99)
    for ab, boost in (("C5_dinov2_coupled_gat", 1.5), ("C1_convnext", 0.6)):
        for k in range(5):
            _, ev_df = load_kfold_eval_manifest(paths.master_manifest_path, splits_p, fold_id=k)
            y_ev = ev_df["grade"].to_numpy(dtype=np.int64)
            # Construct ordered CORN logits correlated with true grade
            lg = np.zeros((len(y_ev), 4), dtype=np.float64)
            for th in range(4):
                lg[:, th] = np.where(y_ev > th, boost, -boost) + rng.normal(0.0, 0.7, size=len(y_ev))
            probs, preds = decode_corn_logits(lg)
            embs = rng.normal(0.0, 1.0, size=(len(y_ev), 256)).astype(np.float32)

            for sfx in ("eval", "tta4"):
                np.savez(
                    preds_dir / f"{ab}_fold{k}_{sfx}.npz",
                    image_ids=ev_df["image_id"].to_numpy(),
                    logits=lg,
                    embeddings=embs,
                    probs=probs,
                    preds=preds,
                    grades=y_ev,
                    quality_tiers=ev_df["quality_tier"].to_numpy(),
                    datasets=ev_df["dataset"].to_numpy(),
                    splits=ev_df["split"].to_numpy(),
                    ddr_is_primary=ev_df["ddr_is_primary"].to_numpy(dtype=bool),
                    camera_family=ev_df["camera_family"].to_numpy(),
                    patient_groups=ev_df["patient_group"].to_numpy(),
                    fold_id=np.int64(k),
                )

    res = evaluate_kfold5_and_certify(
        paths, cfg,
        ablations=("C5_dinov2_coupled_gat", "C1_convnext"),
        folds=(0, 1, 2, 3, 4),
        suffixes=("eval", "tta4"),
        n_boot=50,
        kfold_splits_path=splits_p,
    )
    assert res["report_md"].exists() and res["report_json"].exists()
    assert res["calibration_bundle_npz"].exists() and res["calibration_bundle_json"].exists()

    rep = json.loads(res["report_json"].read_text(encoding="utf-8"))
    for v_name in ("eval", "tta4"):
        v = rep["views"][v_name]
        assert set(v["models"].keys()) == {"C5_kfold5", "C1_kfold5", "C1_C5_kfold5"}
        c5 = v["models"]["C5_kfold5"]
        assert c5["n_folds_done"] == 5
        assert c5["oof_metrics"]["combined_oof"]["n"] == len(df_sp) == 85
        assert "referable_auroc" in c5["oof_metrics"]["combined_oof"]
        assert "ddr_primary" in c5["external_metrics"]
        assert "mapls_tau200_qwk" in c5["external_metrics"]["ddr_primary"]
        assert "label_cond_baseline" in c5["certification"]["ocp_label_cond_090"]["ddr_primary"]
        assert len(c5["certification"]["mapls_tau200_weighted_ltt"]) > 0

        sig = v["paired_significance"]
        assert "aptos_val_qwk" in sig["fold_level_tests"]
        assert "oof_eyepacs" in sig["clustered_bootstrap"]
        assert sig["clustered_bootstrap"]["oof_eyepacs"]["n_clusters"] == 30  # 30 unique patient_groups
        assert "delta_qwk" in sig["clustered_bootstrap"]["oof_eyepacs"]

    # Bundle contains OOF calibration arrays and OCP quantiles ready for Messidor-2
    b_json = json.loads(res["calibration_bundle_json"].read_text(encoding="utf-8"))
    assert "C5_kfold5_tta4" in b_json["models"]
    assert len(b_json["models"]["C5_kfold5_tta4"]["ocp_label_cond_q_by_c"]["label_cond_baseline"]["alpha_0.10"]) == 5
    b_npz = np.load(res["calibration_bundle_npz"])
    assert "C5_kfold5_tta4__p_oof" in b_npz.files and len(b_npz["C5_kfold5_tta4__p_oof"]) == 85


def test_03b_notebook_generated_and_05_untouched():
    nb03b = Path(__file__).resolve().parents[1] / "notebooks" / "03b_kfold5_train_and_eval.ipynb"
    assert nb03b.exists()
    nb_data = json.loads(nb03b.read_text(encoding="utf-8"))
    assert len(nb_data["cells"]) == 2
    cell1 = "".join(nb_data["cells"][0]["source"])
    cell2 = "".join(nb_data["cells"][1]["source"])
    assert "configs/experiments_kfold5.yaml" in cell1
    assert "RUN_MODE" in cell1 and "FOLD_ALLOWLIST" in cell1 and "ABLATION_ALLOWLIST" in cell1
    assert "run_kfold_stage" in cell2 and "GITHUB_TOKEN" in cell2

    # Hard guardrail: 05_messidor2_final_once.ipynb must be untouched in git
    r = subprocess.run(
        ["git", "diff", "--exit-code", "notebooks/05_messidor2_final_once.ipynb"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0
