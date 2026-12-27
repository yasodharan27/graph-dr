import io
import json
import tarfile

import numpy as np
import pandas as pd
import pytest

from graph_dr.certification.mondrian import filter_allowed_quality_tiers
from graph_dr.eval.stats import paired_bootstrap_ci
from graph_dr.frontend.preprocess import (
    PreprocessingPathError,
    ShardFrameReader,
    extract_ddr_tar,
    preprocess_array,
    retry_io,
)
from graph_dr.ops.colab_runner import (
    classify_error,
    get_paths,
    load_configs,
    load_runtime_overrides,
    record_oom_override,
    run_stage_with_logging,
    update_pipeline_state,
    write_status_files,
)
from graph_dr.ops.manifests import (
    build_aptos_manifest_from_shards,
    build_ddr_manifest_from_audit,
    build_eyepacs_manifest_from_shards,
)
from graph_dr.semantic_stream.retfound_peft import RETFoundLoRAEncoder


def test_sharded_eyepacs_and_ddr_audit_manifest(tmp_path):
    shards_dir = tmp_path / "eyepacs_shards"
    shards_dir.mkdir()
    index = {
        "frames": {"train": 2, "val": 0},
        "shards": {
            "frames_train_000.npy": {
                "split": "train",
                "images": ["10_left.jpeg", "10_right.jpeg"],
            }
        },
    }
    (shards_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    labels_csv = tmp_path / "trainLabels.csv"
    labels_csv.write_text("image,level\n10_left,0\n10_right,2\n", encoding="utf-8")

    df_ep = build_eyepacs_manifest_from_shards(shards_dir, labels_csv)
    assert len(df_ep) == 2
    assert set(df_ep["image_id"]) == {"eyepacs_10_left", "eyepacs_10_right"}
    assert df_ep["grade"].tolist() == [0, 2]
    assert (df_ep["source_kind"] == "crop_npy_shard").all()
    assert df_ep["is_preprocessed"].all()

    # APTOS exact schema (bare stems in index.json + id_code,diagnosis in train.csv)
    ap_shards = tmp_path / "aptos_shards"
    ap_shards.mkdir()
    ap_raw = tmp_path / "aptos_raw"
    ap_raw.mkdir()
    (ap_shards / "index.json").write_text(
        json.dumps({"frames": {"train": 1}, "shards": {"frames_train_000.npy": {"split": "train", "images": ["000c1434d8d7"]}}}),
        encoding="utf-8",
    )
    (ap_raw / "train.csv").write_text("id_code,diagnosis\n000c1434d8d7,2\n", encoding="utf-8")
    df_ap = build_aptos_manifest_from_shards(ap_shards, ap_raw)
    assert len(df_ap) == 1
    assert df_ap["image_id"].iloc[0] == "aptos_000c1434d8d7"
    assert int(df_ap["grade"].iloc[0]) == 2

    # Missing index.json raises FileNotFoundError instead of silently returning empty
    with pytest.raises(FileNotFoundError):
        build_eyepacs_manifest_from_shards(tmp_path / "missing_dir", labels_csv)

    audit_dir = tmp_path / "ddr_audit"
    audit_dir.mkdir()
    (audit_dir / "ddr_grading_primary_v1.csv").write_text(
        "image,grade,sha256,bytes,family,lesion_subset\na.jpg,1,abc,10,topcon,0\n", encoding="utf-8"
    )
    (audit_dir / "ddr_grading_broader_v1.csv").write_text(
        "image,grade,sha256,bytes,family,lesion_subset\na.jpg,1,abc,10,topcon,0\nb.jpg,3,def,10,canon,0\n",
        encoding="utf-8",
    )
    df_ddr = build_ddr_manifest_from_audit(audit_dir, tmp_path / "ddr.tar")
    assert len(df_ddr) == 2
    assert int(df_ddr["ddr_is_primary"].sum()) == 1
    assert set(df_ddr["camera_family"]) == {"topcon", "canon"}


def test_shard_frame_reader_cleanup_and_no_double_preprocess(tmp_path):
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    f0 = np.full((2, 512, 512, 3), 0.5, dtype=np.float16)
    f1 = np.full((2, 512, 512, 3), 0.25, dtype=np.float16)
    p0, p1 = shards_dir / "frames_train_000.npy", shards_dir / "frames_train_001.npy"
    np.save(p0, f0)
    np.save(p1, f1)

    local_cache = tmp_path / "tmp_shards"
    reader = ShardFrameReader(local_cache, max_cached_shards=1)
    out0 = reader.read_frame_rgb01(p0, 0)
    assert out0.dtype == np.float32 and out0.shape == (512, 512, 3)
    assert len(list(local_cache.glob("*.npy"))) == 1

    out1 = reader.read_frame_rgb01(p1, 1)
    assert np.allclose(out1, 0.25, atol=1e-3)
    assert len(reader._cached) == 1
    reader.close()

    # Force disk eviction when free disk is below min_free_gb
    low_disk_cache = tmp_path / "tmp_shards_low"
    reader_evict = ShardFrameReader(low_disk_cache, max_cached_shards=1, min_free_gb=1e9)
    _ = reader_evict.read_frame_rgb01(p0, 0)
    _ = reader_evict.read_frame_rgb01(p1, 1)
    assert len(list(low_disk_cache.glob("*.npy"))) == 1
    reader_evict.close()

    with pytest.raises(PreprocessingPathError):
        preprocess_array(np.zeros((64, 64, 3), dtype=np.uint8), is_preprocessed=True)


def test_extract_ddr_tar(tmp_path):
    tar_path = tmp_path / "ddr_test.tar"
    with tarfile.open(tar_path, "w") as tf:
        data = b"dummy-image-bytes"
        info = tarfile.TarInfo(name="DR_grading/test/img1.jpg")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    dest = tmp_path / "ddr_raw"
    out = extract_ddr_tar(tar_path, dest)
    assert (out / "DR_grading" / "test" / "img1.jpg").exists()
    assert (out / ".EXTRACTED_OK").exists()


def test_retfound_buffers_and_conservative_phaseat():
    enc = RETFoundLoRAEncoder(use_stub=True)
    buf_names = {name for name, _ in enc.named_buffers()}
    assert "imagenet_mean" in buf_names and "imagenet_std" in buf_names

    cfg = load_configs()
    assert float(cfg["experiments"]["phase_at"]["epsilon"]) <= 0.10


def test_mondrian_tier_filtering_and_pair_bootstrap():
    tiers = np.array(["Good", "Usable", "Reject", "pending_raw_iqa"])
    keep, counts = filter_allowed_quality_tiers(tiers)
    assert keep.tolist() == [True, True, False, False]
    assert counts["Reject"] == 1 and counts["pending_raw_iqa"] == 1

    # Paired eyes sharing patient_id
    a = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    b = np.zeros_like(a)
    pids = np.array(["p1", "p1", "p2", "p2", "p3", "p3"])
    boot = paired_bootstrap_ci(a, b, groups=pids, n_boot=100, seed=42)
    assert boot["ci_low"] <= boot["diff"] <= boot["ci_high"]


def test_colab_runner_self_healing_and_status_files(tmp_path):
    assert classify_error(OSError("[Errno 5] Input/output error")) == "transient_io"
    assert classify_error(RuntimeError("CUDA out of memory")) == "cuda_oom"
    assert classify_error(ValueError("bad schema")) == "path_or_schema"

    calls = {"n": 0}
    def _flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise OSError("[Errno 5] Input/output error")
        return "ok"
    assert retry_io(_flaky, max_attempts=3, base_delay=0.0) == "ok"

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    record_oom_override(logs_dir, batch_size=8, grad_accum_steps=4)
    ov = load_runtime_overrides(logs_dir)
    assert ov["batch_size"] == 4 and ov["grad_accum_steps"] == 8

    state_p = logs_dir / "PIPELINE_STATE.json"
    st = update_pipeline_state(state_p, "00_iqa", "failed", error_summary="Errno 5")
    tb = "\n".join([f"line {i} x-access-token:secret123" for i in range(80)])
    write_status_files(logs_dir, "00_iqa", state_dict=st, error_tb=tb)

    status_lines = (logs_dir / "STATUS.md").read_text(encoding="utf-8").splitlines()
    err_lines = (logs_dir / "latest_error.log").read_text(encoding="utf-8").splitlines()
    assert len(status_lines) <= 25
    assert len(err_lines) <= 60
    assert "secret123" not in (logs_dir / "latest_error.log").read_text(encoding="utf-8")

    # run_stage_with_logging writes STATUS.md, PIPELINE_STATE.json, and latest_error.log on failure
    cfg = load_configs()
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    p = get_paths(cfg).ensure()

    def _boom():
        raise RuntimeError("boom_test_error")

    with pytest.raises(RuntimeError, match="boom_test_error"):
        run_stage_with_logging("00_iqa", _boom, p)

    assert (tmp_path / "GraphDR" / "logs" / "STATUS.md").exists()
    assert (tmp_path / "GraphDR" / "logs" / "PIPELINE_STATE.json").exists()
    assert "boom_test_error" in (tmp_path / "GraphDR" / "logs" / "latest_error.log").read_text(encoding="utf-8")


def test_shard_grouped_sampler_graph_norm_and_state_merge(tmp_path):
    import torch
    from graph_dr.graph_stream.gat_encoder import VascularGATEncoder
    from graph_dr.graph_stream.vessel_to_graph import make_graph_data
    from graph_dr.ops.colab_runner import _git_short_hash
    from graph_dr.ops.manifests import build_shard_grouped_epoch_indices
    from graph_dr.train import compute_train_graph_norm_stats, load_graph_lookup

    # 1. Shard-grouped 1:2 sampler keeps shards contiguous
    df = pd.DataFrame({
        "image_id": ["a1", "a2", "e1", "e2", "e3", "e4", "e5", "e6"],
        "dataset": ["aptos2019", "aptos2019", "eyepacs", "eyepacs", "eyepacs", "eyepacs", "eyepacs", "eyepacs"],
        "shard_path": ["ap0.npy", "ap0.npy", "ep0.npy", "ep0.npy", "ep1.npy", "ep1.npy", "ep2.npy", "ep2.npy"],
    })
    idx = build_shard_grouped_epoch_indices(df, seed=42, epoch=0, ratio_aptos=1, ratio_eyepacs=2)
    assert len(idx) == 6
    sampled_ds = df.iloc[idx]["dataset"].value_counts().to_dict()
    assert sampled_ds == {"aptos2019": 2, "eyepacs": 4}

    # 2. Train-only graph normalization + clipping
    g_tr = make_graph_data(
        x=torch.tensor([[0.1, 0.2, 3.0, 4.0, 0.8, 1.0], [0.5, 0.6, 1.0, 2.0, 0.9, 0.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[10.0, 500.0, 50.0, 3.0, 0.8], [10.0, 500.0, 50.0, 3.0, 0.8]]),
    )
    g_dir = tmp_path / "graphs"
    g_dir.mkdir()
    torch.save({"a1": g_tr}, g_dir / "graphs_chunk_0000.pt")
    lookup = load_graph_lookup(g_dir, local_graph_dir=tmp_path / "local_graphs")
    assert "a1" in lookup and (tmp_path / "local_graphs" / "graphs_chunk_0000.pt").exists()

    nm, ns, em, es = compute_train_graph_norm_stats(lookup, ["a1"])
    assert float(em[2]) <= 10.0  # tortuosity clipped at 10.0
    gat = VascularGATEncoder()
    gat.set_norm_stats(nm, ns, em, es)
    out, _ = gat(g_tr.x, g_tr.edge_index, g_tr.edge_attr)
    assert torch.isfinite(out).all()

    # 3. Git hash & PIPELINE_STATE.json merge
    assert _git_short_hash() != "unknown"
    st_p = tmp_path / "PIPELINE_STATE.json"
    st = update_pipeline_state(st_p, "03_train_A1_to_A4", "running")
    assert "00_iqa" in st["stages"] and st["stages"]["00_iqa"]["status"] == "passed"


def test_pinned_val_shards_and_a3_skips_images(tmp_path):
    import torch
    from graph_dr.train import train_one_run

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    p_val = shards_dir / "frames_val_000.npy"
    p_tr0 = shards_dir / "frames_train_000.npy"
    p_tr1 = shards_dir / "frames_train_001.npy"
    np.save(p_val, np.full((1, 512, 512, 3), 0.3, dtype=np.float16))
    np.save(p_tr0, np.full((1, 512, 512, 3), 0.4, dtype=np.float16))
    np.save(p_tr1, np.full((1, 512, 512, 3), 0.5, dtype=np.float16))

    reader = ShardFrameReader(tmp_path / "tmp_shards", max_cached_shards=1)
    reader.read_frame_rgb01(p_val, 0, pin=True)
    reader.read_frame_rgb01(p_tr0, 0, pin=False)
    reader.read_frame_rgb01(p_tr1, 0, pin=False)
    assert reader.copy_count == 3
    # Re-reading pinned val shard does NOT copy again
    reader.read_frame_rgb01(p_val, 0, pin=True)
    assert reader.copy_count == 3

    # A3_gat_only must not touch .npy shards even if shard_path points to a missing file
    cfg = load_configs()
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards2")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    paths = get_paths(cfg).ensure()

    train_df = pd.DataFrame({
        "image_id": ["a1", "e1"],
        "dataset": ["aptos2019", "eyepacs"],
        "split": ["train", "train"],
        "source_kind": ["crop_npy_shard", "crop_npy_shard"],
        "shard_path": ["/nonexistent/shard0.npy", "/nonexistent/shard1.npy"],
        "shard_index": [0, 0],
        "raw_path": [None, None],
        "grade": [0, 2],
    })
    val_df = pd.DataFrame({
        "image_id": ["v1"],
        "dataset": ["aptos2019"],
        "split": ["val"],
        "source_kind": ["crop_npy_shard"],
        "shard_path": ["/nonexistent/val0.npy"],
        "shard_index": [0],
        "raw_path": [None],
        "grade": [1],
    })
    res = train_one_run(cfg, paths, "A3_gat_only", seed=42, train_df=train_df, val_df=val_df, use_stub=True, max_epochs=1, max_steps_per_epoch=1)
    assert res["ablation"] == "A3_gat_only"
    m_csv = tmp_path / "GraphDR" / "logs" / "metrics_A3_gat_only_seed42.csv"
    assert m_csv.exists()
    header = m_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "data_wait_s" in header and "shard_copies" in header

    # Partial stage completion keeps status='running' instead of 'passed'
    st_res = run_stage_with_logging("03_train_A1_to_A4", lambda: {"_stage_status": "running", "done_count": 1, "total_jobs": 12}, paths)
    assert st_res["done_count"] == 1
    ps = json.loads((tmp_path / "GraphDR" / "logs" / "PIPELINE_STATE.json").read_text(encoding="utf-8"))
    assert ps["stages"]["03_train_A1_to_A4"]["status"] == "running"

    # Stale lock timeout == 15 min, on_copy_fn fires before/after copy, and train_one_run fires heartbeats
    assert int(cfg["paths"]["ops"]["stale_lock_minutes"]) == 15
    copy_hbs = {"n": 0}
    r_hb = ShardFrameReader(tmp_path / "tmp_hb", max_cached_shards=1, on_copy_fn=lambda: copy_hbs.__setitem__("n", copy_hbs["n"] + 1))
    r_hb.read_frame_rgb01(p_val, 0)
    assert copy_hbs["n"] == 2  # before + after shard copy

    train_hbs = {"n": 0}
    train_one_run(cfg, paths, "A3_gat_only", seed=123, train_df=train_df, val_df=val_df, heartbeat_fn=lambda: train_hbs.__setitem__("n", train_hbs["n"] + 1), use_stub=True, max_epochs=1, max_steps_per_epoch=1)
    assert train_hbs["n"] >= 4  # setup + before val + after val + end of epoch

    # Resume from last.pt even if rng_state['torch'] was saved with non-uint8/non-ByteTensor dtype
    last_pt = tmp_path / "GraphDR" / "checkpoints" / "A3_gat_only" / "seed_123" / "last.pt"
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    ckpt["rng_state"]["torch"] = ckpt["rng_state"]["torch"].to(torch.int64)
    torch.save(ckpt, last_pt)
    res_resumed = train_one_run(cfg, paths, "A3_gat_only", seed=123, train_df=train_df, val_df=val_df, use_stub=True, max_epochs=2, max_steps_per_epoch=1)
    assert res_resumed["ablation"] == "A3_gat_only"


def test_write_json_and_refresh_lock_fuse_resilience(tmp_path, monkeypatch):
    import os
    from graph_dr.ops import colab_runner

    target = tmp_path / "lock.json"
    real_replace = os.replace
    calls = {"n": 0}

    # 1. Transient FileNotFoundError twice -> succeeds on 3rd attempt
    def _flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2 and str(dst) == str(target):
            raise FileNotFoundError(2, "No such file or directory", src)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)
    colab_runner._write_json(target, {"ok": 1})
    assert json.loads(target.read_text(encoding="utf-8"))["ok"] == 1
    assert calls["n"] == 3

    # 2. Persistent FileNotFoundError across all 5 renames -> cleans tmp and falls back to direct write
    def _always_fail_replace(src, dst):
        if str(dst) == str(target):
            raise FileNotFoundError(2, "No such file or directory", src)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _always_fail_replace)
    colab_runner._write_json(target, {"ok": 2})
    assert json.loads(target.read_text(encoding="utf-8"))["ok"] == 2
    assert list(tmp_path.glob("lock.json.tmp.*")) == []

    # 3. refresh_lock treats OSError/FileNotFoundError as non-fatal
    monkeypatch.setattr(colab_runner, "_write_lock", lambda p: (_ for _ in ()).throw(FileNotFoundError("FUSE lag")))
    colab_runner.refresh_lock(target)  # must not raise


def test_shard_reuse_aptos_pin_fallback_and_legacy_stage_status(tmp_path, monkeypatch, capsys):
    import shutil
    from collections import namedtuple
    from graph_dr.ops.colab_runner import run_stage_with_logging
    from graph_dr.train import train_one_run

    # 1. ShardFrameReader reuses existing local file with matching byte size and logs diagnostics
    shards_dir = tmp_path / "shards_reuse"
    shards_dir.mkdir()
    p_ap = shards_dir / "frames_train_000.npy"
    np.save(p_ap, np.full((1, 512, 512, 3), 0.4, dtype=np.float16))

    cache_dir = tmp_path / "cache_reuse"
    reader = ShardFrameReader(cache_dir, max_cached_shards=1)
    reader.read_frame_rgb01(p_ap, 0, pin=True)
    out_log = capsys.readouterr().out
    assert "[shard] copy frames_train_000.npy" in out_log and "MB/s" in out_log and "free=" in out_log
    assert reader.copy_count == 1

    # New reader against same cache_dir reuses exact-size local file (0 copies)
    reader2 = ShardFrameReader(cache_dir, max_cached_shards=1)
    reader2.read_frame_rgb01(p_ap, 0, pin=True)
    assert reader2.copy_count == 0
    reader.close()
    reader2.close()

    # Corrupt byte size -> triggers re-copy
    local_copy = list(cache_dir.glob("*.npy"))[0]
    local_copy.write_bytes(b"short")
    reader3 = ShardFrameReader(cache_dir, max_cached_shards=1)
    reader3.read_frame_rgb01(p_ap, 0, pin=True)
    assert reader3.copy_count == 1
    reader3.close()

    # 2. Low free disk (< 15 GB) warns and falls back to rotating APTOS shards without crashing
    cfg = load_configs()
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_lowdisk")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    paths = get_paths(cfg).ensure()

    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _: Usage(100 * 1024**3, 95 * 1024**3, 5 * 1024**3))

    train_df = pd.DataFrame({
        "image_id": ["a1", "e1"],
        "dataset": ["aptos2019", "eyepacs"],
        "split": ["train", "train"],
        "source_kind": ["crop_npy_shard", "crop_npy_shard"],
        "shard_path": [str(p_ap), str(p_ap)],
        "shard_index": [0, 0],
        "raw_path": [None, None],
        "grade": [0, 2],
    })
    val_df = pd.DataFrame({
        "image_id": ["v1"],
        "dataset": ["aptos2019"],
        "split": ["val"],
        "source_kind": ["crop_npy_shard"],
        "shard_path": [str(p_ap)],
        "shard_index": [0],
        "raw_path": [None],
        "grade": [1],
    })
    train_one_run(cfg, paths, "A1_retfound_lora", seed=42, train_df=train_df, val_df=val_df, use_stub=True, max_epochs=1, max_steps_per_epoch=1)
    assert "rotating APTOS2019 train shards" in capsys.readouterr().out

    # 3. Even a legacy notebook caller returning {"runs": 9} keeps 03_train_A1_to_A4 as "running" until 12/12 DONE.json
    run_stage_with_logging("03_train_A1_to_A4", lambda: {"runs": 9}, paths)
    ps = json.loads((tmp_path / "GraphDR" / "logs" / "PIPELINE_STATE.json").read_text(encoding="utf-8"))
    assert ps["stages"]["03_train_A1_to_A4"]["status"] == "running"
    assert ps["stages"]["03_train_A1_to_A4"]["key_metrics"]["done_count"] == 1
    assert ps["stages"]["03_train_A1_to_A4"]["key_metrics"]["total_jobs"] == 12


def test_seed_major_queue_first_seed_gate_and_eval_graph_norm(tmp_path, capsys):
    from pathlib import Path
    import torch
    from graph_dr.eval_runner import infer_and_save_npz
    from graph_dr.graph_stream.vessel_to_graph import make_graph_data
    from graph_dr.ops.colab_runner import run_stage_with_logging
    from graph_dr.ops.manifests import save_manifest
    from graph_dr.train import build_ablation_jobs, build_model_from_config, run_ablation_stage

    cfg = load_configs()
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    paths = get_paths(cfg).ensure()

    # 1. Seed-major ordering: all 4 ablations for seed 42, then 123, then 2026
    jobs_all = build_ablation_jobs(cfg, seed_stage="all")
    assert [j["id"] for j in jobs_all[:5]] == [
        "train_A1_retfound_lora_s42",
        "train_A2_retfound_phaseat_s42",
        "train_A3_gat_only_s42",
        "train_A4_full_dual_stream_s42",
        "train_A1_retfound_lora_s123",
    ]
    assert len(jobs_all) == 12

    jobs_s42 = build_ablation_jobs(cfg, seed_stage="first_seed")
    assert [j["seed"] for j in jobs_s42] == [42, 42, 42, 42]

    # 2. first_seed gate keeps status="running" even when all 4 seed-42 DONE.json exist
    for ab in cfg["experiments"]["ablations"]:
        d = tmp_path / "GraphDR" / "checkpoints" / ab / "seed_42"
        d.mkdir(parents=True, exist_ok=True)
        (d / "DONE.json").write_text('{"done": true}', encoding="utf-8")

    run_stage_with_logging(
        "03_train_A1_to_A4",
        lambda: run_ablation_stage(cfg, paths, run_action="status", seed_stage="first_seed"),
        paths,
    )
    assert "Inspect seed-42 diagnostics before setting SEED_STAGE = 'all'" in capsys.readouterr().out
    ps = json.loads((tmp_path / "GraphDR" / "logs" / "PIPELINE_STATE.json").read_text(encoding="utf-8"))
    assert ps["stages"]["03_train_A1_to_A4"]["status"] == "running"
    assert ps["stages"]["03_train_A1_to_A4"]["key_metrics"]["done_count"] == 4

    # Only marks "passed" when all 12/12 DONE.json exist
    for ab in cfg["experiments"]["ablations"]:
        for s in (123, 2026):
            d = tmp_path / "GraphDR" / "checkpoints" / ab / f"seed_{s}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "DONE.json").write_text('{"done": true}', encoding="utf-8")
    run_stage_with_logging(
        "03_train_A1_to_A4",
        lambda: run_ablation_stage(cfg, paths, run_action="status", seed_stage="all"),
        paths,
    )
    ps2 = json.loads((tmp_path / "GraphDR" / "logs" / "PIPELINE_STATE.json").read_text(encoding="utf-8"))
    assert ps2["stages"]["03_train_A1_to_A4"]["status"] == "passed"

    # 3. eval_runner.infer_and_save_npz restores train-split graph_encoder norm stats
    m_df = pd.DataFrame({
        "image_id": ["tr_1", "va_1"],
        "dataset": ["aptos2019", "aptos2019"],
        "split": ["train", "val"],
        "source_kind": ["raw_file", "raw_file"],
        "raw_path": [None, None],
        "shard_path": [None, None],
        "shard_index": [-1, -1],
        "is_preprocessed": [False, False],
        "grade": [0, 2],
        "quality_tier": ["Good", "Good"],
    })
    save_manifest(m_df, paths.master_manifest_path)

    g_tr = make_graph_data(
        x=torch.tensor([[10.0, 20.0, 3.0, 4.0, 0.8, 1.0], [12.0, 22.0, 1.0, 2.0, 0.9, 0.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[5.0, 10.0, 2.0, 3.0, 0.8], [5.0, 10.0, 2.0, 3.0, 0.8]]),
    )
    torch.save({"tr_1": g_tr, "va_1": g_tr}, Path(paths.graph_cache) / "graphs_chunk_0000.pt")

    a3_model = build_model_from_config(cfg, "A3_gat_only", use_stub=True)
    ckpt_p = tmp_path / "GraphDR" / "checkpoints" / "A3_gat_only" / "seed_42" / "best.pt"
    torch.save({"epoch": 0, "model": a3_model.state_dict(), "best_qwk": 0.5}, ckpt_p)

    out_npz = infer_and_save_npz(cfg, paths, "A3_gat_only", 42, use_stub=True)
    assert out_npz.exists()


def test_v2_convnext_512_lazy_shard_retention_and_eval_summary(tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple
    import torch
    from graph_dr.certification.ltt_gate import ScoreScaler
    from graph_dr.eval_runner import run_certification_from_npz
    from graph_dr.fusion_head.corn_head import corn_loss, decode_corn_logits
    from graph_dr.models import ConvNeXtSemanticEncoder
    from graph_dr.train import build_model_from_config, train_one_run

    # 1. Config selection + C4_convnext_full @ 512x512 forward/backward + 256-d embedding for MedGate
    cfg_v2 = load_configs(experiments_config_path="configs/experiments_v2.yaml")
    assert cfg_v2["experiments"]["semantic_stream"]["arch"] == "convnext_tiny"
    assert cfg_v2["experiments"]["semantic_stream"]["img_size"] == 512
    assert "C1_convnext" in cfg_v2["experiments"]["ablations"]

    model = build_model_from_config(cfg_v2, "C4_convnext_full", use_stub=True)
    assert isinstance(model.semantic_encoder, ConvNeXtSemanticEncoder)
    imgs = torch.rand(2, 3, 512, 512)
    gx = torch.randn(4, 6)
    gei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    gea = torch.rand(4, 5)
    gb = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    out = model.forward_with_features(images=imgs, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
    assert out["logits"].shape == (2, 4)
    assert out["embedding"].shape == (2, 256)
    loss = corn_loss(out["logits"], torch.tensor([0, 3]), class_weights=cfg_v2["experiments"]["training"]["corn_class_weights"])
    loss.backward()
    assert torch.isfinite(loss)

    # MedGate / ScoreScaler compatibility on C4_convnext_full probabilities
    probs_c4, _ = decode_corn_logits(out["logits"])
    scaler = ScoreScaler(1.0 - probs_c4.max(axis=1))
    assert scaler(1.0 - probs_c4.max(axis=1)).shape == (2,)

    # 2. Lazy ShardFrameReader retention when free >= 15 GB, eviction only when free < 15 GB
    s_dir = tmp_path / "shards_lazy"
    s_dir.mkdir()
    p0, p1 = s_dir / "frames_train_000.npy", s_dir / "frames_train_001.npy"
    np.save(p0, np.full((1, 512, 512, 3), 0.2, dtype=np.float16))
    np.save(p1, np.full((1, 512, 512, 3), 0.3, dtype=np.float16))

    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _: Usage(100 * 1024**3, 50 * 1024**3, 50 * 1024**3))
    c_dir = tmp_path / "cache_lazy"
    r_lazy = ShardFrameReader(c_dir, max_cached_shards=1, min_free_gb=15.0)
    r_lazy.read_frame_rgb01(p0, 0)
    r_lazy.read_frame_rgb01(p1, 0)
    assert len(list(c_dir.glob("*.npy"))) == 2  # kept both while free >= 15 GB

    monkeypatch.setattr(shutil, "disk_usage", lambda _: Usage(100 * 1024**3, 95 * 1024**3, 5 * 1024**3))
    r_lazy._evict_disk_if_low()
    assert len(list(c_dir.glob("*.npy"))) <= 1  # evicted unpinned shard when free < 15 GB
    r_lazy.close()

    # 3. eval_runner auto-saves diagnostics MD+JSON and reports IDRiD n=100 primary vs n=103 all
    cfg_v2["calibration"]["ltt"]["n_resplits"] = 10
    cfg_v2["calibration"]["ordinal_cp"]["n_bootstrap"] = 50
    rng = np.random.default_rng(7)
    n_id = 103
    id_names = [f"idrid_IDRiD_{i:03d}" for i in range(1, n_id + 1)]
    npz_p = tmp_path / "C1_seed42_eval.npz"
    logits_np = rng.normal(0, 1.5, size=(n_id + 40, 4))
    probs_np, preds_np = decode_corn_logits(logits_np)
    grades_np = rng.integers(0, 5, size=n_id + 40)
    np.savez(
        npz_p,
        image_ids=np.array([f"ap_{i}" for i in range(40)] + id_names),
        logits=logits_np,
        probs=probs_np,
        preds=preds_np,
        grades=grades_np,
        quality_tiers=np.array(["Good"] * (n_id + 40)),
        datasets=np.array(["aptos2019"] * 40 + ["idrid"] * n_id),
        splits=np.array(["val"] * 40 + ["test"] * n_id),
    )
    out_files = run_certification_from_npz(npz_p, tmp_path / "results", cfg_v2)
    assert out_files["summary_md"].exists() and out_files["summary_json"].exists()
    summary = json.loads(out_files["summary_json"].read_text(encoding="utf-8"))
    assert summary["per_dataset"]["idrid_all_n103"]["n"] == 103
    assert summary["per_dataset"]["idrid_primary_n100"]["n"] == 100


def test_stage04_v2_seed42_only_ext_cache_and_certification(tmp_path):
    from pathlib import Path
    import cv2
    import torch
    from graph_dr.eval_runner import run_eval_stage
    from graph_dr.graph_stream.vessel_to_graph import make_graph_data
    from graph_dr.ops.colab_runner import run_stage_with_logging
    from graph_dr.ops.manifests import save_manifest
    from graph_dr.train import build_model_from_config

    cfg = load_configs(experiments_config_path="configs/experiments_v2.yaml")
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    cfg["calibration"]["ltt"]["n_resplits"] = 10
    cfg["calibration"]["ordinal_cp"]["n_bootstrap"] = 50
    cfg["experiments"]["training"]["batch_size"] = 8
    paths = get_paths(cfg).ensure()

    # Build tiny manifest with aptos val, eyepacs val, ddr (primary+broader), idrid (100+3), train rows (no messidor2)
    rows = []
    # Train rows for graph norm
    for i in range(4):
        rows.append({"image_id": f"tr_{i}", "dataset": "aptos2019", "split": "train", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good", "ddr_is_primary": True, "camera_family": "topcon"})
    # Val rows (disjoint dataset from DDR/IDRiD -> tests cross-domain Good/Usable Mondrian)
    for i in range(30):
        rows.append({"image_id": f"apv_{i}", "dataset": "aptos2019", "split": "val", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 2 == 0 else "Usable", "ddr_is_primary": True, "camera_family": "unknown"})
    for i in range(30):
        rows.append({"image_id": f"epv_{i}", "dataset": "eyepacs", "split": "val", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 2 == 0 else "Usable", "ddr_is_primary": True, "camera_family": "unknown"})
    # DDR primary + non-primary
    for i in range(25):
        iid = f"ddr_{i}"
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 120, dtype=np.uint8))
        rows.append({"image_id": iid, "dataset": "ddr", "split": "test", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 3 != 0 else "Usable", "ddr_is_primary": i < 20, "camera_family": "topcon" if i < 15 else "canon"})
    # IDRiD 6 images including IDRiD_088/089/091
    for iid in ["idrid_IDRiD_001", "idrid_IDRiD_002", "idrid_IDRiD_003", "idrid_IDRiD_088", "idrid_IDRiD_089", "idrid_IDRiD_091"]:
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 140, dtype=np.uint8))
        rows.append({"image_id": iid, "dataset": "idrid", "split": "test", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": 2, "quality_tier": "Good", "ddr_is_primary": True, "camera_family": "kowa"})

    df_m = pd.DataFrame(rows)
    save_manifest(df_m, paths.master_manifest_path)

    # Save graph chunk covering all image_ids with distinct train stats
    g_tr = make_graph_data(
        x=torch.tensor([[10.0, 20.0, 3.0, 4.0, 0.8, 1.0], [14.0, 24.0, 1.0, 2.0, 0.9, 0.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[5.0, 10.0, 2.0, 3.0, 0.8], [5.0, 10.0, 2.0, 3.0, 0.8]]),
    )
    torch.save({iid: g_tr for iid in df_m["image_id"]}, Path(paths.graph_cache) / "graphs_chunk_0000.pt")

    # Save seed-42 best.pt ONLY for C1..C4 (no seeds 123/2026)
    c14_abs = ["C1_convnext", "C2_convnext_phaseat", "C3_convnext_gat", "C4_convnext_full"]
    for ab in c14_abs:
        m = build_model_from_config(cfg, ab, use_stub=True)
        ckpt_p = Path(paths.checkpoints) / ab / "seed_42" / "best.pt"
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 0, "model": m.state_dict(), "best_qwk": 0.5}, ckpt_p)

    # Run Stage 04 for seed 42 ONLY across all C1..C4
    state = run_stage_with_logging(
        "04_certify_eval",
        lambda: run_eval_stage(cfg, paths, run_action="continue_run", target_ablation="all", target_seed=42, seed_stage="first_seed", ablation_allowlist=c14_abs, use_stub=True),
        paths,
    )
    assert state["done_count"] == 4 and state["total_jobs"] == 12
    assert state["_stage_status"] == "running"

    # External PNGs cached once in local_ext_images
    local_ext = Path(paths.local_root) / "local_ext_images"
    assert len(list(local_ext.glob("*.png"))) == 31  # 25 ddr + 6 idrid

    # Check diagnostics for C4_convnext_full include ddr_primary, ddr_broader, idrid_primary, MedGate/LTT/Mondrian/OCP, cuts, CM
    diag_files = sorted((Path(paths.results) / "diagnostics").glob("eval_summary_C4_convnext_full_seed42_eval_*.json"))
    assert len(diag_files) == 1
    payload = json.loads(diag_files[0].read_text(encoding="utf-8"))
    assert "ddr_primary" in payload["per_dataset"] and "ddr_broader" in payload["per_dataset"]
    assert payload["per_dataset"]["ddr_primary"]["n"] == 20 and payload["per_dataset"]["ddr_broader"]["n"] == 25
    assert payload["per_dataset"]["idrid_primary_n100"]["n"] == 3 and payload["per_dataset"]["idrid_all_n103"]["n"] == 6
    assert "cut_aurocs" in payload["per_dataset"]["ddr_primary"] and len(payload["per_dataset"]["ddr_primary"]["confusion_matrix"]) == 5
    assert "test_referable_err_auroc" in payload["medgate_score"]
    assert len(payload["ltt_alpha010_delta010"]) >= 1
    assert len(payload["mondrian_alpha010_delta010"]) >= 1
    assert len(payload["ocp_target090"]) >= 1
    df_mond = pd.read_csv(Path(paths.results) / "C4_convnext_full_seed42_eval_mondrian.csv")
    assert set(df_mond[df_mond["strata_mode"] == "quality_tier_transfer"]["subgroup"]) == {"Good", "Usable"}

    # Also confirm cross-domain quality_tier_transfer certifies non-zero answered cells on low-error predictions
    from graph_dr.eval_runner import run_certification_from_npz
    from graph_dr.fusion_head.corn_head import decode_corn_logits
    n_cal, n_ext = 80, 60
    lg_cal = np.tile(np.array([[3.0, 3.0, -3.0, -3.0]]), (n_cal + n_ext, 1))  # confident grade 2
    pr_cal, pd_cal = decode_corn_logits(lg_cal)
    gr_cal = np.full(n_cal + n_ext, 2, dtype=np.int64)
    cal_npz = tmp_path / "cal_transfer_ok.npz"
    np.savez(
        cal_npz,
        image_ids=np.array([f"v_{i}" for i in range(n_cal)] + [f"d_{i}" for i in range(n_ext)]),
        logits=lg_cal,
        probs=pr_cal,
        preds=pd_cal,
        grades=gr_cal,
        quality_tiers=np.where(np.arange(n_cal + n_ext) % 2 == 0, "Good", "Usable"),
        datasets=np.array(["aptos2019"] * n_cal + ["ddr"] * n_ext),
        splits=np.array(["val"] * n_cal + ["test"] * n_ext),
        ddr_is_primary=np.ones(n_cal + n_ext, dtype=bool),
        camera_family=np.array(["unknown"] * n_cal + ["topcon"] * n_ext),
    )
    run_certification_from_npz(cal_npz, tmp_path / "res_transfer", cfg)
    df_mond2 = pd.read_csv(tmp_path / "res_transfer" / "cal_transfer_ok_mondrian.csv")
    assert df_mond2[df_mond2["strata_mode"] == "quality_tier_transfer"]["n_answered"].sum() > 0

    # Combined comparison MD generated
    assert len(list((Path(paths.results) / "diagnostics").glob("eval_compare_seed42_*.md"))) == 1


def test_ablation_allowlist_and_diag_qwk_gap(tmp_path):
    import sys
    from pathlib import Path
    from graph_dr.fusion_head.corn_head import decode_corn_logits
    from graph_dr.train import build_ablation_jobs, run_ablation_queue, run_ablation_stage

    cfg = load_configs(experiments_config_path="configs/experiments_v2.yaml")
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    paths = get_paths(cfg).ensure()

    allow = ["C1_convnext", "C3_convnext_gat"]
    jobs = build_ablation_jobs(cfg, seed_stage="all", ablation_allowlist=allow)
    assert len(jobs) == 6
    assert [j["id"] for j in jobs] == [
        "train_C1_convnext_s42",
        "train_C3_convnext_gat_s42",
        "train_C1_convnext_s123",
        "train_C3_convnext_gat_s123",
        "train_C1_convnext_s2026",
        "train_C3_convnext_gat_s2026",
    ]

    with pytest.raises(ValueError):
        run_ablation_queue(cfg, paths, run_action="continue_run", target_ablation="C2_convnext_phaseat", target_seed=123, ablation_allowlist=allow)

    # Even if C2/C4 have seed-42 DONE.json on Drive, allowlist tracks 6/6 for C1+C3 only
    for ab in cfg["experiments"]["ablations"]:
        d42 = Path(paths.checkpoints) / ab / "seed_42"
        d42.mkdir(parents=True, exist_ok=True)
        (d42 / "DONE.json").write_text('{"done": true}', encoding="utf-8")

    st_partial = run_ablation_stage(cfg, paths, run_action="status", seed_stage="all", ablation_allowlist=allow)
    assert st_partial["done_count"] == 2 and st_partial["total_jobs"] == 6
    assert st_partial["_stage_status"] == "running"

    for ab in allow:
        for sd in (123, 2026):
            d = Path(paths.checkpoints) / ab / f"seed_{sd}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "DONE.json").write_text('{"done": true}', encoding="utf-8")

    st_done = run_ablation_stage(cfg, paths, run_action="status", seed_stage="all", ablation_allowlist=allow)
    assert st_done["done_count"] == 6 and st_done["total_jobs"] == 6
    assert st_done["_stage_status"] == "passed"

    # Verify scripts/diag_qwk_gap.py runs cleanly and saves MD + JSON
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from diag_qwk_gap import run_qwk_gap_diagnostic

    res_dir = tmp_path / "res_diag"
    res_dir.mkdir()
    rng = np.random.default_rng(42)
    ids = np.array(
        [f"ap_{i}" for i in range(40)]
        + [f"ep_{i}" for i in range(60)]
        + [f"ddr_{i}" for i in range(250)]
        + [f"idrid_IDRiD_{i:03d}" for i in range(1, 21)]
    )
    ds_arr = np.array(["aptos2019"] * 40 + ["eyepacs"] * 60 + ["ddr"] * 250 + ["idrid"] * 20)
    sp_arr = np.array(["val"] * 100 + ["test"] * 270)
    grades = np.tile(np.arange(5), len(ids) // 5 + 1)[: len(ids)]
    for ab in allow:
        lg = rng.normal(0, 1.0, size=(len(ids), 4))
        pr, pd_g = decode_corn_logits(lg)
        np.savez(
            res_dir / f"{ab}_seed42_eval.npz",
            image_ids=ids,
            logits=lg,
            probs=pr,
            preds=pd_g,
            grades=grades,
            datasets=ds_arr,
            splits=sp_arr,
            ddr_is_primary=np.ones(len(ids), dtype=bool),
        )
    md_p, json_p, out_dict = run_qwk_gap_diagnostic(res_dir, seed=42, suffix="eval", run_tta=False)
    assert md_p.exists() and json_p.exists()
    assert "Blend_C1_C3_50_50" in out_dict["models"]


def test_stage04_ensemble_tta_and_three_regime_certification(tmp_path):
    from pathlib import Path
    import cv2
    import torch
    from graph_dr.eval_runner import run_eval_stage
    from graph_dr.graph_stream.vessel_to_graph import make_graph_data
    from graph_dr.ops.colab_runner import run_stage_with_logging
    from graph_dr.ops.manifests import save_manifest
    from graph_dr.train import build_model_from_config

    cfg = load_configs(experiments_config_path="configs/experiments_v2.yaml")
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    cfg["calibration"]["ltt"]["n_resplits"] = 10
    cfg["calibration"]["ordinal_cp"]["n_bootstrap"] = 50
    cfg["experiments"]["training"]["batch_size"] = 8
    paths = get_paths(cfg).ensure()

    rows = []
    for i in range(4):
        rows.append({"image_id": f"tr_{i}", "dataset": "aptos2019", "split": "train", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good", "ddr_is_primary": True, "camera_family": "topcon"})
    for i in range(25):
        rows.append({"image_id": f"apv_{i}", "dataset": "aptos2019", "split": "val", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 2 == 0 else "Usable", "ddr_is_primary": True, "camera_family": "unknown"})
    for i in range(25):
        rows.append({"image_id": f"epv_{i}", "dataset": "eyepacs", "split": "val", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 2 == 0 else "Usable", "ddr_is_primary": True, "camera_family": "unknown"})
    for i in range(70):
        iid = f"ddr_{i}"
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 120, dtype=np.uint8))
        rows.append({"image_id": iid, "dataset": "ddr", "split": "test", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": i % 5, "quality_tier": "Good" if i % 3 != 0 else "Usable", "ddr_is_primary": i < 60, "camera_family": "topcon" if i < 35 else "canon"})
    for iid in ["idrid_IDRiD_001", "idrid_IDRiD_002", "idrid_IDRiD_088", "idrid_IDRiD_089", "idrid_IDRiD_091"]:
        cv2.imwrite(str(Path(paths.preprocessed_cache) / f"{iid}.png"), np.full((64, 64, 3), 140, dtype=np.uint8))
        rows.append({"image_id": iid, "dataset": "idrid", "split": "test", "source_kind": "raw_file", "raw_path": None, "shard_path": None, "shard_index": -1, "is_preprocessed": False, "grade": 2, "quality_tier": "Good", "ddr_is_primary": True, "camera_family": "kowa"})

    df_m = pd.DataFrame(rows)
    save_manifest(df_m, paths.master_manifest_path)

    g_tr = make_graph_data(
        x=torch.tensor([[10.0, 20.0, 3.0, 4.0, 0.8, 1.0], [14.0, 24.0, 1.0, 2.0, 0.9, 0.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[5.0, 10.0, 2.0, 3.0, 0.8], [5.0, 10.0, 2.0, 3.0, 0.8]]),
    )
    torch.save({iid: g_tr for iid in df_m["image_id"]}, Path(paths.graph_cache) / "graphs_chunk_0000.pt")

    allow = ["C1_convnext", "C3_convnext_gat"]
    for ab in allow:
        for sd in (42, 123, 2026):
            m = build_model_from_config(cfg, ab, use_stub=True)
            ckpt_p = Path(paths.checkpoints) / ab / f"seed_{sd}" / "best.pt"
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"epoch": 0, "model": m.state_dict(), "best_qwk": 0.5}, ckpt_p)

    state = run_stage_with_logging(
        "04_certify_eval",
        lambda: run_eval_stage(
            cfg,
            paths,
            run_action="continue_run",
            target_ablation="all",
            seed_stage="all",
            allow_messidor2_final_once=False,
            use_stub=True,
            ablation_allowlist=allow,
            run_tta=True,
            run_ensemble=True,
        ),
        paths,
    )
    assert state["done_count"] == 6 and state["total_jobs"] == 6
    assert state["_stage_status"] == "passed"

    res_dir = Path(paths.results)
    for ens_name in ("C1_ens3", "C3_ens3", "C1_C3_ens6_50_50"):
        assert (res_dir / f"{ens_name}_eval.npz").exists()
        assert (res_dir / f"{ens_name}_tta4.npz").exists()

    ens_jsons = sorted((res_dir / "diagnostics").glob("ensemble_report_*.json"))
    assert len(ens_jsons) == 1
    rep = json.loads(ens_jsons[0].read_text(encoding="utf-8"))
    assert "eval" in rep["views"] and "tta4" in rep["views"]
    c13_eval = rep["views"]["eval"]["models"]["C1_C3_ens6_50_50"]
    assert "ddr_primary" in c13_eval["datasets"] and "idrid_primary_n100" in c13_eval["datasets"]
    assert "delta_qwk_val_ey_vs_jcrop" in c13_eval["datasets"]["ddr_primary"]
    cert = c13_eval["certification"]
    assert "u_mi" in cert["medgate_detection_auroc"]["referable_error"]
    assert "medgate_probe" in cert["medgate_detection_auroc"]["referable_error"]
    assert "u_emb_var" in cert["medgate_detection_auroc"]["referable_error"]
    assert "regime_a_zeroshot_val_to_external" in cert
    assert "regime_b_pooled_iid_validity" in cert
    assert "ddr_split_50_50" in cert["regime_c_local_ddr_recalibration"]
    assert "temp_scaled_ocp" in cert["regime_a_zeroshot_val_to_external"]["ocp_audit_090"]
