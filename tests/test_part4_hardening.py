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
    load_configs,
    load_runtime_overrides,
    record_oom_override,
    update_pipeline_state,
    write_status_files,
)
from graph_dr.ops.manifests import (
    build_ddr_manifest_from_audit,
    build_eyepacs_manifest_from_shards,
)
from graph_dr.semantic_stream.retfound_peft import RETFoundLoRAEncoder


def test_sharded_eyepacs_and_ddr_audit_manifest(tmp_path):
    shards_dir = tmp_path / "eyepacs_shards"
    shards_dir.mkdir()
    index = {
        "shards": {
            "frames_train_000.npy": {
                "split": "train",
                "images": ["10_left.jpeg", "10_right.jpeg"],
                "grades": [0, 2],
            }
        }
    }
    (shards_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    labels_csv = tmp_path / "trainLabels.csv"
    labels_csv.write_text("image,level\n10_left,0\n10_right,2\n", encoding="utf-8")

    df_ep = build_eyepacs_manifest_from_shards(shards_dir, labels_csv)
    assert len(df_ep) == 2
    assert set(df_ep["image_id"]) == {"eyepacs_10_left", "eyepacs_10_right"}
    assert (df_ep["source_kind"] == "crop_npy_shard").all()
    assert df_ep["is_preprocessed"].all()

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
    assert len(list(local_cache.glob("*.npy"))) == 1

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
