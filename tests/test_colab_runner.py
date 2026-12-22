import json
import time

import pandas as pd
import pytest

from graph_dr.ops.colab_runner import (
    JobLocked,
    acquire_lock,
    lock_state,
    release_lock,
    run_job_queue,
)
from graph_dr.ops.manifests import (
    QuarantineViolationError,
    build_joint_epoch_indices,
    load_manifest,
    save_manifest,
)


def test_lock_acquire_stale_recovery_and_queue(tmp_path):
    locks_dir = tmp_path / "locks"
    locks_dir.mkdir()

    # 1. Busy lock from another session (< 15 min old) raises JobLocked
    busy_lock = locks_dir / "job_busy.lock.json"
    busy_lock.write_text(
        json.dumps({"session": "other-session", "label": "acc2", "time": time.time() - 60}),
        encoding="utf-8",
    )
    state, _ = lock_state(busy_lock, stale_minutes=15)
    assert state == "busy"
    with pytest.raises(JobLocked):
        acquire_lock(busy_lock, stale_minutes=15, confirm_wait_s=0.0)

    # 2. Stale lock (>= 15 min old) is recovered automatically
    stale_lock = locks_dir / "job_stale.lock.json"
    stale_lock.write_text(
        json.dumps({"session": "dead-session", "label": "acc3", "time": time.time() - 20 * 60}),
        encoding="utf-8",
    )
    state_s, _ = lock_state(stale_lock, stale_minutes=15)
    assert state_s == "stale"
    acquire_lock(stale_lock, stale_minutes=15, confirm_wait_s=0.0)
    release_lock(stale_lock)
    assert not stale_lock.exists()

    # 3. continue_next skips busy job and runs free/stale jobs
    jobs = [{"id": "job_busy"}, {"id": "job_free"}]
    ran = []
    done = set()
    run_job_queue(
        jobs=jobs,
        locks_dir=locks_dir,
        run_action="continue_next",
        worker_fn=lambda j, hb: (hb(), ran.append(j["id"]), done.add(j["id"])),
        is_done_fn=lambda j: j["id"] in done,
        stale_minutes=15,
        confirm_wait_s=0.0,
    )
    assert ran == ["job_free"]


def test_messidor2_quarantine_and_joint_sampling(tmp_path):
    m_path = tmp_path / "master_manifest.parquet"
    df = pd.DataFrame({
        "image_id": ["a1", "a2", "e1", "e2", "e3", "e4", "m1"],
        "dataset": ["aptos2019", "aptos2019", "eyepacs", "eyepacs", "eyepacs", "eyepacs", "messidor2"],
        "split": ["train", "train", "train", "train", "train", "train", "quarantined_test"],
        "raw_path": ["/raw/a1.png"] * 7,
        "grade": [0, 2, 1, 0, 3, 2, 1],
        "quality_tier": ["Good"] * 7,
    })
    save_manifest(df, m_path)

    # Default load filters out messidor2; explicit request raises QuarantineViolationError
    df_train = load_manifest(m_path, caller_context="train")
    assert "messidor2" not in set(df_train["dataset"])

    with pytest.raises(QuarantineViolationError):
        load_manifest(m_path, datasets=["messidor2"], caller_context="train")

    with pytest.raises(QuarantineViolationError):
        load_manifest(m_path, datasets=["messidor2"], allow_quarantined=True, caller_context="calibrate")

    # Only messidor2_final_once can read it
    df_m2 = load_manifest(m_path, datasets=["messidor2"], allow_quarantined=True, caller_context="messidor2_final_once")
    assert len(df_m2) == 1

    # Joint 1:2 APTOS:EyePACS sampling
    idx = build_joint_epoch_indices(df_train, seed=42, epoch=0, ratio_aptos=1, ratio_eyepacs=2)
    sampled_ds = df_train.iloc[idx]["dataset"].value_counts().to_dict()
    assert sampled_ds["aptos2019"] == 2
    assert sampled_ds["eyepacs"] == 4
