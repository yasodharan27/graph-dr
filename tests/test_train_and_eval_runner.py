import numpy as np
import pandas as pd
import pytest
import torch

from graph_dr.eval_runner import run_certification_from_npz
from graph_dr.fusion_head.corn_head import decode_corn_logits
from graph_dr.ops.colab_runner import GraphDRPaths, get_paths, load_configs
from graph_dr.ops.manifests import QuarantineViolationError
from graph_dr.semantic_stream.retfound_peft import (
    RETFOUND_HF_REPO,
    RETFOUND_WEIGHTS_FILENAME,
    RETFoundLoRAEncoder,
    TinyStubViT,
    interpolate_pos_embed,
)
from graph_dr.smoke_test import run_smoke_test
from graph_dr.train import train_one_run


def _tmp_paths(tmp_path) -> GraphDRPaths:
    cfg = load_configs()
    cfg["paths"]["paths"]["drive_root"] = str(tmp_path / "GraphDR")
    cfg["paths"]["paths"]["local_root"] = str(tmp_path / "work")
    cfg["paths"]["paths"]["local_tmp_shards"] = str(tmp_path / "tmp_shards")
    cfg["paths"]["paths"]["local_ddr_raw"] = str(tmp_path / "ddr_raw")
    return get_paths(cfg).ensure()


def test_train_one_run_and_checkpoint_resume(tmp_path):
    cfg = load_configs()
    paths = _tmp_paths(tmp_path)

    train_df = pd.DataFrame({
        "image_id": ["a1", "a2", "e1", "e2", "e3", "e4"],
        "dataset": ["aptos2019", "aptos2019", "eyepacs", "eyepacs", "eyepacs", "eyepacs"],
        "split": ["train"] * 6,
        "raw_path": [None] * 6,
        "grade": [0, 2, 1, 0, 3, 4],
    })
    val_df = pd.DataFrame({
        "image_id": ["v1", "v2"],
        "dataset": ["aptos2019", "eyepacs"],
        "split": ["val", "val"],
        "raw_path": [None, None],
        "grade": [1, 2],
    })

    # Epoch 0
    res1 = train_one_run(
        cfg, paths, "A4_full_dual_stream", seed=42,
        train_df=train_df, val_df=val_df, use_stub=True,
        max_epochs=1, max_steps_per_epoch=1,
    )
    assert res1["ablation"] == "A4_full_dual_stream"
    ckpt_dir = tmp_path / "GraphDR" / "checkpoints" / "A4_full_dual_stream" / "seed_42"
    assert (ckpt_dir / "last.pt").exists()
    assert (ckpt_dir / "best.pt").exists()

    # Resume to Epoch 1
    res2 = train_one_run(
        cfg, paths, "A4_full_dual_stream", seed=42,
        train_df=train_df, val_df=val_df, use_stub=True,
        max_epochs=2, max_steps_per_epoch=1,
    )
    assert (ckpt_dir / "DONE.json").exists()
    assert "best_qwk" in res2


def test_eval_runner_certification_and_quarantine(tmp_path):
    cfg = load_configs()
    cfg["calibration"]["ltt"]["n_resplits"] = 20
    cfg["calibration"]["ordinal_cp"]["n_bootstrap"] = 100

    rng = np.random.default_rng(123)
    n = 160
    logits = rng.normal(0, 1.5, size=(n, 4))
    probs, preds = decode_corn_logits(logits)
    grades = np.array([rng.choice(5, p=p) for p in probs])

    npz_path = tmp_path / "A4_seed42_eval.npz"
    np.savez(
        npz_path,
        image_ids=np.array([f"img_{i}" for i in range(n)]),
        logits=logits,
        probs=probs,
        preds=preds,
        grades=grades,
        quality_tiers=np.where(np.arange(n) % 2 == 0, "Good", "Usable"),
        datasets=np.where(np.arange(n) % 4 < 2, "aptos2019", "eyepacs"),
        splits=np.where(np.arange(n) < 80, "val", "test"),
    )

    out_files = run_certification_from_npz(npz_path, tmp_path / "results", cfg)
    assert all(p.exists() for p in out_files.values())

    # Messidor-2 quarantine check in certification
    m2_npz = tmp_path / "A4_seed42_m2.npz"
    np.savez(
        m2_npz,
        image_ids=np.array([f"m2_{i}" for i in range(20)]),
        logits=logits[:20],
        probs=probs[:20],
        preds=preds[:20],
        grades=grades[:20],
        quality_tiers=np.array(["Good"] * 20),
        datasets=np.array(["messidor2"] * 20),
        splits=np.array(["quarantined_test"] * 20),
    )
    with pytest.raises(QuarantineViolationError):
        run_certification_from_npz(m2_npz, tmp_path / "results", cfg, allow_messidor2_final_once=False)


def test_smoke_test_cpu_stub_and_retfound_resize():
    res = run_smoke_test(n_images=2, batch_size=2, use_stub=True)
    assert res["n_images"] == 2

    # 512x512 input auto-resized to 224x224 inside RETFoundLoRAEncoder
    enc = RETFoundLoRAEncoder(img_size=224, out_dim=256, use_stub=True)
    cls_e, tok_e = enc(torch.rand(1, 3, 512, 512))
    assert cls_e.shape == (1, 256)
    assert tok_e.shape == (1, 196, 256)

    # Bicubic pos_embed interpolation 224 -> 384 (196 -> 576 patches)
    pos_224 = torch.zeros(1, 197, 1024)
    pos_384 = interpolate_pos_embed(pos_224, target_num_patches=576)
    assert pos_384.shape == (1, 577, 1024)


def test_retfound_filename_and_weights_only_false_loader(tmp_path):
    assert RETFOUND_HF_REPO == "YukunZhou/RETFound_mae_natureCFP"
    assert RETFOUND_WEIGHTS_FILENAME == "RETFound_mae_natureCFP.pth"

    stub = TinyStubViT(img_size=224, embed_dim=64)
    # Include a non-tensor metadata entry to verify weights_only=False handles MAE checkpoints
    ckpt_path = tmp_path / RETFOUND_WEIGHTS_FILENAME
    torch.save({"model": stub.state_dict(), "args": {"epochs": 800}}, ckpt_path)

    stub_target = TinyStubViT(img_size=224, embed_dim=64)
    n_missing, n_unexpected = RETFoundLoRAEncoder._load_retfound_weights(
        stub_target, repo_id=RETFOUND_HF_REPO, ckpt_path_override=str(ckpt_path)
    )
    assert n_missing == 0
    assert n_unexpected == 0
