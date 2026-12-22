"""Standalone frozen IQA caching pass (TensorFlow-only, never imported with PyTorch).

- EyePACS: joins official EyeQ CSV quality labels (`Good` / `Usable` / `Reject`) by `Path(x).stem`;
  any EyePACS rows without an EyeQ label are marked `pending_raw_iqa` (NEVER runs `best_model.keras`
  on Gamma+CLAHE `crop-frames-v1` `.npy` shards).
- APTOS, DDR (locally extracted `/content/ddr_raw/`), and IDRiD: runs `best_model.keras` on raw
  RGB images in a standalone TF pass with exponential backoff and incremental 500-image saves.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from graph_dr.frontend.preprocess import assert_raw_input_path, extract_ddr_tar, retry_io
from graph_dr.ops.manifests import save_manifest

QUALITY_CLASSES = ("Good", "Usable", "Reject")


def _decode_raw_rgb_tf(path_tensor, image_size=(224, 224)):
    import tensorflow as tf

    raw = tf.io.read_file(path_tensor)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, image_size)
    return tf.cast(img, tf.float32)  # [0, 255] float32 matching image_quality_dataset.py


def load_frozen_iqa_model(model_path: str | Path):
    """Load the frozen Keras IQA model. Imports TensorFlow lazily."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Frozen IQA model not found at {model_path}")
    import tensorflow as tf

    return tf.keras.models.load_model(str(model_path))


def load_eyeq_quality_labels(eyeq_root: str | Path) -> dict[str, str]:
    """Load official EyeQ quality labels (`0->Good, 1->Usable, 2->Reject`) keyed by `Path(x).stem`."""
    root = Path(eyeq_root)
    mapping: dict[str, str] = {}
    if not root.exists():
        return mapping

    candidates = [
        root / "raw" / "train" / "labels.csv",
        root / "raw" / "test" / "labels.csv",
        root / "official_repo" / "data" / "Label_EyeQ_train.csv",
        root / "official_repo" / "data" / "Label_EyeQ_test.csv",
    ]
    for csv_p in candidates:
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        if "image" not in df.columns or "quality" not in df.columns:
            continue
        for _, r in df.iterrows():
            stem = Path(str(r["image"]).strip()).stem
            q_idx = int(r["quality"])
            if 0 <= q_idx < len(QUALITY_CLASSES):
                mapping[stem] = QUALITY_CLASSES[q_idx]
    return mapping


def _resolve_ddr_local_path(raw_name: str, local_ddr_dir: Path) -> Path:
    p = local_ddr_dir / raw_name
    if p.exists():
        return p
    cand = local_ddr_dir / "DR_grading" / "test" / raw_name
    if cand.exists():
        return cand
    matches = list(local_ddr_dir.rglob(Path(raw_name).name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"DDR image {raw_name!r} not found under {local_ddr_dir}")


def cache_iqa_to_manifest(
    manifest_df: pd.DataFrame,
    manifest_path: str | Path,
    iqa_model_path: str | Path,
    eyeq_root: str | Path | None = None,
    local_ddr_dir: str | Path = "/content/ddr_raw",
    batch_size: int = 32,
    save_every: int = 500,
    image_size: tuple[int, int] = (224, 224),
) -> pd.DataFrame:
    """Populate `quality_tier` using EyeQ labels for EyePACS and standalone TF IQA for raw datasets."""
    df = manifest_df.copy()
    for col in ("quality_tier", "prob_good", "prob_usable", "prob_reject"):
        if col not in df.columns:
            df[col] = np.nan if col.startswith("prob_") else None

    # 1. EyePACS: join EyeQ labels by stem; never run best_model.keras on Gamma+CLAHE .npy shards
    ep_mask = (df["dataset"].str.lower() == "eyepacs") & df["quality_tier"].isna()
    if ep_mask.any():
        eyeq_map = load_eyeq_quality_labels(eyeq_root) if eyeq_root else {}
        for idx in df.index[ep_mask]:
            stem = str(df.at[idx, "image_id"]).replace("eyepacs_", "", 1)
            df.at[idx, "quality_tier"] = eyeq_map.get(stem, "pending_raw_iqa")
        save_manifest(df, manifest_path)

    # 2. Raw datasets (aptos2019, ddr, idrid): run standalone TF IQA
    raw_mask = (df["dataset"].str.lower() != "eyepacs") & df["quality_tier"].isna()
    if not raw_mask.any():
        print("[iqa_cache] All manifest rows already have quality_tier.")
        return df

    # Extract DDR tar locally once if DDR rows need IQA
    ddr_needed = raw_mask & (df["dataset"].str.lower() == "ddr") & (df["source_kind"] == "tar_member")
    ddr_root: Path | None = None
    if ddr_needed.any():
        tar_p = df.loc[ddr_needed, "shard_path"].iloc[0]
        ddr_root = extract_ddr_tar(tar_p, local_ddr_dir)

    import tensorflow as tf

    model = load_frozen_iqa_model(iqa_model_path)
    target_indices = df.index[raw_mask].tolist()

    for start in range(0, len(target_indices), save_every):
        chunk_idx = target_indices[start : start + save_every]
        chunk_paths: list[str] = []
        for idx in chunk_idx:
            ds_name = str(df.at[idx, "dataset"]).lower()
            if ds_name == "ddr" and df.at[idx, "source_kind"] == "tar_member":
                assert ddr_root is not None
                p = _resolve_ddr_local_path(str(df.at[idx, "raw_path"]), ddr_root)
            else:
                p = assert_raw_input_path(str(df.at[idx, "raw_path"]))
            chunk_paths.append(str(p))

        def _predict_chunk() -> np.ndarray:
            ds = (
                tf.data.Dataset.from_tensor_slices(chunk_paths)
                .map(lambda p: _decode_raw_rgb_tf(p, image_size), num_parallel_calls=tf.data.AUTOTUNE)
                .batch(batch_size)
                .prefetch(tf.data.AUTOTUNE)
            )
            return model.predict(ds, verbose=0)

        probs = retry_io(_predict_chunk)
        for idx, p in zip(chunk_idx, probs):
            cls_idx = int(np.argmax(p))
            df.at[idx, "quality_tier"] = QUALITY_CLASSES[cls_idx]
            df.at[idx, "prob_good"] = float(p[0])
            df.at[idx, "prob_usable"] = float(p[1])
            df.at[idx, "prob_reject"] = float(p[2])

        save_manifest(df, manifest_path)
        print(f"[iqa_cache] Saved IQA checkpoint ({min(start + save_every, len(target_indices))}/{len(target_indices)})")

    return df
