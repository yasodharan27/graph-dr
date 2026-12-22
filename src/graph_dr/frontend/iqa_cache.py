"""Standalone frozen IQA caching pass (TensorFlow-only, never imported with PyTorch).

Loads `/content/drive/MyDrive/DiabeticRetinopathy/exported_models/IQA/best_model.keras`
on raw RGB images (224x224) and writes `quality_tier` (`Good`, `Usable`, `Reject`) and
softmax probabilities into `GraphDR/manifests/master_manifest.parquet`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from graph_dr.frontend.preprocess import assert_raw_input_path
from graph_dr.ops.manifests import save_manifest

QUALITY_CLASSES = ("Good", "Usable", "Reject")


def _decode_raw_rgb_tf(path_tensor, image_size=(224, 224)):
    import tensorflow as tf

    raw = tf.io.read_file(path_tensor)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, image_size)
    img = tf.cast(img, tf.float32) / 255.0
    return img


def load_frozen_iqa_model(model_path: str | Path):
    """Load the frozen Keras IQA model. Imports TensorFlow lazily."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Frozen IQA model not found at {model_path}")
    import tensorflow as tf

    return tf.keras.models.load_model(str(model_path))


def cache_iqa_to_manifest(
    manifest_df: pd.DataFrame,
    manifest_path: str | Path,
    iqa_model_path: str | Path,
    batch_size: int = 32,
    image_size: tuple[int, int] = (224, 224),
) -> pd.DataFrame:
    """Run standalone TF IQA inference over uncached rows and update `master_manifest.parquet`."""
    import tensorflow as tf

    df = manifest_df.copy()
    for col in ("quality_tier", "prob_good", "prob_usable", "prob_reject"):
        if col not in df.columns:
            df[col] = np.nan if col.startswith("prob_") else None

    needs_iqa = df["quality_tier"].isna()
    if not needs_iqa.any():
        print("[iqa_cache] All manifest rows already have cached IQA tiers.")
        return df

    target_idx = df.index[needs_iqa].tolist()
    raw_paths: Sequence[str] = [str(assert_raw_input_path(p)) for p in df.loc[target_idx, "raw_path"]]

    model = load_frozen_iqa_model(iqa_model_path)
    ds = (
        tf.data.Dataset.from_tensor_slices(list(raw_paths))
        .map(lambda p: _decode_raw_rgb_tf(p, image_size), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    probs = model.predict(ds, verbose=1)

    for row_idx, p in zip(target_idx, probs):
        cls_idx = int(np.argmax(p))
        df.at[row_idx, "quality_tier"] = QUALITY_CLASSES[cls_idx]
        df.at[row_idx, "prob_good"] = float(p[0])
        df.at[row_idx, "prob_usable"] = float(p[1])
        df.at[row_idx, "prob_reject"] = float(p[2])

    save_manifest(df, manifest_path)
    print(f"[iqa_cache] Cached IQA for {len(target_idx)} images -> {manifest_path}")
    return df
