"""Master manifest management, Messidor-2 quarantine, and joint APTOS:EyePACS sampling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

QUARANTINED_DATASETS = frozenset({"messidor2", "messidor-2", "messidor_2"})

MANIFEST_COLUMNS = [
    "image_id",
    "dataset",
    "split",          # "train" | "val" | "cal" | "test" | "quarantined_test"
    "raw_path",
    "grade",          # int 0..4
    "patient_id",
    "camera_family",
    "quality_tier",   # "Good" | "Usable" | "Reject"
    "prob_good",
    "prob_usable",
    "prob_reject",
]


class QuarantineViolationError(RuntimeError):
    """Raised whenever Messidor-2 is accessed outside `05_messidor2_final_once.ipynb`."""


def _is_quarantined_name(name: str) -> bool:
    return str(name).strip().lower() in QUARANTINED_DATASETS


def assert_no_quarantined(df: pd.DataFrame, context: str = "train") -> None:
    """Assert that no quarantined dataset (Messidor-2) appears in `df`."""
    if df.empty or "dataset" not in df.columns:
        return
    bad_mask = df["dataset"].astype(str).str.strip().str.lower().isin(QUARANTINED_DATASETS)
    if bad_mask.any():
        n_bad = int(bad_mask.sum())
        raise QuarantineViolationError(
            f"Messidor-2 quarantine violation in context={context!r}: found {n_bad} "
            "Messidor-2 rows. Messidor-2 is strictly quarantined and may ONLY be accessed "
            "in read-only inference mode by `05_messidor2_final_once.ipynb`."
        )


def save_manifest(df: pd.DataFrame, path: str | Path) -> Path:
    """Atomically write the master manifest parquet file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load_manifest(
    path: str | Path,
    datasets: Iterable[str] | None = None,
    splits: Iterable[str] | None = None,
    exclude_reject_iqa: bool = True,
    allow_quarantined: bool = False,
    caller_context: str = "train",
) -> pd.DataFrame:
    """Load the master manifest with strict Messidor-2 quarantine enforcement."""
    if allow_quarantined and caller_context != "messidor2_final_once":
        raise QuarantineViolationError(
            f"Quarantined dataset access denied for caller_context={caller_context!r}. "
            "Only 'messidor2_final_once' may read Messidor-2."
        )

    df = pd.read_parquet(path)

    if not allow_quarantined:
        # Filter out quarantined rows first if caller didn't explicitly ask for them,
        # OR raise if caller explicitly requested a quarantined dataset.
        if datasets is not None:
            for d in datasets:
                if _is_quarantined_name(d):
                    raise QuarantineViolationError(
                        f"Dataset {d!r} is quarantined and cannot be loaded in {caller_context!r}."
                    )
        df = df[~df["dataset"].astype(str).str.strip().str.lower().isin(QUARANTINED_DATASETS)].copy()
        assert_no_quarantined(df, context=caller_context)

    if datasets is not None:
        allowed = {str(d).strip().lower() for d in datasets}
        df = df[df["dataset"].astype(str).str.strip().str.lower().isin(allowed)].copy()

    if splits is not None:
        allowed_splits = {str(s).strip().lower() for s in splits}
        df = df[df["split"].astype(str).str.strip().str.lower().isin(allowed_splits)].copy()

    if exclude_reject_iqa and "quality_tier" in df.columns:
        df = df[df["quality_tier"] != "Reject"].copy()

    return df.reset_index(drop=True)


def build_joint_epoch_indices(
    df: pd.DataFrame,
    seed: int,
    epoch: int,
    ratio_aptos: int = 1,
    ratio_eyepacs: int = 2,
) -> np.ndarray:
    """Build deterministic joint APTOS:EyePACS (1:2 per epoch) training indices.

    Takes all APTOS2019 training rows (times `ratio_aptos`) and samples
    `ratio_eyepacs / ratio_aptos` times as many EyePACS training rows per epoch,
    then shuffles deterministically using `(seed, epoch)`.
    """
    assert_no_quarantined(df, context="joint_epoch_sampling")
    ds_lower = df["dataset"].astype(str).str.strip().str.lower()
    aptos_idx = np.flatnonzero(ds_lower == "aptos2019")
    eyepacs_idx = np.flatnonzero(ds_lower == "eyepacs")

    if len(aptos_idx) == 0:
        raise ValueError("No aptos2019 rows found in training manifest.")
    if len(eyepacs_idx) == 0:
        raise ValueError("No eyepacs rows found in training manifest.")

    rng = np.random.default_rng(seed * 10000 + epoch)
    n_aptos = len(aptos_idx) * ratio_aptos
    n_eyepacs = int(round(len(aptos_idx) * (ratio_eyepacs / max(1, ratio_aptos))))

    sampled_aptos = np.tile(aptos_idx, ratio_aptos)
    replace_ep = n_eyepacs > len(eyepacs_idx)
    sampled_eyepacs = rng.choice(eyepacs_idx, size=n_eyepacs, replace=replace_ep)

    combined = np.concatenate([sampled_aptos, sampled_eyepacs])
    rng.shuffle(combined)
    return combined
