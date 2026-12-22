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


def _find_image_file(root: Path, stem_or_name: str) -> Path | None:
    p = root / stem_or_name
    if p.is_file():
        return p
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        cand = root / f"{stem_or_name}{ext}"
        if cand.is_file():
            return cand
    return None


def discover_raw_dataset_rows(dataset_name: str, raw_dir: str | Path) -> pd.DataFrame:
    """Discover raw images and labels from Drive `raw/` directories without touching `processed/`."""
    raw_path = Path(raw_dir)
    parts_lower = [part.lower() for part in raw_path.parts]
    if "processed" in parts_lower or "raw" not in parts_lower:
        raise ValueError(f"Dataset path {raw_dir!r} must point to a `raw/` directory, never `processed/`.")

    ds = dataset_name.strip().lower()
    rows: list[dict] = []
    if not raw_path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    if ds == "ddr":
        label_file = raw_path / "DR_grading" / "test.txt"
        img_dir = raw_path / "DR_grading" / "test"
        if label_file.exists() and img_dir.exists():
            with open(label_file, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    name, lbl_str = line.split()
                    lbl = int(lbl_str)
                    if lbl == 5:  # DDR ungradable
                        continue
                    img_p = _find_image_file(img_dir, name)
                    if img_p is not None:
                        rows.append({
                            "image_id": f"ddr_{Path(name).stem}",
                            "dataset": "ddr",
                            "split": "test",
                            "raw_path": str(img_p),
                            "grade": lbl,
                            "patient_id": f"ddr_{Path(name).stem}",
                            "camera_family": "ddr",
                        })
    elif ds == "aptos2019":
        csv_p = raw_path / "train.csv"
        img_dir = raw_path / "train_images" if (raw_path / "train_images").is_dir() else raw_path
        if csv_p.exists():
            df_csv = pd.read_csv(csv_p)
            for _, r in df_csv.iterrows():
                img_id = str(r["id_code"]).strip()
                img_p = _find_image_file(img_dir, img_id)
                if img_p is not None:
                    rows.append({
                        "image_id": f"aptos_{img_id}",
                        "dataset": "aptos2019",
                        "split": "train",
                        "raw_path": str(img_p),
                        "grade": int(r["diagnosis"]),
                        "patient_id": f"aptos_{img_id}",
                        "camera_family": "aptos2019",
                    })
    elif ds == "eyepacs":
        csv_p = raw_path / "trainLabels.csv"
        if not csv_p.exists():
            csv_p = raw_path / "labels.csv"
        img_dir = raw_path / "train" if (raw_path / "train").is_dir() else raw_path
        if csv_p.exists():
            df_csv = pd.read_csv(csv_p)
            for _, r in df_csv.iterrows():
                img_id = str(r["image"]).strip()
                img_p = _find_image_file(img_dir, img_id)
                if img_p is not None:
                    pid = img_id.split("_")[0]
                    rows.append({
                        "image_id": f"eyepacs_{img_id}",
                        "dataset": "eyepacs",
                        "split": "train",
                        "raw_path": str(img_p),
                        "grade": int(r["level"]),
                        "patient_id": f"eyepacs_{pid}",
                        "camera_family": "eyepacs",
                    })
    elif ds == "idrid":
        for sub_csv, sub_img in (
            ("2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv", "1. Original Images/b. Testing Set"),
            ("labels.csv", ""),
        ):
            csv_p = raw_path / sub_csv
            img_dir = raw_path / sub_img if sub_img else raw_path
            if csv_p.exists():
                df_csv = pd.read_csv(csv_p)
                for _, r in df_csv.iterrows():
                    img_id = str(r["Image name"]).strip()
                    img_p = _find_image_file(img_dir, img_id)
                    if img_p is not None:
                        rows.append({
                            "image_id": f"idrid_{img_id}",
                            "dataset": "idrid",
                            "split": "test",
                            "raw_path": str(img_p),
                            "grade": int(r["Retinopathy grade"]),
                            "patient_id": f"idrid_{img_id}",
                            "camera_family": "idrid_kovacs",
                        })
                break
    elif ds == "messidor2":
        csv_p = raw_path / "messidor_data.csv"
        if not csv_p.exists():
            csv_p = raw_path / "labels.csv"
        img_dir = raw_path / "IMAGES" if (raw_path / "IMAGES").is_dir() else raw_path
        if csv_p.exists():
            df_csv = pd.read_csv(csv_p)
            id_col = "image_id" if "image_id" in df_csv.columns else df_csv.columns[0]
            g_col = "adjudicated_dr_grade" if "adjudicated_dr_grade" in df_csv.columns else df_csv.columns[1]
            for _, r in df_csv.iterrows():
                img_id = str(r[id_col]).strip()
                img_p = _find_image_file(img_dir, img_id)
                if img_p is not None:
                    rows.append({
                        "image_id": f"messidor2_{Path(img_id).stem}",
                        "dataset": "messidor2",
                        "split": "quarantined_test",
                        "raw_path": str(img_p),
                        "grade": int(r[g_col]),
                        "patient_id": f"messidor2_{Path(img_id).stem}",
                        "camera_family": "messidor2",
                    })

    if not rows:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df_out = pd.DataFrame(rows)
    for col in MANIFEST_COLUMNS:
        if col not in df_out.columns:
            df_out[col] = np.nan if col.startswith("prob_") else None
    return df_out[MANIFEST_COLUMNS]


def build_master_manifest(paths_obj, seed: int = 42, val_frac: float = 0.2) -> pd.DataFrame:
    """Build and save `master_manifest.parquet` from configured `raw_datasets`."""
    dfs = []
    for ds_name, raw_dir in paths_obj.raw_datasets.items():
        df_ds = discover_raw_dataset_rows(ds_name, raw_dir)
        if df_ds.empty:
            continue
        if ds_name in ("aptos2019", "eyepacs"):
            rng = np.random.default_rng(seed)
            uniq_p = df_ds["patient_id"].unique()
            val_p = set(rng.choice(uniq_p, size=max(1, int(len(uniq_p) * val_frac)), replace=False))
            df_ds["split"] = np.where(df_ds["patient_id"].isin(val_p), "val", "train")
        dfs.append(df_ds)

    full = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=MANIFEST_COLUMNS)
    save_manifest(full, paths_obj.master_manifest_path)
    return full
