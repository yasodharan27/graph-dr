"""Leak-free 5-fold patient-grouped StratifiedGroupKFold splitter for APTOS + EyePACS."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from graph_dr.ops.manifests import QUARANTINED_DATASETS, assert_no_quarantined, load_manifest

IN_DISTRIBUTION_DATASETS = frozenset({"aptos2019", "eyepacs"})
EXCLUDED_DATASETS = frozenset({"ddr", "idrid", "messidor2", "messidor-2", "messidor_2"})
KFOLD_COLUMNS = ["image_id", "dataset", "patient_group", "grade", "fold_id"]


def _clean_patient_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def derive_patient_group(row: pd.Series) -> str:
    """Derive leak-free `patient_group` for EyePACS (pair left/right eyes) and APTOS."""
    ds = str(row["dataset"]).strip().lower()
    iid = str(row["image_id"]).strip()
    raw_pid = row.get("patient_id")
    has_pid = (
        raw_pid is not None
        and not (isinstance(raw_pid, float) and np.isnan(raw_pid))
        and str(raw_pid).strip().lower() not in ("", "none", "nan", "unknown", "null")
    )

    if ds == "eyepacs":
        if has_pid:
            pid = str(raw_pid).strip()
            pid = re.sub(r"^eyepacs_", "", pid, flags=re.IGNORECASE)
            pid = re.sub(r"_(left|right|os|od)$", "", pid, flags=re.IGNORECASE)
            return f"eyepacs_{pid}"
        stem = re.sub(r"^eyepacs_", "", iid, flags=re.IGNORECASE)
        stem = re.sub(r"_(left|right|os|od)$", "", stem, flags=re.IGNORECASE)
        return f"eyepacs_{stem}"

    if ds in ("aptos2019", "aptos"):
        if has_pid:
            pid = str(raw_pid).strip()
            return pid if pid.lower().startswith("aptos_") else f"aptos_{pid}"
        stem = re.sub(r"^aptos_", "", iid, flags=re.IGNORECASE)
        return f"aptos_{stem}"

    raise ValueError(f"Unexpected dataset {ds!r} in kfold5 in-distribution splitter.")


def validate_kfold_splits(
    splits_df: pd.DataFrame,
    expected_ids: set[str] | None = None,
    n_splits: int = 5,
    require_all_grades_per_dataset: bool = True,
) -> None:
    """Hard integrity checks for 5-fold patient-grouped CV splits."""
    if splits_df.empty:
        raise ValueError("kfold5 splits DataFrame is empty.")
    for col in KFOLD_COLUMNS:
        if col not in splits_df.columns:
            raise KeyError(f"Missing required column {col!r} in kfold5 splits.")

    assert_no_quarantined(splits_df, context="kfold5_validate")

    ds_lower = splits_df["dataset"].astype(str).str.strip().str.lower()
    bad_ds = sorted(set(ds_lower) - IN_DISTRIBUTION_DATASETS)
    if bad_ds:
        raise ValueError(f"kfold5 splits contain excluded datasets {bad_ds}; only APTOS + EyePACS allowed.")

    if splits_df["image_id"].duplicated().any():
        dups = splits_df[splits_df["image_id"].duplicated()]["image_id"].head(5).tolist()
        raise ValueError(f"Duplicate image_id entries in kfold5 splits: {dups}")

    if expected_ids is not None:
        got_ids = set(splits_df["image_id"].astype(str))
        if got_ids != expected_ids:
            raise ValueError(
                f"kfold5 splits ID mismatch: missing={len(expected_ids - got_ids)}, extra={len(got_ids - expected_ids)}"
            )

    folds = splits_df["fold_id"].to_numpy(dtype=np.int64)
    if set(folds.tolist()) - set(range(n_splits)):
        raise ValueError(f"Invalid fold_id values outside 0..{n_splits-1}: {sorted(set(folds.tolist()))}")

    for k in range(n_splits):
        val_m = folds == k
        tr_m = ~val_m
        if not val_m.any():
            raise ValueError(f"Fold {k} has 0 validation rows.")
        tr_patients = set(splits_df.loc[tr_m, "patient_group"].astype(str))
        val_patients = set(splits_df.loc[val_m, "patient_group"].astype(str))
        overlap = tr_patients & val_patients
        if overlap:
            raise AssertionError(f"Patient leakage detected in fold {k}: {len(overlap)} shared patient_groups (e.g. {sorted(overlap)[:3]})")

        if require_all_grades_per_dataset:
            for ds_name in sorted(set(ds_lower)):
                sub_grades = set(splits_df.loc[val_m & (ds_lower == ds_name), "grade"].astype(int))
                if sub_grades != {0, 1, 2, 3, 4}:
                    raise ValueError(
                        f"Fold {k} dataset {ds_name} missing DR grades: got {sorted(sub_grades)}, expected [0..4]"
                    )


def format_kfold_summary_md(splits_df: pd.DataFrame, n_splits: int = 5) -> str:
    """Render readable Markdown summary of per-fold image counts, patient counts, and grade distribution."""
    lines = [
        "# 5-Fold Patient-Grouped CV Split Summary (`APTOS2019 + EyePACS`)",
        f"- Total scans: `{len(splits_df):,}` | Unique patient groups: `{splits_df['patient_group'].nunique():,}`",
        "",
        "| Fold | Dataset | Images | Patients | G0 | G1 | G2 | G3 | G4 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ds_lower = splits_df["dataset"].astype(str).str.strip().str.lower()
    for k in range(n_splits):
        fm = splits_df["fold_id"] == k
        for ds_name in ("aptos2019", "eyepacs"):
            sub = splits_df[fm & (ds_lower == ds_name)]
            if sub.empty:
                continue
            gc = sub["grade"].astype(int).value_counts().to_dict()
            lines.append(
                f"| {k} | {ds_name} | {len(sub)} | {sub['patient_group'].nunique()} | "
                f"{gc.get(0, 0)} | {gc.get(1, 0)} | {gc.get(2, 0)} | {gc.get(3, 0)} | {gc.get(4, 0)} |"
            )
        sub_all = splits_df[fm]
        gc_all = sub_all["grade"].astype(int).value_counts().to_dict()
        lines.append(
            f"| {k} | **ALL** | **{len(sub_all)}** | **{sub_all['patient_group'].nunique()}** | "
            f"{gc_all.get(0, 0)} | {gc_all.get(1, 0)} | {gc_all.get(2, 0)} | {gc_all.get(3, 0)} | {gc_all.get(4, 0)} |"
        )
    return "\n".join(lines) + "\n"


def build_kfold5_splits(
    master_manifest_path: str | Path,
    output_parquet_path: str | Path | None = None,
    summary_md_path: str | Path | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    force: bool = False,
) -> pd.DataFrame:
    """Build or idempotently reuse `kfold5_splits.parquet` from `master_manifest.parquet`."""
    out_p = Path(output_parquet_path) if output_parquet_path else None
    sum_p = Path(summary_md_path) if summary_md_path else (out_p.with_name("kfold5_split_summary.md") if out_p else None)

    if out_p is not None and out_p.exists() and not force:
        existing = pd.read_parquet(out_p)
        validate_kfold_splits(existing, n_splits=n_splits, require_all_grades_per_dataset=False)
        if sum_p is not None and not sum_p.exists():
            sum_p.parent.mkdir(parents=True, exist_ok=True)
            sum_p.write_text(format_kfold_summary_md(existing, n_splits=n_splits), encoding="utf-8")
        print(f"[kfold5] Reusing verified existing splits ({len(existing)} rows) -> {out_p}", flush=True)
        return existing

    # Load strictly in-distribution train+val scans from APTOS + EyePACS (Messidor-2 quarantine enforced)
    raw_df = pd.read_parquet(master_manifest_path)
    raw_ds = raw_df["dataset"].astype(str).str.strip().str.lower()
    if raw_ds.isin(QUARANTINED_DATASETS).any():
        # load_manifest strips Messidor-2 unless allow_quarantined=True; exclude explicitly from pool
        pass

    df = load_manifest(
        master_manifest_path,
        datasets=["aptos2019", "eyepacs"],
        splits=["train", "val"],
        caller_context="kfold5_splitter",
    )
    if df.empty:
        raise ValueError(f"No APTOS/EyePACS train+val rows found in {master_manifest_path}")

    if "grade" not in df.columns and "label" in df.columns:
        df["grade"] = df["label"]
    df["grade"] = df["grade"].astype(int)
    bad_g = set(df["grade"].unique()) - {0, 1, 2, 3, 4}
    if bad_g:
        raise ValueError(f"Unexpected DR grade values {sorted(bad_g)}; expected subset of 0..4.")

    df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()
    df["image_id"] = df["image_id"].astype(str).str.strip()

    # For APTOS: if patient_id is absent/non-unique placeholder, derive unique aptos_<image_id>
    if "patient_id" in df.columns:
        ap_mask = df["dataset"] == "aptos2019"
        ap_pids = df.loc[ap_mask, "patient_id"].dropna().astype(str).str.strip()
        if not ap_pids.empty and ap_pids.nunique() < max(1, int(0.95 * len(ap_pids))):
            df.loc[ap_mask, "patient_id"] = None

    df["patient_group"] = df.apply(derive_patient_group, axis=1)
    df = df.sort_values(["dataset", "image_id"], kind="mergesort").reset_index(drop=True)

    strat_key = (df["dataset"] + "_" + df["grade"].astype(str)).to_numpy()
    groups = df["patient_group"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_ids = np.full(len(df), -1, dtype=np.int64)
    for k, (_, val_idx) in enumerate(sgkf.split(df, y=strat_key, groups=groups)):
        fold_ids[val_idx] = k

    if (fold_ids < 0).any():
        raise RuntimeError("Some rows were not assigned a validation fold.")

    splits_df = pd.DataFrame({
        "image_id": df["image_id"].to_numpy(),
        "dataset": df["dataset"].to_numpy(),
        "patient_group": df["patient_group"].to_numpy(),
        "grade": df["grade"].to_numpy(dtype=np.int64),
        "fold_id": fold_ids,
    })

    expected_ids = set(df["image_id"].astype(str))
    # Require all 5 grades in both datasets whenever the full pool actually contains all 5 grades for both
    has_all_grades = all(
        set(splits_df.loc[splits_df["dataset"] == ds_n, "grade"].astype(int)) == {0, 1, 2, 3, 4}
        for ds_n in ("aptos2019", "eyepacs")
    )
    validate_kfold_splits(
        splits_df,
        expected_ids=expected_ids,
        n_splits=n_splits,
        require_all_grades_per_dataset=has_all_grades,
    )

    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(f".tmp.{os.getpid()}.parquet")
        splits_df.to_parquet(tmp, index=False)
        os.replace(tmp, out_p)
        print(f"[kfold5] Wrote {len(splits_df)} rows across {n_splits} folds -> {out_p}", flush=True)

    if sum_p is not None:
        sum_p.parent.mkdir(parents=True, exist_ok=True)
        sum_p.write_text(format_kfold_summary_md(splits_df, n_splits=n_splits), encoding="utf-8")
        print(f"[kfold5] Wrote split summary -> {sum_p}", flush=True)

    return splits_df


def load_fold_manifests(
    master_manifest_path: str | Path,
    kfold_splits_path: str | Path,
    fold_id: int,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return `(train_df, val_df)` for fold `k` with strict patient-group & dataset isolation."""
    splits_df = pd.read_parquet(kfold_splits_path)
    validate_kfold_splits(splits_df, n_splits=n_splits, require_all_grades_per_dataset=False)

    if int(fold_id) < 0 or int(fold_id) >= n_splits:
        raise ValueError(f"fold_id={fold_id} out of range 0..{n_splits-1}")

    pool_df = load_manifest(
        master_manifest_path,
        datasets=["aptos2019", "eyepacs"],
        splits=["train", "val"],
        caller_context=f"kfold5_fold{fold_id}",
    )
    assert_no_quarantined(pool_df, context=f"kfold5_fold{fold_id}")

    pool_df = pool_df.drop(columns=[c for c in ("fold_id", "patient_group") if c in pool_df.columns])
    merged = pool_df.merge(
        splits_df[["image_id", "patient_group", "fold_id"]],
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(splits_df):
        raise ValueError(
            f"Fold merge row mismatch: merged={len(merged)} vs kfold5_splits={len(splits_df)}"
        )

    val_mask = merged["fold_id"].to_numpy(dtype=np.int64) == int(fold_id)
    tr_df = merged.loc[~val_mask].copy().reset_index(drop=True)
    va_df = merged.loc[val_mask].copy()

    # Guard against EyePACS patient overlap
    overlap = set(tr_df["patient_group"].astype(str)) & set(va_df["patient_group"].astype(str))
    if overlap:
        raise AssertionError(f"Patient overlap in fold {fold_id}: {sorted(overlap)[:3]}")

    # Sort validation rows by (dataset, shard_path, shard_index) so shard reading is sequential & thrash-free
    va_df["_sort_sp"] = va_df["shard_path"].fillna("").astype(str) if "shard_path" in va_df.columns else ""
    va_df["_sort_si"] = va_df["shard_index"].fillna(-1).astype(int) if "shard_index" in va_df.columns else -1
    va_df = (
        va_df.sort_values(["dataset", "_sort_sp", "_sort_si", "image_id"], kind="mergesort")
        .drop(columns=["_sort_sp", "_sort_si"])
        .reset_index(drop=True)
    )
    return tr_df, va_df


def load_kfold_eval_manifest(
    master_manifest_path: str | Path,
    kfold_splits_path: str | Path,
    fold_id: int,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return `(fold_train_df, eval_df)` where `eval_df` = fold `k` val (as split='val') + DDR/IDRiD (split='test')."""
    fold_train_df, fold_val_df = load_fold_manifests(
        master_manifest_path, kfold_splits_path, fold_id=fold_id, n_splits=n_splits
    )
    fold_val_df["split"] = "val"

    ext_df = load_manifest(
        master_manifest_path,
        datasets=["ddr", "idrid"],
        splits=["test"],
        caller_context=f"kfold5_ext_fold{fold_id}",
    )
    ext_df["split"] = "test"
    for col in ("patient_group", "fold_id"):
        if col not in ext_df.columns:
            ext_df[col] = -1 if col == "fold_id" else ext_df["image_id"].astype(str)

    combined = pd.concat([fold_val_df, ext_df], ignore_index=True)
    assert_no_quarantined(combined, context=f"kfold5_eval_manifest_fold{fold_id}")
    return fold_train_df, combined
