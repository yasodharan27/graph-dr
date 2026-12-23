"""Master manifest management, sharded/archived dataset discovery, Messidor-2 quarantine, and joint sampling."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

QUARANTINED_DATASETS = frozenset({"messidor2", "messidor-2", "messidor_2"})

MANIFEST_COLUMNS = [
    "image_id",
    "dataset",
    "split",            # "train" | "val" | "cal" | "test" | "quarantined_test"
    "source_kind",      # "crop_npy_shard" | "tar_member" | "raw_file"
    "raw_path",
    "shard_path",
    "shard_index",
    "is_preprocessed",
    "grade",            # int 0..4
    "patient_id",
    "camera_family",
    "ddr_is_primary",
    "quality_tier",     # "Good" | "Usable" | "Reject" | "pending_raw_iqa"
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
    exclude_reject_iqa: bool = False,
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
    """Deterministic joint APTOS:EyePACS (1:2 per epoch) training indices."""
    assert_no_quarantined(df, context="joint_epoch_sampling")
    ds_lower = df["dataset"].astype(str).str.strip().str.lower()
    aptos_idx = np.flatnonzero(ds_lower == "aptos2019")
    eyepacs_idx = np.flatnonzero(ds_lower == "eyepacs")

    if len(aptos_idx) == 0:
        raise ValueError("No aptos2019 rows found in training manifest.")
    if len(eyepacs_idx) == 0:
        raise ValueError("No eyepacs rows found in training manifest.")

    rng = np.random.default_rng(seed * 10000 + epoch)
    n_eyepacs = int(round(len(aptos_idx) * (ratio_eyepacs / max(1, ratio_aptos))))

    sampled_aptos = np.tile(aptos_idx, ratio_aptos)
    replace_ep = n_eyepacs > len(eyepacs_idx)
    sampled_eyepacs = rng.choice(eyepacs_idx, size=n_eyepacs, replace=replace_ep)

    combined = np.concatenate([sampled_aptos, sampled_eyepacs])
    rng.shuffle(combined)
    return combined


def build_shard_grouped_epoch_indices(
    df: pd.DataFrame,
    seed: int,
    epoch: int,
    ratio_aptos: int = 1,
    ratio_eyepacs: int = 2,
) -> np.ndarray:
    """Shard-grouped 1:2 APTOS:EyePACS epoch sampler to prevent Drive FUSE shard thrashing.

    Groups rows by `shard_path`, shuffles shard order deterministically per `(seed, epoch)`,
    and shuffles images *within* each shard so every active `.npy` shard is read at most once.
    """
    assert_no_quarantined(df, context="shard_grouped_epoch_sampling")
    ds_lower = df["dataset"].astype(str).str.strip().str.lower()
    aptos_mask = ds_lower == "aptos2019"
    eyepacs_mask = ds_lower == "eyepacs"

    if not aptos_mask.any():
        raise ValueError("No aptos2019 rows found in training manifest.")
    if not eyepacs_mask.any():
        raise ValueError("No eyepacs rows found in training manifest.")

    rng = np.random.default_rng(seed * 10000 + epoch)
    if "shard_path" in df.columns:
        shard_col = df["shard_path"].fillna("no_shard").astype(str)
    else:
        shard_col = pd.Series(["no_shard"] * len(df), index=df.index)

    def _grouped_indices(mask: pd.Series, target_count: int | None = None) -> list[np.ndarray]:
        sub_idx = np.flatnonzero(mask.to_numpy())
        by_shard: dict[str, list[int]] = {}
        for idx in sub_idx:
            by_shard.setdefault(str(shard_col.iloc[idx]), []).append(int(idx))
        shard_keys = sorted(by_shard.keys())
        rng.shuffle(shard_keys)

        blocks: list[np.ndarray] = []
        collected = 0
        for sk in shard_keys:
            arr = np.array(by_shard[sk], dtype=np.int64)
            rng.shuffle(arr)
            if target_count is not None and collected + len(arr) > target_count:
                need = target_count - collected
                if need > 0:
                    blocks.append(arr[:need])
                    collected += need
                break
            blocks.append(arr)
            collected += len(arr)
        return blocks

    n_aptos = int(aptos_mask.sum())
    target_ep = int(round(n_aptos * (ratio_eyepacs / max(1, ratio_aptos))))

    aptos_blocks: list[np.ndarray] = []
    for _ in range(ratio_aptos):
        aptos_blocks.extend(_grouped_indices(aptos_mask, target_count=None))
    ep_blocks = _grouped_indices(eyepacs_mask, target_count=target_ep)

    all_blocks = aptos_blocks + ep_blocks
    rng.shuffle(all_blocks)
    return np.concatenate(all_blocks) if all_blocks else np.empty(0, dtype=np.int64)


def _normalize_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df = pd.DataFrame(rows)
    for col in MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan if col.startswith("prob_") else None
    return df[MANIFEST_COLUMNS]


def build_eyepacs_manifest_from_shards(shards_dir: str | Path, labels_csv: str | Path) -> pd.DataFrame:
    """Build EyePACS manifest from `index.json` + `trainLabels.csv` joined strictly on `Path(x).stem`.

    FORBIDDEN: Never calls `os.stat()`, `Path.exists()`, or `glob()` inside `EyePACS/raw/train/`.
    """
    shards_path = Path(shards_dir)
    index_path = shards_path / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"EyePACS shard index not found: {index_path}")

    labels_path = Path(labels_csv)
    if not labels_path.exists():
        raise FileNotFoundError(f"EyePACS labels CSV not found: {labels_path}")

    with open(index_path, "r", encoding="utf-8") as fh:
        idx_data = json.load(fh)

    shards_dict = idx_data.get("shards")
    if not shards_dict:
        raise ValueError(f"EyePACS index.json has no 'shards' entries: {index_path}")

    df_lbl = pd.read_csv(labels_path)
    for col in ("image", "level"):
        if col not in df_lbl.columns:
            raise KeyError(f"Missing required column {col!r} in EyePACS labels CSV: {labels_path}")

    grade_by_stem: dict[str, int] = {
        Path(str(r["image"]).strip()).stem: int(r["level"])
        for _, r in df_lbl.iterrows()
    }

    rows: list[dict] = []
    unmatched: list[str] = []
    for shard_name, meta in sorted(shards_dict.items()):
        split = str(meta["split"]).strip().lower()
        images = meta["images"]
        shard_grades = meta.get("grades")
        shard_full = str(shards_path / shard_name)
        for i, img_name in enumerate(images):
            stem = Path(str(img_name)).stem
            if stem not in grade_by_stem:
                if shard_grades is not None:
                    grade = int(shard_grades[i])
                else:
                    unmatched.append(stem)
                    continue
            else:
                grade = grade_by_stem[stem]
            pid = stem.split("_")[0]
            rows.append({
                "image_id": f"eyepacs_{stem}",
                "dataset": "eyepacs",
                "split": split,
                "source_kind": "crop_npy_shard",
                "raw_path": None,
                "shard_path": shard_full,
                "shard_index": int(i),
                "is_preprocessed": True,
                "grade": grade,
                "patient_id": f"eyepacs_{pid}",
                "camera_family": "eyepacs",
                "ddr_is_primary": False,
            })

    if unmatched:
        raise ValueError(f"EyePACS: {len(unmatched)} shard stems missing from {labels_path} (e.g. {unmatched[:3]})")
    return _normalize_df(rows)


def build_aptos_manifest_from_shards(shards_dir: str | Path, raw_dir: str | Path) -> pd.DataFrame:
    """Build APTOS 2019 manifest from `frames_crop_v1/index.json` + `raw/train.csv`."""
    shards_path = Path(shards_dir)
    index_path = shards_path / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"APTOS shard index not found: {index_path}")

    csv_p = Path(raw_dir) / "train.csv"
    if not csv_p.exists():
        raise FileNotFoundError(f"APTOS train.csv not found: {csv_p}")

    with open(index_path, "r", encoding="utf-8") as fh:
        idx_data = json.load(fh)

    shards_dict = idx_data.get("shards")
    if not shards_dict:
        raise ValueError(f"APTOS index.json has no 'shards' entries: {index_path}")

    df_csv = pd.read_csv(csv_p)
    for col in ("id_code", "diagnosis"):
        if col not in df_csv.columns:
            raise KeyError(f"Missing required column {col!r} in APTOS CSV: {csv_p}")

    grade_by_stem: dict[str, int] = {
        Path(str(r["id_code"]).strip()).stem: int(r["diagnosis"])
        for _, r in df_csv.iterrows()
    }

    rows: list[dict] = []
    unmatched: list[str] = []
    for shard_name, meta in sorted(shards_dict.items()):
        split = str(meta["split"]).strip().lower()
        images = meta["images"]
        shard_grades = meta.get("grades")
        shard_full = str(shards_path / shard_name)
        for i, img_name in enumerate(images):
            stem = Path(str(img_name)).stem
            if stem not in grade_by_stem:
                if shard_grades is not None:
                    grade = int(shard_grades[i])
                else:
                    unmatched.append(stem)
                    continue
            else:
                grade = grade_by_stem[stem]
            rows.append({
                "image_id": f"aptos_{stem}",
                "dataset": "aptos2019",
                "split": split,
                "source_kind": "crop_npy_shard",
                "raw_path": str(Path(raw_dir) / "train_images" / f"{stem}.png"),
                "shard_path": shard_full,
                "shard_index": int(i),
                "is_preprocessed": True,
                "grade": grade,
                "patient_id": f"aptos_{stem}",
                "camera_family": "aptos2019",
                "ddr_is_primary": False,
            })

    if unmatched:
        raise ValueError(f"APTOS: {len(unmatched)} shard stems missing from {csv_p} (e.g. {unmatched[:3]})")
    return _normalize_df(rows)


def build_ddr_manifest_from_audit(
    audit_dir: str | Path,
    tar_path: str | Path,
    fallback_raw_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Build DDR manifest from verified audit CSVs (`primary` 3,540 & `broader` 3,725)."""
    audit_p = Path(audit_dir)
    primary_csv = audit_p / "ddr_grading_primary_v1.csv"
    broader_csv = audit_p / "ddr_grading_broader_v1.csv"

    rows: list[dict] = []
    if broader_csv.exists():
        primary_set = set()
        if primary_csv.exists():
            primary_set = set(pd.read_csv(primary_csv)["image"].astype(str).str.strip())
        df_b = pd.read_csv(broader_csv)
        for _, r in df_b.iterrows():
            img_name = str(r["image"]).strip()
            stem = Path(img_name).stem
            rows.append({
                "image_id": f"ddr_{stem}",
                "dataset": "ddr",
                "split": "test",
                "source_kind": "tar_member",
                "raw_path": img_name,
                "shard_path": str(tar_path),
                "shard_index": -1,
                "is_preprocessed": False,
                "grade": int(r["grade"]),
                "patient_id": f"ddr_{stem}",
                "camera_family": str(r.get("family", "ddr")),
                "ddr_is_primary": bool(img_name in primary_set) if primary_set else True,
            })
    elif fallback_raw_dir is not None:
        lbl_file = Path(fallback_raw_dir) / "DR_grading" / "test.txt"
        if lbl_file.exists():
            with open(lbl_file, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    name, lbl_s = line.split()
                    lbl = int(lbl_s)
                    if lbl == 5:
                        continue
                    rows.append({
                        "image_id": f"ddr_{Path(name).stem}",
                        "dataset": "ddr",
                        "split": "test",
                        "source_kind": "raw_file",
                        "raw_path": str(Path(fallback_raw_dir) / "DR_grading" / "test" / name),
                        "shard_path": None,
                        "shard_index": -1,
                        "is_preprocessed": False,
                        "grade": lbl,
                        "patient_id": f"ddr_{Path(name).stem}",
                        "camera_family": "ddr",
                        "ddr_is_primary": True,
                    })
    if not rows:
        raise FileNotFoundError(
            f"DDR audit CSVs not found in {audit_dir!r} (and fallback {fallback_raw_dir!r} missing)."
        )
    return _normalize_df(rows)


def build_idrid_manifest(idrid_raw_dir: str | Path) -> pd.DataFrame:
    """Build IDRiD manifest (103 raw test images), enforcing `"processed"` never in path."""
    raw_p = Path(idrid_raw_dir)
    parts_lower = [part.lower() for part in raw_p.parts]
    if "processed" in parts_lower or "raw" not in parts_lower:
        raise ValueError(f"IDRiD path {idrid_raw_dir!r} must point to raw/ and never processed/.")
    if not raw_p.exists():
        raise FileNotFoundError(f"IDRiD raw directory not found: {raw_p}")

    rows: list[dict] = []
    for sub_csv, sub_img in (
        ("2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv", "1. Original Images/b. Testing Set"),
        ("labels.csv", ""),
    ):
        csv_p = raw_p / sub_csv
        img_dir = raw_p / sub_img if sub_img else raw_p
        if csv_p.exists():
            df_csv = pd.read_csv(csv_p)
            for _, r in df_csv.iterrows():
                img_id = str(r["Image name"]).strip()
                cand = img_dir / f"{img_id}.jpg"
                if not cand.exists():
                    cand = img_dir / img_id
                rows.append({
                    "image_id": f"idrid_{Path(img_id).stem}",
                    "dataset": "idrid",
                    "split": "test",
                    "source_kind": "raw_file",
                    "raw_path": str(cand),
                    "shard_path": None,
                    "shard_index": -1,
                    "is_preprocessed": False,
                    "grade": int(r["Retinopathy grade"]),
                    "patient_id": f"idrid_{Path(img_id).stem}",
                    "camera_family": "idrid_kovacs",
                    "ddr_is_primary": False,
                })
            break
    return _normalize_df(rows)


def build_master_manifest(paths_obj, verify_counts: bool = True) -> pd.DataFrame:
    """Build and save `master_manifest.parquet` from sharded/archived read-only assets."""
    df_ep = build_eyepacs_manifest_from_shards(paths_obj.eyepacs_shards_dir, paths_obj.eyepacs_labels_csv)
    df_ap = build_aptos_manifest_from_shards(paths_obj.aptos_shards_dir, paths_obj.aptos_raw_dir)
    df_ddr = build_ddr_manifest_from_audit(paths_obj.ddr_audit_dir, paths_obj.ddr_tar_path, paths_obj.ddr_raw_fallback_dir)
    df_id = build_idrid_manifest(paths_obj.idrid_raw_dir)

    if verify_counts:
        ep_tr = int((df_ep["split"] == "train").sum())
        ep_va = int((df_ep["split"] == "val").sum())
        ap_tr = int((df_ap["split"] == "train").sum())
        ap_va = int((df_ap["split"] == "val").sum())
        ddr_prim = int(df_ddr["ddr_is_primary"].sum()) if not df_ddr.empty else 0
        ddr_all = len(df_ddr)
        id_all = len(df_id)
        if (ep_tr, ep_va) != (31610, 3512):
            raise RuntimeError(f"Expected EyePACS (31610 train, 3512 val), got ({ep_tr}, {ep_va})")
        if (ap_tr, ap_va) != (2921, 730):
            raise RuntimeError(f"Expected APTOS (2921 train, 730 val), got ({ap_tr}, {ap_va})")
        if (ddr_prim, ddr_all) != (3540, 3725):
            raise RuntimeError(f"Expected DDR (3540 primary, 3725 broader), got ({ddr_prim}, {ddr_all})")
        if id_all != 103:
            raise RuntimeError(f"Expected IDRiD 103, got {id_all}")

    full = pd.concat([df_ep, df_ap, df_ddr, df_id], ignore_index=True)
    save_manifest(full, paths_obj.master_manifest_path)
    return full
