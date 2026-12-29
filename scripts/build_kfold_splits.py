"""Idempotent CLI to build `manifests/kfold5_splits.parquet` + `kfold5_split_summary.md`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graph_dr.data.kfold import build_kfold5_splits
from graph_dr.ops.colab_runner import get_paths, load_configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free 5-fold patient-grouped StratifiedGroupKFold splits.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to master_manifest.parquet")
    parser.add_argument("--out", type=Path, default=None, help="Output kfold5_splits.parquet path")
    parser.add_argument("--summary", type=Path, default=None, help="Output kfold5_split_summary.md path")
    parser.add_argument("--drive-root", type=Path, default=None, help="Optional Drive GraphDR root override")
    parser.add_argument("--force", action="store_true", help="Overwrite existing kfold5_splits.parquet")
    args = parser.parse_args()

    if args.manifest is not None:
        manifest_p = Path(args.manifest)
        out_p = Path(args.out) if args.out else manifest_p.with_name("kfold5_splits.parquet")
    else:
        cfg = load_configs(experiments_config_path="configs/experiments_kfold5.yaml")
        if args.drive_root is not None:
            cfg["paths"]["paths"]["drive_root"] = str(args.drive_root)
        elif Path("/content/drive/MyDrive/GraphDR/manifests/master_manifest.parquet").exists():
            cfg["paths"]["paths"]["drive_root"] = "/content/drive/MyDrive/GraphDR"
        paths = get_paths(cfg)
        manifest_p = Path(paths.master_manifest_path)
        out_p = Path(args.out) if args.out else Path(paths.manifests) / "kfold5_splits.parquet"

    sum_p = Path(args.summary) if args.summary else out_p.with_name("kfold5_split_summary.md")
    build_kfold5_splits(
        master_manifest_path=manifest_p,
        output_parquet_path=out_p,
        summary_md_path=sum_p,
        n_splits=5,
        random_state=42,
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
