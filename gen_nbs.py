"""Generate thin 2-cell Colab launcher notebooks (03, 03b, 04) cleanly without touching 00-02 or 05."""

from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_NB_DIR = _REPO_ROOT / "notebooks"


def _bootstrap_cell(hf_login: bool, dispatch_lines: list[str], need_gpu_expr: str | None = None) -> list[str]:
    gpu_expr = need_gpu_expr or '(True and RUN_ACTION != "status" and not (RUN_ACTION == "continue_run" and globals().get("ABLATION") == "A3_gat_only"))'
    return [
        "# ==== BOOTSTRAP: mount Drive, pull yasodharan27/graph-dr, install deps, init ====\n",
        "import os, sys, subprocess\n",
        "from google.colab import drive, userdata\n",
        'drive.mount("/content/drive")\n',
        "\n",
        'REPO, BRANCH, CODE = "yasodharan27/graph-dr", "main", "/content/graph_dr_code"\n',
        "\n",
        "def _git(*args):\n",
        '    r = subprocess.run(["git", *args], capture_output=True, text=True)\n',
        "    if r.returncode != 0:\n",
        '        err = r.stderr.replace(token, "***") if token else r.stderr\n',
        '        raise RuntimeError("git failed: " + err[-500:])\n',
        "    return r.stdout.strip()\n",
        "\n",
        "try:\n",
        '    token = userdata.get("GITHUB_TOKEN")\n',
        "except Exception:\n",
        "    token = None\n",
        "\n",
        "if not token:\n",
        '    raise RuntimeError("Missing GITHUB_TOKEN Colab secret.")\n',
        "\n",
        'if os.path.isdir(f"{CODE}/.git"):\n',
        '    _git("-C", CODE, "pull", "--ff-only", "origin", BRANCH)\n',
        "else:\n",
        '    _git("clone", "--branch", BRANCH, f"https://x-access-token:{token}@github.com/{REPO}.git", CODE)\n',
        "\n",
        'print("code from GitHub, version", _git("-C", CODE, "rev-parse", "--short", "HEAD"))\n',
        'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{CODE}/requirements-colab.txt"], check=True)\n',
        'src_path = f"{CODE}/src"\n',
        "if src_path not in sys.path:\n",
        "    sys.path.insert(0, src_path)\n",
        "\n",
        "from graph_dr.ops.colab_runner import init, run_stage_with_logging\n",
        f'cfg, paths = init(ACCOUNT_LABEL, need_gpu={gpu_expr}, hf_login={hf_login}, experiments_config_path=globals().get("CONFIG_PATH"))\n',
        "\n",
        "# ==== DISPATCH ====\n",
        *dispatch_lines,
    ]


def _make_nb(cell1_lines: list[str], cell2_lines: list[str]) -> dict:
    return {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": cell1_lines,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": cell2_lines,
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def generate_notebooks() -> list[Path]:
    nb03 = _make_nb(
        [
            "# ==== CELL 1: SESSION SETTINGS ====\n",
            'ACCOUNT_LABEL = "acc1"\n',
            'RUN_ACTION = "status"  # "status" | "continue_next" | "continue_run"\n',
            'CONFIG_PATH = "configs/experiments_v2.yaml"  # "configs/experiments_v2.yaml" | "configs/experiments.yaml"\n',
            'SEED_STAGE = "first_seed"  # "first_seed" (seed 42 canary gate) | "all" (seeds 42, 123, 2026)\n',
            'ABLATION_ALLOWLIST = ["C5_dinov2_coupled_gat"]  # e.g. ["C5_dinov2_coupled_gat"] | ["C1_convnext", "C3_convnext_gat"] | None\n',
            'ABLATION = "C5_dinov2_coupled_gat"  # "C5_dinov2_coupled_gat" | "C1_convnext" | "C3_convnext_gat"\n',
            "SEED = 42  # 42 | 123 | 2026\n",
        ],
        _bootstrap_cell(
            hf_login=True,
            dispatch_lines=[
                "from graph_dr.train import run_ablation_queue, run_ablation_stage\n",
                "\n",
                '_allow = globals().get("ABLATION_ALLOWLIST")\n',
                'if RUN_ACTION == "status":\n',
                "    run_ablation_queue(cfg, paths, run_action=RUN_ACTION, target_ablation=ABLATION, target_seed=SEED, seed_stage=SEED_STAGE, ablation_allowlist=_allow)\n",
                "else:\n",
                '    run_stage_with_logging("03_train_A1_to_A4", lambda: run_ablation_stage(cfg, paths, run_action=RUN_ACTION, target_ablation=ABLATION, target_seed=SEED, seed_stage=SEED_STAGE, ablation_allowlist=_allow), paths)\n',
            ],
        ),
    )

    nb04 = _make_nb(
        [
            "# ==== CELL 1: SESSION SETTINGS ====\n",
            'ACCOUNT_LABEL = "acc1"\n',
            'RUN_ACTION = "status"  # "status" | "continue_next" | "continue_run"\n',
            'CONFIG_PATH = "configs/experiments_v2.yaml"  # "configs/experiments_v2.yaml" | "configs/experiments.yaml"\n',
            'SEED_STAGE = "first_seed"  # "first_seed" (seed 42 only) | "all" (seeds 42, 123, 2026)\n',
            'ABLATION_ALLOWLIST = ["C5_dinov2_coupled_gat"]  # e.g. ["C5_dinov2_coupled_gat"] | ["C1_convnext", "C3_convnext_gat"] | None\n',
            'ABLATION = "all"  # "all" | "C5_dinov2_coupled_gat" | "C1_convnext" | "C3_convnext_gat"\n',
            "SEED = 42\n",
            "RUN_TTA = True  # Save both standard (_eval.npz) & 4-view TTA (_tta4.npz) + ensemble & shift-aware certification\n",
        ],
        _bootstrap_cell(
            hf_login=False,
            dispatch_lines=[
                "from graph_dr.eval_runner import run_eval_stage\n",
                "\n",
                '_allow = globals().get("ABLATION_ALLOWLIST")\n',
                '_tta = bool(globals().get("RUN_TTA", True))\n',
                'if RUN_ACTION == "status":\n',
                '    run_eval_stage(cfg, paths, run_action="status", target_ablation=ABLATION, target_seed=SEED, seed_stage=SEED_STAGE, allow_messidor2_final_once=False, ablation_allowlist=_allow, run_tta=_tta)\n',
                "else:\n",
                "    run_stage_with_logging(\n",
                '        "04_certify_eval",\n',
                "        lambda: run_eval_stage(cfg, paths, run_action=RUN_ACTION, target_ablation=ABLATION, target_seed=SEED, seed_stage=SEED_STAGE, allow_messidor2_final_once=False, ablation_allowlist=_allow, run_tta=_tta, run_ensemble=True),\n",
                "        paths,\n",
                "    )\n",
            ],
        ),
    )

    nb03b = _make_nb(
        [
            "# ==== CELL 1: SESSION SETTINGS (5-FOLD CV OPTION A) ====\n",
            'ACCOUNT_LABEL = "acc1"\n',
            'RUN_MODE = "status"  # "status" | "build_splits" | "train" | "eval"\n',
            'CONFIG_PATH = "configs/experiments_kfold5.yaml"\n',
            'ABLATION_ALLOWLIST = ["C5_dinov2_coupled_gat"]  # ["C5_dinov2_coupled_gat"] | ["C5_dinov2_coupled_gat", "C1_convnext"]\n',
            "FOLD_ALLOWLIST = [0, 1, 2, 3, 4]  # e.g. [0] or all [0, 1, 2, 3, 4]\n",
            "RUN_TTA = True\n",
        ],
        _bootstrap_cell(
            hf_login=False,
            need_gpu_expr='(RUN_MODE in ("train", "eval"))',
            dispatch_lines=[
                "from graph_dr.kfold_eval import run_kfold_stage\n",
                "\n",
                '_allow = globals().get("ABLATION_ALLOWLIST")\n',
                '_folds = globals().get("FOLD_ALLOWLIST", [0, 1, 2, 3, 4])\n',
                '_tta = bool(globals().get("RUN_TTA", True))\n',
                'if RUN_MODE == "status":\n',
                '    run_kfold_stage(cfg, paths, run_mode="status", ablation_allowlist=_allow, fold_allowlist=_folds, run_tta=_tta)\n',
                "else:\n",
                "    run_stage_with_logging(\n",
                '        "03b_kfold5",\n',
                "        lambda: run_kfold_stage(cfg, paths, run_mode=RUN_MODE, ablation_allowlist=_allow, fold_allowlist=_folds, run_tta=_tta),\n",
                "        paths,\n",
                "    )\n",
            ],
        ),
    )

    outputs = [
        (_NB_DIR / "03b_kfold5_train_and_eval.ipynb", nb03b),
    ]
    written: list[Path] = []
    for path, nb in outputs:
        path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    for p in generate_notebooks():
        print(f"[gen_nbs] Wrote {p}")
