"""Colab session setup, multi-account job locking, and resumable job queue.

Ported and refactored from MedGate's `colab.py` and `lock.py` with:
- 15-minute stale-lock timeout
- 3-second race-condition confirmation wait
- `status` | `continue_next` | `continue_run` job queue execution
"""

from __future__ import annotations

import json
import os
import platform
import posixpath
import socket
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml

SESSION_ID = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
SESSION_LABEL = "local"
DEFAULT_STALE_MINUTES = 15.0
DEFAULT_CONFIRM_WAIT_S = 3.0


class JobLocked(RuntimeError):
    """Raised when a job is actively locked by another session."""


def _read_json(path: str | Path, default: Any = None) -> Any:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path: str | Path, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


@dataclass(frozen=True)
class GraphDRPaths:
    """All persistent (Drive) and scratch (local VM) paths for GraphDR."""

    drive_root: str
    local_root: str
    old_dr_drive_root: str
    iqa_model_path: str
    vessel_model_path: str
    raw_datasets: dict[str, str]

    @property
    def manifests(self) -> str:
        return posixpath.join(self.drive_root, "manifests")

    @property
    def cache(self) -> str:
        return posixpath.join(self.drive_root, "cache")

    @property
    def preprocessed_cache(self) -> str:
        return posixpath.join(self.drive_root, "cache", "preprocessed")

    @property
    def vessel_cache(self) -> str:
        return posixpath.join(self.drive_root, "cache", "vessels")

    @property
    def graph_cache(self) -> str:
        return posixpath.join(self.drive_root, "cache", "graphs")

    @property
    def checkpoints(self) -> str:
        return posixpath.join(self.drive_root, "checkpoints")

    @property
    def locks(self) -> str:
        return posixpath.join(self.drive_root, "locks")

    @property
    def logs(self) -> str:
        return posixpath.join(self.drive_root, "logs")

    @property
    def results(self) -> str:
        return posixpath.join(self.drive_root, "results")

    @property
    def master_manifest_path(self) -> str:
        return posixpath.join(self.manifests, "master_manifest.parquet")

    def ensure(self) -> "GraphDRPaths":
        for d in (
            self.drive_root,
            self.manifests,
            self.cache,
            self.preprocessed_cache,
            self.vessel_cache,
            self.graph_cache,
            self.checkpoints,
            self.locks,
            self.logs,
            self.results,
            self.local_root,
        ):
            os.makedirs(d, exist_ok=True)
        return self


def load_configs(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load `paths.yaml`, `experiments.yaml`, and `calibration.yaml` into a single dict."""
    if config_dir is None:
        config_dir = Path(__file__).resolve().parents[3] / "configs"
    else:
        config_dir = Path(config_dir)

    cfg: dict[str, Any] = {}
    for name in ("paths.yaml", "experiments.yaml", "calibration.yaml"):
        p = config_dir / name
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            cfg[name.replace(".yaml", "")] = data
    return cfg


def get_paths(cfg: dict[str, Any]) -> GraphDRPaths:
    p = cfg["paths"]["paths"]
    return GraphDRPaths(
        drive_root=p["drive_root"],
        local_root=p["local_root"],
        old_dr_drive_root=p["old_dr_drive_root"],
        iqa_model_path=p["iqa_model_path"],
        vessel_model_path=p["vessel_model_path"],
        raw_datasets=dict(p.get("raw_datasets", {})),
    )


def lock_state(path: str | Path, stale_minutes: float = DEFAULT_STALE_MINUTES) -> tuple[str, dict | None]:
    """Return `(state, info)` where state is 'free' | 'mine' | 'busy' | 'stale'."""
    info = _read_json(path)
    if not info:
        return "free", None
    if info.get("session") == SESSION_ID:
        return "mine", info
    age_min = (time.time() - float(info.get("time", 0.0))) / 60.0
    info = dict(info, age_minutes=round(age_min, 2))
    return ("stale" if age_min >= stale_minutes else "busy"), info


def _write_lock(path: str | Path) -> None:
    _write_json(
        path,
        {
            "session": SESSION_ID,
            "label": SESSION_LABEL,
            "time": time.time(),
            "time_readable": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )


def acquire_lock(
    path: str | Path,
    stale_minutes: float = DEFAULT_STALE_MINUTES,
    confirm_wait_s: float = DEFAULT_CONFIRM_WAIT_S,
) -> None:
    """Acquire a job lock with stale-lock takeover and race-condition check."""
    state, info = lock_state(path, stale_minutes)
    if state == "busy":
        raise JobLocked(
            f"Job is locked by '{info.get('label')}' "
            f"(last heartbeat {info['age_minutes']} min ago; stale after {stale_minutes} min)."
        )
    if state == "stale":
        print(
            f"[lock] Taking over stale lock from '{info.get('label')}' "
            f"({info['age_minutes']} min old)."
        )
    _write_lock(path)
    if confirm_wait_s > 0:
        time.sleep(confirm_wait_s)
    now = _read_json(path) or {}
    if now.get("session") != SESSION_ID:
        raise JobLocked(f"Another session ('{now.get('label')}') claimed the lock simultaneously.")


def refresh_lock(path: str | Path) -> None:
    """Update heartbeat timestamp on an owned lock."""
    _write_lock(path)


def release_lock(path: str | Path) -> None:
    """Release lock only if owned by this session."""
    info = _read_json(path)
    if info and info.get("session") == SESSION_ID:
        try:
            os.remove(path)
        except OSError:
            pass


def run_job_queue(
    jobs: Iterable[dict[str, Any]],
    locks_dir: str | Path,
    run_action: str,
    worker_fn: Callable[[dict[str, Any], Callable[[], None]], None],
    is_done_fn: Callable[[dict[str, Any]], bool],
    target_job_id: str | None = None,
    stale_minutes: float = DEFAULT_STALE_MINUTES,
    confirm_wait_s: float = DEFAULT_CONFIRM_WAIT_S,
) -> list[dict[str, Any]]:
    """Execute or inspect a multi-account resumable job queue.

    `run_action`:
      - `"status"`: report all jobs and return status list without running anything.
      - `"continue_next"`: run all unfinished, non-busy jobs in order.
      - `"continue_run"`: run only `target_job_id`.
    """
    if run_action not in ("status", "continue_next", "continue_run"):
        raise ValueError(f"Unknown RUN_ACTION={run_action!r}. Must be status | continue_next | continue_run.")

    os.makedirs(locks_dir, exist_ok=True)
    statuses: list[dict[str, Any]] = []

    for job in jobs:
        job_id = job["id"]
        lock_path = os.path.join(locks_dir, f"{job_id}.lock.json")
        done = bool(is_done_fn(job))
        state, info = lock_state(lock_path, stale_minutes)
        statuses.append({"id": job_id, "done": done, "lock_state": state, "lock_info": info})

        if run_action == "status":
            tag = "DONE" if done else f"PENDING ({state})"
            print(f"  [{tag}] {job_id}")
            continue

        if done:
            continue

        if run_action == "continue_run" and job_id != target_job_id:
            continue

        if state == "busy":
            msg = f"Skipping busy job '{job_id}' (held by {info.get('label')})."
            if run_action == "continue_run":
                raise JobLocked(msg)
            print(f"[queue] {msg}")
            continue

        acquire_lock(lock_path, stale_minutes=stale_minutes, confirm_wait_s=confirm_wait_s)
        try:
            print(f"[queue] Starting job '{job_id}'...")
            worker_fn(job, lambda lp=lock_path: refresh_lock(lp))
            print(f"[queue] Finished job '{job_id}'.")
        finally:
            release_lock(lock_path)

        if run_action == "continue_run":
            break

    return statuses


def _gpu_name() -> str | None:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def _hf_login() -> None:
    try:
        from huggingface_hub import login
    except ImportError:
        return
    token = None
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        pass
    token = token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)
        print("[hf] Logged in to Hugging Face.")


def init(
    account_label: str,
    config_dir: str | Path | None = None,
    need_gpu: bool = False,
    hf_login: bool = True,
) -> tuple[dict[str, Any], GraphDRPaths]:
    """Initialize a Colab or local GraphDR session."""
    global SESSION_LABEL
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    cfg = load_configs(config_dir)
    paths = get_paths(cfg)
    paths.ensure()

    SESSION_LABEL = f"{account_label}@{SESSION_ID}"

    gpu = _gpu_name()
    if need_gpu and gpu is None:
        raise RuntimeError("No GPU detected. In Colab: Runtime -> Change runtime type -> T4 GPU.")

    if hf_login:
        _hf_login()

    log_file = posixpath.join(
        paths.logs, f"session_{time.strftime('%Y%m%d_%H%M%S')}_{account_label}.json"
    )
    _write_json(
        log_file,
        {
            "label": SESSION_LABEL,
            "gpu": gpu,
            "python": platform.python_version(),
            "drive_root": paths.drive_root,
        },
    )
    print(
        f"GraphDR ready | session '{SESSION_LABEL}' | GPU: {gpu or 'none'} | "
        f"Drive: {paths.drive_root}"
    )
    return cfg, paths
