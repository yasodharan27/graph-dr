"""Colab session setup, multi-account job locking, self-healing retries, and concise status logging."""

from __future__ import annotations

import json
import os
import platform
import posixpath
import re
import socket
import subprocess
import time
import traceback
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
    tmp = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if attempt < 4:
                time.sleep(0.05 * (2 ** attempt))

    try:
        if os.path.exists(tmp):
            os.remove(tmp)
    except OSError:
        pass

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())


def _redact_secrets(text: str) -> str:
    """Redact GitHub/HF tokens from error logs."""
    text = re.sub(r"x-access-token:[^@\s]+", "x-access-token:***", text)
    text = re.sub(r"hf_[A-Za-z0-9]{10,}", "hf_***", text)
    text = re.sub(r"ghp_[A-Za-z0-9]{10,}", "ghp_***", text)
    return text


def classify_error(exc: BaseException) -> str:
    """Classify an exception into autopilot triage categories."""
    msg = str(exc).lower()
    if "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError":
        return "cuda_oom"
    if isinstance(exc, (OSError, TimeoutError)) and ("errno 5" in msg or "input/output error" in msg or "timed out" in msg or isinstance(exc, TimeoutError)):
        return "transient_io"
    if any(k in msg for k in ("hf_token", "github_token", "401", "unauthorized", "authentication")):
        return "auth_required"
    if "nan" in msg or "inf" in msg:
        return "numerical_nan"
    if isinstance(exc, (FileNotFoundError, KeyError, ValueError)):
        return "path_or_schema"
    if isinstance(exc, OSError):
        return "transient_io"
    return "path_or_schema"


def load_runtime_overrides(logs_dir: str | Path) -> dict[str, Any]:
    return _read_json(os.path.join(logs_dir, "runtime_overrides.json"), {}) or {}


def record_oom_override(logs_dir: str | Path, batch_size: int, grad_accum_steps: int) -> dict[str, Any]:
    """Halve batch_size and double grad_accum_steps on CUDA OOM, persisting to runtime_overrides.json."""
    new_bs = max(1, int(batch_size) // 2)
    new_accum = int(grad_accum_steps) * 2
    override = {
        "batch_size": new_bs,
        "grad_accum_steps": new_accum,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reason": "cuda_oom",
    }
    _write_json(os.path.join(logs_dir, "runtime_overrides.json"), override)
    print(f"[oom-recovery] Halved batch_size {batch_size} -> {new_bs}, doubled grad_accum {grad_accum_steps} -> {new_accum}")
    return override


def _git_short_hash() -> str:
    repo_root = str(Path(__file__).resolve().parents[3])
    try:
        r = subprocess.run(["git", "-C", repo_root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def update_pipeline_state(
    state_path: str | Path,
    stage: str,
    status: str,
    commit_hash: str | None = None,
    error_summary: str | None = None,
    key_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge stage status into `PIPELINE_STATE.json` without overwriting earlier stages."""
    repo_state_path = Path(__file__).resolve().parents[3] / "PIPELINE_STATE.json"
    seed_state = _read_json(repo_state_path, {"stages": {}}) or {"stages": {}}
    existing = _read_json(state_path, {}) or {}
    merged_stages = dict(seed_state.get("stages", {}))
    merged_stages.update(existing.get("stages", {}))
    state = {"current_stage": existing.get("current_stage", stage), "stages": merged_stages}

    stages = state["stages"]
    prev = stages.get(stage, {"attempts": 0})
    attempts = int(prev.get("attempts", 0)) + (1 if status == "running" else 0)
    stages[stage] = {
        "status": status,
        "last_commit": commit_hash or _git_short_hash(),
        "attempts": attempts,
        "last_error_summary": error_summary,
        "key_metrics": key_metrics if key_metrics is not None else prev.get("key_metrics", {}),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    state["current_stage"] = stage
    _write_json(state_path, state)
    return state


def write_status_files(
    logs_dir: str | Path,
    stage: str,
    state_dict: dict[str, Any] | None = None,
    locks_dir: str | Path | None = None,
    extra_lines: list[str] | None = None,
    error_tb: str | None = None,
) -> None:
    """Write concise `STATUS.md` (<= 25 lines), `latest_error.log` (<= 60 lines), and `PIPELINE_STATE.json`."""
    logs_p = Path(logs_dir)
    logs_p.mkdir(parents=True, exist_ok=True)

    active_locks = []
    if locks_dir and os.path.isdir(locks_dir):
        for fn in sorted(os.listdir(locks_dir)):
            if fn.endswith(".lock.json"):
                info = _read_json(os.path.join(locks_dir, fn), {}) or {}
                active_locks.append(f"{fn[:-10]}({info.get('label', '?')})")

    lines = [
        f"# GraphDR Status ({_git_short_hash()})",
        f"- Stage: `{stage}` | Session: `{SESSION_LABEL}`",
        f"- Updated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        f"- Active locks: {', '.join(active_locks) if active_locks else 'none'}",
    ]
    if state_dict and "stages" in state_dict:
        st_info = state_dict["stages"].get(stage, {})
        lines.append(f"- Stage status: `{st_info.get('status', 'unknown')}` (attempts={st_info.get('attempts', 0)})")
        if st_info.get("key_metrics"):
            lines.append(f"- Metrics: `{json.dumps(st_info['key_metrics'])}`")
        if st_info.get("last_error_summary"):
            lines.append(f"- Blocker: {st_info['last_error_summary'][:160]}")
    for ln in (extra_lines or []):
        lines.append(ln)
    lines = lines[:25]
    (logs_p / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if error_tb is not None:
        redacted = _redact_secrets(error_tb).splitlines()[-60:]
        (logs_p / "latest_error.log").write_text("\n".join(redacted) + "\n", encoding="utf-8")

    if state_dict is not None:
        _write_json(logs_p / "PIPELINE_STATE.json", state_dict)


def run_stage_with_logging(
    stage_name: str,
    fn: Callable[[], Any],
    paths: "GraphDRPaths",
    extra_lines: list[str] | None = None,
) -> Any:
    """Wrap any notebook stage with automatic `STATUS.md`, `PIPELINE_STATE.json`, and `latest_error.log` capture."""
    state_path = posixpath.join(paths.logs, "PIPELINE_STATE.json")
    st = update_pipeline_state(state_path, stage_name, "running")
    write_status_files(paths.logs, stage_name, state_dict=st, locks_dir=paths.locks, extra_lines=extra_lines)
    try:
        result = fn()
        metrics = dict(result) if isinstance(result, dict) else {}
        if "_stage_status" in metrics:
            next_status = str(metrics.pop("_stage_status"))
        elif stage_name == "03_train_A1_to_A4":
            exp_cfg = load_configs().get("experiments", {})
            all_jobs = [f"{ab}/seed_{s}" for ab in exp_cfg.get("ablations", {}) for s in exp_cfg.get("seeds", [])]
            done_jobs = [j for j in all_jobs if (Path(paths.checkpoints) / j / "DONE.json").exists()]
            next_status = "passed" if (all_jobs and len(done_jobs) == len(all_jobs)) else "running"
            metrics = {"done_count": len(done_jobs), "total_jobs": len(all_jobs), "completed_jobs": done_jobs}
        else:
            next_status = "passed"
        st = update_pipeline_state(state_path, stage_name, next_status, key_metrics=metrics)
        write_status_files(paths.logs, stage_name, state_dict=st, locks_dir=paths.locks, extra_lines=extra_lines)
        return result
    except Exception as exc:
        tb = traceback.format_exc()
        summary = f"{type(exc).__name__}: {str(exc)[:180]}"
        st = update_pipeline_state(state_path, stage_name, "failed", error_summary=summary)
        write_status_files(
            paths.logs,
            stage_name,
            state_dict=st,
            locks_dir=paths.locks,
            extra_lines=extra_lines,
            error_tb=tb,
        )
        raise


@dataclass(frozen=True)
class GraphDRPaths:
    """All persistent (Drive) and scratch (local VM) paths for GraphDR."""

    drive_root: str
    local_root: str
    local_tmp_shards: str
    local_ddr_raw: str
    old_dr_drive_root: str
    iqa_model_path: str
    vessel_model_path: str
    eyepacs_shards_dir: str
    eyepacs_labels_csv: str
    aptos_shards_dir: str
    aptos_raw_dir: str
    ddr_tar_path: str
    ddr_audit_dir: str
    ddr_raw_fallback_dir: str
    idrid_raw_dir: str
    eyeq_root: str
    messidor2_dir: str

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
            self.local_tmp_shards,
            self.local_ddr_raw,
        ):
            Path(d).mkdir(parents=True, exist_ok=True)
        return self


def load_configs(
    config_dir: str | Path | None = None,
    experiments_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load `paths.yaml`, `experiments*.yaml`, and `calibration.yaml` into a single dict."""
    repo_root = Path(__file__).resolve().parents[3]
    if config_dir is None:
        config_dir = repo_root / "configs"
    else:
        config_dir = Path(config_dir)

    cfg: dict[str, Any] = {}
    for name in ("paths.yaml", "experiments.yaml", "calibration.yaml"):
        if name == "experiments.yaml" and experiments_config_path is not None:
            p = Path(experiments_config_path)
            if not p.is_absolute():
                p = repo_root / p
            if not p.exists():
                raise FileNotFoundError(f"Experiments config not found: {p}")
        else:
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
        local_root=p.get("local_root", "/content/graph_dr_work"),
        local_tmp_shards=p.get("local_tmp_shards", "/content/tmp_shards"),
        local_ddr_raw=p.get("local_ddr_raw", "/content/ddr_raw"),
        old_dr_drive_root=p["old_dr_drive_root"],
        iqa_model_path=p["iqa_model_path"],
        vessel_model_path=p["vessel_model_path"],
        eyepacs_shards_dir=p["eyepacs_shards_dir"],
        eyepacs_labels_csv=p["eyepacs_labels_csv"],
        aptos_shards_dir=p["aptos_shards_dir"],
        aptos_raw_dir=p["aptos_raw_dir"],
        ddr_tar_path=p["ddr_tar_path"],
        ddr_audit_dir=p["ddr_audit_dir"],
        ddr_raw_fallback_dir=p["ddr_raw_fallback_dir"],
        idrid_raw_dir=p["idrid_raw_dir"],
        eyeq_root=p["eyeq_root"],
        messidor2_dir=p["messidor2_dir"],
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
    try:
        _write_lock(path)
    except OSError as exc:
        print(f"[lock] warn: heartbeat failed ({type(exc).__name__}: {exc})", flush=True)


def release_lock(path: str | Path) -> None:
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
    """Execute or inspect a multi-account resumable job queue."""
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
    experiments_config_path: str | Path | None = None,
) -> tuple[dict[str, Any], GraphDRPaths]:
    """Initialize a Colab or local GraphDR session."""
    global SESSION_LABEL
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    cfg = load_configs(config_dir, experiments_config_path=experiments_config_path)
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
