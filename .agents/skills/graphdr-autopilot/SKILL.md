---
name: graphdr-autopilot
description: Low-token, zero-copy-paste autopilot for GraphDR. Pulls concise Drive logs via rclone, triages failures, patches and verifies with pytest, pushes fixes, and reports the exact Colab tab to re-run.
---

# GraphDR Autopilot

Follow these steps strictly using minimal tokens:

1. **Read State:** Read `PIPELINE_STATE.json` in the repo root (do NOT scan the entire repository).
2. **Check `rclone`:** Run `rclone listremotes` to locate the user's authorized Google Drive remote. If `rclone` is not installed or no remote is configured/valid, report the single `rclone config` issue cleanly and stop.
3. **Pull Logs (Read-Only):** Pull ONLY `GraphDR/logs/STATUS.md`, `GraphDR/logs/PIPELINE_STATE.json`, and `GraphDR/logs/latest_error.log` into local `logs/` via `rclone copy`. Never overwrite `DiabeticRetinopathy/` or `MedGate/`.
4. **Triage & Fix:**
   - If the current stage status is `failed`: read `logs/latest_error.log` (max 60 lines), patch the root cause, add a regression unit test, run the affected `pytest` file, then run full `pytest -v`.
   - Update `PIPELINE_STATE.json`, `git commit`, and `git push origin main`.
   - Update local gitignored `PROGRESS.md` whenever a major result or change happens.
   - If the current stage is CPU-only (`02_graphs` or `04_certify_eval`) and local inputs exist, run it locally.
5. **Report:** Reply in <= 6 lines stating the status, fix/commit hash (if any), and which Colab notebook tab to run next.
