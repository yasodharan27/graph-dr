# GraphDR Agent Rules (Low-Token Protocol)

## Hard Invariants
- **100% Free Stack Only:** Never configure paid APIs, paid compute, or paid tools.
- **Native Windows:** Never install `google-colab-cli` or unofficial OAuth wrappers. Use multi-account browser Colab tabs (`ACCOUNT_LABEL`, `RUN_ACTION="continue_next"`, Drive locks in `GraphDR/locks/`).
- **Strict Read-Only Isolation:** NEVER modify, delete, or write into `D:/8th sem/medgate`, `D:/Projects/diabetic_retinoplasty`, Drive `DiabeticRetinopathy/`, or Drive `MedGate/`. All new outputs go strictly under `/content/drive/MyDrive/GraphDR/`.
- **Messidor-2 Quarantine:** Stages `00`–`04` must NEVER read, stat, preprocess, train on, or calibrate on Messidor-2. Only `05_messidor2_final_once.ipynb` (`--allow-messidor2-final-once`) may touch it.
- **No Double-Preprocessing:** Never run Gamma+CLAHE on `crop_npy_shard` rows (`is_preprocessed=True`) or `processed/` paths.

## Token-Saving Protocol
1. Read `PIPELINE_STATE.json` first; do NOT scan the whole repo.
2. On failure, inspect only `tail -n 60` of `logs/latest_error.log`.
3. Run only affected `pytest` files during fixes; run full `pytest -v` once before pushing.
4. Keep responses concise; never dump huge tables or dicts.
5. Commit and push to `origin/main` after every verified fix.
6. Update local gitignored `PROGRESS.md` whenever a major result or change happens.

## Error Triage (Max 3 Repair Loops Before Escalating)
- `transient_io` (Drive FUSE `Errno 5`): handled in Python via `retry_io` exponential backoff.
- `cuda_oom`: handled in Python by halving `batch_size`, doubling `grad_accum_steps`, and saving `runtime_overrides.json`.
- `path_or_schema` / `numerical_nan`: patch root cause, add regression test, run `pytest`, push.
- `auth_required` (`HF_TOKEN`, `GITHUB_TOKEN`, expired `rclone`): stop and ask user once.
