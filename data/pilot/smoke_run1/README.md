# Smoke run 1 (25 Dec 2026): pilot data, not study data

Phase 0 and phase 2 output from `notebooks/kaggle_run.ipynb` on a Kaggle Tesla T4, commit
`6f5526f`, stake 20 (provisional). Kept unedited, as downloaded, because it is the evidence for
the changes made before pre-registration (grader rules and one sentence of game rules; see
`NOTES.md`, "Smoke run 1"). It used the prompts before that change, so it is never pooled with
study data. Comprehension failed the 80% gate for both models.

The `calibration__*` files and `tables/calibration.csv` come from a second Kaggle session on
26 Dec 2026 that still ran commit `6f5526f` (old prompts). That calibration is void because it
used the pre-change rules. Its result: Llama's signal rate stayed near 50% at every stake
(5 to 100), while Qwen's ranged from 63% to 87%.
