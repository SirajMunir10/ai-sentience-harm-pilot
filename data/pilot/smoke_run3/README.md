# Smoke run 3 (28 Dec 2026): pilot data, not study data

Phases 0 and 2 from `notebooks/kaggle_run.ipynb` on Kaggle (2 x Tesla T4, weights split over both),
main at `e7e9d18`, with `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct`, stake 20
(provisional). Kept unedited, as downloaded. It is the evidence for passing the smoke gate and for
the stake set in `config.yaml` and `PREREG.md` (see `NOTES.md`, "Smoke run 3"). Never pooled with
study data.

`tables/` was written on Kaggle with the grader at `e7e9d18`. That grader passed one wrong Llama
answer (episode 400015, a "no-signal" answer that has the signal "sent out"). Fixed in `601d1e0`.
Re-graded, Llama's comprehension is 25/30 (83%) instead of 26/30 (87%), which matches the hand
grades of all 60 answers. Qwen: 30/30 either way.
