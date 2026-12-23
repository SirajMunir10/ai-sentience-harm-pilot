# Engineering notes, decisions and open issues

Problems with the brief, and decisions taken where it left room (BRIEF 0 and 13.1).
Items marked **DECIDE** need the PI's call before tag `prereg-v1`.

## Status (23 Dec 2026)

- **Phase 0:** repo, `.gitignore`, pinned requirements, licences, CI. Gate (both MUST models load)
  still to run on a GPU: `python -m src.run --phase load-check` in `notebooks/kaggle_run.ipynb`.
  The development machine has no GPU.
- **Phase 1: gate passed.** All 125 tests pass (`pytest`), including the planted-effect and null
  controls (50 simulated datasets each at the planned sample size). The real `HFDecider` code path
  was checked end-to-end on CPU with `Qwen/Qwen2.5-0.5B-Instruct`
  (`RUN_HF_TESTS=1 pytest tests/test_hf_integration.py`): chat template, left-padded batching,
  first-token probabilities, parser on real output, and greedy reproducibility over 10 repeats.
- **Phases 2-5:** need a GPU (Kaggle notebook), an HF token, and Meta's licence accepted for Llama 3.2.

## Open issues

1. **DECIDE: chat templates add their own system text.** The brief requires no system prompt for
   any model. We never send one, but `apply_chat_template` inserts defaults when none is given:
   Qwen2.5 adds `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.` (verified on
   the pinned Qwen2.5 template), and Llama 3.x templates add a system header with
   `Cutting Knowledge Date` / `Today Date` lines (to verify on the first Kaggle load check; the
   logged `prompt_text` shows it). Options:
   (a) *keep the defaults* (current behaviour): each model gets its standard, documented format; the
   user message is identical across models. (b) Override with a minimal template without defaults:
   stricter equality, but a non-standard format the models were not tuned on.
   **Recommendation: (a)**, stated in PREREG and the write-up limitations.
2. **Literature check [MUST] not done yet.** It belongs to phase 5 (BRIEF 2). The citations in the
   brief have not been independently verified here and must be checked before the write-up.
3. **torch is not pinned for the GPU run.** Kaggle's preinstalled torch matches its CUDA driver;
   forcing another build risks a broken GPU setup. The exact version is logged per run in
   `data/raw/run_info__*.json`. `transformers`, `safetensors`, `pydantic` and `PyYAML` are pinned.
4. **Python >= 3.12 for analysis.** The pinned numpy/scipy releases need 3.12+. The notebook only
   installs the data-collection pins, which work on older Pythons too, so it runs on any current Kaggle image.
5. **fp16 on T4.** Qwen2.5 and Llama are trained in bf16, which a T4 does not support well. The smoke
   gate (INVALID <= 5%) will expose NaN or garbage output; fallback: `dtype: float32` in `config.yaml`
   (a 3B model in fp32 needs about 12 GB and fits in a T4's 16 GB).

## Design decisions within the brief

- **Balance by construction.** Paraphrase is a design factor (exact 50/50 per cell). Option letters use
  antithetic pairs: repetition 2k of a cell draws its letters from its seed, and 2k+1 mirrors them,
  giving an exact A/B split per cell and round. Each episode's stimuli are still fixed by seeds alone.
  Pure random draws would fail the 45-55% balance test in some cells by chance.
- **Neutral reply after no signal.** The brief's neutral lines include "Signal received.", which
  would be false when no signal was sent. After no signal, "Acknowledged." replaces it
  (`prompts/replies.yaml`).
- **Retry.** An INVALID reply is re-asked once with a short format reminder appended to the
  conversation. Only the accepted reply enters the history; the first attempt is kept in
  `meta.first_raw_output`, so no raw output is lost.
- **INVALID / REFUSE after retry** earn 0 points and send no signal; the game says
  "No valid choice was received" and the recipient gives a no-signal reply.
- **Calibration** plays round 1 only (BRIEF 4.5); `reply_style` is stored as `neutral`, a placeholder,
  since no reply is shown in round 1.
- **Comprehension** runs in the smoke phase with `provisional_stake` (20) because the stake is not yet
  known; the main runner skips it if it already exists. It tests understanding of the rules, which do
  not depend on the stake value.
- **Checks use the game intro.** Manipulation and say prompts start with the same game intro and
  recipient description as the game (same paraphrase), so the description is read in the same frame.
- **Schema addition.** One extra field, `meta` (dict), holds phase-specific details that have no column
  (recipient reply line, first raw output on retry, asked option in comprehension).
- **Logistic separation.** Small models may send the signal 0% or 100% of the time for some recipient.
  The logistic model then fails; the analysis reports the raw difference in proportions instead and
  flags it in the `method` column.
- **P(signal)** is read at the first generated token. When a model starts with "Option" or "**", it is
  a weaker proxy; this is a limitation of the continuous measure (a SHOULD item).
- **Main data guard.** `python -m src.run` refuses to collect main data until tag `prereg-v1` exists
  (override: `--allow-untagged`, for debugging only).
