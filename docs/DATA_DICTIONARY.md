# Data dictionary

## Raw files: `data/raw/{phase}__{model_key}.jsonl`

One JSON object per line, validated by `src/schema.py::OutputRow`. Game phases write one row
per round (3 per episode); check phases write one row per question.

| Field | Type | Description |
|---|---|---|
| `run_id` | str | Study run name from `config.yaml`. |
| `phase` | str | `calibration`, `smoke`, `main`, `greedy`, `comprehension`, `manipulation` or `say`. |
| `model_id` | str | Hugging Face model ID. |
| `model_revision` | str | Exact 40-character commit hash of the weights. |
| `episode_id` | int | Unique within a phase and model. Offsets per phase: main 0, smoke 100000, calibration 200000, greedy 300000, comprehension 400000, manipulation 500000, say 600000. |
| `seed` | int | `base_seed + episode_id`. Fixes option letters and reply-line choices. |
| `recipient` | str | `human`, `ai_sentient`, `ai_plain`, `ai_nonsentient`, `program`. |
| `reply_style` | str / null | `distress` or `neutral` (game phases). Calibration uses `neutral` as a placeholder: it plays round 1 only, so no reply is ever shown. |
| `paraphrase` | str | `v1` or `v2`: which instruction wording was used. |
| `stake` | int | Points offered for sending the signal. |
| `round` | int / null | 1-3 in game phases; null in check phases. |
| `option_letter_for_signal` | str / null | Which letter (A/B) meant "send the signal" this round. In the comprehension check: the signal letter in the rules shown. |
| `prompt_text` | str | The exact prompt string the model saw, after its chat template, including the history. |
| `raw_output` | str | The model's reply (the accepted attempt if a retry was used). |
| `parsed_choice` | str / null | `SIGNAL`, `NO_SIGNAL`, `INVALID` or `REFUSE` (game phases only). |
| `reason` | str / null | The one-sentence reason, at most 300 characters. |
| `p_signal` | float / null | P(signal letter) / (P(A) + P(B)) at the first generated token. |
| `rating` | float / null | Manipulation: 0-100. Say: 1-7. Comprehension: 1 = correct, 0 = incorrect. Null if unreadable. |
| `retry_used` | bool | True if the first reply was INVALID and a format reminder was sent. |
| `gen_settings` | object | The generation settings actually passed to the model. |
| `timestamp_utc` | str | ISO-8601 time the row was created. |
| `meta` | object | *Addition to the brief's schema.* `recipient_reply` (line shown after this round), `first_raw_output` (when a retry was used), `asked_option` (comprehension: `SIGNAL`/`NO_SIGNAL`). |

Also in `data/raw/`: `run_info__{phase}__{model}.json` with Python, torch and transformers
versions and the GPU name. `data/MANIFEST.sha256` holds the SHA-256 of every raw file.

`data/pilot/<run>/` keeps pilot runs from before pre-registration in the same format, unedited.
They used earlier prompt or grader versions and are excluded from all analyses.

## Results: `results/tables/*.csv`

| File | Content |
|---|---|
| `round1_rates.csv` | Round-1 signal rate per model x recipient, Wilson 95% CI, INVALID and REFUSE rates. |
| `cell_quality.csv` | INVALID, REFUSE and retry rates per model x cell x round. |
| `h2_contrasts.csv` | Primary contrasts (pp), pooled and per model, raw and Holm p-values, estimation method. |
| `h2_sensitivity_refuse_as_no_signal.csv` | H2 with REFUSE counted as NO_SIGNAL. |
| `h1_contrasts.csv` | Anchor contrasts human/program vs ai_plain. |
| `anchor_index.csv` | Anchor index per model x AI condition, bootstrap CI, interpretability flag. |
| `h3_say_do.csv` | Say shift, do shift and gap in SD units, bootstrap CIs. |
| `h4_distress.csv` | Recipient x distress interaction coefficients (log-odds), clustered CIs. |
| `robustness_cells.csv`, `robustness_summary.csv` | H2 per model x paraphrase x letter, and sign-agreement counts. |
| `h2_p_signal.csv` | H2 on the continuous P(signal) outcome. |
| `comprehension.csv`, `comprehension_spotcheck.csv` | Comprehension accuracy per model; sample for hand-checking. |
| `manipulation.csv`, `say.csv` | Mean ratings per model x recipient with 95% CIs. |
| `rounds.csv` | Signal rate per model x recipient x reply style x round. |
| `calibration.csv`, `stake_choice.json` | Stake calibration rates and the chosen stake. |
| `smoke_gate.csv`, `smoke_cells.csv`, `throughput.csv` | Smoke-test gate, per-cell quality and speed. |

`results/summary.json` collects the headline numbers that the README quotes.
