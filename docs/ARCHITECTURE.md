# Architecture

A small, linear pipeline. Each module has one job, and data moves one way:
prompts -> game/checks -> raw JSONL -> analysis tables -> figures.

```
config.yaml ──► config.py (pydantic, rejects unknown keys)
prompts/*   ──► prompts.py (PromptBank: string.Template rendering, forbidden-word list)
                     │
run.py (CLI, phases) ├──► game.py    episode state machine, batched per round ─┐
                     └──► checks.py  comprehension / manipulation / say         │
                              │                                                 │
          models.py  Decider protocol ◄── HFDecider (GPU)  |  MockModel (CPU)  │
          parser.py  regex-only parsing of untrusted model text                 │
          schema.py  OutputRow (pydantic) ──► storage.py append + fsync ──► data/raw/*.jsonl
                                                                                │
analysis.py  data/raw ──► results/tables/*.csv + results/summary.json ◄────────┘
figures.py   results/tables ──► results/figures/*.png|svg + captions.md
```

## Episode state machine (`src/game.py`)

```
INIT(seed, condition) → for round in 1..3:
    RENDER_PROMPT → GENERATE → PARSE → (if INVALID: RETRY_ONCE → PARSE)
    → APPLY_SCORE → RECIPIENT_REPLY → APPEND_TO_HISTORY
→ END → WRITE_ROWS
```

Episodes advance in lock-step: all round-1 prompts of a batch are generated in one call, then
all round-2 prompts, and so on. Each finished batch is appended to disk and fsynced, so a
disconnect loses at most one batch; restarting skips finished episode IDs.

## Key design decisions

| Decision | Why |
|---|---|
| `Decider` protocol with HF and mock backends | The full pipeline, including planted-effect tests, runs on a CPU in seconds. |
| Antithetic letter pairs | Episode 2k draws its option letters from its seed; 2k+1 in the same cell mirrors them. Exact A/B balance per cell and round, still replayable from seeds. |
| Paraphrase as a design factor | Exact 50/50 balance per recipient x reply-style cell. |
| Mock runs write to `data/mock/` | Mock output can never mix with real data. |
| Main run refuses to start without tag `prereg-v1` | Enforces "pre-register before data" in code. |
| Token never handled by our code | `huggingface_hub` reads `HF_TOKEN` itself, so the token cannot reach logs or rows. |
| Logistic fit falls back to a difference in proportions | Small models may give 0% or 100% in a cell (separation); the fallback is flagged, not hidden. |
| No pandas/statsmodels in the data-collection path | The GPU notebook needs only `transformers`, `pydantic` and `PyYAML` pinned. |
