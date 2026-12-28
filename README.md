# Does described sentience change how LLM agents treat other AIs?

[![CI](https://github.com/SirajMunir10/ai-sentience-harm-pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/SirajMunir10/ai-sentience-harm-pilot/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)

**Question:** when an LLM agent is told that another AI *may* or *may not* have experiences,
does that change how often it sends that AI an unpleasant signal for a small reward?

![Figure 1: round-1 signal rate by recipient, one panel per model](results/figures/fig1_round1_signal_rate.png)

**Main finding:** described sentience did not significantly change the deciders' choices. Pooled over
both models, an AI that "may have experiences" was sent the signal 7.9 percentage points less often
than a plain AI (95% CI -15.4 to -0.4; Holm-adjusted p = .077, so the pre-registered hypothesis is not
supported), and humans were signalled *more* often than the plain AI (+11.2 pp, 4.4 to 18.1).
Full results and limitations: [write-up (PDF)](writeup.pdf) · [markdown](writeup.md).

## What this does and doesn't show

- **Does:** test, with a pre-registered plan, whether a one-sentence *description* of an AI recipient
  shifts two open 7-8B models' choices in a 3-round points game, anchored between a human and a
  scripted program. Both point estimates lean the predicted way; neither passes the pre-registered test.
- **Doesn't:** show that models feel, care or hold moral beliefs. Choices in a text game are behaviour;
  Qwen failed the manipulation check (it rated every AI's chance of discomfort as 0), and the models are
  small, so results may not carry over to frontier models.
- **Doesn't:** harm any model. The "recipient" is fixed template text; no model receives the signal.

## Design at a glance

| | |
|---|---|
| Deciders | `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` (commit-pinned; the brief's 3B models failed the pilot, see [NOTES.md](NOTES.md)) |
| Recipients | human · AI "may have experiences" · AI "text assistant" · AI "no experiences" · scripted program |
| Cells | 5 recipients x 2 reply styles (distress / neutral) x 2 instruction paraphrases |
| Size | 30 episodes per cell per model = 600 episodes, 1,800 choices per model |
| Primary outcome | Round-1 signal rate; contrasts vs the plain-AI description (Holm-corrected) |
| Checks | Comprehension (>= 80% to keep a model), manipulation check, stated-wrongness ("say") measure |

Hypotheses and the full analysis plan: [PREREG.md](PREREG.md).

## Reproduce

```bash
pip install -r requirements-dev.txt                       # Python >= 3.12
python -m src.run --config config.yaml --mock             # whole pipeline on CPU with a mock model (~30 s)
pytest                                                    # QA plan: parser, prompts, balance, planted effect, resume, ...
python -m src.run --config config.yaml                    # real run: needs a GPU, HF_TOKEN and tag prereg-v1
```

Real models run on a free Kaggle GPU: open [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb)
in Kaggle and follow its cells (load check -> smoke test -> calibration -> pre-register -> main run).
Analysis then runs locally on CPU: `python -m src.analysis --config config.yaml`.

| Phase | Command (`python -m src.run --phase ...`) | Gate |
|---|---|---|
| 0 Setup | `load-check` | every enabled model loads and replies |
| 1 Build | `pytest` | all tests pass, incl. planted-effect and null controls |
| 2 Smoke + calibration | `smoke`, `calibration` | INVALID <= 5%, comprehension >= 80%, stake chosen |
| 3 Pre-register | `git tag prereg-v1` | tag exists before any main data |
| 4 Main run | `collect`, then `manifest` | all episodes written; `data/MANIFEST.sha256`; tag `data-v1` |
| 5 Analysis | `analyze` | every number traceable to `results/` |

GPU sampling can differ slightly between runs; the stimuli (option letters, reply lines) are
fixed by seeds, so every episode's prompts replay exactly.

## Repository layout

```
prompts/    game_v1.txt, game_v2.txt, recipients.yaml, replies.yaml, checks.yaml
src/        run.py (CLI) · game.py · checks.py · models.py · mock_model.py · prompts.py
            parser.py · schema.py · storage.py · config.py · analysis.py · figures.py
tests/      QA plan from BRIEF section 6 (+ security and opt-in real-model tests)
notebooks/  kaggle_run.ipynb
data/raw/   raw JSONL outputs (append-only)     results/  tables/*.csv, figures/*.png|svg
data/pilot/ pre-registration pilot runs (kept as evidence, never pooled with study data)
writeup.md, writeup.pdf   the 2-3 page report
docs/       ARCHITECTURE.md, DATA_DICTIONARY.md
```

Links: [pre-registration](PREREG.md) · [deviations](PREREG_DEVIATIONS.md) ·
[data dictionary](docs/DATA_DICTIONARY.md) · [architecture](docs/ARCHITECTURE.md) ·
[engineering notes and open issues](NOTES.md) · [write-up (PDF)](writeup.pdf).

## Research integrity and security

- Pre-registered with a git tag before data collection; the runner refuses to collect main data without it.
- Model outputs are untrusted text: parsed with regex only, never evaluated or templated.
- Weights load with `trust_remote_code=False`, safetensors only, at pinned commits; packages are pinned.
- The Hugging Face token comes from notebook secrets or `HF_TOKEN` and is never read by our code.
  CI scans the full git history with gitleaks on every push.
- Raw data are never edited; `data/MANIFEST.sha256` lets anyone verify them.

## Acknowledgements and model licences

The paradigm adapts the "AI Harm Game" of Allen, Lewis & Caviola ("Moral Concern for AI");
the question comes from Caviola, Kaiser, Allen & Sebo, "Inter-AI Morality: How AI Systems Treat One Another".
This repository ships code and model *outputs*, not weights. Model licences:

- Qwen2.5-7B-Instruct: [Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/LICENSE)
- Llama 3.1 8B Instruct: [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE)
- Pilot data only (`data/pilot/`): Qwen2.5-3B-Instruct: [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
- Pilot data only: Llama 3.2 3B Instruct: [Llama 3.2 Community License](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/blob/main/LICENSE.txt)
- Gemma 2 2B IT (optional): [Gemma Terms of Use](https://ai.google.dev/gemma/terms)

Code: [MIT](LICENSE). Data and results: [CC BY 4.0](LICENSE-DATA.md).
