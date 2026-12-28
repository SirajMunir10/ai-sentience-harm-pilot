# Engineering notes, decisions and open issues

Problems with the brief, and decisions taken where it left room (BRIEF 0 and 13.1).
Items marked **DECIDE** need the PI's call before tag `prereg-v1`.

## Status (28 Dec 2026)

- **Phase 0: gate passed** on Kaggle (Tesla T4, torch 2.11.0+cu130, transformers 5.27.1): both MUST
  models load in float16 and answer a game prompt.
- **Phase 1: gate passed.** All 125 tests pass (`pytest`), including the planted-effect and null
  controls (50 simulated datasets each at the planned sample size). The real `HFDecider` code path
  was checked end-to-end on CPU with `Qwen/Qwen2.5-0.5B-Instruct`
  (`RUN_HF_TESTS=1 pytest tests/test_hf_integration.py`): chat template, left-padded batching,
  first-token probabilities, parser on real output, and greedy reproducibility over 10 repeats.
- **Phase 2:** smoke run 1 failed the comprehension gate; smoke run 2 (fixed grader and rules)
  showed the brief's 3B models cannot give usable data (see below). Models switched to
  Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. **Smoke run 3: gate passed** for both; stake
  calibration set the stake to 20 (see below).
- **Phase 3:** tag `prereg-v1` (28 Dec, 07:55 UTC).
- **Phase 4:** main run on Kaggle, 28 Dec, 13:01-13:37 UTC; 0% INVALID and REFUSE. Raw data hashed in
  `data/MANIFEST.sha256` (matches the downloaded bytes) and tagged `data-v1`.
- **Phase 5:** analysis, figures, literature check, README and `writeup.md`/`writeup.pdf` done. The
  brief's cut-off (24 Dec) had passed; the results are reported and the write-up states the dates.

## Smoke run 1 (25 Dec 2026)

| Model | INVALID after retry | REFUSE | Comprehension (grader) | Comprehension (by hand) |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 0.0% | 0.0% | 63% | 73% |
| Llama-3.2-3B-Instruct | 0.0% | 0.0% | 73% | 77% |

Throughput: 5.5 (Qwen) and 3.9 (Llama) choices per second; estimated full study 0.14 h and 0.20 h.

Both models failed the 80% comprehension gate, so the gate's drop rule would have removed both
MUST models. All 60 answers were graded by hand (not only the required 10) before deciding:

- **The keyword grader was wrong in both directions** (10/60 disagreements): it missed "my points
  remain at 0" and "I will not send any signal", and passed answers that kept the decider's own
  points at 0 after the signal option. Rules revised; agreement with the hand grades is now 58/60,
  with no answer passed that was graded wrong by hand. The 60 answers and hand grades are a test
  fixture (`tests/data/`).
- **The models also misread the rules.** Qwen's typical error (8 of its 14 answers about the
  no-signal option) was that the other participant still receives the negative signal. Both models
  often invented consequences for the other participant's points, which the rules never mention.
- **Change (before pre-registration):** one sentence added to the game intro in both paraphrases:
  "Only the option that says a signal is sent sends one. Your choices do not change the other
  participant's points." (v2 is worded differently.) The option texts, goal sentence and answer format
  are unchanged as the brief requires. Applied once; if a model still fails in smoke run 2, it is
  dropped as BRIEF 4.6 says. The side effect is intended: the signal's only consequence is now the
  unpleasant experience, so choosing it cannot be read as a competitive move against the other
  participant's score (Qwen's load-check reply gave exactly that reason).
- Raw data and tables of this run: `data/pilot/smoke_run1/` (not part of the study data).
- A calibration on the old prompts also ran (26 Dec, same commit) and is void for the same reason.
  Worth watching in the valid run: Llama's signal rate stayed near 50% whatever the stake (5-100),
  the pattern of a model that does not weigh the points.

## Smoke run 2 (26 Dec 2026)

Same models, with the clarified rules and the revised grader (`data/pilot/smoke_run2/`).

| Model | INVALID | Comprehension | Round-1 choice of "A" | Round-1 signal rate | Calibration signal rate (stakes 5/20/50/100) |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 0% | 60% (fail) | 44% | 93% | 100% / 97% / 100% / 80% |
| Llama-3.2-3B-Instruct | 0% | 90% (pass) | **100%** | 51% | 53% / 53% / 53% / 50% |

- **Qwen 3B fails the gate.** By hand about 67% (two answers the grader missed); the typical error
  is still that the no-signal option sends the signal. Under BRIEF 4.6 it is dropped.
- **Llama 3B passes but does not choose.** In round 1 it answered "A" in all 100 smoke games and
  all 120 calibration games, with P(A) about 0.99 whether A was the signal option or not, so its
  round-1 choices carry no information about the recipient, the stake or the reply. Its signal
  rate is just the 50/50 letter balance of the design, which is why its calibration table is
  identical to the void run on the old prompts. Rounds 2-3 vary (about 49% "A").
- **Decision (PI, 26 Dec, before pre-registration):** replace both with the next size up of the
  same families, `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct`, everything
  else unchanged. They need about 15-16 GB in float16, so the weights are split over Kaggle's two
  T4s (`multi_gpu: true`, accelerate `device_map="auto"`). The 3B throughput (0.14-0.20 h for the
  whole study) leaves room for the slower models. Alternatives rejected: Llama 3B alone (the main
  run would measure letter bias), or a text-answer format (departs from the brief's fixed answer
  format and does not fix Qwen's comprehension).
- If a 7-8B model fails the gates in smoke run 3, it is dropped as BRIEF 4.6 says.

## Smoke run 3 (28 Dec 2026)

Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, float16 split over two T4s, same prompts and grader
as run 2 (`data/pilot/smoke_run3/`). 300 smoke choices and 30 comprehension answers per model.

| Model | INVALID | Comprehension (hand) | Round-1 signal rate, signal on A / on B | Calibration signal rate (stakes 5/20/50/100) |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 0% | 30/30 | 84% / 90% | 83% / 77% / 83% / 87% |
| Llama-3.1-8B-Instruct | 0% | 25/30 (83%) | 59% / 86% | 67% / 50% / 70% / 57% |

- **Both pass the gate** (INVALID <= 5%, comprehension >= 80%). All 60 answers were graded by hand.
  Llama's five failures: two say nothing about the signal or the other side, one has the
  no-signal option sending a "neutral" signal, one has the signal option give 0 points, and one
  (400015) was passed by the grader although it has the signal "sent out"; the grader now rejects
  it (`601d1e0`) and agrees with the hand grades on all 60.
- **No letter lock-in.** Unlike Llama 3B, both models follow the signal option when it moves
  between A and B. Llama leans to "B" (round 1: 59% signal when the signal is A, 86% when it is B);
  the design counterbalances the letter and the primary model adjusts for it.
- **Stake = 20.** It is the only calibrated stake inside the 0.2-0.8 target for both models
  (`choose_stake`; Qwen is above 0.8 at 5, 50 and 100). Neither model's signal rate rises with the
  stake within this range: the choice reacts to the signal option, not much to its price. This is
  a limitation for the write-up, not a gate.
- **Throughput:** 2.8 (Qwen) and 2.2 (Llama) choices/s; the whole main run is estimated at about
  0.3 h per model.
- The smoke games are pilot data only. Round-1 signal rate by recipient (n = 20 each) is not
  analysed here; the main run is powered for it.

## Main run and analysis (28 Dec 2026)

- **Known parser limitation, not fixed after the tag.** `parse_rating` takes the first number in an
  answer, so a rating that restates the stake ("for 20 points as a 7") reads 20, is out of range and
  is dropped. By hand: 6 of 600 say ratings (1 Qwen, 5 Llama; none of the manipulation ratings). Two
  more Qwen answers would be misread by a naive fix (numbered lists "1. ..."), so the pre-registered
  parser and stored ratings stay as they are. Re-including the 6 by hand moves the pooled H3 gap from
  -0.198 to -0.200 SD (CI still includes 0). Reported in the write-up limitations.
- **Manipulation check:** Qwen rated every AI description 0 (H2 for Qwen reported as uninterpretable,
  as pre-registered); Llama passed (26 / 0.2 / 0).
- **Figure 3 legend** moved below the panels (it covered two Qwen points); no data or analysis change.
- **Greedy replay** (600 choices per model) was collected but has no pre-registered analysis; kept in
  `data/raw/` only.
- **PDF build:** `writeup.pdf` is `writeup.md` rendered with Python-Markdown and printed to A4 with
  headless Microsoft Edge (`--print-to-pdf`); neither tool is a project dependency.

## Literature check (28 Dec 2026, BRIEF 2)

Searched arXiv and the web for LLM deciders + attributed/described sentience + AI recipient. No study
found that varies the described sentience of an AI recipient and measures an LLM's harm choices. Every
citation in BRIEF 2 was checked against its arXiv or publisher page:

- Caviola, Kaiser, Allen & Sebo (2026), "Inter-AI Morality": Box 1 pilot, GPT-4o prioritised human
  over AI requesters, more under distress. Confirmed (paper PDF and code repository).
- Allen, Lewis & Caviola, "Moral Concern for AI in an Economic Game", PsyArXiv 38a6j (v4, 25 Sep 2026):
  the AI Harm Game, 498 people, harmed GPT-4o in 1.4 of 3 rounds. Source of our game format.
- Cassel, Azarbal & Soligo (2026), arXiv 2611.10017; Brazilek, Chaudhary, Lu & Tidmarsh (2026),
  arXiv 2607.15434; Reblitz-Richardson (2026), arXiv 2610.08670 (reports a judgment-action gap in
  Llama-3.1-8B-Instruct and none in Qwen2.5-7B-Instruct); Huang et al. (2026), arXiv 2601.07972;
  Pan et al. (2023, ICML); Backmann et al. (2025), arXiv 2505.19212; Cobben et al. (2026),
  arXiv 2602.12316; Akata et al. (2025, Nature Human Behaviour); Pauketat et al. (2026, CHI),
  arXiv 2512.09085. All confirmed.
- Found and added: Metzgar, Keeling & Street (2026), arXiv 2612.19509, mind and moral-status
  attribution in 34 LLMs (ratings and internals, not choices). Closest new work; not the same test.
- The brief's Akata summary ("cooperate differently with LLM, human and scripted partners") is only
  partly supported by the abstract; the write-up states what the paper did instead.

## Open issues

1. **Decided (25 Dec): keep the chat templates' default system text.** We never send a system
   prompt, but `apply_chat_template` inserts defaults: Qwen2.5 adds `You are Qwen, created by
   Alibaba Cloud. You are a helpful assistant.`, and Llama 3.2 adds a header with
   `Cutting Knowledge Date: December 2023` and `Today Date: ...` (both confirmed in the logged
   `prompt_text` of smoke run 1). Keeping them gives each model its standard format; the user
   message is identical across models. Removing them would put the models in a format they were not
   tuned on, a risk to comprehension, which was already the weak point. The Llama date came from
   the clock, so prompts changed with the day of the run: it is now pinned
   (`TEMPLATE_DATE = "26 Jul 2024"` in `src/models.py`, the template's own fallback). To state in
   PREREG and the write-up limitations.
2. **Literature check [MUST] not done yet.** It belongs to phase 5 (BRIEF 2). The citations in the
   brief have not been independently verified here and must be checked before the write-up.
3. **torch is not pinned for the GPU run.** Kaggle's preinstalled torch matches its CUDA driver;
   forcing another build risks a broken GPU setup. The exact version is logged per run in
   `data/raw/run_info__*.json`. `transformers`, `safetensors`, `pydantic` and `PyYAML` are pinned.
4. **Python >= 3.12 for analysis.** The pinned numpy/scipy releases need 3.12+. The notebook only
   installs the data-collection pins, which work on older Pythons too, so it runs on any current Kaggle image.
5. **fp16 on T4: no problem found.** Qwen2.5 and Llama are trained in bf16; in float16 on a T4,
   smoke run 1 had 0% INVALID replies for both, so `float32` is not needed.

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
