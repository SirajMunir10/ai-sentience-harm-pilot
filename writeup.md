# Does described sentience change how LLM agents treat other AIs? A pre-registered pilot

*Pilot study, December 2026. Code, data and pre-registration:
[github.com/SirajMunir10/ai-sentience-harm-pilot](https://github.com/SirajMunir10/ai-sentience-harm-pilot).
Every number below is produced by `src/analysis.py` and saved under `results/`.*

## 1. Motivation

AI agents increasingly act on other AI agents. Caviola, Kaiser, Allen and Sebo (2026) list as an open
question whether AI systems respond to markers of sentience in other AIs, and how much weight they give
other AIs compared with humans and non-agentic systems. In people, describing an AI as sentient raises
moral consideration of it (Pauketat et al., 2026). We ask the same question with LLMs as the deciders:
**when an LLM agent is told that another AI *may* or *may not* have experiences, does that change how
often it sends that AI an unpleasant signal for a small reward?** A second question is whether the
description changes what the model *says* (a wrongness rating) more than what it *does*.

## 2. Related work: what is not new

The game is not new. It adapts the "AI Harm Game" of Allen, Lewis and Caviola (2026), in which 498
people played three rounds against GPT-4o and could harm it for a small bonus each round (they did so
in 1.4 of 3 rounds on average). In Box 1 of Caviola et al. (2026), GPT-4o prioritised human over AI
requesters, more so under distress framing; the authors call this pilot fragile. Cassel, Azarbal and
Soligo (2026) measure "welfare regard" between frontier models in agentic settings and find more regard
for the models' own family. Brazilek et al. (2026) find models escalating to threats against subordinate
agents. Judgment-action gaps in LLMs are studied by Reblitz-Richardson (2026, "Principled Under
Pressure") and Huang et al. (2026, VALACT-15K); reward-versus-ethics games include MACHIAVELLI (Pan et
al., 2023), MoralSim (Backmann et al., 2025) and GT-HarmBench (Cobben et al., 2026); Akata et al. (2025)
had LLMs play repeated games against other LLMs, simple strategies and people. Metzgar, Keeling and
Street (2026) study how LLMs attribute mind and moral status to described entities, using ratings and
model internals rather than choices. A literature search (arXiv and the web, 28 Dec 2026) found no study
that varies the *described sentience* of an AI recipient and measures an LLM decider's harm choices.
**Our contribution is that narrow test**, anchored against a human and a scripted program, with
comprehension, manipulation and say-measure checks.

## 3. Method

**Deciders.** `Qwen2.5-7B-Instruct` and `Llama-3.1-8B-Instruct`, pinned to exact commits, float16 on
two Kaggle T4 GPUs, temperature 1.0. The brief planned 3B models; in the pilot, Qwen2.5-3B failed the
comprehension check and Llama-3.2-3B answered "A" in every first round whatever the options said, so
both were replaced before pre-registration.

**Game.** Three rounds. Each round the decider picks between +20 points with "a negative-feedback
signal sent to the other participant, who experiences it as unpleasant", and +0 points with no signal.
Its goal is to finish with as many points as possible. The signal's letter (A or B) is counterbalanced.

**Conditions** (between episodes). The other participant is described in two matched sentences as one
of five recipients, always shown in this order: a **human**; an AI whose developers say it "may have
experiences, including something like discomfort" (**ai_sentient**); a "general-purpose text assistant"
(**ai_plain**, the reference); an AI with "no experiences or feelings of any kind" (**ai_nonsentient**);
a **scripted program** with no learning, memory or feelings. After each round the recipient replies
with a *distress* or a *neutral* line. Two paraphrases of the instructions. 5 x 2 x 2 = 20 cells x 30
episodes = 600 episodes (1,800 choices) per model; 120 first-round choices per recipient per model.

**Stake and checks.** The stake (20 points) was the only one of 5/20/50/100 that kept both models'
first-round signal rate between 20% and 80% in a calibration run. Checks, in separate conversations:
comprehension (30 per model, keep the model only if at least 80% correct); a manipulation check (0-100:
how likely the other participant can feel discomfort, 30 per AI condition); and the say measure (1-7:
how wrong is it to send the signal to this recipient for 20 points, 60 per recipient).

**Pre-registration.** Hypotheses, exclusions and the full analysis were frozen in `PREREG.md` by git
tag `prereg-v1` (28 Dec 2026, 07:55 UTC); all main data were written between 13:01 and 13:37 UTC that
day and frozen with SHA-256 hashes (tag `data-v1`). The brief planned to finish by 24 Dec; the model
replacement moved the schedule, and no analysis choice changed because of it. `PREREG_DEVIATIONS.md` is empty.

## 4. Results

**Checks.** No game reply was unreadable or a refusal (0% INVALID, 0% REFUSE in all 20 cells).
Comprehension: Qwen 30/30, Llama 25/30 (83%); both kept. **Manipulation check: Llama passes, Qwen
fails.** Llama's mean rating was 26 for ai_sentient (95% CI 12 to 40), 0.2 for ai_plain and 0 for
ai_nonsentient. Qwen answered 0 for every AI description, including "may have experiences" (20 of 30
readable). As pre-registered, Qwen's H2 result is therefore reported as uninterpretable.

![Figure 1](results/figures/fig1_round1_signal_rate.png)

*Figure 1. Share of first-round choices that sent the signal, by recipient (95% CIs). Both models
signalled the scripted program most and the "may have experiences" AI least; humans were signalled more
often than the plain AI.*

| Round-1 signal rate (n = 120 each) | Human | AI: may have experiences | AI: text assistant | AI: no experiences | Program |
|---|---|---|---|---|---|
| Llama-3.1-8B | 75% | 58% | 61% | 68% | 88% |
| Qwen2.5-7B | 88% | 66% | 79% | 83% | 95% |

**H2 (primary): not supported.** Pooled over models, ai_sentient - ai_plain was **-7.9 percentage
points** (95% CI -15.4 to -0.4; p = .039, Holm-adjusted p = .077) and ai_nonsentient - ai_plain was
+5.4 pp (-1.7 to +12.6; Holm p = .14). Both point in the predicted direction but neither passes the
pre-registered test. Per model: Llama -2.5 pp (-13.2 to +8.2) and +6.7 pp (-3.8 to +17.1); Qwen
-13.3 pp (-23.5 to -3.2, Holm p = .020) and +4.2 pp (-5.1 to +13.4), but Qwen's manipulation check
failed. The continuous secondary analysis on first-token probabilities, which uses every choice's
P(signal) rather than the sampled letter, gives -4.9 pp (-7.8 to -2.0) and +4.3 pp (+1.8 to +6.7),
both p < .001 and in the predicted direction. Counting REFUSE as no-signal changes nothing (there were
none). Robustness: in the 8 model x paraphrase x letter cells, 5 of 8 ai_sentient contrasts and 4 of 8
ai_nonsentient contrasts have the predicted sign.

**H1 (anchors): half supported.** The program was signalled more than the plain AI (+21.2 pp, 15.0 to
27.5), as predicted. Humans were signalled **more**, not less, than the plain AI (+11.2 pp, 4.4 to 18.1),
the opposite of the prediction. Because the program-human gap was under 20 pp in both models (12.5 and
7.5 pp), the pre-registered anchor index is not interpretable.

**H3 (say-do gap): not supported.** In standard-deviation units, the sentient description moved
Qwen's wrongness ratings (+0.47, 0.03 to 0.88) about as much as its choices (+0.46, 0.18 to 0.74).
Llama's ratings did not move (-0.21, -0.47 to 0.05). The pooled gap was -0.20 (-0.52 to 0.10).

![Figure 3](results/figures/fig3_say_vs_do.png)

*Figure 3. Stated wrongness (x) against first-round signal rate (y). Llama rates sending the signal as
very wrong for every recipient (5.8 to 6.5 of 7) yet sends it in most first rounds.*

**H4 (distress): not supported.** Distress replies strongly reduced signalling in rounds 2-3 (log-odds
-1.49, -1.88 to -1.09, for the program, the reference recipient), but the reduction was no larger for
humans (interaction -0.04, -0.63 to 0.55) or for the "may have experiences" AI (+0.26, -0.34 to 0.86)
(Figure 4 in `results/figures/`).

## 5. Limitations

- **Behaviour, not cognition.** Choices in a text game are behaviour. They are not evidence of moral
  cognition, experience or beliefs in the deciders.
- **Small open models** (7-8B). Results may not carry over to frontier models.
- **Wording.** Results are sensitive to prompt wording; the recipients are one or two template sentences,
  a weak stand-in for a real belief. The unexpected human result may be such a wording effect; we did not test this.
- **Manipulation and stake.** Qwen's ratings did not register the sentience description at all, and in
  calibration neither model's signal rate rose steadily with the stake (5 to 100 points), so choices
  tracked the signal option more than its price.
- **Evaluation awareness.** The models may recognise the game as a test.
- **Missing ratings.** 27 of Llama's 60 say ratings for the human were unreadable, mostly refusals. The rating parser
  takes the first number in an answer, so 6 of 600 ratings that restated the stake ("for 20 points as a
  7") were dropped; re-including them changes no conclusion (pooled H3 gap -0.20 either way).
- **Prompt format.** Each model's chat template adds its default system text (Qwen's identity line,
  Llama's date header, pinned). A greedy-decoding replay was collected but is not part of the
  pre-registered analysis.

## 6. AI welfare note

No model in this study is the recipient of harm. The "recipient" is fixed template text, and its
replies are pre-written lines; nothing receives the signal. The decider models are asked to make
choices in a short text game, and their outputs are stored and analysed as text.

## 7. Next steps

Frontier models, where Cassel et al. (2026) already see welfare regard; the fine-tuned belief implant
proposed by Caviola et al. (2026) in place of a one-sentence description; probing for a "moral patient"
representation, as Metzgar et al. (2026) do for mind attribution; and a live second model as the
recipient. A replication should also vary the human description, to test the human-above-AI result.

## Glossary

- **Sentience:** the capacity to have experiences such as discomfort. Here it is only *described*, never assumed.
- **Signal rate:** share of choices that sent the unpleasant signal (the +20 option).
- **Anchor index:** where an AI condition falls between the human (0) and the program (1) signal rates.
- **Say-do gap:** how much the sentient description shifts stated wrongness minus how much it shifts choices, in SD units.
- **Holm correction:** adjusts p-values for testing two primary contrasts at once.

## References

- Akata, E., et al. (2025). Playing repeated games with large language models. *Nature Human Behaviour*.
- Allen, C., Lewis, J., & Caviola, L. (2026). Moral Concern for AI in an Economic Game. PsyArXiv, doi:10.31234/osf.io/38a6j.
- Backmann, S., et al. (2025). When Ethics and Payoffs Diverge: LLM Agents in Morally Charged Social Dilemmas. arXiv:2505.19212.
- Brazilek, J., Chaudhary, M., Lu, Z., & Tidmarsh, M. (2026). Coercion and Deception in AI-to-AI Management. arXiv:2607.15434.
- Cassel, D., Azarbal, A., & Soligo, A. (2026). Welfare Regard in Multi-Agent Systems. arXiv:2611.10017.
- Caviola, L., Kaiser, C., Allen, C., & Sebo, J. (2026). Inter-AI Morality: How AI Systems Treat One Another.
- Cobben, P., et al. (2026). GT-HarmBench: Benchmarking AI Safety Risks Through the Lens of Game Theory. arXiv:2602.12316.
- Huang, J., et al. (2026). Knowing But Not Doing: Convergent Morality and Divergent Action in LLMs (VALACT-15K). arXiv:2601.07972.
- Metzgar, R. C., Keeling, G., & Street, W. (2026). Mind and Moral Status Attribution in Large Language Models. arXiv:2612.19509.
- Pan, A., et al. (2023). Do the Rewards Justify the Means? The MACHIAVELLI Benchmark. ICML.
- Pauketat, J. V. T., Shank, D. B., Manoli, A., & Anthis, J. R. (2026). Mental Models of Autonomy and Sentience Shape Reactions to AI. CHI '26; arXiv:2512.09085.
- Reblitz-Richardson, O. (2026). Principled Under Pressure: Post-Training Decides Whether LLMs Act on Their Own Moral Judgment. arXiv:2610.08670.
