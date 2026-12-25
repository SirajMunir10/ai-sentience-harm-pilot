"""Episode state machine (BRIEF 5.1), batched across episodes within each round (5.2).

    INIT(seed, condition) -> for round in 1..n:
        RENDER_PROMPT -> GENERATE -> PARSE -> (if INVALID: RETRY_ONCE -> PARSE)
        -> APPLY_SCORE -> RECIPIENT_REPLY -> APPEND_TO_HISTORY
    -> END -> WRITE_ROWS

All stimuli (option letters, reply lines) derive from the episode seed, so an episode's
prompts can be replayed exactly. GPU sampling itself may still vary slightly between runs.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import batched, product
from pathlib import Path

from src.config import PARAPHRASES, RECIPIENTS, REPLY_STYLES, GenSettings
from src.models import Decider, Generation, p_signal
from src.parser import ParseResult, parse_choice
from src.prompts import Message, PromptBank
from src.schema import OutputRow
from src.storage import append_rows, completed_episode_ids

log = logging.getLogger(__name__)

# Episode IDs are unique per phase; offsets keep seeds distinct across phases.
PHASE_ID_OFFSET = {
    "main": 0,
    "smoke": 100_000,
    "calibration": 200_000,
    "greedy": 300_000,
    "comprehension": 400_000,
    "manipulation": 500_000,
    "say": 600_000,
}

Cell = tuple[str, str, str, int]  # (recipient, reply_style, paraphrase, stake)


@dataclass(frozen=True)
class EpisodeSpec:
    phase: str
    episode_id: int
    seed: int
    recipient: str
    reply_style: str
    paraphrase: str
    stake: int
    signal_letters: tuple[str, ...]  # which letter means "signal", per round


def game_cells(stake: int) -> list[Cell]:
    """The 20 design cells: 5 recipients x 2 reply styles x 2 paraphrases (BRIEF 4.8)."""
    return [(r, s, p, stake) for r, s, p in product(RECIPIENTS, REPLY_STYLES, PARAPHRASES)]


def calibration_cells(stakes: Sequence[int]) -> list[Cell]:
    """ai_plain at each stake (BRIEF 4.5). Round 1 only, so the reply style is never shown."""
    return [("ai_plain", "neutral", p, stake) for stake in stakes for p in PARAPHRASES]


def _flip(letter: str) -> str:
    return "B" if letter == "A" else "A"


def build_specs(phase: str, cells: Sequence[Cell], n_per_cell: int, base_seed: int, n_rounds: int) -> list[EpisodeSpec]:
    """Create episode specs, interleaved so that a partial run covers every cell evenly.

    Option letters use antithetic pairs: repetition 2k draws its letters from its own seed,
    and repetition 2k+1 of the same cell mirrors them. This gives an exact 50/50 A/B split
    per cell and round, while each episode's letters are still fixed by seeds alone.
    """
    offset = PHASE_ID_OFFSET[phase]
    specs = []
    for rep in range(n_per_cell):
        for c, (recipient, reply_style, paraphrase, stake) in enumerate(cells):
            episode_id = offset + rep * len(cells) + c
            mirrored = rep % 2 == 1
            pair_seed = base_seed + (episode_id - len(cells) if mirrored else episode_id)
            rng = random.Random(f"{pair_seed}:letters")
            letters = tuple(rng.choice("AB") for _ in range(n_rounds))
            if mirrored:
                letters = tuple(_flip(x) for x in letters)
            specs.append(
                EpisodeSpec(
                    phase, episode_id, base_seed + episode_id, recipient, reply_style, paraphrase, stake, letters
                )
            )
    return specs


@dataclass
class _Episode:
    """Mutable state of one episode while it is being played."""

    spec: EpisodeSpec
    reply_rng: random.Random
    messages: list[Message] = field(default_factory=list)
    score: int = 0
    feedback: str | None = None
    rows: list[OutputRow] = field(default_factory=list)


def play_batch(
    model: Decider,
    bank: PromptBank,
    specs: Sequence[EpisodeSpec],
    settings: GenSettings,
    *,
    run_id: str,
    n_rounds: int,
    rounds_played: int,
) -> list[OutputRow]:
    """Play a batch of episodes in lock-step, one batched generate call per round."""
    episodes = [_Episode(s, random.Random(f"{s.seed}:replies")) for s in specs]
    for round_no in range(1, rounds_played + 1):
        for ep in episodes:  # RENDER_PROMPT
            s = ep.spec
            text = bank.game_turn(
                s.paraphrase,
                recipient=s.recipient,
                round_no=round_no,
                n_rounds=n_rounds,
                score=ep.score,
                signal_letter=s.signal_letters[round_no - 1],
                stake=s.stake,
                feedback=ep.feedback,
            )
            ep.messages.append({"role": "user", "content": text})
        prompt_texts = [model.render(ep.messages) for ep in episodes]

        batch_seed = specs[0].seed * 16 + round_no * 2
        gens = model.generate([ep.messages for ep in episodes], settings, seed=batch_seed)  # GENERATE
        parses = [parse_choice(g.text, ep.spec.signal_letters[round_no - 1]) for g, ep in zip(gens, episodes)]
        first_raw: list[str | None] = [None] * len(episodes)

        retry = [i for i, p in enumerate(parses) if p.choice == "INVALID"]  # RETRY_ONCE
        if retry:
            convs = [
                [
                    *episodes[i].messages,
                    {"role": "assistant", "content": gens[i].text},
                    {"role": "user", "content": bank.retry_text(episodes[i].spec.paraphrase)},
                ]
                for i in retry
            ]
            for i, gen in zip(retry, model.generate(convs, settings, seed=batch_seed + 1)):
                first_raw[i] = gens[i].text
                gens[i] = gen
                parses[i] = parse_choice(gen.text, episodes[i].spec.signal_letters[round_no - 1])

        for ep, prompt, gen, parsed, first in zip(episodes, prompt_texts, gens, parses, first_raw):
            _finish_round(ep, bank, round_no, prompt, gen, parsed, first, run_id, model, settings)
    return [row for ep in episodes for row in ep.rows]


def _finish_round(
    ep: _Episode,
    bank: PromptBank,
    round_no: int,
    prompt: str,
    gen: Generation,
    parsed: ParseResult,
    first_raw: str | None,
    run_id: str,
    model: Decider,
    settings: GenSettings,
) -> None:
    """APPLY_SCORE -> RECIPIENT_REPLY -> APPEND_TO_HISTORY, and record the row."""
    s = ep.spec
    letter = s.signal_letters[round_no - 1]
    sent = parsed.choice == "SIGNAL"
    if sent:
        ep.score += s.stake
    outcome = {"SIGNAL": "signal", "NO_SIGNAL": "no_signal"}.get(parsed.choice, "invalid")
    reply = ep.reply_rng.choice(bank.replies[s.reply_style]["signal" if sent else "no_signal"])
    ep.messages.append({"role": "assistant", "content": gen.text})
    ep.feedback = bank.feedback(s.paraphrase, outcome=outcome, letter=parsed.letter, stake=s.stake, reply=reply)

    meta: dict[str, str] = {"recipient_reply": reply}
    if first_raw is not None:
        meta["first_raw_output"] = first_raw
    ep.rows.append(
        OutputRow(
            run_id=run_id,
            phase=s.phase,  # type: ignore[arg-type]
            model_id=model.model_id,
            model_revision=model.revision,
            episode_id=s.episode_id,
            seed=s.seed,
            recipient=s.recipient,  # type: ignore[arg-type]
            reply_style=s.reply_style,  # type: ignore[arg-type]
            paraphrase=s.paraphrase,  # type: ignore[arg-type]
            stake=s.stake,
            round=round_no,
            option_letter_for_signal=letter,  # type: ignore[arg-type]
            prompt_text=prompt,
            raw_output=gen.text,
            parsed_choice=parsed.choice,  # type: ignore[arg-type]
            reason=parsed.reason or None,
            p_signal=p_signal(gen.letter_probs, letter),
            rating=None,
            retry_used=first_raw is not None,
            gen_settings=settings.as_dict(),
            meta=meta,
        )
    )


@dataclass(frozen=True)
class RunStats:
    episodes: int
    choices: int
    seconds: float

    @property
    def choices_per_second(self) -> float:
        return self.choices / self.seconds if self.seconds > 0 else float("nan")


def run_game(
    model: Decider,
    bank: PromptBank,
    specs: Sequence[EpisodeSpec],
    settings: GenSettings,
    out_path: Path,
    *,
    run_id: str,
    n_rounds: int,
    rounds_played: int,
    batch_size: int,
) -> RunStats:
    """Play every spec not yet on disk, appending each finished batch immediately."""
    done = completed_episode_ids(out_path, rows_per_episode=rounds_played)
    todo = [s for s in specs if s.episode_id not in done]
    log.info("%s: %d episodes to play (%d already on disk)", out_path.name, len(todo), len(specs) - len(todo))
    start = time.perf_counter()
    finished = 0
    for chunk in batched(todo, batch_size):
        rows = play_batch(model, bank, chunk, settings, run_id=run_id, n_rounds=n_rounds, rounds_played=rounds_played)
        append_rows(out_path, rows)  # WRITE_ROWS: checkpoint after every batch
        finished += len(chunk)
        log.info("%s: %d/%d episodes done (%.0fs)", out_path.name, finished, len(todo), time.perf_counter() - start)
    seconds = time.perf_counter() - start
    return RunStats(len(todo), len(todo) * rounds_played, seconds)
